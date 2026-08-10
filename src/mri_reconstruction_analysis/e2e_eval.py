"""End-to-End Evaluation Script for MRI Reconstruction and Classification."""

import json
import logging
from pathlib import Path
from typing import Any

import polars as pl
import torch
import yaml
from fastmri.data.transforms import center_crop
from fastmri.models import Unet, VarNet
from torch.utils.data import DataLoader
from tqdm import tqdm

from mri_reconstruction_analysis.classification.train.classifier_model import (
    MRIAnomalyClassifierTransfer,
)
from mri_reconstruction_analysis.data.dataset import MRIDataset
from mri_reconstruction_analysis.reconstruction.metrics import (
    hfen,
    ncc,
    nmse,
    rlne,
    ssim,
)


logger = logging.getLogger(__name__)


def run_end_to_end_evaluation(
    classif_weights: Path,
    recon_checkpoints_dir: Path,
    data_dir: Path,
    split_file_path: Path,
    annotations_path: Path,
    batch_size: int,
    output_csv: Path,
    device: torch.device,
) -> pl.DataFrame:
    """Evaluate the reconstruction and classification pipeline."""
    # ========================================================
    # PREPARE LABELS LOOKUP
    # ========================================================
    print(f"Loading labels from {annotations_path}...")
    labels_df = pl.read_csv(annotations_path)

    pathology_lookup = {}
    for row in labels_df.iter_rows(named=True):
        key = (row["file"], row["slice"])
        if key not in pathology_lookup:
            pathology_lookup[key] = set()
        pathology_lookup[key].add(row["label"])

    # ========================================================
    # LOAD CLASSIFICATION MODEL
    # ========================================================
    print(f"Loading Classification Model from {classif_weights}...")
    classif_config_path = classif_weights.parent / "config.json"

    with open(classif_config_path, "r") as f:
        config: dict[str, Any] = json.load(f)
    model_name = config["model"]

    classifier = MRIAnomalyClassifierTransfer(model_name=model_name, num_classes=1)
    classifier.load_state_dict(torch.load(classif_weights, map_location=device))
    classifier.to(device)
    classifier.eval()

    # ========================================================
    # FIND RECONSTRUCTION MODELS
    # ========================================================
    recon_model_paths = list(recon_checkpoints_dir.rglob("*.pth"))
    if not recon_model_paths:
        raise FileNotFoundError(
            f"No reconstruction models found in {recon_checkpoints_dir}"
        )

    # Load Test Dataset
    logger.info("Loading Test Dataset...")
    test_dataset = MRIDataset(
        data_dir=data_dir,
        model_type="end_to_end",
        split_file=split_file_path,
        use_artifacts=True,
        split_key="test",
    )

    results = []

    with torch.no_grad():
        # ========================================================
        # PASS 1: BASELINE (Ground Truth Data Classification)
        # ========================================================
        # This creates the Upper Bound for ROC AUC and Accuracy.
        print("\n--- Evaluating Baseline (Clean Ground Truth Data) ---")
        baseline_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

        for batch_idx, batch_data in enumerate(
            tqdm(baseline_loader, desc="GT Baseline Pass", leave=False)
        ):
            target_images = batch_data["target"].to(device, dtype=torch.float32)
            labels = batch_data["label"].to(device, dtype=torch.float32)
            file_names = batch_data["file_name"]
            slice_indices = batch_data["slice_idx"]

            # Run classifier on clean, original images
            orig_logits = classifier(target_images)
            orig_probs = torch.sigmoid(orig_logits).squeeze(-1)

            for i in range(len(labels)):
                raw_file_name = str(file_names[i]).replace(".h5", "")
                slice_idx = int(slice_indices[i])

                labels_set = pathology_lookup.get((raw_file_name, slice_idx), set())
                labels_list = sorted(labels_set) if labels_set else []
                results.append(
                    {
                        "Recon_Model": "BASELINE_GT",
                        "File_Name": str(file_names[i]),
                        "Slice_Idx": int(slice_indices[i]),
                        "Annotation": ";".join(labels_list),
                        "Batch_Idx": batch_idx,
                        "Sample_Idx_in_Batch": i,
                        "True_Label": int(labels[i].item()),
                        "Orig_Logits": float(orig_logits[i].item()),
                        "Orig_Prob": float(orig_probs[i].item()),
                        "Recon_Logits": float(orig_logits[i].item()),
                        "Recon_Prob": float(orig_probs[i].item()),
                        "NMSE": 0.0,
                        "RLNE": 0.0,
                        "NCC": 1.0,
                        "HFEN": 0.0,
                        "SSIM": 1.0,
                    }
                )

        # ========================================================
        # PASS 2: NOISY INPUT (Undersampled Data Classification)
        # ========================================================
        # This creates the Lower Bound for classification performance.
        print("\n--- Evaluating Noisy Baseline (Undersampled Input Data) ---")

        # Force the dataset to yield unet_input (the noisy image)
        test_dataset.recon_model = "unet"
        noisy_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

        for batch_idx, batch_data in enumerate(
            tqdm(noisy_loader, desc="Noisy Input Pass", leave=False)
        ):
            target_images = batch_data["target"].to(device, dtype=torch.float32)
            labels = batch_data["label"].to(device, dtype=torch.float32)
            file_names = batch_data["file_name"]
            slice_indices = batch_data["slice_idx"]

            # Fetch the undersampled input
            noisy_images = batch_data.get(
                "unet_input", batch_data.get("input_image")
            ).to(device, dtype=torch.float32)

            # Ensure noisy inputs are within [0, 1] for fair classifier evaluation
            noisy_images = torch.clamp(noisy_images, min=0.0, max=1.0)

            # Ground truth classification for reference
            orig_logits = classifier(target_images)
            orig_probs = torch.sigmoid(orig_logits).squeeze(-1)

            # Noisy image classification
            noisy_logits = classifier(noisy_images)
            noisy_probs = torch.sigmoid(noisy_logits).squeeze(-1)

            # Calculate IQA between noisy input and target
            batch_nmse = (
                nmse(noisy_images, target_images, reduction="none").cpu().numpy()
            )
            batch_rlne = (
                rlne(noisy_images, target_images, reduction="none").cpu().numpy()
            )
            batch_ncc = ncc(noisy_images, target_images, reduction="none").cpu().numpy()
            batch_hfen = (
                hfen(noisy_images, target_images, reduction="none").cpu().numpy()
            )
            batch_ssim = (
                ssim(noisy_images, target_images, reduction="none").cpu().numpy()
            )

            for i in range(len(labels)):
                raw_file_name = str(file_names[i]).replace(".h5", "")
                slice_idx = int(slice_indices[i])

                labels_set = pathology_lookup.get((raw_file_name, slice_idx), set())
                labels_list = sorted(labels_set) if labels_set else []
                results.append(
                    {
                        "Recon_Model": "INPUT_BASELINE_NOISY",
                        "File_Name": str(file_names[i]),
                        "Slice_Idx": int(slice_indices[i]),
                        "Annotation": ";".join(labels_list),
                        "Batch_Idx": batch_idx,
                        "Sample_Idx_in_Batch": i,
                        "True_Label": int(labels[i].item()),
                        "Orig_Logits": float(orig_logits[i].item()),
                        "Orig_Prob": float(orig_probs[i].item()),
                        "Recon_Logits": float(noisy_logits[i].item()),
                        "Recon_Prob": float(noisy_probs[i].item()),
                        "NMSE": float(batch_nmse[i]),
                        "RLNE": float(batch_rlne[i]),
                        "NCC": float(batch_ncc[i]),
                        "HFEN": float(batch_hfen[i]),
                        "SSIM": float(batch_ssim[i]),
                    }
                )

        # ========================================================
        # PASS 3: RECONSTRUCTION MODELS EVALUATION
        # ========================================================
        for recon_path in recon_model_paths:
            recon_id = recon_path.parent.name
            logger.info("Evaluating Reconstruction Model", model_id=recon_id)

            recon_config_path = recon_path.parent / "config.yaml"
            with open(recon_config_path, "r", encoding="utf-8") as f:
                trial_cfg = yaml.safe_load(f)

            active_model = trial_cfg["active_model"]
            model_params = trial_cfg["models"][active_model]["model_specific"]

            test_dataset.recon_model = active_model
            current_batch_size = 1 if active_model == "varnet" else batch_size
            test_loader = DataLoader(
                test_dataset, batch_size=current_batch_size, shuffle=False
            )

            # Initialize and load reconstruction model weights
            if active_model == "varnet":
                recon_model = VarNet(**model_params).to(device)
            elif active_model == "unet":
                recon_model = Unet(**model_params).to(device)
            else:
                raise ValueError(f"Unsupported model: {active_model}")

            recon_model.load_state_dict(torch.load(recon_path, map_location=device))
            recon_model.eval()

            for batch_idx, batch_data in enumerate(
                tqdm(test_loader, desc=f"Processing {recon_id}", leave=False)
            ):
                target_images = batch_data["target"].to(device, dtype=torch.float32)
                labels = batch_data["label"].to(device, dtype=torch.float32)
                file_names = batch_data["file_name"]
                slice_indices = batch_data["slice_idx"]

                # Original Classification (Ground Truth)
                orig_logits = classifier(target_images)
                orig_probs = torch.sigmoid(orig_logits).squeeze(-1)

                # Reconstruction Process
                if active_model == "varnet":
                    masked_kspace = batch_data["varnet_kspace"].to(device)
                    mask = batch_data["varnet_mask"].to(device)
                    num_low_freq = batch_data["varnet_num_low_freq"].to(device)

                    reconstructed_images = recon_model(
                        masked_kspace, mask, num_low_freq
                    )
                    reconstructed_images = center_crop(
                        reconstructed_images, target_images.shape[-2:]
                    )

                    if reconstructed_images.dim() == 3:
                        reconstructed_images = reconstructed_images.unsqueeze(1)

                elif active_model == "unet":
                    unet_input = batch_data["unet_input"].to(
                        device, dtype=torch.float32
                    )
                    reconstructed_images = recon_model(unet_input)

                    if reconstructed_images.dim() == 3:
                        reconstructed_images = reconstructed_images.unsqueeze(1)

                # --------------------------------------------------------
                # APPLY CLIPPING TO STABILIZE DATA STREAM FOR CLASSIFIER
                # --------------------------------------------------------
                reconstructed_images = torch.clamp(
                    reconstructed_images, min=0.0, max=1.0
                )

                # Image Quality Assessment (IQA) Metrics
                batch_nmse = (
                    nmse(reconstructed_images, target_images, reduction="none")
                    .cpu()
                    .numpy()
                )
                batch_rlne = (
                    rlne(reconstructed_images, target_images, reduction="none")
                    .cpu()
                    .numpy()
                )
                batch_ncc = (
                    ncc(reconstructed_images, target_images, reduction="none")
                    .cpu()
                    .numpy()
                )
                batch_hfen = (
                    hfen(reconstructed_images, target_images, reduction="none")
                    .cpu()
                    .numpy()
                )
                batch_ssim = (
                    ssim(reconstructed_images, target_images, reduction="none")
                    .cpu()
                    .numpy()
                )

                # Reconstructed Image Classification
                recon_logits = classifier(reconstructed_images)
                recon_probs = torch.sigmoid(recon_logits).squeeze(-1)

                # Compile Results
                for i in range(len(labels)):
                    raw_file_name = str(file_names[i]).replace(".h5", "")
                    slice_idx = int(slice_indices[i])

                    labels_set = pathology_lookup.get((raw_file_name, slice_idx), set())
                    labels_list = sorted(labels_set) if labels_set else []

                    results.append(
                        {
                            "Recon_Model": recon_id,
                            "File_Name": str(file_names[i]),
                            "Slice_Idx": int(slice_indices[i]),
                            "Annotation": ";".join(labels_list),
                            "Batch_Idx": batch_idx,
                            "Sample_Idx_in_Batch": i,
                            "True_Label": int(labels[i].item()),
                            "Orig_Logits": float(orig_logits[i].item()),
                            "Orig_Prob": float(orig_probs[i].item()),
                            "Recon_Logits": float(recon_logits[i].item()),
                            "Recon_Prob": float(recon_probs[i].item()),
                            "NMSE": float(batch_nmse[i]),
                            "RLNE": float(batch_rlne[i]),
                            "NCC": float(batch_ncc[i]),
                            "HFEN": float(batch_hfen[i]),
                            "SSIM": float(batch_ssim[i]),
                        }
                    )

    # Save and Return Dataframe
    df = pl.DataFrame(results)
    df.write_csv(output_csv)
    print(f"\nEvaluation complete. Results saved to {output_csv}")

    return df
