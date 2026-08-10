"""End-to-End Evaluation Script for MRI Reconstruction and Classification."""

import json
import logging
from pathlib import Path
from typing import Any

import pandas as pd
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
    batch_size: int,
    output_csv: Path,
    device: torch.device,
) -> pd.DataFrame:
    """Evaluate the reconstruction and classification pipeline."""
    # Load Classification Model
    logger.info("Loading Classification Model", path=classif_weights)
    classif_config_path = classif_weights.parent / "config.json"

    with open(classif_config_path, "r") as f:
        config: dict[str, Any] = json.load(f)
    model_name = config["model"]
    optimal_threshold = config.get("optimal_threshold", 0.5)

    logger.info("Using classification threshold", threshold=round(optimal_threshold, 4))

    classifier = MRIAnomalyClassifierTransfer(model_name=model_name, num_classes=1)
    classifier.load_state_dict(torch.load(classif_weights, map_location=device))
    classifier.to(device)
    classifier.eval()

    # Find Reconstruction Models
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

    # Evaluation Loop
    with torch.no_grad():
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

            if active_model == "varnet":
                recon_model = VarNet(**model_params).to(device)
            elif active_model == "unet":
                recon_model = Unet(**model_params).to(device)
            else:
                raise ValueError(f"Unsupported model: {active_model}")

            recon_model.load_state_dict(torch.load(recon_path, map_location=device))
            recon_model.eval()

            for batch_idx, batch_data in enumerate(
                tqdm(test_loader, desc="Processing batches", leave=False)
            ):
                target_images = batch_data["target"].to(device, dtype=torch.float32)
                labels = batch_data["label"].to(device, dtype=torch.float32)

                file_names = batch_data["file_name"]
                slice_indices = batch_data["slice_idx"]

                # Original Classification
                orig_logits = classifier(target_images)
                orig_probs = torch.sigmoid(orig_logits).squeeze(-1)
                orig_preds = (orig_probs >= optimal_threshold).float()

                # Reconstruction
                if active_model == "varnet":
                    masked_kspace = batch_data["varnet_kspace"].to(device)
                    mask = batch_data["varnet_mask"].to(device)
                    num_low_freq = batch_data["varnet_num_low_freq"].to(device)

                    reconstructed_images = recon_model(
                        masked_kspace, mask, num_low_freq
                    )

                    reconstructed_images = center_crop(reconstructed_images, (320, 320))

                    if reconstructed_images.dim() == 3:
                        reconstructed_images = reconstructed_images.unsqueeze(1)

                elif active_model == "unet":
                    unet_input = batch_data["unet_input"].to(
                        device, dtype=torch.float32
                    )
                    reconstructed_images = recon_model(unet_input)

                    if reconstructed_images.dim() == 3:
                        reconstructed_images = reconstructed_images.unsqueeze(1)

                # IQA Metrics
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

                # Recon Classification
                recon_logits = classifier(reconstructed_images)
                recon_probs = torch.sigmoid(recon_logits).squeeze(-1)
                recon_preds = (recon_probs >= optimal_threshold).float()

                # Save Results
                for i in range(len(labels)):
                    results.append(
                        {
                            "Recon_Model": recon_id,
                            "File_Name": str(file_names[i]),
                            "Slice_Idx": int(slice_indices[i]),
                            "Batch_Idx": batch_idx,
                            "Sample_Idx_in_Batch": i,
                            "True_Label": int(labels[i].item()),
                            "Orig_Prob": float(orig_probs[i].item()),
                            "Orig_Pred": int(orig_preds[i].item()),
                            "Recon_Prob": float(recon_probs[i].item()),
                            "Recon_Pred": int(recon_preds[i].item()),
                            "Conf_Diff": float(
                                abs(labels[i].item() - recon_probs[i].item())
                                - abs(labels[i].item() - orig_probs[i].item())
                            ),
                            "NMSE": float(batch_nmse[i]),
                            "RLNE": float(batch_rlne[i]),
                            "NCC": float(batch_ncc[i]),
                            "HFEN": float(batch_hfen[i]),
                            "SSIM": float(batch_ssim[i]),
                        }
                    )

    # 5. Save and Return
    df = pd.DataFrame(results)
    df.to_csv(output_csv, index=False)
    return df
