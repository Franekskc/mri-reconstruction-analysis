"""Dataset class for MRI reconstruction supporting multiple model formats."""

import json
import zlib
from pathlib import Path
from typing import Literal

import fastmri
import h5py
import numpy as np
import torch
from fastmri.data.transforms import to_tensor
from torch.utils.data import Dataset

from mri_reconstruction_analysis.data.data_utils import (
    center_crop_numpy,
    generate_mask,
    simulate_undersampling,
)


class MRIDataset(Dataset):
    """A versatile dataset for MRI reconstruction supporting multiple models.

    This dataset reads .h5 files, applies appropriate undersampling masks or
    center crops based on the model type, and provides formatted tensors.
    It utilizes JSON metadata to strictly filter artifacts for reconstruction
    and isolate precise anomalies for classification training.
    """

    def __init__(
        self,
        data_dir: Path,
        model_type: str,
        split_file: Path,
        use_artifacts: bool,
        split_key: Literal["train", "val", "test", "train_val"],
        acceleration: int = 4,
        center_fraction: float = 0.08,
        recon_model: str = "unet",
    ):
        self.data_dir: Path = data_dir
        """The base directory where the dataset files are located."""
        self.model_type: str = model_type.lower()
        """The architecture format to prepare data for."""
        self.acceleration: int = acceleration
        """The undersampling rate applied to the k-space."""
        self.center_fraction: float = center_fraction
        """The proportion of low-frequency lines kept in the center."""
        self.use_artifacts: bool = use_artifacts
        """Flag determining whether to include scans with artifacts."""
        self.split_key: str = split_key
        """Key to select the dataset split from the JSON file."""
        self.deterministic_masks: bool = self.split_key in ["val", "test"]
        """Reconstruction model."""
        self.recon_model = recon_model.lower()

        self.examples: list[tuple[Path, int, int, bool]] = []
        """List of tuples containing file paths, slice indices, fixed seeds for mask
        generation, and anomaly flags."""
        self.groups: list[str] = []
        """List of patient IDs for grouping."""
        self.labels: list[str] = []
        """List of super class labels for stratification."""

        # === Load set of files from JSON splits file ===
        with open(split_file, "r") as f:
            split_dict = json.load(f)

        # Merge train and val if cross-validation enabled
        if self.split_key == "train_val":
            records = split_dict.get("train", []) + split_dict.get("val", [])
        else:
            records = split_dict.get(self.split_key, [])

        # Create a lookup dictionary for fast metadata retrieval
        file_metadata = {r["file"]: r for r in records}
        file_set = set(file_metadata.keys())

        # === Collect files and apply strict filtering ===
        for file_path in self.data_dir.glob("*.h5"):
            if file_path.name not in file_set:
                continue

            meta = file_metadata[file_path.name]

            # Extract flags from JSON
            artifact_slices = set(meta.get("artifact_slices", []))
            anomaly_slices = set(meta.get("anomaly_slices", []))
            has_study_art = meta.get("has_study_level_artifact", False)
            has_study_anom = meta.get("has_study_level_anomaly", False)

            # -----------------------------------------------------
            # STUDY-LEVEL FILTERING
            # -----------------------------------------------------
            if self.model_type in ["unet", "varnet"]:
                # Reconstruction training: Drop the entire file if there's a global
                # artifact
                if not self.use_artifacts and has_study_art:
                    continue

            with h5py.File(file_path, "r") as f:
                if "kspace" in f and "reconstruction_rss" in f:
                    num_slices = f["kspace"].shape[0]
                    for slice_idx in range(num_slices):
                        # Determine label for classification  (anomaly/normal)
                        is_anomaly = slice_idx in anomaly_slices

                        # -----------------------------------------------------
                        # SLICE-LEVEL FILTERING
                        # -----------------------------------------------------
                        if (
                            not self.use_artifacts
                            and self.split_key == "train"
                            and slice_idx in artifact_slices
                        ):
                            # Reconstruction: Skip slices with artifacts
                            continue
                        if self.model_type in ["classifier", "end_to_end"]:
                            # Classification: Skip slices without anomalies if there's
                            # a study-level anomaly
                            if not is_anomaly and has_study_anom:
                                continue

                        seed_str = f"{file_path.name}_{slice_idx}"
                        fixed_seed = zlib.crc32(seed_str.encode("utf-8"))

                        # Append to examples including the anomaly flag
                        self.examples.append(
                            (file_path, slice_idx, fixed_seed, is_anomaly)
                        )

                        # Store grouping and stratification metadata directly from JSON
                        self.groups.append(meta["patient_id"])
                        self.labels.append(meta["super_class"])

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        file_path, slice_idx, fixed_seed, is_anomaly = self.examples[idx]

        with h5py.File(file_path, "r") as f:
            kspace_slice = f["kspace"][slice_idx]
            target_image = f["reconstruction_rss"][slice_idx]
            max_val = f.attrs.get("max", 1.0)

        current_seed = fixed_seed if self.deterministic_masks else None

        # Dispatch logic based on the required model format
        if self.model_type == "varnet":
            return self._prepare_varnet_data(kspace_slice, target_image, current_seed)
        elif self.model_type == "unet":
            return self._prepare_unet_data(
                kspace_slice, target_image, max_val, current_seed
            )
        elif self.model_type == "classifier":
            label_tensor = torch.tensor(1.0 if is_anomaly else 0.0)

            # Using the same input format as U-Net (real-valued, cropped images)
            data_dict = self._prepare_unet_data(
                kspace_slice, target_image, max_val, current_seed
            )

            # Ground truth and the label.
            return data_dict["target"], label_tensor

        elif self.model_type == "end_to_end":
            label_tensor = torch.tensor(1.0 if is_anomaly else 0.0)

            unet_data = self._prepare_unet_data(
                kspace_slice, target_image, max_val, current_seed
            )

            data_dict = {
                "file_name": file_path.name,
                "slice_idx": slice_idx,
                "target": unet_data["target"],
                "label": label_tensor,
            }

            if self.recon_model == "unet":
                data_dict["unet_input"] = unet_data["input_image"]

            elif self.recon_model == "varnet":
                varnet_data = self._prepare_varnet_data(
                    kspace_slice, target_image, current_seed
                )
                data_dict["varnet_kspace"] = varnet_data["masked_kspace"]
                data_dict["varnet_mask"] = varnet_data["mask"]
                data_dict["varnet_num_low_freq"] = varnet_data["num_low_frequencies"]

            return data_dict
        else:
            raise ValueError(f"Unknown model type: {self.model_type}")

    def _prepare_varnet_data(
        self,
        kspace_slice: np.ndarray,
        target_image: np.ndarray,
        current_seed: int | None,
    ) -> dict[str, torch.Tensor]:
        """Prepare k-space and masks for VarNet.

        Args:
            kspace_slice: The k-space data slice, expected shape (coils, h, w).
            target_image: The target image, expected shape (h, w).
            current_seed: Seed for the random number generator used to determine the
                starting  offset of the equispaced mask. If None, a random offset is
                generated on the fly (used for training). If an int, the offset is
                deterministic (used for consistent validation and testing).

        Returns:
            dict[str, torch.Tensor]:
            - "masked_kspace": shape (coils, h, w, 2) with real/imag as last dim
            - "mask": shape (1, 1, w, 1)
            - "num_low_frequencies": scalar
            - "target": shape (h, w)
        """
        kspace_torch = to_tensor(kspace_slice)  # shape: (coils, h, w, 2)

        mask, num_low_freq = generate_mask(
            shape=kspace_torch.shape,
            acceleration=self.acceleration,
            center_fraction=self.center_fraction,
            seed=current_seed,
        )

        masked_kspace = kspace_torch * mask

        zero_filled = fastmri.ifft2c(masked_kspace)
        zero_filled_abs = fastmri.complex_abs(zero_filled)
        zero_filled_rss = fastmri.rss(zero_filled_abs, dim=0)

        norm_factor = zero_filled_rss.max().item()
        norm_factor = norm_factor if norm_factor > 0 else 1.0

        return {
            "masked_kspace": masked_kspace / norm_factor,
            "mask": mask.bool(),
            "num_low_frequencies": torch.tensor(num_low_freq, dtype=torch.long),
            "target": torch.from_numpy(target_image).float() / norm_factor,
        }

    def _prepare_unet_data(
        self,
        kspace_slice: np.ndarray,
        target_image: np.ndarray,
        max_val: float,
        current_seed: int | None,
    ) -> dict[str, torch.Tensor]:
        """Prepare real-valued, cropped images for U-Net.

        Args:
            kspace_slice: The k-space data slice, expected shape (coils, h, w).
            target_image: The target image, expected shape (h, w).
            max_val: Normalization value for the images.
            current_seed: Seed for the random number generator used to determine the
                starting  offset of the equispaced mask. If None, a random offset is
                generated on the fly (used for training). If an int, the offset is
                deterministic (used for consistent validation and testing).

        Returns:
            dict[str, torch.Tensor]:
            - "input_image": shape (1, 320, 320), normalized and cropped input image.
            - "target": shape (1, 320, 320), normalized and cropped target image.
        """
        fixed_shape = (320, 320)

        input_image = simulate_undersampling(
            kspace_slice=kspace_slice,
            target_shape=fixed_shape,
            acceleration=self.acceleration,
            center_fraction=self.center_fraction,
            seed=current_seed,
        )
        target_image = center_crop_numpy(target_image, fixed_shape)

        max_val = max_val if max_val > 0 else input_image.max()
        input_image = input_image / max_val
        target_image = target_image / max_val

        input_tensor = torch.from_numpy(input_image).float().unsqueeze(0)
        target_tensor = torch.from_numpy(target_image).float().unsqueeze(0)

        return {"input_image": input_tensor, "target": target_tensor}
