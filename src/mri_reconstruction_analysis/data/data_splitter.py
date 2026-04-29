"""Data splitting logic for MRI reconstruction analysis.

This module provides functionality to create train, validation and test splits from a
directory of .h5 files, using stratification based on contrast type and health status.
It also supports optional subsetting of the dataset for faster experimentation.
The resulting splits are saved in a JSON file.
"""

import json
from pathlib import Path

import numpy as np
import polars as pl
from sklearn.model_selection import StratifiedGroupKFold

from mri_reconstruction_analysis.const import SEED, AllowedContrast


def create_data_splits(
    data_dir: Path,
    annotations_file: Path,
    output_file: Path,
    target_contrast: AllowedContrast,
    test_size: float = 0.2,
    val_size: float = 0.2,
    subset_fraction: float = 1.0,
) -> tuple[int, int, int]:
    """Create a data splits for train, validation and test sets.

    Scans the directory, reads annotations from CSV to create super-classes,
    optionally reduces the dataset size, performs a stratified split,
    and saves the result to a JSON file. Missing annotations imply a normal scan.

    Args:
        data_dir: Directory containing .h5 MRI data files.
        annotations_file: Path to CSV file with disease/lesion labels.
        output_file: Path where the JSON file will be saved.
        target_contrast: Specific contrast to filter by (e.g., 'AXFLAIR').
            If 'all', uses all contrasts.
        test_size: Fraction of data to use for test split.
        val_size: Fraction of data to use for the validation split.
        subset_fraction: Fraction of dataset to use for experimentation.

    Returns:
        tuple: (num_train, num_val, num_test) - counts of files in each split.
    """
    # Load the CSV annotations
    try:
        df = pl.read_csv(annotations_file)
    except Exception as e:
        raise RuntimeError(f"Failed to read CSV file {annotations_file}") from e

    # Identify which slices have artifacts
    artifact_labels = ["Motion artifact", "Possible artifact"]

    df_artifacts = df.filter(
        pl.col("label").is_in(artifact_labels) & pl.col("slice").is_not_null()
    )

    artifact_map: dict[str, set[int]] = {}
    for row in df_artifacts.iter_rows(named=True):
        fname = row["file"]
        slc = int(row["slice"])
        if fname not in artifact_map:
            artifact_map[fname] = set()
        artifact_map[fname].add(slc)

    # Anomalies (excluding normal and artifacts)
    normal_labels = ["Normal for age", "Normal variant"]
    anomaly_files = set(
        df.filter(
            (~pl.col("label").is_in(normal_labels))
            & (~pl.col("label").is_in(artifact_labels))
        )["file"].to_list()
    )

    files = []
    patient_ids = []
    stratification_classes = []
    artifact_slices_list = []

    # === Collect metadata from .h5 files ===
    for file_path in data_dir.glob("*.h5"):
        file_name = file_path.stem  # Filename without extension

        # Extract contrast and patient ID from the filename structure
        parts = file_name.split("_")
        try:
            contrast_type = parts[2]
            patient_id = parts[4]
        except IndexError as e:
            raise RuntimeError(
                f"Warning: File {file_name} does not match the expected format."
            ) from e

        # Skip files that do not match the requested contrast (if specified)
        if target_contrast != "all" and contrast_type != target_contrast:
            continue

        # Determine health status for stratification
        health_status = "Anomaly" if file_name in anomaly_files else "Normal"

        files.append(file_path.name)
        patient_ids.append(patient_id)

        # Check if this file has any artifact annotations and store the slice indices
        corrupted_slices = artifact_map.get(file_name, set())
        artifact_slices_list.append(list(corrupted_slices))

        # Create the Super-Class for stratification
        super_class = f"{contrast_type}_{health_status}"
        stratification_classes.append(super_class)

    # Check if we have any files after filtering
    if not files:
        raise ValueError(
            f"No files found for the specified contrast ({target_contrast})."
        )

    files = np.array(files)
    patient_ids = np.array(patient_ids)
    stratification_classes = np.array(stratification_classes)
    artifact_slices_arr = np.array(artifact_slices_list, dtype=object)

    print(f"Dataset summary: {len(files)} files.")
    unique_classes, counts = np.unique(stratification_classes, return_counts=True)
    for c, count in zip(unique_classes, counts, strict=True):
        print(f" - {c}: {count} files")

    # === Subset Reduction (Optional) ===
    if subset_fraction < 1.0:
        n_splits_subset = max(2, int(round(1.0 / subset_fraction)))
        sgkf_subset = StratifiedGroupKFold(
            n_splits=n_splits_subset, shuffle=True, random_state=SEED
        )
        dummy_x = np.zeros(len(files))

        _, subset_idx = next(
            sgkf_subset.split(X=dummy_x, y=stratification_classes, groups=patient_ids)
        )

        files = files[subset_idx]
        patient_ids = patient_ids[subset_idx]
        stratification_classes = stratification_classes[subset_idx]
        artifact_slices_arr = artifact_slices_arr[subset_idx]

    # === Test Split ===
    n_splits_test = max(2, int(round(1.0 / test_size)))
    sgkf_test = StratifiedGroupKFold(
        n_splits=n_splits_test, shuffle=True, random_state=SEED
    )
    dummy_x = np.zeros(len(files))

    train_val_idx, test_idx = next(
        sgkf_test.split(X=dummy_x, y=stratification_classes, groups=patient_ids)
    )

    # === Extract Validation Set from Train_Val ===
    relative_val_size = val_size / (1.0 - test_size)
    n_splits_val = max(2, int(round(1.0 / relative_val_size)))
    sgkf_val = StratifiedGroupKFold(
        n_splits=n_splits_val, shuffle=True, random_state=SEED
    )

    files_tv = files[train_val_idx]
    patients_tv = patient_ids[train_val_idx]
    classes_tv = stratification_classes[train_val_idx]
    artifacts_tv = artifact_slices_arr[train_val_idx]
    dummy_x_tv = np.zeros(len(files_tv))

    train_idx_rel, val_idx_rel = next(
        sgkf_val.split(X=dummy_x_tv, y=classes_tv, groups=patients_tv)
    )

    def format_split(
        indices: np.ndarray,
        f_arr: np.ndarray,
        c_arr: np.ndarray,
        p_arr: np.ndarray,
        art_arr: np.ndarray,
    ) -> list[dict[str, any]]:
        """Format the output as list of dicts.

        Args:
            indices: Array of indices to include in this split.
            f_arr: Array of filenames corresponding to all data.
            c_arr: Array of super-classes corresponding to all data.
            p_arr: Array of patient IDs corresponding to all data.
            art_arr: Array of lists containing artifact slice indices for each file.

        Returns:
            list[dict]: dictionary with keys "file", "super_class", "patient_id",
                "artifact_slices".
        """
        return [
            {
                "file": str(f_arr[i]),
                "super_class": str(c_arr[i]),
                "patient_id": str(p_arr[i]),
                "artifact_slices": [int(x) for x in art_arr[i]],
            }
            for i in indices
        ]

    # === Save to JSON file ===
    split_dict = {
        "train": format_split(
            train_idx_rel, files_tv, classes_tv, patients_tv, artifacts_tv
        ),
        "val": format_split(
            val_idx_rel, files_tv, classes_tv, patients_tv, artifacts_tv
        ),
        "test": format_split(
            test_idx, files, stratification_classes, patient_ids, artifact_slices_arr
        ),
    }

    with open(output_file, "w") as f:
        json.dump(split_dict, f, indent=4)

    return len(split_dict["train"]), len(split_dict["val"]), len(split_dict["test"])
