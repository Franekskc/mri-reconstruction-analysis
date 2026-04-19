"""Data splitting logic for MRI reconstruction analysis.

This module provides functionality to create train/validation and test splits from a
directory of .h5 files, using stratification based on contrast type and health status.
It also supports optional subsetting of the dataset for faster experimentation.
The resulting splits are saved in a JSON file.
"""

import json
from pathlib import Path

import numpy as np
import polars as pl
from sklearn.model_selection import StratifiedGroupKFold

from mri_reconstruction_analysis.const import SEED


def create_data_splits(
    data_dir: Path,
    annotations_file: Path,
    output_file: Path,
    test_size: float = 0.2,
    subset_fraction: float = 1.0,
) -> tuple[int, int]:
    """Create a data split for train/validation and test splits.

    Scans the directory, reads annotations from CSV to create super-classes,
    optionally reduces the dataset size, performs a stratified split,
    and saves the result to a JSON file. Missing annotations imply a normal scan.

    Args:
        data_dir: Directory containing .h5 MRI data files.
        annotations_file: Path to CSV file with disease/lesion labels.
        output_file: Path where the JSON file will be saved.
        test_size: Fraction of data to use for test split.
        subset_fraction: Fraction of dataset to use for experimentation.

    Returns:
        tuple: (num_train_val, num_test) - counts of files in each split.
    """
    # Load the CSV annotations
    try:
        df = pl.read_csv(annotations_file)
    except Exception as e:
        raise RuntimeError(f"Failed to read CSV file {annotations_file}") from e

    # Set of all filenames that have ANY disease/lesion label.
    abnormal_files = set(
        df.filter(pl.col("label") != "Normal for age")["file"].to_list()
    )

    files = []
    patient_ids = []
    stratification_classes = []

    # === Collect metadata from .h5 files ===
    for file_path in data_dir.glob("*.h5"):
        file_name = file_path.stem  # Filename without extension

        files.append(file_path.name)

        # Extract contrast and patient ID from the filename structure
        parts = file_name.split("_")
        try:
            contrast_type = parts[2]
            patient_id = parts[4]
        except IndexError as e:
            raise RuntimeError(
                f"Warning: File {file_name} does not match the expected format."
            ) from e

        patient_ids.append(patient_id)

        health_status = "Abnormal" if file_name in abnormal_files else "Normal"

        # Create the Super-Class for stratification
        super_class = f"{contrast_type}_{health_status}"
        stratification_classes.append(super_class)

    files = np.array(files)
    patient_ids = np.array(patient_ids)
    stratification_classes = np.array(stratification_classes)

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

    # === Final Train/Test Split ===
    n_splits_test = max(2, int(round(1.0 / test_size)))
    sgkf_test = StratifiedGroupKFold(
        n_splits=n_splits_test, shuffle=True, random_state=SEED
    )
    dummy_x = np.zeros(len(files))

    train_val_idx, test_idx = next(
        sgkf_test.split(X=dummy_x, y=stratification_classes, groups=patient_ids)
    )

    # === Save to JSON file ===
    split_dict = {
        "train_val": files[train_val_idx].tolist(),
        "test": files[test_idx].tolist(),
    }

    with open(output_file, "w") as f:
        json.dump(split_dict, f, indent=4)

    return len(split_dict["train_val"]), len(split_dict["test"])
