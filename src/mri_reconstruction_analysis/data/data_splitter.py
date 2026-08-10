"""Data splitting logic for MRI reconstruction analysis.

This module provides functionality to create train, validation and test splits from a
directory of .h5 files, using stratification based on contrast type and health status.
It also supports optional subsetting of the dataset for faster experimentation.
The resulting splits are saved in a JSON file.
"""

import json
import logging
from pathlib import Path

import numpy as np
import polars as pl
from sklearn.model_selection import StratifiedGroupKFold

from mri_reconstruction_analysis.const import SEED, AllowedContrast

logger = logging.getLogger(__name__)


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

    # Identify labels
    artifact_labels = ["Motion artifact", "Possible artifact"]
    normal_labels = ["Normal for age", "Normal variant"]

    # --- PATHOLOGIES (Strictly biological diseases) ---
    # These drive the Stratification
    df_slice_pathologies = df.filter(
        (~pl.col("label").is_in(normal_labels))
        & (~pl.col("label").is_in(artifact_labels))
        & pl.col("study_level").eq("No")
    )
    pathology_map: dict[str, set[int]] = {}
    for row in df_slice_pathologies.iter_rows(named=True):
        fname = row["file"]
        pathology_map.setdefault(fname, set()).add(int(row["slice"]))

    study_level_pathologies = set(
        df.filter(
            (~pl.col("label").is_in(normal_labels))
            & (~pl.col("label").is_in(artifact_labels))
            & pl.col("study_level").eq("Yes")
        )["file"].to_list()
    )

    # --- ARTIFACTS (Technical issues) ---
    df_slice_artifacts = df.filter(
        pl.col("label").is_in(artifact_labels) & pl.col("study_level").eq("No")
    )
    artifact_map: dict[str, set[int]] = {}
    for row in df_slice_artifacts.iter_rows(named=True):
        fname = row["file"]
        artifact_map.setdefault(fname, set()).add(int(row["slice"]))

    study_level_artifacts = set(
        df.filter(
            pl.col("label").is_in(artifact_labels) & pl.col("study_level").eq("Yes")
        )["file"].to_list()
    )

    files = []
    patient_ids = []
    stratification_classes = []
    artifact_slices_list = []
    anomaly_slices_list = []
    study_art_flags = []
    study_anom_flags = []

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

        # ---------------------------------------------------------
        # STRATIFICATION LOGIC (Only pathology counts)
        # ---------------------------------------------------------
        has_clinical_pathology = (file_name in study_level_pathologies) or (
            file_name in pathology_map
        )
        health_status = "Pathology" if has_clinical_pathology else "Normal"
        super_class = f"{contrast_type}_{health_status}"

        # ---------------------------------------------------------
        # JSON DATA LOGIC
        # ---------------------------------------------------------
        path_slices = pathology_map.get(file_name, set())
        art_slices = artifact_map.get(file_name, set())

        # For the classifier, an anomaly is ANY slice with pathology OR artifact
        combined_anomaly_slices = path_slices.union(art_slices)

        # For global exclusion flags
        is_study_pathology = file_name in study_level_pathologies
        is_study_artifact = file_name in study_level_artifacts

        # If a scan has a global pathology OR global artifact, we can't use it for
        # slice-level classification training because we don't know WHERE the issue is.
        has_any_study_anomaly = is_study_pathology or is_study_artifact

        # Populate lists
        files.append(file_path.name)
        patient_ids.append(patient_id)
        stratification_classes.append(super_class)
        artifact_slices_list.append(list(art_slices))
        anomaly_slices_list.append(list(combined_anomaly_slices))
        study_art_flags.append(is_study_artifact)
        study_anom_flags.append(has_any_study_anomaly)

    # Check if we have any files after filtering
    if not files:
        raise ValueError(
            f"No files found for the specified contrast ({target_contrast})."
        )

    # Convert to numpy arrays for StratifiedGroupKFold indexing
    files = np.array(files)
    patient_ids = np.array(patient_ids)
    stratification_classes = np.array(stratification_classes)
    artifact_slices_arr = np.array(artifact_slices_list, dtype=object)
    anomaly_slices_arr = np.array(anomaly_slices_list, dtype=object)
    study_art_arr = np.array(study_art_flags, dtype=bool)
    study_anom_arr = np.array(study_anom_flags, dtype=bool)

    logger.info("Dataset summary: %s files.", len(files))
    unique_classes, counts = np.unique(stratification_classes, return_counts=True)
    for c, count in zip(unique_classes, counts, strict=True):
        logger.info(" - %s: %s files", c, count)

    # === Extract the global TEST split ===
    n_splits_test = max(2, int(round(1.0 / test_size)))
    sgkf_test = StratifiedGroupKFold(
        n_splits=n_splits_test, shuffle=True, random_state=SEED
    )
    dummy_x = np.zeros(len(files))

    train_val_idx, test_idx = next(
        sgkf_test.split(X=dummy_x, y=stratification_classes, groups=patient_ids)
    )

    # Isolate the Train/Val pool
    files_tv = files[train_val_idx]
    patients_tv = patient_ids[train_val_idx]
    classes_tv = stratification_classes[train_val_idx]
    artifacts_tv = artifact_slices_arr[train_val_idx]
    anomalies_tv = anomaly_slices_arr[train_val_idx]
    study_art_tv = study_art_arr[train_val_idx]
    study_anom_tv = study_anom_arr[train_val_idx]

    # === Subset reduction (applied only to the Train/Val pool) ===
    if subset_fraction < 1.0:
        n_splits_subset = max(2, int(round(1.0 / subset_fraction)))
        sgkf_subset = StratifiedGroupKFold(
            n_splits=n_splits_subset, shuffle=True, random_state=SEED
        )
        dummy_x_tv = np.zeros(len(files_tv))

        # Split the Train/Val pool to reduce its size
        _, subset_idx = next(
            sgkf_subset.split(X=dummy_x_tv, y=classes_tv, groups=patients_tv)
        )

        # Overwrite the Train/Val pool with the reduced subset
        files_tv = files_tv[subset_idx]
        patients_tv = patients_tv[subset_idx]
        classes_tv = classes_tv[subset_idx]
        artifacts_tv = artifacts_tv[subset_idx]
        anomalies_tv = anomalies_tv[subset_idx]
        study_art_tv = study_art_tv[subset_idx]
        study_anom_tv = study_anom_tv[subset_idx]

    # === Final train/val split ===
    # Calculate relative validation size from the remaining pool
    relative_val_size = val_size / (1.0 - test_size)
    n_splits_val = max(2, int(round(1.0 / relative_val_size)))
    sgkf_val = StratifiedGroupKFold(
        n_splits=n_splits_val, shuffle=True, random_state=SEED
    )
    dummy_x_tv_final = np.zeros(len(files_tv))

    train_idx_rel, val_idx_rel = next(
        sgkf_val.split(X=dummy_x_tv_final, y=classes_tv, groups=patients_tv)
    )

    def format_split(
        indices: np.ndarray,
        f_arr: np.ndarray,
        c_arr: np.ndarray,
        p_arr: np.ndarray,
        art_arr: np.ndarray,
        anom_arr: np.ndarray,
        study_art_arr: np.ndarray,
        study_anom_arr: np.ndarray,
    ) -> list[dict[str, any]]:
        """Format the output as list of dicts.

        Args:
            indices: Array of indices to include in this split.
            f_arr: Array of filenames corresponding to all data.
            c_arr: Array of super-classes corresponding to all data.
            p_arr: Array of patient IDs corresponding to all data.
            art_arr: Array of lists containing artifact slice indices.
            anom_arr: Array of lists containing combined anomaly slice indices.
            study_art_arr: Array of booleans for study-level artifacts.
            study_anom_arr: Array of booleans for study-level combined anomalies.

        Returns:
            list[dict]: structured dictionary for JSON output.
        """
        return [
            {
                "file": str(f_arr[i]),
                "super_class": str(c_arr[i]),
                "patient_id": str(p_arr[i]),
                "artifact_slices": [int(x) for x in art_arr[i]],
                "anomaly_slices": [int(x) for x in anom_arr[i]],
                "has_study_level_artifact": bool(study_art_arr[i]),
                "has_study_level_anomaly": bool(study_anom_arr[i]),
            }
            for i in indices
        ]

    # === Save to JSON file ===
    split_dict = {
        "train": format_split(
            train_idx_rel,
            files_tv,
            classes_tv,
            patients_tv,
            artifacts_tv,
            anomalies_tv,
            study_art_tv,
            study_anom_tv,
        ),
        "val": format_split(
            val_idx_rel,
            files_tv,
            classes_tv,
            patients_tv,
            artifacts_tv,
            anomalies_tv,
            study_art_tv,
            study_anom_tv,
        ),
        "test": format_split(
            test_idx,
            files,
            stratification_classes,
            patient_ids,
            artifact_slices_arr,
            anomaly_slices_arr,
            study_art_arr,
            study_anom_arr,
        ),
    }

    with open(output_file, "w") as f:
        json.dump(split_dict, f, indent=4)

    return len(split_dict["train"]), len(split_dict["val"]), len(split_dict["test"])
