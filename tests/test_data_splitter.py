"""Unit tests for the MRI data splitting logic."""

import json
from pathlib import Path

import pytest

from mri_reconstruction_analysis.data.data_splitter import create_data_splits


@pytest.fixture
def mock_mri_data(tmp_path: Path) -> tuple[Path, Path]:
    """Generate a diverse dummy dataset for splitting and stratification tests.

    Creates 40 dummy .h5 files spanning 2 contrasts (AXT1, AXFLAIR),
    multiple patients, and a CSV with anomalies, artifacts, and study_level flags.
    """
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    csv_path = tmp_path / "annotations.csv"

    csv_content = "file,slice,label,study_level\n"

    for i in range(1, 41):
        contrast = "AXFLAIR" if i <= 20 else "AXT1"
        patient_id = 1000 + i
        file_name_no_ext = f"file_brain_{contrast}_200_{patient_id}"
        file_name = f"{file_name_no_ext}.h5"

        (data_dir / file_name).touch()

        if i == 4:
            # Study-level Pathology
            csv_content += f"{file_name_no_ext},,Mass,Yes\n"
        elif i == 5:
            # Study-level Artifact
            csv_content += f"{file_name_no_ext},,Motion artifact,Yes\n"
        elif i % 4 == 0:
            # Slice-level Pathology
            csv_content += f"{file_name_no_ext},12,Mass,No\n"
        elif i % 5 == 0:
            # Slice-level Artifact
            csv_content += f"{file_name_no_ext},5,Motion artifact,No\n"
        else:
            # Normal scan
            csv_content += f"{file_name_no_ext},0,Normal for age,No\n"

    csv_path.write_text(csv_content)
    return data_dir, csv_path


def test_create_data_splits_basic_flow_and_counts(
    mock_mri_data: tuple[Path, Path], tmp_path: Path
):
    """Test the golden path: successfully generating splits and returning correct counts."""
    data_dir, csv_path = mock_mri_data
    output_json = tmp_path / "manifest.json"

    train_c, val_c, test_c = create_data_splits(
        data_dir=data_dir,
        annotations_file=csv_path,
        output_file=output_json,
        target_contrast="all",
        test_size=0.2,
        val_size=0.2,
        subset_fraction=1.0,
    )

    total_files = train_c + val_c + test_c
    assert total_files == 40, "All files should be included when subset_fraction is 1.0"
    assert train_c > 0 and val_c > 0 and test_c > 0, "All splits must contain data"
    assert output_json.exists(), "Manifest JSON file was not created"


def test_create_data_splits_patient_leakage(
    mock_mri_data: tuple[Path, Path], tmp_path: Path
):
    """Ensure strictly no data leakage of patients between Train, Val, and Test splits."""
    data_dir, csv_path = mock_mri_data
    output_json = tmp_path / "manifest.json"

    create_data_splits(
        data_dir=data_dir,
        annotations_file=csv_path,
        output_file=output_json,
        target_contrast="all",
    )

    with open(output_json, "r") as f:
        manifest = json.load(f)

    train_patients = {record["patient_id"] for record in manifest["train"]}
    val_patients = {record["patient_id"] for record in manifest["val"]}
    test_patients = {record["patient_id"] for record in manifest["test"]}

    assert not train_patients.intersection(val_patients), (
        "Leakage between Train and Val"
    )
    assert not train_patients.intersection(test_patients), (
        "Leakage between Train and Test"
    )
    assert not val_patients.intersection(test_patients), "Leakage between Val and Test"


def test_create_data_splits_contrast_filtering(
    mock_mri_data: tuple[Path, Path], tmp_path: Path
):
    """Test if providing a specific target_contrast properly filters the dataset."""
    data_dir, csv_path = mock_mri_data
    output_json = tmp_path / "manifest_filtered.json"

    train_c, val_c, test_c = create_data_splits(
        data_dir=data_dir,
        annotations_file=csv_path,
        output_file=output_json,
        target_contrast="AXFLAIR",
    )

    total_files = train_c + val_c + test_c
    assert total_files == 20, "Only half of the files should be AXFLAIR"

    with open(output_json, "r") as f:
        manifest = json.load(f)

    for split_key in ["train", "val", "test"]:
        for record in manifest[split_key]:
            assert "AXFLAIR" in record["file"], "Found non-AXFLAIR file in output"


def test_create_data_splits_subset_fraction(
    mock_mri_data: tuple[Path, Path], tmp_path: Path
):
    """Test if reducing the subset_fraction properly shrinks the dataset."""
    data_dir, csv_path = mock_mri_data
    output_json = tmp_path / "manifest_subset.json"

    train_c, val_c, test_c = create_data_splits(
        data_dir=data_dir,
        annotations_file=csv_path,
        output_file=output_json,
        target_contrast="all",
        subset_fraction=0.5,
    )

    total_files = train_c + val_c + test_c
    assert total_files < 40, "Subset fraction did not reduce the dataset size"
    assert total_files > 0, "Subset fraction removed all data"


def test_create_data_splits_json_schema(
    mock_mri_data: tuple[Path, Path], tmp_path: Path
):
    """Test if the generated JSON strictly follows expected types (No ndarray issues)."""
    data_dir, csv_path = mock_mri_data
    output_json = tmp_path / "manifest_schema.json"

    create_data_splits(
        data_dir=data_dir,
        annotations_file=csv_path,
        output_file=output_json,
        target_contrast="all",
    )

    with open(output_json, "r") as f:
        manifest = json.load(f)

    record = manifest["train"][0]

    assert isinstance(record["file"], str)
    assert isinstance(record["patient_id"], str)
    assert isinstance(record["super_class"], str)
    assert isinstance(record["artifact_slices"], list), "Artifact slices must be a list"

    assert isinstance(record["anomaly_slices"], list), "Anomaly slices must be a list"
    assert isinstance(record["has_study_level_artifact"], bool), "Must be a boolean"
    assert isinstance(record["has_study_level_anomaly"], bool), "Must be a boolean"


def test_create_data_splits_error_handling(tmp_path: Path):
    """Test standard exceptions for bad inputs."""
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    bad_csv_path = tmp_path / "missing.csv"
    output_json = tmp_path / "out.json"

    with pytest.raises(RuntimeError, match="Failed to read CSV file"):
        create_data_splits(
            data_dir=data_dir,
            annotations_file=bad_csv_path,
            output_file=output_json,
            target_contrast="all",
        )

    csv_path = tmp_path / "dummy.csv"
    csv_path.write_text("file,slice,label,study_level\n")

    with pytest.raises(ValueError, match="No files found for the specified contrast"):
        create_data_splits(
            data_dir=data_dir,
            annotations_file=csv_path,
            output_file=output_json,
            target_contrast="NONEXISTENT",
        )

    (data_dir / "badfilename.h5").touch()
    with pytest.raises(RuntimeError, match="does not match the expected format"):
        create_data_splits(
            data_dir=data_dir,
            annotations_file=csv_path,
            output_file=output_json,
            target_contrast="all",
        )