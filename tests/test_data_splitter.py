import json
from pathlib import Path

import pytest

from mri_reconstruction_analysis.data_handle.data_splitter import create_data_manifest


@pytest.fixture
def mock_dataset(tmp_path: Path) -> tuple[Path, Path]:
    """Create a temporary directory with dummy .h5 files and a CSV annotation file."""
    data_dir = tmp_path / "data"
    data_dir.mkdir()

    # Create dummy .h5 files representing different contrasts and patients
    dummy_files = [
        "file_brain_AXFLAIR_200_1001.h5",  # Will be Abnormal
        "file_brain_AXFLAIR_200_1002.h5",  # Will be Normal (explicit in CSV)
        "file_brain_AXFLAIR_200_1003.h5",  # Will be Normal (missing in CSV)
        "file_brain_AXFLAIR_200_1004.h5",
        "file_brain_AXT1_200_1005.h5",  # Will be Abnormal
        "file_brain_AXT1_200_1006.h5",
        "file_brain_AXT1_200_1007.h5",
        "file_brain_AXT1_200_1008.h5",
    ]

    for file_name in dummy_files:
        (data_dir / file_name).touch()

    # Create a dummy CSV annotation file
    csv_path = tmp_path / "annotations.csv"
    csv_content = (
        "file,slice,label\n"
        "file_brain_AXFLAIR_200_1001,0,Mass\n"
        "file_brain_AXFLAIR_200_1002,0,Normal for age\n"
        "file_brain_AXT1_200_1005,5,Edema\n"
    )
    csv_path.write_text(csv_content)

    return data_dir, csv_path


def test_create_data_manifest_full_dataset(
    mock_dataset: tuple[Path, Path], tmp_path: Path
):
    """Test generating a full split without subsetting."""
    data_dir, csv_path = mock_dataset
    output_json = tmp_path / "manifest.json"

    train_count, test_count = create_data_manifest(
        data_dir=data_dir,
        annotations_file=csv_path,
        output_file=output_json,
        test_size=0.5,
        subset_fraction=1.0,
    )

    assert train_count > 0
    assert test_count > 0
    assert train_count + test_count == 8  # Total files created in fixture

    assert output_json.exists()

    with open(output_json, "r") as f:
        manifest = json.load(f)

    assert "train_val" in manifest
    assert "test" in manifest
    assert len(manifest["train_val"]) == train_count
    assert len(manifest["test"]) == test_count

    train_set = set(manifest["train_val"])
    test_set = set(manifest["test"])
    assert len(train_set.intersection(test_set)) == 0


def test_create_data_manifest_subset_fraction(
    mock_dataset: tuple[Path, Path], tmp_path: Path
):
    """Test if subset_fraction successfully reduces the total number of files."""
    data_dir, csv_path = mock_dataset
    output_json = tmp_path / "manifest_subset.json"

    train_count, test_count = create_data_manifest(
        data_dir=data_dir,
        annotations_file=csv_path,
        output_file=output_json,
        test_size=0.5,
        subset_fraction=0.5,
    )

    total_files_used = train_count + test_count
    assert total_files_used < 8
    assert total_files_used > 0


def test_create_data_manifest_invalid_csv_path(tmp_path: Path):
    """Test if a clear RuntimeError is raised when the CSV file is missing."""
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    bad_csv_path = tmp_path / "does_not_exist.csv"
    output_json = tmp_path / "out.json"

    with pytest.raises(RuntimeError, match="Failed to read CSV file"):
        create_data_manifest(
            data_dir=data_dir,
            annotations_file=bad_csv_path,
            output_file=output_json,
        )


def test_create_data_manifest_invalid_filename_format(tmp_path: Path):
    """Test if an error is raised when an .h5 file has a bad naming convention."""
    data_dir = tmp_path / "data"
    data_dir.mkdir()

    # Missing underscores, will fail the parts[2] / parts[4] indexing
    (data_dir / "badfileformat.h5").touch()

    csv_path = tmp_path / "dummy.csv"
    csv_path.write_text("file,label\nbadfileformat,Mass\n")
    output_json = tmp_path / "out.json"

    with pytest.raises(RuntimeError, match="does not match the expected format"):
        create_data_manifest(
            data_dir=data_dir,
            annotations_file=csv_path,
            output_file=output_json,
        )


def test_create_data_manifest_stratification_proportions(tmp_path: Path):
    """Test if the generated splits perfectly preserve the class proportions.

    Validate by generating a perfectly balanced dummy dataset: 40 files total.
    4 distinct "Super-Classes", 10 files each.
    """
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    csv_path = tmp_path / "annotations.csv"

    csv_content = "file,slice,label\n"

    expected_classes = {
        "AXFLAIR_Abnormal": [],
        "AXFLAIR_Normal": [],
        "AXT1_Abnormal": [],
        "AXT1_Normal": [],
    }

    for i in range(40):
        patient_id = 1000 + i

        if i < 10:
            contrast = "AXFLAIR"
            status = "Abnormal"
            label = "Mass"
        elif i < 20:
            contrast = "AXFLAIR"
            status = "Normal"
            label = "Normal for age"
        elif i < 30:
            contrast = "AXT1"
            status = "Abnormal"
            label = "Edema"
        else:
            contrast = "AXT1"
            status = "Normal"
            label = "Normal for age"

        file_name_no_ext = f"file_brain_{contrast}_200_{patient_id}"
        file_name = f"{file_name_no_ext}.h5"

        (data_dir / file_name).touch()

        csv_content += f"{file_name_no_ext},0,{label}\n"

        super_class = f"{contrast}_{status}"
        expected_classes[super_class].append(file_name)

    csv_path.write_text(csv_content)
    output_json = tmp_path / "stratified_manifest.json"

    # Execute the split
    # With 40 files and test_size=0.2 (20%), the test set should get exactly 8 files.
    # Because of stratification, it MUST be exactly 2 files from each of the 4 classes.
    train_count, test_count = create_data_manifest(
        data_dir=data_dir,
        annotations_file=csv_path,
        output_file=output_json,
        test_size=0.2,
        subset_fraction=1.0,
    )

    assert train_count == 32
    assert test_count == 8

    # Load the resulting manifest
    with open(output_json, "r") as f:
        manifest = json.load(f)

    # Helper function to identify the super-class of a given filename
    def get_super_class(fname: str) -> str:
        for cls_name, files_list in expected_classes.items():
            if fname in files_list:
                return cls_name
        return "Unknown"

    # Count class occurrences in the Test set
    test_distribution = {}
    for fname in manifest["test"]:
        cls_name = get_super_class(fname)
        test_distribution[cls_name] = test_distribution.get(cls_name, 0) + 1

    # Count class occurrences in the Train/Val set
    train_distribution = {}
    for fname in manifest["train_val"]:
        cls_name = get_super_class(fname)
        train_distribution[cls_name] = train_distribution.get(cls_name, 0) + 1

    # Assert that proportions are perfectly preserved
    for cls_name in expected_classes.keys():
        # Exactly 2 files (20% of 10) in the test set for each class
        assert test_distribution.get(cls_name, 0) == 2, (
            f"Stratification failed: Expected exactly 2 test files for {cls_name}"
        )

        # Exactly 8 files (80% of 10) in the train set for each class
        assert train_distribution.get(cls_name, 0) == 8, (
            f"Stratification failed: Expected exactly 8 train files for {cls_name}"
        )
