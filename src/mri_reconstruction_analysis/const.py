"""Constants used across the project."""

from pathlib import Path

SEED = 42

DATA_DIR = Path("data")
MRI_FILES_DIR = DATA_DIR / "files"
ANNOTATIONS_FILE = DATA_DIR / "annotations" / "brain.csv"
