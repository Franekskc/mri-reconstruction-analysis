"""Constants used across the project."""

import datetime
from pathlib import Path
from typing import Literal

SEED = 42

DATA_DIR = Path("data")
MRI_FILES_DIR = DATA_DIR / "files"
ANNOTATIONS_FILE = DATA_DIR / "annotations" / "brain.csv"
BASE_SAVE_DIR = Path("checkpoints")
TRAIN_CONFIG_FILE = Path("src/mri_reconstruction_analysis/train/train_config.yaml")
TIMESTAMP = datetime.datetime.now(tz=datetime.UTC).strftime("%Y-%m-%d_%H-%M-%S")

AllowedContrast = Literal["AXFLAIR", "AXT1", "AXT1POST", "all"]
