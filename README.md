# MRI Reconstruction Analysis

A Python project for training and evaluating MRI reconstruction models and downstream anomaly classifiers on fastMRI-style data. The repository combines undersampled k-space reconstruction, data splitting, model tuning, and end-to-end evaluation to study how reconstruction quality affects classification performance.

This README documents the committed project structure and the workflows that are currently part of the repository.

## Overview

The project is organized around two main research pipelines:

- Reconstruction pipeline: trains MRI reconstruction models such as UNet, VarNet, and Pix2Pix on accelerated, undersampled data.
- Classification pipeline: fine-tunes transfer-learning classifiers on reconstructed images to detect anomalies.
- End-to-end evaluation: compares how reconstruction quality changes downstream classification outcomes.

The code is centered around the Typer CLI entry point exposed in `pyproject.toml`:

- `cli` → main entry point for dataset generation, reconstruction, classification, and evaluation scripts

## Repository structure

```text
.
├── .github/
│   └── workflows/
├── data/
│   ├── annotations/
│   ├── files/
│   └── ... split JSON files
├── scripts/
│   ├── compare_config.yaml
│   ├── compare_reconstructions.py
├── src/
│   └── mri_reconstruction_analysis/
│       ├── __init__.py
│       ├── cli.py
│       ├── const.py
│       ├── train_config.yaml
│       ├── classification/
│       │   ├── cli_classif.py
│       │   └── train/
│       ├── data/
│       │   ├── data_splitter.py
│       │   ├── data_utils.py
│       │   └── dataset.py
│       ├── reconstruction/
│       │   ├── cli_recon.py
│       │   ├── metrics.py
│       │   └── train/
│       ├── e2e_eval.py
│       └── ...
├── tests/
│   ├── test_data_splitter.py
│   ├── test_data_utils.py
│   └── test_mask_visualization.png
├── .python-version
├── LICENSE
├── pyproject.toml
├── README.md
├── uv.lock
└── ...
```

## Main components

### 1. Data pipeline

The dataset and split logic are implemented in:

- `src/mri_reconstruction_analysis/data/data_splitter.py`
- `src/mri_reconstruction_analysis/data/dataset.py`
- `src/mri_reconstruction_analysis/data/data_utils.py`

The project expects MRI data in `.h5` format under the `data/files` directory and annotation metadata in `data/annotations/brain.csv`.

The split generator creates JSON files such as:

- `data/data_split_AXT1_full.json`
- `data/data_split_AXT1_p25.json`

These files are used by reconstruction and classification training.

### 2. Reconstruction models

The reconstruction CLI is implemented in:

- `src/mri_reconstruction_analysis/reconstruction/cli_recon.py`

Supported model families include:

- UNet
- VarNet
- Pix2Pix

The project uses a shared configuration file at:

- `src/mri_reconstruction_analysis/train_config.yaml`

This base config is extended at runtime with values such as:

- selected model
- loss type
- split file
- data directory
- experiment name

### 3. Classification models

The downstream classifier workflow is implemented in:

- `src/mri_reconstruction_analysis/classification/cli_classif.py`
- `src/mri_reconstruction_analysis/classification/train/classifier_model.py`
- `src/mri_reconstruction_analysis/classification/train/trainer.py`

It supports transfer-learning classifiers based on common backbones such as:

- ResNet-18
- ResNet-34
- ResNet-50
- EfficientNet-B0

### 4. End-to-end evaluation

The end-to-end evaluation flow is implemented in:

- `src/mri_reconstruction_analysis/e2e_eval.py`

It evaluates:

- ground truth classification performance
- undersampled noisy-input baseline performance
- each reconstruction model against the same classifier
- image-quality metrics such as SSIM, NMSE, RLNE, NCC, and HFEN

### 5. Comparison script

The repository also includes a configurable comparison script for visual inspection of reconstruction outputs:

- `scripts/compare_reconstructions.py`
- `scripts/compare_config.yaml`

This script loads one or more model checkpoint directories, compares reconstructions against a selected ground-truth slice, and plots the baseline, predictions, and target image side by side.

## Installation

This project uses `uv` and Python 3.13 as declared in `pyproject.toml`.

1. **Install `uv`** (if not already installed):
   ```powershell
   powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
   ```

2. **Sync Dependencies**:
   ```powershell
   uv sync
   ```

## Usage

The application is exposed as the CLI command `cli`.

```bash
uv run cli --help
```

## Typical workflows

### Generate a dataset split

```bash
uv run cli generate-split \
  --contrast AXT1 \
  --subset-fraction p25
```

This creates a reproducible train/validation/test JSON split based on contrast and pathology metadata.

### Train a reconstruction model

```bash
uv run cli recon train \
  --model unet \
  --loss-type l1 \
  --split-file data_split_AXT1_full.json
```

Available model choices include `unet`, `varnet`, and `pix2pix`.

### Tune a reconstruction model with Optuna

```bash
uv run cli recon tune \
  --model unet \
  --loss-type l1 \
  --split-file data_split_AXT1_full.json \
  --n-trials 20
```

### Train a downstream classifier

```bash
uv run cli classif train --model resnet18 --split-file data_split_AXT1_full.json
```

### Run end-to-end evaluation

```bash
uv run cli evaluate
  --classif-weights checkpoints/classifier_resnet18_transfer/best_model.pth
  --recon-checkpoints-dir checkpoints
  --data-dir data/files
  --split-file data_split_AXT1_full.json
  --annotations-path data/annotations/brain.csv
  --batch-size 16
  --output-csv end_to_end_evaluation.csv
```

## Reconstruction comparison script

The comparison CLI can be launched directly with the example config:

```bash
python scripts/compare_reconstructions.py --config scripts/compare_config.yaml
```

It supports overriding config values from the command line, including the selected checkpoint directories, data directory, split file, acceleration factor, and slice index.

Example overrides:

```bash
python scripts/compare_reconstructions.py
  --data-dir data/files
  --split-file data/data_split_AXT1_full.json
  --split-key test
  --acceleration 4
  --slice-index 4
  --trial-dir checkpoints/custom_recon/unet_3_arithmetic_no_hfen
  --output results/reconstruction_comparison.png
  --no-show
```

## Configuration files

Key configuration files in the project:

- `src/mri_reconstruction_analysis/train_config.yaml` — base reconstruction training configuration
- `scripts/compare_config.yaml` — example configuration for reconstruction comparison
- `data/*.json` — train/validation/test split definitions

## Outputs and artifacts

The project writes its results to directories such as:

- `checkpoints/` — trained models and saved experiment outputs
- `data/` — data split JSONs and annotations
- `results/` — optional evaluation or visualization outputs

## Testing

The repository includes unit tests in `tests/` for dataset splitting and data utilities.

```bash
uv run pytest
```

## Quality checks

```bash
uv run ruff check .
```

## License

This project is licensed under the MIT License. See `LICENSE` for details.
