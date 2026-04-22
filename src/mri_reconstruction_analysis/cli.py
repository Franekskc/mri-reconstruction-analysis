"""The command-line interface for the MRI Reconstruction Analysis project."""

from enum import Enum
from pathlib import Path

import typer

from mri_reconstruction_analysis.const import ANNOTATIONS_FILE, DATA_DIR, MRI_FILES_DIR
from mri_reconstruction_analysis.data.data_splitter import create_data_splits
from mri_reconstruction_analysis.train.trainer import MRITrainer

app = typer.Typer(
    help="Main command-line tool for MRI image analysis and reconstruction."
)


class ModelType(str, Enum):
    """Enumeration for selecting the model type in CLI commands."""

    unet = "unet"
    varnet = "varnet"


class AllowedFraction(float, Enum):
    """Enumeration for allowed subset fractions to prevent K-Fold math errors."""

    p10 = 0.1
    p20 = 0.2
    p25 = 0.25
    p50 = 0.5
    full = 1.0


@app.command()
def generate_split(
    annotation_file: Path = typer.Option(
        ANNOTATIONS_FILE, help="Path to the CSV annotation file."
    ),
    data_dir: Path = typer.Option(
        MRI_FILES_DIR, help="Path to the directory with .h5 files."
    ),
    output_file: Path = typer.Option(None, help="Output JSON splits file name."),
    test_size: float = typer.Option(
        0.2, help="Fraction of data for the final test vault."
    ),
    subset_fraction: AllowedFraction = typer.Option(
        AllowedFraction.full,
        help="Fraction of TOTAL data to use for tuning/development.",
    ),
):
    """Generate a reproducible, stratified train/test split (JSON)."""
    typer.secho(f"Analyzing dataset in: {data_dir}", fg=typer.colors.CYAN)

    # Extract the raw float value from the Enum
    fraction_value = subset_fraction.value

    # Automatically generate an output filename if it isn't provided
    if output_file is None:
        output_file = DATA_DIR / f"data_split_{subset_fraction.name}.json"

    try:
        train_count, test_count = create_data_splits(
            data_dir=data_dir,
            annotations_file=annotation_file,
            output_file=output_file,
            test_size=test_size,
            subset_fraction=fraction_value,
        )

        typer.secho(
            f"Split successfully generated and saved to {output_file}",
            fg=typer.colors.GREEN,
            bold=True,
        )
        typer.secho(f" -> Train/Val samples: {train_count}", fg=typer.colors.GREEN)
        typer.secho(f" -> Hold-out Test samples: {test_count}", fg=typer.colors.GREEN)

    except Exception as e:
        typer.secho(f"Error generating split: {str(e)}", fg=typer.colors.RED, bold=True)
        raise typer.Exit(code=1) from e


@app.command()
def train(
    model: ModelType = typer.Option(..., help="Type of model to train."),
    split_file: str = typer.Option(
        "data_split_full.json", help="Name of the JSON data splits file."
    ),
    data_dir: Path = typer.Option(
        MRI_FILES_DIR, help="Path to the directory with MRI files."
    ),
    epochs: int = typer.Option(10, help="Number of training epochs."),
    batch_size: int = typer.Option(1, help="Batch size per training step."),
    acceleration: int = typer.Option(4, help="Acceleration factor for undersampling."),
):
    """Start the training process for the selected model on MRI data."""
    typer.secho(
        f"Starting training for model: {model.value.upper()}", fg=typer.colors.GREEN
    )
    split_file = DATA_DIR / split_file
    typer.secho(
        f"Data: {data_dir} | Epochs: {epochs} | Batch: {batch_size}",
        fg=typer.colors.GREEN,
    )
    config = {
        "model_type": model.value,
        "data_dir": data_dir,
        "split_file": split_file,
        "epochs": epochs,
        "batch_size": batch_size,
        "acceleration": acceleration,
        "k_folds": 5,
        "validation_interval": 200,
    }

    trainer = MRITrainer(config)
    trainer.train_kfold()


@app.command()
def evaluate(
    model: ModelType = typer.Option(..., help="Type of the evaluated model."),
    weights_path: Path = typer.Option(
        ..., help="Path to the .pth file containing model weights."
    ),
    data_dir: Path = typer.Option(
        MRI_FILES_DIR, help="Path to the testing data directory."
    ),
):
    """Evaluate a trained model and calculates metrics."""
    typer.secho(
        f"Evaluating {model.value.upper()} model using weights from: {weights_path}",
        fg=typer.colors.GREEN,
    )
    typer.secho(f"Testing data: {data_dir}", fg=typer.colors.GREEN)


@app.command()
def visualize(
    weights_path: Path = typer.Option(
        ..., help="Path to the .pth file containing model weights."
    ),
    data_dir: Path = typer.Option(
        MRI_FILES_DIR, help="Path to the data directory to draw a sample from."
    ),
):
    """Generate and displays a reconstruction comparison for a single image."""
    typer.secho("Generating visualization...", fg=typer.colors.GREEN)
    typer.secho(f"Loading weights from: {weights_path}", fg=typer.colors.GREEN)
    typer.secho(f"Using data from: {data_dir}", fg=typer.colors.GREEN)


if __name__ == "__main__":
    app()
