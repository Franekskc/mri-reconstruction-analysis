"""The command-line interface for the MRI Reconstruction Analysis project."""

from enum import Enum
from pathlib import Path

import typer

from mri_reconstruction_analysis.const import DATA_DIR

app = typer.Typer(
    help="Main command-line tool for MRI image analysis and reconstruction."
)


class ModelType(str, Enum):
    """Enumeration for selecting the model type in CLI commands."""

    unet = "unet"
    varnet = "varnet"


@app.command()
def train(
    model: ModelType = typer.Option(..., help="Type of model to train."),
    data_dir: Path = typer.Option(
        DATA_DIR, help="Path to the training data directory."
    ),
    epochs: int = typer.Option(5, help="Number of training epochs."),
    batch_size: int = typer.Option(1, help="Batch size per training step."),
    acceleration: int = typer.Option(4, help="Acceleration factor for undersampling."),
):
    """Start the training process for the selected model on MRI data."""
    typer.secho(
        f"Starting training for model: {model.value.upper()}", fg=typer.colors.GREEN
    )
    typer.secho(
        f"Data: {data_dir} | Epochs: {epochs} | Batch: {batch_size}",
        fg=typer.colors.GREEN,
    )

    if model == ModelType.varnet:
        typer.secho("Executing VarNet training logic...", fg=typer.colors.GREEN)
    elif model == ModelType.unet:
        typer.secho("Executing U-Net training logic...", fg=typer.colors.GREEN)


@app.command()
def evaluate(
    model: ModelType = typer.Option(..., help="Type of the evaluated model."),
    weights_path: Path = typer.Option(
        ..., help="Path to the .pth file containing model weights."
    ),
    data_dir: Path = typer.Option(
        DATA_DIR, help="Path to the testing data directory."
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
        DATA_DIR, help="Path to the data directory to draw a sample from."
    ),
):
    """Generate and displays a reconstruction comparison for a single image."""
    typer.secho("Generating visualization...", fg=typer.colors.GREEN)
    typer.secho(f"Loading weights from: {weights_path}", fg=typer.colors.GREEN)
    typer.secho(f"Using data from: {data_dir}", fg=typer.colors.GREEN)


if __name__ == "__main__":
    app()
