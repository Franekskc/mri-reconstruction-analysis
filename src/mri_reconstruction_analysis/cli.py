"""""Command-line interface for MRI reconstruction analysis."""

from enum import Enum
from pathlib import Path

import typer

from mri_reconstruction_analysis.classification.cli_classif import app as classif_app
from mri_reconstruction_analysis.reconstruction.cli_recon import app as recon_app
from mri_reconstruction_analysis.const import (
    ANNOTATIONS_FILE,
    DATA_DIR,
    MRI_FILES_DIR,
    AllowedContrast,
)
from mri_reconstruction_analysis.data.data_splitter import create_data_splits

app = typer.Typer(
    help="Main command-line tool for MRI image analysis, reconstruction, and classification."  # noqa: E501
)

app.add_typer(recon_app, name="recon", help="Commands related to image RECONSTRUCTION.")
app.add_typer(
    classif_app, name="classif", help="Commands related to anomaly CLASSIFICATION."
)


class AllowedFraction(float, Enum):
    """Enumeration for allowed subset fractions to prevent K-Fold math errors."""

    p10 = 0.1
    p20 = 0.2
    p25 = 0.25
    p50 = 0.5
    full = 1.0


@app.command()
def generate_split(
    contrast: AllowedContrast = typer.Option(
        ...,
        "--contrast",
        "-c",
        help="Filter dataset by a specific contrast type. "
        "Use 'all' to include all contrasts.",
    ),
    annotation_file: Path = typer.Option(
        ANNOTATIONS_FILE, help="Path to the CSV annotation file."
    ),
    data_dir: Path = typer.Option(
        MRI_FILES_DIR, help="Path to the directory with .h5 files."
    ),
    output_file: Path = typer.Option(
        None, help="Output JSON splits file name. Sets automatically if not provided."
    ),
    test_size: float = typer.Option(
        0.2, help="Fraction of data for the final test vault."
    ),
    val_size: float = typer.Option(
        0.2, help="Fraction of data for the validation set."
    ),
    subset_fraction: AllowedFraction = typer.Option(
        AllowedFraction.full,
        help="Fraction of TOTAL data to use for tuning/development.",
    ),
):
    """Generate a reproducible, stratified train/test split (JSON)."""
    typer.secho(f"Target contrast selected: {contrast}", fg=typer.colors.CYAN)
    typer.secho(f"Analyzing dataset in: {data_dir}", fg=typer.colors.CYAN)

    # Extract the raw float value from the Enum
    fraction_value = subset_fraction.value

    # Automatically generate an output filename if it isn't provided
    if output_file is None:
        output_file = DATA_DIR / f"data_split_{contrast}_{subset_fraction.name}.json"

    try:
        train_count, val_count, test_count = create_data_splits(
            data_dir=data_dir,
            annotations_file=annotation_file,
            output_file=output_file,
            target_contrast=contrast,
            test_size=test_size,
            val_size=val_size,
            subset_fraction=fraction_value,
        )

        typer.secho(
            f"Split successfully generated and saved to {output_file}",
            fg=typer.colors.GREEN,
            bold=True,
        )
        typer.secho(f" -> Train samples: {train_count}", fg=typer.colors.GREEN)
        typer.secho(f" -> Validation samples: {val_count}", fg=typer.colors.GREEN)
        typer.secho(f" -> Test samples: {test_count}", fg=typer.colors.GREEN)

    except Exception as e:
        typer.secho(f"Error generating split: {str(e)}", fg=typer.colors.RED, bold=True)
        raise typer.Exit(code=1) from e


@app.command()
def evaluate(
    weights_path: Path = typer.Option(
        ..., help="Path to the .pth file containing model weights."
    ),
    data_dir: Path = typer.Option(
        MRI_FILES_DIR, help="Path to the testing data directory."
    ),
):
    """Evaluate a trained model and calculates metrics."""
    typer.secho(
        f"Evaluating model using weights from: {weights_path}",
        fg=typer.colors.GREEN,
    )
    typer.secho(f"Testing data: {data_dir}", fg=typer.colors.GREEN)


if __name__ == "__main__":
    app()
