"""The command-line interface for the MRI Reconstruction Analysis project."""

import copy
from enum import Enum
from pathlib import Path

import optuna
import typer
import yaml

from mri_reconstruction_analysis.const import (
    DATA_DIR,
    MRI_FILES_DIR,
    TIMESTAMP,
    TRAIN_CONFIG_FILE,
)
from mri_reconstruction_analysis.reconstruction.train.pix2pix.p2p_trainer import (
    Pix2PixTrainer,
)
from mri_reconstruction_analysis.reconstruction.train.trainer import MRITrainer

app = typer.Typer(help="Main command-line tool for MRI image reconstruction.")


class ModelType(str, Enum):
    """Enumeration for selecting the model type in CLI commands."""

    unet = "unet"
    varnet = "varnet"
    pix2pix = "pix2pix"


class LossType(str, Enum):
    """Enumeration for supported loss functions."""

    mse = "mse"
    l1 = "l1"
    nmse = "nmse"
    rlne = "rlne"
    hfen = "hfen"
    ncc = "ncc"
    ssim = "ssim"


@app.command()
def train(
    model: ModelType = typer.Option(..., help="Type of model to train."),
    loss_type: LossType = typer.Option(
        ..., help="Loss function used in the model training."
    ),
    config_file: Path = typer.Option(
        TRAIN_CONFIG_FILE, help="Path to the main configuration YAML file."
    ),
    split_file: str = typer.Option(
        "data_split_AXT1_full.json", help="Name of the JSON data splits file."
    ),
    data_dir: Path = typer.Option(
        MRI_FILES_DIR, help="Path to the directory with MRI files."
    ),
):
    """Start the training process for the selected model on MRI data."""
    split_file = DATA_DIR / split_file

    typer.secho(
        f"Starting training for model: {model.value.upper()}", fg=typer.colors.CYAN
    )
    try:
        with open(config_file, "r") as f:
            config = yaml.safe_load(f)
    except Exception as e:
        typer.secho("Failed to load config file", fg=typer.colors.RED)
        raise typer.Exit(code=1) from e

    experiment_name = f"{model.value}_{TIMESTAMP}"
    typer.secho(f"Experiment ID: {experiment_name}", fg=typer.colors.CYAN)

    config["active_model"] = model.value
    config["experiment_name"] = experiment_name
    config["data_dir"] = str(data_dir)
    config["split_file"] = str(split_file)
    config["loss_type"] = loss_type.value

    if model.value == "pix2pix":
        trainer = Pix2PixTrainer(config)
    else:
        trainer = MRITrainer(config)

    trainer.train()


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


@app.command()
def tune(
    model: ModelType = typer.Option(..., help="Type of model to tune."),
    loss_type: LossType = typer.Option(
        ..., help="Loss function used in the model training."
    ),
    n_trials: int = typer.Option(20, help="Number of hyperparameter trials to run."),
    config_file: Path = typer.Option(
        TRAIN_CONFIG_FILE, help="Path to the main configuration YAML file."
    ),
    split_file: str = typer.Option(
        "data_split_AXT1_full.json", help="Name of the JSON data splits file."
    ),
    data_dir: Path = typer.Option(
        MRI_FILES_DIR, help="Path to the directory with MRI files."
    ),
):
    """Run an automated hyperparameter tuning search using Optuna."""
    split_path = DATA_DIR / split_file

    typer.secho(
        f"Starting Hyperparameter Tuning for: {model.value.upper()}",
        fg=typer.colors.MAGENTA,
        bold=True,
    )
    typer.secho(f"Trials requested: {n_trials}", fg=typer.colors.MAGENTA)

    # === Load the base configuration ===
    try:
        with open(config_file, "r") as f:
            base_config = yaml.safe_load(f)
    except Exception as e:
        typer.secho("Failed to load config file", fg=typer.colors.RED)
        raise typer.Exit(code=1) from e

    # === Define the objective function for Optuna ===
    def objective(trial: optuna.Trial) -> float:
        # Create a deep copy so trials don't overwrite each other's base settings
        trial_config = copy.deepcopy(base_config)

        # Inject standard CLI variables
        trial_config["active_model"] = model.value
        trial_config["loss_type"] = loss_type.value
        trial_config["data_dir"] = str(data_dir)
        trial_config["split_file"] = str(split_path)

        # Disable cross validation
        trial_config["training"]["use_cross_validation"] = False

        # Generate a unique experiment name for this specific trial
        trial_config["experiment_name"] = (
            f"tune_{model.value}_trial_{trial.number}_{TIMESTAMP}"
        )

        # === HYPERPARAMETER SEARCH SPACE ===
        lr = trial.suggest_float("learning_rate", 1e-5, 1e-2, log=True)
        weight_decay = trial.suggest_float("weight_decay", 1e-6, 1e-2, log=True)

        trial_config["models"][model.value]["learning_rate"] = lr

        if model.value == "varnet":
            cascades = trial.suggest_int("num_cascades", 4, 12, step=2)
            chans = trial.suggest_categorical("chans", [14, 18, 24])
            pools = trial.suggest_int("pools", 3, 4)
            batch_size = trial.suggest_categorical("batch_size", [1, 2])
            trial_config["models"]["varnet"]["num_cascades"] = cascades
            trial_config["models"]["varnet"]["model_specific"]["chans"] = chans
            trial_config["models"]["varnet"]["model_specific"]["pools"] = pools
            trial_config["models"][model.value]["weight_decay"] = weight_decay
        elif model.value == "unet":
            chans = trial.suggest_categorical("chans", [16, 32, 64])
            pools = trial.suggest_int("num_pool_layers", 3, 5)
            batch_size = trial.suggest_categorical("batch_size", [2, 4])

            trial_config["models"]["unet"]["model_specific"]["chans"] = chans
            trial_config["models"]["unet"]["model_specific"]["num_pool_layers"] = pools
            trial_config["models"][model.value]["weight_decay"] = weight_decay
        elif model.value == "pix2pix":
            batch_size = trial.suggest_categorical("batch_size", [1])
            lambda_pixel = trial.suggest_float("lambda_pixel", 10.0, 200.0)

            trial_config["models"]["pix2pix"]["lambda_pixel"] = lambda_pixel
            trial_config["models"][model.value]["batch_size"] = batch_size

        trial_config["models"][model.value]["batch_size"] = batch_size

        typer.secho(f"\n--- Starting Trial {trial.number} ---", fg=typer.colors.YELLOW)

        # ==========================================
        # DYNAMIC TRAINER INSTANTIATION
        # ==========================================
        if model.value == "pix2pix":
            trainer = Pix2PixTrainer(trial_config)
        else:
            trainer = MRITrainer(trial_config)

        try:
            val_loss = trainer.train()
            return val_loss
        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                typer.secho(
                    f"CUDA Out of Memory in Trial {trial.number}. Skipping parameters.",
                    fg=typer.colors.RED,
                )
                import torch

                torch.cuda.empty_cache()
                raise optuna.TrialPruned() from e
            else:
                raise e

    # === Create the study and run optimization ===
    study = optuna.create_study(direction="minimize")
    study.optimize(objective, n_trials=n_trials)

    # === Print the final results ===
    typer.secho(
        "\n=== HYPERPARAMETER TUNING COMPLETE ===", fg=typer.colors.GREEN, bold=True
    )
    typer.secho(f"Best Trial: #{study.best_trial.number}", fg=typer.colors.GREEN)
    typer.secho(f"Best Validation Loss: {study.best_value:.4f}", fg=typer.colors.GREEN)
    typer.secho("Best Parameters found:", fg=typer.colors.GREEN)
    for key, value in study.best_trial.params.items():
        typer.secho(f"  {key}: {value}", fg=typer.colors.GREEN)


if __name__ == "__main__":
    app()
