"""CLI commands for training and tuning classification models on MRI reconstructions."""

from enum import Enum
from pathlib import Path

import optuna
import typer
from optuna.pruners import MedianPruner
from torch.utils.data import DataLoader

import wandb
from mri_reconstruction_analysis.classification.train.classifier_model import (
    MRIAnomalyClassifierTransfer,
    create_dataloaders,
)
from mri_reconstruction_analysis.classification.train.trainer import ClassifierTrainer
from mri_reconstruction_analysis.const import DATA_DIR, MRI_FILES_DIR, TIMESTAMP
from mri_reconstruction_analysis.data.dataset import MRIDataset

app = typer.Typer(
    help="Tools for training and evaluating downstream classification models."
)


class ClassifierModelType(str, Enum):
    """Enumeration for selecting the backbone architecture in CLI commands."""

    resnet50 = "resnet50"
    resnet34 = "resnet34"
    resnet18 = "resnet18"


@app.command()
def train(
    model: ClassifierModelType = typer.Option(
        ..., help="Backbone architecture to fine-tune."
    ),
    split_file: str = typer.Option(
        "data_split_AXT1_full.json", help="Shared JSON data splits file."
    ),
    data_dir: Path = typer.Option(
        MRI_FILES_DIR, help="Path to the directory with MRI files."
    ),
    epochs: int = typer.Option(50, help="Number of epochs for fine-tuning."),
    batch_size: int = typer.Option(32, help="Batch size for training and validation."),
    learning_rate: float = typer.Option(
        1e-4, help="Learning rate for AdamW optimizer."
    ),
    weight_decay: float = typer.Option(1e-2, help="Weight decay for regularization."),
    patience: int = typer.Option(
        3, help="Early stopping patience (epochs without improvement)."
    ),
    use_artifacts: bool = typer.Option(
        True, help="Include scans with artifacts during training and validation."
    ),
):
    """Fine-tune a classification model to detect anomalies on reconstructed images."""
    typer.secho(
        f"Starting Transfer Learning for classifier: {model.value}",
        fg=typer.colors.CYAN,
    )

    split_file_path = DATA_DIR / split_file

    typer.echo(f"Loading data splits from {split_file_path}...")
    train_loader, val_loader, pos_weight = create_dataloaders(
        data_dir=data_dir,
        split_file=split_file_path,
        batch_size=batch_size,
        use_artifacts=use_artifacts,
    )

    typer.secho(
        f"Calculated pos_weight for BCE Loss: {pos_weight:.3f}", fg=typer.colors.YELLOW
    )

    training_config = {
        "architecture": model.value,
        "epochs": epochs,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "weight_decay": weight_decay,
        "patience": patience,
        "use_artifacts": use_artifacts,
        "focal_alpha": 0.75,
        "focal_gamma": 2.0,
        "dataset_split": str(DATA_DIR / split_file),
    }

    # Initialize W&B
    wandb.init(
        project="mri-classification",
        config=training_config,
    )

    # Initialize the Transfer Learning model
    typer.echo(f"Initializing {model.value} with Transfer Learning...")
    net = MRIAnomalyClassifierTransfer(model_name=model.value, num_classes=1)
    typer.echo("\nModel stats:")
    net.print_parameters_stats()

    # Initialize trainer
    trainer = ClassifierTrainer(
        model=net,
        train_loader=train_loader,
        val_loader=val_loader,
        config=training_config,
        save_dir=f"checkpoints/classifier_{model.value}_transfer",
    )

    # Start training
    typer.secho("Starting training loop...", fg=typer.colors.GREEN)
    trainer.fit(epochs=epochs, patience=patience)

    typer.secho("Training completed successfully!", fg=typer.colors.GREEN, bold=True)
    wandb.finish()


@app.command()
def tune(
    model: ClassifierModelType = typer.Option(
        ..., help="Backbone architecture to fine-tune."
    ),
    data_dir: Path = typer.Option(
        MRI_FILES_DIR, help="Directory with HDF5 fastMRI files."
    ),
    split_file: str = typer.Option(
        "data_split_AXT1_full.json", help="JSON splits file."
    ),
    n_trials: int = typer.Option(50, help="Number of Optuna trials to run."),
    max_epochs: int = typer.Option(50, help="Max epochs per trial."),
    num_workers: int = typer.Option(4, help="Number of workers for DataLoader."),
    use_artifacts: bool = typer.Option(True, help="Include scans with artifacts."),
):
    """Run Optuna HPO to find the best hyperparameters for the LoRA classifier."""
    typer.secho(
        "Starting Optuna Hyperparameter Optimization...",
        fg=typer.colors.MAGENTA,
        bold=True,
    )

    split_file_path = DATA_DIR / split_file

    # Load datasets
    typer.echo("Preparing Datasets...")
    train_dataset = MRIDataset(
        data_dir=Path(data_dir),
        model_type="classifier",
        split_file=Path(split_file_path),
        use_artifacts=use_artifacts,
        split_key="train",
    )

    val_dataset = MRIDataset(
        data_dir=Path(data_dir),
        model_type="classifier",
        split_file=Path(split_file_path),
        use_artifacts=use_artifacts,
        split_key="val",
    )

    def objective(trial: optuna.Trial) -> float:
        lr = trial.suggest_float("learning_rate", 1e-6, 1e-3, log=True)
        wd = trial.suggest_float("weight_decay", 1e-3, 1e-1, log=True)
        batch_size = trial.suggest_categorical("batch_size", [16, 32])

        # --- PARAMETRY FOCAL LOSS ---
        # alpha: 0.50 (balanced), 0.95 (strong focus on anomalies)
        focal_alpha = trial.suggest_float("focal_alpha", 0.50, 0.95)
        # gamma: 1.0 (close to BCE) to 4.0 (strong reduction of penalty for
        # easy negatives)
        focal_gamma = trial.suggest_float("focal_gamma", 1.0, 4.0)

        training_config = {
            "model": model.value,
            "batch_size": batch_size,
            "learning_rate": lr,
            "weight_decay": wd,
            "focal_alpha": focal_alpha,
            "focal_gamma": focal_gamma,
            "dataset_split": str(split_file_path),
            "use_artifacts": use_artifacts,
        }

        run = wandb.init(
            project="mri-optuna-tuning",
            name=f"trial_{trial.number}",
            reinit=True,
            config=training_config,
        )

        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True,
        )

        net = MRIAnomalyClassifierTransfer(model_name=model.value, num_classes=1)

        trainer = ClassifierTrainer(
            model=net,
            train_loader=train_loader,
            val_loader=val_loader,
            config=training_config,
            save_dir=f"checkpoints/optuna/{TIMESTAMP}/trial_{trial.number}",
        )

        try:
            best_roc_auc = trainer.fit(epochs=max_epochs, patience=4, trial=trial)
        finally:
            run.finish()

        return best_roc_auc

    study = optuna.create_study(
        direction="maximize",
        study_name="resnet-lora-tuning",
        pruner=MedianPruner(n_warmup_steps=3),
    )

    study.optimize(objective, n_trials=n_trials)

    typer.secho("\n--- OPTUNA TUNING FINISHED ---", fg=typer.colors.GREEN, bold=True)
    typer.echo(f"Number of finished trials: {len(study.trials)}")

    best_trial = study.best_trial
    typer.secho(f"Best Trial (ID: {best_trial.number}):", fg=typer.colors.YELLOW)
    typer.echo(f"  Validation ROC AUC: {best_trial.value:.4f}")
    typer.echo("  Best Hyperparameters:")
    for key, value in best_trial.params.items():
        typer.echo(f"    {key}: {value}")
