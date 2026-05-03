""""""

import typer
from pathlib import Path

from enum import Enum

app = typer.Typer(help="Tools for training and evaluating downstream classification models.")

class ClassifierModelType(str, Enum):
    resnet50 = "resnet50"

@app.command()
def train(
    model: ClassifierModelType = typer.Option(..., help="Backbone architecture to fine-tune."),
    split_file: str = typer.Option("data_split_AXT1_full.json", help="Shared JSON data splits file."),
    # Dodaj tu argumenty istotne TYLKO dla klasyfikatora, np. learning rate dla transfer learningu
    epochs: int = typer.Option(50, help="Number of epochs for fine-tuning."),
):
    """Fine-tune a classification model to detect anomalies on reconstructed images."""
    typer.secho(f"Starting finetuning for classifier: {model.value}", fg=typer.colors.CYAN)
    
    # Tutaj wywołasz swój nowy obiekt:
    # trainer = ClassifierTrainer(...)
    # trainer.train()

@app.command()
def tune(
    model: ClassifierModelType = typer.Option(..., help="Backbone architecture to tune."),
    n_trials: int = typer.Option(20, help="Number of Optuna trials."),
):
    """Run Optuna hyperparameter tuning specifically for the classifier."""
    typer.secho(f"Tuning hyperparameters for classifier: {model.value}", fg=typer.colors.MAGENTA)
    # Logika dla Optuny, która szuka optymalnego learning_rate czy weight_decay dla warstw FC (Fully Connected) klasyfikatora
    pass