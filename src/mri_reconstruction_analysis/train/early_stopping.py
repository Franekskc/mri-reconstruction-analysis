"""Early stopping mechanism to halt training when validation loss stops improving."""

from datetime import UTC, datetime
from pathlib import Path

import torch
import torch.nn as nn


class EarlyStopping:
    """Early stopping mechanism to halt training when val loss stops improving."""

    def __init__(
        self,
        model_name: str,
        fold_idx: int,
        patience: int = 5,
        min_delta: float = 0.0,
        save_dir: str | Path = "checkpoints",
    ) -> None:
        self.patience: int = patience
        """Number of steps to wait before stopping."""
        self.min_delta: float = min_delta
        """Minimum change in loss to qualify as an improvement."""
        self.counter: int = 0
        """Current count of steps without improvement."""
        self.best_loss: float | None = None
        """Best validation loss observed so far."""
        self.early_stop: bool = False
        """Flag indicating if training should be stopped."""

        self.fold_idx: int = fold_idx
        """Index of the current cross-validation fold."""
        self.model_name: str = model_name
        """Name of the model used for the checkpoint filename."""

        # Create a directory for checkpoints if it doesn't exist
        self.save_dir: Path = Path(save_dir)
        """Directory where model checkpoints are saved."""
        self.save_dir.mkdir(parents=True, exist_ok=True)

        # Unique timestamp
        self.timestamp: str = datetime.now(tz=UTC).strftime("%Y%m%d_%H%M%S")
        """Unique timestamp for the training run."""

        self.current_model_path: Path | None = None
        """Path to the currently saved best model."""

    def __call__(
        self, val_loss: float, model: nn.Module, epoch: int, step: int
    ) -> None:
        """Evaluate the validation loss and trigger early stopping if necessary.

        Args:
            val_loss: The validation loss from the current evaluation step.
            model: The PyTorch model to be saved if performance improves.
            epoch: The current training epoch.
            step: The current global training step.
        """
        if self.best_loss is None:
            self.best_loss = val_loss
            self.save_checkpoint(val_loss, model, epoch, step)

        elif val_loss > self.best_loss - self.min_delta:
            self.counter += 1
            counter_text = f"{self.counter}/{self.patience}"
            print(
                f"No improvement. Early stopping counter: {counter_text}"
            )
            if self.counter >= self.patience:
                self.early_stop = True

        else:
            self.best_loss = val_loss
            self.save_checkpoint(val_loss, model, epoch, step)
            self.counter = 0

    def save_checkpoint(
        self, val_loss: float, model: nn.Module, epoch: int, step: int
    ) -> None:
        """Remove the old checkpoint and save the new best model.

        Args:
            val_loss: The validation loss of the model being saved.
            model: The PyTorch model to be saved.
            epoch: The current training epoch.
            step: The current global training step.
        """
        # === Remove the old model if it exists ===
        if self.current_model_path is not None and self.current_model_path.exists():
            self.current_model_path.unlink()
            print(f"Removed old checkpoint: {self.current_model_path.name}")

        # === Generate a new dynamic filename with timestamp and model name ===
        new_filename = (
            f"{self.model_name}_fold{self.fold_idx}_{self.timestamp}"
            f"_ep{epoch}_step{step}_loss{val_loss:.4f}.pth"
        )
        new_path = self.save_dir / new_filename

        # === Save the new model and update the path ===
        print(f"Saving new best model: {new_filename}")
        torch.save(model.state_dict(), new_path)
        self.current_model_path = new_path
