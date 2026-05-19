"""Trainer class for fine-tuning classification model using Transfer Learning."""

import json
from pathlib import Path
from typing import Any

import numpy as np
import optuna
import torch
import torch.nn as nn
import torch.nn.functional as F  # noqa: N812
import torch.optim as optim
from sklearn.metrics import roc_auc_score, roc_curve
from torch.utils.data import DataLoader
from tqdm import tqdm

import wandb


class FocalLoss(nn.Module):
    """Focal Loss implementation for binary classification, adapted for PyTorch.

    It is designed to address class imbalance by down-weighting easy examples and
    focusing training on hard negatives.
    """

    def __init__(
        self, alpha: float = 0.25, gamma: float = 2.0, reduction: str = "mean"
    ):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Calculate the Focal Loss between `inputs` and `targets`.

        Args:
            inputs: Raw logits from the model (before sigmoid), shape (N, 1).
            targets: Binary labels (0 or 1), shape (N, 1).
        """
        # Standard Binary Cross-Entropy Loss (BCE) per sample
        bce_loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction="none")

        # Calculate the probability of the true class
        pt = torch.exp(-bce_loss)

        # Calculate the Focal Loss
        focal_loss = self.alpha * (1 - pt) ** self.gamma * bce_loss

        if self.reduction == "mean":
            return focal_loss.mean()
        elif self.reduction == "sum":
            return focal_loss.sum()
        else:
            return focal_loss


class ClassifierTrainer:
    """Trainer class for fine-tuning classification model using Transfer Learning."""

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        config: dict[str, Any],
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
        save_dir: str = "checkpoints/classifier",
    ):
        """Initialize the trainer.

        Args:
            model: The Transfer Learning ResNet model.
            train_loader: DataLoader for the training set.
            val_loader: DataLoader for the validation set.
            config: Configuration dictionary for the trainer.
            device: Computing device.
            save_dir: Directory to save the best model weights.
        """
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config
        self.device = device
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)

        self.criterion = FocalLoss(
            alpha=self.config["focal_alpha"], gamma=self.config["focal_gamma"]
        )

        # Parameter groups with differential learning rates directly from the model
        param_groups = self.model.get_optimizer_param_groups(
            lr=self.config["learning_rate"]
        )

        self.optimizer = optim.AdamW(
            param_groups,
            weight_decay=self.config["weight_decay"],
        )

        config_path = self.save_dir / "config.json"
        config_path.parent.mkdir(parents=True, exist_ok=True)
        with open(config_path, "w") as f:
            json.dump(self.config, f, indent=4)

        wandb.watch(self.model, criterion=self.criterion, log="all", log_freq=10)

    def train_epoch(self) -> float:
        """Run one training epoch."""
        self.model.train()
        total_loss = 0.0

        progress_bar = tqdm(self.train_loader, desc="Training", leave=False)
        for images, labels in progress_bar:
            images = images.to(self.device, dtype=torch.float32)
            labels = labels.to(self.device, dtype=torch.float32).view(-1, 1)

            self.optimizer.zero_grad()
            logits = self.model(images)

            loss = self.criterion(logits, labels)
            loss.backward()
            self.optimizer.step()

            total_loss += loss.item()
            progress_bar.set_postfix({"loss": f"{loss.item():.4f}"})

        return total_loss / len(self.train_loader)

    @torch.no_grad()
    def validate(self) -> tuple[float, float, float]:
        """Run validation and return average loss, ROC AUC, and optimal threshold."""
        self.model.eval()
        total_loss = 0.0

        all_labels = []
        all_probs = []

        progress_bar = tqdm(self.val_loader, desc="Validating", leave=False)
        for images, labels in progress_bar:
            images = images.to(self.device, dtype=torch.float32)
            labels = labels.to(self.device, dtype=torch.float32).view(-1, 1)

            logits = self.model(images)
            loss = self.criterion(logits, labels)
            total_loss += loss.item()

            probs = torch.sigmoid(logits)

            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())

        avg_loss = total_loss / len(self.val_loader)

        # Safeguard for NaN values in predictions
        if np.isnan(all_probs).any():
            roc_auc = 0.5
            optimal_threshold = 0.5
        else:
            # ROC AUC
            roc_auc = roc_auc_score(all_labels, all_probs)

            # Calculate optimal threshold using Youden method
            fpr, tpr, thresholds = roc_curve(all_labels, all_probs)
            optimal_idx = np.argmax(tpr - fpr)
            optimal_threshold = float(thresholds[optimal_idx])

        return avg_loss, roc_auc, optimal_threshold

    def fit(self, epochs: int, patience: int = 5, trial: optuna.Trial = None) -> float:
        """Train the model with early stopping, W&B logging.

        Returns:
            float: The best validation ROC AUC achieved during training.
        """
        best_val_roc_auc = 0.0
        epochs_without_improvement = 0

        for epoch in range(1, epochs + 1):
            train_loss = self.train_epoch()
            val_loss, val_roc_auc, optimal_threshold = self.validate()

            msg = (
                f"Epoch {epoch}/{epochs} |"
                f"Train Loss: {train_loss:.4f} | "
                f"Val Loss: {val_loss:.4f} | "
                f"Val ROC AUC: {val_roc_auc:.4f} | "
                f"Youden Threshold: {optimal_threshold:.4f}"
            )
            print(msg)

            wandb.log(
                {
                    "epoch": epoch,
                    "train/loss": train_loss,
                    "val/loss": val_loss,
                    "val/roc_auc": val_roc_auc,
                    "val/optimal_threshold": optimal_threshold,
                    "learning_rate": self.optimizer.param_groups[0]["lr"],
                }
            )

            # --- Optuna Integration ---
            if trial is not None:
                trial.report(val_roc_auc, epoch)
                if trial.should_prune():
                    raise optuna.exceptions.TrialPruned()

            # --- Early Stopping based on ROC AUC ---
            if val_roc_auc > best_val_roc_auc:
                best_val_roc_auc = val_roc_auc
                epochs_without_improvement = 0

                save_path = self.save_dir / "best_model.pth"
                torch.save(self.model.state_dict(), save_path)

                self.config["optimal_threshold"] = optimal_threshold
                config_path = self.save_dir / "config.json"
                with open(config_path, "w") as f:
                    json.dump(self.config, f, indent=4)

                print(f"ROC AUC improved. Saved to {save_path}")
            else:
                epochs_without_improvement += 1
                if epochs_without_improvement >= patience:
                    print("Early stopping triggered.")
                    break

        return best_val_roc_auc
