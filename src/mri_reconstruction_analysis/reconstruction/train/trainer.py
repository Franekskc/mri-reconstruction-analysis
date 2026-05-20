"""Trainer class for MRI reconstruction models."""

from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import yaml
from fastmri.data.transforms import center_crop
from fastmri.models import Unet, VarNet
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import DataLoader, SubsetRandomSampler
from tqdm.auto import tqdm

import wandb
from mri_reconstruction_analysis.const import BASE_SAVE_DIR
from mri_reconstruction_analysis.data.dataset import MRIDataset
from mri_reconstruction_analysis.reconstruction.metrics import (
    HFENLoss,
    NCCLoss,
    NMSELoss,
    RLNELoss,
    SSIMLoss,
)
from mri_reconstruction_analysis.reconstruction.train.early_stopping import (
    EarlyStopping,
)


class MRITrainer:
    """A trainer class capable of handling K-Fold validation for different models."""

    loss_fn: nn.Module
    """Type of loss function used for training."""

    def __init__(self, config: dict[str, dict[str, Any]]) -> None:
        self.config = config
        """Configuration dictionary containing experiment settings."""
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        """The device (CPU or CUDA) used for computation."""
        self.active_model: str = self.config["active_model"]
        """The model architecture to train."""

        self.train_cfg = self.config["training"]
        """Training-related configuration parameters."""
        self.mri_cfg = self.config["mri_params"]
        """MRI-data-related configuration parameters."""

        msg = f"Model '{self.active_model}' not found in config under 'models' section."
        if self.active_model not in self.config["models"]:
            raise ValueError(msg)
        self.model_cfg: dict[str, Any] = self.config["models"][self.active_model]
        """Model-specific configuration parameters."""

        # === Loss function selection ===
        criterion = self.config["loss_type"]
        if criterion == "mse":
            self.loss_fn = nn.MSELoss()
        elif criterion == "l1":
            self.loss_fn = nn.L1Loss()
        elif criterion == "nmse":
            self.loss_fn = NMSELoss()
        elif criterion == "rlne":
            self.loss_fn = RLNELoss()
        elif criterion == "hfen":
            self.loss_fn = HFENLoss()
        elif criterion == "ncc":
            self.loss_fn = NCCLoss()
        elif criterion == "ssim":
            self.loss_fn = SSIMLoss()
        else:
            raise ValueError(f"Unsupported criterion: {criterion}")

        # === Create a dedicated experiment directory ===
        exp_name: str = self.config["experiment_name"]
        self.experiment_dir = BASE_SAVE_DIR / exp_name
        """Directory for saving checkpoints and configs."""
        self.experiment_dir.mkdir(parents=True, exist_ok=True)

        # === Dump the configuration ===
        config_save_path = self.experiment_dir / "config.yaml"
        with open(config_save_path, "w") as f:
            yaml.dump(self.config, f, default_flow_style=False)
        print(f"Experiment configuration saved to: {config_save_path}")

    def _initialize_model(self):
        """Return the initialized model using parameters from the config.

        Model parameters are loaded from the 'models' section for the active model.

        Returns:
            nn.Module: The initialized PyTorch model moved to the computation device.

        Raises:
            ValueError: If the active model is missing in the config or is unsupported.
        """
        model_params: dict[str, Any] = self.model_cfg.get("model_specific", {}).copy()

        if self.active_model == "varnet":
            model = VarNet(**model_params)
        elif self.active_model == "unet":
            model = Unet(**model_params)
        else:
            raise ValueError(f"Unsupported model: {self.active_model}")

        return model.to(self.device)

    def _forward_pass(
        self, model: nn.Module, batch: dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Handle differences in model inputs dynamically.

        Args:
            model: The PyTorch model to evaluate.
            batch: A dictionary containing the batch data
                tensors (e.g., 'masked_kspace', 'mask', 'target' or 'input_image').

        Returns:
            tuple[torch.Tensor, torch.Tensor]: A tuple containing the model's output
                predictions and the spatially aligned ground truth targets.
        """
        targets = batch["target"].to(self.device)

        if self.active_model == "varnet":
            masked_kspace = batch["masked_kspace"].to(self.device)
            mask = batch["mask"].to(self.device)
            num_low_freq = batch["num_low_frequencies"].to(self.device)
            outputs = model(masked_kspace, mask, num_low_freq)

        elif self.active_model == "unet":
            inputs = batch["input_image"].to(self.device)
            outputs = model(inputs)

        # FastMRI models output raw shapes, align them with target
        outputs = center_crop(outputs, targets.shape[-2:])
        return outputs, targets

    def train(self) -> float:
        """Execute the training process.

        Dynamically switches between Standard Hold-out (Train/Val) and Stratified Group
        K-Fold Cross-Validation based on YAML configuration.

        Returns:
            float: The validation loss (or average validation loss if CV is used).
        """
        use_cv = self.train_cfg["use_cross_validation"]

        # Initialize Weights & Biases run
        wandb.init(
            project="mri-reconstruction",
            name=self.config["experiment_name"],
            config=self.config,
            reinit="finish_previous",  # for Optuna
        )

        safe_batch_size = self.model_cfg["batch_size"]
        if self.active_model == "varnet" and safe_batch_size > 1:
            print(
                "\nWARNING: VarNet model does not support batch_size > 1 "
                "due to a variable number of coils. "
                f"Overriding from {safe_batch_size} to 1."
            )
            safe_batch_size = 1

        if not use_cv:
            print(f"\n{'=' * 20} STANDARD TRAINING (HOLD-OUT) {'=' * 20}")

            train_dataset = MRIDataset(
                data_dir=Path(self.config["data_dir"]),
                model_type=self.config["active_model"],
                split_file=Path(self.config["split_file"]),
                split_key="train",
                acceleration=self.mri_cfg["acceleration"],
                center_fraction=self.mri_cfg["center_fraction"],
                use_artifacts=False,  # exclude artifacts for reconstruction
            )

            val_dataset = MRIDataset(
                data_dir=Path(self.config["data_dir"]),
                model_type=self.config["active_model"],
                split_file=Path(self.config["split_file"]),
                split_key="val",
                acceleration=self.mri_cfg["acceleration"],
                center_fraction=self.mri_cfg["center_fraction"],
                use_artifacts=False,  # exclude artifacts for reconstruction
            )

            train_loader = DataLoader(
                train_dataset, batch_size=safe_batch_size, shuffle=True
            )
            val_loader = DataLoader(
                val_dataset, batch_size=safe_batch_size, shuffle=False
            )

            best_loss = self._run_single_fold(
                fold=1, train_loader=train_loader, val_loader=val_loader
            )
            print(f"\nFinal Validation Loss: {best_loss:.4f}")
            wandb.finish()
            return best_loss

        else:
            print(f"\n{'=' * 20} STRATIFIED K-FOLD CROSS-VALIDATION {'=' * 20}")

            train_dataset = MRIDataset(
                data_dir=Path(self.config["data_dir"]),
                model_type=self.config["active_model"],
                split_file=Path(self.config["split_file"]),
                split_key="train_val",
                acceleration=self.mri_cfg["acceleration"],
                center_fraction=self.mri_cfg["center_fraction"],
                use_artifacts=False,  # exclude artifacts for reconstruction
            )

            val_dataset = MRIDataset(
                data_dir=Path(self.config["data_dir"]),
                model_type=self.config["active_model"],
                split_file=Path(self.config["split_file"]),
                split_key="train_val",
                acceleration=self.mri_cfg["acceleration"],
                center_fraction=self.mri_cfg["center_fraction"],
                use_artifacts=False,  # exclude artifacts for reconstruction
            )

            val_dataset.deterministic_masks = True

            k_folds: int = self.train_cfg["k_folds"]
            sgkf = StratifiedGroupKFold(n_splits=k_folds)
            fold_results = {}
            dummy_X = np.zeros(len(train_dataset))  # noqa: N806

            for fold, (train_ids, val_ids) in enumerate(
                sgkf.split(
                    X=dummy_X, y=train_dataset.labels, groups=train_dataset.groups
                )
            ):
                print(f"\n{'=' * 20} FOLD {fold + 1}/{k_folds} {'=' * 20}")

                train_loader = DataLoader(
                    train_dataset,
                    batch_size=safe_batch_size,
                    sampler=SubsetRandomSampler(train_ids),
                )
                val_loader = DataLoader(
                    val_dataset,
                    batch_size=safe_batch_size,
                    sampler=SubsetRandomSampler(val_ids),
                )

                best_loss = self._run_single_fold(
                    fold=fold + 1, train_loader=train_loader, val_loader=val_loader
                )
                fold_results[fold] = best_loss

            avg_loss = float(np.mean(list(fold_results.values())))
            print(f"\nAverage Validation Loss: {avg_loss:.4f}")
            wandb.log({"final_avg_val_loss": avg_loss})
            wandb.finish()
            return avg_loss

    def _run_single_fold(
        self, fold: int, train_loader: DataLoader, val_loader: DataLoader
    ) -> float:
        """Execute the training and validation loop for a single fold/split.

        Args:
            fold: The current fold index (used for checkpoint naming).
            train_loader: DataLoader for the training set.
            val_loader: DataLoader for the validation set.

        Returns:
            float: The best validation loss achieved during this run.
        """
        model = self._initialize_model()
        optimizer = optim.AdamW(
            model.parameters(),
            lr=self.model_cfg["learning_rate"],
            weight_decay=self.model_cfg["weight_decay"],
        )

        early_stopper = EarlyStopping(
            patience=self.train_cfg["early_stopping"]["patience"],
            min_delta=self.train_cfg["early_stopping"]["min_delta"],
            fold_idx=fold,
            model_name=self.config["active_model"],
            save_dir=self.experiment_dir,
        )

        global_step = 0

        for epoch in range(self.train_cfg["epochs"]):
            model.train()
            train_loss_sum = 0.0

            progress_bar = tqdm(train_loader, desc=f"Fold {fold} | Epoch {epoch + 1}")
            for batch in progress_bar:
                global_step += 1
                optimizer.zero_grad()

                outputs, targets = self._forward_pass(model, batch)
                loss = self.loss_fn(outputs, targets)

                loss.backward()
                optimizer.step()

                train_loss_sum += loss.item()
                progress_bar.set_postfix(
                    {"loss": f"{train_loss_sum / (progress_bar.n + 1):.4f}"}
                )

                # Inline Validation Logic
                if global_step % self.model_cfg["validation_interval"] == 0:
                    val_loss = self._validate(model, val_loader)

                    # Calculate average train loss up to this point in the epoch
                    current_train_loss = train_loss_sum / (progress_bar.n + 1)

                    # Send metrics to W&B Cloud
                    wandb.log(
                        {
                            f"val_loss_fold_{fold}": val_loss,
                            f"train_loss_fold_{fold}": current_train_loss,
                            "epoch": epoch + 1,
                            "global_step": global_step,
                        }
                    )

                    early_stopper(val_loss, model, epoch + 1, global_step)
                    if early_stopper.early_stop:
                        break

            if early_stopper.early_stop:
                print("Early Stopping triggered!")
                break

        # Safeguard to ensure a float is always returned
        return (
            float(early_stopper.best_loss)
            if early_stopper.best_loss is not None
            else float("inf")
        )

    def _validate(self, model: nn.Module, val_loader: DataLoader) -> float:
        """Perform a validation pass over the validation dataset.

        Args:
            model: The PyTorch model to evaluate.
            val_loader: The DataLoader providing validation batches.

        Returns:
            float: The average validation loss across all batches in the loader.
        """
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            val_progress = tqdm(val_loader, desc="Validation", leave=False)
            for batch in val_progress:
                outputs, targets = self._forward_pass(model, batch)
                loss = self.loss_fn(outputs, targets).item()
                val_loss += loss

                # Update the progress bar with the running average validation loss
                val_progress.set_postfix(
                    {"val_loss": f"{val_loss / (val_progress.n + 1):.4f}"}
                )
        model.train()
        return val_loss / len(val_loader)
