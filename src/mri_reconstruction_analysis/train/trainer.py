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
from sklearn.model_selection import GroupKFold
from torch.utils.data import DataLoader, SubsetRandomSampler
from tqdm.auto import tqdm

from mri_reconstruction_analysis.const import BASE_SAVE_DIR
from mri_reconstruction_analysis.data.dataset import MRIDataset
from mri_reconstruction_analysis.train.early_stopping import EarlyStopping


class MRITrainer:
    """A trainer class capable of handling K-Fold validation for different models."""

    loss_fn: nn.Module
    """Type of loss function used for training."""

    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config
        """Configuration dictionary containing experiment settings."""
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        """The device (CPU or CUDA) used for computation."""

        # === Loss function selection ===
        criterion = self.config["loss_type"]
        if criterion == "mse":
            self.loss_type = nn.MSELoss()
        elif criterion == "l1":
            self.loss_type = nn.L1Loss()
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
        active_model = self.config["active_model"]
        if active_model not in self.config["models"]:
            raise ValueError(
                f"Model '{active_model}' not found in config under 'models' section."
            )

        model_params = self.config["models"][active_model].copy()

        if active_model == "varnet":
            model = VarNet(**model_params)
        elif active_model == "unet":
            model = Unet(**model_params)
        else:
            raise ValueError(f"Unsupported model: {active_model}")

        return model.to(self.device)

    def _forward_pass(
        self, model: nn.Module, batch: dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Handle differences in model inputs dynamically.

        Args:
            model (nn.Module): The PyTorch model to evaluate.
            batch (dict[str, torch.Tensor]): A dictionary containing the batch data
                tensors (e.g., 'masked_kspace', 'mask', 'target' or 'input_image').

        Returns:
            tuple[torch.Tensor, torch.Tensor]: A tuple containing the model's output
                predictions and the spatially aligned ground truth targets.
        """
        model_type = self.config["active_model"]
        targets = batch["target"].to(self.device)

        if model_type == "varnet":
            masked_kspace = batch["masked_kspace"].to(self.device)
            mask = batch["mask"].to(self.device)
            num_low_freq = batch["num_low_frequencies"].to(self.device)
            outputs = model(masked_kspace, mask, num_low_freq)

        elif model_type == "unet":
            inputs = batch["input_image"].to(self.device)
            outputs = model(inputs)

        # FastMRI models output raw shapes, align them with target
        outputs = center_crop(outputs, targets.shape[-2:])
        return outputs, targets

    def train_kfold(self) -> float:
        """Execute the Group K-Fold cross-validation training loop.

        This method loads the dataset using the specified JSON split file, creates data
        loaders, initializes the model and optimizer, and runs the training loop with
        early stopping. It also supports a hyperparameter tuning mode that stops after
        the first fold.

        Returns:
            float: The average validation loss across all folds.
        """
        train_cfg: dict[str, Any] = self.config["training"]
        mri_cfg: dict[str, Any] = self.config["mri_params"]

        # === Load dataset via split file ===
        dataset = MRIDataset(
            data_dir=Path(self.config["data_dir"]),
            model_type=self.config["active_model"],
            split_file=Path(self.config["split_file"]),
            split_key="train_val",
            acceleration=mri_cfg["acceleration"],
            center_fraction=mri_cfg["center_fraction"],
        )

        k_folds: int = train_cfg["k_folds"]
        gkf = GroupKFold(n_splits=k_folds)
        fold_results = {}
        dummy_X = np.zeros(len(dataset))  # noqa: N806

        for fold, (train_ids, val_ids) in enumerate(
            gkf.split(X=dummy_X, groups=dataset.groups)
        ):
            print(f"\n{'=' * 20} FOLD {fold + 1}/{k_folds} {'=' * 20}")

            train_loader = DataLoader(
                dataset,
                batch_size=train_cfg["batch_size"],
                sampler=SubsetRandomSampler(train_ids),
            )
            val_loader = DataLoader(
                dataset,
                batch_size=train_cfg["batch_size"],
                sampler=SubsetRandomSampler(val_ids),
            )

            model = self._initialize_model()
            optimizer = optim.AdamW(
                model.parameters(),
                lr=train_cfg["learning_rate"],
                weight_decay=train_cfg["weight_decay"],
            )

            early_stopper = EarlyStopping(
                patience=train_cfg["early_stopping"]["patience"],
                min_delta=train_cfg["early_stopping"]["min_delta"],
                fold_idx=fold + 1,
                model_name=self.config["active_model"],
                save_dir=self.experiment_dir,
            )

            global_step = 0

            for epoch in range(train_cfg["epochs"]):
                model.train()
                train_loss = 0.0

                # Training Loop
                progress_bar = tqdm(
                    train_loader, desc=f"Fold {fold + 1} | Epoch {epoch + 1}"
                )
                for batch in progress_bar:
                    global_step += 1
                    optimizer.zero_grad()

                    outputs, targets = self._forward_pass(model, batch)
                    loss = self.loss_type(outputs, targets)

                    loss.backward()
                    optimizer.step()

                    train_loss += loss.item()
                    progress_bar.set_postfix(
                        {"loss": f"{train_loss / (progress_bar.n + 1):.4f}"}
                    )

                    # Inline Validation Logic
                    if global_step % train_cfg["validation_interval"] == 0:
                        val_loss = self._validate(model, val_loader)
                        early_stopper(val_loss, model, epoch + 1, global_step)
                        if early_stopper.early_stop:
                            break

                if early_stopper.early_stop:
                    print("Early Stopping triggered!")
                    break

            fold_results[fold] = early_stopper.best_loss

            # === HYPERPARAMETER TUNING MODE (Stop after first fold) ===
            if train_cfg.get("tune_mode", False):
                print("\n[Tune Mode] Stopping after Fold 1 to save time.")
                break

        print(f"\nAverage Validation Loss: {np.mean(list(fold_results.values())):.4f}")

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
                loss = self.loss_type(outputs, targets).item()
                val_loss += loss

                # Update the progress bar with the running average validation loss
                val_progress.set_postfix(
                    {"val_loss": f"{val_loss / (val_progress.n + 1):.4f}"}
                )
        model.train()
        return val_loss / len(val_loader)
