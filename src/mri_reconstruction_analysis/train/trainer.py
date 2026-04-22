import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from fastmri.data.transforms import center_crop
from fastmri.models import Unet, VarNet
from sklearn.model_selection import GroupKFold
from torch.utils.data import DataLoader, SubsetRandomSampler
from tqdm import tqdm

from mri_reconstruction_analysis.data.dataset import MRIDataset
from mri_reconstruction_analysis.train.early_stopping import EarlyStopping


class MRITrainer:
    """A trainer class capable of handling K-Fold validation for different models."""

    def __init__(self, config: dict):
        self.config = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.criterion = nn.L1Loss()

    def _initialize_model(self):
        """Factory method to initialize the correct architecture."""
        model_type = self.config["model_type"]
        if model_type == "varnet":
            model = VarNet(
                num_cascades=8, sens_chans=8, sens_pools=4, chans=18, pools=4
            )
        elif model_type == "unet":
            model = Unet(in_chans=1, out_chans=1, chans=32, num_pool_layers=4)
            pass
        else:
            raise ValueError(f"Unsupported model: {model_type}")

        return model.to(self.device)

    def _forward_pass(self, model, batch):
        """Handle differences in model inputs dynamically."""
        model_type = self.config["model_type"]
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

    def train_kfold(self):
        """Execute the Group K-Fold cross-validation training loop."""
        # === Load dataset via split file ===
        dataset = MRIDataset(
            data_dir=self.config["data_dir"],
            split_file=self.config["split_file"],
            split_key="train_val",
            model_type=self.config["model_type"],
            acceleration=self.config["acceleration"],
        )

        gkf = GroupKFold(n_splits=self.config["k_folds"])
        fold_results = {}
        dummy_X = np.zeros(len(dataset))  # noqa: N806

        for fold, (train_ids, val_ids) in enumerate(
            gkf.split(X=dummy_X, groups=dataset.groups)
        ):
            print(f"\n{'=' * 20} FOLD {fold + 1}/{self.config['k_folds']} {'=' * 20}")

            train_loader = DataLoader(
                dataset,
                batch_size=self.config["batch_size"],
                sampler=SubsetRandomSampler(train_ids),
            )
            val_loader = DataLoader(
                dataset,
                batch_size=self.config["batch_size"],
                sampler=SubsetRandomSampler(val_ids),
            )

            model = self._initialize_model()
            optimizer = optim.Adam(model.parameters(), lr=0.0003)
            early_stopper = EarlyStopping(self.config["model_type"], patience=5, fold_idx=fold + 1)

            global_step = 0

            for epoch in range(self.config["epochs"]):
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
                    loss = self.criterion(outputs, targets)

                    loss.backward()
                    optimizer.step()

                    train_loss += loss.item()
                    progress_bar.set_postfix(
                        {"loss": f"{train_loss / (progress_bar.n + 1):.4f}"}
                    )

                    # Inline Validation Logic
                    if global_step % self.config["validation_interval"] == 0:
                        val_loss = self._validate(model, val_loader)
                        early_stopper(val_loss, model, epoch + 1, global_step)
                        if early_stopper.early_stop:
                            break

                if early_stopper.early_stop:
                    print("Early Stopping triggered!")
                    break

            fold_results[fold] = early_stopper.best_loss

        print(f"\nAverage Validation Loss: {np.mean(list(fold_results.values())):.4f}")

    def _validate(self, model, val_loader):
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch in val_loader:
                outputs, targets = self._forward_pass(model, batch)
                val_loss += self.criterion(outputs, targets).item()
        model.train()
        return val_loss / len(val_loader)
