"""Trainer class for supervised Pix2Pix MRI reconstruction."""

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.optim as optim
import yaml
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

import wandb
from mri_reconstruction_analysis.const import BASE_SAVE_DIR
from mri_reconstruction_analysis.data.dataset import MRIDataset
from mri_reconstruction_analysis.reconstruction.metrics import get_loss_function
from mri_reconstruction_analysis.reconstruction.train.pix2pix.p2p_model import (
    GeneratorUNet,
    PatchGANDiscriminator,
)


class Pix2PixTrainer:
    """Trainer class for paired image translation using Pix2Pix."""

    def __init__(self, config: dict[str, Any]) -> None:
        """Initialize the Pix2Pix trainer."""
        self.config = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.active_model = "pix2pix"

        self.train_cfg = self.config["training"]
        self.mri_cfg = self.config["mri_params"]
        self.model_cfg = self.config["models"][self.active_model]

        # Initialize networks (Assuming 1 channel grayscale inputs)
        self.generator = GeneratorUNet(in_channels=1, out_channels=1).to(self.device)
        self.discriminator = PatchGANDiscriminator(in_channels=1).to(self.device)

        # Losses
        self.criterion_GAN = nn.MSELoss().to(self.device)
        self.criterion_pixelwise = get_loss_function(self.config["loss_type"]).to(
            self.device
        )

        # Weight of pixel-wise loss
        self.lambda_pixel = self.model_cfg["lambda_pixel"]

        # Optimizers
        lr = float(self.model_cfg["learning_rate"])
        beta1 = 0.5

        self.optimizer_G = optim.Adam(
            self.generator.parameters(), lr=lr, betas=(beta1, 0.999)
        )
        self.optimizer_D = optim.Adam(
            self.discriminator.parameters(), lr=lr, betas=(beta1, 0.999)
        )

        # Setup save directory
        exp_name = self.config["experiment_name"]
        self.save_dir = BASE_SAVE_DIR / exp_name
        self.save_dir.mkdir(parents=True, exist_ok=True)

        config_save_path = self.save_dir / "config.yaml"
        with open(config_save_path, "w") as f:
            yaml.dump(self.config, f, default_flow_style=False)

    def train(self) -> float:
        """Execute the Pix2Pix training loop."""
        wandb.init(
            project="mri-reconstruction",
            name=self.config["experiment_name"],
            config=self.config,
            reinit="finish_previous",
        )

        print(f"\n{'=' * 20} PIX2PIX TRAINING {'=' * 20}")

        train_dataset = MRIDataset(
            data_dir=Path(self.config["data_dir"]),
            model_type="unet",  # Pix2Pix uses the exact same tensor format as UNet
            split_file=Path(self.config["split_file"]),
            split_key="train",
            acceleration=self.mri_cfg["acceleration"],
            center_fraction=self.mri_cfg["center_fraction"],
            use_artifacts=False,
        )

        train_loader = DataLoader(
            train_dataset,
            batch_size=self.model_cfg["batch_size"],
            shuffle=True,
            num_workers=4,
            pin_memory=True,
        )

        val_dataset = MRIDataset(
            data_dir=Path(self.config["data_dir"]),
            model_type="unet",
            split_file=Path(self.config["split_file"]),
            split_key="val",
            acceleration=self.mri_cfg["acceleration"],
            center_fraction=self.mri_cfg["center_fraction"],
            use_artifacts=False,
        )
        val_loader = DataLoader(
            val_dataset, batch_size=self.model_cfg["batch_size"], shuffle=False
        )

        epochs = self.train_cfg["epochs"]
        patience = self.train_cfg["early_stopping"]["patience"]
        epochs_without_improvement = 0
        best_val_loss = float("inf")

        # Prepare fixed batch for validation logging
        fixed_batch = train_dataset[0]
        fixed_real_A = fixed_batch.get("input_image", fixed_batch.get("unet_input"))
        fixed_real_B = fixed_batch["target"]

        fixed_real_A = fixed_real_A.unsqueeze(0).to(self.device, dtype=torch.float32)
        fixed_real_B = fixed_real_B.unsqueeze(0).to(self.device, dtype=torch.float32)

        wandb.log(
            {
                "Visuals/1_Input_Undersampled": wandb.Image(fixed_real_A[0]),
                "Visuals/3_Ground_Truth": wandb.Image(fixed_real_B[0]),
                "epoch": 0,
            }
        )

        for epoch in range(1, epochs + 1):
            self.generator.train()
            self.discriminator.train()

            progress_bar = tqdm(train_loader, desc=f"Epoch {epoch}/{epochs}")

            for batch in progress_bar:
                # real_A: Undersampled input, real_B: Target
                real_A = batch.get("input_image", batch.get("unet_input")).to(
                    self.device, dtype=torch.float32
                )
                real_B = batch["target"].to(self.device, dtype=torch.float32)

                # ==========================
                #  Train Generator
                # ==========================
                self.optimizer_G.zero_grad()

                # Generate a fake MRI image
                fake_B = self.generator(real_A)

                # GAN loss: D evaluates if fake image alongside condition looks real
                pred_fake = self.discriminator(fake_B, real_A)

                valid = torch.ones_like(pred_fake, requires_grad=False)

                loss_GAN = self.criterion_GAN(pred_fake, valid)

                # Pixel-wise loss
                loss_pixel = self.criterion_pixelwise(fake_B, real_B)

                # Total loss
                loss_G = loss_GAN + self.lambda_pixel * loss_pixel

                loss_G.backward()
                self.optimizer_G.step()

                # ==========================
                #  Train Discriminator
                # ==========================
                self.optimizer_D.zero_grad()

                # Real loss
                pred_real = self.discriminator(real_B, real_A)
                valid_D = torch.ones_like(pred_real, requires_grad=False)
                loss_real = self.criterion_GAN(pred_real, valid_D)

                # Fake loss
                pred_fake_D = self.discriminator(fake_B.detach(), real_A)
                fake_D = torch.zeros_like(pred_fake_D, requires_grad=False)
                loss_fake = self.criterion_GAN(pred_fake_D, fake_D)

                # Total loss
                loss_D = 0.5 * (loss_real + loss_fake)

                loss_D.backward()
                self.optimizer_D.step()

                progress_bar.set_postfix(
                    {"Loss G": f"{loss_G.item():.4f}", "Loss D": f"{loss_D.item():.4f}"}
                )

                wandb.log(
                    {
                        "Loss_G": loss_G.item(),
                        "Loss_D": loss_D.item(),
                        "Loss_Pixel": loss_pixel.item(),
                        "epoch": epoch,
                    }
                )

            # ==========================================
            # VALIDATION PHASE & BEST CHECKPOINT SAVING
            # ==========================================
            self.generator.eval()
            total_val_loss = 0.0

            with torch.no_grad():
                for val_batch in val_loader:
                    real_A_val = val_batch.get(
                        "input_image", val_batch.get("unet_input")
                    ).to(self.device, dtype=torch.float32)
                    real_B_val = val_batch["target"].to(
                        self.device, dtype=torch.float32
                    )

                    # Generate images without the Discriminator
                    fake_B_val = self.generator(real_A_val)

                    # Evaluate using the CLI metric
                    loss_val = self.criterion_pixelwise(fake_B_val, real_B_val)
                    total_val_loss += loss_val.item()

            avg_val_loss = total_val_loss / len(val_loader)

            # Evaluate fixed image at the end of epoch and log everything to wandb
            with torch.no_grad():
                fixed_fake = self.generator(fixed_real_A)
                wandb.log(
                    {
                        "Visuals/2_Reconstructed": wandb.Image(fixed_fake[0]),
                        "Val_Loss": avg_val_loss,
                        "epoch": epoch,
                    }
                )

            # Checkpoint logic: Save only if the validation loss improved
            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                epochs_without_improvement = 0  # Reset patience counter
                torch.save(
                    self.generator.state_dict(), self.save_dir / "generator_best.pth"
                )
                print(
                    f"\nEpoch {epoch}: New best validation loss: {best_val_loss:.4f}. \
                    Saved checkpoint!"
                )
            else:
                epochs_without_improvement += 1
                print(
                    f"\nEpoch {epoch}: Validation loss did not improve. "
                    f"Patience: {epochs_without_improvement}/{patience}"
                )

                if epochs_without_improvement >= patience:
                    print(f"\nEarly stopping triggered after {epoch} epochs!")
                    break  # Break out of the epoch loop

        wandb.finish()

        return best_val_loss
