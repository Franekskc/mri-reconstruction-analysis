from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision.models import (
    ResNet18_Weights,
    ResNet34_Weights,
    ResNet50_Weights,
    resnet18,
    resnet34,
    resnet50,
)

from mri_reconstruction_analysis.data.dataset import MRIDataset


class MRIAnomalyClassifierTransfer(nn.Module):
    """A classifier adapted for MRI anomaly detection using Transfer Learning."""

    def __init__(self, model_name: str = "resnet50", num_classes: int = 1):
        super().__init__()

        if model_name == "resnet50":
            self.backbone = resnet50(weights=ResNet50_Weights.DEFAULT)
        elif model_name == "resnet34":
            self.backbone = resnet34(weights=ResNet34_Weights.DEFAULT)
        elif model_name == "resnet18":
            self.backbone = resnet18(weights=ResNet18_Weights.DEFAULT)
        else:
            raise ValueError(f"Unsupported model architecture: {model_name}")

        # Freeze all layers in the backbone initially
        for param in self.backbone.parameters():
            param.requires_grad = False

        # Switch the first convolutional layer to accept 1-channel input instead of 3
        original_conv1 = self.backbone.conv1
        self.backbone.conv1 = nn.Conv2d(
            in_channels=1,
            out_channels=original_conv1.out_channels,
            kernel_size=original_conv1.kernel_size,
            stride=original_conv1.stride,
            padding=original_conv1.padding,
            bias=original_conv1.bias is not None,
        )
        # Initialize the weights of the new convolutional layer by summing the weights
        # across the RGB channels of the original conv1
        with torch.no_grad():
            self.backbone.conv1.weight.copy_(
                original_conv1.weight.sum(dim=1, keepdim=True)
            )

        # Switch the final layer to output a single logit for binary classification
        num_ftrs = self.backbone.fc.in_features
        self.backbone.fc = nn.Sequential(
            nn.Dropout(0.5), nn.Linear(num_ftrs, num_classes)
        )

        # === Unfreeze chosen layers for fine-tuning ===
        # Unfreeze the first convolutional layer to allow low-level feature adaptation
        for param in self.backbone.conv1.parameters():
            param.requires_grad = True

        # Unfreeze the last block (layer4) to allow high-level feature adaptation
        for param in self.backbone.layer4.parameters():
            param.requires_grad = True

        # Unfreeze the final fully connected layer
        for param in self.backbone.fc.parameters():
            param.requires_grad = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through the model.

        Args:
            x: Tensor of shape (Batch, 1, Height, Width)

        Returns:
            Logits of shape (Batch, 1)
        """
        return self.backbone(x)

    def print_parameters_stats(self):
        """Print the number of trainable params and the percentage of total params."""
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        all_params = sum(p.numel() for p in self.parameters())
        percent = 100 * trainable_params / all_params
        msg = (
            f"trainable params: {trainable_params:,d} || "
            f"all params: {all_params:,d} || "
            f"trainable%: {percent:.4f}"
        )
        print(msg)


def create_dataloaders(
    data_dir: Path,
    split_file: str,
    batch_size: int = 32,
    num_workers: int = 4,
    use_artifacts: bool = True,
) -> tuple[DataLoader, DataLoader, float]:
    """Create DataLoaders for training and validation datasets."""
    # Initialize MRIDataset instances for training and validation
    train_dataset = MRIDataset(
        data_dir=data_dir,
        model_type="classifier",
        split_file=split_file,
        use_artifacts=use_artifacts,
        split_key="train",
    )

    val_dataset = MRIDataset(
        data_dir=data_dir,
        model_type="classifier",
        split_file=split_file,
        use_artifacts=use_artifacts,
        split_key="val",
    )

    # Dynamically calculate pos_weight to handle class imbalance
    num_anomalies = sum(1 for ex in train_dataset.examples if ex[3])
    num_normals = len(train_dataset.examples) - num_anomalies

    # Avoid division by zero in edge cases
    pos_weight = float(num_normals / num_anomalies) if num_anomalies > 0 else 1.0

    # Create DataLoaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,  # Pin memory for faster GPU transfers
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,  # No shuffling for validation
        num_workers=num_workers,
        pin_memory=True,  # Pin memory for faster GPU transfers
    )

    return train_loader, val_loader, pos_weight
