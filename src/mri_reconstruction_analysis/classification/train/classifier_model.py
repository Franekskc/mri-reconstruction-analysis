"""Module defining the Classifier model and data loading utilities for training."""

import logging
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision.models import (
    EfficientNet_B0_Weights,
    ResNet18_Weights,
    ResNet34_Weights,
    ResNet50_Weights,
    efficientnet_b0,
    resnet18,
    resnet34,
    resnet50,
)

from mri_reconstruction_analysis.data.dataset import MRIDataset

logger = logging.getLogger(__name__)


class MRIAnomalyClassifierTransfer(nn.Module):
    """A classifier adapted for MRI anomaly detection using Transfer Learning."""

    def __init__(self, model_name: str = "resnet50", num_classes: int = 1):
        super().__init__()

        self.model_name = model_name.lower()

        if model_name == "resnet50":
            self.backbone = resnet50(weights=ResNet50_Weights.DEFAULT)
        elif model_name == "resnet34":
            self.backbone = resnet34(weights=ResNet34_Weights.DEFAULT)
        elif model_name == "resnet18":
            self.backbone = resnet18(weights=ResNet18_Weights.DEFAULT)
        elif model_name == "efficientnet_b0":
            self.backbone = efficientnet_b0(weights=EfficientNet_B0_Weights.DEFAULT)
        else:
            raise ValueError(f"Unsupported model architecture: {model_name}")

        # Freeze all layers in the backbone initially
        for param in self.backbone.parameters():
            param.requires_grad = False

        # Apply architecture-specific adaptations
        if model_name.startswith("resnet"):
            self._adapt_resnet(num_classes)
        elif model_name.startswith("efficientnet"):
            self._adapt_efficientnet(num_classes)

    def _adapt_resnet(self, num_classes: int):
        """Adaptation logic specifically for ResNet family."""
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

        # Unfreeze chosen layers for Transfer Learning
        for param in self.backbone.conv1.parameters():
            param.requires_grad = True
        for param in self.backbone.layer4.parameters():
            param.requires_grad = True
        for param in self.backbone.fc.parameters():
            param.requires_grad = True

    def _adapt_efficientnet(self, num_classes: int):
        """Adaptation logic specifically for EfficientNet family."""
        # In EfficientNet, the first conv is inside features[0][0]
        original_conv1 = self.backbone.features[0][0]
        self.backbone.features[0][0] = nn.Conv2d(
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
            self.backbone.features[0][0].weight.copy_(
                original_conv1.weight.sum(dim=1, keepdim=True)
            )

        # In EfficientNet, the classifier is a Sequential block:
        # features -> dropout -> linear
        num_ftrs = self.backbone.classifier[1].in_features
        self.backbone.classifier[1] = nn.Linear(num_ftrs, num_classes)

        # Unfreeze chosen layers for Transfer Learning
        for param in self.backbone.features[0][0].parameters():
            param.requires_grad = True

        # Unfreeze the deepest feature blocks (last 3 blocks out of 9)
        for param in self.backbone.features[6:].parameters():
            param.requires_grad = True

        for param in self.backbone.classifier.parameters():
            param.requires_grad = True

    def get_optimizer_param_groups(self, lr: float) -> list[dict[str, Any]]:
        """Return the appropriate parameter groups with differential learning rates.

        Args:
            lr: The base learning rate for the optimizer.

        Returns:
            A list of parameter groups with specified learning rates for different
            layers.
        """
        if self.model_name.startswith("resnet"):
            return [
                {"params": self.backbone.layer4.parameters(), "lr": lr * 0.1},
                {"params": self.backbone.conv1.parameters(), "lr": lr},
                {"params": self.backbone.fc.parameters(), "lr": lr},
            ]
        elif self.model_name.startswith("efficientnet"):
            return [
                {"params": self.backbone.features[6:].parameters(), "lr": lr * 0.1},
                {"params": self.backbone.features[0][0].parameters(), "lr": lr},
                {"params": self.backbone.classifier.parameters(), "lr": lr},
            ]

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
        logger.info(msg)


def create_dataloaders(
    data_dir: Path,
    split_file: str,
    batch_size: int = 32,
    num_workers: int = 4,
    use_artifacts: bool = True,
) -> tuple[DataLoader, DataLoader]:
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

    return train_loader, val_loader
