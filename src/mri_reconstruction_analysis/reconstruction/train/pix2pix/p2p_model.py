"""Pix2Pix architecture components for MRI reconstruction."""

import torch
import torch.nn as nn


class UNetDown(nn.Module):
    """Descending block of the U-Net Generator."""

    def __init__(
        self, in_size: int, out_size: int, normalize: bool = True, dropout: float = 0.0
    ) -> None:
        """Initialize the descending block."""
        super().__init__()
        layers: list[nn.Module] = [
            nn.Conv2d(in_size, out_size, 4, stride=2, padding=1, bias=False)
        ]
        if normalize:
            layers.append(nn.InstanceNorm2d(out_size))
        layers.append(nn.LeakyReLU(0.2))
        if dropout:
            layers.append(nn.Dropout(dropout))
        self.model = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through the descending block."""
        return self.model(x)


class UNetUp(nn.Module):
    """Ascending block of the U-Net Generator."""

    def __init__(self, in_size: int, out_size: int, dropout: float = 0.0) -> None:
        """Initialize the ascending block."""
        super().__init__()
        layers: list[nn.Module] = [
            nn.ConvTranspose2d(in_size, out_size, 4, stride=2, padding=1, bias=False),
            nn.InstanceNorm2d(out_size),
            nn.ReLU(inplace=True),
        ]
        if dropout:
            layers.append(nn.Dropout(dropout))
        self.model = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor, skip_input: torch.Tensor) -> torch.Tensor:
        """Forward pass with skip connections."""
        x = self.model(x)
        x = torch.cat((x, skip_input), 1)
        return x


class GeneratorUNet(nn.Module):
    """U-Net Generator tailored for Pix2Pix image translation."""

    def __init__(self, in_channels: int = 1, out_channels: int = 1) -> None:
        """Initialize the U-Net Generator."""
        super().__init__()

        self.down1 = UNetDown(in_channels, 64, normalize=False)
        self.down2 = UNetDown(64, 128)
        self.down3 = UNetDown(128, 256)
        self.down4 = UNetDown(256, 512, dropout=0.5)
        self.down5 = UNetDown(512, 512, dropout=0.5)
        self.down6 = UNetDown(512, 512, dropout=0.5)

        self.up1 = UNetUp(512, 512, dropout=0.5)
        self.up2 = UNetUp(1024, 512, dropout=0.5)
        self.up3 = UNetUp(1024, 256)
        self.up4 = UNetUp(512, 128)
        self.up5 = UNetUp(256, 64)

        self.final = nn.Sequential(
            nn.Upsample(scale_factor=2),
            nn.ZeroPad2d((1, 0, 1, 0)),
            nn.Conv2d(128, out_channels, 4, padding=1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass computing skip connections explicitly."""
        d1 = self.down1(x)
        d2 = self.down2(d1)
        d3 = self.down3(d2)
        d4 = self.down4(d3)
        d5 = self.down5(d4)
        d6 = self.down6(d5)

        u1 = self.up1(d6, d5)
        u2 = self.up2(u1, d4)
        u3 = self.up3(u2, d3)
        u4 = self.up4(u3, d2)
        u5 = self.up5(u4, d1)

        return self.final(u5)


class PatchGANDiscriminator(nn.Module):
    """PatchGAN discriminator evaluating specific regions of an image pair."""

    def __init__(self, in_channels: int = 1) -> None:
        """Initialize the PatchGAN discriminator.

        Note: The input channels are doubled because the discriminator takes
        both the input image and the generated/target image concatenated.
        """
        super().__init__()

        def discriminator_block(
            in_filters: int, out_filters: int, normalization: bool = True
        ) -> list[nn.Module]:
            """Create a single block of the discriminator."""
            layers: list[nn.Module] = [
                nn.Conv2d(in_filters, out_filters, 4, stride=2, padding=1)
            ]
            if normalization:
                layers.append(nn.InstanceNorm2d(out_filters))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
            return layers

        self.model = nn.Sequential(
            *discriminator_block(in_channels * 2, 64, normalization=False),
            *discriminator_block(64, 128),
            *discriminator_block(128, 256),
            *discriminator_block(256, 512),
            nn.ZeroPad2d((1, 0, 1, 0)),
            nn.Conv2d(512, 1, 4, padding=1, bias=False),
        )

    def forward(self, img_A: torch.Tensor, img_B: torch.Tensor) -> torch.Tensor:  # noqa: N803
        """Concatenate input image and target image along channels and evaluate.

        img_A: Undersampled input image
        img_B: Target image
        """
        img_input = torch.cat((img_A, img_B), 1)
        return self.model(img_input)
