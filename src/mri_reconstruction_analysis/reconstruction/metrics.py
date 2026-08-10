"""Full reference image quality assessment (IQA) metrics and losses."""

import math
from typing import Literal

import torch
import torch.nn.functional as F  # noqa: N812
from torch import Tensor, nn
from torch.nn.modules.loss import _Loss

# ==========================================
# 1. RAW METRIC FUNCTIONS (For Evaluation)
# ==========================================


def _apply_reduction(
    losses: Tensor, reduction: Literal["none", "mean", "sum"]
) -> Tensor:
    """Apply the specified reduction operation over the batch dimension.

    Args:
        losses: The unreduced tensor of shape (Batch, ...).
        reduction: Specifies the reduction to apply: 'none' | 'mean' | 'sum'.

    Returns:
        Tensor: Reduced tensor according to the specified method.
    """
    if reduction == "mean":
        return losses.mean()
    elif reduction == "sum":
        return losses.sum()
    return losses


def nmse(
    input_: Tensor,
    target: Tensor,
    reduction: Literal["none", "mean", "sum"] = "none",
    eps: float = 1e-8,
) -> Tensor:
    """Compute the Normalized Mean Squared Error (NMSE).

    Goal: MINIMIZE (0 - perfect reconstruction; higher means more error).

    Args:
        input_: Predicted image tensor.
        target: Ground truth image tensor.
        reduction: Reduction method ('none', 'mean', 'sum'). Defaults to "none".
        eps: Small value to prevent division by zero. Defaults to 1e-8.

    Returns:
        Tensor: The calculated NMSE value.
    """
    dims_to_reduce = tuple(range(1, input_.dim()))

    mse = torch.sum((input_ - target) ** 2, dim=dims_to_reduce)
    norm = torch.sum(target**2, dim=dims_to_reduce)

    val = mse / (norm + eps)
    return _apply_reduction(val, reduction)


def rlne(
    input_: Tensor,
    target: Tensor,
    reduction: Literal["none", "mean", "sum"] = "none",
    eps: float = 1e-8,
) -> Tensor:
    """Compute the Relative L2 Norm Error (RLNE).

    Goal: MINIMIZE (0 - perfect reconstruction; higher means more error).

    Args:
        input_: Predicted image tensor.
        target: Ground truth image tensor.
        reduction: Reduction method ('none', 'mean', 'sum'). Defaults to "none".
        eps: Small value to prevent division by zero. Defaults to 1e-8.

    Returns:
        Tensor: The calculated RLNE value.
    """
    dims_to_reduce = tuple(range(1, input_.dim()))

    l2_diff = torch.sqrt(torch.sum((input_ - target) ** 2, dim=dims_to_reduce) + eps)
    l2_target = torch.sqrt(torch.sum(target**2, dim=dims_to_reduce) + eps)

    val = l2_diff / l2_target
    return _apply_reduction(val, reduction)


def ncc(
    input_: Tensor,
    target: Tensor,
    reduction: Literal["none", "mean", "sum"] = "none",
    eps: float = 1e-8,
) -> Tensor:
    """Compute the pure Normalized Cross-Correlation (NCC).

    Goal: MAXIMIZE (1.0 - perfect correlation, -1.0 - perfect anti-correlation).

    Args:
        input_: Predicted image tensor.
        target: Ground truth image tensor.
        reduction: Reduction method ('none', 'mean', 'sum'). Defaults to "none".
        eps: Small value to prevent division by zero. Defaults to 1e-8.

    Returns:
        Tensor: The calculated NCC value in the range [-1, 1].
    """
    dims_to_reduce = tuple(range(1, input_.dim()))

    input_mean = input_.mean(dim=dims_to_reduce, keepdim=True)
    target_mean = target.mean(dim=dims_to_reduce, keepdim=True)

    input_centered = input_ - input_mean
    target_centered = target - target_mean

    cov = torch.sum(input_centered * target_centered, dim=dims_to_reduce)
    var_input = torch.sum(input_centered**2, dim=dims_to_reduce)
    var_target = torch.sum(target_centered**2, dim=dims_to_reduce)

    val = cov / (torch.sqrt(var_input * var_target) + eps)
    return _apply_reduction(val, reduction)


def _create_log_kernel(
    kernel_size: int = 15,
    sigma: float = 1.5,
    device: torch.device = torch.device("cpu"),
) -> Tensor:
    """Create a 2D Laplacian of Gaussian (LoG) spatial kernel used for edge detection.

    Args:
        kernel_size: Size of the square kernel. Defaults to 15.
        sigma: Standard deviation of the Gaussian. Defaults to 1.5.
        device: Device to place the kernel on. Defaults to CPU.

    Returns:
        Tensor: LoG kernel of shape (1, 1, kernel_size, kernel_size).
    """
    grid = torch.arange(
        -(kernel_size // 2), kernel_size // 2 + 1, dtype=torch.float32, device=device
    )
    y, x = torch.meshgrid(grid, grid, indexing="ij")

    log_filter = (
        -1
        / (math.pi * sigma**4)
        * (1 - (x**2 + y**2) / (2 * sigma**2))
        * torch.exp(-(x**2 + y**2) / (2 * sigma**2))
    )
    log_filter = log_filter - log_filter.mean()

    return log_filter.view(1, 1, kernel_size, kernel_size)


def hfen(
    input_: Tensor,
    target: Tensor,
    reduction: Literal["none", "mean", "sum"] = "none",
    eps: float = 1e-8,
) -> Tensor:
    """Compute the High Frequency Error Norm (HFEN).

    It filters the images with a LoG filter before computing the relative L2 norm,
    making it highly sensitive to edge and fine-detail reconstructions.

    Goal: MINIMIZE (0 - perfect edge/detail reconstruction).

    Args:
        input_: Predicted image tensor. Must be at least 4D (B, C, H, W).
        target: Ground truth image tensor.
        reduction: Reduction method ('none', 'mean', 'sum'). Defaults to "none".
        eps: Small value to prevent division by zero. Defaults to 1e-8.

    Returns:
        Tensor: The calculated HFEN value.
    """
    if input_.dim() < 4:
        input_ = input_.view(1, 1, *input_.shape)
        target = target.view(1, 1, *target.shape)

    log_kernel = _create_log_kernel(device=input_.device)
    pad = log_kernel.shape[-1] // 2

    input_filtered = F.conv2d(input_, log_kernel, padding=pad)
    target_filtered = F.conv2d(target, log_kernel, padding=pad)

    return rlne(input_filtered, target_filtered, reduction, eps)


def ssim(
    input_: Tensor,
    target: Tensor,
    window_size: int = 11,
    reduction: Literal["none", "mean", "sum"] = "none",
    eps: float = 1e-8,
) -> Tensor:
    """Compute the pure Structural Similarity Index Measure (SSIM).

    Goal: MAXIMIZE (1 - perfect structural similarity, 0 - no similarity).

    Args:
        input_: Predicted image tensor.
        target: Ground truth image tensor.
        window_size: Size of the Gaussian window. Defaults to 11.
        reduction: Reduction method ('none', 'mean', 'sum'). Defaults to "none".
        eps: Small value for numerical stability. Defaults to 1e-8.

    Returns:
        Tensor: The calculated SSIM value, typically in the range [0, 1] for MRI data.
    """
    sigma = 1.5
    gauss = torch.Tensor(
        [
            math.exp(-((x - window_size // 2) ** 2) / float(2 * sigma**2))
            for x in range(window_size)
        ]
    ).to(input_.device)
    gauss = gauss / gauss.sum()

    kernel_2d = (gauss.unsqueeze(1) * gauss.unsqueeze(0)).unsqueeze(0).unsqueeze(0)
    pad = window_size // 2

    mu1 = F.conv2d(input_, kernel_2d, padding=pad)
    mu2 = F.conv2d(target, kernel_2d, padding=pad)

    mu1_sq = mu1**2
    mu2_sq = mu2**2
    mu1_mu2 = mu1 * mu2

    sigma1_sq = F.conv2d(input_ * input_, kernel_2d, padding=pad) - mu1_sq
    sigma2_sq = F.conv2d(target * target, kernel_2d, padding=pad) - mu2_sq
    sigma12 = F.conv2d(input_ * target, kernel_2d, padding=pad) - mu1_mu2

    c1 = 0.01**2
    c2 = 0.03**2

    ssim_map = ((2 * mu1_mu2 + c1) * (2 * sigma12 + c2)) / (
        (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2) + eps
    )

    val = ssim_map.mean(dim=(1, 2, 3))
    return _apply_reduction(val, reduction)


def psnr(
    input_: Tensor,
    target: Tensor,
    data_range: float | None = None,
    reduction: Literal["none", "mean", "sum"] = "none",
    eps: float = 1e-8,
) -> Tensor:
    """Compute the Peak Signal-to-Noise Ratio (PSNR).

    Goal: MAXIMIZE (higher means less noise and better quality).

    Args:
        input_: Predicted image tensor.
        target: Ground truth image tensor.
        data_range: The maximum possible pixel value of the image. If None,
            it is calculated dynamically from the target tensor per batch.
        reduction: Reduction method ('none', 'mean', 'sum'). Defaults to "none".
        eps: Small value to prevent division by zero. Defaults to 1e-8.

    Returns:
        Tensor: The calculated PSNR value in decibels (dB).
    """
    dims_to_reduce = tuple(range(1, input_.dim()))

    # Calculate MSE per batch element
    mse = torch.mean((input_ - target) ** 2, dim=dims_to_reduce)

    # Determine the maximum value for each image in the batch
    if data_range is None:
        # Flatten spatial dimensions to find the max per batch element
        max_val = target.view(target.shape[0], -1).max(dim=1)[0]
    else:
        max_val = torch.tensor(data_range, device=target.device)

    # Compute PSNR in decibels
    val = 10 * torch.log10((max_val**2) / (mse + eps))

    return _apply_reduction(val, reduction)


# ==========================================
# 2. LOSS CLASSES (For Training / Optuna)
# ==========================================


class NMSELoss(_Loss):
    """Criterion that measures the Normalized Mean Squared Error (NMSE)."""

    def forward(self, input_: Tensor, target: Tensor) -> Tensor:
        """Calculate the loss between predictions and targets.

        Args:
            input_: Predicted tensor.
            target: Target tensor.

        Returns:
            Tensor: Reduced NMSE loss value.
        """
        return nmse(input_, target, reduction=self.reduction)


class RLNELoss(_Loss):
    """Criterion that measures the Relative L2 Norm Error (RLNE)."""

    def forward(self, input_: Tensor, target: Tensor) -> Tensor:
        """Calculate the loss between predictions and targets.

        Args:
            input_: Predicted tensor.
            target: Target tensor.

        Returns:
            Tensor: Reduced RLNE loss value.
        """
        return rlne(input_, target, reduction=self.reduction)


class HFENLoss(_Loss):
    """Criterion that measures the High Frequency Error Norm (HFEN)."""

    def forward(self, input_: Tensor, target: Tensor) -> Tensor:
        """Calculate the loss between predictions and targets.

        Args:
            input_: Predicted tensor.
            target: Target tensor.

        Returns:
            Tensor: Reduced HFEN loss value.
        """
        return hfen(input_, target, reduction=self.reduction)


class NCCLoss(_Loss):
    """Criterion that measures the Normalized Cross-Correlation (NCC) loss.

    Since raw NCC is a similarity metric (higher is better), this class
    inverts and scales it using `Loss = (1.0 - NCC) / 2.0` so the optimizer
    can minimize it smoothly in the [0, 1] range.
    """

    def forward(self, input_: Tensor, target: Tensor) -> Tensor:
        """Calculate the loss between predictions and targets.

        Args:
            input_: Predicted tensor.
            target: Target tensor.

        Returns:
            Tensor: Reduced NCC loss value (1.0 - NCC).
        """
        raw_ncc = ncc(input_, target, reduction="none")
        loss_val = (1.0 - raw_ncc) / 2.0
        return _apply_reduction(loss_val, self.reduction)


class SSIMLoss(_Loss):
    """Criterion that measures the Structural Similarity Index Measure (SSIM) loss.

    Since raw SSIM is a similarity metric (higher is better), this class
    inverts it using `Loss = 1.0 - SSIM` so the optimizer can minimize it.
    """

    def __init__(  # noqa: D417
        self,
        window_size: int = 11,
        size_average=None,
        reduce=None,
        reduction: str = "mean",
    ) -> None:
        """Initialize the SSIMLoss instance.

        Args:
            window_size: Size of the Gaussian smoothing window. Defaults to 11.
        """
        super().__init__(size_average, reduce, reduction)
        self.window_size = window_size

    def forward(self, input_: Tensor, target: Tensor) -> Tensor:
        """Calculate the loss between predictions and targets.

        Args:
            input_: Predicted tensor.
            target: Target tensor.

        Returns:
            Tensor: Reduced SSIM loss value, calculated as 1.0 - SSIM.
        """
        raw_ssim = ssim(input_, target, window_size=self.window_size, reduction="none")
        loss_val = 1.0 - raw_ssim
        return _apply_reduction(loss_val, self.reduction)


def get_loss_function(criterion: str) -> nn.Module:
    """Instantiate the correct loss module.

    Args:
        criterion: The name of the loss function.

    Returns:
        An instance of the requested PyTorch loss module.

    Raises:
        ValueError: If the provided criterion is not supported.
    """
    criterion = criterion.lower().strip()

    if criterion == "mse":
        return nn.MSELoss()
    elif criterion == "l1":
        return nn.L1Loss()
    elif criterion == "nmse":
        return NMSELoss()
    elif criterion == "rlne":
        return RLNELoss()
    elif criterion == "hfen":
        return HFENLoss()
    elif criterion == "ncc":
        return NCCLoss()
    elif criterion == "ssim":
        return SSIMLoss()
    else:
        raise ValueError(f"Unsupported criterion: {criterion}")
