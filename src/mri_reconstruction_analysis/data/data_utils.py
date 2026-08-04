from __future__ import annotations

"""Utility functions for MRI reconstruction data processing.

This module provides small helpers used by the training/evaluation pipelines.
It is defensive about optional heavy dependencies such as fastmri and torch.
"""

import numpy as np

# Optional heavy imports — provide clearer runtime error messages if missing.
try:
    import torch
    import fastmri
    from fastmri.data.subsample import EquispacedMaskFractionFunc
    from fastmri.data.transforms import to_tensor
except Exception:  # pragma: no cover - runtime check
    torch = None  # type: ignore
    fastmri = None  # type: ignore
    EquispacedMaskFractionFunc = None  # type: ignore

    def to_tensor(*_args, **_kwargs):
        raise RuntimeError(
            "fastmri (or its transforms) is not available in this environment. "
            "Install the fastmri package to use simulate_undersampling/generate_mask."
        )

__all__ = ["center_crop_numpy", "generate_mask", "simulate_undersampling"]


def center_crop_numpy(data: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Crop or pad a 2D numpy array to the target shape.

    Args:
        data: Input 2D numpy array to be cropped or padded.
        shape: Target shape (height, width) for the output array.

    Returns:
        np.ndarray: Cropped or padded numpy array of shape `shape`.
    """
    h, w = data.shape
    new_h, new_w = shape
    output = np.zeros((new_h, new_w), dtype=data.dtype)

    h_start_data = max((h - new_h) // 2, 0)
    w_start_data = max((w - new_w) // 2, 0)
    h_start_out = max((new_h - h) // 2, 0)
    w_start_out = max((new_w - w) // 2, 0)

    copy_h = min(h, new_h)
    copy_w = min(w, new_w)

    output[h_start_out : h_start_out + copy_h, w_start_out : w_start_out + copy_w] = (
        data[h_start_data : h_start_data + copy_h, w_start_data : w_start_data + copy_w]
    )
    return output


def generate_mask(
    shape: tuple[int, ...],
    acceleration: int = 4,
    center_fraction: float = 0.08,
    seed: int | None = None,
) -> tuple[torch.Tensor, int]:
    """Generate a 1D equidistant undersampling mask for brain MRI k-space data.

    This uses the official `EquiSpacedMaskFunc` from the fastMRI library.

    Args:
        shape: The shape of the k-space tensor (e.g., [coils, height, width, 2]).
        acceleration: Acceleration factor for undersampling.
        center_fraction: Fraction of center k-space lines to keep.
        seed: Seed for random offset generation (use fixed seed for validation/test).

    Returns:
        tuple[torch.Tensor, int]: A tuple containing the undersampling mask tensor
            and the number of center frequencies retained.
    """
    if EquispacedMaskFractionFunc is None:
        raise RuntimeError(
            "fastmri.data.subsample.EquispacedMaskFractionFunc is not available. "
            "Install fastmri to generate undersampling masks."
        )

    mask_func = EquispacedMaskFractionFunc(
        center_fractions=[center_fraction], accelerations=[acceleration], seed=seed
    )
    mask, num_center = mask_func(shape)
    return mask, num_center


def simulate_undersampling(
    kspace_slice: np.ndarray,
    target_shape: tuple[int, int],
    acceleration: int = 4,
    center_fraction: float = 0.08,
    seed: int | None = None,
) -> np.ndarray:
    """Simulate accelerated MRI acquisition using official fastMRI PyTorch transforms.

    Args:
        kspace_slice: The k-space data of shape (num_coils, height, width).
        target_shape: Target shape (height, width) for the output image.
        acceleration: Acceleration factor for undersampling.
        center_fraction: Fraction of center k-space lines to keep.
        seed: Optional seed for mask generation to ensure reproducibility.

    Returns:
        np.ndarray: The root-sum-of-squares (RSS) image after undersampling and
            cropping.
    """
    if to_tensor is None or fastmri is None or torch is None:
        raise RuntimeError(
            "simulate_undersampling requires fastmri and torch. Install the required packages."
        )

    kspace_torch = to_tensor(kspace_slice)

    mask, _ = generate_mask(
        shape=kspace_torch.shape,
        acceleration=acceleration,
        center_fraction=center_fraction,
        seed=seed,
    )

    masked_kspace = kspace_torch * mask
    image_complex = fastmri.ifft2c(masked_kspace)
    image_abs = fastmri.complex_abs(image_complex)
    rss_image = fastmri.rss(image_abs, dim=0)

    rss_image_np = rss_image.numpy()
    rss_cropped = center_crop_numpy(rss_image_np, target_shape)

    return rss_cropped
