"""Utility functions for MRI reconstruction data processing."""

import numpy as np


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
    width: int, acceleration: int = 4, center_fraction: float = 0.08
) -> tuple[np.ndarray, int]:
    """Generate a 1D undersampling mask for MRI k-space data.

    Args:
        width: The width of the k-space (number of frequency lines).
        acceleration: Acceleration factor for undersampling.
        center_fraction: Fraction of center k-space lines to keep.

    Returns:
        tuple[np.ndarray, int]: A tuple containing the undersampling mask
            (1D numpy array) and the number of center frequencies retained.
    """
    num_center = int(width * center_fraction)
    pad = (width - num_center) // 2
    mask = np.zeros(width, dtype=np.float32)
    mask[pad : pad + num_center] = 1

    num_total_lines = width // acceleration
    num_remaining = num_total_lines - num_center

    if num_remaining > 0:
        available_indices = list(range(0, pad)) + list(range(pad + num_center, width))
        chosen = np.random.choice(available_indices, num_remaining, replace=False)
        mask[chosen] = 1

    return mask, num_center


def simulate_undersampling(
    kspace_slice: np.ndarray,
    target_shape: tuple[int, int],
    acceleration: int = 4,
    center_fraction: float = 0.08,
) -> np.ndarray:
    """Simulate accelerated MRI acquisition.

    Args:
        kspace_slice: The k-space data of shape (num_coils, height, width).
        target_shape: Target shape (height, width) for the output image.
        acceleration: Acceleration factor for undersampling.
        center_fraction: Fraction of center k-space lines to keep.

    Returns:
        np.ndarray: The root-sum-of-squares (RSS) image after undersampling and cropping
            to target_shape.
    """
    num_coils, height, width = kspace_slice.shape

    mask, _ = generate_mask(width, acceleration, center_fraction)

    mask_reshaped = mask.reshape(1, 1, width)
    masked_kspace = kspace_slice * mask_reshaped

    image_coils = np.zeros_like(masked_kspace, dtype=np.complex64)
    for c in range(num_coils):
        temp = np.fft.ifftshift(masked_kspace[c])
        temp = np.fft.ifft2(temp)
        image_coils[c] = np.fft.fftshift(temp)

    rss_image = np.sqrt(np.sum(np.abs(image_coils) ** 2, axis=0))

    return center_crop_numpy(rss_image, target_shape)
