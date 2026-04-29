"""Unit tests for the MRI data utility functions."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from mri_reconstruction_analysis.data.data_utils import generate_mask


def test_generate_mask_output_types_and_shapes():
    """Test if the mask generation returns correct types and expected fastMRI shape."""
    shape = (15, 320, 320, 2)
    acceleration = 4
    center_fraction = 0.08

    mask, num_center = generate_mask(
        shape=shape, acceleration=acceleration, center_fraction=center_fraction
    )

    assert isinstance(mask, torch.Tensor), "Mask must be a PyTorch Tensor."
    assert isinstance(num_center, int), "Number of center lines must be an integer."

    assert mask.shape == (1, 1, 320, 1), f"Unexpected mask shape: {mask.shape}"


def test_generate_mask_exact_fraction_logic():
    """Verify that the total sampled lines exactly match the desired fraction.

    With EquispacedMaskFractionFunc, acceleration=4 should yield exactly 25%
    of total lines, combining the dense center and the equispaced outer lines.
    """
    width = 320
    shape = (1, 320, width, 2)
    acceleration = 4
    center_fraction = 0.08

    mask, num_center = generate_mask(
        shape=shape, acceleration=acceleration, center_fraction=center_fraction, seed=42
    )

    mask_1d = mask.squeeze()

    total_sampled = int(torch.sum(mask_1d).item())
    expected_total = width // acceleration

    pad = (width - num_center) // 2
    center_region = mask_1d[pad : pad + num_center]
    actual_center_lines = int(torch.sum(center_region).item())

    outside_lines = total_sampled - actual_center_lines

    assert total_sampled == expected_total, (
        f"Expected exactly {expected_total} total lines for R={acceleration}, "
        f"but got {total_sampled}."
    )

    assert actual_center_lines == num_center, "Center region is not fully sampled."

    assert outside_lines > 0, "No lines were sampled outside the center region!"


def test_generate_mask_determinism_with_seed():
    """Ensure that providing a fixed seed generates the exact same mask (used for Validation)."""
    shape = (1, 320, 320, 2)
    fixed_seed = 428571

    mask1, _ = generate_mask(
        shape, acceleration=4, center_fraction=0.08, seed=fixed_seed
    )
    mask2, _ = generate_mask(
        shape, acceleration=4, center_fraction=0.08, seed=fixed_seed
    )

    assert torch.equal(mask1, mask2), "Masks with the same seed must be identical."


def test_generate_mask_randomness_without_seed():
    """Ensure that omitting the seed generates different mask offsets over time (used for Training).

    Note: With acceleration=4, there are only 4 possible offsets, so there is a 25% chance
    of a collision. We generate a batch of masks to ensure at least some variability.
    """
    shape = (1, 320, 320, 2)
    num_samples = 20

    masks = [
        generate_mask(shape, acceleration=4, center_fraction=0.08, seed=None)[0]
        for _ in range(num_samples)
    ]

    all_identical = all(torch.equal(masks[0], m) for m in masks)

    assert not all_identical, (
        "Masks generated without a seed should have random offsets."
    )


def test_visualize_mask_patterns():
    """Visual diagnostic test to verify mask sampling patterns.

    Generates a PNG file showing the barcode-like structure of the 1D masks.
    This helps visually verify the equidistant pattern and offset logic.
    """
    shape = (1, 320, 320, 2)
    acceleration = 4
    center_fraction = 0.08

    mask_val, _ = generate_mask(shape, acceleration, center_fraction, seed=12345)
    mask_val2, _ = generate_mask(shape, acceleration, center_fraction, seed=12345)
    mask_train1, _ = generate_mask(shape, acceleration, center_fraction, seed=None)
    mask_train2, _ = generate_mask(shape, acceleration, center_fraction, seed=None)
    mask_train3, _ = generate_mask(shape, acceleration, center_fraction, seed=None)

    m_val1 = mask_val.squeeze().numpy().astype(float)
    m_val2 = mask_val2.squeeze().numpy().astype(float)
    m_t1 = mask_train1.squeeze().numpy().astype(float)
    m_t2 = mask_train2.squeeze().numpy().astype(float)
    m_t3 = mask_train3.squeeze().numpy().astype(float)

    # --- Visualization ---
    fig, axes = plt.subplots(5, 1, figsize=(10, 4))
    fig.suptitle("Diagnostic Mask Visualization (Matplotlib Aliasing Fix)", fontsize=14)

    # Key fixes: vmin=0, vmax=1, and interpolation="none"
    axes[0].imshow(
        np.tile(m_val1, (20, 1)),
        cmap="gray",
        aspect="auto",
        vmin=0,
        vmax=1,
        interpolation="none",
    )
    axes[0].set_title("Validation (Fixed Seed = 12345)", fontsize=10)
    axes[0].axis("off")

    axes[1].imshow(
        np.tile(m_val2, (20, 1)),
        cmap="gray",
        aspect="auto",
        vmin=0,
        vmax=1,
        interpolation="none",
    )
    axes[1].set_title("Validation (Fixed Seed = 12345)", fontsize=10)
    axes[1].axis("off")

    axes[2].imshow(
        np.tile(m_t1, (20, 1)),
        cmap="gray",
        aspect="auto",
        vmin=0,
        vmax=1,
        interpolation="none",
    )
    axes[2].set_title("Training (No seed)", fontsize=10)
    axes[2].axis("off")

    axes[3].imshow(
        np.tile(m_t2, (20, 1)),
        cmap="gray",
        aspect="auto",
        vmin=0,
        vmax=1,
        interpolation="none",
    )
    axes[3].set_title("Training (No seed)", fontsize=10)
    axes[3].axis("off")

    axes[4].imshow(
        np.tile(m_t3, (20, 1)),
        cmap="gray",
        aspect="auto",
        vmin=0,
        vmax=1,
        interpolation="none",
    )
    axes[4].set_title("Training (No seed)", fontsize=10)
    axes[4].axis("off")

    plt.tight_layout()
    plt.savefig(Path(__file__).parent / "test_mask_visualization_fixed.png", dpi=300)
    plt.close()
