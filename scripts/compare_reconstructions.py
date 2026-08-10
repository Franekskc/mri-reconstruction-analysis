"""Compare reconstruction outputs from trained MRI models against a target slice.

This script loads one or more checkpoint directories, builds their model instances,
reconstructs a selected MRI slice, and visualizes the baseline, prediction, and
reference image side by side for quick qualitative comparison.
"""

import json
import random
from pathlib import Path
from typing import Any, Optional

import fastmri
import matplotlib.pyplot as plt
import numpy as np
import torch
import typer
import yaml
from fastmri.models import Unet, VarNet
from torch.utils.data import DataLoader

from mri_reconstruction_analysis.const import SEED
from mri_reconstruction_analysis.data.data_utils import center_crop_numpy
from mri_reconstruction_analysis.data.dataset import MRIDataset
from mri_reconstruction_analysis.reconstruction.train.pix2pix.p2p_model import (
    GeneratorUNet,
)

CONFIG_PATH = Path(__file__).parent / "compare_config.yaml"

DEFAULT_CONFIG = {
    "data_dir": "data/files",
    "split_file": "data/data_split_AXT1_full.json",
    "split_key": "test",
    "acceleration": 4,
    "slice_index": 4,
    "trial_dirs": ["checkpoints/custom_recon/unet_3_arithmetic_no_hfen"],
    "show_plot": True,
    "output_path": None,
}


def seed_everything(seed: int) -> None:
    """Set deterministic seeds for Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_config_file(path: Path) -> dict[str, Any]:
    """Load a YAML or JSON configuration file into a dictionary."""
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")

    with path.open("r", encoding="utf-8") as handle:
        if path.suffix.lower() in {".yaml", ".yml"}:
            config = yaml.safe_load(handle) or {}
        elif path.suffix.lower() == ".json":
            config = json.load(handle)
        else:
            raise ValueError(f"Unsupported config format: {path.suffix}")

    if not isinstance(config, dict):
        raise TypeError(f"Config file payload must be a dictionary: {path}")

    return config


def parse_args(
    config: Path = CONFIG_PATH,
    data_dir: Optional[str] = typer.Option(
        None,
        "--data-dir",
        help="Folder with MRI data files.",
    ),
    split_file: Optional[str] = typer.Option(
        None,
        "--split-file",
        help="JSON file describing the data split used for evaluation.",
    ),
    split_key: Optional[str] = typer.Option(
        None,
        "--split-key",
        help="Split name to evaluate.",
    ),
    acceleration: Optional[int] = typer.Option(
        None,
        "--acceleration",
        help="Acceleration factor used to build the undersampled k-space data.",
    ),
    slice_index: Optional[int] = typer.Option(
        None,
        "--slice-index",
        help="Index of the slice to compare from the test set.",
    ),
    trial_dirs: Optional[list[str]] = typer.Option(
        None,
        "--trial-dir",
        help="Path to a checkpoint directory. Repeat this argument for multiple models.",  # noqa: E501
    ),
    output: Optional[Path] = typer.Option(
        None,
        "--output",
        help="Optional path to save the comparison figure instead of showing it.",
    ),
    show_plot: bool = typer.Option(
        True,
        "--show/--no-show",
        help="Display the comparison plot after generating it.",
    ),
) -> dict[str, Any]:
    """Merge defaults, file config, and CLI options into a single config dict."""
    merged_config = dict(DEFAULT_CONFIG)
    if config is not None:
        merged_config.update(load_config_file(config))

    for key, value in {
        "data_dir": data_dir,
        "split_file": split_file,
        "split_key": split_key,
        "acceleration": acceleration,
        "slice_index": slice_index,
        "trial_dirs": trial_dirs,
        "output_path": output,
        "show_plot": show_plot,
    }.items():
        if value is not None:
            merged_config[key] = value

    if (
        not isinstance(merged_config["trial_dirs"], list)
        or not merged_config["trial_dirs"]
    ):
        raise ValueError(
            "At least one trial directory must be provided via config or --trial-dir."
        )

    return merged_config


def build_model(
    active_model: str,
    model_params: dict[str, Any],
    device: torch.device,
    checkpoint_path: Path,
):
    """Instantiate a model architecture and load weights from a checkpoint."""
    if active_model == "varnet":
        model = VarNet(**model_params).to(device)
    elif active_model == "unet":
        model = Unet(**model_params).to(device)
    elif active_model == "pix2pix":
        model = GeneratorUNet(in_channels=1, out_channels=1).to(device)
    else:
        raise ValueError(f"Unknown model architecture: {active_model}")

    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.eval()
    return model


def load_models(
    trial_dirs: list[str], device: torch.device
) -> tuple[list[dict[str, Any]], set[str]]:
    """Load every available checkpoint from the configured trial directories."""
    models: list[dict[str, Any]] = []
    required_architectures: set[str] = set()

    for idx, trial_str in enumerate(trial_dirs):
        trial_dir = Path(trial_str)
        if not trial_dir.exists():
            print(f"Warning: Directory not found: {trial_dir}")
            continue

        config_path = trial_dir / "config.yaml"
        pth_files = list(trial_dir.glob("*.pth"))
        generator_pth = list(trial_dir.glob("generator*.pth"))

        if generator_pth:
            ckpt_path = generator_pth[0]
        elif pth_files:
            ckpt_path = pth_files[0]
        else:
            print(f"Warning: Missing .pth in {trial_dir.name}. Skipping.")
            continue

        if not config_path.exists():
            print(f"Warning: Missing config in {trial_dir.name}. Skipping.")
            continue

        with config_path.open("r", encoding="utf-8") as handle:
            trial_cfg = yaml.safe_load(handle)

        active_model: str = trial_cfg["active_model"]
        loss_type: str = trial_cfg.get("loss_type", "unknown")
        required_architectures.add(active_model)
        model_params = trial_cfg["models"][active_model].get("model_specific", {})

        model = build_model(active_model, model_params, device, ckpt_path)
        models.append(
            {
                "name": f"{active_model.upper()}-{loss_type.upper()} (Trial {idx})",
                "model": model,
                "type": active_model,
            }
        )
        print(f"Loaded: {active_model.upper()} from {trial_dir.name}")

    if not models:
        raise RuntimeError(
            "No models loaded. Check the trial directories and their checkpoints."
        )

    return models, required_architectures


def build_dataset_for_architecture(architecture: str, config: dict[str, Any]):
    """Create the evaluation dataset for a chosen model architecture."""
    dataset_model_type = "unet" if architecture == "pix2pix" else architecture
    dataset = MRIDataset(
        data_dir=Path(config["data_dir"]),
        model_type=dataset_model_type,
        split_file=Path(config["split_file"]),
        split_key=config["split_key"],
        acceleration=config["acceleration"],
        use_artifacts=True,
    )
    return dataset


def get_baseline_image(
    batch: dict[str, Any],
    architecture_set: set[str],
    device: torch.device,
    target_shape: tuple[int, int],
):
    """Build the zero-filled baseline image from the undersampled MRI input."""
    if "varnet" in architecture_set:
        masked_kspace = batch["varnet"]["masked_kspace"].to(device)
        with torch.no_grad():
            zero_filled = fastmri.ifft2c(masked_kspace)
            zero_filled_abs = fastmri.complex_abs(zero_filled)
            zero_filled_rss = fastmri.rss(zero_filled_abs, dim=1)
            zero_filled_np = zero_filled_rss.squeeze().cpu().numpy()
            return center_crop_numpy(zero_filled_np, target_shape)

    default_arch = next(iter(architecture_set))
    input_tensor = (
        batch[default_arch]
        .get("input_image", batch[default_arch].get("unet_input"))
        .to(device)
    )
    return input_tensor.squeeze().cpu().numpy()


def run_comparison(config: dict[str, Any]) -> None:
    """Run the comparison workflow for the configured reconstruction models."""
    seed_everything(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    models, required_architectures = load_models(config["trial_dirs"], device)
    datasets: dict[str, MRIDataset] = {}
    loaders: dict[str, DataLoader] = {}

    print("\nInitializing datasets...")
    for arch in sorted(required_architectures):
        dataset = build_dataset_for_architecture(arch, config)
        datasets[arch] = dataset
        loaders[arch] = DataLoader(dataset, batch_size=1, shuffle=False)
        print(f"[{arch.upper()}] Dataset ready. Total samples: {len(dataset)}")

    iters = {arch: iter(loader) for arch, loader in loaders.items()}
    slice_index = int(config["slice_index"])

    print(f"\nSkipping to slice index {slice_index}...")
    for _ in range(slice_index):
        for arch in required_architectures:
            next(iters[arch])

    batches = {arch: next(it) for arch, it in iters.items()}
    first_arch = next(iter(required_architectures))
    targets = batches[first_arch]["target"].to(device)
    target_img = targets.squeeze().cpu().numpy()
    print(f"Target image shape: {targets.shape}")

    baseline_img = get_baseline_image(
        batches, required_architectures, device, targets.shape[-2:]
    )

    predictions: list[dict[str, Any]] = []
    with torch.no_grad():
        for model_info in models:
            model_type = model_info["type"]
            current_batch = batches[model_type]

            if model_type == "varnet":
                pred = model_info["model"](
                    current_batch["masked_kspace"].to(device),
                    current_batch["mask"].to(device),
                    current_batch["num_low_frequencies"].to(device),
                )
            elif model_type in {"unet", "pix2pix"}:
                input_tensor = current_batch.get(
                    "input_image", current_batch.get("unet_input")
                ).to(device)
                pred = model_info["model"](input_tensor)
            else:
                raise ValueError(f"Unsupported model type: {model_type}")

            pred_np = pred.squeeze().cpu().numpy()
            pred_cropped = center_crop_numpy(pred_np, targets.shape[-2:])
            predictions.append({"name": model_info["name"], "image": pred_cropped})

    plot_data = [
        {
            "name": "Input (Baseline)",
            "image": baseline_img,
            "mse": float(np.mean((baseline_img - target_img) ** 2)),
            "l1": float(np.mean(np.abs(baseline_img - target_img))),
        }
    ]

    for pred_info in predictions:
        pred_image = pred_info["image"]
        plot_data.append(
            {
                "name": pred_info["name"],
                "image": pred_image,
                "mse": float(np.mean((pred_image - target_img) ** 2)),
                "l1": float(np.mean(np.abs(pred_image - target_img))),
            }
        )

    plot_data.append(
        {
            "name": "Ground Truth (Clean)",
            "image": target_img,
            "mse": 0.0,
            "l1": 0.0,
        }
    )

    num_cols = len(plot_data)
    fig, axes = plt.subplots(2, num_cols, figsize=(5 * num_cols, 10))
    if num_cols == 1:
        axes = np.expand_dims(axes, axis=1)

    for col_idx, data in enumerate(plot_data):
        img = data["image"]
        metrics_title = f"{data['name']}\nMSE: {data['mse']:.6f} | L1: {data['l1']:.6f}"

        ax_auto = axes[0, col_idx]
        ax_auto.imshow(img, cmap="gray")
        ax_auto.set_title(f"[Auto Scale]\n{metrics_title}")
        ax_auto.axis("off")

        ax_fixed = axes[1, col_idx]
        ax_fixed.imshow(img, cmap="gray", vmin=0.0, vmax=1.0)
        ax_fixed.set_title(f"[Fixed Scale 0-1]\n{metrics_title}")
        ax_fixed.axis("off")

    fig.tight_layout()

    output_path = Path(config["output_path"]) if config.get("output_path") else None
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=300, bbox_inches="tight")
        print(f"Saved comparison plot to: {output_path}")

    if config.get("show_plot", True):
        plt.show()
    plt.close(fig)


app = typer.Typer(
    help=(
        "Compare reconstructions from one or more trained MRI models against a target "
        "slice and inspect baseline, prediction, and ground truth images."
    )
)


@app.callback()
def main(
    config: Path = typer.Option(
        CONFIG_PATH,
        "--config",
        help="Optional YAML or JSON config file. CLI values override the file values.",
    ),
    data_dir: Optional[str] = typer.Option(
        None,
        "--data-dir",
        help="Folder with MRI data files.",
    ),
    split_file: Optional[str] = typer.Option(
        None,
        "--split-file",
        help="JSON file describing the data split used for evaluation.",
    ),
    split_key: Optional[str] = typer.Option(
        None,
        "--split-key",
        help="Split name to evaluate.",
    ),
    acceleration: Optional[int] = typer.Option(
        None,
        "--acceleration",
        help="Acceleration factor used to build the undersampled k-space data.",
    ),
    slice_index: Optional[int] = typer.Option(
        None,
        "--slice-index",
        help="Index of the slice to compare from the test set.",
    ),
    trial_dirs: Optional[list[str]] = typer.Option(
        None,
        "--trial-dir",
        help="Path to a checkpoint directory. Repeat this argument for multiple models.",  # noqa: E501
    ),
    output: Optional[Path] = typer.Option(
        None,
        "--output",
        help="Optional path to save the comparison figure instead of showing it.",
    ),
    show_plot: bool = typer.Option(
        True,
        "--show/--no-show",
        help="Display the comparison plot after generating it.",
    ),
) -> None:
    """Entry point for the reconstruction comparison script."""
    merged_config = parse_args(
        config=config,
        data_dir=data_dir,
        split_file=split_file,
        split_key=split_key,
        acceleration=acceleration,
        slice_index=slice_index,
        trial_dirs=trial_dirs,
        output=output,
        show_plot=show_plot,
    )
    run_comparison(merged_config)


if __name__ == "__main__":
    app()
