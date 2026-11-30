"""CLI evaluation pipeline for neural checkpoints and classical geophysical baselines.

Exports:
- ``per_window_metrics.csv``: per-patch SNR, PSNR, SSIM, and signal leakage diagnostics.
- ``summary_metrics.csv``: median-aggregated metrics across test windows.
- ``fft_spectrum.csv``: average amplitude spectrum before and after denoising.
- Standalone PNG figures for median-representative and edge-case (worst-SNR) windows.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import torch

from data.loaders import build_dataloaders
from evaluation.metrics import (
    aggregate_metrics,
    compute_average_fft_spectrum,
    evaluate_patch,
)
from evaluation.visualize import save_diagnostic_figures
from models.baselines import BandpassFilterBaseline, FKFilterBaseline, SVDFilterBaseline
from models.vit_denoiser import build_model_from_config
from utils.config import load_config
from utils.logging_utils import CSVLogger
from utils.reproducibility import set_seed


def evaluate_model_on_loader(
    model_or_filter: Any,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
    output_dir: str | Path,
    dt: float = 0.004,
    scenario_name: str = "eval",
    save_plots: bool = True,
) -> dict[str, float]:
    """Run inference over a DataLoader, log CSV diagnostics, and save standalone figures."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    is_torch_module = isinstance(model_or_filter, torch.nn.Module)
    if is_torch_module:
        model_or_filter.eval()
        model_or_filter.to(device)

    per_window_rows: list[dict[str, Any]] = []
    noisy_patches: list[np.ndarray] = []
    denoised_patches: list[np.ndarray] = []
    clean_patches: list[np.ndarray] = []
    sample_ids: list[str] = []
    any_clean = False

    with torch.no_grad():
        for batch in loader:
            noisy = batch["noisy"].to(device)
            noise_level = batch["noise_level"].to(device)
            clean = batch["clean"]
            has_clean_flags = batch["has_clean"]
            group_ids = batch["group_id"]
            batch_sample_ids = batch["sample_id"]

            if is_torch_module:
                denoised = model_or_filter(noisy, noise_level=noise_level)
            else:
                denoised = model_or_filter(noisy)

            noisy_np = noisy.detach().cpu().numpy()[:, 0]
            denoised_np = denoised.detach().cpu().numpy()[:, 0]
            clean_np = clean.detach().cpu().numpy()[:, 0]

            for i in range(noisy_np.shape[0]):
                has_clean = bool(has_clean_flags[i])
                c_patch = clean_np[i] if has_clean else None
                metrics = evaluate_patch(noisy_np[i], denoised_np[i], clean=c_patch)
                row: dict[str, Any] = {
                    "scenario": scenario_name,
                    "sample_id": str(batch_sample_ids[i]),
                    "group_id": str(group_ids[i]),
                    "has_clean": has_clean,
                    **metrics,
                }
                per_window_rows.append(row)
                noisy_patches.append(noisy_np[i])
                denoised_patches.append(denoised_np[i])
                sample_ids.append(str(batch_sample_ids[i]))
                if has_clean and c_patch is not None:
                    clean_patches.append(c_patch)
                    any_clean = True

    summary = aggregate_metrics(per_window_rows)
    summary_row: dict[str, Any] = {"scenario": scenario_name, **summary}

    # Save structured CSVs
    CSVLogger(out_dir / "per_window_metrics.csv").log_many(per_window_rows)
    CSVLogger(out_dir / "summary_metrics.csv").log(summary_row)

    # Average FFT amplitude spectrum across test windows
    freqs_hz, noisy_fft = compute_average_fft_spectrum(noisy_patches, dt=dt)
    _, denoised_fft = compute_average_fft_spectrum(denoised_patches, dt=dt)
    clean_fft: np.ndarray | None = None
    if any_clean and len(clean_patches) == len(noisy_patches):
        _, clean_fft = compute_average_fft_spectrum(clean_patches, dt=dt)

    fft_rows = [
        {
            "freq_hz": float(freqs_hz[idx]),
            "noisy_amp": float(noisy_fft[idx]),
            "denoised_amp": float(denoised_fft[idx]),
            "clean_amp": float(clean_fft[idx]) if clean_fft is not None else "",
        }
        for idx in range(len(freqs_hz))
    ]
    CSVLogger(out_dir / "fft_spectrum.csv").log_many(fft_rows)

    if save_plots and noisy_patches:
        plots_dir = out_dir / "figures"
        # Pick representative median window and edge-case (lowest output SNR or highest residual energy)
        if any_clean and all("snr_db" in r for r in per_window_rows):
            snrs = np.array([float(r["snr_db"]) for r in per_window_rows])
            median_idx = int(np.argsort(snrs)[len(snrs) // 2])
            edge_idx = int(np.argmin(snrs))
        else:
            res_ratios = np.array([float(r["residual_energy_ratio"]) for r in per_window_rows])
            median_idx = int(np.argsort(res_ratios)[len(res_ratios) // 2])
            edge_idx = int(np.argmax(res_ratios))

        save_diagnostic_figures(
            output_dir=plots_dir,
            noisy=noisy_patches[median_idx],
            denoised=denoised_patches[median_idx],
            freqs_hz=freqs_hz,
            noisy_fft=noisy_fft,
            denoised_fft=denoised_fft,
            clean=clean_patches[median_idx] if any_clean and len(clean_patches) == len(noisy_patches) else None,
            clean_fft=clean_fft,
            prefix=f"{scenario_name}_median",
            dt=dt,
        )
        if edge_idx != median_idx:
            save_diagnostic_figures(
                output_dir=plots_dir,
                noisy=noisy_patches[edge_idx],
                denoised=denoised_patches[edge_idx],
                freqs_hz=freqs_hz,
                noisy_fft=noisy_fft,
                denoised_fft=denoised_fft,
                clean=clean_patches[edge_idx] if any_clean and len(clean_patches) == len(noisy_patches) else None,
                clean_fft=clean_fft,
                prefix=f"{scenario_name}_edge_case",
                dt=dt,
            )

    return summary


def build_classical_filter(name: str, cfg: dict[str, Any]) -> Any:
    key = name.lower()
    if key == "bandpass":
        return BandpassFilterBaseline(
            lowcut_hz=float(cfg.get("lowcut_hz", 5.0)),
            highcut_hz=float(cfg.get("highcut_hz", 60.0)),
            sample_rate_hz=float(cfg.get("sample_rate_hz", 250.0)),
            order=int(cfg.get("order", 4)),
        )
    if key == "svd":
        return SVDFilterBaseline(
            rank=cfg.get("rank", 12),
            energy_ratio=cfg.get("energy_ratio", None),
        )
    if key == "fk":
        return FKFilterBaseline(
            dt=float(cfg.get("dt", 0.004)),
            dx=float(cfg.get("dx", 12.5)),
            min_velocity=float(cfg.get("min_velocity", 1500.0)),
            fmax_hz=float(cfg.get("fmax_hz", 80.0)),
        )
    raise ValueError(f"Unknown classical baseline filter: {name!r}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate SeismicViTDenoiser or baselines on seismic data.")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML configuration file.")
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to trained PyTorch checkpoint.")
    parser.add_argument(
        "--classical-baseline",
        type=str,
        default=None,
        choices=["bandpass", "svd", "fk"],
        help="Evaluate a classical geophysical filter instead of a neural checkpoint.",
    )
    parser.add_argument("--split", type=str, default="test", choices=["train", "val", "test"])
    parser.add_argument("--scenario-name", type=str, default="eval", help="Label recorded in CSV outputs.")
    parser.add_argument("--output-dir", type=str, default="runs/eval", help="Directory for CSVs and plots.")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--dt", type=float, default=None, help="Vertical sampling interval in seconds (defaults to config data.dt).")
    parser.add_argument("--no-plots", action="store_true", help="Skip generating PNG diagnostic figures.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    seed = int(args.seed if args.seed is not None else cfg.get("seed", 42))
    set_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    batch_size = int(args.batch_size or cfg.get("training", {}).get("batch_size", 16))
    num_workers = int(cfg.get("training", {}).get("num_workers", 0))

    loaders = build_dataloaders(
        cfg["data"],
        batch_size=batch_size,
        num_workers=num_workers,
        seed=seed,
        splits=(args.split,),
    )

    if args.classical_baseline is not None:
        model_or_filter = build_classical_filter(args.classical_baseline, cfg.get("classical", {}))
    else:
        if args.checkpoint is None:
            raise ValueError("Provide either --checkpoint or --classical-baseline.")
        ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
        model_cfg = ckpt.get("model_config") or cfg.get("model")
        if model_cfg is None:
            raise ValueError("Model configuration not found in checkpoint or YAML config.")
        model = build_model_from_config(model_cfg)
        model.load_state_dict(ckpt["model_state_dict"])
        model_or_filter = model

    dt = float(args.dt if args.dt is not None else cfg.get("data", {}).get("dt", 0.004))
    summary = evaluate_model_on_loader(
        model_or_filter=model_or_filter,
        loader=loaders[args.split],
        device=device,
        output_dir=args.output_dir,
        dt=dt,
        scenario_name=args.scenario_name,
        save_plots=not args.no_plots,
    )
    print(f"[{args.scenario_name}] Evaluation summary:")
    for key, val in summary.items():
        print(f"  {key}: {val:.4f}")


if __name__ == "__main__":
    main()
