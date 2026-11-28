"""Shared PyTorch training, validation, and checkpointing engine."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from evaluation.metrics import aggregate_metrics, evaluate_patch
from models.losses import SeismicDenoisingLoss
from utils.logging_utils import CSVLogger


def train_one_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: SeismicDenoisingLoss,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    grad_clip: float = 1.0,
    scaler: torch.cuda.amp.GradScaler | None = None,
) -> dict[str, float]:
    """Run a single training epoch and return mean loss components."""
    model.train()
    totals: dict[str, float] = {
        "loss_total": 0.0,
        "loss_residual": 0.0,
        "loss_spectral": 0.0,
        "loss_gradient": 0.0,
    }
    num_batches = 0
    use_amp = scaler is not None and device.type == "cuda"

    for batch in loader:
        noisy = batch["noisy"].to(device, non_blocking=True)
        clean = batch["clean"].to(device, non_blocking=True)
        noise_level = batch["noise_level"].to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        if use_amp and scaler is not None:
            with torch.amp.autocast("cuda"):
                _, pred_noise = model(noisy, noise_level=noise_level, return_noise=True)
                loss, comps = criterion(pred_noise, noisy, clean)
            scaler.scale(loss).backward()
            if grad_clip > 0.0:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            _, pred_noise = model(noisy, noise_level=noise_level, return_noise=True)
            loss, comps = criterion(pred_noise, noisy, clean)
            loss.backward()
            if grad_clip > 0.0:
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

        for k in totals:
            totals[k] += comps[k]
        num_batches += 1

    denom = max(num_batches, 1)
    return {k: v / denom for k, v in totals.items()}


@torch.no_grad()
def validate_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: SeismicDenoisingLoss,
    device: torch.device,
) -> dict[str, float]:
    """Evaluate model on validation split, reporting loss and median SNR/PSNR/SSIM."""
    model.eval()
    loss_sum = 0.0
    num_batches = 0
    per_window: list[dict[str, float]] = []

    for batch in loader:
        noisy = batch["noisy"].to(device, non_blocking=True)
        clean = batch["clean"].to(device, non_blocking=True)
        noise_level = batch["noise_level"].to(device, non_blocking=True)
        has_clean_flags = batch["has_clean"]

        denoised, pred_noise = model(noisy, noise_level=noise_level, return_noise=True)
        loss, _ = criterion(pred_noise, noisy, clean)
        loss_sum += float(loss.detach().item())
        num_batches += 1

        noisy_np = noisy.detach().cpu().numpy()[:, 0]
        denoised_np = denoised.detach().cpu().numpy()[:, 0]
        clean_np = clean.detach().cpu().numpy()[:, 0]
        for i in range(noisy_np.shape[0]):
            c = clean_np[i] if bool(has_clean_flags[i]) else None
            per_window.append(evaluate_patch(noisy_np[i], denoised_np[i], clean=c))

    agg = aggregate_metrics(per_window)
    agg["val_loss"] = loss_sum / max(num_batches, 1)
    return agg


def fit_denoiser(
    model: nn.Module,
    train_loader: torch.utils.data.DataLoader,
    val_loader: torch.utils.data.DataLoader,
    criterion: SeismicDenoisingLoss,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None,
    device: torch.device,
    epochs: int,
    output_dir: str | Path,
    model_config: dict[str, Any],
    grad_clip: float = 1.0,
    use_amp: bool = False,
) -> dict[str, Any]:
    """Full training loop with CSV epoch logging and best-checkpoint tracking."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    logger = CSVLogger(
        out_dir / "train_log.csv",
        fieldnames=[
            "epoch",
            "lr",
            "train_loss_total",
            "train_loss_residual",
            "train_loss_spectral",
            "train_loss_gradient",
            "val_loss",
            "val_median_snr_db",
            "val_median_snr_gain_db",
            "val_median_psnr_db",
            "val_median_ssim",
            "val_median_signal_leakage_corr",
            "epoch_time_sec",
        ],
    )

    model.to(device)
    scaler = torch.amp.GradScaler("cuda") if (use_amp and device.type == "cuda") else None

    best_score = -np.inf
    best_ckpt_path = out_dir / "best.pt"
    last_ckpt_path = out_dir / "last.pt"
    history: list[dict[str, Any]] = []

    for epoch in range(1, epochs + 1):
        t0 = time.perf_counter()
        train_stats = train_one_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            grad_clip=grad_clip,
            scaler=scaler,
        )
        val_stats = validate_epoch(
            model=model,
            loader=val_loader,
            criterion=criterion,
            device=device,
        )
        if scheduler is not None:
            scheduler.step()

        elapsed = time.perf_counter() - t0
        lr_now = float(optimizer.param_groups[0]["lr"])
        row = {
            "epoch": epoch,
            "lr": lr_now,
            "train_loss_total": train_stats["loss_total"],
            "train_loss_residual": train_stats["loss_residual"],
            "train_loss_spectral": train_stats["loss_spectral"],
            "train_loss_gradient": train_stats["loss_gradient"],
            "val_loss": val_stats.get("val_loss", float("nan")),
            "val_median_snr_db": val_stats.get("median_snr_db", float("nan")),
            "val_median_snr_gain_db": val_stats.get("median_snr_gain_db", float("nan")),
            "val_median_psnr_db": val_stats.get("median_psnr_db", float("nan")),
            "val_median_ssim": val_stats.get("median_ssim", float("nan")),
            "val_median_signal_leakage_corr": val_stats.get("median_signal_leakage_corr", float("nan")),
            "epoch_time_sec": elapsed,
        }
        logger.log(row)
        history.append(row)

        # Select best checkpoint by median validation SNR (fallback to -val_loss)
        score = val_stats.get("median_snr_db", -val_stats.get("val_loss", float("inf")))
        ckpt_payload = {
            "epoch": epoch,
            "model_config": model_config,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "val_metrics": val_stats,
        }
        torch.save(ckpt_payload, last_ckpt_path)
        if score > best_score:
            best_score = score
            torch.save(ckpt_payload, best_ckpt_path)

        print(
            f"Epoch {epoch:03d}/{epochs:03d} | lr={lr_now:.2e} | "
            f"train_loss={train_stats['loss_total']:.4f} | val_loss={val_stats['val_loss']:.4f} | "
            f"val_med_SNR={val_stats.get('median_snr_db', float('nan')):.2f} dB | "
            f"val_med_SSIM={val_stats.get('median_ssim', float('nan')):.4f} | {elapsed:.1f}s"
        )

    return {
        "best_checkpoint": best_ckpt_path,
        "last_checkpoint": last_ckpt_path,
        "best_score": float(best_score),
        "history": history,
    }
