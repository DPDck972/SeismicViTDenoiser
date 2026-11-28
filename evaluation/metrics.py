"""Quantitative seismic denoising metrics, spectral analysis, and robust aggregation.

Aggregates SNR, PSNR, and SSIM across test windows using the **median** as the primary
summary statistic to remain robust against outlier seismic windows.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
from scipy.ndimage import gaussian_filter


def compute_snr(clean: np.ndarray, estimate: np.ndarray, eps: float = 1e-12) -> float:
    """Compute Signal-to-Noise Ratio (dB) between clean reference and estimate."""
    c = np.asarray(clean, dtype=np.float64)
    e = np.asarray(estimate, dtype=np.float64)
    signal_power = float(np.sum(c**2))
    noise_power = float(np.sum((c - e) ** 2))
    return float(10.0 * np.log10(max(signal_power, eps) / max(noise_power, eps)))


def compute_psnr(
    clean: np.ndarray,
    estimate: np.ndarray,
    data_range: float | None = None,
    eps: float = 1e-12,
) -> float:
    """Compute Peak Signal-to-Noise Ratio (dB) between clean reference and estimate."""
    c = np.asarray(clean, dtype=np.float64)
    e = np.asarray(estimate, dtype=np.float64)
    mse = float(np.mean((c - e) ** 2))
    if data_range is None:
        data_range = float(np.max(c) - np.min(c))
    data_range = max(data_range, eps)
    return float(20.0 * np.log10(data_range) - 10.0 * np.log10(max(mse, eps)))


def compute_ssim(
    clean: np.ndarray,
    estimate: np.ndarray,
    data_range: float | None = None,
    sigma: float = 1.5,
    k1: float = 0.01,
    k2: float = 0.03,
    eps: float = 1e-12,
) -> float:
    """Compute 2D Structural Similarity Index (Wang et al., 2004) with Gaussian windowing."""
    x = np.asarray(clean, dtype=np.float64)
    y = np.asarray(estimate, dtype=np.float64)
    if data_range is None:
        data_range = float(max(np.max(x) - np.min(x), np.max(y) - np.min(y)))
    data_range = max(data_range, eps)

    c1 = (k1 * data_range) ** 2
    c2 = (k2 * data_range) ** 2

    mu_x = gaussian_filter(x, sigma=sigma)
    mu_y = gaussian_filter(y, sigma=sigma)

    mu_x2 = mu_x * mu_x
    mu_y2 = mu_y * mu_y
    mu_xy = mu_x * mu_y

    sigma_x2 = np.maximum(gaussian_filter(x * x, sigma=sigma) - mu_x2, 0.0)
    sigma_y2 = np.maximum(gaussian_filter(y * y, sigma=sigma) - mu_y2, 0.0)
    sigma_xy = gaussian_filter(x * y, sigma=sigma) - mu_xy

    num = (2.0 * mu_xy + c1) * (2.0 * sigma_xy + c2)
    den = (mu_x2 + mu_y2 + c1) * (sigma_x2 + sigma_y2 + c2)
    ssim_map = num / np.maximum(den, eps)
    return float(np.mean(ssim_map))


def compute_signal_leakage_corr(
    clean: np.ndarray,
    residual: np.ndarray,
    eps: float = 1e-12,
) -> float:
    """Compute absolute Pearson correlation between clean signal and residual (`input - output`).

    Lower values indicate less coherent geological signal leaking into the removed residual.
    """
    c = np.asarray(clean, dtype=np.float64).ravel()
    r = np.asarray(residual, dtype=np.float64).ravel()
    c = c - np.mean(c)
    r = r - np.mean(r)
    denom = float(np.linalg.norm(c) * np.linalg.norm(r))
    if denom <= eps:
        return 0.0
    return float(abs(np.dot(c, r) / denom))


def compute_residual_energy_ratio(
    noisy: np.ndarray,
    denoised: np.ndarray,
    eps: float = 1e-12,
) -> float:
    """Compute fraction of noisy input energy removed into the residual (`||r||^2 / ||x_noisy||^2`)."""
    n = np.asarray(noisy, dtype=np.float64)
    r = n - np.asarray(denoised, dtype=np.float64)
    return float(np.sum(r**2) / max(float(np.sum(n**2)), eps))


def compute_average_fft_spectrum(
    patches: Sequence[np.ndarray] | np.ndarray,
    dt: float = 0.004,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute average 1D amplitude spectrum along the vertical time axis (axis 0).

    Args:
        patches: Collection of 2D patches ``(H, W)`` or 3D array ``(N, H, W)``.
        dt: Vertical sampling interval in seconds (default 4 ms -> Nyquist 125 Hz).

    Returns:
        ``(freqs_hz, mean_amplitude_spectrum)``
    """
    arr = np.asarray(patches, dtype=np.float64)
    if arr.ndim == 2:
        arr = arr[None, ...]
    if arr.ndim != 3:
        raise ValueError(f"Expected 2D (H, W) or 3D (N, H, W) array, got shape {arr.shape}")

    nt = arr.shape[1]
    spec = np.abs(np.fft.rfft(arr, axis=1)) / nt
    mean_amp = np.mean(spec, axis=(0, 2))
    freqs = np.fft.rfftfreq(nt, d=dt)
    return freqs.astype(np.float64), mean_amp.astype(np.float64)


def evaluate_patch(
    noisy: np.ndarray,
    denoised: np.ndarray,
    clean: np.ndarray | None = None,
) -> dict[str, float]:
    """Evaluate a single 2D seismic patch, supporting both supervised and field-only modes."""
    residual = noisy - denoised
    metrics: dict[str, float] = {
        "residual_energy_ratio": compute_residual_energy_ratio(noisy, denoised),
        "denoised_std": float(np.std(denoised)),
        "residual_std": float(np.std(residual)),
    }
    if clean is not None:
        in_snr = compute_snr(clean, noisy)
        out_snr = compute_snr(clean, denoised)
        metrics["input_snr_db"] = in_snr
        metrics["snr_db"] = out_snr
        metrics["snr_gain_db"] = out_snr - in_snr
        metrics["psnr_db"] = compute_psnr(clean, denoised)
        metrics["ssim"] = compute_ssim(clean, denoised)
        metrics["signal_leakage_corr"] = compute_signal_leakage_corr(clean, residual)
    return metrics


def aggregate_metrics(per_window: Sequence[Mapping[str, Any]]) -> dict[str, float]:
    """Aggregate per-window metrics using **median** (primary) alongside IQR and mean."""
    if not per_window:
        return {}

    numeric_keys = [
        k
        for k, v in per_window[0].items()
        if not isinstance(v, (bool, np.bool_)) and isinstance(v, (int, float, np.floating, np.integer))
    ]
    summary: dict[str, float] = {"num_windows": float(len(per_window))}
    for key in numeric_keys:
        vals = np.array([float(row[key]) for row in per_window if key in row], dtype=np.float64)
        vals = vals[np.isfinite(vals)]
        if vals.size == 0:
            continue
        q25, q50, q75 = np.percentile(vals, [25.0, 50.0, 75.0])
        summary[f"median_{key}"] = float(q50)
        summary[f"iqr_{key}"] = float(q75 - q25)
        summary[f"mean_{key}"] = float(np.mean(vals))
    return summary
