"""Per-patch seismic amplitude normalization and robust noise-level estimation."""

from __future__ import annotations

import numpy as np
from scipy.signal import convolve2d


def compute_scale(patch: np.ndarray, method: str = "std", eps: float = 1e-6) -> float:
    """Compute a positive scalar normalization factor for a 2D seismic window."""
    arr = np.asarray(patch, dtype=np.float32)
    method_key = method.lower()
    if method_key == "std":
        scale = float(np.std(arr))
    elif method_key in {"max_abs", "maxabs", "absmax"}:
        scale = float(np.max(np.abs(arr)))
    elif method_key == "rms":
        scale = float(np.sqrt(np.mean(arr**2)))
    elif method_key == "none":
        return 1.0
    else:
        raise ValueError(f"Unsupported normalization method: {method!r}. Use 'std', 'max_abs', 'rms', or 'none'.")
    return max(scale, eps)


def normalize_patch(
    patch: np.ndarray,
    method: str = "std",
    remove_mean: bool = True,
    eps: float = 1e-6,
) -> tuple[np.ndarray, float, float]:
    """Normalize a single 2D seismic patch independently.

    Returns:
        ``(normalized_patch, mean_offset, scale)`` so inverse scaling is exact.
    """
    arr = np.asarray(patch, dtype=np.float32)
    mean_offset = float(np.mean(arr)) if remove_mean else 0.0
    centered = arr - mean_offset
    scale = compute_scale(centered, method=method, eps=eps)
    return (centered / scale).astype(np.float32), mean_offset, scale


def normalize_pair(
    noisy: np.ndarray,
    clean: np.ndarray,
    method: str = "std",
    remove_mean: bool = True,
    eps: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Normalize a ``(noisy, clean)`` pair using statistics computed ONLY from ``noisy``.

    Using ``noisy``'s mean and scale guarantees identical preprocessing between training
    and real-field inference (where clean ground truth is unavailable) while preserving
    exact residual linearity: ``norm(noisy) - norm(clean) == (noisy - clean) / scale``.
    """
    noisy_arr = np.asarray(noisy, dtype=np.float32)
    clean_arr = np.asarray(clean, dtype=np.float32)
    mean_offset = float(np.mean(noisy_arr)) if remove_mean else 0.0
    noisy_c = noisy_arr - mean_offset
    clean_c = clean_arr - mean_offset
    scale = compute_scale(noisy_c, method=method, eps=eps)
    return (noisy_c / scale).astype(np.float32), (clean_c / scale).astype(np.float32), mean_offset, scale


def estimate_noise_sigma(patch: np.ndarray, eps: float = 1e-6) -> float:
    """Estimate scalar noise sigma from a single 2D seismic patch via 2D Laplacian MAD."""
    arr = np.asarray(patch, dtype=np.float64)
    if arr.shape[0] < 3 or arr.shape[1] < 3:
        return max(float(np.std(arr)), eps)
    kernel = np.array(
        [[1.0, -2.0, 1.0], [-2.0, 4.0, -2.0], [1.0, -2.0, 1.0]],
        dtype=np.float64,
    ) / 6.0
    detail = convolve2d(arr, kernel, mode="valid")
    med = float(np.median(detail))
    mad = float(np.median(np.abs(detail - med)))
    return max(mad / 0.67448975, eps)
