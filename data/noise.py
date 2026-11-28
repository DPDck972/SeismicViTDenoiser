"""Diverse seismic noise generators for robust pre-training and cross-domain transfer.

Supports:
- Additive white Gaussian noise (AWGN) across a continuous SNR range.
- Non-IID spatially varying Gaussian noise (inspired by Meng et al., 2022).
- Band-limited / colored seismic noise & low-frequency marine swell noise (inspired by Barros et al.).
- Real noise bank mixing (e.g., extracted swell/field noise patches).
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.signal import butter, sosfiltfilt


def _scale_noise_to_snr(clean: np.ndarray, raw_noise: np.ndarray, snr_db: float, eps: float = 1e-8) -> np.ndarray:
    signal_power = float(np.mean(clean.astype(np.float64) ** 2))
    noise_power = float(np.mean(raw_noise.astype(np.float64) ** 2))
    if signal_power <= eps or noise_power <= eps:
        return np.zeros_like(clean, dtype=np.float32)
    target_noise_power = signal_power / (10.0 ** (snr_db / 10.0))
    gain = np.sqrt(target_noise_power / noise_power)
    return (raw_noise * gain).astype(np.float32)


def add_gaussian_noise(
    clean: np.ndarray,
    snr_db: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, float]:
    """Add white Gaussian noise calibrated to ``snr_db``."""
    raw = rng.standard_normal(size=clean.shape).astype(np.float32)
    noise = _scale_noise_to_snr(clean, raw, snr_db)
    noisy = (clean + noise).astype(np.float32)
    sigma = float(np.std(noise))
    return noisy, sigma


def add_non_iid_noise(
    clean: np.ndarray,
    snr_db: float,
    rng: np.random.Generator,
    smooth_sigma: tuple[float, float] = (12.0, 12.0),
) -> tuple[np.ndarray, float]:
    """Add spatially varying (non-IID) pixel-wise Gaussian noise."""
    raw = rng.standard_normal(size=clean.shape).astype(np.float32)
    envelope = np.abs(gaussian_filter(rng.standard_normal(size=clean.shape), sigma=smooth_sigma)) + 0.25
    modulated = (raw * envelope).astype(np.float32)
    noise = _scale_noise_to_snr(clean, modulated, snr_db)
    noisy = (clean + noise).astype(np.float32)
    sigma = float(np.std(noise))
    return noisy, sigma


def add_colored_noise(
    clean: np.ndarray,
    snr_db: float,
    rng: np.random.Generator,
    lowcut_norm: float = 0.02,
    highcut_norm: float = 0.22,
    lateral_smooth: float = 1.5,
) -> tuple[np.ndarray, float]:
    """Add low-frequency / band-limited correlated noise mimicking marine swell or colored noise."""
    raw = rng.standard_normal(size=clean.shape).astype(np.float64)
    sos = butter(3, [lowcut_norm, highcut_norm], btype="bandpass", output="sos")
    padlen = min(15, clean.shape[0] - 1)
    colored = sosfiltfilt(sos, raw, axis=0, padlen=max(padlen, 0))
    if lateral_smooth > 0.0:
        colored = gaussian_filter(colored, sigma=(0.0, lateral_smooth))
    noise = _scale_noise_to_snr(clean, colored.astype(np.float32), snr_db)
    noisy = (clean + noise).astype(np.float32)
    sigma = float(np.std(noise))
    return noisy, sigma


def mix_real_noise(
    clean: np.ndarray,
    real_noise_patch: np.ndarray,
    snr_db: float,
) -> tuple[np.ndarray, float]:
    """Mix an empirical field/swell noise patch onto a clean seismic patch at target ``snr_db``."""
    if real_noise_patch.shape != clean.shape:
        raise ValueError(
            f"Real noise patch shape {real_noise_patch.shape} does not match clean shape {clean.shape}"
        )
    noise = _scale_noise_to_snr(clean, real_noise_patch.astype(np.float32), snr_db)
    noisy = (clean + noise).astype(np.float32)
    sigma = float(np.std(noise))
    return noisy, sigma


class SeismicNoiseAugmentor:
    """Composite noise synthesizer combining Gaussian, non-IID, colored/swell, and real noise."""

    def __init__(
        self,
        snr_range_db: tuple[float, float] = (-2.0, 12.0),
        noise_types: Sequence[str] = ("gaussian", "non_iid", "colored"),
        noise_probs: Sequence[float] | None = None,
        real_noise_bank: Sequence[np.ndarray] | None = None,
        conditioning_mode: str = "sigma",
    ) -> None:
        self.snr_range_db = (float(snr_range_db[0]), float(snr_range_db[1]))
        self.noise_types = list(noise_types)
        self.real_noise_bank = list(real_noise_bank) if real_noise_bank is not None else []
        self.conditioning_mode = conditioning_mode.lower()

        if "real" in self.noise_types and not self.real_noise_bank:
            self.noise_types = [t for t in self.noise_types if t != "real"]
        if not self.noise_types:
            self.noise_types = ["gaussian"]

        if noise_probs is not None and len(noise_probs) == len(self.noise_types):
            probs = np.asarray(noise_probs, dtype=np.float64)
            self.probs = probs / probs.sum()
        else:
            self.probs = np.full(len(self.noise_types), 1.0 / len(self.noise_types), dtype=np.float64)

    def __call__(
        self,
        clean: np.ndarray,
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, float, float]:
        """Corrupt ``clean`` with a randomly drawn noise type and SNR.

        Returns:
            ``(x_noisy, noise_sigma, snr_db)``
        """
        snr_db = float(rng.uniform(self.snr_range_db[0], self.snr_range_db[1]))
        kind = str(rng.choice(self.noise_types, p=self.probs))

        if kind == "gaussian":
            noisy, sigma = add_gaussian_noise(clean, snr_db, rng)
        elif kind == "non_iid":
            noisy, sigma = add_non_iid_noise(clean, snr_db, rng)
        elif kind == "colored":
            noisy, sigma = add_colored_noise(clean, snr_db, rng)
        elif kind == "mixed":
            # Combine white Gaussian + low-frequency swell/colored noise
            n1, _ = add_gaussian_noise(clean, snr_db + 2.0, rng)
            n2, _ = add_colored_noise(clean, snr_db + 3.0, rng)
            raw_mix = (n1 - clean) + (n2 - clean)
            noise = _scale_noise_to_snr(clean, raw_mix, snr_db)
            noisy = (clean + noise).astype(np.float32)
            sigma = float(np.std(noise))
        elif kind == "real" and self.real_noise_bank:
            idx = int(rng.integers(0, len(self.real_noise_bank)))
            noisy, sigma = mix_real_noise(clean, self.real_noise_bank[idx], snr_db)
        else:
            noisy, sigma = add_gaussian_noise(clean, snr_db, rng)

        return noisy, sigma, snr_db
