"""Procedural geophysical synthetic 2D seismic section generator.

Generates realistic clean 2D seismic reflectivity sections convolved with Ricker wavelets,
incorporating folded layers, dipping reflectors, normal/reverse faults, and lateral
amplitude variations. Supports distinct domain styles (`synth_a`, `synth_b`, `field_like`)
for offline testing and cross-domain generalization experiments.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import convolve


def ricker_wavelet(f0_hz: float, dt: float = 0.004, length_s: float = 0.128) -> np.ndarray:
    """Create a zero-phase Ricker wavelet of dominant frequency ``f0_hz``."""
    half_samples = max(int(round(0.5 * length_s / dt)), 4)
    t = np.arange(-half_samples, half_samples + 1, dtype=np.float64) * dt
    pi2_f2_t2 = (np.pi * f0_hz * t) ** 2
    wavelet = (1.0 - 2.0 * pi2_f2_t2) * np.exp(-pi2_f2_t2)
    return wavelet.astype(np.float32)


def generate_seismic_section(
    height: int = 256,
    width: int = 256,
    domain: str = "synth_a",
    dt: float = 0.004,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Generate a synthetic 2D clean seismic section of shape ``(height, width)``.

    Args:
        height: Number of vertical time/depth samples.
        width: Number of horizontal seismic traces.
        domain: Structural distribution style:
            - ``"synth_a"``: Layered folds and moderate normal faults (Marmousi-like, 25-40 Hz).
            - ``"synth_b"``: Steeper dips, anticlines/salt flank curvature, higher-freq wavelet (35-55 Hz).
            - ``"field_like"``: Lower-frequency marine reflections (18-30 Hz) with lateral attenuation
              and gentle dipping unconformities.
        dt: Vertical sampling interval in seconds (default 4 ms).
        rng: NumPy random generator for reproducible section synthesis.

    Returns:
        Clean 2D seismic section ``(height, width)`` as float32.
    """
    if rng is None:
        rng = np.random.default_rng(42)

    domain_key = domain.lower()
    if domain_key == "synth_a":
        n_horizons = int(rng.integers(14, 24))
        freq_range = (24.0, 38.0)
        dip_scale = 0.12
        fold_amp = float(rng.uniform(4.0, 12.0))
        n_faults = int(rng.integers(1, 3))
    elif domain_key == "synth_b":
        n_horizons = int(rng.integers(18, 30))
        freq_range = (36.0, 54.0)
        dip_scale = 0.25
        fold_amp = float(rng.uniform(10.0, 22.0))
        n_faults = int(rng.integers(2, 4))
    elif domain_key in {"field_like", "field"}:
        n_horizons = int(rng.integers(12, 20))
        freq_range = (16.0, 28.0)
        dip_scale = 0.08
        fold_amp = float(rng.uniform(2.0, 8.0))
        n_faults = int(rng.integers(0, 2))
    else:
        raise ValueError(f"Unknown synthetic domain style: {domain!r}")

    reflectivity = np.zeros((height, width), dtype=np.float32)
    x = np.linspace(0.0, 1.0, width, dtype=np.float64)

    # Global structural folding field
    fold_freq = float(rng.uniform(1.0, 2.5))
    fold_phase = float(rng.uniform(0.0, 2.0 * np.pi))
    base_fold = fold_amp * np.sin(2.0 * np.pi * fold_freq * x + fold_phase)
    base_dip = float(rng.uniform(-dip_scale, dip_scale)) * height * (x - 0.5)

    # Faults: linear fault planes shifting reflector depth on one side
    faults: list[tuple[float, float, float]] = []
    for _ in range(n_faults):
        fx0 = float(rng.uniform(0.2, 0.8))
        fslope = float(rng.uniform(-0.35, 0.35))
        fthrow = float(rng.uniform(5.0, 16.0)) * float(rng.choice([-1.0, 1.0]))
        faults.append((fx0, fslope, fthrow))

    horizon_depths = np.sort(rng.uniform(0.05 * height, 0.95 * height, size=n_horizons))
    for z0 in horizon_depths:
        amp = float(rng.uniform(0.25, 1.0)) * float(rng.choice([-1.0, 1.0]))
        lateral_mod = 1.0 + 0.25 * np.sin(
            2.0 * np.pi * float(rng.uniform(0.5, 2.0)) * x + float(rng.uniform(0, 2 * np.pi))
        )
        local_dip = float(rng.uniform(-0.04, 0.04)) * height * (x - 0.5)
        z_curve = z0 + base_fold * (0.6 + 0.4 * (z0 / height)) + base_dip + local_dip

        for fx0, fslope, fthrow in faults:
            fault_x = fx0 + fslope * ((z0 / height) - 0.5)
            z_curve = z_curve + fthrow * (x > fault_x)

        for ix in range(width):
            zf = z_curve[ix]
            zi = int(np.floor(zf))
            frac = float(zf - zi)
            val = amp * float(lateral_mod[ix])
            if 0 <= zi < height:
                reflectivity[zi, ix] += val * (1.0 - frac)
            if 0 <= zi + 1 < height:
                reflectivity[zi + 1, ix] += val * frac

    # Convolve each trace vertically with a zero-phase Ricker wavelet
    f0 = float(rng.uniform(freq_range[0], freq_range[1]))
    wavelet = ricker_wavelet(f0_hz=f0, dt=dt)
    section = np.empty_like(reflectivity)
    for ix in range(width):
        section[:, ix] = convolve(reflectivity[:, ix], wavelet, mode="same")

    # Normalize baseline section RMS to ~1.0 before windowing
    std = float(np.std(section))
    if std > 1e-6:
        section = (section / std).astype(np.float32)
    return section
