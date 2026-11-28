"""Standalone geophysical diagnostic plotting utilities.

Generates separate, clean, publication-ready figures for:
1. Noisy seismic input section
2. Denoised seismic output section
3. Residual section (`input - output`) for signal leakage inspection
4. Average FFT amplitude spectrum comparison
5. Optional clean ground-truth reference section
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _symmetric_clip(arr: np.ndarray, percentile: float = 99.0) -> float:
    vmax = float(np.percentile(np.abs(arr), percentile))
    return max(vmax, 1e-6)


def plot_seismic_section(
    section: np.ndarray,
    output_path: str | Path,
    title: str,
    dt: float = 0.004,
    vmin: float | None = None,
    vmax: float | None = None,
    cmap: str = "seismic",
    dpi: int = 200,
) -> Path:
    """Save a standalone 2D seismic section image with consistent amplitude scaling."""
    arr = np.asarray(section, dtype=np.float32)
    nt, nx = arr.shape
    time_ms = np.arange(nt) * dt * 1000.0

    if vmax is None or vmin is None:
        clip = _symmetric_clip(arr)
        vmin, vmax = -clip, clip

    fig, ax = plt.subplots(figsize=(6.0, 5.2), dpi=dpi)
    im = ax.imshow(
        arr,
        cmap=cmap,
        aspect="auto",
        vmin=vmin,
        vmax=vmax,
        extent=[0, nx - 1, float(time_ms[-1]), float(time_ms[0])],
        interpolation="bilinear",
    )
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.set_xlabel("Trace Index", fontsize=10)
    ax.set_ylabel("Time (ms)", fontsize=10)
    cbar = fig.colorbar(im, ax=ax, pad=0.02, shrink=0.92)
    cbar.set_label("Normalized Amplitude", fontsize=9)
    fig.tight_layout()

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_fft_spectrum(
    freqs_hz: np.ndarray,
    noisy_amp: np.ndarray,
    denoised_amp: np.ndarray,
    output_path: str | Path,
    clean_amp: np.ndarray | None = None,
    title: str = "Average FFT Amplitude Spectrum",
    db_scale: bool = False,
    dpi: int = 200,
) -> Path:
    """Save a standalone comparison of average 1D FFT amplitude spectra."""
    eps = 1e-8

    def _transform(vals: np.ndarray) -> np.ndarray:
        if db_scale:
            return 20.0 * np.log10(np.maximum(vals, eps))
        return vals

    fig, ax = plt.subplots(figsize=(6.4, 4.4), dpi=dpi)
    ax.plot(freqs_hz, _transform(noisy_amp), label="Noisy Input", color="#d62728", alpha=0.85, linewidth=1.6)
    ax.plot(freqs_hz, _transform(denoised_amp), label="Denoised Output", color="#1f77b4", linewidth=2.0)
    if clean_amp is not None:
        ax.plot(
            freqs_hz,
            _transform(clean_amp),
            label="Clean Reference",
            color="#2ca02c",
            linestyle="--",
            linewidth=1.8,
        )

    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.set_xlabel("Frequency (Hz)", fontsize=10)
    ax.set_ylabel("Amplitude (dB)" if db_scale else "Mean Amplitude", fontsize=10)
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(frameon=True, fontsize=9)
    fig.tight_layout()

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return out


def save_diagnostic_figures(
    output_dir: str | Path,
    noisy: np.ndarray,
    denoised: np.ndarray,
    freqs_hz: np.ndarray,
    noisy_fft: np.ndarray,
    denoised_fft: np.ndarray,
    clean: np.ndarray | None = None,
    clean_fft: np.ndarray | None = None,
    prefix: str = "sample",
    dt: float = 0.004,
) -> dict[str, Path]:
    """Generate the four (plus optional clean reference) standalone diagnostic plots.

    Uses a shared symmetric amplitude scale derived from ``noisy`` across the noisy,
    denoised, residual, and clean panels so signal attenuation and leakage are directly
    comparable by eye.
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    clip = _symmetric_clip(noisy, percentile=99.0)
    vmin, vmax = -clip, clip
    residual = noisy - denoised

    paths: dict[str, Path] = {
        "noisy_input": plot_seismic_section(
            noisy,
            out_dir / f"{prefix}_noisy_input.png",
            title=f"Noisy Seismic Input ({prefix})",
            dt=dt,
            vmin=vmin,
            vmax=vmax,
        ),
        "denoised_output": plot_seismic_section(
            denoised,
            out_dir / f"{prefix}_denoised_output.png",
            title=f"Denoised Seismic Output ({prefix})",
            dt=dt,
            vmin=vmin,
            vmax=vmax,
        ),
        "residual_section": plot_seismic_section(
            residual,
            out_dir / f"{prefix}_residual_section.png",
            title=f"Residual Section: Input - Output ({prefix})",
            dt=dt,
            vmin=vmin,
            vmax=vmax,
        ),
        "fft_spectrum": plot_fft_spectrum(
            freqs_hz=freqs_hz,
            noisy_amp=noisy_fft,
            denoised_amp=denoised_fft,
            clean_amp=clean_fft,
            output_path=out_dir / f"{prefix}_fft_spectrum.png",
            title=f"Average FFT Amplitude Spectrum ({prefix})",
        ),
    }
    if clean is not None:
        paths["clean_reference"] = plot_seismic_section(
            clean,
            out_dir / f"{prefix}_clean_reference.png",
            title=f"Clean Reference ({prefix})",
            dt=dt,
            vmin=vmin,
            vmax=vmax,
        )
    return paths
