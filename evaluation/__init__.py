"""Quantitative evaluation metrics, spectral diagnostics, and standalone visualizations."""

from evaluation.metrics import (
    aggregate_metrics,
    compute_average_fft_spectrum,
    compute_psnr,
    compute_residual_energy_ratio,
    compute_signal_leakage_corr,
    compute_snr,
    compute_ssim,
    evaluate_patch,
)
from evaluation.visualize import (
    plot_fft_spectrum,
    plot_seismic_section,
    save_diagnostic_figures,
)

__all__ = [
    "aggregate_metrics",
    "compute_average_fft_spectrum",
    "compute_psnr",
    "compute_residual_energy_ratio",
    "compute_signal_leakage_corr",
    "compute_snr",
    "compute_ssim",
    "evaluate_patch",
    "plot_fft_spectrum",
    "plot_seismic_section",
    "save_diagnostic_figures",
]
