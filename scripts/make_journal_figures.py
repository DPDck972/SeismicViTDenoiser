#!/usr/bin/env python3
"""Generate publication-grade seismic figures matching the visual conventions of
Zhao et al. (2026, J. Geophys. Eng.) and Barros et al. (2024).

Produces all 8 figures for `projfinallatex/seismicvit_report.tex`:
  1. fig_patchify.png                (Real Marmousi reflection window, p=16, 8, 4 grids)
  2. fig_qualitative_comparison.png  (Full unseen Marmousi test shot gather, 2x5 JGE Fig. 4 style)
  3. fig_trace_comparison.png        (Single-trace waveform overlay, JGE Fig. 9 style)
  4. fig_quantitative_bars.png       (Marmousi & SEAM SNR/SSIM grouped bars, JGE Fig. 5 style)
  5. fig_fft_spectrum.png            (3,843-window average Barros FFT amplitude spectrum)
  6. fig_seam_zeroshot.png           (Full SEAM shot gather + red-box zoom, Barros Fig. 10 style)
  7. fig_reate_potiguar_zeroshot.png (Full onshore REATE 2D migrated section + 508-win FFT)
  8. fig_mobil_avo_marine.png        (Full Mobil AVO Line 12 shot gather + 600-win FFT, JGE Fig. 7 style)
"""
from __future__ import annotations

import csv
import glob
from pathlib import Path
import numpy as np
import segyio
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Rectangle

from data.loaders import build_dataset_from_config
from data.normalization import estimate_noise_sigma, normalize_pair, normalize_patch
from models.vit_denoiser import build_model_from_config
from models.baselines import FKFilterBaseline
from utils.config import load_config

# ---------------------------------------------------------------------------
# Global Journal Styling (J. Geophys. Eng. / Barros et al. clean aesthetics)
# ---------------------------------------------------------------------------
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 7.5,
    "axes.linewidth": 0.55,
    "axes.edgecolor": "#444444",
    "xtick.major.width": 0.5,
    "ytick.major.width": 0.5,
    "xtick.major.size": 2.4,
    "ytick.major.size": 2.4,
    "xtick.labelsize": 6.2,
    "ytick.labelsize": 6.2,
    "axes.labelsize": 7.0,
    "legend.frameon": True,
    "legend.edgecolor": "#CCCCCC",
    "legend.facecolor": "white",
    "legend.framealpha": 0.92,
    "savefig.facecolor": "white",
    "savefig.edgecolor": "white",
})

ROOT = Path("/scratch/global/rdmsouza/SeismicViTDenoiser")
OUT = ROOT / "runs/journal_figures"
OUT.mkdir(parents=True, exist_ok=True)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {DEVICE}")


def load_ckpt_model(ckpt_path: Path) -> torch.nn.Module:
    ckpt = torch.load(ckpt_path, map_location=DEVICE, weights_only=False)
    m = build_model_from_config(ckpt["model_config"])
    m.load_state_dict(ckpt["model_state_dict"])
    m.to(DEVICE).eval()
    return m


def read_segy_shot(path: Path, shot_idx: int, traces_per_shot: int) -> np.ndarray:
    """Read a single 2D shot gather as float32 array of shape (nsamples, traces_per_shot)."""
    start = shot_idx * traces_per_shot
    with segyio.open(str(path), ignore_geometry=True) as f:
        traces = np.stack([f.trace[start + i] for i in range(traces_per_shot)], axis=1)
    return traces.astype(np.float32)


def read_segy_full(path: Path) -> tuple[np.ndarray, float]:
    """Read entire 2D SEG-Y line as float32 (nsamples, ntraces) and dt in seconds."""
    with segyio.open(str(path), ignore_geometry=True) as f:
        dt_s = float(segyio.tools.dt(f)) / 1e6
        traces = np.stack([f.trace[i] for i in range(f.tracecount)], axis=1)
    return traces.astype(np.float32), dt_s


@torch.no_grad()
def tile_infer_2d(
    model: torch.nn.Module,
    noisy_2d: np.ndarray,
    clean_2d: np.ndarray | None = None,
    patch_size: int = 128,
    batch_size: int = 32,
) -> np.ndarray:
    """Exact non-overlapping 128x128 tiled inference matching dataset normalization/conditioning."""
    H, W = noisy_2d.shape
    pad_h = (patch_size - H % patch_size) % patch_size
    pad_w = (patch_size - W % patch_size) % patch_size
    noisy_p = np.pad(noisy_2d, ((0, pad_h), (0, pad_w)), mode="reflect")
    clean_p = np.pad(clean_2d, ((0, pad_h), (0, pad_w)), mode="reflect") if clean_2d is not None else None

    Hp, Wp = noisy_p.shape
    out_p = np.zeros_like(noisy_p, dtype=np.float32)

    xs, sigmas, coords, norms = [], [], [], []
    for r in range(0, Hp, patch_size):
        for c in range(0, Wp, patch_size):
            npatch = noisy_p[r:r + patch_size, c:c + patch_size]
            if float(np.std(npatch)) < 1e-8:
                out_p[r:r + patch_size, c:c + patch_size] = npatch
                continue
            if clean_p is not None:
                cpatch = clean_p[r:r + patch_size, c:c + patch_size]
                n_norm, c_norm, mu, scale = normalize_pair(npatch, cpatch, method="std")
                sigma = float(np.std(n_norm - c_norm))
            else:
                n_norm, mu, scale = normalize_patch(npatch, method="std")
                sigma = float(estimate_noise_sigma(n_norm))
            xs.append(n_norm)
            sigmas.append(sigma)
            coords.append((r, c))
            norms.append((mu, scale))

    for i in range(0, len(xs), batch_size):
        xb = torch.from_numpy(np.stack(xs[i:i + batch_size], axis=0)).unsqueeze(1).to(DEVICE)
        sb = torch.tensor(sigmas[i:i + batch_size], dtype=torch.float32, device=DEVICE)
        yb = model(xb, noise_level=sb).squeeze(1).cpu().numpy()
        for j, pred in enumerate(yb):
            r, c = coords[i + j]
            mu, scale = norms[i + j]
            out_p[r:r + patch_size, c:c + patch_size] = pred * scale + mu

    return out_p[:H, :W]


def run_fk_2d(noisy_2d: np.ndarray, dt: float, dx: float = 12.5, vmin: float = 1500.0, fmax: float = 100.0) -> np.ndarray:
    fk = FKFilterBaseline(dt=dt, dx=dx, min_velocity=vmin, fmax_hz=fmax)
    return fk(noisy_2d.astype(np.float32)).astype(np.float32)


def add_ext_label(ax, label: str, x: float = -0.18, y: float = 1.01, fontsize: float = 9.0):
    ax.text(
        x, y, label,
        transform=ax.transAxes,
        fontfamily="serif",
        fontsize=fontsize,
        fontweight="normal",
        color="black",
        va="top",
        ha="right",
    )


def add_red_arrow(ax, xy: tuple[float, float], xytext: tuple[float, float]):
    ax.annotate(
        "",
        xy=xy,
        xytext=xytext,
        arrowprops=dict(arrowstyle="-|>", color="#C81D25", lw=1.2, mutation_scale=8.5),
    )


def snr_db(clean: np.ndarray, est: np.ndarray) -> float:
    num = float(np.sum(clean ** 2))
    den = float(np.sum((clean - est) ** 2)) + 1e-12
    return 10.0 * np.log10(num / den)


@torch.no_grad()
def compute_mean_fft_over_dataset(dataset, models_dict: dict[str, torch.nn.Module], fk_filter, max_samples: int | None = None, dt: float = 0.002):
    """Compute average 1D vertical FFT amplitude spectrum across dataset windows."""
    n = len(dataset) if max_samples is None else min(len(dataset), max_samples)
    batch_size = 64
    accum = {"noisy": None, "clean": None}
    for k in models_dict:
        accum[k] = None
    if fk_filter is not None:
        accum["fk"] = None

    has_clean = bool(dataset[0]["has_clean"])
    H = dataset[0]["noisy"].shape[-2]
    freqs = np.fft.rfftfreq(H, d=dt)

    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        items = [dataset[i] for i in range(start, end)]
        xb = torch.stack([it["noisy"] for it in items], dim=0).to(DEVICE)
        sb = torch.stack([it["noise_level"] for it in items], dim=0).to(DEVICE)

        x_np = xb.squeeze(1).cpu().numpy()
        spec_n = np.abs(np.fft.rfft(x_np, axis=1)).mean(axis=2).sum(axis=0)
        accum["noisy"] = spec_n if accum["noisy"] is None else accum["noisy"] + spec_n

        if has_clean:
            cb = torch.stack([it["clean"] for it in items], dim=0).squeeze(1).numpy()
            spec_c = np.abs(np.fft.rfft(cb, axis=1)).mean(axis=2).sum(axis=0)
            accum["clean"] = spec_c if accum["clean"] is None else accum["clean"] + spec_c

        if fk_filter is not None:
            fk_out = np.stack([fk_filter(arr) for arr in x_np], axis=0)
            spec_fk = np.abs(np.fft.rfft(fk_out, axis=1)).mean(axis=2).sum(axis=0)
            accum["fk"] = spec_fk if accum["fk"] is None else accum["fk"] + spec_fk

        for name, mdl in models_dict.items():
            yb = mdl(xb, noise_level=sb).squeeze(1).cpu().numpy()
            spec_y = np.abs(np.fft.rfft(yb, axis=1)).mean(axis=2).sum(axis=0)
            accum[name] = spec_y if accum[name] is None else accum[name] + spec_y

    for k in list(accum.keys()):
        if accum[k] is not None:
            accum[k] = accum[k] / float(n)
    return freqs, accum


# ===========================================================================
# Load Trained Phase 3 Checkpoints
# ===========================================================================
print("Loading Phase 3 checkpoints...")
m_vit8 = load_ckpt_model(ROOT / "runs/barros_and_reate_vit_p8/01_vit_barros_swell/best.pt")
m_vitnc = load_ckpt_model(ROOT / "runs/phase3_barros/phase3_barros_vit_nocond/best.pt")
m_unet = load_ckpt_model(ROOT / "runs/phase3_barros/phase3_barros_unet/best.pt")
m_dncnn = load_ckpt_model(ROOT / "runs/phase3_barros/phase3_barros_dncnn/best.pt")

# ===========================================================================
# FIGURE 1: Patch Tokenization on Real Unseen Marmousi Window (JGE Fig. 3 style)
# ===========================================================================
print("Generating fig_patchify.png...")
marm_clean_path = ROOT / "data/raw/barros_extracted/clean/parceirosbr/iaufrj/dados-sinteticos/8s/2ms/Noisy_5x_1/Dataset_Sintetico_14_clean.sgy"
marm_noisy_path = ROOT / "data/raw/barros_extracted/N2_SNR2/Seismic_D_noisy.sgy"

# Unseen test shot 380 (in test split: shot_357 .. shot_419)
shot_marm_clean_full = read_segy_shot(marm_clean_path, shot_idx=380, traces_per_shot=600)
shot_marm_noisy_full = read_segy_shot(marm_noisy_path, shot_idx=380, traces_per_shot=600)

# Extract a rich 128x128 dipping reflection zone for patchify schematic (2.304 - 2.560 s, traces 128-256)
patch_win = shot_marm_clean_full[1152:1280, 128:256]
vmax_p = float(np.percentile(np.abs(patch_win), 98.5))
fig, axes = plt.subplots(1, 3, figsize=(5.4, 2.05), dpi=300)
patch_specs = [(16, 64, "(a)"), (8, 256, "(b)"), (4, 1024, "(c)")]
for idx, (p, ntok, lbl) in enumerate(patch_specs):
    ax = axes[idx]
    ax.imshow(
        patch_win,
        cmap="seismic",
        vmin=-vmax_p,
        vmax=vmax_p,
        aspect="auto",
        extent=[128, 256, 2.560, 2.304],
    )
    # Draw crisp patch grid lines
    for y_i in range(0, 129, p):
        t_val = 2.304 + y_i * 0.002
        ax.axhline(t_val, color="#1A1A1A", lw=0.50 if p >= 8 else 0.28, alpha=0.65)
    for x_i in range(0, 129, p):
        ax.axvline(128 + x_i, color="#1A1A1A", lw=0.50 if p >= 8 else 0.28, alpha=0.65)
    ax.set_xlabel("Trace number", labelpad=2)
    if idx == 0:
        ax.set_ylabel("Time (s)", labelpad=2)
    else:
        ax.set_yticklabels([])
    ax.set_title(f"$p={p}$ ($N={ntok}$)", fontsize=7.5, pad=3.5)
    ax.text(-0.10 if idx > 0 else -0.28, 1.13, lbl, transform=ax.transAxes, fontfamily="serif", fontsize=8.8, va="top", ha="right")

fig.subplots_adjust(left=0.13, right=0.98, top=0.83, bottom=0.22, wspace=0.22)
fig.savefig(OUT / "fig_patchify.png", dpi=300)
plt.close(fig)

# ===========================================================================
# FIGURE 2: Full Unseen Marmousi Shot Gather Comparison (JGE Fig. 4 style)
# ===========================================================================
print("Generating fig_qualitative_comparison.png (full unseen Marmousi shot 380)...")
# Crop 0.0 - 4.096 s (2048 samples = 16*128) x 512 traces (traces 44..556)
marm_clean = shot_marm_clean_full[:2048, 44:556]
marm_noisy = shot_marm_noisy_full[:2048, 44:556]

marm_fk = run_fk_2d(marm_noisy, dt=0.002, dx=12.5, vmin=1500.0, fmax=100.0)
marm_dncnn = tile_infer_2d(m_dncnn, marm_noisy, marm_clean)
marm_unet = tile_infer_2d(m_unet, marm_noisy, marm_clean)
marm_vit8 = tile_infer_2d(m_vit8, marm_noisy, marm_clean)

print(
    f"Marmousi shot 380 full-gather SNR (dB): Noisy={snr_db(marm_clean, marm_noisy):.2f}, "
    f"f-k={snr_db(marm_clean, marm_fk):.2f}, DnCNN={snr_db(marm_clean, marm_dncnn):.2f}, "
    f"UNet={snr_db(marm_clean, marm_unet):.2f}, ViT(p=8)={snr_db(marm_clean, marm_vit8):.2f}"
)

vmax_m = float(np.percentile(np.abs(marm_clean), 98.5))
ext_m = [0, 512, 4.096, 0.0]

fig = plt.figure(figsize=(10.8, 5.2), dpi=300)
gs = GridSpec(2, 6, width_ratios=[1, 1, 1, 1, 1, 0.055], wspace=0.28, hspace=0.22, left=0.06, right=0.945, top=0.955, bottom=0.085)

top_panels = [
    ("(a)", marm_clean),
    ("(c)", marm_fk),
    ("(e)", marm_dncnn),
    ("(g)", marm_unet),
    ("(i)", marm_vit8),
]
bot_panels = [
    ("(b)", marm_noisy),
    ("(d)", marm_noisy - marm_fk),
    ("(f)", marm_noisy - marm_dncnn),
    ("(h)", marm_noisy - marm_unet),
    ("(j)", marm_noisy - marm_vit8),
]

im_ref = None
for col, (lbl, img) in enumerate(top_panels):
    ax = fig.add_subplot(gs[0, col])
    im_ref = ax.imshow(img, cmap="seismic", vmin=-vmax_m, vmax=vmax_m, aspect="auto", extent=ext_m)
    if col == 0:
        ax.set_ylabel("Time (s)", labelpad=1.5)
    ax.set_xlabel("Trace number", labelpad=1.5)
    ax.set_xticks([0, 128, 256, 384, 512])
    ax.set_yticks([0, 1, 2, 3, 4])
    add_ext_label(ax, lbl, x=-0.24 if col == 0 else -0.14, y=1.03, fontsize=9.0)
    # Red arrow pointing to weak deep dipping reflections
    add_red_arrow(ax, xy=(260, 2.85), xytext=(340, 3.55))

for col, (lbl, img) in enumerate(bot_panels):
    ax = fig.add_subplot(gs[1, col])
    ax.imshow(img, cmap="seismic", vmin=-vmax_m, vmax=vmax_m, aspect="auto", extent=ext_m)
    if col == 0:
        ax.set_ylabel("Time (s)", labelpad=1.5)
    ax.set_xlabel("Trace number", labelpad=1.5)
    ax.set_xticks([0, 128, 256, 384, 512])
    ax.set_yticks([0, 1, 2, 3, 4])
    add_ext_label(ax, lbl, x=-0.24 if col == 0 else -0.14, y=1.03, fontsize=9.0)

cax = fig.add_subplot(gs[:, 5])
cbar = fig.colorbar(im_ref, cax=cax)
cbar.set_label("Amplitude", fontsize=7.0, labelpad=2)
cbar.ax.tick_params(labelsize=6.0)
fig.savefig(OUT / "fig_qualitative_comparison.png", dpi=300)
plt.close(fig)

# ===========================================================================
# FIGURE 3: Single-Trace Waveform Comparison (JGE Fig. 9 style)
# ===========================================================================
print("Generating fig_trace_comparison.png (Marmousi shot 380 swell-corrupted trace)...")
t_axis = np.arange(marm_clean.shape[0]) * 0.002
mask_t = (t_axis >= 2.2) & (t_axis <= 4.0)
t_sub = t_axis[mask_t]

# Pick the reflection-rich trace within 2.2-4.0 s whose input SNR is closest to 2.0 dB
best_tr, best_diff = 256, 1e9
for cand in range(60, 480):
    c_tr = marm_clean[mask_t, cand]
    n_tr = marm_noisy[mask_t, cand]
    if float(np.std(c_tr)) < 0.35 * float(np.std(marm_clean[mask_t])):
        continue
    s_val = snr_db(c_tr, n_tr)
    if abs(s_val - 2.0) < best_diff:
        best_diff = abs(s_val - 2.0)
        best_tr = cand

tr_idx = best_tr
tr_clean = marm_clean[mask_t, tr_idx]
scale_tr = float(np.max(np.abs(tr_clean))) + 1e-8
tr_clean_n = tr_clean / scale_tr
tr_noisy_n = marm_noisy[mask_t, tr_idx] / scale_tr
tr_unet_n = marm_unet[mask_t, tr_idx] / scale_tr
tr_vit_n = marm_vit8[mask_t, tr_idx] / scale_tr
print(
    f"Selected trace {tr_idx} (2.2-4.0 s): Noisy SNR={snr_db(tr_clean, marm_noisy[mask_t, tr_idx]):.2f} dB, "
    f"UNet={snr_db(tr_clean, marm_unet[mask_t, tr_idx]):.2f} dB, "
    f"ViT(p=8)={snr_db(tr_clean, marm_vit8[mask_t, tr_idx]):.2f} dB"
)

fig, axes = plt.subplots(3, 1, figsize=(4.5, 4.4), dpi=300, sharex=True)
trace_specs = [
    ("(a)", tr_noisy_n, "Noisy"),
    ("(b)", tr_unet_n, "U-Net"),
    ("(c)", tr_vit_n, "SeismicViT"),
]
ymax_tr = min(1.8, max(1.2, float(np.max(np.abs(tr_noisy_n))) * 1.08))
for idx, (lbl, curve, name) in enumerate(trace_specs):
    ax = axes[idx]
    ax.plot(t_sub, tr_clean_n, color="#2B6CB0", lw=0.85, label="Clean")
    ax.plot(t_sub, curve, color="#D62728", lw=0.72, ls="--", alpha=0.92, label=name)
    ax.set_ylabel("Amplitude", labelpad=2)
    ax.set_ylim(-ymax_tr, ymax_tr)
    ax.set_xlim(2.2, 4.0)
    ax.legend(loc="lower right", fontsize=6.2, handlelength=1.8, borderpad=0.35)
    add_ext_label(ax, lbl, x=-0.12, y=1.04, fontsize=9.0)
axes[-1].set_xlabel("Time (s)", labelpad=2)
fig.subplots_adjust(left=0.16, right=0.97, top=0.96, bottom=0.10, hspace=0.18)
fig.savefig(OUT / "fig_trace_comparison.png", dpi=300)
plt.close(fig)

# ===========================================================================
# FIGURE 4: Quantitative Histogram Bars (JGE Fig. 5 & Fig. 8 style)
# ===========================================================================
print("Generating fig_quantitative_bars.png (Marmousi & SEAM)...")
marm_methods = [
    ("f-k", ROOT / "runs/barros_and_reate_vit_p8/02_barros_baseline_fk/summary_metrics.csv"),
    ("ViT\n(p=4)", ROOT / "runs/phase3_barros/phase3_barros_vit_p4/test_eval/summary_metrics.csv"),
    ("ViT\n(p=16)", ROOT / "runs/phase3_barros/phase3_barros_vit_p16/test_eval/summary_metrics.csv"),
    ("DnCNN", ROOT / "runs/phase3_barros/phase3_barros_dncnn/test_eval/summary_metrics.csv"),
    ("ViT\nNo-Cond", ROOT / "runs/phase3_barros/phase3_barros_vit_nocond/test_eval/summary_metrics.csv"),
    ("SeismicViT\n(p=8)", ROOT / "runs/barros_and_reate_vit_p8/01_vit_barros_swell/test_eval/summary_metrics.csv"),
    ("U-Net", ROOT / "runs/phase3_barros/phase3_barros_unet/test_eval/summary_metrics.csv"),
]

# Read Marmousi metrics directly from CSVs
labels_b, marm_snrs, marm_ssims = [], [], []
for lbl, p in marm_methods:
    with open(p) as f:
        r = list(csv.DictReader(f))[-1]
    labels_b.append(lbl)
    marm_snrs.append(float(r["median_snr_db"]))
    marm_ssims.append(float(r["median_ssim"]))

# Read SEAM metrics directly from expanded eval CSVs
seam_map = {
    "f-k": ROOT / "runs/expanded_eval/barros_seam_zero_shot/fk/summary_metrics.csv",
    "ViT\n(p=4)": ROOT / "runs/expanded_eval/barros_seam_zero_shot/vit_p4_adaln/summary_metrics.csv",
    "ViT\n(p=16)": ROOT / "runs/expanded_eval/barros_seam_zero_shot/vit_p16_adaln/summary_metrics.csv",
    "DnCNN": ROOT / "runs/expanded_eval/barros_seam_zero_shot/dncnn/summary_metrics.csv",
    "ViT\nNo-Cond": ROOT / "runs/expanded_eval/barros_seam_zero_shot/vit_p8_nocond/summary_metrics.csv",
    "SeismicViT\n(p=8)": ROOT / "runs/expanded_eval/barros_seam_zero_shot/vit_p8_adaln/summary_metrics.csv",
    "U-Net": ROOT / "runs/expanded_eval/barros_seam_zero_shot/unet/summary_metrics.csv",
}
seam_snrs, seam_ssims = [], []
for lbl in labels_b:
    p = seam_map[lbl]
    with open(p) as f:
        r = list(csv.DictReader(f))[-1]
    seam_snrs.append(float(r["median_snr_db"]))
    seam_ssims.append(float(r["median_ssim"]))

fig, axes = plt.subplots(2, 1, figsize=(4.6, 4.5), dpi=300)
panel_data = [
    ("(a)", marm_snrs, marm_ssims, 39.0, "Barros Seismic_D (Marmousi)"),
    ("(b)", seam_snrs, seam_ssims, 29.0, "Barros Seismic_B (SEAM, zero-shot)"),
]
x = np.arange(len(labels_b))
w = 0.36
for idx, (lbl, snr_vals, ssim_vals, ymax, subtitle) in enumerate(panel_data):
    ax1 = axes[idx]
    ax2 = ax1.twinx()
    b1 = ax1.bar(x - w / 2, snr_vals, w, color="#4C82B6", label="Median SNR (dB)", edgecolor="none")
    b2 = ax2.bar(x + w / 2, ssim_vals, w, color="#F28E2B", label="Median SSIM", edgecolor="none")
    ax1.set_ylim(0, ymax)
    ax2.set_ylim(0, 1.18)
    ax1.set_ylabel("Median SNR (dB)", fontsize=6.8)
    ax2.set_ylabel("Median SSIM", fontsize=6.8)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels_b, fontsize=6.1)
    ax1.set_title(subtitle, fontsize=7.2, pad=3.5)
    for rect, v in zip(b1, snr_vals):
        ax1.text(rect.get_x() + rect.get_width() / 2, v + ymax * 0.015, f"{v:.1f}", ha="center", va="bottom", fontsize=5.5)
    for rect, v in zip(b2, ssim_vals):
        ax2.text(rect.get_x() + rect.get_width() / 2, v + 0.018, f"{v:.2f}", ha="center", va="bottom", fontsize=5.5)
    if idx == 0:
        h1, l1 = ax1.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        fig.legend(h1 + h2, l1 + l2, loc="upper center", bbox_to_anchor=(0.51, 0.995), fontsize=6.5, ncol=2, frameon=False)
    add_ext_label(ax1, lbl, x=-0.12, y=1.13, fontsize=9.0)

fig.subplots_adjust(left=0.14, right=0.87, top=0.885, bottom=0.095, hspace=0.42)
fig.savefig(OUT / "fig_quantitative_bars.png", dpi=300)
plt.close(fig)

# ===========================================================================
# FIGURE 5: Average 1D Vertical FFT Spectrum (3,843 Barros Test Windows)
# ===========================================================================
print("Generating fig_fft_spectrum.png (3,843 Barros test windows)...")
cfg_barros = load_config(ROOT / "configs/train_barros_swell_vit_p8.yaml")
ds_barros_test = build_dataset_from_config(cfg_barros["data"], split="test", seed=42)
fk_barros = FKFilterBaseline(dt=0.002, dx=12.5, min_velocity=1500.0, fmax_hz=100.0)

freqs_b, specs_b = compute_mean_fft_over_dataset(
    ds_barros_test,
    {"vit8": m_vit8, "unet": m_unet, "dncnn": m_dncnn},
    fk_filter=fk_barros,
    max_samples=None,
    dt=0.002,
)

mask_f = freqs_b <= 125.0
fig, ax = plt.subplots(figsize=(4.5, 2.75), dpi=300)
ax.plot(freqs_b[mask_f], specs_b["noisy"][mask_f], color="#999999", lw=1.0, ls=":", label="Noisy (swell)")
ax.plot(freqs_b[mask_f], specs_b["fk"][mask_f], color="#7F7F7F", lw=0.9, ls="-.", label=r"$f\mathrm{-}k$ filter")
ax.plot(freqs_b[mask_f], specs_b["clean"][mask_f], color="#111111", lw=1.35, label="Clean reference")
ax.plot(freqs_b[mask_f], specs_b["unet"][mask_f], color="#F28E2B", lw=1.0, ls="--", label="U-Net")
ax.plot(freqs_b[mask_f], specs_b["dncnn"][mask_f], color="#2CA02C", lw=0.95, ls=":", label="DnCNN")
ax.plot(freqs_b[mask_f], specs_b["vit8"][mask_f], color="#18509F", lw=1.1, ls="-", alpha=0.92, label="SeismicViT ($p=8$)")
ax.axvline(15.0, color="#C81D25", lw=0.75, ls="--", alpha=0.65)
ymax_fft = float(np.max(specs_b["noisy"][mask_f])) * 1.12
ax.text(17.0, ymax_fft * 0.90, "Swell band (<15 Hz)", color="#C81D25", fontsize=6.4)
ax.set_xlabel("Frequency (Hz)")
ax.set_ylabel("Mean FFT amplitude")
ax.set_xlim(0, 125)
ax.set_ylim(0, ymax_fft)
ax.legend(loc="upper right", fontsize=6.3)
fig.subplots_adjust(left=0.14, right=0.97, top=0.95, bottom=0.17)
fig.savefig(OUT / "fig_fft_spectrum.png", dpi=300)
plt.close(fig)

# ===========================================================================
# FIGURE 6: Full Unseen SEAM (Seismic_B) Shot Gather + Zoom (Barros Fig. 10 style)
# ===========================================================================
print("Generating fig_seam_zeroshot.png (full SEAM shot + red zoom box, Barros Fig. 10 style)...")
seam_clean_path = ROOT / "data/raw/barros_seam_extracted/clean/parceirosbr/iaufrj/dados-sinteticos/8s/2ms/Noisy_6x_1_cut/Dataset_Sintetico_09_clean.sgy"
seam_noisy_path = ROOT / "data/raw/barros_seam_extracted/noisy/Seismic_B_noisy.sgy"

# Shot 200 (776 traces/shot, 3001 samples, dt=2ms); crop 0.0 - 5.12 s (2560 = 20*128) x 640 traces (68..708)
s_clean = read_segy_shot(seam_clean_path, shot_idx=200, traces_per_shot=776)[:2560, 68:708]
s_noisy = read_segy_shot(seam_noisy_path, shot_idx=200, traces_per_shot=776)[:2560, 68:708]

s_unet = tile_infer_2d(m_unet, s_noisy, s_clean)
s_vit8 = tile_infer_2d(m_vit8, s_noisy, s_clean)

print(
    f"SEAM shot 200 full-gather SNR (dB): Noisy={snr_db(s_clean, s_noisy):.2f}, "
    f"UNet={snr_db(s_clean, s_unet):.2f}, ViT(p=8)={snr_db(s_clean, s_vit8):.2f}"
)

vmax_s = float(np.percentile(np.abs(s_clean), 98.5))
ext_s = [0, 640, 5.12, 0.0]

# Zoom box on dense curved subsalt reflections + vertical swell stripe: time 2.95 - 4.15 s, traces 30 - 290
zt0, zt1 = 2.95, 4.15
zx0, zx1 = 30, 290
zr0, zr1 = int(zt0 / 0.002), int(zt1 / 0.002)
ext_sz = [zx0, zx1, zt1, zt0]

seam_cols = [
    ("(a)", "(g)", s_clean, "Clean"),
    ("(b)", "(h)", s_noisy, "Noisy"),
    ("(c)", "(i)", s_unet, "U-Net"),
    ("(d)", "(j)", s_noisy - s_unet, "U-Net res."),
    ("(e)", "(k)", s_vit8, "SeismicViT"),
    ("(f)", "(l)", s_noisy - s_vit8, "ViT res."),
]

fig = plt.figure(figsize=(11.0, 5.2), dpi=300)
gs = GridSpec(2, 7, width_ratios=[1, 1, 1, 1, 1, 1, 0.055], height_ratios=[2.35, 1.05], wspace=0.28, hspace=0.22, left=0.055, right=0.945, top=0.94, bottom=0.08)

im_s = None
for col, (lbl_top, lbl_bot, img, short_t) in enumerate(seam_cols):
    # Full shot gather row
    ax_t = fig.add_subplot(gs[0, col])
    im_s = ax_t.imshow(img, cmap="seismic", vmin=-vmax_s, vmax=vmax_s, aspect="auto", extent=ext_s)
    rect = Rectangle((zx0, zt0), zx1 - zx0, zt1 - zt0, linewidth=0.95, edgecolor="#D62728", facecolor="none")
    ax_t.add_patch(rect)
    if col == 0:
        ax_t.set_ylabel("Time (s)", labelpad=1.2)
    ax_t.set_xlabel("Trace number", labelpad=1.2)
    ax_t.set_xticks([0, 320, 640])
    ax_t.set_yticks([0, 1, 2, 3, 4, 5])
    ax_t.set_title(short_t, fontsize=7.0, pad=2.5)
    add_ext_label(ax_t, lbl_top, x=-0.26 if col == 0 else -0.15, y=1.03, fontsize=8.8)

    # Zoomed-in red box row
    ax_b = fig.add_subplot(gs[1, col])
    ax_b.imshow(img[zr0:zr1, zx0:zx1], cmap="seismic", vmin=-vmax_s, vmax=vmax_s, aspect="auto", extent=ext_sz)
    for sp in ax_b.spines.values():
        sp.set_edgecolor("#D62728")
        sp.set_linewidth(0.75)
    if col == 0:
        ax_b.set_ylabel("Time (s)", labelpad=1.2)
    ax_b.set_xlabel("Trace number", labelpad=1.2)
    ax_b.set_xticks([50, 160, 270])
    ax_b.set_yticks([3.0, 3.5, 4.0])
    add_ext_label(ax_b, lbl_bot, x=-0.26 if col == 0 else -0.15, y=1.05, fontsize=8.8)

cax_s = fig.add_subplot(gs[:, 6])
cbar_s = fig.colorbar(im_s, cax=cax_s)
cbar_s.set_label("Amplitude", fontsize=7.0, labelpad=2)
cbar_s.ax.tick_params(labelsize=6.0)
fig.savefig(OUT / "fig_seam_zeroshot.png", dpi=300)
plt.close(fig)

# ===========================================================================
# FIGURE 7: Real Onshore REATE/ANP Bacia Potiguar (Full 2D Section + 508-Win FFT)
# ===========================================================================
print("Generating fig_reate_potiguar_zeroshot.png (REATE 0284_GALO2D full section + 508-win FFT)...")
reate_candidates = sorted(glob.glob(str(ROOT / "data/raw/reate_potiguar/0284_GALO2D/*.sgy")))
reate_file = None
for p in reate_candidates:
    if p.endswith(".11.sgy"):
        reate_file = Path(p)
        break
if reate_file is None:
    reate_file = Path(reate_candidates[0])
print(f"Using REATE line: {reate_file.name}")

reate_full, reate_dt = read_segy_full(reate_file)
# Select an energetic coherent 512-sample x 384-trace section (0.256 - 1.280 s)
rH, rW = reate_full.shape
r_t0 = min(128, max(0, rH - 512))
r_x0 = max(0, (rW - 384) // 2)
r_sec = reate_full[r_t0:r_t0 + 512, r_x0:r_x0 + min(384, rW)]
t0_r_s = r_t0 * reate_dt
t1_r_s = (r_t0 + r_sec.shape[0]) * reate_dt

r_unet = tile_infer_2d(m_unet, r_sec, None)
r_dncnn = tile_infer_2d(m_dncnn, r_sec, None)
r_vitnc = tile_infer_2d(m_vitnc, r_sec, None)
r_vit8 = tile_infer_2d(m_vit8, r_sec, None)

# Compute 508-window average FFT on held-out REATE test split
cfg_reate = load_config(ROOT / "configs/eval_reate_potiguar.yaml")
ds_reate_test = build_dataset_from_config(cfg_reate["data"], split="test", seed=42)
freqs_r, specs_r = compute_mean_fft_over_dataset(
    ds_reate_test,
    {"vit8": m_vit8, "vitnc": m_vitnc, "unet": m_unet, "dncnn": m_dncnn},
    fk_filter=None,
    max_samples=None,
    dt=0.002,
)

vmax_r = float(np.percentile(np.abs(r_sec), 98.5))
ext_r = [0, r_sec.shape[1], t1_r_s, t0_r_s]

fig = plt.figure(figsize=(10.8, 5.15), dpi=300)
gs = GridSpec(2, 6, width_ratios=[1, 1, 1, 1, 1, 0.055], wspace=0.30, hspace=0.25, left=0.06, right=0.945, top=0.955, bottom=0.09)

top_r = [
    ("(a)", r_sec),
    ("(c)", r_unet),
    ("(e)", r_dncnn),
    ("(g)", r_vitnc),
    ("(i)", r_vit8),
]
bot_r = [
    ("(d)", r_sec - r_unet),
    ("(f)", r_sec - r_dncnn),
    ("(h)", r_sec - r_vitnc),
    ("(j)", r_sec - r_vit8),
]

im_r = None
for col, (lbl, img) in enumerate(top_r):
    ax = fig.add_subplot(gs[0, col])
    im_r = ax.imshow(img, cmap="seismic", vmin=-vmax_r, vmax=vmax_r, aspect="auto", extent=ext_r)
    if col == 0:
        ax.set_ylabel("Time (s)", labelpad=1.5)
    ax.set_xlabel("Trace number", labelpad=1.5)
    add_ext_label(ax, lbl, x=-0.24 if col == 0 else -0.15, y=1.03, fontsize=9.0)
    add_red_arrow(ax, xy=(r_sec.shape[1] * 0.52, t0_r_s + (t1_r_s - t0_r_s) * 0.45), xytext=(r_sec.shape[1] * 0.72, t0_r_s + (t1_r_s - t0_r_s) * 0.72))

# Panel (b): Average FFT across all 508 REATE windows
ax_fr = fig.add_subplot(gs[1, 0])
mr_f = freqs_r <= 125.0
ax_fr.plot(freqs_r[mr_f], specs_r["noisy"][mr_f], color="#111111", lw=1.15, label="Field input")
ax_fr.plot(freqs_r[mr_f], specs_r["unet"][mr_f], color="#F28E2B", lw=0.95, ls="--", label="U-Net")
ax_fr.plot(freqs_r[mr_f], specs_r["dncnn"][mr_f], color="#2CA02C", lw=0.85, ls=":", label="DnCNN")
ax_fr.plot(freqs_r[mr_f], specs_r["vitnc"][mr_f], color="#C81D25", lw=0.95, ls="-.", label="ViT No-Cond")
ax_fr.plot(freqs_r[mr_f], specs_r["vit8"][mr_f], color="#18509F", lw=1.05, label="SeismicViT")
ax_fr.set_xlabel("Frequency (Hz)", labelpad=1.5)
ax_fr.set_ylabel("Mean FFT amp.", labelpad=1.5)
ax_fr.set_xlim(0, 125)
ax_fr.set_ylim(0, None)
ax_fr.legend(loc="upper right", fontsize=5.2, handlelength=1.4, borderpad=0.25)
add_ext_label(ax_fr, "(b)", x=-0.24, y=1.03, fontsize=9.0)

for idx, (lbl, img) in enumerate(bot_r):
    ax = fig.add_subplot(gs[1, idx + 1])
    ax.imshow(img, cmap="seismic", vmin=-vmax_r, vmax=vmax_r, aspect="auto", extent=ext_r)
    ax.set_xlabel("Trace number", labelpad=1.5)
    add_ext_label(ax, lbl, x=-0.15, y=1.03, fontsize=9.0)

cax_r = fig.add_subplot(gs[:, 5])
cbar_r = fig.colorbar(im_r, cax=cax_r)
cbar_r.set_label("Amplitude", fontsize=7.0, labelpad=2)
cbar_r.ax.tick_params(labelsize=6.0)
fig.savefig(OUT / "fig_reate_potiguar_zeroshot.png", dpi=300)
plt.close(fig)

# ===========================================================================
# FIGURE 8: Full Real Offshore Marine Mobil AVO Line 12 Shot Gather (JGE Fig. 7 style)
# ===========================================================================
print("Generating fig_mobil_avo_marine.png (full Mobil AVO Line 12 shot 500 + 600-win FFT, JGE Fig. 7 style)...")
mobil_sgy = ROOT / "data/raw/mobil_avo_marine/mobil_avo_line12.segy"
# Full shot gather 500: 1500 samples (0-6.0 s, dt=4ms) x 120 traces
mob_shot = read_segy_shot(mobil_sgy, shot_idx=500, traces_per_shot=120)

mob_fk = run_fk_2d(mob_shot, dt=0.004, dx=25.0, vmin=1500.0, fmax=80.0)
mob_unet = tile_infer_2d(m_unet, mob_shot, None)
mob_vitnc = tile_infer_2d(m_vitnc, mob_shot, None)
mob_vit8 = tile_infer_2d(m_vit8, mob_shot, None)

# Compute 600-window average FFT on Mobil AVO test dataset
cfg_mobil = load_config(ROOT / "configs/eval_mobil_avo_marine.yaml")
ds_mobil_test = build_dataset_from_config(cfg_mobil["data"], split="test", seed=42)
freqs_m, specs_m = compute_mean_fft_over_dataset(
    ds_mobil_test,
    {"vit8": m_vit8, "vitnc": m_vitnc, "unet": m_unet, "dncnn": m_dncnn},
    fk_filter=FKFilterBaseline(dt=0.004, dx=25.0, min_velocity=1500.0, fmax_hz=80.0),
    max_samples=None,
    dt=0.004,
)

vmax_mob = float(np.percentile(np.abs(mob_shot), 98.0))
ext_mob = [0, 120, 6.0, 0.0]

fig = plt.figure(figsize=(10.8, 5.45), dpi=300)
gs = GridSpec(2, 6, width_ratios=[1, 1, 1, 1, 1, 0.055], wspace=0.30, hspace=0.23, left=0.06, right=0.945, top=0.955, bottom=0.085)

top_mob = [
    ("(a)", mob_shot),
    ("(c)", mob_fk),
    ("(e)", mob_unet),
    ("(g)", mob_vitnc),
    ("(i)", mob_vit8),
]
bot_mob = [
    ("(d)", mob_shot - mob_fk),
    ("(f)", mob_shot - mob_unet),
    ("(h)", mob_shot - mob_vitnc),
    ("(j)", mob_shot - mob_vit8),
]

im_mob = None
for col, (lbl, img) in enumerate(top_mob):
    ax = fig.add_subplot(gs[0, col])
    im_mob = ax.imshow(img, cmap="seismic", vmin=-vmax_mob, vmax=vmax_mob, aspect="auto", extent=ext_mob)
    if col == 0:
        ax.set_ylabel("Time (s)", labelpad=1.5)
    ax.set_xlabel("Trace number", labelpad=1.5)
    ax.set_xticks([0, 40, 80, 120])
    ax.set_yticks([0, 1, 2, 3, 4, 5, 6])
    add_ext_label(ax, lbl, x=-0.24 if col == 0 else -0.15, y=1.03, fontsize=9.0)
    # Red arrow matching Zhao et al. Fig. 7 pointing to shallow reflection signals
    add_red_arrow(ax, xy=(105, 0.85), xytext=(70, 0.30))

ax_fm = fig.add_subplot(gs[1, 0])
mm_f = freqs_m <= 125.0
ax_fm.plot(freqs_m[mm_f], specs_m["noisy"][mm_f], color="#111111", lw=1.15, label="Field input")
ax_fm.plot(freqs_m[mm_f], specs_m["fk"][mm_f], color="#7F7F7F", lw=0.85, ls=":", label=r"$f\mathrm{-}k$ filter")
ax_fm.plot(freqs_m[mm_f], specs_m["unet"][mm_f], color="#F28E2B", lw=0.95, ls="--", label="U-Net")
ax_fm.plot(freqs_m[mm_f], specs_m["vitnc"][mm_f], color="#C81D25", lw=0.95, ls="-.", label="ViT No-Cond")
ax_fm.plot(freqs_m[mm_f], specs_m["vit8"][mm_f], color="#18509F", lw=1.05, label="SeismicViT")
ax_fm.axvline(8.0, color="#666666", lw=0.7, ls=":")
ax_fm.set_xlabel("Frequency (Hz)", labelpad=1.5)
ax_fm.set_ylabel("Mean FFT amp.", labelpad=1.5)
ax_fm.set_xlim(0, 100)
ax_fm.set_ylim(0, None)
ax_fm.legend(loc="upper right", fontsize=5.1, handlelength=1.4, borderpad=0.25)
add_ext_label(ax_fm, "(b)", x=-0.24, y=1.03, fontsize=9.0)

for idx, (lbl, img) in enumerate(bot_mob):
    ax = fig.add_subplot(gs[1, idx + 1])
    ax.imshow(img, cmap="seismic", vmin=-vmax_mob, vmax=vmax_mob, aspect="auto", extent=ext_mob)
    ax.set_xlabel("Trace number", labelpad=1.5)
    ax.set_xticks([0, 40, 80, 120])
    ax.set_yticks([0, 1, 2, 3, 4, 5, 6])
    add_ext_label(ax, lbl, x=-0.15, y=1.03, fontsize=9.0)

cax_mob = fig.add_subplot(gs[:, 5])
cbar_mob = fig.colorbar(im_mob, cax=cax_mob)
cbar_mob.set_label("Amplitude", fontsize=7.0, labelpad=2)
cbar_mob.ax.tick_params(labelsize=6.0)
fig.savefig(OUT / "fig_mobil_avo_marine.png", dpi=300)
plt.close(fig)

print("ALL 8 JOURNAL FIGURES GENERATED SUCCESSFULLY IN:", OUT)
