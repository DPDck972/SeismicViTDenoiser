#!/usr/bin/env python3
"""Generate v2 publication-grade seismic figures featuring the validated <6M
hyperparameter configurations:
  - Best Overall / Balanced:      hp05_wider_d224_L7_5.91M (d=224, L=7, h=7, p=8, drop=0.05)
  - Best Pure Swell Accuracy:     hp02_aniso_p16x4_120ep   (d=192, L=6, h=6, p=[16,4], drop=0.0)

Also prints exact band-integrated FFT ratios and epoch wall-clock times for hp01..hp05.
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

ROOT_ORIG = Path("/scratch/global/rdmsouza/SeismicViTDenoiser")
ROOT_HP = Path("/scratch/global/rdmsouza/SeismicViTDenoiser_hp_exp")
OUT = ROOT_HP / "runs/journal_figures_v2"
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
    start = shot_idx * traces_per_shot
    with segyio.open(str(path), ignore_geometry=True) as f:
        traces = np.stack([f.trace[start + i] for i in range(traces_per_shot)], axis=1)
    return traces.astype(np.float32)


def read_segy_full(path: Path) -> tuple[np.ndarray, float]:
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
    ax.text(x, y, label, transform=ax.transAxes, fontfamily="serif", fontsize=fontsize, color="black", va="top", ha="right")


def add_red_arrow(ax, xy: tuple[float, float], xytext: tuple[float, float]):
    ax.annotate("", xy=xy, xytext=xytext, arrowprops=dict(arrowstyle="-|>", color="#C81D25", lw=1.2, mutation_scale=8.5))


def snr_db(clean: np.ndarray, est: np.ndarray) -> float:
    return 10.0 * np.log10(float(np.sum(clean ** 2)) / (float(np.sum((clean - est) ** 2)) + 1e-12))


@torch.no_grad()
def compute_mean_fft_over_dataset(dataset, models_dict: dict[str, torch.nn.Module], fk_filter, dt: float = 0.002):
    n = len(dataset)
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


# Print exact epoch timing & REATE/Mobil denoised/residual std for hp01..hp05
print("=== HP SWEEP TIMING & EXTRA METRICS ===")
for d in sorted(glob.glob(str(ROOT_HP / "runs/hp0*"))):
    dp = Path(d)
    rows = list(csv.DictReader(open(dp / "train_log.csv")))
    avg_t = float(np.mean([float(r["epoch_time_sec"]) for r in rows]))
    r_reate = list(csv.DictReader(open(dp / "eval_reate_zs/summary_metrics.csv")))[-1]
    print(f"{dp.name:28s} | avg_sec_ep={avg_t:.1f}s | reate_res_std={float(r_reate['median_residual_std']):.4f}")

# Load checkpoints
print("Loading checkpoints (hp05 Wider, hp02 Aniso, UNet, ViT No-Cond, Phase 3 ViT p=8)...")
m_hp05 = load_ckpt_model(ROOT_HP / "runs/hp05_wider_d224_L7_5.91M/best.pt")
m_hp02 = load_ckpt_model(ROOT_HP / "runs/hp02_aniso_p16x4_120ep/best.pt")
m_unet = load_ckpt_model(ROOT_ORIG / "runs/phase3_barros/phase3_barros_unet/best.pt")
m_vitnc = load_ckpt_model(ROOT_ORIG / "runs/phase3_barros/phase3_barros_vit_nocond/best.pt")

# ===========================================================================
# FIGURE 1: Patch Tokenization Including Anisotropic 16x4 (JGE Fig. 3 style)
# ===========================================================================
print("Generating fig_patchify.png (p=16, p=8, p=16x4 anisotropic)...")
marm_clean_path = ROOT_ORIG / "data/raw/barros_extracted/clean/parceirosbr/iaufrj/dados-sinteticos/8s/2ms/Noisy_5x_1/Dataset_Sintetico_14_clean.sgy"
marm_noisy_path = ROOT_ORIG / "data/raw/barros_extracted/N2_SNR2/Seismic_D_noisy.sgy"
shot_marm_clean_full = read_segy_shot(marm_clean_path, shot_idx=380, traces_per_shot=600)
shot_marm_noisy_full = read_segy_shot(marm_noisy_path, shot_idx=380, traces_per_shot=600)

patch_win = shot_marm_clean_full[1152:1280, 128:256]
vmax_p = float(np.percentile(np.abs(patch_win), 98.5))
fig, axes = plt.subplots(1, 3, figsize=(5.4, 2.05), dpi=300)
patch_specs = [
    ((16, 16), 64, "(a)", "$16{\\times}16$ ($N=64$)"),
    ((8, 8), 256, "(b)", "$8{\\times}8$ ($N=256$)"),
    ((16, 4), 256, "(c)", "$16{\\times}4$ aniso ($N=256$)"),
]
for idx, ((ph, pw), ntok, lbl, ttl) in enumerate(patch_specs):
    ax = axes[idx]
    ax.imshow(patch_win, cmap="seismic", vmin=-vmax_p, vmax=vmax_p, aspect="auto", extent=[128, 256, 2.560, 2.304])
    for y_i in range(0, 129, ph):
        ax.axhline(2.304 + y_i * 0.002, color="#1A1A1A", lw=0.48, alpha=0.65)
    for x_i in range(0, 129, pw):
        ax.axvline(128 + x_i, color="#1A1A1A", lw=0.42 if pw >= 8 else 0.30, alpha=0.65)
    ax.set_xlabel("Trace number", labelpad=2)
    if idx == 0:
        ax.set_ylabel("Time (s)", labelpad=2)
    else:
        ax.set_yticklabels([])
    ax.set_title(ttl, fontsize=7.2, pad=3.5)
    ax.text(-0.10 if idx > 0 else -0.28, 1.13, lbl, transform=ax.transAxes, fontfamily="serif", fontsize=8.8, va="top", ha="right")

fig.subplots_adjust(left=0.13, right=0.98, top=0.83, bottom=0.22, wspace=0.22)
fig.savefig(OUT / "fig_patchify.png", dpi=300)
plt.close(fig)

# ===========================================================================
# FIGURE 2: Full Unseen Marmousi Shot Gather Comparison (JGE Fig. 4 style)
# ===========================================================================
print("Generating fig_qualitative_comparison.png (Marmousi shot 380: Clean, Noisy, UNet, hp05 Wider, hp02 Aniso)...")
marm_clean = shot_marm_clean_full[:2048, 44:556]
marm_noisy = shot_marm_noisy_full[:2048, 44:556]
marm_fk = run_fk_2d(marm_noisy, dt=0.002, dx=12.5, vmin=1500.0, fmax=100.0)
marm_unet = tile_infer_2d(m_unet, marm_noisy, marm_clean)
marm_hp05 = tile_infer_2d(m_hp05, marm_noisy, marm_clean)
marm_hp02 = tile_infer_2d(m_hp02, marm_noisy, marm_clean)

print(
    f"Marmousi shot 380 full-gather SNR (dB): Noisy={snr_db(marm_clean, marm_noisy):.2f}, "
    f"f-k={snr_db(marm_clean, marm_fk):.2f}, UNet={snr_db(marm_clean, marm_unet):.2f}, "
    f"hp05(Wider)={snr_db(marm_clean, marm_hp05):.2f}, hp02(Aniso)={snr_db(marm_clean, marm_hp02):.2f}"
)

vmax_m = float(np.percentile(np.abs(marm_clean), 98.5))
ext_m = [0, 512, 4.096, 0.0]

fig = plt.figure(figsize=(10.8, 5.2), dpi=300)
gs = GridSpec(2, 6, width_ratios=[1, 1, 1, 1, 1, 0.055], wspace=0.28, hspace=0.22, left=0.06, right=0.945, top=0.955, bottom=0.085)

top_panels = [("(a)", marm_clean), ("(c)", marm_fk), ("(e)", marm_unet), ("(g)", marm_hp05), ("(i)", marm_hp02)]
bot_panels = [("(b)", marm_noisy), ("(d)", marm_noisy - marm_fk), ("(f)", marm_noisy - marm_unet), ("(h)", marm_noisy - marm_hp05), ("(j)", marm_noisy - marm_hp02)]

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
# FIGURE 3: Single-Trace Waveform Comparison (JGE Fig. 9 style, trace 434)
# ===========================================================================
print("Generating fig_trace_comparison.png (trace 434: Noisy, hp05 Wider, hp02 Aniso)...")
t_axis = np.arange(marm_clean.shape[0]) * 0.002
mask_t = (t_axis >= 2.2) & (t_axis <= 4.0)
t_sub = t_axis[mask_t]
tr_idx = 434

tr_clean = marm_clean[mask_t, tr_idx]
scale_tr = float(np.max(np.abs(tr_clean))) + 1e-8
tr_clean_n = tr_clean / scale_tr
tr_noisy_n = marm_noisy[mask_t, tr_idx] / scale_tr
tr_hp05_n = marm_hp05[mask_t, tr_idx] / scale_tr
tr_hp02_n = marm_hp02[mask_t, tr_idx] / scale_tr
print(
    f"Trace {tr_idx} (2.2-4.0 s): Noisy={snr_db(tr_clean, marm_noisy[mask_t, tr_idx]):.2f} dB, "
    f"UNet={snr_db(tr_clean, marm_unet[mask_t, tr_idx]):.2f} dB, "
    f"hp05={snr_db(tr_clean, marm_hp05[mask_t, tr_idx]):.2f} dB, "
    f"hp02={snr_db(tr_clean, marm_hp02[mask_t, tr_idx]):.2f} dB"
)

fig, axes = plt.subplots(3, 1, figsize=(4.5, 4.4), dpi=300, sharex=True)
trace_specs = [
    ("(a)", tr_noisy_n, "Noisy"),
    ("(b)", tr_hp05_n, "ViT-Wider (5.91M)"),
    ("(c)", tr_hp02_n, "ViT-Aniso (16x4)"),
]
ymax_tr = min(1.8, max(1.2, float(np.max(np.abs(tr_noisy_n))) * 1.08))
for idx, (lbl, curve, name) in enumerate(trace_specs):
    ax = axes[idx]
    ax.plot(t_sub, tr_clean_n, color="#2B6CB0", lw=0.85, label="Clean")
    ax.plot(t_sub, curve, color="#D62728", lw=0.72, ls="--", alpha=0.92, label=name)
    ax.set_ylabel("Amplitude", labelpad=2)
    ax.set_ylim(-ymax_tr, ymax_tr)
    ax.set_xlim(2.2, 4.0)
    ax.legend(loc="lower right", fontsize=6.0, handlelength=1.8, borderpad=0.35)
    add_ext_label(ax, lbl, x=-0.12, y=1.04, fontsize=9.0)
axes[-1].set_xlabel("Time (s)", labelpad=2)
fig.subplots_adjust(left=0.16, right=0.97, top=0.96, bottom=0.10, hspace=0.18)
fig.savefig(OUT / "fig_trace_comparison.png", dpi=300)
plt.close(fig)

# ===========================================================================
# FIGURE 4: Quantitative Histogram Bars (Marmousi & SEAM with HP Winners!)
# ===========================================================================
print("Generating fig_quantitative_bars.png (including hp05 Wider & hp02 Aniso)...")
bar_specs = [
    ("f-k", ROOT_ORIG / "runs/barros_and_reate_vit_p8/02_barros_baseline_fk/summary_metrics.csv",
            ROOT_ORIG / "runs/expanded_eval/barros_seam_zero_shot/fk/summary_metrics.csv"),
    ("DnCNN", ROOT_ORIG / "runs/phase3_barros/phase3_barros_dncnn/test_eval/summary_metrics.csv",
              ROOT_ORIG / "runs/expanded_eval/barros_seam_zero_shot/dncnn/summary_metrics.csv"),
    ("ViT Base\n(50 ep)", ROOT_ORIG / "runs/barros_and_reate_vit_p8/01_vit_barros_swell/test_eval/summary_metrics.csv",
                         ROOT_ORIG / "runs/expanded_eval/barros_seam_zero_shot/vit_p8_adaln/summary_metrics.csv"),
    ("ViT-Wider\n(5.91M)", ROOT_HP / "runs/hp05_wider_d224_L7_5.91M/test_eval/summary_metrics.csv",
                           ROOT_HP / "runs/hp05_wider_d224_L7_5.91M/eval_seam_zs/summary_metrics.csv"),
    ("ViT p=8\n(120 ep)", ROOT_HP / "runs/hp01_sched_120ep_warmup/test_eval/summary_metrics.csv",
                          ROOT_HP / "runs/hp01_sched_120ep_warmup/eval_seam_zs/summary_metrics.csv"),
    ("ViT-Aniso\n(16x4)", ROOT_HP / "runs/hp02_aniso_p16x4_120ep/test_eval/summary_metrics.csv",
                          ROOT_HP / "runs/hp02_aniso_p16x4_120ep/eval_seam_zs/summary_metrics.csv"),
    ("U-Net", ROOT_ORIG / "runs/phase3_barros/phase3_barros_unet/test_eval/summary_metrics.csv",
              ROOT_ORIG / "runs/expanded_eval/barros_seam_zero_shot/unet/summary_metrics.csv"),
]

labels_b, marm_snrs, marm_ssims, seam_snrs, seam_ssims = [], [], [], [], []
for lbl, pm, ps in bar_specs:
    rm = list(csv.DictReader(open(pm)))[-1]
    rs = list(csv.DictReader(open(ps)))[-1]
    labels_b.append(lbl)
    marm_snrs.append(float(rm["median_snr_db"]))
    marm_ssims.append(float(rm["median_ssim"]))
    seam_snrs.append(float(rs["median_snr_db"]))
    seam_ssims.append(float(rs["median_ssim"]))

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
    ax1.set_xticklabels(labels_b, fontsize=5.9)
    ax1.set_title(subtitle, fontsize=7.2, pad=3.5)
    for rect, v in zip(b1, snr_vals):
        ax1.text(rect.get_x() + rect.get_width() / 2, v + ymax * 0.015, f"{v:.1f}", ha="center", va="bottom", fontsize=5.4)
    for rect, v in zip(b2, ssim_vals):
        ax2.text(rect.get_x() + rect.get_width() / 2, v + 0.018, f"{v:.2f}", ha="center", va="bottom", fontsize=5.4)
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
print("Generating fig_fft_spectrum.png (3,843 Barros test windows + band ratios)...")
cfg_barros = load_config(ROOT_ORIG / "configs/train_barros_swell_vit_p8.yaml")
ds_barros_test = build_dataset_from_config(cfg_barros["data"], split="test", seed=42)
fk_barros = FKFilterBaseline(dt=0.002, dx=12.5, min_velocity=1500.0, fmax_hz=100.0)

freqs_b, specs_b = compute_mean_fft_over_dataset(
    ds_barros_test,
    {"hp05": m_hp05, "hp02": m_hp02, "unet": m_unet},
    fk_filter=fk_barros,
    dt=0.002,
)
for mname in ["hp05", "hp02", "unet"]:
    ratios = []
    for f0, f1 in [(0, 15), (15, 50), (50, 100)]:
        msk = (freqs_b >= f0) & (freqs_b < f1)
        ratios.append(float(specs_b[mname][msk].sum() / specs_b["clean"][msk].sum()))
    print(f"FFT band ratios [{mname}]: 0-15Hz={ratios[0]:.4f}, 15-50Hz={ratios[1]:.4f}, 50-100Hz={ratios[2]:.4f}")

mask_f = freqs_b <= 125.0
fig, ax = plt.subplots(figsize=(4.5, 2.75), dpi=300)
ax.plot(freqs_b[mask_f], specs_b["noisy"][mask_f], color="#999999", lw=1.0, ls=":", label="Noisy (swell)")
ax.plot(freqs_b[mask_f], specs_b["fk"][mask_f], color="#7F7F7F", lw=0.9, ls="-.", label=r"$f\mathrm{-}k$ filter")
ax.plot(freqs_b[mask_f], specs_b["clean"][mask_f], color="#111111", lw=1.35, label="Clean reference")
ax.plot(freqs_b[mask_f], specs_b["unet"][mask_f], color="#F28E2B", lw=1.0, ls="--", label="U-Net")
ax.plot(freqs_b[mask_f], specs_b["hp05"][mask_f], color="#2CA02C", lw=1.0, ls="-.", label="ViT-Wider (5.91M)")
ax.plot(freqs_b[mask_f], specs_b["hp02"][mask_f], color="#18509F", lw=1.1, ls="-", alpha=0.92, label="ViT-Aniso (16x4)")
ax.axvline(15.0, color="#C81D25", lw=0.75, ls="--", alpha=0.65)
ymax_fft = float(np.max(specs_b["noisy"][mask_f])) * 1.12
ax.text(17.0, ymax_fft * 0.90, "Swell band (<15 Hz)", color="#C81D25", fontsize=6.4)
ax.set_xlabel("Frequency (Hz)")
ax.set_ylabel("Mean FFT amplitude")
ax.set_xlim(0, 125)
ax.set_ylim(0, ymax_fft)
ax.legend(loc="upper right", fontsize=6.1)
fig.subplots_adjust(left=0.14, right=0.97, top=0.95, bottom=0.17)
fig.savefig(OUT / "fig_fft_spectrum.png", dpi=300)
plt.close(fig)

# ===========================================================================
# FIGURE 6: Full Unseen SEAM Shot Gather + Zoom (Barros Fig. 10 style)
# ===========================================================================
print("Generating fig_seam_zeroshot.png (SEAM shot 200: Clean, Noisy, UNet, UNet res., ViT-Aniso, ViT-Aniso res.)...")
seam_clean_path = ROOT_ORIG / "data/raw/barros_seam_extracted/clean/parceirosbr/iaufrj/dados-sinteticos/8s/2ms/Noisy_6x_1_cut/Dataset_Sintetico_09_clean.sgy"
seam_noisy_path = ROOT_ORIG / "data/raw/barros_seam_extracted/noisy/Seismic_B_noisy.sgy"
s_clean = read_segy_shot(seam_clean_path, shot_idx=200, traces_per_shot=776)[:2560, 68:708]
s_noisy = read_segy_shot(seam_noisy_path, shot_idx=200, traces_per_shot=776)[:2560, 68:708]
s_unet = tile_infer_2d(m_unet, s_noisy, s_clean)
s_hp05 = tile_infer_2d(m_hp05, s_noisy, s_clean)
s_hp02 = tile_infer_2d(m_hp02, s_noisy, s_clean)

print(
    f"SEAM shot 200 full-gather SNR (dB): Noisy={snr_db(s_clean, s_noisy):.2f}, "
    f"UNet={snr_db(s_clean, s_unet):.2f}, hp05(Wider)={snr_db(s_clean, s_hp05):.2f}, hp02(Aniso)={snr_db(s_clean, s_hp02):.2f}"
)

vmax_s = float(np.percentile(np.abs(s_clean), 98.5))
ext_s = [0, 640, 5.12, 0.0]
zt0, zt1 = 2.95, 4.15
zx0, zx1 = 30, 290
zr0, zr1 = int(zt0 / 0.002), int(zt1 / 0.002)
ext_sz = [zx0, zx1, zt1, zt0]

seam_cols = [
    ("(a)", "(g)", s_clean, "Clean"),
    ("(b)", "(h)", s_noisy, "Noisy"),
    ("(c)", "(i)", s_unet, "U-Net"),
    ("(d)", "(j)", s_noisy - s_unet, "U-Net res."),
    ("(e)", "(k)", s_hp02, "ViT-Aniso"),
    ("(f)", "(l)", s_noisy - s_hp02, "ViT-Aniso res."),
]

fig = plt.figure(figsize=(11.0, 5.2), dpi=300)
gs = GridSpec(2, 7, width_ratios=[1, 1, 1, 1, 1, 1, 0.055], height_ratios=[2.35, 1.05], wspace=0.28, hspace=0.22, left=0.055, right=0.945, top=0.94, bottom=0.08)

im_s = None
for col, (lbl_top, lbl_bot, img, short_t) in enumerate(seam_cols):
    ax_t = fig.add_subplot(gs[0, col])
    im_s = ax_t.imshow(img, cmap="seismic", vmin=-vmax_s, vmax=vmax_s, aspect="auto", extent=ext_s)
    ax_t.add_patch(Rectangle((zx0, zt0), zx1 - zx0, zt1 - zt0, linewidth=0.95, edgecolor="#D62728", facecolor="none"))
    if col == 0:
        ax_t.set_ylabel("Time (s)", labelpad=1.2)
    ax_t.set_xlabel("Trace number", labelpad=1.2)
    ax_t.set_xticks([0, 320, 640])
    ax_t.set_yticks([0, 1, 2, 3, 4, 5])
    ax_t.set_title(short_t, fontsize=6.8, pad=2.5)
    add_ext_label(ax_t, lbl_top, x=-0.26 if col == 0 else -0.15, y=1.03, fontsize=8.8)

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
# FIGURE 7: Real Onshore REATE Potiguar (Comparing UNet, ViT-Aniso, No-Cond, ViT-Wider)
# ===========================================================================
print("Generating fig_reate_potiguar_zeroshot.png (REATE 0284_GALO2D + 508-win FFT)...")
reate_candidates = sorted(glob.glob(str(ROOT_ORIG / "data/raw/reate_potiguar/0284_GALO2D/*.sgy")))
reate_file = next((Path(p) for p in reate_candidates if p.endswith(".11.sgy")), Path(reate_candidates[0]))
reate_full, reate_dt = read_segy_full(reate_file)
rH, rW = reate_full.shape
r_t0 = min(128, max(0, rH - 512))
r_x0 = max(0, (rW - 384) // 2)
r_sec = reate_full[r_t0:r_t0 + 512, r_x0:r_x0 + min(384, rW)]
t0_r_s, t1_r_s = r_t0 * reate_dt, (r_t0 + r_sec.shape[0]) * reate_dt

r_unet = tile_infer_2d(m_unet, r_sec, None)
r_hp02 = tile_infer_2d(m_hp02, r_sec, None)
r_vitnc = tile_infer_2d(m_vitnc, r_sec, None)
r_hp05 = tile_infer_2d(m_hp05, r_sec, None)

cfg_reate = load_config(ROOT_ORIG / "configs/eval_reate_potiguar.yaml")
ds_reate_test = build_dataset_from_config(cfg_reate["data"], split="test", seed=42)
freqs_r, specs_r = compute_mean_fft_over_dataset(
    ds_reate_test,
    {"hp05": m_hp05, "hp02": m_hp02, "vitnc": m_vitnc, "unet": m_unet},
    fk_filter=None,
    dt=0.002,
)

vmax_r = float(np.percentile(np.abs(r_sec), 98.5))
ext_r = [0, r_sec.shape[1], t1_r_s, t0_r_s]

fig = plt.figure(figsize=(10.8, 5.15), dpi=300)
gs = GridSpec(2, 6, width_ratios=[1, 1, 1, 1, 1, 0.055], wspace=0.30, hspace=0.25, left=0.06, right=0.945, top=0.955, bottom=0.09)
top_r = [("(a)", r_sec), ("(c)", r_unet), ("(e)", r_hp02), ("(g)", r_vitnc), ("(i)", r_hp05)]
bot_r = [("(d)", r_sec - r_unet), ("(f)", r_sec - r_hp02), ("(h)", r_sec - r_vitnc), ("(j)", r_sec - r_hp05)]

im_r = None
for col, (lbl, img) in enumerate(top_r):
    ax = fig.add_subplot(gs[0, col])
    im_r = ax.imshow(img, cmap="seismic", vmin=-vmax_r, vmax=vmax_r, aspect="auto", extent=ext_r)
    if col == 0:
        ax.set_ylabel("Time (s)", labelpad=1.5)
    ax.set_xlabel("Trace number", labelpad=1.5)
    add_ext_label(ax, lbl, x=-0.24 if col == 0 else -0.15, y=1.03, fontsize=9.0)
    add_red_arrow(ax, xy=(r_sec.shape[1] * 0.52, t0_r_s + (t1_r_s - t0_r_s) * 0.45), xytext=(r_sec.shape[1] * 0.72, t0_r_s + (t1_r_s - t0_r_s) * 0.72))

ax_fr = fig.add_subplot(gs[1, 0])
mr_f = freqs_r <= 125.0
ax_fr.plot(freqs_r[mr_f], specs_r["noisy"][mr_f], color="#111111", lw=1.15, label="Field input")
ax_fr.plot(freqs_r[mr_f], specs_r["unet"][mr_f], color="#F28E2B", lw=0.95, ls="--", label="U-Net")
ax_fr.plot(freqs_r[mr_f], specs_r["hp02"][mr_f], color="#2CA02C", lw=0.85, ls=":", label="ViT-Aniso")
ax_fr.plot(freqs_r[mr_f], specs_r["vitnc"][mr_f], color="#C81D25", lw=0.95, ls="-.", label="ViT No-Cond")
ax_fr.plot(freqs_r[mr_f], specs_r["hp05"][mr_f], color="#18509F", lw=1.05, label="ViT-Wider")
ax_fr.set_xlabel("Frequency (Hz)", labelpad=1.5)
ax_fr.set_ylabel("Mean FFT amp.", labelpad=1.5)
ax_fr.set_xlim(0, 125)
ax_fr.set_ylim(0, None)
ax_fr.legend(loc="upper right", fontsize=5.1, handlelength=1.4, borderpad=0.25)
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
print("Generating fig_mobil_avo_marine.png (Mobil AVO shot 500: Field, UNet, ViT-Aniso, No-Cond, ViT-Wider)...")
mobil_sgy = ROOT_ORIG / "data/raw/mobil_avo_marine/mobil_avo_line12.segy"
mob_shot = read_segy_shot(mobil_sgy, shot_idx=500, traces_per_shot=120)
mob_unet = tile_infer_2d(m_unet, mob_shot, None)
mob_hp02 = tile_infer_2d(m_hp02, mob_shot, None)
mob_vitnc = tile_infer_2d(m_vitnc, mob_shot, None)
mob_hp05 = tile_infer_2d(m_hp05, mob_shot, None)

cfg_mobil = load_config(ROOT_ORIG / "configs/eval_mobil_avo_marine.yaml")
ds_mobil_test = build_dataset_from_config(cfg_mobil["data"], split="test", seed=42)
freqs_m, specs_m = compute_mean_fft_over_dataset(
    ds_mobil_test,
    {"hp05": m_hp05, "hp02": m_hp02, "vitnc": m_vitnc, "unet": m_unet},
    fk_filter=None,
    dt=0.004,
)

vmax_mob = float(np.percentile(np.abs(mob_shot), 98.0))
ext_mob = [0, 120, 6.0, 0.0]

fig = plt.figure(figsize=(10.8, 5.45), dpi=300)
gs = GridSpec(2, 6, width_ratios=[1, 1, 1, 1, 1, 0.055], wspace=0.30, hspace=0.23, left=0.06, right=0.945, top=0.955, bottom=0.085)
top_mob = [("(a)", mob_shot), ("(c)", mob_unet), ("(e)", mob_hp02), ("(g)", mob_vitnc), ("(i)", mob_hp05)]
bot_mob = [("(d)", mob_shot - mob_unet), ("(f)", mob_shot - mob_hp02), ("(h)", mob_shot - mob_vitnc), ("(j)", mob_shot - mob_hp05)]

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
    add_red_arrow(ax, xy=(105, 0.85), xytext=(70, 0.30))

ax_fm = fig.add_subplot(gs[1, 0])
mm_f = freqs_m <= 125.0
ax_fm.plot(freqs_m[mm_f], specs_m["noisy"][mm_f], color="#111111", lw=1.15, label="Field input")
ax_fm.plot(freqs_m[mm_f], specs_m["unet"][mm_f], color="#F28E2B", lw=0.95, ls="--", label="U-Net")
ax_fm.plot(freqs_m[mm_f], specs_m["hp02"][mm_f], color="#2CA02C", lw=0.85, ls=":", label="ViT-Aniso")
ax_fm.plot(freqs_m[mm_f], specs_m["vitnc"][mm_f], color="#C81D25", lw=0.95, ls="-.", label="ViT No-Cond")
ax_fm.plot(freqs_m[mm_f], specs_m["hp05"][mm_f], color="#18509F", lw=1.05, label="ViT-Wider")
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

print("ALL 8 V2 JOURNAL FIGURES GENERATED IN:", OUT)
