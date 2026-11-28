# `SeismicViTDenoiser`: Noise-Conditioned Residual Vision Transformer for 2D Seismic Denoising

A modular, reproducible PyTorch codebase for **2D seismic random and coherent noise attenuation**, built around a **Noise-Conditioned Residual Vision Transformer (`SeismicViTDenoiser`)** designed to study cross-dataset generalization from synthetic domains to real field seismic data while preserving geological reflector continuity, faults, wavelet phase, and useful signal bandwidth.

## Architecture Overview

`SeismicViTDenoiser` processes 2D seismic windows of shape `(B, 1, H, W)` (time/depth samples $\times$ traces):

1. **Configurable Patch Tokenization:** Strided `Conv2d` patch projection supporting configurable `patch_size` (`4`, `8`, `16`, or rectangular `(ph, pw)`) plus learnable 2D positional embeddings initialized with truncated normal (`std=0.02`) and bicubic interpolation fallback for variable input resolutions.
2. **Noise-Level Conditioning (AdaLN-Zero):** `SinusoidalNoiseEmbedding` maps scalar noise level ($\sigma$ or $1/\text{SNR}$) through `log1p` scaling, sinusoidal frequency encoding, and a 2-layer GELU MLP into `cond_dim`. Pre-norm `ConditionedTransformerBlock` layers modulate LayerNorm outputs via zero-initialized `(shift1, scale1, shift2, scale2)` parameters. When noise level is unknown (e.g., field inference), a robust 2D Laplacian MAD estimator provides automatic fallback. Set `use_conditioning: false` for the unconditioned ViT ablation.
3. **Global Residual Learning:** Unpatchifies Transformer tokens into the predicted noise residual `pred_noise` and outputs:
   $$x_{\text{denoised}} = x_{\text{noisy}} - \hat{\epsilon}(x_{\text{noisy}}, \sigma)$$

## Repository Structure

```text
.
├── configs/                 # YAML configs for ViT ablations, CNN baselines, and transfer learning
├── data/
│   ├── loaders.py           # Hugging Face, SEG-Y (segyio), NPY/NPZ, and procedural loaders
│   ├── noise.py             # Gaussian, non-IID, colored/swell, and real-noise bank mixing
│   ├── normalization.py     # Per-patch std/max-abs normalization + MAD sigma estimation
│   └── synthetic_generator.py
├── models/
│   ├── vit_denoiser.py      # SeismicViTDenoiser, SinusoidalNoiseEmbedding, ConditionedTransformerBlock
│   ├── baselines.py         # UNetBaseline, DnCNNBaseline, Bandpass, SVD, and f-k filters
│   └── losses.py            # SmoothL1 residual loss + optional spectral & spatial gradient terms
├── training/
│   ├── engine.py            # Deterministic train/val loop, AMP, cosine LR, CSV logging
│   ├── pretrain.py          # Phase 3 synthetic pre-training & ablation CLI
│   └── finetune.py          # Phase 4 zero-shot evaluation + low-LR fine-tuning CLI
├── evaluation/
│   ├── metrics.py           # Median SNR, PSNR, SSIM, signal leakage correlation, average FFT
│   ├── visualize.py         # Standalone PNG plots (noisy, denoised, residual, FFT, clean)
│   └── evaluate.py          # Unified evaluation CLI for checkpoints & classical filters
├── scripts/                 # Bash sweep scripts & Slurm batch job scripts
├── tests/                   # Unit tests for shapes, AdaLN-Zero, baselines, splits, metrics, plots
└── utils/                   # Deterministic seeding, YAML config merging, structured CSV logger
```

## Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt

# Optional: enable Hugging Face datasets and SEG-Y (Marmousi2, SEAM, F3, Volve) support
pip install datasets segyio pytest
```

## Running Unit Tests

```bash
python3 -m unittest discover -s tests -v
# or with pytest:
pytest -v
```

## End-to-End Quickstart

### 1. Fast Smoke Run (Offline Procedural Synthetic Data)

```bash
python3 -m training.pretrain --config configs/quick_smoke.yaml --output-dir runs/quick_smoke
```

This trains `SeismicViTDenoiser`, saves `best.pt` / `last.pt`, exports `train_log.csv`, runs test-set evaluation (`per_window_metrics.csv`, `summary_metrics.csv`, `fft_spectrum.csv`), and writes standalone diagnostic PNGs under `runs/quick_smoke/test_eval/figures/`.

### 2. Synthetic Pre-Training & Ablations (Phase 3)

```bash
# Default SeismicViTDenoiser (patch_size=8, AdaLN enabled)
python3 -m training.pretrain --config configs/pretrain_vit_p8.yaml

# Patch-size ablation (4, 8, 16) and unconditioned ablation (no AdaLN)
python3 -m training.pretrain --config configs/ablation_vit_p4.yaml
python3 -m training.pretrain --config configs/ablation_vit_p16.yaml
python3 -m training.pretrain --config configs/ablation_vit_nocond.yaml

# Controlled CNN baselines (U-Net / DnCNN)
python3 -m training.pretrain --config configs/baseline_unet.yaml
python3 -m training.pretrain --config configs/baseline_dncnn.yaml

# Classical geophysical filter baselines (Bandpass, SVD, f-k)
python3 -m evaluation.evaluate --config configs/pretrain_vit_p8.yaml --classical-baseline svd --output-dir runs/svd_eval
python3 -m evaluation.evaluate --config configs/pretrain_vit_p8.yaml --classical-baseline bandpass --output-dir runs/bandpass_eval
python3 -m evaluation.evaluate --config configs/pretrain_vit_p8.yaml --classical-baseline fk --output-dir runs/fk_eval
```

Or run the full ablation suite in one script:

```bash
bash scripts/run_ablations.sh
```

### 3. Cross-Dataset Generalization & Transfer Learning (Phase 4)

```bash
# Zero-shot evaluation on unseen Synthetic B domain
python3 -m evaluation.evaluate \
    --config configs/cross_synthetic_b.yaml \
    --checkpoint runs/vit_p8_adaln/best.pt \
    --scenario-name cross_synthetic_zero_shot \
    --output-dir runs/cross_synthetic_b

# Zero-shot + Fine-tuning on target/field domain (low LR + freezing first 2 Transformer blocks)
python3 -m training.finetune \
    --config configs/finetune_field.yaml \
    --checkpoint runs/vit_p8_adaln/best.pt \
    --eval-zero-shot-first \
    --freeze-blocks 2 \
    --lr 5e-5 \
    --output-dir runs/finetune_field
```

Or execute all four scenarios (In-Distribution, Cross-Synthetic, Zero-Shot Field, Fine-Tuned Field):

```bash
bash scripts/run_cross_dataset.sh
```

### 4. Slurm Batch Execution

```bash
sbatch scripts/slurm_pretrain.sh configs/pretrain_vit_p8.yaml runs/vit_p8_slurm 42
sbatch scripts/slurm_finetune.sh configs/finetune_field.yaml runs/vit_p8_slurm/best.pt runs/finetune_slurm 2
```

## Dataset Configuration

All loaders enforce **strict survey/inline-level train/val/test separation** (zero overlapping patches across splits) and **independent per-patch normalization** (`std` or `max_abs`, computed from `x_noisy` so training and real-field inference match identically).

### Hugging Face Datasets
Set in your YAML `data:` section:
```yaml
data:
  source: huggingface
  dataset_name: porestar/seismicfoundationmodel-denoise       # or porestar/seismicfoundationmodel-denoise-field
  hf_split: train
  window_size: 128
  norm_method: std
```

### SEG-Y Volumes (Marmousi2, SEAM, F3 Netherlands, Volve, Penobscot)
```yaml
data:
  source: segy
  path: /path/to/f3_netherlands.sgy
  is_3d: true
  field_only: true      # set false for clean synthetic SEG-Y (e.g. Marmousi2)
  window_size: 128
  stride: 128
  norm_method: std
```

### Local NumPy / Swell Noise Benchmark (Barros et al.)
```yaml
data:
  source: npy
  path: /path/to/marmousi_sections.npz
  window_size: 128
  norm_method: std
  noise:
    snr_range_db: [-2.0, 12.0]
    types: [gaussian, real]
    real_noise_path: /path/to/swell_noise_patches.npy
```

## Diagnostic Outputs

Every evaluation run writes:
- `per_window_metrics.csv`: per-patch `snr_db`, `input_snr_db`, `snr_gain_db`, `psnr_db`, `ssim`, `signal_leakage_corr`, and `residual_energy_ratio`.
- `summary_metrics.csv`: **median**-aggregated metrics (primary statistic) plus IQR and mean across test windows.
- `fft_spectrum.csv`: average 1D vertical FFT amplitude spectrum across traces and windows.
- `figures/`: separate standalone PNG files for both the median-representative window and worst/edge-case window:
  - `*_noisy_input.png`
  - `*_denoised_output.png`
  - `*_residual_section.png` (`input - output`, shared amplitude scale for signal-leakage inspection)
  - `*_fft_spectrum.png`
  - `*_clean_reference.png` (when clean ground truth is present)
