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
├── configs/                 # YAML configs for ViT ablations, CNN baselines, transfer & Brazil datasets
├── data/
│   ├── loaders.py           # Hugging Face, SEG-Y (segyio, recursive), Swell Noise, NPY/NPZ, Procedural
│   ├── noise.py             # Gaussian, non-IID, colored/swell, and real-noise bank mixing
│   ├── normalization.py     # Per-patch std/max-abs normalization + MAD sigma estimation
│   ├── synthetic_generator.py
│   └── raw/reate_potiguar/  # Drop folder for REATE/ANP Bacia Potiguar SEG-Y surveys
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
├── scripts/                 # Bash/Slurm sweeps, Brazil benchmark runner & dataset preparation CLI
├── tests/                   # Unit & integration tests (models, baselines, Brazil loaders, end-to-end)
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

All loaders enforce **strict survey/inline-level train/val/test separation** (zero overlapping patches across splits), **NaN/Inf sanitization**, **dead-window filtering** (`min_patch_std`), and **independent per-patch normalization** (`std` or `max_abs`, computed from `x_noisy` so training and real-field inference match identically).

### Brazilian Real-Field Datasets (Priority Benchmarks)

1. **REATE / ANP–CPRM Bacia Potiguar (Onshore Real Field SEG-Y):**
   - Free direct download (2D & 3D post-stack SEG-Y across 23 Brazilian onshore basins, including **Bacia Potiguar**): [reate.cprm.gov.br/anp](https://reate.cprm.gov.br/anp/)
   - Extract the downloaded `.sgy`/`.segy` files (or nested folders) into `data/raw/reate_potiguar/`. `SegySeismicDataset` discovers `.sgy`/`.segy` files recursively, splits strictly by survey/line/inline, automatically falls back to 2D trace-block mode if legacy 3D headers are absent, and skips muted boundary windows.
   - Inspect downloaded files and run zero-shot evaluation:
     ```bash
     python3 scripts/prepare_brazil_datasets.py --dataset inspect-segy --path data/raw/reate_potiguar
     python3 -m evaluation.evaluate \
         --config configs/eval_reate_potiguar.yaml \
         --checkpoint runs/vit_p8_adaln/best.pt \
         --scenario-name potiguar_zero_shot \
         --output-dir runs/potiguar_eval
     ```
2. **Petrobras / COPPE-UFRJ Real Swell Noise Benchmark (Barros et al., Harvard Dataverse DOI `10.7910/DVN/EXOCYD`):**
   - Clean synthetic models (Marmousi / SEAM) paired with real marine acquisition swell noise (`arXiv:2410.08231`).
   - List/download files via the Dataverse helper CLI:
     ```bash
     python3 scripts/prepare_brazil_datasets.py --dataset barros-swell --list-only
     python3 scripts/prepare_brazil_datasets.py --dataset barros-swell --output-dir data/raw/barros_swell_noise
     ```
   - Evaluate zero-shot or fine-tune using [configs/eval_barros_swell_noise.yaml](configs/eval_barros_swell_noise.yaml) / [configs/finetune_barros_swell_noise.yaml](configs/finetune_barros_swell_noise.yaml), or run the full Brazilian cross-dataset suite:
     ```bash
     bash scripts/run_brazil_benchmark.sh
     ```
3. **ANP / BDEP Offshore Basins (Campos, Santos, Potiguar-Mar, Jequitinhonha):**
   - Browse survey polygons at [GeoMaps ANP](https://geomaps.anp.gov.br/); public universities (e.g., UFRN) can request free academic SEG-Y access under Res. ANP nº 889/2022 via `helpdesk@anp.gov.br`.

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

### SEG-Y Volumes (REATE Potiguar, Marmousi2, SEAM, F3 Netherlands, Volve, Penobscot)
```yaml
data:
  source: segy
  path: data/raw/reate_potiguar   # single .sgy/.segy file OR directory (searched recursively)
  is_3d: true                     # auto-falls back to 2D trace blocks if 3D headers are missing
  field_only: true                # set false for clean synthetic SEG-Y (e.g. Marmousi2)
  min_patch_std: 1.0e-5           # filter dead/muted boundary windows
  window_size: 128
  stride: 128
  norm_method: std
```

### Swell Noise Benchmark (`source: swell_noise`) / Local NumPy (`source: npy`)
```yaml
data:
  source: swell_noise
  path: data/raw/barros_swell_noise   # expects clean/+noisy/, clean/+noise/, or .npz archive
  window_size: 128
  norm_method: std
  noise:
    snr_range_db: [-2.0, 10.0]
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
