# `SeismicViTDenoiser`: Noise-Conditioned Residual Vision Transformer for 2D Seismic Denoising

A modular, reproducible PyTorch codebase for **2D seismic noise attenuation**, built around a **Noise-Conditioned Residual Vision Transformer (`SeismicViTDenoiser`)** designed to suppress marine swell and acquisition noise while preserving reflector continuity, fault geometry, wavelet phase, and signal bandwidth across synthetic and real field surveys.

## Architecture Overview

`SeismicViTDenoiser` ([models/vit_denoiser.py](models/vit_denoiser.py)) processes normalized 2D seismic windows of shape `(B, 1, H, W)` (time samples $\times$ traces):

1. **Configurable Square & Anisotropic Patch Tokenization:** Strided `Conv2d` patch projection supporting square (`4`, `8`, `16`) and rectangular anisotropic patches such as `[16, 4]` (`SeismicViT-Aniso`, $256$ tokens), paired with learnable 2D positional embeddings (`std=0.02`) and bicubic interpolation for variable evaluation sizes.
2. **Noise-Level Conditioning (`AdaLN-Zero`):** `SinusoidalNoiseEmbedding` maps scalar noise level $\sigma$ through `log1p` scaling, 64-frequency sinusoidal encoding, and a 2-layer GELU MLP into `cond_dim`. Each pre-norm `ConditionedTransformerBlock` modulates LayerNorm outputs via zero-initialized `(shift1, scale1, shift2, scale2)` vectors. For unlabeled real field data, a 2D Immerkaer Laplacian Median Absolute Deviation (MAD) estimator supplies an automatic fallback $\hat{\sigma}_{\text{MAD}}$. Set `use_conditioning: false` for the unconditioned ablation.
3. **Global Residual Learning & Physics-Aware Loss:** The linear unpatchify head predicts the additive noise field $\hat{\boldsymbol{\epsilon}}$ and subtracts it from the input:
   $$\hat{\mathbf{x}}_{\text{denoised}} = \mathbf{x}_{\text{noisy}} - \hat{\boldsymbol{\epsilon}}(\mathbf{x}_{\text{noisy}}, \sigma)$$
   All neural models are trained with `SeismicDenoisingLoss` ([models/losses.py](models/losses.py)): residual `SmoothL1Loss(beta=0.05)` + vertical log-FFT spectral consistency (`0.05`) + vertical/lateral finite-difference gradient consistency (`0.05`).

## Repository Structure

```text
SeismicViTDenoiser/
├── configs/
│   ├── quick_smoke.yaml                    # Fast offline smoke test (procedural data)
│   ├── train_barros_swell_vit_p8.yaml      # Phase 3 primary ViT (p=8, AdaLN, 50 ep, 3.76M)
│   ├── phase3_barros_vit_{p4,p16,nocond}.yaml  # Phase 3 patch-size & conditioning ablations
│   ├── phase3_barros_{unet,dncnn}.yaml     # Controlled CNN baselines (UNet 4.38M, DnCNN 1.78M)
│   ├── eval_barros_seam_zero_shot.yaml     # Zero-shot evaluation on Barros Seismic_B (SEAM)
│   ├── eval_reate_potiguar.yaml            # Zero-shot real onshore evaluation (REATE Potiguar)
│   ├── eval_mobil_avo_marine.yaml          # Zero-shot real offshore evaluation (Mobil AVO L12)
│   └── hp_sweep/
│       ├── hp01_sched_120ep_warmup.yaml    # 120 ep + 5-ep linear warmup + AdamW wd=1e-2 (3.76M)
│       ├── hp02_aniso_p16x4_120ep.yaml     # SeismicViT-Aniso: 16x4 patches, best pure swell (3.76M)
│       ├── hp03_loss_strong_spec_grad.yaml # Tighter loss ablation (beta=0.02, spec=0.10, grad=0.10)
│       ├── hp04_deeper_d192_L9_5.54M.yaml  # Deeper ViT under 6M (d=192, L=9, drop=0.05, 5.54M)
│       └── hp05_wider_d224_L7_5.91M.yaml   # SeismicViT-Wider: best overall balanced (d=224, L=7, 5.91M)
├── data/
│   ├── loaders.py                          # Leak-free group splits, SEG-Y (recursive), Swell/NPZ, Procedural
│   ├── noise.py                            # White Gaussian, non-IID, colored/swell & noise-bank mixing
│   ├── normalization.py                    # Noisy-only per-patch std/max-abs norm + 2D Laplacian MAD
│   └── synthetic_generator.py              # Offline folded/faulted reflectivity sections for CI tests
├── models/
│   ├── vit_denoiser.py                     # SeismicViTDenoiser, SinusoidalNoiseEmbedding, AdaLN-Zero blocks
│   ├── baselines.py                        # UNetBaseline, DnCNNBaseline, Bandpass, SVD, and f-k filters
│   └── losses.py                           # SmoothL1 + vertical FFT + spatial gradient loss
├── training/
│   ├── engine.py                           # Train/val loop with CUDA AMP, grad clipping, CSV logging
│   ├── pretrain.py                         # Training CLI with optional linear LR warmup + cosine decay
│   └── finetune.py                         # Transfer-learning CLI (--eval-zero-shot-first, --freeze-blocks)
├── evaluation/
│   ├── metrics.py                          # Median/mean SNR, PSNR, SSIM, signal-leakage |rho|, FFT
│   ├── visualize.py                        # Standalone diagnostic PNG generator
│   └── evaluate.py                         # Unified CLI for checkpoints & classical filters
├── scripts/
│   ├── prepare_barros_segy.py              # Shot-gather-grouped NPZ builder for Barros SEG-Y volumes
│   ├── prepare_brazil_datasets.py          # Dataverse download helper & REATE SEG-Y inspector
│   ├── slurm_phase3_model.sh               # Slurm job script for Phase 3 models on NPAD GPUs
│   ├── slurm_hp_sweep_model.sh             # Slurm job script for <6M HP sweep + 4-regime evaluation
│   ├── make_journal_figures.py             # Publication figures for Phase 3 report (../projfinallatex/)
│   └── make_journal_figures_v2.py          # Publication figures for HP-validated report (../projfinallatex_v2/)
├── tests/                                  # 21 automated unit & integration tests
└── utils/                                  # Deterministic seeding, YAML merging, CSV logger
```

Related technical reports live in sibling directories:
- `../projfinallatex/seismicvit_report.pdf` — Initial Phase 3 benchmark report (`50` epochs).
- `../projfinallatex_v2/seismicvit_report_v2.pdf` — Updated report incorporating the `< 6M` hyperparameter validation (`SeismicViT-Wider` and `SeismicViT-Aniso`).

## Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt

# Required for SEG-Y field/benchmark datasets and running unit tests
pip install segyio pytest
```

## Running Unit Tests

All **21 unit and integration tests** run offline using built-in procedural data:

```bash
python3 -m unittest discover -s tests -v
# or
pytest -v
```

## Datasets Evaluated

All loaders enforce **shot-gather or survey-level train/val/test separation** (zero overlapping patches across splits), `NaN`/`Inf` sanitization, muted-window filtering (`min_patch_std`), and **noisy-only per-patch normalization** so training and blind field inference use identical statistics:

1. **Barros et al. `Seismic_D` (Marmousi + Real Brazilian Marine Swell Noise)** — Supervised train/val/test (`25,281` non-overlapping `128×128` patches from `420` offshore shot gathers across `Noisy_1_1`, `Noisy_1_5`, `Noisy_2_2`, `Noisy_2_10`, $\Delta t = 2\,\text{ms}$; `3,843` unseen test windows). Source: Harvard Dataverse DOI [`10.7910/DVN/EXOCYD`](https://doi.org/10.7910/DVN/EXOCYD) (`arXiv:2410.08231`).
2. **Barros et al. `Seismic_B` (SEAM Salt/Subsalt + Real Marine Swell Noise)** — Zero-shot cross-geology test (`2,111` reflection-zone windows from `60` unseen deepwater salt/subsalt shots, `Noisy_2_2`, $\Delta t = 2\,\text{ms}$, median input SNR `2.18 dB`).
3. **REATE / ANP–CPRM Bacia Potiguar (Onshore Brazil 2D SEG-Y)** — Zero-shot real onshore post-stack migrated field test (`67` lines across `9` surveys, $\Delta t = 2\,\text{ms}$; `508` held-out test windows, field-only). Source: [reate.cprm.gov.br/anp](https://reate.cprm.gov.br/anp/).
4. **Mobil AVO Viking Graben Line 12 (Offshore North Sea Pre-Stack SEG-Y)** — Zero-shot real offshore marine pre-stack test (`1,001` shots $\times$ `120` traces, $\Delta t = 4\,\text{ms}$; `600` test windows across `60` unseen shots, field-only). Source: [SEG Open Data](https://wiki.seg.org/wiki/Open_data).
5. **Procedural (`ProceduralSeismicDataset`)** — Offline 2D synthetic sections used exclusively for deterministic CI verification and smoke tests.

### Preparing Datasets

```bash
# List or download Barros et al. swell-noise files from Harvard Dataverse
python3 scripts/prepare_brazil_datasets.py --dataset barros-swell --list-only
python3 scripts/prepare_brazil_datasets.py --dataset barros-swell --output-dir data/raw/barros_zips

# Build shot-gather-grouped NPZ patches from Barros SEG-Y volumes
python3 scripts/prepare_barros_segy.py --help

# Inspect REATE / ANP Bacia Potiguar SEG-Y files placed under data/raw/reate_potiguar/
python3 scripts/prepare_brazil_datasets.py --dataset inspect-segy --path data/raw/reate_potiguar
```

## Quickstart & Reproducing Experiments

### 1. Fast Offline Smoke Run

```bash
python3 -m training.pretrain --config configs/quick_smoke.yaml --output-dir runs/quick_smoke
```

### 2. Phase 3 Training & Baselines (Barros `Seismic_D`)

```bash
# Primary Phase 3 ViT (p=8, AdaLN-Zero, 50 epochs)
python3 -m training.pretrain --config configs/train_barros_swell_vit_p8.yaml --output-dir runs/vit_p8

# Patch-size & conditioning ablations + controlled CNN baselines
python3 -m training.pretrain --config configs/phase3_barros_vit_p4.yaml --output-dir runs/vit_p4
python3 -m training.pretrain --config configs/phase3_barros_vit_p16.yaml --output-dir runs/vit_p16
python3 -m training.pretrain --config configs/phase3_barros_vit_nocond.yaml --output-dir runs/vit_nocond
python3 -m training.pretrain --config configs/phase3_barros_unet.yaml --output-dir runs/unet
python3 -m training.pretrain --config configs/phase3_barros_dncnn.yaml --output-dir runs/dncnn

# Classical baselines (Bandpass, SVD, f-k)
python3 -m evaluation.evaluate --config configs/train_barros_swell_vit_p8.yaml --classical-baseline bandpass --output-dir runs/bandpass
python3 -m evaluation.evaluate --config configs/train_barros_swell_vit_p8.yaml --classical-baseline svd --output-dir runs/svd
python3 -m evaluation.evaluate --config configs/train_barros_swell_vit_p8.yaml --classical-baseline fk --output-dir runs/fk
```

### 3. Under-6M Hyperparameter Validation (Recommended Configurations)

```bash
# Best Overall / Balanced Cross-Domain Model (SeismicViT-Wider: d=224, L=7, drop=0.05, 5.91M)
python3 -m training.pretrain --config configs/hp_sweep/hp05_wider_d224_L7_5.91M.yaml --output-dir runs/hp05_wider

# Best Pure Marine Swell Accuracy (SeismicViT-Aniso: 16x4 patches, drop=0.0, 3.76M)
python3 -m training.pretrain --config configs/hp_sweep/hp02_aniso_p16x4_120ep.yaml --output-dir runs/hp02_aniso

# Or submit on Slurm (trains + evaluates Marmousi, SEAM, REATE, and Mobil AVO automatically)
sbatch -p gpu-4-a100,gpu-8-v100 scripts/slurm_hp_sweep_model.sh configs/hp_sweep/hp05_wider_d224_L7_5.91M.yaml hp05_wider_d224_L7_5.91M
sbatch -p gpu-4-a100,gpu-8-v100 scripts/slurm_hp_sweep_model.sh configs/hp_sweep/hp02_aniso_p16x4_120ep.yaml hp02_aniso_p16x4_120ep
```

### 4. Zero-Shot Cross-Dataset & Real-Field Evaluation

```bash
CKPT=runs/hp05_wider/best.pt

python3 -m evaluation.evaluate --config configs/eval_barros_seam_zero_shot.yaml --checkpoint "$CKPT" --scenario-name seam_zs --output-dir runs/eval_seam
python3 -m evaluation.evaluate --config configs/eval_reate_potiguar.yaml --checkpoint "$CKPT" --scenario-name reate_zs --output-dir runs/eval_reate
python3 -m evaluation.evaluate --config configs/eval_mobil_avo_marine.yaml --checkpoint "$CKPT" --scenario-name mobil_zs --output-dir runs/eval_mobil
```

## Key Experimental Results

Summary across all four benchmarks (`Marmousi` held-out test, `SEAM` zero-shot cross-geology, `REATE Potiguar` zero-shot onshore, and `Mobil AVO` zero-shot offshore marine):

| Model / Filter | Params | Marmousi SNR (dB) | Marmousi SSIM | Marmousi Leak $\|\rho\|$ ($\downarrow$) | SEAM Med / Mean SNR (dB) | SEAM SSIM | SEAM Med / Mean Leak $\|\rho\|$ ($\downarrow$) | REATE Med / Mean Res. E | Mobil AVO Med / Mean Res. E |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| $f$–$k$ fan filter | `0` | `15.69` | `0.9062` | `0.0412` | `11.16 / 9.82` | `0.8176` | `0.0319 / 0.0864` | `0.0417 / 0.0631` | `0.0131 / 0.0175` |
| `DnCNNBaseline` (50 ep) | `1.78M` | `28.91` | `0.9873` | `0.0040` | `21.27 / 21.62` | `0.9511` | `0.0232 / 0.0397` | `0.2556 / 1.0500` | `0.3677 / 0.4332` |
| `SeismicViT` No-Cond (50 ep) | `2.74M` | `28.98` | `0.9898` | `0.0032` | `20.79 / 20.08` | `0.9507` | `0.0197 / 0.0457` | `0.5764 / 1.0038` | `1.0462 / 1.1512` |
| `SeismicViT-Base` ($p=8$, 50 ep) | `3.76M` | `29.19` | `0.9899` | `0.0027` | `21.57 / 21.13` | `0.9557` | `0.0156 / 0.0297` | `0.0752 / 0.1010` | `0.1385 / 0.1750` |
| `UNetBaseline` (50 ep) | `4.38M` | **`32.40`** | `0.9936` | `0.0039` | `23.38 / 22.11` | `0.9648` | `0.0161 / 0.0415` | **`0.0266 / 0.0425`** | **`0.0182 / 0.0288`** |
| **`SeismicViT-Wider` (`hp05`, Best Overall)** | `5.91M` | `31.12` | `0.9932` | **`0.0021`** | `22.87 / 22.44` | `0.9648` | **`0.0102`** `/ 0.0259` | `0.0669 /` **`0.0824`** | **`0.0872 / 0.1074`** |
| **`SeismicViT-Aniso` (`hp02`, Best Swell)** | `3.76M` | **`32.25`** | **`0.9941`** | `0.0022` | **`23.46 / 23.07`** | **`0.9669`** | `0.0104 /` **`0.0228`** | `0.2909 / 0.4901` | `0.5647 / 0.6236` |

## Diagnostic Outputs

Every evaluation run exports:
- `per_window_metrics.csv`: per-patch `snr_db`, `input_snr_db`, `snr_gain_db`, `psnr_db`, `ssim`, `signal_leakage_corr`, and `residual_energy_ratio`.
- `summary_metrics.csv`: **median**-aggregated primary metrics plus IQR and mean across test windows.
- `fft_spectrum.csv`: average 1D vertical FFT amplitude spectrum across traces and windows.
- `figures/` (when `--no-plots` is omitted): standalone PNGs (`noisy_input`, `denoised_output`, shared-scale `residual_section`, `fft_spectrum`, and `clean_reference`).
