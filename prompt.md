# Role
Act as a Senior Machine Learning Engineer and Computational Geophysicist specializing in PyTorch, Vision Transformers, and seismic signal processing.

# Objective
Implement a modular, reproducible PyTorch codebase for **2D seismic noise attenuation** using a **Noise-Conditioned Residual Vision Transformer (`SeismicViTDenoiser`)**, designed to evaluate cross-dataset generalization from synthetic seismic domains to real field data.

# Proposed Architecture: `SeismicViTDenoiser`
Build the model around the following specifications for 2D seismic patches of shape `(B, 1, H, W)` (time/depth samples x traces):

1. **Patch Tokenization:**
   - Configurable `patch_size` (e.g., `4`, `8`, `16`) via a strided `Conv2d` projection into `embed_dim`.
   - Learnable 2D positional embeddings initialized with truncated normal distribution (`std=0.02`) to preserve vertical time/depth and lateral trace geometry.
2. **Noise-Level Conditioning (AdaLN-Zero):**
   - `SinusoidalNoiseEmbedding` mapping scalar noise level (`sigma` or `1/SNR`) through `log1p` scaling and a 2-layer GELU MLP into `cond_dim`.
   - Pre-norm Transformer blocks (`ConditionedTransformerBlock`) modulating LayerNorm outputs via learned shift and scale parameters (`shift1`, `scale1`, `shift2`, `scale2`) initialized to zero for stable training.
3. **Global Residual Learning:**
   - Unpatchify token outputs back to `(B, 1, H, W)` to predict the noise residual `pred_noise`.
   - Compute the denoised seismic patch as `x_denoised = x_noisy - pred_noise` to preserve seismic wavelet phase, polarity, and fine reflector boundaries.

# Experimental & Data Requirements
- **Datasets:** Support loading synthetic pairs (e.g., `porestar/seismicfoundationmodel-denoise`, Marmousi2 / SEAM) and real field slices (e.g., `porestar/seismicfoundationmodel-denoise-field`, F3 Netherlands / Volve via `segyio`, and real swell-noise mixtures).
- **Preprocessing:** Per-patch normalization (standard deviation or max-abs) with strict train/val/test separation by survey/inline to prevent data leakage.
- **Baselines:** Include a lightweight CNN baseline (e.g., U-Net or DnCNN) and a classical filter baseline (bandpass or SVD/f-k) under identical data splits.
- **Loss Function:** `SmoothL1Loss` on the predicted residual (`pred_noise` vs. `x_noisy - x_clean`), with an optional spectral/gradient consistency term.
- **Transfer Learning:** Support both **zero-shot** evaluation on unseen datasets and **fine-tuning** (low learning rate, optional freezing of early blocks) for domain adaptation.

# Engineering & Evaluation Standards
- Fixed random seeds across PyTorch, NumPy, and Python for deterministic runs.
- CLI-configurable training/evaluation scripts (compatible with both local GPUs and Slurm batch jobs) exporting structured CSV logs.
- Aggregate quantitative metrics (**SNR, PSNR, SSIM**) using the **median** across test patches.
- Generate separate, standalone figures for: (1) noisy input, (2) denoised output, (3) residual section (`input - output`) to inspect signal leakage, and (4) average FFT amplitude spectrum comparison.

# Acceptance Criteria
- Clean, type-annotated PyTorch code with unit tests verifying tensor shapes for multiple `patch_size` values.
- End-to-end runnable pipeline from data loading to metric CSVs and diagnostic plots.
- Clear `README.md` documenting environment setup, commands, and dataset configuration.
