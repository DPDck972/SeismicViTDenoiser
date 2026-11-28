"""Noise-Conditioned Residual Vision Transformer (`SeismicViTDenoiser`).

Architecture highlights:
1. Configurable 2D patch tokenization via strided Conv2d + learnable 2D positional embeddings
   initialized with truncated normal distribution (std=0.02).
2. Noise-level conditioning via `SinusoidalNoiseEmbedding` (log1p scaling + 2-layer GELU MLP)
   and AdaLN-Zero `ConditionedTransformerBlock` modulating LayerNorm outputs with zero-initialized
   `(shift1, scale1, shift2, scale2)` parameters.
3. Global residual learning: predicts the noise residual `pred_noise` and outputs
   `x_denoised = x_noisy - pred_noise` to preserve seismic wavelet phase and reflector continuity.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


def _to_2tuple(value: int | tuple[int, int]) -> tuple[int, int]:
    if isinstance(value, int):
        return (value, value)
    if len(value) != 2:
        raise ValueError(f"Expected int or 2-tuple, got {value!r}")
    return (int(value[0]), int(value[1]))


def estimate_batch_noise_level(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Estimate per-patch scalar noise sigma via 2D Laplacian MAD when sigma is unknown.

    Uses the Immerkaer (1996) 2D Laplacian kernel [[1, -2, 1], [-2, 4, -2], [1, -2, 1]]
    normalized by sqrt(36) = 6, with robust Median Absolute Deviation (MAD / 0.6745).

    Args:
        x: Seismic batch tensor of shape ``(B, C, H, W)``.
        eps: Floor value to keep estimated sigma strictly positive.

    Returns:
        Estimated noise standard deviation tensor of shape ``(B,)``.
    """
    kernel = torch.tensor(
        [[1.0, -2.0, 1.0], [-2.0, 4.0, -2.0], [1.0, -2.0, 1.0]],
        dtype=x.dtype,
        device=x.device,
    ).view(1, 1, 3, 3) / 6.0

    # Collapse channel dim if >1 by averaging, though seismic patches use C=1
    x_mono = x.mean(dim=1, keepdim=True)
    if x_mono.shape[-2] < 3 or x_mono.shape[-1] < 3:
        return x_mono.flatten(1).std(dim=1).clamp_min(eps)

    high_freq = F.conv2d(x_mono, kernel)
    flat = high_freq.flatten(1)
    median = flat.median(dim=1, keepdim=True).values
    mad = (flat - median).abs().median(dim=1).values
    sigma = (mad / 0.67448975).clamp_min(eps)
    return sigma


class SinusoidalNoiseEmbedding(nn.Module):
    """Maps scalar noise level (sigma or 1/SNR) via log1p + sinusoidal encoding + 2-layer GELU MLP.

    Args:
        cond_dim: Output conditioning embedding dimension.
        freq_dim: Number of sinusoidal frequency features before the MLP (must be even).
        max_period: Maximum sinusoidal wavelength period.
    """

    def __init__(
        self,
        cond_dim: int,
        freq_dim: int = 128,
        max_period: float = 10000.0,
    ) -> None:
        super().__init__()
        if freq_dim % 2 != 0:
            raise ValueError(f"freq_dim must be even, got {freq_dim}")
        self.cond_dim = cond_dim
        self.freq_dim = freq_dim
        self.max_period = max_period

        half = freq_dim // 2
        freqs = torch.exp(
            -math.log(max_period) * torch.arange(half, dtype=torch.float32) / max(half, 1)
        )
        self.register_buffer("freqs", freqs, persistent=False)

        self.mlp = nn.Sequential(
            nn.Linear(freq_dim, cond_dim),
            nn.GELU(),
            nn.Linear(cond_dim, cond_dim),
            nn.GELU(),
        )

    def forward(self, noise_level: torch.Tensor) -> torch.Tensor:
        """Encode scalar noise levels of shape ``(B,)`` or ``(B, 1)`` into ``(B, cond_dim)``."""
        if noise_level.ndim == 2 and noise_level.shape[-1] == 1:
            noise_level = noise_level.squeeze(-1)
        elif noise_level.ndim != 1:
            raise ValueError(
                f"Expected noise_level of shape (B,) or (B, 1), got {tuple(noise_level.shape)}"
            )

        scaled = torch.log1p(torch.clamp(noise_level.float(), min=0.0))
        angles = scaled[:, None] * self.freqs[None, :].to(device=scaled.device, dtype=scaled.dtype)
        sinusoidal = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)
        return self.mlp(sinusoidal).to(dtype=noise_level.dtype if noise_level.is_floating_point() else torch.float32)


class MultiHeadSelfAttention(nn.Module):
    """Multi-head self-attention backed by PyTorch scaled_dot_product_attention."""

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
        qkv_bias: bool = True,
    ) -> None:
        super().__init__()
        if embed_dim % num_heads != 0:
            raise ValueError(
                f"embed_dim ({embed_dim}) must be divisible by num_heads ({num_heads})"
            )
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.attn_drop = attn_drop

        self.qkv = nn.Linear(embed_dim, 3 * embed_dim, bias=qkv_bias)
        self.proj = nn.Linear(embed_dim, embed_dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, num_tokens, embed_dim = x.shape
        qkv = self.qkv(x).reshape(batch_size, num_tokens, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(dim=0)

        out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            dropout_p=self.attn_drop if self.training else 0.0,
        )
        out = out.transpose(1, 2).reshape(batch_size, num_tokens, embed_dim)
        out = self.proj_drop(self.proj(out))
        return out


class ConditionedTransformerBlock(nn.Module):
    """Pre-norm Transformer block with AdaLN-Zero noise-level modulation.

    When ``use_conditioning=True``, a zero-initialized projection maps the noise
    conditioning vector ``cond`` to ``(shift1, scale1, shift2, scale2)`` and modulates
    the two LayerNorm outputs as ``norm(x) * (1 + scale) + shift``.
    """

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        cond_dim: int | None = None,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        attn_drop: float = 0.0,
        use_conditioning: bool = True,
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.use_conditioning = use_conditioning

        self.norm1 = nn.LayerNorm(embed_dim, elementwise_affine=not use_conditioning)
        self.attn = MultiHeadSelfAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            attn_drop=attn_drop,
            proj_drop=dropout,
        )
        self.norm2 = nn.LayerNorm(embed_dim, elementwise_affine=not use_conditioning)

        hidden_dim = int(embed_dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, embed_dim),
            nn.Dropout(dropout),
        )

        if use_conditioning:
            if cond_dim is None:
                raise ValueError("cond_dim must be provided when use_conditioning=True")
            self.adaln_modulation = nn.Sequential(
                nn.GELU(),
                nn.Linear(cond_dim, 4 * embed_dim),
            )
            # AdaLN-Zero: initialize shift1, scale1, shift2, scale2 projection to zero
            nn.init.zeros_(self.adaln_modulation[1].weight)
            nn.init.zeros_(self.adaln_modulation[1].bias)
        else:
            self.adaln_modulation = None

    @staticmethod
    def _modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        return x * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1)

    def forward(self, x: torch.Tensor, cond: torch.Tensor | None = None) -> torch.Tensor:
        if self.use_conditioning:
            if cond is None:
                raise ValueError("ConditionedTransformerBlock requires `cond` when use_conditioning=True")
            shift1, scale1, shift2, scale2 = self.adaln_modulation(cond).chunk(4, dim=-1)
            h1 = self._modulate(self.norm1(x), shift1, scale1)
            x = x + self.attn(h1)
            h2 = self._modulate(self.norm2(x), shift2, scale2)
            x = x + self.mlp(h2)
        else:
            x = x + self.attn(self.norm1(x))
            x = x + self.mlp(self.norm2(x))
        return x


class SeismicViTDenoiser(nn.Module):
    """Noise-Conditioned Residual Vision Transformer for 2D seismic denoising.

    Args:
        img_size: Nominal 2D patch size ``(H, W)`` (time/depth samples x traces).
        patch_size: Token patch size (int or ``(ph, pw)``), e.g. ``4``, ``8``, or ``16``.
        in_channels: Number of input seismic channels (default ``1``).
        embed_dim: Transformer token embedding dimension.
        depth: Number of Transformer blocks.
        num_heads: Number of self-attention heads.
        cond_dim: Dimension of noise-level conditioning embedding (defaults to ``embed_dim``).
        mlp_ratio: Expansion ratio inside Transformer feed-forward blocks.
        dropout: Dropout probability for MLP and attention projections.
        attn_drop: Attention weight dropout probability.
        use_conditioning: If True, enables `SinusoidalNoiseEmbedding` and AdaLN-Zero blocks.
            Set False for the unconditioned ablation study (Ablation 2).
    """

    def __init__(
        self,
        img_size: int | tuple[int, int] = 128,
        patch_size: int | tuple[int, int] = 8,
        in_channels: int = 1,
        embed_dim: int = 192,
        depth: int = 6,
        num_heads: int = 6,
        cond_dim: int | None = None,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        attn_drop: float = 0.0,
        use_conditioning: bool = True,
    ) -> None:
        super().__init__()
        self.img_size = _to_2tuple(img_size)
        self.patch_size = _to_2tuple(patch_size)
        self.in_channels = in_channels
        self.embed_dim = embed_dim
        self.depth = depth
        self.num_heads = num_heads
        self.cond_dim = cond_dim if cond_dim is not None else embed_dim
        self.use_conditioning = use_conditioning

        if self.img_size[0] % self.patch_size[0] != 0 or self.img_size[1] % self.patch_size[1] != 0:
            raise ValueError(
                f"img_size {self.img_size} must be divisible by patch_size {self.patch_size}"
            )

        self.grid_size = (
            self.img_size[0] // self.patch_size[0],
            self.img_size[1] // self.patch_size[1],
        )
        self.num_patches = self.grid_size[0] * self.grid_size[1]

        # 1. Configurable patch tokenization via strided Conv2d
        self.patch_embed = nn.Conv2d(
            in_channels=in_channels,
            out_channels=embed_dim,
            kernel_size=self.patch_size,
            stride=self.patch_size,
        )

        # Learnable 2D positional embeddings initialized with truncated normal (std=0.02)
        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_patches, embed_dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        self.pos_drop = nn.Dropout(dropout)

        # 2. Noise-level conditioning (AdaLN-Zero)
        if use_conditioning:
            self.noise_embed: SinusoidalNoiseEmbedding | None = SinusoidalNoiseEmbedding(
                cond_dim=self.cond_dim
            )
        else:
            self.noise_embed = None

        self.blocks = nn.ModuleList(
            [
                ConditionedTransformerBlock(
                    embed_dim=embed_dim,
                    num_heads=num_heads,
                    cond_dim=self.cond_dim if use_conditioning else None,
                    mlp_ratio=mlp_ratio,
                    dropout=dropout,
                    attn_drop=attn_drop,
                    use_conditioning=use_conditioning,
                )
                for _ in range(depth)
            ]
        )

        self.final_norm = nn.LayerNorm(embed_dim, elementwise_affine=not use_conditioning)
        if use_conditioning:
            self.final_adaln = nn.Sequential(
                nn.GELU(),
                nn.Linear(self.cond_dim, 2 * embed_dim),
            )
            nn.init.zeros_(self.final_adaln[1].weight)
            nn.init.zeros_(self.final_adaln[1].bias)
        else:
            self.final_adaln = None

        # 3. Unpatchify projection head to predict residual noise
        patch_pixels = in_channels * self.patch_size[0] * self.patch_size[1]
        self.head = nn.Linear(embed_dim, patch_pixels)

        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.trunc_normal_(self.patch_embed.weight, std=0.02)
        if self.patch_embed.bias is not None:
            nn.init.zeros_(self.patch_embed.bias)
        nn.init.trunc_normal_(self.head.weight, std=0.02)
        nn.init.zeros_(self.head.bias)

    def _get_pos_embed(self, grid_h: int, grid_w: int) -> torch.Tensor:
        if (grid_h, grid_w) == self.grid_size:
            return self.pos_embed

        pos = self.pos_embed.reshape(1, self.grid_size[0], self.grid_size[1], self.embed_dim)
        pos = pos.permute(0, 3, 1, 2)
        pos = F.interpolate(pos, size=(grid_h, grid_w), mode="bicubic", align_corners=False)
        return pos.permute(0, 2, 3, 1).reshape(1, grid_h * grid_w, self.embed_dim)

    def unpatchify(self, tokens: torch.Tensor, grid_h: int, grid_w: int) -> torch.Tensor:
        """Reconstruct ``(B, C, H, W)`` 2D seismic patches from flattened token predictions."""
        batch_size = tokens.shape[0]
        ph, pw = self.patch_size
        c = self.in_channels
        x = tokens.reshape(batch_size, grid_h, grid_w, c, ph, pw)
        x = x.permute(0, 3, 1, 4, 2, 5).contiguous()
        return x.reshape(batch_size, c, grid_h * ph, grid_w * pw)

    def predict_noise(
        self,
        x_noisy: torch.Tensor,
        noise_level: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Predict the additive noise residual ``pred_noise`` of shape ``(B, C, H, W)``."""
        if x_noisy.ndim != 4:
            raise ValueError(f"Expected 4D input (B, C, H, W), got {tuple(x_noisy.shape)}")
        batch_size, channels, height, width = x_noisy.shape
        ph, pw = self.patch_size
        if channels != self.in_channels:
            raise ValueError(f"Expected {self.in_channels} channels, got {channels}")
        if height % ph != 0 or width % pw != 0:
            raise ValueError(
                f"Input spatial dims ({height}, {width}) must be divisible by patch_size {self.patch_size}"
            )

        grid_h, grid_w = height // ph, width // pw

        # Tokenize and add 2D positional embeddings
        tokens = self.patch_embed(x_noisy).flatten(2).transpose(1, 2)
        tokens = self.pos_drop(tokens + self._get_pos_embed(grid_h, grid_w))

        # Compute noise conditioning embedding if enabled
        cond: torch.Tensor | None = None
        if self.use_conditioning:
            if noise_level is None:
                noise_level = estimate_batch_noise_level(x_noisy)
            elif noise_level.ndim == 0:
                noise_level = noise_level.expand(batch_size)
            cond = self.noise_embed(noise_level.to(device=x_noisy.device, dtype=x_noisy.dtype))

        for block in self.blocks:
            tokens = block(tokens, cond)

        tokens = self.final_norm(tokens)
        if self.use_conditioning and self.final_adaln is not None and cond is not None:
            shift, scale = self.final_adaln(cond).chunk(2, dim=-1)
            tokens = tokens * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1)

        patch_preds = self.head(tokens)
        return self.unpatchify(patch_preds, grid_h, grid_w)

    def forward(
        self,
        x_noisy: torch.Tensor,
        noise_level: torch.Tensor | None = None,
        return_noise: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Compute denoised seismic patch via global residual subtraction.

        ``x_denoised = x_noisy - pred_noise``

        Args:
            x_noisy: Noisy seismic input tensor of shape ``(B, 1, H, W)``.
            noise_level: Optional scalar noise level per sample of shape ``(B,)`` or ``(B, 1)``.
                If omitted while ``use_conditioning=True``, estimated via robust 2D Laplacian MAD.
            return_noise: If True, returns ``(x_denoised, pred_noise)``.

        Returns:
            ``x_denoised`` or ``(x_denoised, pred_noise)`` of shape ``(B, 1, H, W)``.
        """
        pred_noise = self.predict_noise(x_noisy, noise_level=noise_level)
        x_denoised = x_noisy - pred_noise
        if return_noise:
            return x_denoised, pred_noise
        return x_denoised

    def freeze_early_blocks(self, num_blocks: int, freeze_patch_embed: bool = False) -> None:
        """Freeze the first ``num_blocks`` Transformer blocks for transfer learning."""
        if num_blocks < 0 or num_blocks > len(self.blocks):
            raise ValueError(f"num_blocks must be in [0, {len(self.blocks)}], got {num_blocks}")
        if freeze_patch_embed:
            for param in self.patch_embed.parameters():
                param.requires_grad = False
            self.pos_embed.requires_grad = False
        for idx in range(num_blocks):
            for param in self.blocks[idx].parameters():
                param.requires_grad = False

    def unfreeze_all(self) -> None:
        """Re-enable gradient updates for all model parameters."""
        for param in self.parameters():
            param.requires_grad = True

    def count_parameters(self) -> dict[str, int]:
        """Return total and trainable parameter counts."""
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {"total": total, "trainable": trainable}


def build_model_from_config(model_cfg: dict[str, Any]) -> nn.Module:
    """Instantiate a neural denoiser (`vit`, `unet`, or `dncnn`) from a config dictionary."""
    from models.baselines import DnCNNBaseline, UNetBaseline

    arch = str(model_cfg.get("architecture", "vit")).lower()
    if arch in {"vit", "seismic_vit", "seismicvitdenoiser"}:
        return SeismicViTDenoiser(
            img_size=model_cfg.get("img_size", 128),
            patch_size=model_cfg.get("patch_size", 8),
            in_channels=int(model_cfg.get("in_channels", 1)),
            embed_dim=int(model_cfg.get("embed_dim", 192)),
            depth=int(model_cfg.get("depth", 6)),
            num_heads=int(model_cfg.get("num_heads", 6)),
            cond_dim=model_cfg.get("cond_dim", None),
            mlp_ratio=float(model_cfg.get("mlp_ratio", 4.0)),
            dropout=float(model_cfg.get("dropout", 0.0)),
            attn_drop=float(model_cfg.get("attn_drop", 0.0)),
            use_conditioning=bool(model_cfg.get("use_conditioning", True)),
        )
    if arch == "unet":
        return UNetBaseline(
            in_channels=int(model_cfg.get("in_channels", 1)),
            base_channels=int(model_cfg.get("base_channels", 48)),
            depth=int(model_cfg.get("depth", 3)),
            use_noise_channel=bool(model_cfg.get("use_noise_channel", False)),
        )
    if arch == "dncnn":
        return DnCNNBaseline(
            in_channels=int(model_cfg.get("in_channels", 1)),
            channels=int(model_cfg.get("channels", 96)),
            depth=int(model_cfg.get("depth", 12)),
            use_bn=bool(model_cfg.get("use_bn", True)),
            use_noise_channel=bool(model_cfg.get("use_noise_channel", False)),
        )
    raise ValueError(f"Unknown model architecture: {arch!r}")
