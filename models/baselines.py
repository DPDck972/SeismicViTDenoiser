"""Controlled CNN and classical geophysical baselines for 2D seismic denoising.

Includes:
- Lightweight CNN baselines (`UNetBaseline`, `DnCNNBaseline`) using global residual learning
  (`x_denoised = x_noisy - pred_noise`) under parameter budgets comparable to `SeismicViTDenoiser`.
- Classical signal-processing filters (`BandpassFilterBaseline`, `SVDFilterBaseline`,
  `FKFilterBaseline`) operating on `(B, 1, H, W)` tensors or `(H, W)` NumPy arrays.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, sosfiltfilt
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.vit_denoiser import estimate_batch_noise_level


class DnCNNBaseline(nn.Module):
    """Residual DnCNN baseline for 2D seismic noise attenuation."""

    def __init__(
        self,
        in_channels: int = 1,
        channels: int = 96,
        depth: int = 12,
        use_bn: bool = True,
        use_noise_channel: bool = False,
    ) -> None:
        super().__init__()
        if depth < 3:
            raise ValueError(f"DnCNN depth must be >= 3, got {depth}")
        self.in_channels = in_channels
        self.use_noise_channel = use_noise_channel

        first_in = in_channels + (1 if use_noise_channel else 0)
        layers: list[nn.Module] = [
            nn.Conv2d(first_in, channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        ]
        for _ in range(depth - 2):
            layers.append(nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=not use_bn))
            if use_bn:
                layers.append(nn.BatchNorm2d(channels))
            layers.append(nn.ReLU(inplace=True))
        layers.append(nn.Conv2d(channels, in_channels, kernel_size=3, padding=1))
        self.net = nn.Sequential(*layers)

    def predict_noise(
        self,
        x_noisy: torch.Tensor,
        noise_level: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.use_noise_channel:
            if noise_level is None:
                noise_level = estimate_batch_noise_level(x_noisy)
            sigma_map = noise_level.view(-1, 1, 1, 1).to(
                device=x_noisy.device, dtype=x_noisy.dtype
            ).expand(-1, 1, x_noisy.shape[-2], x_noisy.shape[-1])
            inp = torch.cat([x_noisy, sigma_map], dim=1)
        else:
            inp = x_noisy
        return self.net(inp)

    def forward(
        self,
        x_noisy: torch.Tensor,
        noise_level: torch.Tensor | None = None,
        return_noise: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        pred_noise = self.predict_noise(x_noisy, noise_level=noise_level)
        x_denoised = x_noisy - pred_noise
        if return_noise:
            return x_denoised, pred_noise
        return x_denoised

    def count_parameters(self) -> dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {"total": total, "trainable": trainable}


class _ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.GELU(),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class UNetBaseline(nn.Module):
    """Lightweight residual 2D U-Net baseline with configurable depth and width."""

    def __init__(
        self,
        in_channels: int = 1,
        base_channels: int = 48,
        depth: int = 3,
        use_noise_channel: bool = False,
    ) -> None:
        super().__init__()
        if depth < 1:
            raise ValueError(f"UNet depth must be >= 1, got {depth}")
        self.in_channels = in_channels
        self.depth = depth
        self.use_noise_channel = use_noise_channel

        self.encoders = nn.ModuleList()
        self.pools = nn.ModuleList()

        cur_in = in_channels + (1 if use_noise_channel else 0)
        enc_channels: list[int] = []
        for level in range(depth):
            out_ch = base_channels * (2**level)
            self.encoders.append(_ConvBlock(cur_in, out_ch))
            self.pools.append(nn.MaxPool2d(kernel_size=2, stride=2))
            enc_channels.append(out_ch)
            cur_in = out_ch

        bottleneck_ch = base_channels * (2**depth)
        self.bottleneck = _ConvBlock(cur_in, bottleneck_ch)

        self.decoders = nn.ModuleList()
        cur_dec = bottleneck_ch
        for skip_ch in reversed(enc_channels):
            self.decoders.append(_ConvBlock(cur_dec + skip_ch, skip_ch))
            cur_dec = skip_ch

        self.head = nn.Conv2d(base_channels, in_channels, kernel_size=1)

    def predict_noise(
        self,
        x_noisy: torch.Tensor,
        noise_level: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.use_noise_channel:
            if noise_level is None:
                noise_level = estimate_batch_noise_level(x_noisy)
            sigma_map = noise_level.view(-1, 1, 1, 1).to(
                device=x_noisy.device, dtype=x_noisy.dtype
            ).expand(-1, 1, x_noisy.shape[-2], x_noisy.shape[-1])
            x = torch.cat([x_noisy, sigma_map], dim=1)
        else:
            x = x_noisy

        skips: list[torch.Tensor] = []
        for encoder, pool in zip(self.encoders, self.pools):
            x = encoder(x)
            skips.append(x)
            x = pool(x)

        x = self.bottleneck(x)

        for decoder, skip in zip(self.decoders, reversed(skips)):
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            x = decoder(torch.cat([x, skip], dim=1))

        return self.head(x)

    def forward(
        self,
        x_noisy: torch.Tensor,
        noise_level: torch.Tensor | None = None,
        return_noise: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        pred_noise = self.predict_noise(x_noisy, noise_level=noise_level)
        x_denoised = x_noisy - pred_noise
        if return_noise:
            return x_denoised, pred_noise
        return x_denoised

    def count_parameters(self) -> dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {"total": total, "trainable": trainable}


class BandpassFilterBaseline:
    """Zero-phase Butterworth bandpass filter along the vertical time/depth axis."""

    def __init__(
        self,
        lowcut_hz: float = 5.0,
        highcut_hz: float = 60.0,
        sample_rate_hz: float = 250.0,
        order: int = 4,
    ) -> None:
        nyquist = 0.5 * sample_rate_hz
        if not (0.0 < lowcut_hz < highcut_hz < nyquist):
            raise ValueError(
                f"Require 0 < lowcut ({lowcut_hz}) < highcut ({highcut_hz}) < Nyquist ({nyquist})"
            )
        self.lowcut_hz = lowcut_hz
        self.highcut_hz = highcut_hz
        self.sample_rate_hz = sample_rate_hz
        self.order = order
        self._sos = butter(
            order,
            [lowcut_hz / nyquist, highcut_hz / nyquist],
            btype="bandpass",
            output="sos",
        )

    def denoise_array(self, patch: np.ndarray) -> np.ndarray:
        """Filter a 2D seismic patch ``(H, W)`` along axis 0 (time/depth)."""
        arr = np.asarray(patch, dtype=np.float64)
        padlen = min(3 * (self._sos.shape[0] * 2 + 1), arr.shape[0] - 1)
        filtered = sosfiltfilt(self._sos, arr, axis=0, padlen=max(padlen, 0))
        return filtered.astype(np.float32)

    def __call__(self, x_noisy: torch.Tensor | np.ndarray) -> torch.Tensor | np.ndarray:
        if isinstance(x_noisy, np.ndarray):
            if x_noisy.ndim == 2:
                return self.denoise_array(x_noisy)
            return np.stack([self.denoise_array(p) for p in x_noisy], axis=0)

        arr = x_noisy.detach().cpu().numpy()
        out = np.empty_like(arr, dtype=np.float32)
        for b in range(arr.shape[0]):
            for c in range(arr.shape[1]):
                out[b, c] = self.denoise_array(arr[b, c])
        return torch.from_numpy(out).to(device=x_noisy.device, dtype=x_noisy.dtype)


class SVDFilterBaseline:
    """Truncated SVD (eigenimage) filter preserving dominant coherent seismic energy."""

    def __init__(self, rank: int | None = 12, energy_ratio: float | None = None) -> None:
        if rank is None and energy_ratio is None:
            raise ValueError("Provide either `rank` or `energy_ratio` for SVDFilterBaseline.")
        if rank is not None and rank < 1:
            raise ValueError(f"rank must be >= 1, got {rank}")
        if energy_ratio is not None and not (0.0 < energy_ratio <= 1.0):
            raise ValueError(f"energy_ratio must be in (0, 1], got {energy_ratio}")
        self.rank = rank
        self.energy_ratio = energy_ratio

    def denoise_array(self, patch: np.ndarray) -> np.ndarray:
        """Apply truncated SVD to a 2D seismic patch ``(H, W)``."""
        arr = np.asarray(patch, dtype=np.float64)
        u, s, vt = np.linalg.svd(arr, full_matrices=False)
        if self.energy_ratio is not None:
            energy = np.cumsum(s**2) / max(float(np.sum(s**2)), 1e-12)
            k = int(np.searchsorted(energy, self.energy_ratio) + 1)
            k = max(1, min(k, len(s)))
        else:
            k = min(int(self.rank or 1), len(s))
        reconstructed = (u[:, :k] * s[:k]) @ vt[:k, :]
        return reconstructed.astype(np.float32)

    def __call__(self, x_noisy: torch.Tensor | np.ndarray) -> torch.Tensor | np.ndarray:
        if isinstance(x_noisy, np.ndarray):
            if x_noisy.ndim == 2:
                return self.denoise_array(x_noisy)
            return np.stack([self.denoise_array(p) for p in x_noisy], axis=0)

        arr = x_noisy.detach().cpu().numpy()
        out = np.empty_like(arr, dtype=np.float32)
        for b in range(arr.shape[0]):
            for c in range(arr.shape[1]):
                out[b, c] = self.denoise_array(arr[b, c])
        return torch.from_numpy(out).to(device=x_noisy.device, dtype=x_noisy.dtype)


class FKFilterBaseline:
    """2D frequency-wavenumber (f-k) smooth fan filter for dip/noise attenuation."""

    def __init__(
        self,
        dt: float = 0.004,
        dx: float = 12.5,
        min_velocity: float = 1500.0,
        fmax_hz: float = 80.0,
        taper_width: float = 0.15,
    ) -> None:
        self.dt = dt
        self.dx = dx
        self.min_velocity = min_velocity
        self.fmax_hz = fmax_hz
        self.taper_width = taper_width

    def denoise_array(self, patch: np.ndarray) -> np.ndarray:
        """Apply a smooth f-k passband mask to a 2D seismic patch ``(H, W)``."""
        arr = np.asarray(patch, dtype=np.float64)
        nt, nx = arr.shape
        spec = np.fft.fft(np.fft.rfft(arr, axis=0), axis=1)
        freqs = np.fft.rfftfreq(nt, d=self.dt)[:, None]
        wavenums = np.abs(np.fft.fftfreq(nx, d=self.dx))[None, :]

        # Keep energy with apparent velocity |f/k| >= min_velocity and f <= fmax_hz
        k_limit = np.maximum(freqs / self.min_velocity, 1e-9)
        dip_ratio = wavenums / k_limit
        dip_mask = np.clip(1.0 - (dip_ratio - 1.0) / max(self.taper_width, 1e-6), 0.0, 1.0)
        freq_mask = np.clip(
            1.0 - (freqs - self.fmax_hz) / max(self.fmax_hz * self.taper_width, 1e-6),
            0.0,
            1.0,
        )
        mask = dip_mask * freq_mask
        filtered = np.fft.irfft(np.fft.ifft(spec * mask, axis=1), n=nt, axis=0)
        return filtered.astype(np.float32)

    def __call__(self, x_noisy: torch.Tensor | np.ndarray) -> torch.Tensor | np.ndarray:
        if isinstance(x_noisy, np.ndarray):
            if x_noisy.ndim == 2:
                return self.denoise_array(x_noisy)
            return np.stack([self.denoise_array(p) for p in x_noisy], axis=0)

        arr = x_noisy.detach().cpu().numpy()
        out = np.empty_like(arr, dtype=np.float32)
        for b in range(arr.shape[0]):
            for c in range(arr.shape[1]):
                out[b, c] = self.denoise_array(arr[b, c])
        return torch.from_numpy(out).to(device=x_noisy.device, dtype=x_noisy.dtype)
