"""Loss functions for residual 2D seismic denoising.

Primary objective: SmoothL1Loss between predicted noise residual (`pred_noise`)
and true noise residual (`x_noisy - x_clean`), with optional auxiliary
spectral (FFT amplitude) and spatial gradient consistency terms.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class SeismicDenoisingLoss(nn.Module):
    """Residual SmoothL1 loss with optional spectral and spatial gradient consistency.

    Args:
        beta: SmoothL1 transition threshold (Huber delta).
        spectral_weight: Weight of the log-amplitude FFT spectrum consistency term.
        gradient_weight: Weight of the vertical/lateral finite-difference gradient term.
        eps: Numerical stability epsilon for log-spectrum magnitude.
    """

    def __init__(
        self,
        beta: float = 0.05,
        spectral_weight: float = 0.0,
        gradient_weight: float = 0.0,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.beta = beta
        self.spectral_weight = spectral_weight
        self.gradient_weight = gradient_weight
        self.eps = eps
        self.residual_loss_fn = nn.SmoothL1Loss(beta=beta)

    def _spectral_loss(self, x_denoised: torch.Tensor, x_clean: torch.Tensor) -> torch.Tensor:
        # Compare 1D vertical (time-axis) log amplitude spectra averaged over traces
        fft_pred = torch.fft.rfft(x_denoised.float(), dim=-2)
        fft_clean = torch.fft.rfft(x_clean.float(), dim=-2)
        mag_pred = torch.log1p(torch.abs(fft_pred) + self.eps)
        mag_clean = torch.log1p(torch.abs(fft_clean) + self.eps)
        return F.l1_loss(mag_pred, mag_clean)

    @staticmethod
    def _gradient_loss(x_denoised: torch.Tensor, x_clean: torch.Tensor) -> torch.Tensor:
        # Vertical (time/depth) and horizontal (lateral trace) finite differences
        dy_pred = x_denoised[:, :, 1:, :] - x_denoised[:, :, :-1, :]
        dy_clean = x_clean[:, :, 1:, :] - x_clean[:, :, :-1, :]
        dx_pred = x_denoised[:, :, :, 1:] - x_denoised[:, :, :, :-1]
        dx_clean = x_clean[:, :, :, 1:] - x_clean[:, :, :, :-1]
        return 0.5 * (F.l1_loss(dy_pred, dy_clean) + F.l1_loss(dx_pred, dx_clean))

    def forward(
        self,
        pred_noise: torch.Tensor,
        x_noisy: torch.Tensor,
        x_clean: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Compute total loss and scalar component diagnostics."""
        target_noise = x_noisy - x_clean
        loss_residual = self.residual_loss_fn(pred_noise, target_noise)
        total_loss = loss_residual

        x_denoised = x_noisy - pred_noise
        components: dict[str, float] = {"loss_residual": float(loss_residual.detach().item())}

        if self.spectral_weight > 0.0:
            loss_spec = self._spectral_loss(x_denoised, x_clean)
            total_loss = total_loss + self.spectral_weight * loss_spec
            components["loss_spectral"] = float(loss_spec.detach().item())
        else:
            components["loss_spectral"] = 0.0

        if self.gradient_weight > 0.0:
            loss_grad = self._gradient_loss(x_denoised, x_clean)
            total_loss = total_loss + self.gradient_weight * loss_grad
            components["loss_gradient"] = float(loss_grad.detach().item())
        else:
            components["loss_gradient"] = 0.0

        components["loss_total"] = float(total_loss.detach().item())
        return total_loss, components
