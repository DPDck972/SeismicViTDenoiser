"""Unit tests for CNN baselines, classical geophysical filters, and loss functions."""

from __future__ import annotations

import unittest

import numpy as np
import torch

from models.baselines import (
    BandpassFilterBaseline,
    DnCNNBaseline,
    FKFilterBaseline,
    SVDFilterBaseline,
    UNetBaseline,
)
from models.losses import SeismicDenoisingLoss


class TestBaselinesAndLosses(unittest.TestCase):
    def test_cnn_baselines_shapes_and_residual(self) -> None:
        x = torch.randn(2, 1, 64, 64)
        sigma = torch.tensor([0.2, 0.5])

        for model in (
            UNetBaseline(in_channels=1, base_channels=16, depth=3, use_noise_channel=True),
            DnCNNBaseline(in_channels=1, channels=32, depth=5, use_noise_channel=True),
        ):
            denoised, pred_noise = model(x, noise_level=sigma, return_noise=True)
            self.assertEqual(denoised.shape, x.shape)
            self.assertEqual(pred_noise.shape, x.shape)
            self.assertTrue(torch.allclose(denoised, x - pred_noise, atol=1e-6))
            self.assertGreater(model.count_parameters()["total"], 0)

    def test_classical_filters_tensor_and_numpy(self) -> None:
        x_np = np.random.default_rng(0).standard_normal((128, 128)).astype(np.float32)
        x_t = torch.from_numpy(x_np)[None, None, ...]

        for filt in (
            BandpassFilterBaseline(lowcut_hz=5.0, highcut_hz=60.0, sample_rate_hz=250.0),
            SVDFilterBaseline(rank=10),
            SVDFilterBaseline(rank=None, energy_ratio=0.9),
            FKFilterBaseline(dt=0.004, dx=12.5, min_velocity=1500.0),
        ):
            out_np = filt(x_np)
            out_t = filt(x_t)
            self.assertEqual(out_np.shape, x_np.shape)
            self.assertEqual(out_t.shape, x_t.shape)
            self.assertTrue(np.isfinite(out_np).all())

    def test_seismic_denoising_loss_components(self) -> None:
        x_clean = torch.randn(2, 1, 64, 64)
        true_noise = 0.2 * torch.randn_like(x_clean)
        x_noisy = x_clean + true_noise
        pred_noise = (true_noise + 0.05 * torch.randn_like(x_clean)).requires_grad_(True)

        criterion = SeismicDenoisingLoss(beta=0.05, spectral_weight=0.1, gradient_weight=0.1)
        loss, comps = criterion(pred_noise, x_noisy, x_clean)
        self.assertGreater(loss.item(), 0.0)
        self.assertGreater(comps["loss_residual"], 0.0)
        self.assertGreater(comps["loss_spectral"], 0.0)
        self.assertGreater(comps["loss_gradient"], 0.0)
        loss.backward()
        self.assertIsNotNone(pred_noise.grad)

        # Perfect noise prediction yields zero total loss
        zero_loss, _ = criterion(true_noise.detach(), x_noisy, x_clean)
        self.assertAlmostEqual(float(zero_loss.item()), 0.0, places=5)


if __name__ == "__main__":
    unittest.main()
