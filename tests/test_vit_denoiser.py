"""Unit tests for SeismicViTDenoiser, SinusoidalNoiseEmbedding, and ConditionedTransformerBlock."""

from __future__ import annotations

import unittest

import torch

from models.vit_denoiser import (
    ConditionedTransformerBlock,
    SeismicViTDenoiser,
    SinusoidalNoiseEmbedding,
)
from utils.reproducibility import set_seed


class TestSeismicViTDenoiser(unittest.TestCase):
    def test_patch_sizes_and_shapes(self) -> None:
        """Verify output and predicted noise shapes across patch_size in {4, 8, 16}."""
        x = torch.randn(2, 1, 128, 128)
        sigma = torch.tensor([0.15, 0.45])

        for patch_size in (4, 8, 16):
            with self.subTest(patch_size=patch_size):
                model = SeismicViTDenoiser(
                    img_size=128,
                    patch_size=patch_size,
                    embed_dim=64,
                    depth=2,
                    num_heads=4,
                    use_conditioning=True,
                )
                denoised, pred_noise = model(x, noise_level=sigma, return_noise=True)
                self.assertEqual(denoised.shape, x.shape)
                self.assertEqual(pred_noise.shape, x.shape)
                # Global residual invariant: x_denoised == x_noisy - pred_noise
                self.assertTrue(torch.allclose(denoised, x - pred_noise, atol=1e-6))

    def test_rectangular_patch_and_interpolated_resolution(self) -> None:
        """Verify non-square patch_size and bicubic pos-embed interpolation for new input size."""
        model = SeismicViTDenoiser(
            img_size=(128, 128),
            patch_size=(8, 4),
            embed_dim=64,
            depth=2,
            num_heads=4,
            use_conditioning=True,
        )
        x_alt = torch.randn(2, 1, 64, 96)
        out = model(x_alt, noise_level=torch.tensor([[0.2], [0.5]]))
        self.assertEqual(out.shape, x_alt.shape)

    def test_unconditioned_ablation_and_auto_sigma_fallback(self) -> None:
        """Verify Ablation 2 (unconditioned ViT) and automatic MAD sigma estimation."""
        x = torch.randn(2, 1, 64, 64)

        model_nocond = SeismicViTDenoiser(
            img_size=64,
            patch_size=8,
            embed_dim=48,
            depth=2,
            num_heads=4,
            use_conditioning=False,
        )
        self.assertIsNone(model_nocond.noise_embed)
        out_nocond = model_nocond(x)
        self.assertEqual(out_nocond.shape, x.shape)

        model_cond = SeismicViTDenoiser(
            img_size=64,
            patch_size=8,
            embed_dim=48,
            depth=2,
            num_heads=4,
            use_conditioning=True,
        )
        out_auto = model_cond(x, noise_level=None)
        self.assertEqual(out_auto.shape, x.shape)

    def test_adaln_zero_initialization(self) -> None:
        """Verify AdaLN modulation projections start strictly at zero for stable training."""
        block = ConditionedTransformerBlock(embed_dim=64, num_heads=4, cond_dim=64, use_conditioning=True)
        linear = block.adaln_modulation[1]
        self.assertTrue(torch.all(linear.weight == 0))
        self.assertTrue(torch.all(linear.bias == 0))

        # At initialization, different conditioning vectors yield identical block outputs
        tokens = torch.randn(2, 16, 64)
        cond_a = torch.randn(2, 64)
        cond_b = torch.randn(2, 64) * 10.0
        self.assertTrue(torch.allclose(block(tokens, cond_a), block(tokens, cond_b), atol=1e-6))

    def test_sinusoidal_noise_embedding_log1p_and_shape(self) -> None:
        emb = SinusoidalNoiseEmbedding(cond_dim=64, freq_dim=32)
        out1 = emb(torch.tensor([0.0, 0.25, 2.0]))
        out2 = emb(torch.tensor([[0.0], [0.25], [2.0]]))
        self.assertEqual(out1.shape, (3, 64))
        self.assertTrue(torch.allclose(out1, out2, atol=1e-6))

    def test_freeze_early_blocks_and_gradient_flow(self) -> None:
        model = SeismicViTDenoiser(img_size=64, patch_size=8, embed_dim=48, depth=4, num_heads=4)
        total_before = model.count_parameters()["trainable"]
        model.freeze_early_blocks(num_blocks=2, freeze_patch_embed=True)
        trainable_after = model.count_parameters()["trainable"]
        self.assertLess(trainable_after, total_before)
        self.assertFalse(model.pos_embed.requires_grad)
        self.assertTrue(all(not p.requires_grad for p in model.blocks[0].parameters()))
        self.assertTrue(all(not p.requires_grad for p in model.blocks[1].parameters()))
        self.assertTrue(all(p.requires_grad for p in model.blocks[2].parameters()))

        x = torch.randn(2, 1, 64, 64)
        loss = model(x, noise_level=torch.tensor([0.1, 0.3])).pow(2).mean()
        loss.backward()
        self.assertIsNone(model.patch_embed.weight.grad)
        self.assertIsNotNone(model.head.weight.grad)

    def test_deterministic_forward_with_seed(self) -> None:
        set_seed(123)
        m1 = SeismicViTDenoiser(img_size=64, patch_size=8, embed_dim=48, depth=2, num_heads=4)
        x1 = torch.randn(2, 1, 64, 64)
        y1 = m1(x1, noise_level=torch.tensor([0.2, 0.4]))

        set_seed(123)
        m2 = SeismicViTDenoiser(img_size=64, patch_size=8, embed_dim=48, depth=2, num_heads=4)
        x2 = torch.randn(2, 1, 64, 64)
        y2 = m2(x2, noise_level=torch.tensor([0.2, 0.4]))

        self.assertTrue(torch.allclose(y1, y2, atol=1e-6))


if __name__ == "__main__":
    unittest.main()
