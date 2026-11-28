"""Unit tests for data splitting (no leakage), normalization, metrics, and standalone figures."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from data.loaders import ProceduralSeismicDataset, extract_2d_patches, split_groups_no_leakage
from data.noise import SeismicNoiseAugmentor
from data.normalization import estimate_noise_sigma, normalize_pair, normalize_patch
from evaluation.metrics import (
    aggregate_metrics,
    compute_average_fft_spectrum,
    compute_psnr,
    compute_signal_leakage_corr,
    compute_snr,
    compute_ssim,
    evaluate_patch,
)
from evaluation.visualize import save_diagnostic_figures


class TestDataAndMetrics(unittest.TestCase):
    def test_strict_no_leakage_group_split(self) -> None:
        groups = [f"inline_{i:03d}" for i in range(20)]
        splits = split_groups_no_leakage(groups, train_ratio=0.7, val_ratio=0.15, seed=42)
        train_set, val_set, test_set = set(splits["train"]), set(splits["val"]), set(splits["test"])
        self.assertTrue(train_set.isdisjoint(val_set))
        self.assertTrue(train_set.isdisjoint(test_set))
        self.assertTrue(val_set.isdisjoint(test_set))
        self.assertEqual(len(train_set | val_set | test_set), len(groups))

    def test_procedural_dataset_disjoint_splits(self) -> None:
        ds_train = ProceduralSeismicDataset(split="train", num_sections=10, section_size=(128, 128), window_size=128)
        ds_val = ProceduralSeismicDataset(split="val", num_sections=10, section_size=(128, 128), window_size=128)
        ds_test = ProceduralSeismicDataset(split="test", num_sections=10, section_size=(128, 128), window_size=128)

        self.assertTrue(set(ds_train.group_ids).isdisjoint(ds_val.group_ids))
        self.assertTrue(set(ds_train.group_ids).isdisjoint(ds_test.group_ids))
        self.assertTrue(set(ds_val.group_ids).isdisjoint(ds_test.group_ids))

        sample = ds_test[0]
        self.assertEqual(tuple(sample["noisy"].shape), (1, 128, 128))
        self.assertEqual(tuple(sample["clean"].shape), (1, 128, 128))
        self.assertTrue(sample["has_clean"])

    def test_per_patch_normalization_and_noise_estimation(self) -> None:
        rng = np.random.default_rng(7)
        clean = rng.standard_normal((128, 128)).astype(np.float32) * 50.0 + 3.0
        noise = rng.standard_normal((128, 128)).astype(np.float32) * 10.0
        noisy = clean + noise

        noisy_n, clean_n, _, scale = normalize_pair(noisy, clean, method="std")
        self.assertAlmostEqual(float(np.std(noisy_n)), 1.0, places=4)
        self.assertTrue(np.allclose(noisy_n - clean_n, noise / scale, atol=1e-4))

        patch_max, _, _ = normalize_patch(noisy, method="max_abs")
        self.assertAlmostEqual(float(np.max(np.abs(patch_max))), 1.0, places=4)

        est_sigma = estimate_noise_sigma(noise)
        self.assertGreater(est_sigma, 7.0)
        self.assertLess(est_sigma, 13.0)

    def test_extract_patches_and_augmentor(self) -> None:
        sec = np.ones((100, 100), dtype=np.float32)
        patches = extract_2d_patches(sec, window_size=128, stride=128)
        self.assertEqual(len(patches), 1)
        self.assertEqual(patches[0].shape, (128, 128))

        aug = SeismicNoiseAugmentor(snr_range_db=(0.0, 6.0), noise_types=["gaussian", "non_iid", "colored", "mixed"])
        rng = np.random.default_rng(1)
        clean = np.sin(np.linspace(0, 12 * np.pi, 128))[:, None] * np.ones((1, 128), dtype=np.float32)
        noisy, sigma, snr_db = aug(clean, rng)
        self.assertEqual(noisy.shape, clean.shape)
        self.assertGreater(sigma, 0.0)
        self.assertGreaterEqual(snr_db, 0.0)

    def test_metrics_median_aggregation_and_standalone_plots(self) -> None:
        rng = np.random.default_rng(99)
        clean = np.sin(np.linspace(0, 10 * np.pi, 128))[:, None] * np.ones((1, 128), dtype=np.float32)
        noisy = clean + 0.4 * rng.standard_normal(clean.shape).astype(np.float32)
        denoised = clean + 0.1 * rng.standard_normal(clean.shape).astype(np.float32)

        self.assertGreater(compute_snr(clean, denoised), compute_snr(clean, noisy))
        self.assertGreater(compute_psnr(clean, denoised), compute_psnr(clean, noisy))
        self.assertGreater(compute_ssim(clean, denoised), compute_ssim(clean, noisy))
        self.assertLess(compute_signal_leakage_corr(clean, noisy - denoised), 0.3)

        rows = [
            evaluate_patch(noisy, denoised, clean=clean),
            evaluate_patch(noisy, denoised, clean=clean),
            {"snr_db": 1000.0, "psnr_db": 1000.0, "ssim": 1.0},  # deliberate outlier
        ]
        summary = aggregate_metrics(rows)
        # Median must remain robust against the extreme outlier
        self.assertLess(summary["median_snr_db"], 50.0)
        self.assertGreater(summary["mean_snr_db"], 200.0)

        freqs, noisy_fft = compute_average_fft_spectrum([noisy], dt=0.004)
        _, denoised_fft = compute_average_fft_spectrum([denoised], dt=0.004)
        _, clean_fft = compute_average_fft_spectrum([clean], dt=0.004)
        self.assertEqual(freqs.shape, noisy_fft.shape)

        with tempfile.TemporaryDirectory() as tmpdir:
            paths = save_diagnostic_figures(
                output_dir=tmpdir,
                noisy=noisy,
                denoised=denoised,
                freqs_hz=freqs,
                noisy_fft=noisy_fft,
                denoised_fft=denoised_fft,
                clean=clean,
                clean_fft=clean_fft,
                prefix="unit_test",
            )
            for key in ("noisy_input", "denoised_output", "residual_section", "fft_spectrum", "clean_reference"):
                self.assertIn(key, paths)
                self.assertTrue(Path(paths[key]).exists())
                self.assertGreater(Path(paths[key]).stat().st_size, 0)


if __name__ == "__main__":
    unittest.main()
