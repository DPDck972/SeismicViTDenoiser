"""Unit tests for Brazilian real-field dataset loaders, configs, and Dataverse helper."""

from __future__ import annotations

import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np

from data.loaders import SwellNoiseBenchmarkDataset, build_dataset_from_config, extract_2d_patches
from utils.config import load_config


def _load_prepare_script():
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "prepare_brazil_datasets.py"
    spec = importlib.util.spec_from_file_location("prepare_brazil_datasets", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestBrazilDatasets(unittest.TestCase):
    def test_extract_patches_nan_sanitization_and_dead_window_filter(self) -> None:
        sec = np.zeros((256, 256), dtype=np.float32)
        rng = np.random.default_rng(0)
        sec[:128, :128] = rng.standard_normal((128, 128)).astype(np.float32)
        sec[0, 0] = np.nan
        sec[1, 1] = np.inf

        patches = extract_2d_patches(sec, window_size=128, stride=128, min_std=1e-4)
        self.assertEqual(len(patches), 1)
        self.assertTrue(np.isfinite(patches[0]).all())

    def test_swell_noise_paired_clean_and_noisy_dirs(self) -> None:
        rng = np.random.default_rng(42)
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            (root / "clean").mkdir()
            (root / "noisy").mkdir()
            for i in range(6):
                clean = rng.standard_normal((128, 128)).astype(np.float32)
                noisy = clean + 0.3 * rng.standard_normal((128, 128)).astype(np.float32)
                np.save(root / "clean" / f"shot_{i:02d}.npy", clean)
                np.save(root / "noisy" / f"shot_{i:02d}.npy", noisy)

            ds_train = SwellNoiseBenchmarkDataset(root=root, split="train", window_size=128, seed=42)
            ds_val = SwellNoiseBenchmarkDataset(root=root, split="val", window_size=128, seed=42)
            ds_test = SwellNoiseBenchmarkDataset(root=root, split="test", window_size=128, seed=42)

            self.assertTrue(set(ds_train.group_ids).isdisjoint(ds_val.group_ids))
            self.assertTrue(set(ds_train.group_ids).isdisjoint(ds_test.group_ids))
            self.assertTrue(set(ds_val.group_ids).isdisjoint(ds_test.group_ids))

            sample = ds_test[0]
            self.assertEqual(tuple(sample["noisy"].shape), (1, 128, 128))
            self.assertEqual(tuple(sample["clean"].shape), (1, 128, 128))
            self.assertTrue(sample["has_clean"])

    def test_swell_noise_clean_plus_real_noise_bank_dir_and_factory(self) -> None:
        rng = np.random.default_rng(7)
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            (root / "clean").mkdir()
            (root / "noise").mkdir()
            for i in range(5):
                np.save(root / "clean" / f"marm_{i:02d}.npy", rng.standard_normal((128, 128)).astype(np.float32))
            for j in range(3):
                np.save(root / "noise" / f"swell_{j:02d}.npy", rng.standard_normal((128, 128)).astype(np.float32))

            ds = build_dataset_from_config(
                {
                    "source": "swell_noise",
                    "path": str(root),
                    "window_size": 128,
                    "noise": {"snr_range_db": [0.0, 6.0]},
                },
                split="test",
                seed=42,
            )
            self.assertIsInstance(ds, SwellNoiseBenchmarkDataset)
            self.assertGreater(len(ds), 0)
            sample = ds[0]
            self.assertEqual(tuple(sample["noisy"].shape), (1, 128, 128))
            self.assertGreater(float(sample["noise_level"].item()), 0.0)

    def test_brazil_yaml_configs_load_cleanly(self) -> None:
        for cfg_name in (
            "configs/eval_reate_potiguar.yaml",
            "configs/eval_barros_swell_noise.yaml",
            "configs/finetune_barros_swell_noise.yaml",
        ):
            cfg = load_config(cfg_name)
            self.assertIn("data", cfg)
            self.assertIn("source", cfg["data"])

    def test_prepare_brazil_datasets_dataverse_parser(self) -> None:
        mod = _load_prepare_script()
        url = mod.build_dataverse_metadata_url()
        self.assertIn("10.7910", url)
        self.assertIn("DVN", url)

        fake_payload = {
            "data": {
                "latestVersion": {
                    "files": [
                        {
                            "directoryLabel": "clean",
                            "dataFile": {"id": 12345, "filename": "marmousi.npy", "filesize": 1024},
                        }
                    ]
                }
            }
        }
        parsed = mod.parse_dataverse_files(fake_payload)
        self.assertEqual(len(parsed), 1)
        self.assertEqual(parsed[0]["filename"], "marmousi.npy")
        self.assertTrue(parsed[0]["download_url"].endswith("/access/datafile/12345"))


if __name__ == "__main__":
    unittest.main()
