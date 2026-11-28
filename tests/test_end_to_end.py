"""End-to-end integration test covering pre-training, CSV logging, plotting, and fine-tuning."""

from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path

import torch

from data.loaders import build_dataloaders
from evaluation.evaluate import evaluate_model_on_loader
from models.baselines import SVDFilterBaseline
from models.losses import SeismicDenoisingLoss
from models.vit_denoiser import SeismicViTDenoiser, build_model_from_config
from training.engine import fit_denoiser
from utils.config import load_config
from utils.reproducibility import set_seed


class TestEndToEndPipeline(unittest.TestCase):
    def test_pretrain_evaluate_and_transfer_smoke(self) -> None:
        cfg = load_config("configs/quick_smoke.yaml")
        set_seed(42)
        device = torch.device("cpu")

        loaders = build_dataloaders(cfg["data"], batch_size=2, num_workers=0, seed=42)
        model = build_model_from_config(cfg["model"])
        self.assertIsInstance(model, SeismicViTDenoiser)

        criterion = SeismicDenoisingLoss(beta=0.05, spectral_weight=0.05, gradient_weight=0.05)
        optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4)

        with tempfile.TemporaryDirectory() as tmpdir:
            out_dir = Path(tmpdir)
            train_res = fit_denoiser(
                model=model,
                train_loader=loaders["train"],
                val_loader=loaders["val"],
                criterion=criterion,
                optimizer=optimizer,
                scheduler=None,
                device=device,
                epochs=2,
                output_dir=out_dir / "pretrain",
                model_config=cfg["model"],
            )
            self.assertTrue(Path(train_res["best_checkpoint"]).exists())
            train_csv = out_dir / "pretrain" / "train_log.csv"
            self.assertTrue(train_csv.exists())
            with train_csv.open("r", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 2)

            # Evaluate trained ViT and generate CSVs + standalone diagnostic plots
            eval_dir = out_dir / "eval_vit"
            summary = evaluate_model_on_loader(
                model_or_filter=model,
                loader=loaders["test"],
                device=device,
                output_dir=eval_dir,
                scenario_name="in_dist_test",
                save_plots=True,
            )
            self.assertIn("median_snr_db", summary)
            self.assertIn("median_psnr_db", summary)
            self.assertIn("median_ssim", summary)
            self.assertTrue((eval_dir / "per_window_metrics.csv").exists())
            self.assertTrue((eval_dir / "summary_metrics.csv").exists())
            self.assertTrue((eval_dir / "fft_spectrum.csv").exists())
            fig_dir = eval_dir / "figures"
            self.assertTrue((fig_dir / "in_dist_test_median_noisy_input.png").exists())
            self.assertTrue((fig_dir / "in_dist_test_median_denoised_output.png").exists())
            self.assertTrue((fig_dir / "in_dist_test_median_residual_section.png").exists())
            self.assertTrue((fig_dir / "in_dist_test_median_fft_spectrum.png").exists())

            # Evaluate classical SVD baseline under identical test split
            svd_summary = evaluate_model_on_loader(
                model_or_filter=SVDFilterBaseline(rank=8),
                loader=loaders["test"],
                device=device,
                output_dir=out_dir / "eval_svd",
                scenario_name="svd_test",
                save_plots=False,
            )
            self.assertIn("median_snr_db", svd_summary)

            # Fine-tune with early block freezing on target domain
            target_data_cfg = dict(cfg["data"])
            target_data_cfg["domain"] = "field_like"
            target_loaders = build_dataloaders(target_data_cfg, batch_size=2, num_workers=0, seed=42)
            model.freeze_early_blocks(num_blocks=1)
            ft_opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=5e-5)
            ft_res = fit_denoiser(
                model=model,
                train_loader=target_loaders["train"],
                val_loader=target_loaders["val"],
                criterion=criterion,
                optimizer=ft_opt,
                scheduler=None,
                device=device,
                epochs=1,
                output_dir=out_dir / "finetune",
                model_config=cfg["model"],
            )
            self.assertTrue(Path(ft_res["best_checkpoint"]).exists())


if __name__ == "__main__":
    unittest.main()
