"""Phase 3 CLI script: Synthetic pre-training and ablation studies for SeismicViTDenoiser."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import torch

from data.loaders import build_dataloaders
from evaluation.evaluate import evaluate_model_on_loader
from models.losses import SeismicDenoisingLoss
from models.vit_denoiser import build_model_from_config
from training.engine import fit_denoiser
from utils.config import load_config, save_config
from utils.reproducibility import set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Pre-train SeismicViTDenoiser or CNN baseline on synthetic data.")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML experiment config.")
    parser.add_argument("--output-dir", type=str, default=None, help="Directory for checkpoints, logs, and plots.")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--patch-size", type=int, default=None, help="Override ViT patch_size (e.g. 4, 8, 16).")
    parser.add_argument(
        "--no-conditioning",
        action="store_true",
        help="Disable AdaLN noise-level conditioning (Ablation 2).",
    )
    parser.add_argument("--spectral-weight", type=float, default=None)
    parser.add_argument("--gradient-weight", type=float, default=None)
    parser.add_argument("--skip-test-eval", action="store_true", help="Skip final test-set evaluation and plotting.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    overrides: dict[str, Any] = {"model": {}, "training": {}, "loss": {}}
    if args.seed is not None:
        overrides["seed"] = args.seed
    if args.epochs is not None:
        overrides["training"]["epochs"] = args.epochs
    if args.batch_size is not None:
        overrides["training"]["batch_size"] = args.batch_size
    if args.lr is not None:
        overrides["training"]["lr"] = args.lr
    if args.patch_size is not None:
        overrides["model"]["patch_size"] = args.patch_size
    if args.no_conditioning:
        overrides["model"]["use_conditioning"] = False
    if args.spectral_weight is not None:
        overrides["loss"]["spectral_weight"] = args.spectral_weight
    if args.gradient_weight is not None:
        overrides["loss"]["gradient_weight"] = args.gradient_weight

    cfg = load_config(args.config, overrides=overrides)
    seed = int(cfg.get("seed", 42))
    set_seed(seed)

    output_dir = Path(args.output_dir or cfg.get("output_dir", "runs/pretrain"))
    output_dir.mkdir(parents=True, exist_ok=True)
    save_config(cfg, output_dir / "resolved_config.yaml")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_cfg = cfg.get("training", {})
    loss_cfg = cfg.get("loss", {})

    loaders = build_dataloaders(
        cfg["data"],
        batch_size=int(train_cfg.get("batch_size", 16)),
        num_workers=int(train_cfg.get("num_workers", 0)),
        seed=seed,
        splits=("train", "val", "test"),
    )

    model = build_model_from_config(cfg["model"])
    params = model.count_parameters() if hasattr(model, "count_parameters") else {}
    print(f"Initialized {cfg['model'].get('architecture', 'vit')} on {device} | params={params}")

    criterion = SeismicDenoisingLoss(
        beta=float(loss_cfg.get("beta", 0.05)),
        spectral_weight=float(loss_cfg.get("spectral_weight", 0.0)),
        gradient_weight=float(loss_cfg.get("gradient_weight", 0.0)),
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(train_cfg.get("lr", 3e-4)),
        weight_decay=float(train_cfg.get("weight_decay", 1e-4)),
    )
    epochs = int(train_cfg.get("epochs", 30))
    warmup_epochs = int(train_cfg.get("warmup_epochs", 0))
    min_lr = float(train_cfg.get("min_lr", 1e-6))
    if warmup_epochs > 0 and epochs > warmup_epochs:
        warmup = torch.optim.lr_scheduler.LinearLR(
            optimizer,
            start_factor=float(train_cfg.get("warmup_start_factor", 0.05)),
            end_factor=1.0,
            total_iters=warmup_epochs,
        )
        cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=max(epochs - warmup_epochs, 1),
            eta_min=min_lr,
        )
        scheduler: torch.optim.lr_scheduler.LRScheduler = torch.optim.lr_scheduler.SequentialLR(
            optimizer,
            schedulers=[warmup, cosine],
            milestones=[warmup_epochs],
        )
    else:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=max(epochs, 1),
            eta_min=min_lr,
        )

    result = fit_denoiser(
        model=model,
        train_loader=loaders["train"],
        val_loader=loaders["val"],
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
        epochs=epochs,
        output_dir=output_dir,
        model_config=cfg["model"],
        grad_clip=float(train_cfg.get("grad_clip", 1.0)),
        use_amp=bool(train_cfg.get("use_amp", False)),
    )

    if not args.skip_test_eval:
        best_ckpt = torch.load(result["best_checkpoint"], map_location=device, weights_only=False)
        model.load_state_dict(best_ckpt["model_state_dict"])
        summary = evaluate_model_on_loader(
            model_or_filter=model,
            loader=loaders["test"],
            device=device,
            output_dir=output_dir / "test_eval",
            dt=float(cfg.get("data", {}).get("dt", 0.004)),
            scenario_name=str(cfg.get("experiment_name", "in_distribution")),
            save_plots=True,
        )
        print("Test-set summary (median across windows):", summary)


if __name__ == "__main__":
    main()
