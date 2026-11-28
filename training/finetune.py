"""Phase 4 CLI script: Transfer learning / fine-tuning on target or field seismic domains.

Supports:
- Loading a synthetic pre-trained checkpoint.
- Measuring zero-shot performance on the target domain before adaptation (`--eval-zero-shot-first`).
- Low learning rate fine-tuning with optional freezing of early Transformer blocks
  (`--freeze-blocks N`, `--freeze-patch-embed`).
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import torch

from data.loaders import build_dataloaders
from evaluation.evaluate import evaluate_model_on_loader
from models.losses import SeismicDenoisingLoss
from models.vit_denoiser import SeismicViTDenoiser, build_model_from_config
from training.engine import fit_denoiser
from utils.config import load_config, save_config
from utils.reproducibility import set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune a pre-trained seismic denoiser on a target domain.")
    parser.add_argument("--config", type=str, required=True, help="Path to target-domain YAML config.")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to pre-trained checkpoint (.pt).")
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None, help="Low fine-tuning learning rate (e.g. 5e-5).")
    parser.add_argument("--freeze-blocks", type=int, default=None, help="Number of early ViT blocks to freeze.")
    parser.add_argument("--freeze-patch-embed", action="store_true", help="Freeze patch embedding and pos_embed.")
    parser.add_argument(
        "--eval-zero-shot-first",
        action="store_true",
        help="Evaluate zero-shot generalization on target test split prior to fine-tuning.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    overrides: dict[str, Any] = {"training": {}, "transfer": {}}
    if args.seed is not None:
        overrides["seed"] = args.seed
    if args.epochs is not None:
        overrides["training"]["epochs"] = args.epochs
    if args.batch_size is not None:
        overrides["training"]["batch_size"] = args.batch_size
    if args.lr is not None:
        overrides["training"]["lr"] = args.lr
    if args.freeze_blocks is not None:
        overrides["transfer"]["freeze_blocks"] = args.freeze_blocks
    if args.freeze_patch_embed:
        overrides["transfer"]["freeze_patch_embed"] = True

    cfg = load_config(args.config, overrides=overrides)
    seed = int(cfg.get("seed", 42))
    set_seed(seed)

    output_dir = Path(args.output_dir or cfg.get("output_dir", "runs/finetune"))
    output_dir.mkdir(parents=True, exist_ok=True)
    save_config(cfg, output_dir / "resolved_config.yaml")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model_cfg = ckpt.get("model_config", cfg.get("model"))
    if model_cfg is None:
        raise ValueError("Model configuration not found in checkpoint or YAML config.")

    model = build_model_from_config(model_cfg)
    model.load_state_dict(ckpt["model_state_dict"])

    train_cfg = cfg.get("training", {})
    transfer_cfg = cfg.get("transfer", {})
    loss_cfg = cfg.get("loss", {})
    dt = float(cfg.get("data", {}).get("dt", 0.004))

    loaders = build_dataloaders(
        cfg["data"],
        batch_size=int(train_cfg.get("batch_size", 16)),
        num_workers=int(train_cfg.get("num_workers", 0)),
        seed=seed,
        splits=("train", "val", "test"),
    )

    if args.eval_zero_shot_first or bool(transfer_cfg.get("eval_zero_shot_first", False)):
        zs_summary = evaluate_model_on_loader(
            model_or_filter=model,
            loader=loaders["test"],
            device=device,
            output_dir=output_dir / "zero_shot_eval",
            dt=dt,
            scenario_name="zero_shot",
            save_plots=True,
        )
        print("Zero-shot target summary:", zs_summary)

    freeze_blocks = int(transfer_cfg.get("freeze_blocks", 0))
    freeze_patch_embed = bool(transfer_cfg.get("freeze_patch_embed", False))
    if isinstance(model, SeismicViTDenoiser) and (freeze_blocks > 0 or freeze_patch_embed):
        model.freeze_early_blocks(num_blocks=freeze_blocks, freeze_patch_embed=freeze_patch_embed)
        print(
            f"Froze {freeze_blocks} early Transformer blocks "
            f"(freeze_patch_embed={freeze_patch_embed}) | params={model.count_parameters()}"
        )

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    if not trainable_params:
        raise RuntimeError("No trainable parameters remain after freezing configuration.")

    criterion = SeismicDenoisingLoss(
        beta=float(loss_cfg.get("beta", 0.05)),
        spectral_weight=float(loss_cfg.get("spectral_weight", 0.0)),
        gradient_weight=float(loss_cfg.get("gradient_weight", 0.0)),
    )
    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=float(train_cfg.get("lr", 5e-5)),
        weight_decay=float(train_cfg.get("weight_decay", 1e-4)),
    )
    epochs = int(train_cfg.get("epochs", 15))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max(epochs, 1),
        eta_min=float(train_cfg.get("min_lr", 1e-6)),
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
        model_config=model_cfg,
        grad_clip=float(train_cfg.get("grad_clip", 1.0)),
        use_amp=bool(train_cfg.get("use_amp", False)),
    )

    best_ckpt = torch.load(result["best_checkpoint"], map_location=device, weights_only=False)
    model.load_state_dict(best_ckpt["model_state_dict"])
    ft_summary = evaluate_model_on_loader(
        model_or_filter=model,
        loader=loaders["test"],
        device=device,
        output_dir=output_dir / "finetuned_eval",
        dt=dt,
        scenario_name="finetuned",
        save_plots=True,
    )
    print("Fine-tuned target summary:", ft_summary)


if __name__ == "__main__":
    main()
