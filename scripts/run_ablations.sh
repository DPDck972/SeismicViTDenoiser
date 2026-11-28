#!/usr/bin/env bash
# Phase 3: Run synthetic pre-training ablations (patch_size in {4, 8, 16}, AdaLN on/off)
# and controlled neural/classical baselines under identical data splits.

set -euo pipefail

PYTHON="${PYTHON:-python3}"
SEED="${SEED:-42}"
OUT_ROOT="${OUT_ROOT:-runs/ablations}"

echo "=== Ablation 1: Patch Size Sweep (4, 8, 16) ==="
for cfg in configs/ablation_vit_p4.yaml configs/pretrain_vit_p8.yaml configs/ablation_vit_p16.yaml; do
    name="$(basename "$cfg" .yaml)"
    echo ">>> Running ${name}"
    "${PYTHON}" -m training.pretrain --config "$cfg" --seed "$SEED" --output-dir "${OUT_ROOT}/${name}"
done

echo "=== Ablation 2: AdaLN Noise Conditioning vs Unconditioned ViT ==="
"${PYTHON}" -m training.pretrain \
    --config configs/ablation_vit_nocond.yaml \
    --seed "$SEED" \
    --output-dir "${OUT_ROOT}/vit_p8_nocond"

echo "=== Neural CNN Baselines (Matched Parameter Budget) ==="
for cfg in configs/baseline_unet.yaml configs/baseline_dncnn.yaml; do
    name="$(basename "$cfg" .yaml)"
    echo ">>> Running ${name}"
    "${PYTHON}" -m training.pretrain --config "$cfg" --seed "$SEED" --output-dir "${OUT_ROOT}/${name}"
done

echo "=== Classical Geophysical Filter Baselines ==="
for filt in bandpass svd fk; do
    echo ">>> Evaluating classical filter: ${filt}"
    "${PYTHON}" -m evaluation.evaluate \
        --config configs/pretrain_vit_p8.yaml \
        --classical-baseline "$filt" \
        --split test \
        --scenario-name "classical_${filt}" \
        --seed "$SEED" \
        --output-dir "${OUT_ROOT}/classical_${filt}"
done

echo "Ablation sweep complete. Outputs saved to ${OUT_ROOT}."
