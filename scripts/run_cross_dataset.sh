#!/usr/bin/env bash
# Phase 4: Evaluate the four cross-dataset generalization scenarios:
#   1. In-Distribution (Synthetic A -> Synthetic A holdout)
#   2. Cross-Synthetic (Synthetic A -> Synthetic B zero-shot)
#   3. Synthetic -> Field (Zero-Shot)
#   4. Synthetic -> Field (Fine-Tuning with low LR & early block freezing)

set -euo pipefail

PYTHON="${PYTHON:-python3}"
SEED="${SEED:-42}"
OUT_ROOT="${OUT_ROOT:-runs/cross_dataset}"
PRETRAIN_CFG="${PRETRAIN_CFG:-configs/pretrain_vit_p8.yaml}"
CROSS_SYNTH_CFG="${CROSS_SYNTH_CFG:-configs/cross_synthetic_b.yaml}"
FIELD_CFG="${FIELD_CFG:-configs/finetune_field.yaml}"

echo "=== Scenario 1: In-Distribution Synthetic Pre-Training & Holdout Test ==="
"${PYTHON}" -m training.pretrain \
    --config "${PRETRAIN_CFG}" \
    --seed "${SEED}" \
    --output-dir "${OUT_ROOT}/01_in_distribution"

CKPT="${OUT_ROOT}/01_in_distribution/best.pt"

echo "=== Scenario 2: Cross-Synthetic Zero-Shot Evaluation ==="
"${PYTHON}" -m evaluation.evaluate \
    --config "${CROSS_SYNTH_CFG}" \
    --checkpoint "${CKPT}" \
    --split test \
    --scenario-name "cross_synthetic_zero_shot" \
    --seed "${SEED}" \
    --output-dir "${OUT_ROOT}/02_cross_synthetic"

echo "=== Scenarios 3 & 4: Synthetic -> Target/Field (Zero-Shot + Fine-Tuning) ==="
"${PYTHON}" -m training.finetune \
    --config "${FIELD_CFG}" \
    --checkpoint "${CKPT}" \
    --eval-zero-shot-first \
    --freeze-blocks 2 \
    --lr 5e-5 \
    --seed "${SEED}" \
    --output-dir "${OUT_ROOT}/03_04_transfer_field"

echo "Cross-dataset benchmark complete. Results saved under ${OUT_ROOT}."
