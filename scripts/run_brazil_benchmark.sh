#!/usr/bin/env bash
# Brazil-Focused Cross-Dataset Benchmark:
#   1. Pre-train SeismicViTDenoiser on synthetic data (configs/pretrain_vit_p8.yaml)
#   2. Evaluate & fine-tune on Brazilian Petrobras/COPPE-UFRJ Real Swell Noise Benchmark
#      (Barros et al., Harvard Dataverse DOI: 10.7910/DVN/EXOCYD) if present
#   3. Evaluate zero-shot (ViT + classical baselines) on Brazilian REATE/ANP Potiguar
#      onshore real field SEG-Y data if present

set -euo pipefail

PYTHON="${PYTHON:-python3}"
SEED="${SEED:-42}"
OUT_ROOT="${OUT_ROOT:-runs/brazil_benchmark}"
PRETRAIN_CFG="${PRETRAIN_CFG:-configs/pretrain_vit_p8.yaml}"
SWELL_DIR="${SWELL_DIR:-data/raw/barros_swell_noise}"
REATE_DIR="${REATE_DIR:-data/raw/reate_potiguar}"

echo "=== Step 1: Synthetic Pre-Training ==="
"${PYTHON}" -m training.pretrain \
    --config "${PRETRAIN_CFG}" \
    --seed "${SEED}" \
    --output-dir "${OUT_ROOT}/01_pretrain_synth"

CKPT="${OUT_ROOT}/01_pretrain_synth/best.pt"

if [[ -d "${SWELL_DIR}" ]] || [[ -f "${SWELL_DIR}" ]]; then
    echo "=== Step 2: Barros et al. (Petrobras/UFRJ) Real Swell Noise — Zero-Shot & Fine-Tune ==="
    "${PYTHON}" -m training.finetune \
        --config configs/finetune_barros_swell_noise.yaml \
        --checkpoint "${CKPT}" \
        --eval-zero-shot-first \
        --freeze-blocks 2 \
        --lr 5e-5 \
        --seed "${SEED}" \
        --output-dir "${OUT_ROOT}/02_barros_swell_transfer"
else
    echo "[Skip] ${SWELL_DIR} not found. Run: python3 scripts/prepare_brazil_datasets.py --dataset barros-swell"
fi

if [[ -d "${REATE_DIR}" ]] && [[ -n "$(ls -A "${REATE_DIR}" 2>/dev/null)" ]]; then
    echo "=== Step 3: REATE / ANP Potiguar Real Field SEG-Y — Zero-Shot Evaluation ==="
    "${PYTHON}" -m evaluation.evaluate \
        --config configs/eval_reate_potiguar.yaml \
        --checkpoint "${CKPT}" \
        --split test \
        --scenario-name "reate_potiguar_vit_zero_shot" \
        --seed "${SEED}" \
        --output-dir "${OUT_ROOT}/03_reate_potiguar_vit"

    for filt in bandpass svd fk; do
        "${PYTHON}" -m evaluation.evaluate \
            --config configs/eval_reate_potiguar.yaml \
            --classical-baseline "${filt}" \
            --split test \
            --scenario-name "reate_potiguar_${filt}" \
            --seed "${SEED}" \
            --output-dir "${OUT_ROOT}/03_reate_potiguar_${filt}"
    done
else
    echo "[Skip] ${REATE_DIR} is empty. Run: python3 scripts/prepare_brazil_datasets.py --dataset reate-guide"
fi

echo "Brazil benchmark pipeline finished. Outputs saved to ${OUT_ROOT}."
