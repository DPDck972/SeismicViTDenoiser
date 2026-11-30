#!/usr/bin/env bash
#SBATCH --job-name=seismic-vit-brazil
#SBATCH --partition=gpu-4-a100
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --time=04:00:00

set -euo pipefail

cd /scratch/global/rdmsouza/SeismicViTDenoiser
mkdir -p logs

export PYTHONPATH="/scratch/global/rdmsouza/pypkgs:."
export PYTHONUNBUFFERED=1
PYTHON="/opt/npad/shared/conda/gpu/bin/python"
OUT_ROOT="runs/barros_and_reate_vit_p8"

echo "============================================================"
echo "Job ID: ${SLURM_JOB_ID:-local} | Host: $(hostname) | Start: $(date)"
nvidia-smi || true
echo "============================================================"

echo "=== [1/4] Training SeismicViTDenoiser (p=8, AdaLN) on Barros et al. Swell Noise ==="
"${PYTHON}" -m training.pretrain \
    --config configs/train_barros_swell_vit_p8.yaml \
    --seed 42 \
    --output-dir "${OUT_ROOT}/01_vit_barros_swell"

CKPT="${OUT_ROOT}/01_vit_barros_swell/best.pt"

echo "=== [2/4] Classical Baselines on Barros Swell Noise Test Split ==="
for filt in bandpass svd fk; do
    "${PYTHON}" -m evaluation.evaluate \
        --config configs/train_barros_swell_vit_p8.yaml \
        --classical-baseline "${filt}" \
        --split test \
        --scenario-name "barros_swell_${filt}" \
        --seed 42 \
        --output-dir "${OUT_ROOT}/02_barros_baseline_${filt}"
done

echo "=== [3/4] Zero-Shot Evaluation on REATE / ANP Bacia Potiguar (Real Field 2D SEG-Y) ==="
"${PYTHON}" -m evaluation.evaluate \
    --config configs/eval_reate_potiguar.yaml \
    --checkpoint "${CKPT}" \
    --split test \
    --scenario-name "reate_potiguar_vit_zero_shot" \
    --seed 42 \
    --output-dir "${OUT_ROOT}/03_reate_potiguar_vit"

echo "=== [4/4] Classical Baselines on REATE / ANP Bacia Potiguar ==="
for filt in bandpass svd fk; do
    "${PYTHON}" -m evaluation.evaluate \
        --config configs/eval_reate_potiguar.yaml \
        --classical-baseline "${filt}" \
        --split test \
        --scenario-name "reate_potiguar_${filt}" \
        --seed 42 \
        --output-dir "${OUT_ROOT}/04_reate_baseline_${filt}"
done

echo "============================================================"
echo "All training and evaluation stages completed at: $(date)"
echo "Outputs under: ${OUT_ROOT}"
echo "============================================================"
