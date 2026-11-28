#!/usr/bin/env bash
#SBATCH --job-name=seismic-vit-finetune
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=24G
#SBATCH --time=04:00:00

set -euo pipefail

mkdir -p logs

CONFIG="${1:-configs/finetune_field.yaml}"
CHECKPOINT="${2:?Pass path to pretrained checkpoint as 2nd argument}"
OUT_DIR="${3:-runs/finetune_${SLURM_JOB_ID:-local}}"
FREEZE_BLOCKS="${4:-2}"

echo "Job ID: ${SLURM_JOB_ID:-local} | Host: $(hostname) | Checkpoint: ${CHECKPOINT}"
nvidia-smi || true

python3 -m training.finetune \
    --config "${CONFIG}" \
    --checkpoint "${CHECKPOINT}" \
    --eval-zero-shot-first \
    --freeze-blocks "${FREEZE_BLOCKS}" \
    --output-dir "${OUT_DIR}"
