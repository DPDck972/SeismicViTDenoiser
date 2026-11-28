#!/usr/bin/env bash
#SBATCH --job-name=seismic-vit-pretrain
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=24G
#SBATCH --time=08:00:00

set -euo pipefail

mkdir -p logs

CONFIG="${1:-configs/pretrain_vit_p8.yaml}"
OUT_DIR="${2:-runs/slurm_${SLURM_JOB_ID:-local}}"
SEED="${3:-42}"

echo "Job ID: ${SLURM_JOB_ID:-local} | Host: $(hostname) | Config: ${CONFIG}"
nvidia-smi || true

python3 -m training.pretrain \
    --config "${CONFIG}" \
    --seed "${SEED}" \
    --output-dir "${OUT_DIR}"
