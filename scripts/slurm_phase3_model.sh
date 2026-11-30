#!/usr/bin/env bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -euo pipefail

cd /scratch/global/rdmsouza/SeismicViTDenoiser
mkdir -p logs

export PYTHONPATH="/scratch/global/rdmsouza/pypkgs:."
export PYTHONUNBUFFERED=1
PYTHON="/opt/npad/shared/conda/gpu/bin/python"

echo "============================================================"
echo "Job ID: ${SLURM_JOB_ID:-local} | Host: $(hostname) | Start: $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
echo "Configs: $*"
echo "============================================================"

for CFG in "$@"; do
    NAME="$(basename "${CFG}" .yaml)"
    OUT_DIR="runs/phase3_barros/${NAME}"
    echo ">>> Training ${NAME} (${CFG}) -> ${OUT_DIR}"
    "${PYTHON}" -m training.pretrain \
        --config "${CFG}" \
        --seed 42 \
        --output-dir "${OUT_DIR}"

    echo ">>> Zero-shot REATE Potiguar evaluation for ${NAME}"
    "${PYTHON}" -m evaluation.evaluate \
        --config configs/eval_reate_potiguar.yaml \
        --checkpoint "${OUT_DIR}/best.pt" \
        --split test \
        --scenario-name "reate_potiguar_${NAME}" \
        --seed 42 \
        --output-dir "${OUT_DIR}/reate_eval"
done

echo "Completed all configs at: $(date)"
