#!/bin/bash
#SBATCH --job-name=vit_hp_exp
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --gres=gpu:1
#SBATCH --time=02:30:00
#SBATCH --output=runs/slurm_%x_%j.out
#SBATCH --error=runs/slurm_%x_%j.err

set -euo pipefail

CONFIG_PATH="${1:?Usage: sbatch slurm_hp_sweep_model.sh <config.yaml> <run_name>}"
RUN_NAME="${2:?Usage: sbatch slurm_hp_sweep_model.sh <config.yaml> <run_name>}"

export PYTHONPATH="/scratch/global/rdmsouza/pypkgs:."
PYTHON="/opt/npad/shared/conda/gpu/bin/python"

echo "=== HP Sweep Job: ${RUN_NAME} | Config: ${CONFIG_PATH} ==="
echo "Host: $(hostname) | Start: $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

# 1. Train + held-out Barros Seismic_D (Marmousi) test evaluation
"${PYTHON}" -m training.pretrain \
  --config "${CONFIG_PATH}" \
  --output-dir "runs/${RUN_NAME}"

CKPT="runs/${RUN_NAME}/best.pt"

# 2. Zero-shot Barros Seismic_B (SEAM) evaluation
"${PYTHON}" -m evaluation.evaluate \
  --config configs/eval_barros_seam_zero_shot.yaml \
  --checkpoint "${CKPT}" \
  --output-dir "runs/${RUN_NAME}/eval_seam_zs" \
  --split test \
  --scenario-name "${RUN_NAME}_seam_zs" \
  --no-plots

# 3. Zero-shot REATE / ANP Bacia Potiguar evaluation
"${PYTHON}" -m evaluation.evaluate \
  --config configs/eval_reate_potiguar.yaml \
  --checkpoint "${CKPT}" \
  --output-dir "runs/${RUN_NAME}/eval_reate_zs" \
  --split test \
  --scenario-name "${RUN_NAME}_reate_zs" \
  --no-plots

# 4. Zero-shot Mobil AVO Marine Line 12 evaluation
"${PYTHON}" -m evaluation.evaluate \
  --config configs/eval_mobil_avo_marine.yaml \
  --checkpoint "${CKPT}" \
  --output-dir "runs/${RUN_NAME}/eval_mobil_zs" \
  --split test \
  --scenario-name "${RUN_NAME}_mobil_zs" \
  --no-plots

echo "=== Finished ${RUN_NAME} at $(date) ==="
