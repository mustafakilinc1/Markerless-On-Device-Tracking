#!/bin/bash
#SBATCH --job-name=mirror_eval
#SBATCH --partition=<partition>
#SBATCH --account=<account>
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --output=runs/mirror_eval_%j.log
#SBATCH --error=runs/mirror_eval_%j.log

# Score checkpoints (keypoints + angle head) on the identical val stems of v005 and v006.
# Usage: sbatch cluster/compare_mirror_eval.sbatch OUT.json NAME=CKPT [NAME=CKPT ...]
set -euo pipefail
export PYTHONUNBUFFERED=1
OUT=${1:?output json}; shift
cd "${SLURM_SUBMIT_DIR:?}"
module purge
module load python/3.11.11
source .venv/bin/activate
MODELS=()
for spec in "$@"; do MODELS+=(--model "$spec"); done
python scripts/compare_mirror_eval.py "${MODELS[@]}" \
  --data v005=datasets/synthetic/v005 --data v006=datasets/synthetic/v006 \
  --out "$OUT" --num-workers 14
