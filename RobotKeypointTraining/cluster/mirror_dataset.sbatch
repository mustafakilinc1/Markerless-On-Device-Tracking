#!/bin/bash
#SBATCH --job-name=mirror_ds
#SBATCH --partition=<partition>
#SBATCH --account=<account>
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=16G
#SBATCH --time=03:00:00
#SBATCH --array=0-15
#SBATCH --output=mirror_ds_%A_%a.log
#SBATCH --error=mirror_ds_%A_%a.log

# Build a left-right mirrored copy of a flat synthetic dataset, one shard per array task.
# Resumable: resubmitting skips stems whose outputs already exist and parse.
# Usage: sbatch cluster/mirror_dataset.sbatch datasets/synthetic/v005 datasets/synthetic/v006
set -euo pipefail
export PYTHONUNBUFFERED=1
SRC=${1:?source dataset dir}
DST=${2:?destination dataset dir}
cd "${SLURM_SUBMIT_DIR:?}"
module purge
module load python/3.11.11
source .venv/bin/activate
python scripts/mirror_synthetic_dataset.py "$SRC" "$DST" \
  --num-shards "${SLURM_ARRAY_TASK_COUNT:?}" --shard-index "${SLURM_ARRAY_TASK_ID:?}" \
  --workers "${SLURM_CPUS_PER_TASK:?}"
