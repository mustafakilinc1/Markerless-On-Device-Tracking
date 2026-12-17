#!/bin/bash
#SBATCH --job-name=finalize_mirror
#SBATCH --partition=<partition>
#SBATCH --account=<account>
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=finalize_mirror_%j.log
#SBATCH --error=finalize_mirror_%j.log

# After cluster/mirror_dataset.sbatch: verify the mirrored dataset against its source,
# pack it into packages/<id>/ tar volumes, and fingerprint manifest.json from them.
# Usage: sbatch cluster/finalize_mirror.sbatch datasets/synthetic/v005 datasets/synthetic/v006 v006
set -euo pipefail
export PYTHONUNBUFFERED=1
SRC=${1:?source dataset dir}
DST=${2:?mirrored dataset dir}
ID=${3:?package id}
cd "${SLURM_SUBMIT_DIR:?}"
module purge
module load python/3.11.11
source .venv/bin/activate

python scripts/verify_mirrored_dataset.py "$SRC" "$DST" --workers "$SLURM_CPUS_PER_TASK"
python scripts/package_flat_dataset.py "$DST" "packages/$ID" --id "$ID" --parallel 4 \
  --extra "$DST/mirror_manifest.json" --extra "$DST/qa/verify_report.json"
python scripts/build_dataset_manifest.py "$DST" --from-package "packages/$ID"
cat "$DST/manifest.json"
