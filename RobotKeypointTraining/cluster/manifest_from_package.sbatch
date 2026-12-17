#!/bin/bash
#SBATCH --job-name=manifest_pkg
#SBATCH --partition=<partition>
#SBATCH --account=<account>
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=01:00:00
#SBATCH --output=manifest_pkg_%j.log
#SBATCH --error=manifest_pkg_%j.log

# Mark a package-backed dataset ready by verifying its tar volumes (16 large files)
# instead of hashing millions of extracted files.
# Usage: sbatch cluster/manifest_from_package.sbatch datasets/synthetic/v005 packages/v005
set -euo pipefail
DATASET=${1:?dataset dir}
PACKAGE=${2:?package dir}
cd "${SLURM_SUBMIT_DIR:?}"
module purge
module load python/3.11.11
python scripts/build_dataset_manifest.py "$DATASET" --from-package "$PACKAGE"
cat "$DATASET/manifest.json"
