#!/bin/bash
#SBATCH --job-name=rkt_verify_data
#SBATCH --output=verify_datasets_%j.log
#SBATCH --error=verify_datasets_%j.err
#SBATCH --partition=<CPU_PARTITION>
#SBATCH --account=<SLURM_ACCOUNT>
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=02:00:00

set -euo pipefail
export PYTHONUNBUFFERED=1
cd "${SLURM_SUBMIT_DIR:?submit from the repository root}"

module purge
module load python/3.11.11
source .venv/bin/activate

datasets=("$@")
if [[ ${#datasets[@]} -eq 0 ]]; then
  datasets=(datasets/synthetic/v001)
  [[ -f datasets/real/v001/manifest.json ]] && datasets+=(datasets/real/v001)
fi
for dataset in "${datasets[@]}"; do
  python scripts/build_dataset_manifest.py "$dataset" --verify
done
