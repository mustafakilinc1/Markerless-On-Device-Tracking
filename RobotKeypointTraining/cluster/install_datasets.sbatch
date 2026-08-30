#!/bin/bash
#SBATCH --job-name=rkt_install_data
#SBATCH --output=install_datasets_%j.log
#SBATCH --error=install_datasets_%j.err
#SBATCH --partition=<CPU_PARTITION>
#SBATCH --account=<SLURM_ACCOUNT>
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=04:00:00

set -euo pipefail
export PYTHONUNBUFFERED=1
PROJECT_ROOT="${SLURM_SUBMIT_DIR:?submit from the repository root}"
cd "$PROJECT_ROOT"

archives=("$@")
if [[ ${#archives[@]} -eq 0 ]]; then
  archives=(synthetic-v001.tgz)
  [[ -f real-v001.tgz ]] && archives+=(real-v001.tgz)
fi

declare -a installed=()
for archive in "${archives[@]}"; do
  test -f "$archive"
  name=$(basename "$archive")
  case "$name" in
    synthetic-v*.tgz) destination="datasets/synthetic/${name#synthetic-}" ;;
    real-v*.tgz) destination="datasets/real/${name#real-}" ;;
    *) echo "Unsupported dataset archive name: $name" >&2; exit 2 ;;
  esac
  destination="${destination%.tgz}"
  for target in "$destination/images" "$destination/labels"; do
    if [[ -d "$target" ]] && find "$target" -mindepth 1 -print -quit | grep -q .; then
      echo "Refusing to overwrite populated dataset directory: $target" >&2
      exit 2
    fi
  done
  mkdir -p "$destination"
  tar xzf "$archive" -C "$destination"
  installed+=("$destination")
done

module purge
module load python/3.11.11
source .venv/bin/activate
for destination in "${installed[@]}"; do
  python scripts/build_dataset_manifest.py "$destination" --verify
done

echo "Dataset installation and content verification completed."
