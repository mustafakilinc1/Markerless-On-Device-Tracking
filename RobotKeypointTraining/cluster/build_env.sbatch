#!/bin/bash
#SBATCH --job-name=rkt_build_env
#SBATCH --partition=<CPU_PARTITION>
#SBATCH --account=<SLURM_ACCOUNT>
#SBATCH --time=00:40:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=build_env_%j.log
#SBATCH --error=build_env_%j.err

set -euo pipefail
export PYTHONUNBUFFERED=1

PROJECT_ROOT="${SLURM_SUBMIT_DIR:?submit from the repository root}"
cd "$PROJECT_ROOT"

if [[ -e .venv ]]; then
  echo "Refusing to overwrite existing environment: $PROJECT_ROOT/.venv" >&2
  exit 2
fi

ENV_BUILD_DIR=".venv.build-${SLURM_JOB_ID}"
cleanup() {
  rm -rf -- "$ENV_BUILD_DIR"
}
trap cleanup EXIT

module purge
module load python/3.11.11

python -m venv "$ENV_BUILD_DIR"
source "$ENV_BUILD_DIR/bin/activate"
python -m pip install --upgrade pip
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt

python - <<'PY'
import torch
import torchvision
import torchvision.transforms.functional as F

major, minor = (int(x) for x in torchvision.__version__.split('.')[:2])
assert (major, minor) >= (0, 19), f"stale torchvision: {torchvision.__version__}"
print("BUILD OK:", torch.__version__, torchvision.__version__, F.gaussian_blur)
PY

deactivate
mv -- "$ENV_BUILD_DIR" .venv
trap - EXIT
echo "Environment installed at $PROJECT_ROOT/.venv"
