#!/bin/bash
#SBATCH --job-name=build_env
#SBATCH --partition=<partition>
#SBATCH --account=<account>
#SBATCH --time=00:40:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=build_env_%j.log
#SBATCH --error=build_env_%j.err

# Rebuilds .venv from scratch. Needed because /scratch's 30-day purge wiped
# every file inside the old .venv (directory tree survived, library files did
# not — same signature as scripts/configs/cluster). Pinned versions below were
# recovered from the dead venv's surviving *.dist-info directory names.
# See CLUSTER_TRAINING_GUIDE.md Stage 0 for why this must be a batch job (a
# login-node reboot mid-`pip install` leaves a corrupt venv) and why
# python/3.11.11 specifically (the cp313 default has no cu124 torchvision
# wheel and silently falls back to a 2018 universal wheel that breaks
# dataset.py's torchvision.transforms.functional import).

set -euo pipefail
cd /scratch/anonuser/RobotKeypointTraining

module purge
module load python/3.11.11

rm -rf .venv
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.6.0+cu124 torchvision==0.21.0+cu124 \
  --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt

python - <<'EOF'
import torch, torchvision
import torchvision.transforms.functional as F
major, minor = (int(x) for x in torchvision.__version__.split('.')[:2])
assert (major, minor) >= (0, 19), f"stale torchvision: {torchvision.__version__}"
print("BUILD OK:", torch.__version__, torchvision.__version__, F.gaussian_blur)
EOF
