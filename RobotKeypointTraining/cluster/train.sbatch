#!/bin/bash
#SBATCH --job-name=__RUN_ID__
#SBATCH --output=__RUN_DIR__/job/stdout_%j.log
#SBATCH --error=__RUN_DIR__/job/stderr_%j.log
#SBATCH --partition=<GPU_PARTITION>
#SBATCH --account=<SLURM_ACCOUNT>
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=08:00:00

set -euo pipefail
export PYTHONUNBUFFERED=1

PROJECT_ROOT="${SLURM_SUBMIT_DIR:?submit from the repository root}"
RUN_DIR="$PROJECT_ROOT/__RUN_DIR__"
cd "$PROJECT_ROOT"

module purge
module load python/3.11.11
source .venv/bin/activate

export RKT_REPO_ROOT="$PROJECT_ROOT"
export RKT_RUN_DIR="$RUN_DIR"
export RKT_CONFIG="$RUN_DIR/config.resolved.json"
export RKT_STRUCTURED_RUN=1

source "$RUN_DIR/job/stage_datasets.sh"
RUN_STATE=FAILED
on_exit() {
  local code=$?
  python "$RUN_DIR/code/scripts/record_run_state.py" --run-dir "$RUN_DIR" \
    --state "$RUN_STATE" --exit-code "$code" || true
  rkt_cleanup_local
}
trap on_exit EXIT

rkt_stage_dataset RKT_DATA_ROOT "$PROJECT_ROOT/datasets/synthetic/v001" synthetic
python "$RUN_DIR/code/scripts/record_run_state.py" --run-dir "$RUN_DIR" --state RUNNING

python - <<'PY'
import torch, torchvision
import torchvision.transforms.functional as F
assert torch.cuda.is_available(), "no CUDA on this node"
major, minor = (int(x) for x in torchvision.__version__.split('.')[:2])
assert (major, minor) >= (0, 19), f"stale torchvision: {torchvision.__version__}"
print("preflight OK:", torch.__version__, torchvision.__version__, flush=True)
PY

python "$RUN_DIR/code/scripts/train.py"
python "$RUN_DIR/code/scripts/export_onnx.py" --run-dir "$RUN_DIR" --weights best.pth
RUN_STATE=COMPLETED
