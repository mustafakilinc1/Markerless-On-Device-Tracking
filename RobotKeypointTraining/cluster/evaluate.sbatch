#!/bin/bash
#SBATCH --job-name=eval___RUN_ID__
#SBATCH --output=__RUN_DIR__/job/eval_stdout_%j.log
#SBATCH --error=__RUN_DIR__/job/eval_stderr_%j.log
# secondary: <gpu-partition>'s fair-share queue has quoted multi-day
# starts for eval jobs too (same few-node bottleneck as cluster/train.sbatch).
# Per-run override only; re-check with --test-only if this stops being the
# faster choice.
#SBATCH --partition=<partition>
#SBATCH --account=<account>
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=02:00:00

set -euo pipefail
export PYTHONUNBUFFERED=1

PROJECT_ROOT="${SLURM_SUBMIT_DIR:?submit from the repository root}"
RUN_DIR="$PROJECT_ROOT/__RUN_DIR__"
cd "$PROJECT_ROOT"

module purge
module load python/3.11.11
source .venv/bin/activate

export RKT_REPO_ROOT="$PROJECT_ROOT"
source "$RUN_DIR/job/stage_datasets.sh"
trap rkt_cleanup_local EXIT
rkt_stage_dataset RKT_DATA_ROOT "$PROJECT_ROOT/__DATA_ROOT__" synthetic
__REAL_STAGE__
EVAL_ARGS=(
  --weights "$RUN_DIR/checkpoints/__WEIGHTS__"
  --data-root "$RKT_DATA_ROOT"
  --gate-config __GATE_CONFIG__
  --out "$RUN_DIR/metrics.json"
)
__REAL_EVAL_SETUP__
set +e
python "$RUN_DIR/code/scripts/evaluate.py" "${EVAL_ARGS[@]}"
GATE_EXIT=$?
set -e

python "$RUN_DIR/code/scripts/update_evaluations.py" --run __RUN_ID__
exit "$GATE_EXIT"
