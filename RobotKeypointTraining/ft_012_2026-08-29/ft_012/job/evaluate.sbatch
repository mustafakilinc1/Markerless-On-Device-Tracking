#!/bin/bash
#SBATCH --job-name=eval_ft_012
#SBATCH --output=runs/ft_012/job/eval_stdout_%j.log
#SBATCH --error=runs/ft_012/job/eval_stderr_%j.log
#SBATCH --partition=secondary
#SBATCH --account=<SLURM_ACCOUNT>
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=02:00:00

set -euo pipefail
export PYTHONUNBUFFERED=1

PROJECT_ROOT="${SLURM_SUBMIT_DIR:?submit from the repository root}"
RUN_DIR="$PROJECT_ROOT/runs/ft_012"
cd "$PROJECT_ROOT"

module purge
module load python/3.11.11
source .venv/bin/activate

export RKT_REPO_ROOT="$PROJECT_ROOT"
source "$RUN_DIR/job/stage_datasets.sh"
trap rkt_cleanup_local EXIT
rkt_stage_dataset RKT_DATA_ROOT "$PROJECT_ROOT/datasets/synthetic/v004-raw" synthetic
rkt_stage_dataset RKT_REAL_DATA_ROOT "$PROJECT_ROOT/datasets/real/v003" real
EVAL_ARGS=(
  --weights "$RUN_DIR/checkpoints/fine_tuned.pth"
  --data-root "$RKT_DATA_ROOT"
  --gate-config configs/evaluation_gate.json
  --out "$RUN_DIR/metrics.json"
)
EVAL_ARGS+=(--real-dir "$RKT_REAL_DATA_ROOT")
set +e
python "$RUN_DIR/code/scripts/evaluate.py" "${EVAL_ARGS[@]}"
GATE_EXIT=$?
set -e

python "$RUN_DIR/code/scripts/update_evaluations.py" --run ft_012
exit "$GATE_EXIT"
