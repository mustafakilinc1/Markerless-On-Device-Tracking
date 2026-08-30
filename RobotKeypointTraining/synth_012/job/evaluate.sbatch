#!/bin/bash
#SBATCH --job-name=eval_synth_012
#SBATCH --output=runs/synth_012/job/eval_stdout_%j.log
#SBATCH --error=runs/synth_012/job/eval_stderr_%j.log
# <GPU_PARTITION> quoted a ~10-day start for this job (checked via sbatch
# --test-only 2026-08-28) under current fair-share load — same 5-node bottleneck
# documented in cluster/train.sbatch, which already overrides to secondary for
# exactly this reason. Per-run override only; cluster/evaluate.sbatch's own default
# is unchanged. Re-check with --test-only if this stops being the faster choice.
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
RUN_DIR="$PROJECT_ROOT/runs/synth_012"
cd "$PROJECT_ROOT"

module purge
module load python/3.11.11
source .venv/bin/activate

export RKT_REPO_ROOT="$PROJECT_ROOT"
source "$RUN_DIR/job/stage_datasets.sh"
trap rkt_cleanup_local EXIT
rkt_stage_dataset RKT_DATA_ROOT "$PROJECT_ROOT/datasets/synthetic/v004-raw" synthetic
# Synthetic-only evaluation must not read the frozen real holdout.
EVAL_ARGS=(
  --weights "$RUN_DIR/checkpoints/best.pth"
  --data-root "$RKT_DATA_ROOT"
  --gate-config configs/evaluation_gate.json
  --out "$RUN_DIR/metrics.json"
)
# No real-data arguments in synthetic-only mode.
set +e
python "$RUN_DIR/code/scripts/evaluate.py" "${EVAL_ARGS[@]}"
GATE_EXIT=$?
set -e

python "$RUN_DIR/code/scripts/update_evaluations.py" --run synth_012
exit "$GATE_EXIT"
