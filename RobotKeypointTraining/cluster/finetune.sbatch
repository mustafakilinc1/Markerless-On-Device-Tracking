#!/bin/bash
#SBATCH --job-name=__RUN_ID__
#SBATCH --output=__RUN_DIR__/job/stdout_%j.log
#SBATCH --error=__RUN_DIR__/job/stderr_%j.log
# secondary: see the rationale comment in cluster/train.sbatch.
# --time=03:00:00: same v005-is-2x-v004-raw reasoning as cluster/train.sbatch —
# fine-tuning still loads synthetic batches from the large parent dataset.
#SBATCH --partition=<partition>
#SBATCH --account=<account>
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=03:00:00
# Time-limit safety net — see the matching comment in cluster/train.sbatch.
#SBATCH --signal=B:USR1@900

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
# Training time allowed per chunk; fine_tune.py pauses before an epoch that would not
# finish inside it. Same 25 + 135 + 5 split as cluster/train.sbatch (see its comment).
export RKT_TIME_BUDGET_MINUTES=135

source "$RUN_DIR/job/stage_datasets.sh"
RUN_STATE=FAILED
on_exit() {
  local code=$?
  python "$RUN_DIR/code/scripts/record_run_state.py" --run-dir "$RUN_DIR" \
    --state "$RUN_STATE" --exit-code "$code" || true
  rkt_cleanup_local
}
trap on_exit EXIT

rkt_stage_dataset RKT_DATA_ROOT "$PROJECT_ROOT/__DATA_ROOT__" synthetic
__REAL_STAGE__
python "$RUN_DIR/code/scripts/record_run_state.py" --run-dir "$RUN_DIR" --state RUNNING

python - <<'PY'
import torch, torchvision
assert torch.cuda.is_available(), "no CUDA on this node"
print("preflight OK:", torch.__version__, torchvision.__version__, flush=True)
PY

# Background + wait so the USR1 trap can run while training is in progress.
NEAR_LIMIT=0
trap 'NEAR_LIMIT=1; echo "Slurm time-limit warning: stopping fine-tuning; resuming next chunk from the last finished epoch."; kill -TERM "$PY_PID" 2>/dev/null || true' USR1
python "$RUN_DIR/code/scripts/fine_tune.py" &
PY_PID=$!
PY_RC=0
wait "$PY_PID" || PY_RC=$?
if (( NEAR_LIMIT )); then
  wait "$PY_PID" 2>/dev/null || true
  PY_RC=0
fi
if (( PY_RC != 0 )); then
  echo "fine_tune.py failed (exit $PY_RC) — not resubmitting." >&2
  exit "$PY_RC"
fi

# --- Chained resubmit: see the matching block in train.sbatch. fine_tune.py's own
# script already runs its inline ONNX re-export once it reaches TRAINING_COMPLETE, so
# unlike train.sbatch there's no separate export step to gate here.
CHAIN_INDEX="${RKT_CHAIN_INDEX:-0}"
CHAIN_MAX=50
if [[ -f "$RUN_DIR/checkpoints/TRAINING_COMPLETE" ]]; then
  RUN_STATE=COMPLETED
  echo "Fine-tuning complete after chain index $CHAIN_INDEX."
elif (( CHAIN_INDEX < CHAIN_MAX )); then
  NEXT_INDEX=$((CHAIN_INDEX + 1))
  NEXT_JOB=$(sbatch --parsable --export=ALL,RKT_CHAIN_INDEX="$NEXT_INDEX" "$RUN_DIR/job/submit.sbatch")
  printf '%s\t__RUN_ID__\tfinetune-chunk-%d\t%s\tSUBMITTED\n' \
    "$NEXT_JOB" "$NEXT_INDEX" "$(date -Is)" >> "$PROJECT_ROOT/runs/jobs.tsv"
  echo "Time budget reached at chain index $CHAIN_INDEX; resubmitted as job $NEXT_JOB (chain index $NEXT_INDEX)."
  RUN_STATE=PAUSED
else
  echo "FATAL: reached CHAIN_MAX=$CHAIN_MAX chained jobs without finishing fine-tuning —" \
       "not resubmitting. Investigate before rerunning." >&2
  RUN_STATE=FAILED
  exit 1
fi
