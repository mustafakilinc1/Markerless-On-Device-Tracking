#!/bin/bash
#SBATCH --job-name=__RUN_ID__
#SBATCH --output=__RUN_DIR__/job/stdout_%j.log
#SBATCH --error=__RUN_DIR__/job/stderr_%j.log
# secondary: general-purpose, many nodes, hours-not-days to start historically.
# <gpu-partition> has very few nodes and has quoted multi-day starts under
# fair-share load; preemptible partitions are faster/idle but preemptible or a
# single shared smoke-test node respectively.
# 90-min chunks (user choice 2026-10-12): Slurm's --test-only quoted the same start for
# 1h30/3h/3h45, and per-chunk setup is now ~4-5 min, so short chunks cost little and give
# more chances to backfill onto a fast GPU.
# T4 nodes excluded by feature: a T4 runs a v005 epoch in ~35 min (synth_013) vs ~7.5 min
# estimated on H100 (synth_012 scaled), and every synth_013 chunk landed on a T4 because
# they're the idle ones. Two H100 nodes tag the feature lowercase, hence both spellings.
#SBATCH --partition=<partition>
#SBATCH --account=<account>
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH --constraint="H100|h100|A100|A40|RTXA6000|A30|V100"
#SBATCH --mem=32G
#SBATCH --time=01:30:00
# Safety net: Slurm signals this shell 5 min before the limit; the handler below stops
# training (resume state from the last finished epoch is already on disk) and the chain
# step queues the next chunk instead of the job dying in a TIMEOUT that breaks the chain.
#SBATCH --signal=B:USR1@300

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
# Training time allowed per chunk, counted from train.py's own start (after staging and
# dataset construction). train.py pauses BEFORE an epoch that would not finish inside it.
# 90min wall = <=8 setup + 75 training + ~2 save/resubmit/cleanup, ending by the 85min
# USR1 warning. Setup measured 2026-10-12 (v005 package, parallel extraction + cached
# split): 3.7 min staging + 0.7 min dataset build on a CPU node; synth_013's T4 chunks
# took ~9.9 min before those two changes. Epochs per chunk then follow the GPU:
# ~10 on H100, fewer on A100/A40/A30/V100.
export RKT_TIME_BUDGET_MINUTES=75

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
python "$RUN_DIR/code/scripts/record_run_state.py" --run-dir "$RUN_DIR" --state RUNNING

python - <<'PY'
import torch, torchvision
import torchvision.transforms.functional as F
assert torch.cuda.is_available(), "no CUDA on this node"
major, minor = (int(x) for x in torchvision.__version__.split('.')[:2])
assert (major, minor) >= (0, 19), f"stale torchvision: {torchvision.__version__}"
print("preflight OK:", torch.__version__, torchvision.__version__, flush=True)
PY

# Background + wait so the USR1 trap can run while training is in progress (bash defers
# traps until a foreground child exits).
NEAR_LIMIT=0
trap 'NEAR_LIMIT=1; echo "Slurm time-limit warning: stopping training; resuming next chunk from the last finished epoch."; kill -TERM "$PY_PID" 2>/dev/null || true' USR1
python "$RUN_DIR/code/scripts/train.py" &
PY_PID=$!
PY_RC=0
wait "$PY_PID" || PY_RC=$?
if (( NEAR_LIMIT )); then
  wait "$PY_PID" 2>/dev/null || true
  PY_RC=0
fi
if (( PY_RC != 0 )); then
  echo "train.py failed (exit $PY_RC) — not resubmitting." >&2
  exit "$PY_RC"
fi

# --- Chained resubmit: this job is one chunk of a longer training run. If
# train.py hit its internal time budget before reaching the configured epoch count, it
# checkpointed full trainer state and exited 0 (not a failure) — resubmit the exact same
# resolved script so the next chunk resumes from there and can slot into any queue gap.
# CHAIN_MAX bounds this so a genuinely broken run fails loudly instead of resubmitting
# forever. 80 epochs at 75 min of training per chunk: ~8 chunks on H100 (~7.5 min/epoch),
# up to ~27 on the slowest allowed GPUs (~25 min/epoch). 60 leaves margin; re-derive
# from this run's actual per-epoch times.
CHAIN_INDEX="${RKT_CHAIN_INDEX:-0}"
CHAIN_MAX=60
if [[ -f "$RUN_DIR/checkpoints/TRAINING_COMPLETE" ]]; then
  python "$RUN_DIR/code/scripts/export_onnx.py" --run-dir "$RUN_DIR" --weights __WEIGHTS__
  RUN_STATE=COMPLETED
  echo "Training complete after chain index $CHAIN_INDEX."
elif (( CHAIN_INDEX < CHAIN_MAX )); then
  NEXT_INDEX=$((CHAIN_INDEX + 1))
  NEXT_JOB=$(sbatch --parsable --export=ALL,RKT_CHAIN_INDEX="$NEXT_INDEX" "$RUN_DIR/job/submit.sbatch")
  printf '%s\t__RUN_ID__\ttrain-chunk-%d\t%s\tSUBMITTED\n' \
    "$NEXT_JOB" "$NEXT_INDEX" "$(date -Is)" >> "$PROJECT_ROOT/runs/jobs.tsv"
  echo "Time budget reached at chain index $CHAIN_INDEX; resubmitted as job $NEXT_JOB (chain index $NEXT_INDEX)."
  RUN_STATE=PAUSED
else
  echo "FATAL: reached CHAIN_MAX=$CHAIN_MAX chained jobs without finishing training —" \
       "not resubmitting. Investigate before rerunning." >&2
  RUN_STATE=FAILED
  exit 1
fi
