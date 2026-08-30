#!/bin/bash
#SBATCH --job-name=synth_012
#SBATCH --output=runs/synth_012/job/stdout_%j.log
#SBATCH --error=runs/synth_012/job/stderr_%j.log
# secondary: general-purpose, 138 nodes, ~hours not days to start (checked via
# sbatch --test-only 2026-08-24). <GPU_PARTITION> has only 5 nodes and was
# quoting a ~3-day start under current fair-share load; scavenger/ic-express are
# faster/idle but preemptible or a single shared smoke-test node respectively.
# Re-check with --test-only against each partition if this stops being the fit.
#SBATCH --partition=secondary
#SBATCH --account=<SLURM_ACCOUNT>
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
# Widened from the repo-default 01:15:00, and corrected from synth_011's failed
# 03:00:00/150min attempt on this same v004-raw dataset (495k images). synth_011's
# job TIMEOUT'd mid-epoch-8 because its internal budget (150min, measured from
# train.py's own t_start) didn't account for the ~46min of dataset staging (38GB to
# /scratch.local) + preflight + pre-loop dataset construction that happens BEFORE
# t_start starts counting: 46 + 150 = 196min needed but the wall clock was only 180 —
# Slurm's raw timeout fired before the internal checkpoint-and-exit check ever could,
# so no trainer_state.pth was written and no chunk 2 got queued. This time: 240min
# wall clock - 46min measured overhead = 194min available; budget set to 160min,
# leaving a real 34min margin (not a paper one) for ONNX export + cleanup on the
# completing chunk and slack for a slower node. Per-run override only.
#SBATCH --time=04:00:00

set -euo pipefail
export PYTHONUNBUFFERED=1

PROJECT_ROOT="${SLURM_SUBMIT_DIR:?submit from the repository root}"
RUN_DIR="$PROJECT_ROOT/runs/synth_012"
cd "$PROJECT_ROOT"

module purge
module load python/3.11.11
source .venv/bin/activate

export RKT_REPO_ROOT="$PROJECT_ROOT"
export RKT_RUN_DIR="$RUN_DIR"
export RKT_CONFIG="$RUN_DIR/config.resolved.json"
export RKT_STRUCTURED_RUN=1
# Internal budget, measured from train.py's OWN t_start (i.e. AFTER dataset staging,
# module load, CUDA preflight, and pre-loop dataset construction — none of that time
# counts against this number). synth_011 measured that pre-t_start overhead directly
# on this dataset/node combo: total job elapsed 102.78min at the point train.py's own
# clock read 56.65min (epoch 3) => ~46min overhead. Budget = 160min at ~18.7min/epoch
# (synth_011's epochs 1-7 average) gives ~8.5 epochs/chunk, and 46+160=206min leaves a
# genuine 34min margin under this job's 240min wall clock for ONNX export + cleanup on
# the completing chunk and a slower node. train.py checkpoints full trainer state and
# exits 0 when this is hit, so the chained resubmit below picks up cleanly instead of
# Slurm SIGTERM-ing mid-epoch. Re-derive both the overhead and per-epoch numbers from
# this run's own logs before changing either again — don't assume they transfer.
export RKT_TIME_BUDGET_MINUTES=160

source "$RUN_DIR/job/stage_datasets.sh"
RUN_STATE=FAILED
on_exit() {
  local code=$?
  python "$RUN_DIR/code/scripts/record_run_state.py" --run-dir "$RUN_DIR" \
    --state "$RUN_STATE" --exit-code "$code" || true
  rkt_cleanup_local
}
trap on_exit EXIT

rkt_stage_dataset RKT_DATA_ROOT "$PROJECT_ROOT/datasets/synthetic/v004-raw" synthetic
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

# --- Chained resubmit: this job is one 4h chunk of a longer training run. If
# train.py hit its internal time budget before reaching the configured epoch count, it
# checkpointed full trainer state and exited 0 (not a failure) — resubmit the exact same
# resolved script so the next chunk resumes from there and can slot into any queue gap.
# CHAIN_MAX bounds this so a genuinely broken run fails loudly instead of resubmitting
# forever. 20, not the original 12: on a slower node (e.g. a T4 in `secondary`) at the
# tightened 15-min internal budget, an 80-epoch run can need ~15-16 chunks — re-derive
# from an actual run's per-epoch time before lowering this again.
CHAIN_INDEX="${RKT_CHAIN_INDEX:-0}"
CHAIN_MAX=20
if [[ -f "$RUN_DIR/checkpoints/TRAINING_COMPLETE" ]]; then
  python "$RUN_DIR/code/scripts/export_onnx.py" --run-dir "$RUN_DIR" --weights best.pth
  RUN_STATE=COMPLETED
  echo "Training complete after chain index $CHAIN_INDEX."
elif (( CHAIN_INDEX < CHAIN_MAX )); then
  NEXT_INDEX=$((CHAIN_INDEX + 1))
  NEXT_JOB=$(sbatch --parsable --export=ALL,RKT_CHAIN_INDEX="$NEXT_INDEX" "$RUN_DIR/job/submit.sbatch")
  printf '%s\tsynth_012\ttrain-chunk-%d\t%s\tSUBMITTED\n' \
    "$NEXT_JOB" "$NEXT_INDEX" "$(date -Is)" >> "$PROJECT_ROOT/runs/jobs.tsv"
  echo "Time budget reached at chain index $CHAIN_INDEX; resubmitted as job $NEXT_JOB (chain index $NEXT_INDEX)."
  RUN_STATE=PAUSED
else
  echo "FATAL: reached CHAIN_MAX=$CHAIN_MAX chained jobs without finishing training —" \
       "not resubmitting. Investigate before rerunning." >&2
  RUN_STATE=FAILED
  exit 1
fi
