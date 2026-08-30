#!/bin/bash
#SBATCH --job-name=ft_012
#SBATCH --output=runs/ft_012/job/stdout_%j.log
#SBATCH --error=runs/ft_012/job/stderr_%j.log
# secondary: see the rationale comment in cluster/train.sbatch.
#SBATCH --partition=secondary
#SBATCH --account=<SLURM_ACCOUNT>
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=04:00:00

set -euo pipefail
export PYTHONUNBUFFERED=1

PROJECT_ROOT="${SLURM_SUBMIT_DIR:?submit from the repository root}"
RUN_DIR="$PROJECT_ROOT/runs/ft_012"
cd "$PROJECT_ROOT"

module purge
module load python/3.11.11
source .venv/bin/activate

export RKT_REPO_ROOT="$PROJECT_ROOT"
export RKT_RUN_DIR="$RUN_DIR"
export RKT_CONFIG="$RUN_DIR/config.resolved.json"
export RKT_STRUCTURED_RUN=1
# Internal budget inside this 4h job — bumped from the finetune.sbatch template default
# (00:30:00 / 15min) to match synth_012's scaling for the same v004-raw dataset (446,116
# train images): chunk-0 timed out mid dataset-staging at the old 30-min cap without ever
# reaching an epoch, and the hard Slurm TIMEOUT kill meant the chain-resubmit step never
# ran. fine_tune.py checkpoints full trainer state and exits 0 when this is hit.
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
rkt_stage_dataset RKT_REAL_DATA_ROOT "$PROJECT_ROOT/datasets/real/v003" real
python "$RUN_DIR/code/scripts/record_run_state.py" --run-dir "$RUN_DIR" --state RUNNING

python - <<'PY'
import torch, torchvision
assert torch.cuda.is_available(), "no CUDA on this node"
print("preflight OK:", torch.__version__, torchvision.__version__, flush=True)
PY

python "$RUN_DIR/code/scripts/fine_tune.py"

# --- Chained resubmit: see the matching block in train.sbatch. fine_tune.py's own
# script already runs its inline ONNX re-export once it reaches TRAINING_COMPLETE, so
# unlike train.sbatch there's no separate export step to gate here.
CHAIN_INDEX="${RKT_CHAIN_INDEX:-0}"
CHAIN_MAX=20
if [[ -f "$RUN_DIR/checkpoints/TRAINING_COMPLETE" ]]; then
  RUN_STATE=COMPLETED
  echo "Fine-tuning complete after chain index $CHAIN_INDEX."
elif (( CHAIN_INDEX < CHAIN_MAX )); then
  NEXT_INDEX=$((CHAIN_INDEX + 1))
  NEXT_JOB=$(sbatch --parsable --export=ALL,RKT_CHAIN_INDEX="$NEXT_INDEX" "$RUN_DIR/job/submit.sbatch")
  printf '%s\tft_012\tfinetune-chunk-%d\t%s\tSUBMITTED\n' \
    "$NEXT_JOB" "$NEXT_INDEX" "$(date -Is)" >> "$PROJECT_ROOT/runs/jobs.tsv"
  echo "Time budget reached at chain index $CHAIN_INDEX; resubmitted as job $NEXT_JOB (chain index $NEXT_INDEX)."
  RUN_STATE=PAUSED
else
  echo "FATAL: reached CHAIN_MAX=$CHAIN_MAX chained jobs without finishing fine-tuning —" \
       "not resubmitting. Investigate before rerunning." >&2
  RUN_STATE=FAILED
  exit 1
fi
