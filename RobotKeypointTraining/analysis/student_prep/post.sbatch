#!/bin/bash
#SBATCH --job-name=student_post
#SBATCH --output=analysis/student_prep/post_%j.log
#SBATCH --error=analysis/student_prep/post_%j.log
#SBATCH --partition=<partition>
#SBATCH --account=<account>
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH --constraint="H100|h100|A100|A40|RTXA6000|A30|V100"
#SBATCH --exclude=<node>,<node>,<node>,<node>
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --requeue
# Quest 3 students: submitted automatically by runs/ft_01{7,8}/job/submit.sbatch when a run completes.
# Development report (real v004_full VAL only + synthetic val; frozen test never built) for the teacher and
# every epoch checkpoint of every COMPLETED student run, plus batch-1 ORT timing of the exported graphs.
set -euo pipefail
export PYTHONUNBUFFERED=1
PROJECT_ROOT="${SLURM_SUBMIT_DIR:?}"
cd "$PROJECT_ROOT"
module purge
module load python/3.11.11
source .venv/bin/activate
unset RKT_DATA_ROOT RKT_REAL_DATA_ROOT RKT_CONFIG RKT_RUN_DIR
OUT=analysis/student_prep

ARGS=()
ONNX=(handover/quest3-student-training/teacher.onnx)
for R in ft_017 ft_018; do
  C=runs/$R/checkpoints
  [[ -f $C/TRAINING_COMPLETE ]] || { echo "$R not complete yet - skipped"; continue; }
  ARGS+=(--model "$R=$C/fine_tuned.pth")
  for E in $C/ft_epoch*.pth; do
    ARGS+=(--model "${R}_$(basename "$E" .pth | sed 's/ft_//')=$E")
  done
  ONNX+=(runs/$R/artifacts/model.onnx)
done
(( ${#ARGS[@]} )) || { echo "no completed student run"; exit 0; }

python scripts/student_dev_report.py --teacher exports/ft_016_epoch1/fine_tuned.pth "${ARGS[@]}" --out "$OUT/dev_report"
python scripts/bench_batch1.py "${ONNX[@]}" --out "$OUT/bench_batch1.json"
python scripts/onnx_macs.py "${ONNX[@]}" --json "$OUT/macs.json"
echo "POST DONE $(date -Is): $OUT/dev_report.md, $OUT/bench_batch1.json, $OUT/macs.json"
