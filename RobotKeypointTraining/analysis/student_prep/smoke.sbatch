#!/bin/bash
#SBATCH --job-name=student_smoke
#SBATCH --output=analysis/student_prep/smoke_%j.log
#SBATCH --error=analysis/student_prep/smoke_%j.log
#SBATCH --partition=<partition>
#SBATCH --account=<account>
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH --constraint="H100|h100|A100|A40|RTXA6000|A30|V100"
# Same node exclusions as ft_016 (slow /scratch.local, full /dev/shm) + <node> (bad H100).
#SBATCH --exclude=<node>,<node>,<node>,<node>
#SBATCH --mem=48G
#SBATCH --time=01:30:00
# Quest 3 students, 2026-11-30: teacher identity + one short GPU smoke per student
# (finite losses/grads, frozen teacher, pause/resume, ONNX export, batch-1 ORT parity).
set -euo pipefail
export PYTHONUNBUFFERED=1
PROJECT_ROOT="${SLURM_SUBMIT_DIR:?submit from the repository root}"
cd "$PROJECT_ROOT"
module purge
module load python/3.11.11
source .venv/bin/activate
OUT="$PROJECT_ROOT/analysis/student_prep"
export RKT_REPO_ROOT="$PROJECT_ROOT" RKT_STRUCTURED_RUN=1

python - <<'PY'
import torch, shutil, multiprocessing as mp
assert torch.cuda.is_available()
x = torch.ones(1024, 1024, device="cuda"); assert float((x @ x).sum()) == 1024.0 ** 3
free = shutil.disk_usage("/dev/shm").free / 2**30; assert free >= 2, free
_s = [mp.Semaphore(0) for _ in range(64)]
print("preflight OK", torch.__version__, torch.cuda.get_device_name(0), f"/dev/shm {free:.0f} GiB", flush=True)
PY

echo "=== 1. teacher identity $(date -Is)"
sha256sum exports/ft_016_epoch1/fine_tuned.pth runs/ft_016/checkpoints/fine_tuned.pth \
          exports/ft_016_epoch1/model.onnx handover/quest3-student-training/teacher.onnx
python scripts/onnx_parity.py --onnx exports/ft_016_epoch1/model.onnx \
  --weights exports/ft_016_epoch1/fine_tuned.pth \
  --reference-onnx handover/quest3-student-training/teacher.onnx --reference-onnx-parity \
  --n-real 24 --n-synth 8 --save-ref "$OUT/teacher_ref_outputs.npz" --out "$OUT/teacher_identity.json"
# The edited model.py must rebuild the teacher graph unchanged.
python - <<'PY'
import sys, hashlib, torch
sys.path.insert(0, "scripts")
import training_common as tc
st = torch.load("exports/ft_016_epoch1/fine_tuned.pth", map_location="cpu", weights_only=True)
m = tc.load_for_export(st, 3)
tc.export_onnx(m, "analysis/student_prep/teacher_reexport.onnx", 192)
a = hashlib.sha256(open("analysis/student_prep/teacher_reexport.onnx", "rb").read()).hexdigest()
b = hashlib.sha256(open("handover/quest3-student-training/teacher.onnx", "rb").read()).hexdigest()
print("teacher re-export sha256", a, "release", b, "IDENTICAL" if a == b else "DIFFERENT")
PY
python scripts/onnx_parity.py --onnx analysis/student_prep/teacher_reexport.onnx \
  --weights exports/ft_016_epoch1/fine_tuned.pth --reference-onnx-parity \
  --n-real 8 --n-synth 4 --out "$OUT/teacher_reexport_parity.json"

for V in s050 s025; do
  echo "=== 2. smoke $V $(date -Is)"
  RUN="$OUT/smoke_$V"
  rm -rf "$RUN"; mkdir -p "$RUN"
  python - "$V" "$RUN" <<'PY'
import json, sys
v, run = sys.argv[1:]
c = json.load(open(f"configs/student_distill_{v}.json"))
c["run_dir"] = run
c["phases"]["synth"].update(epochs=2, warmup_epochs=1, steps_per_epoch=30, synth_val_max_batches=2, num_workers=8)
c["phases"]["ft"].update(epochs=2, steps_per_epoch=30, synth_val_max_batches=4)
json.dump(c, open(f"{run}/smoke_config.json", "w"), indent=2)
PY
  export RKT_CONFIG="$RUN/smoke_config.json" RKT_RUN_DIR="$RUN" RKT_SMOKE=1
  RKT_MAX_EPOCHS_THIS_PROCESS=1 python scripts/distill_student.py 2>&1 | tee "$RUN/process1.log"
  test -f "$RUN/checkpoints/trainer_state.pth" || { echo "SMOKE FAIL: no trainer_state after process 1"; exit 1; }
  python scripts/distill_student.py 2>&1 | tee "$RUN/process2.log"
  grep -q "Resuming: phase synth after epoch 1" "$RUN/process2.log" || { echo "SMOKE FAIL: process 2 did not resume"; exit 1; }
  test -f "$RUN/checkpoints/TRAINING_COMPLETE" || { echo "SMOKE FAIL: not complete"; exit 1; }
  unset RKT_CONFIG RKT_RUN_DIR RKT_SMOKE
  echo "=== 3. parity $V $(date -Is)"
  python scripts/onnx_parity.py --onnx "$RUN/artifacts/model.onnx" --weights "$RUN/checkpoints/fine_tuned.pth" \
    --n-real 16 --n-synth 8 --out "$RUN/parity.json"
  python scripts/onnx_macs.py "$RUN/artifacts/model.onnx" --json "$RUN/macs.json"
done
echo "SMOKE ALL PASSED $(date -Is)"
