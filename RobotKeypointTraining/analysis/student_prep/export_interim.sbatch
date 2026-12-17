#!/bin/bash
#SBATCH --job-name=student_export_interim
#SBATCH --partition=<partition>
#SBATCH --account=<account>
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:45:00
#SBATCH --exclude=<node>,<node>,<node>,<node>,<node>
#SBATCH --output=analysis/student_prep/export_interim_%j.log
#SBATCH --error=analysis/student_prep/export_interim_%j.log
# 2026-12-03 (user): interim ONNX exports of the Quest 3 students at the end of the synthetic phase
# (checkpoints/synth_last.pth = synth epoch 40, before any real fine-tuning). Not a release.
# Same export calls as distill_student.py's completion step, from each run's own code snapshot,
# then onnx_parity.py (real VAL + synthetic val only; never the frozen test split).
set -euo pipefail
export PYTHONUNBUFFERED=1
cd "${SLURM_SUBMIT_DIR:?submit from the repository root}"
module purge
module load python/3.11.11
source .venv/bin/activate
export RKT_REPO_ROOT="$PWD"
echo "== host $(hostname) $(date -Is)"
RC=0
for RUN in ft_017 ft_018; do
  OUT=exports/${RUN}_synth40
  mkdir -p "$OUT"
  cp -p runs/$RUN/checkpoints/synth_last.pth "$OUT/synth_last.pth"
  echo "== $RUN export $(date -Is)"
  python - "$RUN" "$OUT" <<'PY'
import json, sys
from pathlib import Path
run, out = sys.argv[1], Path(sys.argv[2])
sys.path.insert(0, f"runs/{run}/code/scripts")
import torch
import training_common as tc
from model import model_kwargs_from_state
from provenance import write_provenance
state = torch.load(out / "synth_last.pth", map_location="cpu", weights_only=True)
model = tc.load_for_export(state, 3)
outputs = tc.export_onnx(model, out / "model.onnx", 192)
arch = model_kwargs_from_state(state, 3)
cfg = json.loads(Path(f"runs/{run}/config.resolved.json").read_text())
write_provenance(out / "synth_last.pth", out / "model.onnx", extra={
    "num_keypoints": 3, "architecture": arch, "outputs": outputs, "inputs": ["image", "view"],
    "student_of": "ft_016_epoch1", "teacher_sha256": "4c86cf78d06236bab9ed1b1dd90a102968cc80d95824075b4bd61c8137ce1382",
    "student_params": sum(p.numel() for p in model.parameters()),
    "interim": True, "phase": "synth epoch 40 of 40 (end of synthetic distillation; no real fine-tuning yet)",
    "run": run, "student_widths": cfg.get("student_widths")})
print(run, "outputs", outputs, "arch", arch)
PY
  echo "== $RUN parity $(date -Is)"
  python runs/$RUN/code/scripts/onnx_parity.py --onnx "$OUT/model.onnx" --weights "$OUT/synth_last.pth" \
    --out "$OUT/parity.json" || RC=1
done
echo "== done $(date -Is) rc=$RC"
exit $RC
