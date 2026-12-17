"""
Export a trained checkpoint to ONNX for Unity Sentis.

Usage:
    cd D:/data/RobotKeypointTraining
    .venv/Scripts/python.exe scripts/export_onnx.py --run-dir runs/synth_015
    .venv/Scripts/python.exe scripts/export_onnx.py --weights fine_tuned.pth

The architecture is rebuilt from the checkpoint itself (model_kwargs_from_state: the
`arch` record on 10/14+ checkpoints, key layout before that) — never from
run_info.json, which predates most options. The graph carries every head the model
has; see training_common.ExportWrapper for the input/output contract.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch
from model import angle_head_kind
from provenance import write_provenance
import rkt_config
import training_common as tc

parser = argparse.ArgumentParser()
parser.add_argument("--run-dir", type=Path, default=Path("checkpoints"),
                    help="Iteration root, or legacy checkpoints/ directory.")
parser.add_argument("--weights", default="best.pth",
                    help="Checkpoint filename within the run, or a repository-relative path.")
parser.add_argument("--out", type=Path, default=None,
                    help="ONNX output path (default: run artifacts/model.onnx).")
args = parser.parse_args()

RUN_DIR = rkt_config.resolve_repo_path(args.run_dir)
CHECKPOINT_DIR = RUN_DIR / "checkpoints" if (RUN_DIR / "checkpoints").is_dir() else RUN_DIR
ARTIFACT_DIR = RUN_DIR / "artifacts" if CHECKPOINT_DIR != RUN_DIR else RUN_DIR
ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

weights_arg = Path(args.weights)
if weights_arg.is_absolute():
    MODEL_PATH = weights_arg
elif len(weights_arg.parts) > 1:
    MODEL_PATH = rkt_config.resolve_repo_path(weights_arg)
else:
    MODEL_PATH = CHECKPOINT_DIR / weights_arg
ONNX_PATH = (rkt_config.resolve_repo_path(args.out)
             if args.out is not None else ARTIFACT_DIR / "model.onnx")

info_path = RUN_DIR / "run_info.json"
if not info_path.exists():
    info_path = rkt_config.metadata_dir_for_checkpoint(MODEL_PATH) / "run_info.json"
info = json.load(open(info_path)) if info_path.exists() else {}
input_size = info.get("input_size", 192)

print(f"Loading {MODEL_PATH} ...")
state = torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
num_keypoints = int(state["head.3.weight"].shape[0])
model = tc.load_for_export(state, num_keypoints)
wrapper = tc.ExportWrapper(model)

print(f"Exporting to {ONNX_PATH} ...")
outputs = tc.export_onnx(model, ONNX_PATH, input_size)
inputs = wrapper.input_names()

write_provenance(MODEL_PATH, ONNX_PATH, extra={
    "num_keypoints": num_keypoints, "predict_angle": model.predict_angle,
    "angle_head": angle_head_kind(state), "decode": model.decode,
    "presence_head": model.has_presence, "view_dim": model.view_dim,
    "angle_uncertainty": model.angle_uncertainty,
    "inputs": inputs, "outputs": outputs,
})

print(f"Exported {ONNX_PATH}")
print(f"   Inputs:  {inputs}  (image: (batch, 3, {input_size}, {input_size})"
      f"{f', view: (batch, {model.view_dim})' if model.view_dim else ''})")
print(f"   Outputs: {outputs}")
print("   Copy BOTH model.onnx and model_provenance.json to the Unity project.")
