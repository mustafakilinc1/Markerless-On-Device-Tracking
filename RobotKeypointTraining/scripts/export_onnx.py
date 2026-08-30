"""
Export the trained PyTorch model to ONNX for Unity Sentis.

Usage:
    cd D:/Unity/RobotKeypointTraining
    .venv/Scripts/python.exe scripts/export_onnx.py
    .venv/Scripts/python.exe scripts/export_onnx.py --weights fine_tuned.pth
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch
import torch.nn as nn
from model import KeypointHeatmapNet, angle_head_kind, load_inference_weights
from provenance import write_provenance
import rkt_config


class _AngleDegreesWrapper(nn.Module):
    """Wraps a predict_angle=True model so the ONNX graph emits the hinge angle in
    degrees directly, instead of the tanh-normalized [-1, 1] value used for training
    (see model.py: target is hinge_angle_degrees / 180). Keeps model.py's training-time
    output contract untouched; this denormalization only exists in the exported graph.

    Also emits sub-pixel keypoints as a third output. This is nearly free — the
    soft-argmax is already computed inside the coordinate-conditioned angle head — and
    it fixes a separate problem: the runtime decodes a 48x48 heatmap over a ~960 px
    crop, quantizing every keypoint to 20 px per cell. Sub-pixel coordinates feed the
    geometric solver directly and make the keypoint fallback path genuinely viable.
    """
    def __init__(self, inner: nn.Module):
        super().__init__()
        self.inner = inner

    def forward(self, x):
        heatmaps, angle_norm = self.inner(x)
        keypoints = self.inner.keypoints_norm(heatmaps)   # (B, K, 2) in [-1, 1]
        return heatmaps, angle_norm * 180.0, keypoints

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
with open(info_path) as f:
    info = json.load(f)
num_keypoints = info["num_keypoints"]
input_size = info["input_size"]

print(f"Loading {MODEL_PATH} ...")
# Build with whatever predict_angle this checkpoint was actually trained with (recorded
# in run_info.json by train.py). A checkpoint trained without the angle head still
# exports the original single-"heatmaps" contract unchanged.
predict_angle = bool(info.get("predict_angle", False))
state = torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
# Build the head the checkpoint actually carries, read from its own key layout rather
# than from run_info.json — an older run's run_info.json predates the coordinate head
# and cannot describe which one it used.
head_kind = angle_head_kind(state)
model = KeypointHeatmapNet(num_keypoints=num_keypoints,
                           base_channels=info.get("base_channels", 32),
                           predict_angle=predict_angle,
                           heatmap_size=info.get("heatmap_size", 48),
                           coordinate_angle_head=(head_kind == "coordinate"))
load_inference_weights(model, state)
model.eval()
export_model = _AngleDegreesWrapper(model) if predict_angle else model

dummy = torch.randn(1, 3, input_size, input_size)

output_names = (["heatmaps", "angle_degrees", "keypoints_norm"] if predict_angle
                else ["heatmaps"])
dynamic_axes = {"image": {0: "batch"}, "heatmaps": {0: "batch"}}
if predict_angle:
    dynamic_axes["angle_degrees"] = {0: "batch"}
    dynamic_axes["keypoints_norm"] = {0: "batch"}

print(f"Exporting to {ONNX_PATH} ...")
torch.onnx.export(
    export_model,
    dummy,
    str(ONNX_PATH),
    input_names=["image"],
    output_names=output_names,
    dynamic_axes=dynamic_axes,
    opset_version=17,
    do_constant_folding=True,
    dynamo=False,  # legacy exporter — Sentis-friendly ops, avoids PyTorch 2.12 dynamo issues on Windows
)

write_provenance(MODEL_PATH, ONNX_PATH,
                 extra={"num_keypoints": num_keypoints, "predict_angle": predict_angle,
                        "angle_head": head_kind, "outputs": output_names})

print(f"Exported {ONNX_PATH}")
print(f"   Input:   (batch, 3, {input_size}, {input_size})")
print(f"   Output:  heatmaps (batch, {num_keypoints}, {info['heatmap_size']}, {info['heatmap_size']})")
if predict_angle:
    print("   Output:  angle_degrees (batch, 1) - hinge angle in degrees, already denormalized")
    print(f"   Output:  keypoints_norm (batch, {num_keypoints}, 2) - sub-pixel keypoints in [-1, 1]")
    print(f"   Angle head: {head_kind}")
print("   Copy BOTH model.onnx and model_provenance.json to Assets/Training/checkpoints/")
