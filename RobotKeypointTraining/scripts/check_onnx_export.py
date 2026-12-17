"""Check an exported model.onnx against its PyTorch checkpoint, independently of
model_provenance.json. The graph must expose exactly the inputs/outputs the checkpoint's
architecture implies (training_common.ExportWrapper), and onnxruntime outputs on real
dataset frames must match the checkpoint. Writes <onnx>.check.json; exits 1 on mismatch.

Works for every architecture: legacy heatmap-only, synth_014's coordinate_conf head, and
the 2026-10-14 v2 model (softmax decode, presence, view input, angle sigma). For a model
with the "view" input, each frame's view vector comes from its own label
(view_features.py), so the check exercises the same input path as training.

Usage: python scripts/check_onnx_export.py runs/synth_017/artifacts/model.onnx \
           runs/synth_017/checkpoints/best.pth --data-root datasets/synthetic/v007
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torchvision.transforms as T
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import training_common as tc  # noqa: E402
import view_features as vf  # noqa: E402
from model import angle_head_kind  # noqa: E402

TOL = {"heatmaps": 1e-3, "angle_degrees": 0.05, "keypoints_norm": 1e-3,
       "presence": 1e-3, "angle_sigma_degrees": 0.05}


def pick_frames(data_root: Path, n: int):
    """n (image, label) pairs spread over the dataset; flat or part_* layout."""
    images = sorted((data_root / "images").glob("*.png"))
    if not images:
        images = sorted(data_root.glob("part_*/images/*.png"))
    if not images:
        raise SystemExit(f"no images under {data_root}")
    picked = images[:: max(1, len(images) // n)][:n]
    return [(p, p.parent.parent / "labels" / f"{p.stem}.json") for p in picked]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("onnx_path", type=Path)
    ap.add_argument("weights", type=Path)
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--frames", type=int, default=16)
    args = ap.parse_args()

    graph = onnx.load(str(args.onnx_path))
    onnx.checker.check_model(graph)
    outputs = {o.name: [d.dim_param or d.dim_value for d in o.type.tensor_type.shape.dim]
               for o in graph.graph.output}
    inputs = [i.name for i in graph.graph.input]
    ops = sorted({n.op_type for n in graph.graph.node})

    state = torch.load(args.weights, map_location="cpu", weights_only=True)
    kind = angle_head_kind(state)
    model = tc.load_for_export(state, int(state["head.3.weight"].shape[0]))
    wrapper = tc.ExportWrapper(model).eval()
    expected_out, expected_in = wrapper.output_names(), wrapper.input_names()

    norm = T.Normalize(mean=[0.45] * 3, std=[0.22] * 3)
    frames = pick_frames(args.data_root, args.frames)
    x = torch.stack([norm(T.functional.to_tensor(Image.open(img).convert("RGB")))
                     for img, _ in frames])
    feeds = {"image": x.numpy()}
    view = None
    view_valid = None
    if model.view_dim:
        vs = []
        for _, lbl in frames:
            v = vf.from_label(json.loads(lbl.read_text())) if lbl.exists() else None
            vs.append(v if v is not None else np.zeros(vf.VIEW_DIM, np.float32))
        view = torch.from_numpy(np.stack(vs).astype(np.float32))
        feeds["view"] = view.numpy()
        view_valid = float((view[:, 7] > 0.5).float().mean())

    with torch.no_grad():
        ref = dict(zip(expected_out, [t.numpy() for t in wrapper(x, view)]))
    sess = ort.InferenceSession(str(args.onnx_path), providers=["CPUExecutionProvider"])
    got = dict(zip([o.name for o in sess.get_outputs()], sess.run(None, feeds)))

    diffs = {k: float(np.abs(got[k] - ref[k]).max()) for k in expected_out if k in got}
    failures = []
    if list(outputs) != expected_out:
        failures.append(f"graph outputs {list(outputs)} != {expected_out}")
    if inputs != expected_in:
        failures.append(f"graph inputs {inputs} != {expected_in}")
    failures += [f"{k}: max |onnx - torch| {d:.2e} > {TOL[k]}"
                 for k, d in diffs.items() if d > TOL.get(k, 1e-3)]
    if "angle_degrees" in got and float(np.std(got["angle_degrees"])) < 1e-3:
        failures.append("angle_degrees is constant across frames (angle head not wired?)")
    if view_valid is not None and view_valid < 0.5:
        failures.append(f"only {view_valid:.0%} of check frames had a valid view vector — "
                        f"does this dataset's labels carry camera_to_world_m/intrinsics/base_pose?")

    report = {
        "onnx": str(args.onnx_path),
        "onnx_sha256": hashlib.sha256(args.onnx_path.read_bytes()).hexdigest(),
        "weights": str(args.weights),
        "weights_sha256": hashlib.sha256(args.weights.read_bytes()).hexdigest(),
        "graph_inputs": inputs,
        "graph_outputs": outputs,
        "angle_head": kind,
        "architecture": {"decode": model.decode, "presence_head": model.has_presence,
                         "view_dim": model.view_dim, "angle_uncertainty": model.angle_uncertainty},
        "view_valid_fraction": view_valid,
        "ops": ops,
        "frames": [str(img.name) for img, _ in frames],
        "angle_degrees_onnx": got["angle_degrees"].ravel().round(2).tolist() if "angle_degrees" in got else None,
        "max_abs_diff_vs_torch": diffs,
        "failures": failures,
        "passed": not failures,
    }
    out = args.onnx_path.with_suffix(".check.json")
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: report[k] for k in ("onnx_sha256", "graph_inputs", "graph_outputs",
                                             "architecture", "view_valid_fraction",
                                             "max_abs_diff_vs_torch", "failures")}, indent=2))
    sys.exit(0 if not failures else 1)


if __name__ == "__main__":
    main()
