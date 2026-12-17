"""Batch-1 parity and contract check of an ONNX graph against its PyTorch checkpoint and the
release graph (Quest 3 students, 2026-11-30).

* contract: input/output names, ORDER, element types, ranks and static dims equal to the
  reference (release) graph; same opset; every op type also present in the reference.
* parity: for each development input (real v004_full VAL split at the recorded crop - never
  the frozen test split - plus synthetic v007 val), run the checkpoint through
  training_common.ExportWrapper (fp32, CPU) and the ONNX through onnxruntime FP32 CPU at
  batch 1, and compare all five outputs with check_onnx_export.TOL.
* semantics: value ranges of each output (heatmaps/presence in [0,1], keypoints in [-1,1],
  angle in [-180,180] deg, sigma in [0.5,60] deg).
* --reference-onnx-parity: also run the reference graph on the same inputs and report
  max |diff| (teacher identity: checkpoint vs released ONNX).
* --save-ref: FP32 reference inputs/outputs (npz) for backend parity tests.

    python scripts/onnx_parity.py --onnx handover/quest3-student-training/teacher.onnx \
        --weights runs/ft_016/checkpoints/fine_tuned.pth --out runs/ft_017/teacher_identity.json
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
import training_common as tc  # noqa: E402
from check_onnx_export import TOL  # noqa: E402
from dataset import KeypointHeatmapDataset, RealCropDataset  # noqa: E402
from onnx_macs import count as count_macs  # noqa: E402

REF_ONNX = "handover/quest3-student-training/teacher.onnx"
RANGES = {"heatmaps": (0.0, 1.0), "presence": (0.0, 1.0), "keypoints_norm": (-1.0, 1.0),
          "angle_degrees": (-180.0, 180.0), "angle_sigma_degrees": (0.5 - 1e-3, 60.0 + 1e-3)}


def sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def signature(path: Path) -> dict:
    m = onnx.load(str(path))
    sig = lambda vs: [{"name": v.name, "elem_type": v.type.tensor_type.elem_type,
                       "dims": [d.dim_value if d.dim_value else "dyn" for d in v.type.tensor_type.shape.dim]}
                      for v in vs]
    return {"inputs": sig(m.graph.input), "outputs": sig(m.graph.output),
            "opset": [o.version for o in m.opset_import if o.domain in ("", "ai.onnx")],
            "ops": sorted({n.op_type for n in m.graph.node})}


def dev_inputs(real_root: Path, synth_root: Path, n_real: int, n_synth: int):
    kw = dict(input_size=192, heatmap_size=48, heatmap_sigma=1.5, return_dict=True, view_dim=8,
              augment=False)
    items = []
    real = RealCropDataset(real_root, split="val", **kw)
    for i in np.linspace(0, len(real) - 1, n_real).round().astype(int):
        s = real[int(i)]
        items.append(("real_val:" + real.samples[int(i)], s["image"], s["view"], float(s["angle"]) * 180))
    if n_synth:
        syn = KeypointHeatmapDataset(synth_root, split="val", **kw)
        for i in np.linspace(0, len(syn) - 1, n_synth).round().astype(int):
            s = syn[int(i)]
            items.append(("synth_val:" + syn.samples[int(i)], s["image"], s["view"], float(s["angle"]) * 180))
    return items


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", type=Path, required=True)
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--reference-onnx", type=Path, default=Path(REF_ONNX))
    ap.add_argument("--reference-onnx-parity", action="store_true")
    ap.add_argument("--real-root", type=Path, default=Path("datasets/real/v004_full"))
    ap.add_argument("--synth-root", type=Path, default=Path("datasets/synthetic/v007"))
    ap.add_argument("--n-real", type=int, default=16)
    ap.add_argument("--n-synth", type=int, default=8)
    ap.add_argument("--save-ref", type=Path, default=None)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    failures = []
    sig, ref_sig = signature(args.onnx), signature(args.reference_onnx)
    for key in ("inputs", "outputs", "opset"):
        if sig[key] != ref_sig[key]:
            failures.append(f"{key} differ from reference: {sig[key]} vs {ref_sig[key]}")
    extra_ops = sorted(set(sig["ops"]) - set(ref_sig["ops"]))
    if extra_ops:
        failures.append(f"ops not in the reference graph: {extra_ops}")

    state = torch.load(args.weights, map_location="cpu", weights_only=True)
    model = tc.load_for_export(state, int(state["head.3.weight"].shape[0]))
    wrapper = tc.ExportWrapper(model).eval()
    names = wrapper.output_names()
    if names != [o["name"] for o in sig["outputs"]]:
        failures.append(f"wrapper outputs {names} != graph outputs")

    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    sess = ort.InferenceSession(str(args.onnx), so, providers=["CPUExecutionProvider"])
    ref_sess = (ort.InferenceSession(str(args.reference_onnx), so, providers=["CPUExecutionProvider"])
                if args.reference_onnx_parity else None)

    items = dev_inputs(args.real_root, args.synth_root, args.n_real, args.n_synth)
    max_diff = {n: 0.0 for n in names}
    ref_diff = {n: 0.0 for n in names}
    lo_hi = {n: [float("inf"), float("-inf")] for n in names}
    saved = {"ids": [], "image": [], "view": [], "label_angle_deg": []}
    saved.update({n: [] for n in names})
    for sid, img, view, label_angle in items:
        x, v = img[None].float(), view[None].float()
        with torch.no_grad():
            pt = [t.numpy() for t in wrapper(x, v)]
        got = sess.run(names, {"image": x.numpy(), "view": v.numpy()})
        for n, a, b in zip(names, pt, got):
            if a.shape != b.shape:
                failures.append(f"{sid} {n}: shape torch {a.shape} vs onnx {b.shape}")
                continue
            max_diff[n] = max(max_diff[n], float(np.abs(a - b).max()))
            lo_hi[n][0] = min(lo_hi[n][0], float(b.min()))
            lo_hi[n][1] = max(lo_hi[n][1], float(b.max()))
        if ref_sess is not None:
            rg = ref_sess.run(names, {"image": x.numpy(), "view": v.numpy()})
            for n, a, b in zip(names, pt, rg):
                ref_diff[n] = max(ref_diff[n], float(np.abs(a - b).max()))
        saved["ids"].append(sid); saved["image"].append(x.numpy()[0]); saved["view"].append(v.numpy()[0])
        saved["label_angle_deg"].append(label_angle)
        for n, b in zip(names, got):
            saved[n].append(b[0])
    for n in names:
        if max_diff[n] > TOL.get(n, 1e-3):
            failures.append(f"{n}: max |onnx - torch| {max_diff[n]:.2e} > tol {TOL.get(n, 1e-3)}")
        if ref_sess is not None and ref_diff[n] > TOL.get(n, 1e-3):
            failures.append(f"{n}: max |reference onnx - torch| {ref_diff[n]:.2e} > tol {TOL.get(n, 1e-3)}")
        lo, hi = RANGES[n]
        if lo_hi[n][0] < lo or lo_hi[n][1] > hi:
            failures.append(f"{n}: values {lo_hi[n]} outside [{lo}, {hi}]")

    macs = count_macs(args.onnx)
    report = {
        "onnx": str(args.onnx), "onnx_sha256": sha(args.onnx),
        "weights": str(args.weights), "weights_sha256": sha(args.weights),
        "reference_onnx": str(args.reference_onnx), "reference_onnx_sha256": sha(args.reference_onnx),
        "signature": sig, "reference_signature_equal": not any("reference:" in f for f in failures),
        "widths": model.widths, "gmac_batch1": macs["gmac_total"], "layer_params": macs["layer_params"],
        "all_float_initializer_elems": macs["all_float_initializer_elems"],
        "n_inputs": len(items), "inputs": [i[0] for i in items],
        "tolerances": {n: TOL.get(n, 1e-3) for n in names},
        "max_abs_diff_onnx_vs_torch": max_diff,
        "max_abs_diff_reference_onnx_vs_torch": ref_diff if ref_sess is not None else None,
        "output_ranges": lo_hi, "ort_version": ort.__version__, "torch_version": torch.__version__,
        "failures": failures, "passed": not failures,
    }
    if args.save_ref:
        np.savez_compressed(args.save_ref, **{k: np.asarray(v) for k, v in saved.items()})
        report["reference_outputs_npz"] = str(args.save_ref)
        report["reference_outputs_npz_sha256"] = sha(args.save_ref)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: report[k] for k in ("onnx_sha256", "weights_sha256", "widths", "gmac_batch1",
                                             "layer_params", "n_inputs", "max_abs_diff_onnx_vs_torch",
                                             "max_abs_diff_reference_onnx_vs_torch", "failures")}, indent=2))
    sys.exit(0 if not failures else 1)


if __name__ == "__main__":
    main()
