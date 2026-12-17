"""
Does the model's angle depend on HOW the frame was cropped?

Scores one model on the same real frames under several crops and reports the angle bias
per 20-degree bin for each. The recorded crop is what every other evaluation uses; the
others re-crop the stored full frame around the labelled keypoints and recompute the view
vector (RealCropDataset crop_override):

    recorded   the crop_rect in the label (what the capture session used)
    full       the largest square the frame allows, centred on the arm. On the 2026-10-24
               headset session 91% of arc crops were this size, at every angle.
    pad3.0     side = keypoint-bbox long side x 3.0
    pad2.0     ... x 2.0 (a tracked, BlazePose-style crop is tighter still)
    aligned2.0 pad2.0, rotated so hinge->tip points up (the tracked crop's alignment)
    arc        the headset's ArcCropSolver crop over the session hinge range (runtime_crop);
               should reproduce "recorded" on frames captured with that rule
    tracked1.5 the headset's tracked crop (Unity #9): solver over a +- 15 deg window,
               padding 1.5, unrotated, centred on the true angle plus a fixed per-frame
               prior error in U(+-10 deg), as the headset sees it
    tracked1.5exact  the same window centred on the true angle (reported only)

WHY THIS GATE EXISTS
    ft_014_epoch3 scored 5.6 deg MAE at -120..-100 deg on real v004 with the recorded
    crops and under-read the same angles by ~20 deg on the headset. v004 was filmed from
    farther away when the arm was flexed, so its recorded crops were small at flexion; the
    model learned crop scale as an angle cue. With "full" crops on the SAME held-out frames
    its bias at -120..-100 deg goes from +2.8 to +23.3 deg and the response slope from 0.98
    to 0.66, reproducing the device curve. No recorded-crop metric can see this.

Usage:
    python scripts/evaluate_crop_robustness.py --model runs/ft_015/artifacts/model.onnx \
        --dataset datasets/real/v004 [--splits val,test] [--out crop_robustness.json]

--model may be an ONNX file or a .pth checkpoint (exported to a temporary ONNX first, so
the gate scores the graph that ships). Exit code 1 when the gate fails.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import arm_demo_metrics as adm  # noqa: E402

VARIANTS = (("recorded", None), ("full", "full"), ("pad3.0", ("pad", 3.0)), ("pad2.0", ("pad", 2.0)),
            ("aligned2.0", ("aligned", 2.0)), ("arc", "arc"),
            ("tracked1.5", ("tracked", 1.5, 10.0)), ("tracked1.5exact", ("tracked", 1.5)))
# Variants the gate is enforced on by default. The tight and rotation-aligned variants are
# reported only, unless --gate names them: a model is not expected to handle crops it was
# not trained on (pad needs p_recrop, aligned needs p_recrop_align).
GATED = ("recorded", "full")


class _Concat:
    """Several RealCropDataset splits as one indexable dataset (score_frames needs
    __len__, __getitem__ and .samples)."""

    def __init__(self, parts):
        self.parts = parts
        self.samples = [s for p in parts for s in p.samples]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        for p in self.parts:
            if i < len(p):
                return p[i]
            i -= len(p)
        raise IndexError(i)


def load(root: Path, splits, crop_override):
    from dataset import RealCropDataset
    return _Concat([RealCropDataset(root, split=s, test_frac=0.15, augment=False, return_dict=True,
                                    view_dim=adm.VIEW_DIM, crop_override=crop_override)
                    for s in splits])


def as_onnx(model: Path, tmp_dir: Path) -> Path:
    if model.suffix.lower() == ".onnx":
        return model
    import torch
    import training_common as tc
    state = torch.load(str(model), map_location="cpu", weights_only=True)
    num_keypoints = int(state["head.3.weight"].shape[0])
    out = tmp_dir / "model.onnx"
    tc.export_onnx(tc.load_for_export(state, num_keypoints), out, adm.INPUT_SIZE)
    return out


def evaluate(model: Path, root: Path, splits, max_bias: float, min_bin_n: int, min_gain: float,
             gated=GATED) -> dict:
    report = {"model": str(model), "dataset": str(root), "splits": list(splits),
              "gate": {"max_abs_bin_bias_deg": max_bias, "min_bin_n": min_bin_n,
                       "min_retained_gain": min_gain, "variants": list(gated)},
              "variants": {}}
    failures = []
    with tempfile.TemporaryDirectory() as tmp:
        onnx = as_onnx(model, Path(tmp))
        for name, spec in VARIANTS:
            res = adm.score_frames(onnx, load(root, splits, spec))
            ang = res.get("angle")
            if ang is None:
                raise SystemExit(f"{model} has no angle_degrees output; nothing to gate.")
            report["variants"][name] = {"n": res["n_frames"], "pck5": res["pck5"],
                                        "mae_deg": ang["mae_deg"], "bias_deg": ang["bias_deg"],
                                        "retained_gain": ang["retained_gain"],
                                        "over_30deg": ang["over_30deg"], "by_20deg": ang["by_20deg"]}
            if name in gated:
                for bin_name, b in ang["by_20deg"].items():
                    if b["n"] >= min_bin_n and abs(b["bias"]) > max_bias:
                        failures.append(f"{name} {bin_name}: bias {b['bias']:+.1f} deg (n={b['n']})")
                if ang["retained_gain"] < min_gain:
                    failures.append(f"{name}: retained gain {ang['retained_gain']:.2f} < {min_gain}")
    report["failures"] = failures
    report["passed"] = not failures
    return report


def print_table(report: dict) -> None:
    names = list(report["variants"])
    bins = sorted({b for v in report["variants"].values() for b in v["by_20deg"]},
                  key=lambda s: float(s.split("..")[0]))
    print(f"\nAngle bias (deg) by true-angle bin; n per bin from '{names[0]}'")
    print(f"{'bin':>12} {'n':>5} " + " ".join(f"{n:>9}" for n in names))
    for b in bins:
        n = report["variants"][names[0]]["by_20deg"].get(b, {}).get("n", 0)
        cells = []
        for name in names:
            cell = report["variants"][name]["by_20deg"].get(b)
            cells.append(f"{cell['bias']:+9.1f}" if cell else f"{'-':>9}")
        print(f"{b:>12} {n:5d} " + " ".join(cells))
    for key, label, fmt in (("mae_deg", "MAE", "{:9.2f}"), ("retained_gain", "gain", "{:9.2f}"),
                            ("pck5", "PCK@5", "{:9.1%}"), ("over_30deg", ">30 deg", "{:9.1%}")):
        print(f"{label:>12} {'':5} " + " ".join(fmt.format(report["variants"][n][key]) for n in names))
    print("\nGATE " + ("PASSED" if report["passed"] else "FAILED"))
    for f in report["failures"]:
        print("  - " + f)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", type=Path, required=True, help="ONNX file or .pth checkpoint.")
    ap.add_argument("--dataset", type=Path, required=True, help="Real dataset of full-frame captures.")
    ap.add_argument("--splits", default="val,test",
                    help="Comma-separated RealCropDataset splits (default %(default)s; val is the "
                         "fine-tune's selection data, test the frozen holdout).")
    ap.add_argument("--max-bias", type=float, default=4.0, help="Max |bias| per 20-deg bin, deg.")
    ap.add_argument("--min-bin-n", type=int, default=20, help="Bins with fewer frames are not gated.")
    ap.add_argument("--min-gain", type=float, default=0.90, help="Min slope of predicted vs true angle.")
    ap.add_argument("--gate", default=",".join(GATED),
                    help="Comma-separated variants the gate is enforced on (default %(default)s; "
                         f"available: {', '.join(n for n, _ in VARIANTS)}).")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()

    gated = [g.strip() for g in args.gate.split(",") if g.strip()]
    unknown = [g for g in gated if g not in {n for n, _ in VARIANTS}]
    if unknown:
        raise SystemExit(f"unknown --gate variant(s): {unknown}")
    report = evaluate(args.model, args.dataset, [s.strip() for s in args.splits.split(",") if s.strip()],
                      args.max_bias, args.min_bin_n, args.min_gain, gated)
    print_table(report)
    if args.out:
        args.out.write_text(json.dumps(report, indent=2))
        print(f"wrote {args.out}")
    sys.exit(0 if report["passed"] else 1)


if __name__ == "__main__":
    main()
