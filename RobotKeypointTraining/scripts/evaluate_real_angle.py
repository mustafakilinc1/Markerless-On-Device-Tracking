"""
Score the angle head against real BLE ground truth — the metric that would have
caught the sim-to-real failure that PCK and synthetic val MAE both missed.

WHY THIS EXISTS
---------------
synth_009 scored 94.3% PCK@5 and 4.36 deg synthetic val MAE, and missed by 22.6 deg
against BLE truth on device. Those are not contradictory numbers; they measure
different things, and neither of the first two measures the thing that broke.

What broke is RANGE. The generator sampled hinge angles over a 34 deg window
(-103.2 to -68.8) while the arm operates across 132 deg (0 to -132.4). The median
real frame, at -63.3 deg, sits outside the trained window entirely. A regressor
asked to extrapolate ~4x beyond its support does not fail loudly — it returns
COMPRESSED output, pulled toward the middle of what it saw. The device fit was
theta_hat = -0.308 * theta - 42.0: only 31% of the true angular variation survives.

PCK is structurally blind to that: it asks whether keypoints land within N pixels,
which stays true while the angle is systematically shrunk. So the primary number
here is not error, it is RETAINED GAIN — the slope of predicted vs. true angle.
1.00 means the full dynamic range survives; 0.31 means two thirds of it is gone.

The per-decile breakdown is the other half. An overall MAE can pass while the
model is accurate only mid-range and hopeless at the extremes, which is exactly the
shape of a range-truncation failure, so every decile must clear its own bar.

The real-v002 set makes this possible at all: all 3,230 labels carry
hinge_source="ble" with hinge_age_seconds ~ 0.016 — dense, accurate, already
collected angle ground truth on real passthrough frames.

Usage:
    python scripts/evaluate_real_angle.py \
        --weights runs/synth_009/checkpoints/best_pck.pth \
        --real-dir datasets/real/v002 \
        --train-labels datasets/synthetic/v003-500k-calibrated/labels \
        --split all \
        --out runs/synth_009/real_angle_metrics.json

Exit code 0 if every gate passes, 1 if any fails, 2 on a setup error.
"""

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))

import rkt_config
from model import KeypointHeatmapNet, angle_head_kind, load_inference_weights

REPO_ROOT = Path(__file__).resolve().parent.parent
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

INPUT_SIZE = 192
HEATMAP_SIZE = 48
HEATMAP_SIGMA = 1.5

# Gate defaults. See the module docstring for why these three and not PCK.
GATE_RETAINED_GAIN = 0.85       # measured on synth_009 today: 0.308
GATE_MAE_DEG = 8.0              # overall
GATE_DECILE_MAE_DEG = 12.0      # every decile, so mid-range accuracy cannot carry it
GATE_MIN_DECILE_SUPPORT = 0.03  # of training frames, per decile of the REAL range

# Labels older than this no longer describe the same pose as the frame.
MAX_HINGE_AGE_SEC = 0.2


def load_angle_model(weights: Path, num_keypoints: int):
    """Build the model WITH its angle head and refuse to score a random one.

    load_inference_weights deliberately tolerates a missing angle_head so the
    heatmap-only deployed path can be scored from an angle-trained checkpoint. Here
    that tolerance is a hazard: a checkpoint without angle_head.* would load
    silently and this script would then report the retained gain of freshly
    initialised weights.
    """
    state = torch.load(str(weights), map_location=DEVICE, weights_only=True)
    kind = angle_head_kind(state)
    if kind == "none":
        raise SystemExit(
            f"ERROR: {weights} has no angle_head.* parameters, so it was trained "
            f"without the angle head and has no angle to score. Train with "
            f"predict_angle=True, or score this checkpoint with evaluate.py instead."
        )
    # Build the head the checkpoint was actually trained with, so pre-existing
    # pooled-head runs (synth_007 / synth_009 / ft_010) can be re-scored under this
    # protocol and compared against coordinate-head runs on the same axis.
    model = KeypointHeatmapNet(num_keypoints=num_keypoints, base_channels=32,
                               predict_angle=True,
                               coordinate_angle_head=(kind == "coordinate")).to(DEVICE)
    load_inference_weights(model, state)
    model.eval()
    print(f"  angle head: {kind}")
    return model, kind


def ble_truth_stems(labels_dir: Path):
    """Stems whose label carries usable BLE angle ground truth, and their angles."""
    angles, rejected = {}, {"not_ble": 0, "stale": 0, "no_angle": 0}
    for path in sorted(labels_dir.glob("*.json")):
        try:
            meta = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        if meta.get("hinge_source") != "ble":
            rejected["not_ble"] += 1
            continue
        age = meta.get("hinge_age_seconds")
        if age is not None and abs(float(age)) > MAX_HINGE_AGE_SEC:
            rejected["stale"] += 1
            continue
        angle = meta.get("hinge_angle_degrees")
        if angle is None:
            rejected["no_angle"] += 1
            continue
        angles[path.stem] = float(angle)
    return angles, rejected


@torch.no_grad()
def predict_angles(model, loader):
    """Return (pred_deg, true_deg) over the loader, in label degrees."""
    preds, trues = [], []
    for batch in loader:
        imgs, _hms, angle_norm = batch[0], batch[1], batch[-1]
        imgs = imgs.to(DEVICE)
        _out, angle = model(imgs)
        preds.append(angle.squeeze(-1).float().cpu().numpy() * 180.0)
        trues.append(angle_norm.float().numpy() * 180.0)
    if not preds:
        return np.empty(0), np.empty(0)
    return np.concatenate(preds), np.concatenate(trues)


def training_support(train_labels_dir: Path, edges, max_labels: int, seed: int = 42):
    """Fraction of training frames falling in each real-range decile.

    This is a coverage assertion on the DATASET, independent of any model: it is
    what turns "the model is bad at extension" into "the model was never shown
    extension". Sampling is capped because a 500k label directory is a slow read
    and the histogram converges long before then.
    """
    paths = sorted(train_labels_dir.glob("*.json"))
    if not paths:
        return None
    sampled = paths
    if len(paths) > max_labels:
        sampled = random.Random(seed).sample(paths, max_labels)

    angles = []
    for path in sampled:
        try:
            meta = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        value = meta.get("hinge_angle_degrees")
        if value is not None:
            angles.append(float(value))
    if not angles:
        return None

    angles = np.asarray(angles)
    counts, _ = np.histogram(angles, bins=edges)
    return {
        "n_labels_total": len(paths),
        "n_labels_sampled": len(angles),
        "fractions": (counts / len(angles)).tolist(),
        "min_deg": float(angles.min()),
        "max_deg": float(angles.max()),
        # Coverage of the REAL operating range spanned by `edges`.
        "range_covered_fraction": float(
            (min(angles.max(), edges[-1]) - max(angles.min(), edges[0]))
            / (edges[-1] - edges[0])
        ),
    }


def analyse(pred_deg, true_deg, n_deciles: int):
    slope, intercept = np.polyfit(true_deg, pred_deg, 1)

    # The plan's fit was theta_hat = -0.308 * theta - 42.0, i.e. a NEGATIVE slope:
    # the device convention was inverted relative to the labels. Take the magnitude
    # as the retained gain so the number stays comparable across both conventions,
    # but keep the sign as its own reported fact — an anti-correlated model must
    # never quietly pass a gain gate.
    retained_gain = float(abs(slope))
    sign_inverted = bool(slope < 0)

    errors = np.abs(pred_deg - true_deg)
    # Scatter around the best-fit line, i.e. the error that would remain if the
    # shrinkage were corrected by an affine recalibration. Large gap between this
    # and mae => the failure is systematic range compression, not noise.
    residual = pred_deg - (slope * true_deg + intercept)

    edges = np.quantile(true_deg, np.linspace(0.0, 1.0, n_deciles + 1))
    edges[0] -= 1e-6
    edges[-1] += 1e-6
    bins = np.clip(np.digitize(true_deg, edges[1:-1]), 0, n_deciles - 1)

    deciles = []
    for b in range(n_deciles):
        mask = bins == b
        if not mask.any():
            deciles.append({"bin": b, "lo_deg": float(edges[b]), "hi_deg": float(edges[b + 1]),
                            "n": 0, "mae_deg": None, "bias_deg": None})
            continue
        deciles.append({
            "bin": b,
            "lo_deg": float(edges[b]),
            "hi_deg": float(edges[b + 1]),
            "n": int(mask.sum()),
            "mae_deg": float(errors[mask].mean()),
            "bias_deg": float((pred_deg[mask] - true_deg[mask]).mean()),
        })

    return {
        "n": int(true_deg.size),
        "slope": float(slope),
        "intercept_deg": float(intercept),
        "retained_gain": retained_gain,
        "sign_inverted": sign_inverted,
        "mae_deg": float(errors.mean()),
        "median_abs_err_deg": float(np.median(errors)),
        "p90_abs_err_deg": float(np.percentile(errors, 90)),
        "bias_deg": float((pred_deg - true_deg).mean()),
        "residual_std_deg": float(residual.std()),
        "true_range_deg": [float(true_deg.min()), float(true_deg.max())],
        "pred_range_deg": [float(pred_deg.min()), float(pred_deg.max())],
        "deciles": deciles,
    }, edges


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True, type=Path)
    ap.add_argument("--real-dir", required=True, type=Path,
                    help="Real capture root, e.g. datasets/real/v002")
    ap.add_argument("--train-labels", type=Path, default=None,
                    help="Training dataset labels/ dir, for the per-decile support check.")
    ap.add_argument("--split", default="test", choices=("test", "val", "train", "all"),
                    help="'test' is the frozen holdout and is the only honest choice for a "
                         "fine-tuned model. 'all' is valid for a synthetic-only run, which "
                         "has never seen any real frame.")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--test-frac", type=float, default=0.15)
    ap.add_argument("--deciles", type=int, default=10)
    ap.add_argument("--max-train-labels", type=int, default=50000,
                    help="Cap on labels read for the training-support histogram.")
    ap.add_argument("--gate-retained-gain", type=float, default=GATE_RETAINED_GAIN)
    ap.add_argument("--gate-mae", type=float, default=GATE_MAE_DEG)
    ap.add_argument("--gate-decile-mae", type=float, default=GATE_DECILE_MAE_DEG)
    ap.add_argument("--gate-min-decile-support", type=float, default=GATE_MIN_DECILE_SUPPORT)
    ap.add_argument("--allow-sign-flip", action="store_true",
                    help="Treat an anti-correlated fit as acceptable. Off by default: a "
                         "negative slope means the model tracks the arm BACKWARDS.")
    args = ap.parse_args()

    weights = args.weights if args.weights.is_absolute() else REPO_ROOT / args.weights
    if not weights.exists():
        print(f"ERROR: checkpoint not found: {weights}")
        sys.exit(2)

    real_dir = rkt_config.resolve_repo_path(args.real_dir)
    labels_dir = real_dir / "labels"
    if not labels_dir.is_dir():
        print(f"ERROR: no labels/ under {real_dir}")
        sys.exit(2)

    truth, rejected = ble_truth_stems(labels_dir)
    if not truth:
        print(f"ERROR: no BLE-sourced labels under {labels_dir} "
              f"(rejected: {rejected}). This gate needs hinge_source='ble'.")
        sys.exit(2)

    run_root = rkt_config.metadata_dir_for_checkpoint(weights)
    info_path = run_root / "run_info.json"
    num_keypoints = 3
    if info_path.exists():
        num_keypoints = json.load(open(info_path)).get("num_keypoints", 3)

    print(f"Scoring angle head of {weights}  (K={num_keypoints}, device={DEVICE})")
    model, head_kind = load_angle_model(weights, num_keypoints)

    from fine_tune import RealCropDataset

    def build(split):
        ds = RealCropDataset(real_dir, split=split, test_frac=args.test_frac,
                             augment=False, return_angle=True)
        # Keep only frames with usable BLE truth. Filtering the stem list is enough:
        # __getitem__ indexes straight into it.
        ds.samples = [s for s in ds.samples if s in truth]
        return ds

    splits = ("test", "val", "train") if args.split == "all" else (args.split,)
    datasets = [d for d in (build(s) for s in splits) if len(d) > 0]
    if not datasets:
        print("ERROR: no frames with BLE truth in the requested split.")
        sys.exit(2)
    dataset = datasets[0] if len(datasets) == 1 else torch.utils.data.ConcatDataset(datasets)

    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers, pin_memory=True)
    pred_deg, true_deg = predict_angles(model, loader)
    if true_deg.size < 2:
        print("ERROR: fewer than 2 scored frames; cannot fit a slope.")
        sys.exit(2)

    stats, edges = analyse(pred_deg, true_deg, args.deciles)

    results = {
        "weights": str(weights),
        "real_data_root": str(real_dir),
        "split": args.split,
        "n_ble_labels": len(truth),
        "ble_label_rejections": rejected,
        "angle_head": head_kind,
        "evaluation_protocol": "real-angle-gain-v001",
        "real_angle": stats,
    }

    support = None
    if args.train_labels is not None:
        train_labels = rkt_config.resolve_repo_path(args.train_labels)
        support = training_support(train_labels, edges, args.max_train_labels)
        results["training_support"] = support
        if support is not None:
            results["training_support"]["decile_edges_deg"] = [float(e) for e in edges]
            for d, frac in zip(stats["deciles"], support["fractions"]):
                d["train_support_fraction"] = float(frac)

    # --- Gates ---
    gates = []

    def gate(name, value, op, threshold, note=""):
        if value is None:
            gates.append({"name": name, "status": "SKIP", "note": note})
            return
        ok = value >= threshold if op == ">=" else value <= threshold
        gates.append({"name": name, "status": "PASS" if ok else "FAIL", "value": float(value),
                      "threshold": float(threshold), "op": op, "note": note})

    gate("retained_gain", stats["retained_gain"], ">=", args.gate_retained_gain,
         "the primary number: slope of predicted vs true angle, 1.0 = full range survives")
    gate("real_angle_mae_deg", stats["mae_deg"], "<=", args.gate_mae,
         "overall error against BLE truth")

    scored = [d for d in stats["deciles"] if d["mae_deg"] is not None]
    worst = max(scored, key=lambda d: d["mae_deg"]) if scored else None
    gate("worst_decile_mae_deg", worst["mae_deg"] if worst else None, "<=",
         args.gate_decile_mae,
         "stops a model that is only accurate mid-range from passing on the average")

    if support is not None:
        gate("min_training_support_fraction", min(support["fractions"]), ">=",
             args.gate_min_decile_support,
             "coverage assertion on the DATASET: no decile of the real range starved")
    else:
        gates.append({"name": "min_training_support_fraction", "status": "SKIP",
                      "note": "pass --train-labels to check dataset coverage"})

    if not args.allow_sign_flip:
        gates.append({
            "name": "sign_agreement",
            "status": "FAIL" if stats["sign_inverted"] else "PASS",
            "value": stats["slope"], "threshold": 0.0, "op": ">=",
            "note": "a negative slope means the model tracks the arm backwards",
        })

    results["gates"] = gates
    results["passed"] = all(g["status"] != "FAIL" for g in gates)

    out = args.out or (run_root / "real_angle_metrics.json")
    if not Path(out).is_absolute():
        out = REPO_ROOT / out
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(results, indent=2))

    # --- Report ---
    print()
    print(f"  n = {stats['n']} frames with BLE truth   "
          f"(rejected: {rejected})")
    print(f"  fit:  pred = {stats['slope']:+.3f} * true {stats['intercept_deg']:+.1f} deg")
    print(f"  RETAINED GAIN = {stats['retained_gain']:.3f}"
          f"{'   [SIGN INVERTED]' if stats['sign_inverted'] else ''}")
    print(f"  MAE = {stats['mae_deg']:.2f} deg   median = {stats['median_abs_err_deg']:.2f}   "
          f"p90 = {stats['p90_abs_err_deg']:.2f}   bias = {stats['bias_deg']:+.2f}")
    print(f"  scatter around the fit = {stats['residual_std_deg']:.2f} deg "
          f"(the part an affine recalibration could NOT fix)")
    print(f"  true range {stats['true_range_deg'][0]:.1f} .. {stats['true_range_deg'][1]:.1f} deg"
          f"   -> pred range {stats['pred_range_deg'][0]:.1f} .. "
          f"{stats['pred_range_deg'][1]:.1f} deg")
    print()
    header = f"  {'decile':>16s}  {'n':>6s}  {'MAE':>8s}  {'bias':>8s}"
    if support is not None:
        header += f"  {'train %':>8s}"
    print(header)
    for d in stats["deciles"]:
        rng = f"{d['lo_deg']:7.1f}..{d['hi_deg']:6.1f}"
        mae = f"{d['mae_deg']:8.2f}" if d["mae_deg"] is not None else f"{'-':>8s}"
        bias = f"{d['bias_deg']:+8.2f}" if d["bias_deg"] is not None else f"{'-':>8s}"
        line = f"  {rng:>16s}  {d['n']:6d}  {mae}  {bias}"
        if "train_support_fraction" in d:
            line += f"  {d['train_support_fraction']:7.2%}"
        print(line)

    if support is not None:
        print(f"\n  training labels span {support['min_deg']:.1f} .. {support['max_deg']:.1f} deg "
              f"= {support['range_covered_fraction']:.0%} of the real operating range "
              f"(n={support['n_labels_sampled']} of {support['n_labels_total']} sampled)")

    print()
    for g in gates:
        if g["status"] == "SKIP":
            print(f"  [SKIP] {g['name']}  ({g['note']})")
        else:
            print(f"  [{g['status']}] {g['name']}: {g['value']:.4f} {g['op']} {g['threshold']:.4f}")

    print(f"\nWrote {out}")
    print("GATE: PASS" if results["passed"] else "GATE: FAIL")
    sys.exit(0 if results["passed"] else 1)


if __name__ == "__main__":
    main()
