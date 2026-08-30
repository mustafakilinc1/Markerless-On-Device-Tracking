"""
Score a checkpoint and decide whether it passes the release gate.

This is the only place the frozen real holdout is read. train.py and fine_tune.py
never touch it, so the number this prints is not a number anything was selected on —
which is what makes it usable as a stopping criterion across many loop iterations.

Usage:
    python scripts/evaluate.py --weights runs/ft_003/checkpoints/fine_tuned.pth \
                               --real-dir datasets/real/v001 \
                               --out runs/ft_003/metrics.json

    python scripts/evaluate.py --weights checkpoints/best.pth      # synthetic only

Writes metrics.json and exits 0 if every gate passes, 1 if any fails. The exit code
is the machine-readable verdict; the printed table is for the human.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))

import rkt_config
from model import KeypointHeatmapNet, load_inference_weights

REPO_ROOT = Path(__file__).resolve().parent.parent
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

INPUT_SIZE = 192
HEATMAP_SIZE = 48
HEATMAP_SIGMA = 1.5


def dsnt_coords(size):
    r = torch.linspace(-1.0, 1.0, size, device=DEVICE)
    gy, gx = torch.meshgrid(r, r, indexing="ij")
    return torch.stack([gx, gy], dim=-1)


COORDS = dsnt_coords(HEATMAP_SIZE)


def soft_argmax(hm, coords):
    B, K, H, W = hm.shape
    flat = hm.view(B, K, H * W)
    flat = flat / flat.sum(dim=-1, keepdim=True).clamp(min=1e-6)
    return flat @ coords.view(H * W, 2)


@torch.no_grad()
def score(model, loader, thresholds=(3.0, 5.0, 10.0)):
    """Per-keypoint and overall PCK at several thresholds, plus mean pixel error.

    PCK@5 alone hides which keypoint is failing. K0 (tip) converges last and is the
    usual culprit, so the per-keypoint breakdown is what tells the loop whether to
    change the data or the loss.
    """
    model.eval()
    scale = INPUT_SIZE / HEATMAP_SIZE
    dists = []
    peaks = []
    for imgs, hms in loader:
        imgs, hms = imgs.to(DEVICE), hms.to(DEVICE)
        pred = model(imgs)
        pk = soft_argmax(pred, COORDS)
        tk = soft_argmax(hms, COORDS)
        pk_px = (pk + 1) * 0.5 * (HEATMAP_SIZE - 1)
        tk_px = (tk + 1) * 0.5 * (HEATMAP_SIZE - 1)
        d = (pk_px - tk_px).pow(2).sum(-1).sqrt() * scale  # (B, K) in input px
        dists.append(d.cpu().numpy())
        # Peak height per keypoint: a confident model has sharp peaks. A model that is
        # "accurate" with peaks near 0 is flat, and the runtime confidence gate will
        # reject every detection on device even though PCK looks fine here.
        peaks.append(pred.amax(dim=(2, 3)).cpu().numpy())

    if not dists:
        return None

    d = np.concatenate(dists, axis=0)     # (N, K)
    p = np.concatenate(peaks, axis=0)     # (N, K)
    out = {
        "n_samples": int(d.shape[0]),
        "mean_px_error": float(d.mean()),
        "median_px_error": float(np.median(d)),
        "p90_px_error": float(np.percentile(d, 90)),
        "mean_peak": float(p.mean()),
        "min_mean_peak_per_kp": float(p.mean(axis=0).min()),
    }
    for t in thresholds:
        out[f"pck{int(t)}"] = float((d < t).mean())
    out["per_keypoint"] = [
        {
            "kp": k,
            "pck5": float((d[:, k] < 5.0).mean()),
            "mean_px_error": float(d[:, k].mean()),
            "mean_peak": float(p[:, k].mean()),
        }
        for k in range(d.shape[1])
    ]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True, type=Path,
                    help="Checkpoint to score, e.g. runs/ft_003/checkpoints/fine_tuned.pth")
    ap.add_argument("--real-dir", type=Path, default=None,
                    help="real_captures/ dir. Omit to score synthetic only.")
    ap.add_argument("--data-root", type=Path, default=None,
                    help="Synthetic dataset root (default: versioned dataset, then legacy data/).")
    ap.add_argument("--out", type=Path, default=None,
                    help="Where to write metrics.json (default: next to --weights)")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument("--test-frac", type=float, default=0.15)
    # Gate thresholds. Defaults are the loop's stopping criterion; override to
    # re-score an old run against a different bar.
    ap.add_argument("--gate-config", type=Path, default=None,
                    help="JSON file containing versioned gate thresholds.")
    ap.add_argument("--gate-holdout-pck5", type=float, default=None)
    ap.add_argument("--gate-synth-pck5", type=float, default=None)
    ap.add_argument("--gate-min-peak", type=float, default=None)
    ap.add_argument("--skip-synth", action="store_true",
                    help="Skip synthetic scoring (slow on 94k frames) when only the "
                         "holdout matters.")
    args = ap.parse_args()

    weights = args.weights if args.weights.is_absolute() else REPO_ROOT / args.weights
    if not weights.exists():
        print(f"ERROR: checkpoint not found: {weights}")
        sys.exit(2)

    from dataset import KeypointHeatmapDataset
    from fine_tune import RealCropDataset

    # K comes from the run that produced these weights.
    run_root = rkt_config.metadata_dir_for_checkpoint(weights)
    info_path = run_root / "run_info.json"
    num_keypoints = 3
    if info_path.exists():
        num_keypoints = json.load(open(info_path)).get("num_keypoints", 3)

    # predict_angle=False here too: the gate always scores the deployed heatmap-only
    # path, whether or not this checkpoint was trained with the auxiliary angle head.
    model = KeypointHeatmapNet(num_keypoints=num_keypoints, base_channels=32).to(DEVICE)
    load_inference_weights(model, torch.load(str(weights), map_location=DEVICE, weights_only=True))
    if torch.cuda.device_count() > 1:
        print(f"Using DataParallel across {torch.cuda.device_count()} GPUs")
        model = torch.nn.DataParallel(model)
    print(f"Scoring {weights}  (K={num_keypoints}, device={DEVICE})")

    data_root = (rkt_config.resolve_repo_path(args.data_root)
                 if args.data_root is not None else rkt_config.dataset_root({}))
    gate_config = {}
    if args.gate_config is not None:
        gate_path = rkt_config.resolve_repo_path(args.gate_config)
        with open(gate_path) as f:
            gate_config = json.load(f)
    gate_holdout_pck5 = (args.gate_holdout_pck5 if args.gate_holdout_pck5 is not None
                         else gate_config.get("real_holdout_pck5", 0.90))
    gate_synth_pck5 = (args.gate_synth_pck5 if args.gate_synth_pck5 is not None
                       else gate_config.get("synthetic_val_pck5", 0.85))
    gate_min_peak = (args.gate_min_peak if args.gate_min_peak is not None
                     else gate_config.get("min_keypoint_peak", 0.15))

    results = {
        "weights": str(weights),
        "sha256": None,
        "synthetic_data_root": str(data_root),
        "evaluation_protocol": gate_config.get("protocol_version", "legacy-defaults"),
    }
    from provenance import _sha256
    results["sha256"] = _sha256(weights)

    if not args.skip_synth:
        syn_val = KeypointHeatmapDataset(data_root, split="val", input_size=INPUT_SIZE,
                                         heatmap_size=HEATMAP_SIZE, heatmap_sigma=HEATMAP_SIGMA,
                                         augment=False)
        loader = DataLoader(syn_val, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.num_workers, pin_memory=True)
        results["synthetic_val"] = score(model, loader)
        # Record HOW the val set was carved, not just what it scored. Since the split
        # became group-wise, a synthetic_val number is only comparable to another one
        # taken under the same split — every pre-2026-08-26 metrics.json was scored on
        # a frame-level split whose val frames had near-duplicates in training.
        results["synthetic_val_split"] = dict(getattr(syn_val, "split_stats", {}),
                                              policy="group-wise")

    if args.real_dir is not None:
        real_dir = rkt_config.resolve_repo_path(args.real_dir)
        results["real_data_root"] = str(real_dir)
        holdout = RealCropDataset(real_dir, split="test", test_frac=args.test_frac, augment=False)
        loader = DataLoader(holdout, batch_size=args.batch_size, shuffle=False,
                            num_workers=min(4, args.num_workers), pin_memory=True)
        results["real_holdout"] = score(model, loader)

        real_val = RealCropDataset(real_dir, split="val", test_frac=args.test_frac, augment=False)
        loader = DataLoader(real_val, batch_size=args.batch_size, shuffle=False,
                            num_workers=min(4, args.num_workers), pin_memory=True)
        results["real_val"] = score(model, loader)

    # --- Gates ---
    gates = []

    def gate(name, value, op, threshold, note=""):
        if value is None:
            gates.append({"name": name, "status": "SKIP", "note": note})
            return
        ok = value >= threshold if op == ">=" else value <= threshold
        gates.append({"name": name, "status": "PASS" if ok else "FAIL",
                      "value": value, "threshold": threshold, "op": op, "note": note})

    holdout = results.get("real_holdout")
    synth = results.get("synthetic_val")

    gate("real_holdout_pck5", holdout["pck5"] if holdout else None, ">=",
         gate_holdout_pck5, "the number that decides shipping")
    gate("synthetic_val_pck5", synth["pck5"] if synth else None, ">=",
         gate_synth_pck5, "guards against catastrophic forgetting")
    # A model can hit PCK while predicting near-flat heatmaps; the device confidence
    # threshold would then reject everything. Check the weakest keypoint, not the mean.
    gate("min_keypoint_peak", (holdout or synth or {}).get("min_mean_peak_per_kp"), ">=",
         gate_min_peak, "weakest keypoint must still produce a usable peak")

    results["gates"] = gates
    results["passed"] = all(g["status"] != "FAIL" for g in gates)

    out = args.out or (run_root / "metrics.json")
    if not Path(out).is_absolute():
        out = REPO_ROOT / out
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump(results, f, indent=2)

    # --- Report ---
    print()
    for split in ("synthetic_val", "real_val", "real_holdout"):
        s = results.get(split)
        if not s:
            continue
        print(f"{split:>16s}: n={s['n_samples']:<6d} "
              f"PCK@3={s['pck3']:.1%} PCK@5={s['pck5']:.1%} PCK@10={s['pck10']:.1%} "
              f"| err mean={s['mean_px_error']:.2f}px p90={s['p90_px_error']:.2f}px "
              f"| peak={s['mean_peak']:.3f}")
        for kp in s["per_keypoint"]:
            print(f"{'':>18s}K{kp['kp']}: PCK@5={kp['pck5']:.1%} "
                  f"err={kp['mean_px_error']:.2f}px peak={kp['mean_peak']:.3f}")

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
