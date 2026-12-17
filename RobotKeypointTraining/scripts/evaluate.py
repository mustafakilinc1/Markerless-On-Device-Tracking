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
    """Per-keypoint and overall PCK at several thresholds, plus pixel error, peak height
    and, for angle models, angle error against the label (BLE on real frames).

    Scored on VISIBLE keypoints against the LABEL position, using the model's own
    in-graph decode (keypoints_norm on device). A hidden keypoint has no location; the
    pre-10/14 scorer compared it with the crop centre. pck5_all_keypoints_legacy keeps
    that old definition for comparison with old metrics.json files only.
    """
    model.eval()
    span = INPUT_SIZE / 2.0 * (HEATMAP_SIZE - 1) / HEATMAP_SIZE   # [-1,1] -> input px
    dists, peaks, visible, ang_err, ang_true, sig = [], [], [], [], [], []
    for batch in loader:
        view = batch["view"].to(DEVICE) if batch["view"].shape[-1] else None
        out = model.forward_all(batch["image"].to(DEVICE), view)
        d = (out["keypoints"].float().cpu() - batch["keypoints"]).norm(dim=-1) * span
        dists.append(d.numpy())
        visible.append((batch["visible"] > 0.5).numpy())
        # Peak height per keypoint: a model "accurate" with near-flat peaks would be
        # rejected by the device confidence gate even though PCK looks fine here.
        peaks.append(out["heatmaps"].flatten(2).amax(dim=-1).float().cpu().numpy())
        if "angle" in out:
            ang_err.append((out["angle"].squeeze(-1).float().cpu() - batch["angle"]).numpy() * 180)
            ang_true.append(batch["angle"].numpy() * 180)
            if "angle_log_sigma" in out:
                sig.append(out["angle_log_sigma"].squeeze(-1).exp().float().cpu().numpy() * 180)

    if not dists:
        return None
    d = np.concatenate(dists, axis=0)     # (N, K)
    p = np.concatenate(peaks, axis=0)     # (N, K)
    v = np.concatenate(visible, axis=0)   # (N, K) bool
    dv = d[v]
    if dv.size == 0:
        return None

    def kp_stats(k):
        dk, pk_ = d[v[:, k], k], p[v[:, k], k]
        if dk.size == 0:
            return {"kp": k, "visible_fraction": 0.0, "pck5": None,
                    "mean_px_error": None, "mean_peak": None}
        return {"kp": k, "visible_fraction": float(v[:, k].mean()),
                "pck5": float((dk < 5.0).mean()), "mean_px_error": float(dk.mean()),
                "mean_peak": float(pk_.mean())}

    per_kp = [kp_stats(k) for k in range(d.shape[1])]
    kp_peaks = [s["mean_peak"] for s in per_kp if s["mean_peak"] is not None]
    out = {
        "n_samples": int(d.shape[0]),
        "metric_scope": "visible_keypoints_vs_label",
        "visible_fraction": float(v.mean()),
        "mean_px_error": float(dv.mean()),
        "median_px_error": float(np.median(dv)),
        "p90_px_error": float(np.percentile(dv, 90)),
        "mean_peak": float(p[v].mean()),
        "min_mean_peak_per_kp": float(min(kp_peaks)),
        "pck5_all_keypoints_legacy": float((d < 5.0).mean()),
    }
    for t in thresholds:
        out[f"pck{int(t)}"] = float((dv < t).mean())
    out["per_keypoint"] = per_kp
    if ang_err:
        e = np.concatenate(ang_err)
        a = np.concatenate(ang_true)
        out["angle_mae_deg"] = float(np.abs(e).mean())
        out["angle_bias_deg"] = float(e.mean())
        out["angle_p95_deg"] = float(np.percentile(np.abs(e), 95))
        bins = {}
        for lo in range(-140, 1, 20):
            m = (a >= lo) & (a < lo + 20)
            if m.any():
                bins[f"{lo}..{lo + 20}"] = {"n": int(m.sum()), "mae": float(np.abs(e[m]).mean()),
                                           "bias": float(e[m].mean())}
        out["angle_by_hinge"] = bins
        if sig:
            s_ = np.concatenate(sig)
            out["angle_sigma_mean_deg"] = float(s_.mean())
            out["angle_within_1sigma"] = float((np.abs(e) <= s_).mean())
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

    from dataset import KeypointHeatmapDataset, RealCropDataset
    import training_common as tc

    # K comes from the run that produced these weights.
    run_root = rkt_config.metadata_dir_for_checkpoint(weights)
    info_path = run_root / "run_info.json"
    num_keypoints = 3
    if info_path.exists():
        num_keypoints = json.load(open(info_path)).get("num_keypoints", 3)

    # The exact trained architecture, every head included: the keypoints scored are the
    # in-graph decode the device reads as keypoints_norm.
    state = torch.load(str(weights), map_location="cpu", weights_only=True)
    num_keypoints = int(state["head.3.weight"].shape[0])
    model = tc.load_for_export(state, num_keypoints).to(DEVICE)
    ds_kw = dict(augment=False, return_dict=True, view_dim=model.view_dim)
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
    # Optional (gate configs from 10/14 on): angle error vs BLE on the real holdout.
    gate_holdout_angle = gate_config.get("real_holdout_angle_mae_deg")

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
                                         **ds_kw)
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
        holdout = RealCropDataset(real_dir, split="test", test_frac=args.test_frac, **ds_kw)
        loader = DataLoader(holdout, batch_size=args.batch_size, shuffle=False,
                            num_workers=min(4, args.num_workers), pin_memory=True)
        results["real_holdout"] = score(model, loader)

        real_val = RealCropDataset(real_dir, split="val", test_frac=args.test_frac, **ds_kw)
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
    if gate_holdout_angle is not None:
        gate("real_holdout_angle_mae_deg", (holdout or {}).get("angle_mae_deg"), "<=",
             gate_holdout_angle, "angle vs BLE on frames nothing was selected on")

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
              f"| peak={s['mean_peak']:.3f} | legacy all-kp PCK@5={s['pck5_all_keypoints_legacy']:.1%}"
              + (f" | angle MAE={s['angle_mae_deg']:.2f}deg bias={s['angle_bias_deg']:+.2f}"
                 if "angle_mae_deg" in s else ""))
        for kp in s["per_keypoint"]:
            if kp["pck5"] is None:
                print(f"{'':>18s}K{kp['kp']}: never visible")
                continue
            print(f"{'':>18s}K{kp['kp']}: visible={kp['visible_fraction']:.1%} "
                  f"PCK@5={kp['pck5']:.1%} err={kp['mean_px_error']:.2f}px "
                  f"peak={kp['mean_peak']:.3f}")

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
