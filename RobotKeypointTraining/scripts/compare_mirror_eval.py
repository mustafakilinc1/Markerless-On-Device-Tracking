"""Score several checkpoints on the group-wise val split of several synthetic datasets that
share the same stems (e.g. v005 and its left-right mirror v006), keypoints AND angle head.

Keypoint error follows evaluate.py (gate-v002): soft-argmax of the predicted heatmap vs
soft-argmax of the rendered target heatmap, input pixels, visible keypoints only. Angle
error is |angle_head * 180 - hinge_angle_degrees|, binned by the true angle in 30-degree
bins. Also reports the mean signed x error (pred - target), which would expose a
systematic horizontal offset between a model and a label convention.

Usage:
  python scripts/compare_mirror_eval.py \
      --model synth_014=runs/synth_014/checkpoints/best.pth \
      --model synth_015=runs/synth_015/checkpoints/best.pth \
      --data v005=datasets/synthetic/v005 --data v006=datasets/synthetic/v006 \
      --out runs/synth_015/mirror_comparison.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dataset import KeypointHeatmapDataset  # noqa: E402
from model import KeypointHeatmapNet, angle_head_kind, angle_head_options  # noqa: E402

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
INPUT_SIZE, HEATMAP_SIZE, HEATMAP_SIGMA = 192, 48, 1.5
KP_NAMES = ["forearm_tip", "forearm_mid", "elbow_hinge"]


def soft_argmax_px(hm: torch.Tensor) -> torch.Tensor:
    r = torch.linspace(-1.0, 1.0, HEATMAP_SIZE, device=hm.device)
    gy, gx = torch.meshgrid(r, r, indexing="ij")
    coords = torch.stack([gx, gy], dim=-1).view(-1, 2)
    flat = hm.flatten(2)
    flat = flat / flat.sum(-1, keepdim=True).clamp(min=1e-6)
    norm = flat @ coords
    return (norm + 1) * 0.5 * (HEATMAP_SIZE - 1) * (INPUT_SIZE / HEATMAP_SIZE)


def load_model(path: Path) -> KeypointHeatmapNet:
    state = torch.load(path, map_location="cpu", weights_only=True)
    kind = angle_head_kind(state)
    if kind != "coordinate_conf":
        raise SystemExit(f"{path}: expected a coordinate_conf angle head, found {kind}")
    model = KeypointHeatmapNet(num_keypoints=3, base_channels=32, predict_angle=True,
                               heatmap_size=HEATMAP_SIZE, **angle_head_options(kind))
    model.load_state_dict(state, strict=True)
    return model.to(DEVICE).eval()


@torch.no_grad()
def predict(model, loader):
    dxy, vis, ang_pred, ang_true = [], [], [], []
    for imgs, hms, angle in loader:
        imgs, hms = imgs.to(DEVICE, non_blocking=True), hms.to(DEVICE, non_blocking=True)
        pred, angle_pred = model(imgs)
        dxy.append((soft_argmax_px(pred.float()) - soft_argmax_px(hms)).cpu().numpy())
        vis.append((hms.flatten(2).amax(-1) > 1e-3).cpu().numpy())
        ang_pred.append(angle_pred.squeeze(-1).float().cpu().numpy() * 180.0)
        ang_true.append(angle.numpy() * 180.0)
    return (np.concatenate(dxy), np.concatenate(vis),
            np.concatenate(ang_pred), np.concatenate(ang_true))


def summarise(dxy, vis, ang_pred, ang_true) -> dict:
    dist = np.linalg.norm(dxy, axis=-1)

    def kp_block(d, sx):
        return {"n": int(d.size), "median_px": float(np.median(d)),
                "p90_px": float(np.percentile(d, 90)), "pck5": float((d < 5).mean()),
                "pck8": float((d < 8).mean()), "mean_signed_dx_px": float(sx.mean())}

    out = {"n_frames": int(dist.shape[0]),
           "all_visible": kp_block(dist[vis], dxy[..., 0][vis]),
           "per_keypoint": {name: kp_block(dist[vis[:, k], k], dxy[vis[:, k], k, 0])
                            for k, name in enumerate(KP_NAMES)}}
    err = np.abs(ang_pred - ang_true)
    bins = {}
    lo = np.floor(ang_true / 30.0) * 30.0
    for b in np.unique(lo):
        m = lo == b
        bins[f"[{int(b)},{int(b) + 30})"] = {"n": int(m.sum()), "mae_deg": float(err[m].mean())}
    out["angle"] = {"mae_deg": float(err.mean()), "median_deg": float(np.median(err)),
                    "mean_signed_deg": float((ang_pred - ang_true).mean()),
                    "mae_tip_visible_deg": float(err[vis[:, 0]].mean()) if vis[:, 0].any() else None,
                    "mae_tip_hidden_deg": float(err[~vis[:, 0]].mean()) if (~vis[:, 0]).any() else None,
                    "bins_30deg": bins}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", action="append", required=True, metavar="NAME=CKPT")
    ap.add_argument("--data", action="append", required=True, metavar="NAME=ROOT")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--num-workers", type=int, default=8)
    args = ap.parse_args()

    datasets, val_stems = {}, None
    for spec in args.data:
        name, root = spec.split("=", 1)
        ds = KeypointHeatmapDataset(root, split="val", input_size=INPUT_SIZE,
                                    heatmap_size=HEATMAP_SIZE, heatmap_sigma=HEATMAP_SIGMA,
                                    augment=False, return_angle=True)
        if val_stems is None:
            val_stems = ds.samples
        elif ds.samples != val_stems:
            raise SystemExit(f"{name}: val stems differ from the first dataset's")
        datasets[name] = ds
    print(f"[compare] {len(val_stems)} identical val stems across {list(datasets)}", flush=True)

    results = {"val_frames": len(val_stems), "models": {}, "data": dict(
        s.split("=", 1) for s in args.data)}
    raw = {}
    for spec in args.model:
        name, ckpt = spec.split("=", 1)
        model = load_model(Path(ckpt))
        results["models"][name] = {"weights": ckpt, "scores": {}}
        for dname, ds in datasets.items():
            loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                                num_workers=args.num_workers, pin_memory=True)
            arrays = predict(model, loader)
            raw[f"{name}__{dname}"] = arrays
            s = summarise(*arrays)
            results["models"][name]["scores"][dname] = s
            a = s["all_visible"]
            print(f"[compare] {name} on {dname}: PCK@5 {a['pck5']:.2%} PCK@8 {a['pck8']:.2%} "
                  f"median {a['median_px']:.2f}px p90 {a['p90_px']:.2f}px "
                  f"dx {a['mean_signed_dx_px']:+.2f}px angle MAE {s['angle']['mae_deg']:.2f}deg",
                  flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2) + "\n")
    np.savez_compressed(args.out.with_suffix(".npz"), stems=np.array(val_stems),
                        **{f"{k}__{f}": v for k, arrs in raw.items()
                           for f, v in zip(("dxy", "vis", "angle_pred", "angle_true"), arrs)})
    print(f"[compare] wrote {args.out}")


if __name__ == "__main__":
    main()
