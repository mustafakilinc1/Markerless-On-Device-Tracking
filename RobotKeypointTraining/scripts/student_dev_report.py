"""Teacher-versus-students DEVELOPMENT report (Quest 3 students, 2026-11-30).

Development data only: real v004_full VAL split (RealCropDataset split="val"; the frozen
HOLDOUT_SEED test windows are never built) under the crops the headset uses or the gate
probes, plus a fixed slice of synthetic v007 val. Raw network metrics - NOT fused hinge
error; Unity's fused replay is a separate, downstream measurement.

Per model x crop: keypoint PCK@3/5/10 (visible, input px), per-keypoint PCK@5, angle
MAE/bias/p95, the -90..-60 deg flexion slice (MAE, bias, n), presence accuracy and mean
presence on visible/hidden keypoints, heatmap peak distribution (per keypoint mean/p10/p50/p90
of max sigmoid on visible keypoints), uncertainty coverage (|err| <= 1 sigma / 2 sigma, mean
sigma), and agreement with the teacher on identical inputs.

    python scripts/student_dev_report.py --teacher exports/ft_016_epoch1/fine_tuned.pth \
        --model ft_017=runs/ft_017/checkpoints/fine_tuned.pth --model ft_017_ep3=runs/ft_017/checkpoints/ft_epoch003.pth \
        --out analysis/student_prep/dev_report
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

sys.path.insert(0, str(Path(__file__).resolve().parent))
import training_common as tc  # noqa: E402
from dataset import KeypointHeatmapDataset, RealCropDataset  # noqa: E402

CROPS = {"recorded": None, "full": "full", "arc": "arc", "tracked1.5": ("tracked", 1.5, 10.0)}
SLICE = (-90.0, -60.0)


def sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load(p: Path, device):
    st = torch.load(p, map_location="cpu", weights_only=True)
    return tc.load_for_export(st, int(st["head.3.weight"].shape[0])).to(device).eval()


@torch.no_grad()
def collect(model, loader, device):
    keys = ("keypoints", "angle", "angle_log_sigma", "presence_logits")
    out = {k: [] for k in keys}
    out["peak"] = []
    gt = {"keypoints": [], "visible": [], "angle": []}
    for b in loader:
        b = tc.to_device(b, device)
        o = tc.run_model(model, b)
        for k in keys:
            out[k].append(o[k].float().cpu())
        out["peak"].append(o["heatmaps"].float().flatten(2).amax(-1).cpu())
        for k in gt:
            gt[k].append(b[k].float().cpu())
    return ({k: torch.cat(v) for k, v in out.items()}, {k: torch.cat(v) for k, v in gt.items()})


def metrics(o, g, t=None) -> dict:
    px = 192 / 2.0 * 47 / 48
    d = (o["keypoints"] - g["keypoints"]).norm(dim=-1) * px
    vis = g["visible"] > 0.5
    dv = d[vis]
    err = (o["angle"].squeeze(-1) - g["angle"]) * 180
    a = g["angle"] * 180
    sig = o["angle_log_sigma"].squeeze(-1).exp() * 180
    pres = torch.sigmoid(o["presence_logits"])
    m = {"n": int(len(a)),
         **{f"pck{k}": float((dv < k).float().mean()) for k in (3, 5, 10)},
         "mean_px_error": float(dv.mean()),
         "per_keypoint_pck5": [float((d[vis[:, k], k] < 5).float().mean()) if vis[:, k].any() else None
                               for k in range(d.shape[1])],
         "angle_mae_deg": float(err.abs().mean()), "angle_bias_deg": float(err.mean()),
         "angle_p95_deg": float(err.abs().quantile(0.95)),
         "presence_accuracy": float(((pres > 0.5) == vis).float().mean()),
         "presence_mean_visible": float(pres[vis].mean()) if vis.any() else None,
         "presence_mean_hidden": float(pres[~vis].mean()) if (~vis).any() else None,
         "sigma_mean_deg": float(sig.mean()), "sigma_median_deg": float(sig.median()),
         "within_1sigma": float((err.abs() <= sig).float().mean()),
         "within_2sigma": float((err.abs() <= 2 * sig).float().mean())}
    peaks = {}
    for k in range(o["peak"].shape[1]):
        pk = o["peak"][vis[:, k], k]
        if pk.numel():
            q = pk.quantile(torch.tensor([0.1, 0.5, 0.9]))
            peaks[f"kp{k}"] = {"mean": float(pk.mean()), "p10": float(q[0]), "p50": float(q[1]), "p90": float(q[2])}
    m["peak"] = peaks
    sl = (a >= SLICE[0]) & (a < SLICE[1])
    m["slice_-90_-60"] = {"n": int(sl.sum()),
                          "mae": float(err[sl].abs().mean()) if sl.any() else None,
                          "bias": float(err[sl].mean()) if sl.any() else None,
                          "pck5": float((d[sl][vis[sl]] < 5).float().mean()) if sl.any() else None}
    bins = {}
    for lo in range(-140, 1, 20):
        b = (a >= lo) & (a < lo + 20)
        if b.any():
            bins[f"{lo}..{lo + 20}"] = {"n": int(b.sum()), "mae": float(err[b].abs().mean()), "bias": float(err[b].mean())}
    m["angle_by_hinge"] = bins
    if t is not None:
        td = (o["keypoints"] - t["keypoints"]).norm(dim=-1) * px
        m["vs_teacher"] = {"kp_dist_px_mean": float(td[vis].mean()),
                           "angle_abs_diff_deg": float(((o["angle"] - t["angle"]) * 180).abs().mean()),
                           "sigma_ratio_median": float((o["angle_log_sigma"] - t["angle_log_sigma"]).exp().median()),
                           "presence_abs_diff": float((torch.sigmoid(o["presence_logits"]) -
                                                       torch.sigmoid(t["presence_logits"])).abs().mean())}
    return m


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", type=Path, required=True)
    ap.add_argument("--model", action="append", default=[], metavar="NAME=CKPT")
    ap.add_argument("--real-root", type=Path, default=Path("datasets/real/v004_full"))
    ap.add_argument("--synth-root", type=Path, default=Path("datasets/synthetic/v007"))
    ap.add_argument("--n-synth", type=int, default=4096)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models = {"teacher_ft_016_epoch1": args.teacher}
    for item in args.model:
        name, path = item.split("=", 1)
        models[name] = Path(path)
    kw = dict(input_size=192, heatmap_size=48, heatmap_sigma=1.5, return_dict=True, view_dim=8, augment=False)
    sets = {f"real_val/{c}": RealCropDataset(args.real_root, split="val", test_frac=0.15, crop_override=spec, **kw)
            for c, spec in CROPS.items()}
    syn = KeypointHeatmapDataset(args.synth_root, split="val", **kw)
    idx = np.linspace(0, len(syn) - 1, min(args.n_synth, len(syn))).round().astype(int)
    sets["synth_val"] = Subset(syn, idx.tolist())
    report = {"dev_data": {"real": str(args.real_root), "real_split": "val (frozen test never built)",
                           "real_val_n": len(sets["real_val/recorded"]),
                           "real_val_stems_sha256": hashlib.sha256("\n".join(
                               sets["real_val/recorded"].samples).encode()).hexdigest(),
                           "synth": str(args.synth_root), "synth_val_n": len(idx)},
              "models": {n: {"path": str(p), "sha256": sha(p)} for n, p in models.items()},
              "results": {}}
    loaded = {n: load(p, device) for n, p in models.items()}
    for sname, ds in sets.items():
        loader = DataLoader(ds, batch_size=64, shuffle=False, num_workers=8)
        t_out, g = collect(loaded["teacher_ft_016_epoch1"], loader, device)
        for n, m in loaded.items():
            o = t_out if n == "teacher_ft_016_epoch1" else collect(m, loader, device)[0]
            report["results"].setdefault(n, {})[sname] = metrics(o, g, None if n.startswith("teacher") else t_out)
        print(f"done {sname} (n={len(ds)})", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")

    lines = ["# Teacher vs students - development data (raw network metrics, not fused)\n",
             f"Real v004_full VAL split n={report['dev_data']['real_val_n']} (frozen test never built); "
             f"synthetic v007 val slice n={len(idx)}. Fused replay is measured separately in Unity.\n"]
    for sname in sets:
        lines += [f"\n## {sname}\n",
                  "| model | PCK@5 | tip/mid/hinge PCK@5 | angle MAE | bias | p95 | -90..-60 MAE (n) | pres acc | "
                  "peak mean tip/mid/hinge | in 1σ / 2σ | σ med | Δkp vs T px | Δangle vs T |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for n in models:
            r = report["results"][n][sname]
            pk = "/".join(f"{r['peak'][k]['mean']:.2f}" if k in r["peak"] else "-" for k in ("kp0", "kp1", "kp2"))
            pp = "/".join(f"{x * 100:.0f}" if x is not None else "-" for x in r["per_keypoint_pck5"])
            sl = r["slice_-90_-60"]
            vt = r.get("vs_teacher", {})
            lines.append(
                f"| {n} | {r['pck5'] * 100:.1f} | {pp} | {r['angle_mae_deg']:.2f} | {r['angle_bias_deg']:+.2f} | "
                f"{r['angle_p95_deg']:.1f} | {sl['mae'] if sl['mae'] is None else round(sl['mae'], 2)} ({sl['n']}) | "
                f"{r['presence_accuracy'] * 100:.1f} | {pk} | {r['within_1sigma'] * 100:.0f}/{r['within_2sigma'] * 100:.0f} | "
                f"{r['sigma_median_deg']:.1f} | {vt.get('kp_dist_px_mean', float('nan')):.2f} | "
                f"{vt.get('angle_abs_diff_deg', float('nan')):.2f} |")
    args.out.with_suffix(".md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
