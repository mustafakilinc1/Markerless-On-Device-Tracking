"""Merge compare_mirror_eval.py outputs into one Markdown report plus training curves.

Usage:
  python scripts/report_mirror_comparison.py runs/mirror_comparison/synth_014.json \
      runs/mirror_comparison/synth_015.json --runs synth_014 synth_015 \
      --out runs/mirror_comparison/REPORT.md
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

COLOURS = ["#2a78d6", "#eb6834"]
STYLES = ["-", "--"]
KPS = ["forearm_tip", "forearm_mid", "elbow_hinge"]


def curves(runs: list[str], out: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), constrained_layout=True)
    panels = [("val_loss", "Loss (solid val, dotted train)"), ("val_pck5", "Val PCK@5 (visible kp)"),
              ("val_angle_mae_deg", "Val angle MAE (deg)")]
    for i, run in enumerate(runs):
        h = json.loads(Path(f"runs/{run}/run_info.json").read_text())["history"]
        for ax, (key, title) in zip(axes, panels):
            y = [v * 100 for v in h[key]] if key == "val_pck5" else h[key]
            ax.plot(h["epoch"], y, STYLES[i], color=COLOURS[i], lw=2, label=run)
            if key == "val_loss":
                ax.plot(h["epoch"], h["train_loss"], ":", color=COLOURS[i], lw=1.5,
                        label=f"{run} train")
    for ax, (_, title) in zip(axes, panels):
        ax.set_title(title, fontsize=10, loc="left")
        ax.set_xlabel("epoch")
        ax.grid(alpha=0.25, lw=0.6)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].set_yscale("log")
    axes[0].legend(fontsize=8, frameon=False)
    fig.savefig(out, dpi=130)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("results", type=Path, nargs="+")
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    models, n_val = {}, set()
    for path in args.results:
        r = json.loads(path.read_text())
        n_val.add(r["val_frames"])
        models.update(r["models"])
    if len(n_val) != 1:
        raise SystemExit(f"result files scored different val sets: {n_val}")

    lines = [f"# Mirror comparison: {' vs '.join(models)}", "",
             f"Group-wise val split, {n_val.pop()} frames, identical stems in v005 (unmirrored) "
             "and v006 (mirrored). Keypoint metrics: visible keypoints only, input px "
             "(evaluate.py method). Angle: angle head x180 vs hinge_angle_degrees.", "",
             "## Keypoints", "",
             "| model | val images | keypoint | n | median px | p90 px | PCK@5 | PCK@8 | mean signed dx px |",
             "|---|---|---|---:|---:|---:|---:|---:|---:|"]
    for m, entry in models.items():
        for d, s in entry["scores"].items():
            for kp, b in [("all", s["all_visible"])] + [(k, s["per_keypoint"][k]) for k in KPS]:
                lines.append(f"| {m} | {d} | {kp} | {b['n']} | {b['median_px']:.2f} | "
                             f"{b['p90_px']:.2f} | {b['pck5']:.2%} | {b['pck8']:.2%} | "
                             f"{b['mean_signed_dx_px']:+.2f} |")
    bins = sorted({b for e in models.values() for s in e["scores"].values()
                   for b in s["angle"]["bins_30deg"]}, key=lambda b: int(b[1:].split(",")[0]))
    lines += ["", "## Angle MAE (deg)", "",
              "| model | val images | overall | tip visible | tip hidden | " + " | ".join(bins) + " |",
              "|---|---|---:|---:|---:|" + "---:|" * len(bins)]
    for m, entry in models.items():
        for d, s in entry["scores"].items():
            a = s["angle"]
            cells = [f"{a['bins_30deg'][b]['mae_deg']:.2f}" if b in a["bins_30deg"] else "-"
                     for b in bins]
            lines.append(f"| {m} | {d} | {a['mae_deg']:.2f} | {a['mae_tip_visible_deg']:.2f} | "
                         f"{a['mae_tip_hidden_deg']:.2f} | " + " | ".join(cells) + " |")
    first = next(iter(models.values()))["scores"]
    any_d = next(iter(first.values()))
    lines += ["", "Frames per hinge bin: " + ", ".join(
        f"{b} {any_d['angle']['bins_30deg'][b]['n']}" for b in bins if b in any_d['angle']['bins_30deg'])]

    plot = args.out.with_name("training_curves.png")
    curves(args.runs, plot)
    lines += ["", "## Training curves", "", f"![training curves]({plot.name})", ""]
    for run in args.runs:
        check = Path(f"runs/{run}/artifacts/model.check.json")
        if not check.exists():
            check = args.out.parent / f"{run}_onnx_check.json"
        if check.exists():
            c = json.loads(check.read_text())
            lines.append(f"- {run}: `{c['onnx']}` sha256 `{c['onnx_sha256']}`, outputs "
                         f"{list(c['graph_outputs'])}, angle head {c['angle_head']}, "
                         f"max |onnx-torch| {c['max_abs_diff_vs_torch']}, "
                         f"check {'PASS' if c['passed'] else 'FAIL'}")
    args.out.write_text("\n".join(lines) + "\n")
    print(args.out.read_text())


if __name__ == "__main__":
    main()
