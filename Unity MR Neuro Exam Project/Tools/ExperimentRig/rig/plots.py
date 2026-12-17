"""Plots for analyze_run (matplotlib, Agg)."""
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def make_plots(out, matched, kept, rows, fit, luma_t, luma_y, d2c_ms):
    pts = [m for m in kept if m["angle_available"] == 1 and not math.isnan(m["angle_err"])]
    g = np.array([m["gt_angle_deg"] for m in pts])
    p = np.array([m["angle_deg"] for m in pts])
    e = p - g
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(g, p, s=8, alpha=0.5)
    if len(g):
        lo, hi = min(g.min(), p.min()) - 5, max(g.max(), p.max()) + 5
        ax.plot([lo, hi], [lo, hi], "k--", lw=1)
    ax.set_xlabel("GT hinge angle (deg)")
    ax.set_ylabel("predicted angle_deg")
    ax.set_title(f"pred vs GT (n={len(g)})")
    ax.set_aspect("equal", adjustable="datalim")
    _save(fig, out / "pred_vs_gt.png")

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.scatter(g, e, s=8, alpha=0.5)
    ax.axhline(0, color="k", lw=1)
    if len(g):
        bins = np.floor(g / 10) * 10
        for b in np.unique(bins):
            ax.plot([b, b + 10], [np.median(e[bins == b])] * 2, color="r", lw=2)
    ax.set_xlabel("GT hinge angle (deg)")
    ax.set_ylabel("error pred - GT (deg)")
    ax.set_title("error vs GT (red = bin median)")
    _save(fig, out / "error_vs_gt.png")

    t0 = rows[0]["t"]
    fig, ax = plt.subplots(figsize=(10, 4))
    shows = [r for r in rows if r["event"] == "show" and r["gt_angle_deg"] not in ("", None)]
    if shows:
        ts = np.array([(r["t"] - t0) / 1e9 for r in shows])
        ax.step(ts, [float(r["gt_angle_deg"]) for r in shows], where="post", color="k", label="GT")
    allm = [m for m in matched if m["angle_available"] == 1 and not math.isnan(m["angle_deg"])]
    for st, c in (("kept", "tab:blue"), ("guard", "tab:orange"), ("sync", "tab:gray")):
        sel = [m for m in allm if m["status"] == st]
        ax.scatter([(m["capture_pc_ns"] - t0) / 1e9 for m in sel], [m["angle_deg"] for m in sel], s=7, c=c, label=st)
    for r in rows:
        if r["event"] == "blink" and float(r["level"]) == 1:
            ax.axvline((r["t"] - t0) / 1e9, color="y", alpha=0.15)
    ax.set_xlabel("PC time since start (s)")
    ax.set_ylabel("angle (deg)")
    ax.legend(loc="best", fontsize=7)
    ax.set_title("timeline (detections at corrected capture time)")
    _save(fig, out / "timeline.png")

    fig, axs = plt.subplots(2, 1, figsize=(10, 5))
    if len(luma_t):
        axs[0].plot((np.asarray(luma_t) - t0) / 1e9, luma_y, ".-", ms=3, lw=0.5, label="luma_mean")
        bt = [(r["t"] - t0) / 1e9 + d2c_ms / 1e3 for r in rows if r["event"] in ("start", "blink", "end")]
        bl = [0 if r["event"] != "blink" else float(r["level"]) for r in rows if r["event"] in ("start", "blink", "end")]
        lo, hi = np.nanmin(luma_y), np.nanmax(luma_y)
        axs[0].step(bt, [lo + (hi - lo) * v for v in bl], where="post", color="r", lw=1,
                    label=f"blink schedule + {d2c_ms:.1f} ms")
        axs[0].legend(fontsize=7)
    axs[0].set_xlabel("PC time since start (s)")
    axs[0].set_ylabel("luma")
    if "_grid" in fit:
        ds, res = fit["_grid"]
        axs[1].plot(ds, np.where(np.isfinite(res), res, np.nan))
        axs[1].axvline(fit["d_ms"], color="r")
        axs[1].set_xlabel("candidate display_to_capture (ms)")
        axs[1].set_ylabel("residual")
    _save(fig, out / "luma_fit.png")
