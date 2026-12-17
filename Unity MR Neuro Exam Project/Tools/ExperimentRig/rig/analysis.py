"""Matching and metrics (SPEC section 8). Works on a run directory with no device attached."""
import csv
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .common import RUNS_DIR, fnum, read_csv, read_json, write_json

LEDGER_FIELDS = ["run_id", "git_commit", "apk_sha", "model", "backend", "condition", "overrides", "playlist", "n_items",
                 "detection_rate", "mae", "median", "p90", "bias", "capture_to_result_ms_median",
                 "detection_ms_median", "display_to_capture_ms", "flags", "notes"]


# --- time helpers -----------------------------------------------------------------------------
def parse_iso_ns(s):
    """'2026-11-24T22:32:08.8444970Z' -> ns since epoch (no float rounding)."""
    s = s.strip().rstrip("Z")
    date, _, frac = s.partition(".")
    dt = datetime.strptime(date, "%Y-%m-%dT%H:%M:%S").replace(tzinfo=timezone.utc)
    return int(dt.timestamp()) * 1_000_000_000 + int((frac + "000000000")[:9])


class OffsetModel:
    """offset_ns = dev - pc, linearly interpolated between the pre and post measurements."""

    def __init__(self, pre, post=None):
        pts = [(pre["pc_utc_ns"], pre["offset_ns"])]
        if post and post["pc_utc_ns"] > pre["pc_utc_ns"]:
            pts.append((post["pc_utc_ns"], post["offset_ns"]))
        self.t = np.array([p[0] for p in pts], float)
        self.o = np.array([p[1] for p in pts], float)

    def offset_at_pc(self, pc_ns):
        return np.interp(np.asarray(pc_ns, float), self.t, self.o) if len(self.t) > 1 else self.o[0]

    def dev_to_pc(self, dev_ns):
        dev = np.asarray(dev_ns, float)
        pc = dev - self.o[0]
        for _ in range(2):
            pc = dev - self.offset_at_pc(pc)
        return pc

    def drift_ms_per_min(self):
        if len(self.t) < 2:
            return 0.0
        return (self.o[1] - self.o[0]) / 1e6 / ((self.t[1] - self.t[0]) / 6e10)


class RealtimeMap:
    """device realtime_s -> device UTC ns."""

    def __init__(self, rt, delta, source):
        order = np.argsort(rt)
        self.rt, self.delta, self.source = np.asarray(rt, float)[order], np.asarray(delta, float)[order], source

    def utc(self, rt):
        rt = np.asarray(rt, float)
        return rt * 1e9 + np.interp(rt, self.rt, self.delta)


def build_realtime_map(headset, sync_pre):
    rows = read_csv(Path(headset) / "experiment_sync.csv")
    rows = [(fnum(r.get("dev_realtime_s")), fnum(r.get("dev_utc_ns"))) for r in rows]
    rows = [r for r in rows if not (math.isnan(r[0]) or math.isnan(r[1]))]
    if len(rows) >= 2:
        return RealtimeMap([r[0] for r in rows], [r[1] - r[0] * 1e9 for r in rows], "experiment_sync.csv")
    br = (sync_pre or {}).get("methods", {}).get("bridge", {})
    if "realtime_map_ns" in br:
        return RealtimeMap([0.0], [br["realtime_map_ns"]], "bridge ping")
    man = Path(headset) / "manifest.json"
    if man.exists():
        m = read_json(man)
        if "started_utc" in m and "started_realtime_s" in m:
            return RealtimeMap([0.0], [parse_iso_ns(m["started_utc"]) - m["started_realtime_s"] * 1e9],
                               "manifest.json (start time only)")
    return None


# --- display log ------------------------------------------------------------------------------
def load_display_log(path):
    rows = []
    for r in read_csv(path):
        r["t"] = int(r["pc_utc_ns"])
        r["seq_i"] = int(fnum(r["seq"], -1))
        rows.append(r)
    rows.sort(key=lambda r: r["t"])
    return rows


def sync_regions(rows, dmax_ms):
    """Contiguous regions where the full-screen level is known: [(a_ns, b_ns)]."""
    regs, cur = [], None
    for i, r in enumerate(rows):
        sync = r["event"] in ("start", "blink", "end")
        if sync and cur is None:
            cur = [r["t"], r["t"]]
        if sync:
            cur[1] = rows[i + 1]["t"] if i + 1 < len(rows) else r["t"] + int(450e6)
            if r["event"] == "end":
                cur[1] = r["t"] + int(450e6)
        if not sync and cur is not None:
            regs.append(tuple(cur))
            cur = None
    if cur is not None:
        regs.append(tuple(cur))
    return regs


def level_function(rows):
    t, lv = [], []
    for r in rows:
        t.append(r["t"])
        if r["event"] in ("start", "end"):
            lv.append(0)
        elif r["event"] == "blink":
            lv.append(int(float(r["level"])))
        else:
            lv.append(-1)
    t, lv = np.array(t, np.int64), np.array(lv)

    def f(q):
        i = np.searchsorted(t, np.asarray(q, np.int64), side="right") - 1
        out = np.where(i >= 0, lv[np.clip(i, 0, None)], -1)
        return out
    return f


def fit_display_to_capture(luma_t, luma_y, rows, dmin_ms=0.0, dmax_ms=400.0, step_ms=0.5):
    """Grid search of display_to_capture_ms: the lag at which the luma trace best follows the
    blink schedule. luma_t: PC ns of each luma sample; luma_y: luma_mean.
    Model y_i = a + b*level(t_i - d); residual = sum sq. Returns dict (d_ms None when no fit)."""
    t = np.asarray(luma_t, np.int64)
    y = np.asarray(luma_y, float)
    f = level_function(rows)
    mask = np.zeros(len(t), bool)
    for a, b in sync_regions(rows, dmax_ms):
        mask |= (t >= a + int(dmax_ms * 1e6)) & (t <= b)
    t, y = t[mask], y[mask]
    out = {"d_ms": None, "n_samples": int(len(t)), "plateau_ms": None, "resid_frac": None,
           "swing": None, "at_bound": False, "quality": "no_fit"}
    if len(t) < 12:
        return out
    ds = np.arange(dmin_ms, dmax_ms + 1e-9, step_ms)
    res = np.full(len(ds), np.inf)
    for k, d in enumerate(ds):
        s = f(t - int(d * 1e6))
        if (s < 0).any() or s.min() == s.max():
            continue
        m1, m0 = y[s == 1].mean(), y[s == 0].mean()
        res[k] = float(((y - np.where(s == 1, m1, m0)) ** 2).sum())
    if not np.isfinite(res).any():
        return out
    best = res.min()
    plateau = ds[res <= best * 1.05 + 1e-12]
    d = float(np.median(plateau))
    s = f(t - int(d * 1e6))
    swing = float(y[s == 1].mean() - y[s == 0].mean())
    frac = math.sqrt(best / len(t)) / max(abs(swing), 1e-9)
    out.update({"d_ms": d, "plateau_ms": float(plateau.max() - plateau.min()), "resid_frac": frac,
                "swing": swing, "at_bound": bool(d <= dmin_ms + step_ms or d >= dmax_ms - step_ms)})
    out["quality"] = ("ok" if frac < 0.35 and swing > 0 and not out["at_bound"] else
                      "poor (inverted)" if swing <= 0 else "poor (at search bound)" if out["at_bound"]
                      else "poor (high residual)")
    out["_grid"] = (ds, res)
    return out


def signal_swing(t, y, rows, min_contrast=0.2):
    """Screen-in-view check from a per-detection signal: mean(y | level 1) - mean(y | level 0) during the
    start burst, using the blink schedule (no latency needed: only samples well inside each segment)."""
    regs = sync_regions(rows, 400)
    info = {"swing": None, "threshold": min_contrast, "in_view": None, "scale": 1.0, "source": "detection_signal"}
    if not regs or not len(y):
        return info
    a, b = regs[0]
    t = np.asarray(t, np.int64)
    sel = (t >= a) & (t <= b)
    if sel.sum() < 5:
        return info
    f = level_function(rows)
    best = None
    for d_ms in range(0, 301, 5):       # latency-insensitive: take the best contrast over plausible lags
        lv = f(t[sel] - int(d_ms * 1e6))
        yy = y[sel]
        if (lv == 1).sum() < 2 or (lv == 0).sum() < 2:
            continue
        c = float(yy[lv == 1].mean() - yy[lv == 0].mean())
        best = c if best is None else max(best, c)
    if best is None:
        return info
    info.update({"swing": best, "in_view": best >= min_contrast})
    return info


# --- matching ---------------------------------------------------------------------------------
def match_detections(det_pc_ns, rows, d2c_ms, guard_ms=60.0, settle_ms=250.0):
    """Per detection: dict(status, row_index, since_ms, until_ms, settled). Pure function."""
    t = np.array([r["t"] for r in rows], np.int64)
    out = []
    for p in np.asarray(det_pc_ns, float):
        q = int(p - d2c_ms * 1e6)
        i = int(np.searchsorted(t, q, side="right") - 1)
        if i < 0:
            out.append({"status": "outside", "row": -1, "since_ms": float("nan"),
                        "until_ms": float("nan"), "settled": False})
            continue
        r = rows[i]
        since = (q - t[i]) / 1e6
        until = (t[i + 1] - q) / 1e6 if i + 1 < len(t) else float("inf")
        if r["event"] != "show":
            status = "sync"
        elif r["source"] == "sim_sweep":
            status = "kept"
        else:
            status = "kept" if (since >= guard_ms and until >= guard_ms) else "guard"
        out.append({"status": status, "row": i, "since_ms": since, "until_ms": until,
                    "settled": status == "kept" and (r["source"] == "sim_sweep" or since >= settle_ms)})
    return out


# --- metrics ----------------------------------------------------------------------------------
def err_stats(e):
    e = np.asarray([v for v in e if not math.isnan(v)], float)
    if len(e) == 0:
        return {"n": 0}
    a = np.abs(e)
    return {"n": int(len(e)), "bias": float(e.mean()), "mae": float(a.mean()),
            "median_abs": float(np.median(a)), "p90_abs": float(np.percentile(a, 90)),
            "rmse": float(math.sqrt((e ** 2).mean())), "sd": float(e.std())}


def pct(x, q):
    x = [v for v in x if not math.isnan(v)]
    return float(np.percentile(x, q)) if x else None


def med(x):
    x = [v for v in x if not math.isnan(v)]
    return float(np.median(x)) if x else None


def bin_of(g):
    return None if math.isnan(g) else int(math.floor(g / 10.0)) * 10


def block(dets, items):
    """Metrics for a set of kept detections and the items they belong to."""
    shown = len(items)
    hit = len({d["item_key"] for d in dets})
    avail = [d for d in dets if d["angle_available"] == 1 and not math.isnan(d["angle_err"])]
    return {"items_shown": shown, "items_with_detection": hit,
            "detection_rate": (hit / shown) if shown else None,
            "n_detections": len(dets),
            "angle_available_rate": (sum(1 for d in dets if d["angle_available"] == 1) / len(dets)) if dets else None,
            "angle_error": err_stats([d["angle_err"] for d in avail]),
            "conf": {k: (float(np.nanmean([d[k] for d in dets])) if dets else None)
                     for k in ("tip_conf", "mid_conf", "hinge_conf", "angle_conf")}}


def analyze(run_dir, guard_ms=60.0, settle_ms=250.0, d2c_ms=None, baseline=None, ledger=False,
            notes="", min_swing_frac=0.05, headset=None, out_dir=None, plots=True):
    run_dir = Path(run_dir)
    headset = Path(headset) if headset else run_dir / "headset"
    out_dir = Path(out_dir) if out_dir else run_dir / "analysis"
    out_dir.mkdir(parents=True, exist_ok=True)
    flags = []
    rows = load_display_log(run_dir / "display_log.csv")
    if not rows:
        raise RuntimeError("display_log.csv is empty or missing")
    pre = read_json(run_dir / "clock_sync_pre.json") if (run_dir / "clock_sync_pre.json").exists() else None
    post = read_json(run_dir / "clock_sync_post.json") if (run_dir / "clock_sync_post.json").exists() else None
    if pre is None:
        raise RuntimeError("clock_sync_pre.json missing: cannot convert device time to PC time")

    def primary(s, ref=None):
        if not s:
            return None
        m = s["methods"]
        # When adb and bridge disagree (e.g. adb's clock read went bad after a USB drop), use the
        # method closest to the other measurement instead of blindly preferring adb.
        if s.get("flag") == "methods_disagree" and ref is not None and len(m) > 1:
            return min(m.values(), key=lambda x: abs(x["offset_ns"] - ref["offset_ns"]))
        return m.get("adb") or m.get("bridge")
    pre_p = primary(pre)
    post_p = primary(post, pre_p) if not (pre or {}).get("flag") else primary(post)
    if (pre or {}).get("flag") and post_p is not None:
        pre_p = primary(pre, post_p)
    off = OffsetModel(pre_p, post_p)
    for tag, s in (("pre", pre), ("post", post)):
        if s and s.get("flag"):
            flags.append(f"clock sync {tag}: {s['flag']} ({s.get('disagreement_ms'):.2f} ms between methods)")
    if post is None:
        flags.append("no post clock sync: offset drift not corrected")
    rtmap = build_realtime_map(headset, pre)
    if rtmap is None:
        raise RuntimeError("no realtime_s -> UTC map (experiment_sync.csv / bridge ping / manifest)")
    if rtmap.source != "experiment_sync.csv":
        flags.append(f"realtime->UTC map from {rtmap.source} (experiment_sync.csv missing): coarser")

    # luma trace -> PC time
    luma_rows = read_csv(headset / "experiment_luma.csv")
    lt, ly = [], []
    for r in luma_rows:
        if r.get("capture_utc"):
            dev = parse_iso_ns(r["capture_utc"])
        else:
            dev = float(rtmap.utc(fnum(r.get("receive_realtime_s"))) - fnum(r.get("capture_lag_ms"), 0) * 1e6)
        lt.append(dev)
        ly.append(fnum(r.get("luma_mean")))
    lt = off.dev_to_pc(lt) if lt else np.array([])
    ly = np.array(ly)

    # screen-in-view guard: luma swing during the start burst
    regs = sync_regions(rows, 400)
    swing_info = {"swing": None, "threshold": None, "in_view": None}
    if len(ly) and regs:
        a, b = regs[0][0], regs[0][1]
        sel = (lt >= a) & (lt <= b + 400e6) & ~np.isnan(ly)
        if sel.sum() >= 5:
            scale = 1.0 if np.nanmax(ly) <= 1.5 else 255.0
            sw = float(np.percentile(ly[sel], 95) - np.percentile(ly[sel], 5))
            thr = min_swing_frac * scale
            swing_info = {"swing": sw, "threshold": thr, "in_view": sw >= thr, "scale": scale}
    if swing_info["in_view"] is None:
        flags.append("SCREEN-IN-VIEW CHECK UNAVAILABLE: no luma samples during the start sync burst")
    elif not swing_info["in_view"]:
        flags.append(f"SCREEN NOT IN VIEW: luma swing {swing_info['swing']:.3g} during the start sync burst is "
                     f"below {swing_info['threshold']:.3g}. The headset did not see the sync flashes; "
                     f"matched metrics below are NOT trustworthy.")

    # detections -> PC time
    det_rows = read_csv(headset / "detections.csv")
    dets = []
    for r in det_rows:
        if r.get("emitted", "1") not in ("1", "True", "true"):
            continue
        emit, c2r = fnum(r.get("emit_realtime_s")), fnum(r.get("capture_to_result_ms"), 0.0)
        cap_rt = emit - c2r / 1000.0
        dets.append((r, cap_rt, float(rtmap.utc(cap_rt))))
    cam = read_csv(headset / "camera_frames.csv")
    xcheck = None
    if cam and dets:
        by_rt = {round(fnum(c["receive_realtime_s"]), 6): c for c in cam if c.get("capture_utc")}
        diffs = []
        for r, cap_rt, dev in dets:
            c = by_rt.get(round(fnum(r.get("capture_notice_realtime_s")), 6))
            if c:
                diffs.append((dev - parse_iso_ns(c["capture_utc"])) / 1e6)
        if diffs:
            xcheck = {"n": len(diffs), "median_ms": float(np.median(diffs)), "p90_abs_ms": float(np.percentile(np.abs(diffs), 90))}
            if abs(xcheck["median_ms"]) > 5:
                flags.append(f"capture time cross-check: formula vs camera_frames.csv differ by {xcheck['median_ms']:.1f} ms median")
    # detection signal trace (alternative sync when luma is unavailable, e.g. direct camera mode 3)
    sig_t, sig_y = [], []
    for r in det_rows:
        cap = fnum(r.get("emit_realtime_s")) - fnum(r.get("capture_to_result_ms"), 0.0) / 1000.0
        if math.isnan(cap):
            cap = fnum(r.get("capture_notice_realtime_s"))
        if math.isnan(cap):
            continue
        emitted = r.get("emitted", "1") in ("1", "True", "true")
        confs = [fnum(r.get(k)) for k in ("tip_conf", "mid_conf", "hinge_conf")]
        confs = [c for c in confs if not math.isnan(c)]
        sig_t.append(float(rtmap.utc(cap)))
        sig_y.append(max(confs) if (emitted and confs) else 0.0)
    sig_t = off.dev_to_pc(sig_t) if sig_t else np.array([])
    sig_y = np.array(sig_y)

    # display_to_capture: luma when it has a real swing and fits, else the detection signal
    fit = fit_display_to_capture(lt, ly, rows) if len(ly) else {"d_ms": None, "quality": "no_luma"}
    luma_good = bool(swing_info["in_view"]) and fit.get("d_ms") is not None and fit["quality"].startswith("ok")
    sync_method = "luma"
    sig_fit = None
    if not luma_good and len(sig_y):
        sig_fit = fit_display_to_capture(sig_t, sig_y, rows)
        sinfo = signal_swing(sig_t, sig_y, rows)
        if sig_fit.get("d_ms") is not None and sinfo["in_view"] and sig_fit["quality"].startswith("ok"):
            fit, swing_info, sync_method = sig_fit, sinfo, "detection_signal"
            flags[:] = [f for f in flags if not f.startswith("SCREEN-IN-VIEW CHECK UNAVAILABLE")
                        and not f.startswith("SCREEN NOT IN VIEW")]
            lt, ly = sig_t, sig_y
        elif swing_info["in_view"] is None or sinfo["in_view"] is not None and not len(ly):
            # luma absent: report the detection-signal verdict even if it says not in view
            fit, swing_info, sync_method = sig_fit, sinfo, "detection_signal"
            flags[:] = [f for f in flags if not f.startswith("SCREEN-IN-VIEW CHECK UNAVAILABLE")]
            lt, ly = sig_t, sig_y
            if not sinfo["in_view"]:
                flags.append(f"SCREEN NOT IN VIEW (detection signal): confidence contrast {sinfo['swing']:.3g} between "
                             f"shown and black sync segments is below {sinfo['threshold']:.3g}; the detector did not "
                             f"react to the sync blinks. Matched metrics are NOT trustworthy.")
    if sync_method == "detection_signal":
        flags.append("sync method: detection signal (luma unavailable or without a real swing); "
                     "the lag is when the detector's response to the shown/black arm flips, vs the PC flip")
    if d2c_ms is not None:
        d2c, d2c_src = float(d2c_ms), "override"
    elif fit.get("d_ms") is not None:
        d2c, d2c_src = fit["d_ms"], sync_method + "_fit"
        if not fit["quality"].startswith("ok"):
            flags.append(f"display_to_capture fit quality: {fit['quality']} (resid_frac {fit['resid_frac']:.2f}); "
                         f"using {d2c:.1f} ms anyway")
    else:
        d2c, d2c_src = 0.0, "none"
        flags.append("display_to_capture could not be fit (no luma / blink data): assuming 0 ms")

    pc_det = off.dev_to_pc([d[2] for d in dets]) if dets else np.array([])
    mt = match_detections(pc_det, rows, d2c, guard_ms, settle_ms)

    matched = []
    for (r, cap_rt, dev), p, m in zip(dets, pc_det, mt):
        row = rows[m["row"]] if m["row"] >= 0 else None
        gt = fnum(row["gt_angle_deg"]) if row and row["event"] == "show" else float("nan")
        ang = fnum(r.get("angle_deg"))
        item_key = None
        if row and row["event"] == "show":
            item_key = row["item_id"] if row["source"] == "sim_sweep" else f"seq{row['seq_i']}"
        matched.append({
            "capture_pc_ns": int(p), "capture_realtime_s": cap_rt, "status": m["status"], "settled": m["settled"],
            "seq": row["seq_i"] if row and row["event"] == "show" else "", "item_id": row["item_id"] if row else "",
            "item_key": item_key, "gt_angle_deg": gt, "angle_deg": ang,
            "angle_available": int(fnum(r.get("angle_available"), 0)),
            "angle_err": ang - gt if not (math.isnan(ang) or math.isnan(gt)) else float("nan"),
            "since_ms": m["since_ms"], "until_ms": m["until_ms"],
            "tip_conf": fnum(r.get("tip_conf")), "mid_conf": fnum(r.get("mid_conf")),
            "hinge_conf": fnum(r.get("hinge_conf")), "angle_conf": fnum(r.get("angle_conf")),
            "capture_to_result_ms": fnum(r.get("capture_to_result_ms")), "detection_ms": fnum(r.get("detection_ms")),
            "condition": r.get("condition", "")})

    # items shown
    items = {}
    for r in rows:
        if r["event"] != "show":
            continue
        key = r["item_id"] if r["source"] == "sim_sweep" else f"seq{r['seq_i']}"
        items.setdefault(key, {"key": key, "sweep": r["source"] == "sim_sweep", "gt": fnum(r["gt_angle_deg"])})
    items = list(items.values())
    kept = [m for m in matched if m["status"] == "kept"]
    settled = [m for m in kept if m["settled"]]
    metrics = {
        "run": str(run_dir.name), "guard_ms": guard_ms, "settle_ms": settle_ms,
        "n_detections_total": len(matched),
        "status_counts": {s: sum(1 for m in matched if m["status"] == s) for s in ("kept", "guard", "sync", "outside")},
        "overall": block(kept, items), "settled": block(settled, items),
        "bins": {}, "latency": {
            "capture_to_result_ms": {"median": med([m["capture_to_result_ms"] for m in matched]),
                                     "p90": pct([m["capture_to_result_ms"] for m in matched], 90)},
            "detection_ms": {"median": med([m["detection_ms"] for m in matched]),
                             "p90": pct([m["detection_ms"] for m in matched], 90)}},
        "sync": {
            "methods_pre": {k: {"offset_ms": v["offset_ns"] / 1e6, "spread_ms": v["spread_ns"] / 1e6,
                                "rtt_median_ms": v["rtt_median_ms"]} for k, v in pre["methods"].items()},
            "methods_post": ({k: {"offset_ms": v["offset_ns"] / 1e6, "spread_ms": v["spread_ns"] / 1e6}
                              for k, v in post["methods"].items()} if post else None),
            "disagreement_ms_pre": pre.get("disagreement_ms"),
            "disagreement_ms_post": post.get("disagreement_ms") if post else None,
            "drift_ms_per_min": off.drift_ms_per_min(), "realtime_map": rtmap.source,
            "capture_time_crosscheck": xcheck},
        "display_to_capture": {"ms": d2c, "source": d2c_src,
                               "sync_method": sync_method,
                               **{k: fit.get(k) for k in ("plateau_ms", "resid_frac", "swing", "quality", "n_samples", "at_bound")}},
        "screen_in_view": swing_info, "flags": flags, "notes": notes,
    }
    if metrics["overall"]["n_detections"] == 0:
        flags.append("no matched detections after guard/sync filtering")
    bins = sorted({bin_of(i["gt"]) for i in items if not i["sweep"] and bin_of(i["gt"]) is not None})
    for b in bins:
        b_items = [i for i in items if not i["sweep"] and bin_of(i["gt"]) == b]
        b_dets = [m for m in kept if bin_of(m["gt_angle_deg"]) == b]
        metrics["bins"][f"{b}..{b + 10}"] = block(b_dets, b_items)
    sweeps = [i for i in items if i["sweep"]]
    if sweeps:
        metrics["bins"]["sweep"] = block([m for m in kept if m["item_key"] in {s["key"] for s in sweeps}], sweeps)

    run_json = read_json(run_dir / "run.json") if (run_dir / "run.json").exists() else {}
    if baseline:
        bp = Path(baseline)
        if not bp.exists():
            bp = RUNS_DIR / baseline / "analysis" / "metrics.json"
        elif bp.is_dir():
            bp = bp / "analysis" / "metrics.json"
        if bp.exists():
            bm = read_json(bp)
            metrics["baseline"] = {"run": bm.get("run"), "deltas": _deltas(metrics, bm)}
        else:
            flags.append(f"baseline {baseline} not found")

    write_matched(out_dir / "matched.csv", matched)
    write_json(out_dir / "metrics.json", metrics)
    if plots:
        try:
            from . import plots as P
            P.make_plots(out_dir, matched, kept, rows, fit, lt, ly, d2c)
        except Exception as e:     # plots are optional; never lose the metrics for them
            flags.append(f"plots failed: {e}")
            write_json(out_dir / "metrics.json", metrics)
    (out_dir / "report.md").write_text(render_report(metrics, run_json), encoding="utf-8")
    if ledger:
        append_ledger(run_dir, metrics, run_json, notes)
    return metrics


def _deltas(cur, base):
    def g(m, *path):
        for p in path:
            m = (m or {}).get(p) if isinstance(m, dict) else None
        return m
    spec = {"detection_rate": ("overall", "detection_rate"), "mae": ("overall", "angle_error", "mae"),
            "median_abs": ("overall", "angle_error", "median_abs"), "p90_abs": ("overall", "angle_error", "p90_abs"),
            "bias": ("overall", "angle_error", "bias"),
            "capture_to_result_ms": ("latency", "capture_to_result_ms", "median"),
            "detection_ms": ("latency", "detection_ms", "median"),
            "display_to_capture_ms": ("display_to_capture", "ms")}
    out = {}
    for k, p in spec.items():
        a, b = g(cur, *p), g(base, *p)
        out[k] = {"now": a, "base": b, "delta": (a - b) if (a is not None and b is not None) else None}
    return out


def write_matched(path, matched):
    if not matched:
        Path(path).write_text("", encoding="utf-8")
        return
    cols = [k for k in matched[0] if k != "item_key"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for m in matched:
            w.writerow({k: m[k] for k in cols})


def fmt(v, nd=2):
    return "n/a" if v is None or (isinstance(v, float) and math.isnan(v)) else (f"{v:.{nd}f}" if isinstance(v, float) else str(v))


def render_report(m, run_json):
    L = [f"# Run report: {m['run']}", ""]
    if m["flags"]:
        L += ["## FLAGS", ""] + [f"- **{f}**" for f in m["flags"]] + [""]
    o = m["overall"]
    ae = o["angle_error"]
    L += ["## Overall (guard %g ms)" % m["guard_ms"], "",
          f"- items shown {o['items_shown']}, with detection {o['items_with_detection']} "
          f"(rate {fmt(o['detection_rate'])}); kept detections {o['n_detections']} of {m['n_detections_total']} "
          f"({m['status_counts']})",
          f"- angle error (deg): n={ae.get('n')} bias {fmt(ae.get('bias'))}, MAE {fmt(ae.get('mae'))}, "
          f"median|e| {fmt(ae.get('median_abs'))}, P90|e| {fmt(ae.get('p90_abs'))}, RMSE {fmt(ae.get('rmse'))}",
          f"- angle available rate {fmt(o['angle_available_rate'])}; conf {({k: fmt(v) for k, v in o['conf'].items()})}",
          f"- settled (>= {m['settle_ms']:g} ms): n={m['settled']['angle_error'].get('n')}, "
          f"MAE {fmt(m['settled']['angle_error'].get('mae'))}, bias {fmt(m['settled']['angle_error'].get('bias'))}",
          f"- latency ms: capture_to_result median {fmt(m['latency']['capture_to_result_ms']['median'])} / P90 "
          f"{fmt(m['latency']['capture_to_result_ms']['p90'])}; detector compute median "
          f"{fmt(m['latency']['detection_ms']['median'])} / P90 {fmt(m['latency']['detection_ms']['p90'])}", ""]
    d = m["display_to_capture"]
    s = m["sync"]
    L += ["## Sync quality", "",
          f"- display_to_capture {fmt(d['ms'], 1)} ms ({d['source']}; plateau {fmt(d.get('plateau_ms'), 1)} ms, "
          f"residual frac {fmt(d.get('resid_frac'))}, quality {d.get('quality')}, n={d.get('n_samples')})",
          f"- screen-in-view: {m['screen_in_view']}",
          f"- clock offset pre: {s['methods_pre']}", f"- clock offset post: {s['methods_post']}",
          f"- method disagreement pre/post ms: {fmt(s['disagreement_ms_pre'], 3)} / {fmt(s['disagreement_ms_post'], 3)}; "
          f"drift {fmt(s['drift_ms_per_min'], 3)} ms/min; realtime map: {s['realtime_map']}",
          f"- capture-time cross-check vs camera_frames.csv: {s['capture_time_crosscheck']}", ""]
    L += ["## Per 10 deg GT bin", "", "| bin | items | with det | rate | n det | bias | MAE | med|e| | P90|e| | avail |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for k, b in m["bins"].items():
        e = b["angle_error"]
        L.append(f"| {k} | {b['items_shown']} | {b['items_with_detection']} | {fmt(b['detection_rate'])} | {b['n_detections']} | "
                 f"{fmt(e.get('bias'))} | {fmt(e.get('mae'))} | {fmt(e.get('median_abs'))} | {fmt(e.get('p90_abs'))} | "
                 f"{fmt(b['angle_available_rate'])} |")
    if "baseline" in m:
        L += ["", f"## Delta vs baseline {m['baseline']['run']}", "", "| metric | now | base | delta |", "|---|---|---|---|"]
        for k, v in m["baseline"]["deltas"].items():
            L.append(f"| {k} | {fmt(v['now'], 3)} | {fmt(v['base'], 3)} | {fmt(v['delta'], 3)} |")
    L += ["", "Keypoint pixel error: not computed (needs headset frames + ArUco homography).",
          "Plots: pred_vs_gt.png, error_vs_gt.png, timeline.png, luma_fit.png.", ""]
    return "\n".join(L)


def append_ledger(run_dir, m, run_json, notes=""):
    ledger = RUNS_DIR / "ledger.csv"
    if run_dir.resolve().parent != RUNS_DIR.resolve():
        ledger = run_dir.parent / "ledger.csv"
    o, ae = m["overall"], m["overall"]["angle_error"]
    row = {"run_id": run_dir.name, "git_commit": (run_json.get("git") or {}).get("commit", "")[:12]
           + ("+dirty" if (run_json.get("git") or {}).get("dirty") else ""),
           "apk_sha": ((run_json.get("apk") or {}).get("sha256") or "")[:12],
           "model": run_json.get("model", ""),
           "backend": run_json.get("backend") or (run_json.get("status_after") or {}).get("backend") or "",
           "condition": run_json.get("condition", ""), "overrides": json.dumps(run_json.get("overrides", {})),
           "playlist": (run_json.get("playlist") or {}).get("name", ""), "n_items": o["items_shown"],
           "detection_rate": fmt(o["detection_rate"], 3), "mae": fmt(ae.get("mae"), 3), "median": fmt(ae.get("median_abs"), 3),
           "p90": fmt(ae.get("p90_abs"), 3), "bias": fmt(ae.get("bias"), 3),
           "capture_to_result_ms_median": fmt(m["latency"]["capture_to_result_ms"]["median"], 1),
           "detection_ms_median": fmt(m["latency"]["detection_ms"]["median"], 1),
           "display_to_capture_ms": fmt(m["display_to_capture"]["ms"], 1),
           "flags": " | ".join(m["flags"]), "notes": notes}
    rows = []
    if ledger.exists():
        with open(ledger, newline="", encoding="utf-8") as f:
            rows = [r for r in csv.DictReader(f) if r["run_id"] != row["run_id"]]
    rows.append(row)
    with open(ledger, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=LEDGER_FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in LEDGER_FIELDS})
