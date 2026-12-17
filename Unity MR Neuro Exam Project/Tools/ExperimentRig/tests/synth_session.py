"""Generate a synthetic headset session from a display_log.csv with KNOWN truth (for testing).

Truth: a fixed device-PC clock offset, a known display_to_capture latency, angle = GT + bias +
gaussian noise on `show` states (garbage on sync states), luma that follows the blink schedule.
"""
import csv
import json
import random
from datetime import datetime, timezone
from pathlib import Path


def iso(ns):
    dt = datetime.fromtimestamp(ns // 1_000_000_000, tz=timezone.utc)
    return dt.strftime("%Y-%m-%dT%H:%M:%S") + f".{ns % 1_000_000_000 // 100:07d}Z"


def generate(display_log, out_dir, offset_ns=2_439_000_000, d2c_ms=83.0, bias=3.0, noise=4.0,
             seed=0, cam_hz=30.0, det_every=2, base_utc_ns=None, sync_rows_per_s=1, with_luma=True, arm_sync=False):
    rnd = random.Random(seed)
    rows = []
    with open(display_log, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            r["t"] = int(r["pc_utc_ns"])
            rows.append(r)
    rows.sort(key=lambda r: r["t"])
    t = [r["t"] for r in rows]
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    base = base_utc_ns if base_utc_ns is not None else rows[0]["t"] + offset_ns - 120_000_000_000

    def rt(dev_ns):
        return (dev_ns - base) / 1e9

    def state(pc_ns):
        import bisect
        i = bisect.bisect_right(t, pc_ns) - 1
        return rows[i] if i >= 0 else None

    t_lo, t_hi = rows[0]["t"] - 1_500_000_000, rows[-1]["t"] + 1_500_000_000
    period = int(1e9 / cam_hz)
    cam, luma, det = [], [], []
    k = 0
    c = t_lo + rnd.randint(0, period)
    while c < t_hi:
        dev = c + offset_ns
        s = state(c - int(d2c_ms * 1e6))
        if s is None or s["event"] in ("start", "end"):
            y, kind = 0.05, "sync"
        elif s["event"] == "blink":
            y, kind = (0.9 if float(s["level"]) == 1 else 0.05), "sync"
        else:
            y, kind = 0.35, "show"
        y += rnd.gauss(0, 0.01)
        lag = 40.0
        recv = rt(dev) + lag / 1000
        cam.append({"capture_utc": iso(dev), "receive_realtime_s": f"{recv:.6f}", "app_frame": k, "source": "synthetic"})
        luma.append({"capture_utc": iso(dev), "receive_realtime_s": f"{recv:.6f}", "capture_lag_ms": lag,
                     "luma_mean": f"{y:.5f}", "luma_center": f"{y:.5f}"})
        if k % det_every == 0:
            if kind == "show" and s["gt_angle_deg"] != "":
                ang = float(s["gt_angle_deg"]) + bias + rnd.gauss(0, noise)
            else:
                ang = rnd.uniform(-140, 0)
            c2r = 60.0 + rnd.random() * 10
            arm_seen = kind == "show" or (s is not None and s["event"] == "blink" and float(s["level"]) == 1)
            emitted = 1 if (not arm_sync or arm_seen) else 0
            cf = (0.8, 0.7, 0.6, 0.7) if emitted else (0.0, 0.0, 0.0, 0.0)
            det.append({"capture_notice_realtime_s": f"{recv:.6f}", "emit_realtime_s": f"{rt(dev) + c2r / 1000:.6f}",
                        "status": "completed", "emitted": emitted, "angle_available": 1, "angle_deg": f"{ang:.4f}",
                        "angle_conf": cf[0], "tip_conf": cf[1] + rnd.gauss(0, 0.03) * emitted, "mid_conf": cf[2],
                        "hinge_conf": cf[3],
                        "detection_ms": f"{20 + rnd.random() * 5:.2f}", "capture_to_result_ms": f"{c2r:.2f}",
                        "condition": "synthetic"})
        k += 1
        c += period

    def write(name, rows_, fields):
        with open(out / name, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(rows_)
    write("detections.csv", det, list(det[0].keys()))
    write("camera_frames.csv", cam, list(cam[0].keys()))
    write("experiment_luma.csv", luma if with_luma else [], ["capture_utc", "receive_realtime_s", "capture_lag_ms", "luma_mean", "luma_center"])
    sync = []
    tt = t_lo
    while tt < t_hi:
        sync.append({"dev_utc_ns": tt + offset_ns, "dev_realtime_s": f"{rt(tt + offset_ns):.6f}"})
        tt += int(1e9 / sync_rows_per_s)
    write("experiment_sync.csv", sync, ["dev_utc_ns", "dev_realtime_s"])
    (out / "manifest.json").write_text(json.dumps({"session_id": "synthetic", "app_id": "mock"}), encoding="utf-8")
    return {"offset_ns": offset_ns, "d2c_ms": d2c_ms, "bias": bias, "noise": noise, "base_utc_ns": base}
