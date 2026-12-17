"""Poster metrics from a Quest logcat alone (no capture pulled).

Use this when an arm demo ran with BLE + Vision Tracking but Capture was off, so the
only record is the headset log. It measures what the log can support:

  angle    the network's direct elbow angle ([HingeAngleEstimator] #N angle=...) vs the
           BLE encoder ([BLE] RX flex=...) mapped to model space with the calibration and
           manual nudge in force at that moment, BLE interpolated to the vision frame's
           capture time (log time - camLag - e2e). "steady" keeps pairs where the arm moved
           <= --steady-deg across the bracketing BLE samples, so the sparse BLE logging
           (every 30 packets) cannot add interpolation error.
  latency  [TrackingPerf] windows with vision on, time-weighted.
  keypoints  NOT ground-truth accuracy: there are no labels without Capture. Reports the
           runtime gate pass rate and kpDis, the distance between the network's two keypoint
           estimates (keypoints_norm vs heatmap peaks). For PCK use arm_demo_metrics.py on a
           session recorded with Capture on.

Example:
  python scripts/arm_demo_log_metrics.py headset-full.log --out arm_demo_log_metrics.json
"""
import argparse
import json
import re
from bisect import bisect_left
from datetime import datetime
from pathlib import Path

import numpy as np

TS = re.compile(r"^(\d\d-\d\d \d\d:\d\d:\d\d\.\d+)")
BLE_RX = re.compile(r"\[BLE\] RX #\d+ .*?flex=(-?[\d.]+)")
CALIBRATED = re.compile(r"\[BleRangeCalibrator\] Calibrated: .*?model \[(-?[\d.]+)\D+?(-?[\d.]+)\].*?"
                        r"multiplier=(-?[\d.]+) offset=(-?[\d.]+)")
NUDGE = re.compile(r"\[BleRangeCalibrator\] Manual BLE offset nudge \S+ ([+-]?[\d.]+)")
BLE_SOURCE = re.compile(r"\[SplatAvatarCtrl\] Frame #\d+ \| source=Ble angle=(-?[\d.]+)\S* rawSensor=(-?[\d.]+)")
# The avatar controller's periodic line carries the instantaneous raw encoder value too,
# which roughly doubles the BLE reference density (RX lines are logged every 30 packets).
RAW_SENSOR = re.compile(r"\[SplatAvatarCtrl\] Frame #\d+ .*?rawSensor=(-?[\d.]+).*?bleFresh=True")
BLE_STATE = re.compile(r"\[BleTracking\] BLE tracking \S+ (True|False) \(state=(\w+)\)")
# Builds from 2026-11-04 (MR Trainer PR #4) add "sigma=X°" before ") source=", and builds with
# the session switch append " cond=..." at the end; both are optional here.
ANGLE = re.compile(r"\[HingeAngleEstimator\] #(\d+) angle=(-?[\d.]+)\S* conf=([\d.]+).*?kpDis=([\d.]+)px"
                   r"(?: sigma=[^)]*)?\) source=(\w+)")
REJECT = re.compile(r"\[HingeAngleEstimator\] #(\d+) rejected=(\w+)")
PERF = re.compile(r"\[TrackingPerf\] ([\d.]+)s app=([\d.]+)fps .*?cam=([\d.]+)fps camLag=(\d+|n/a)\S* "
                  r".*?det=([\d.]+)/s .*?infer avg=(\d+) .*?e2e avg=(\d+) .*?vision=(on|off)")


def seconds(stamp: str) -> float:
    t = datetime.strptime("2000-" + stamp, "%Y-%m-%d %H:%M:%S.%f")
    return (t - datetime(2000, 1, 1)).total_seconds()


def parse(path: Path):
    ble, vision, rejects, perf, mapping_events, ble_source = [], [], [], [], [], []
    raw_sensor, ble_state = [], []
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            m = TS.match(line)
            if not m or " Unity " not in line:
                continue
            t = seconds(m.group(1))
            if (g := RAW_SENSOR.search(line)):
                raw_sensor.append((t, float(g.group(1))))
            if (g := BLE_STATE.search(line)):
                ble_state.append((t, g.group(1) == "True" and g.group(2) == "Ready"))
            if (g := BLE_RX.search(line)):
                ble.append((t, float(g.group(1))))
            elif (g := ANGLE.search(line)):
                vision.append(dict(t=t, n=int(g.group(1)), angle=float(g.group(2)), conf=float(g.group(3)),
                                   kp_dis=float(g.group(4)), source=g.group(5)))
            elif (g := REJECT.search(line)):
                rejects.append((t, g.group(2)))
            elif (g := PERF.search(line)):
                perf.append(dict(t=t, span=float(g.group(1)), app_fps=float(g.group(2)), cam_fps=float(g.group(3)),
                                 cam_lag=None if g.group(4) == "n/a" else float(g.group(4)),
                                 det_per_s=float(g.group(5)), infer=float(g.group(6)), e2e=float(g.group(7)),
                                 vision=g.group(8) == "on"))
            elif (g := CALIBRATED.search(line)):
                mapping_events.append((t, "cal", dict(model_min=float(g.group(1)), model_max=float(g.group(2)),
                                                      mult=float(g.group(3)), offset=float(g.group(4)))))
            elif (g := NUDGE.search(line)):
                mapping_events.append((t, "nudge", float(g.group(1))))
            elif (g := BLE_SOURCE.search(line)):
                ble_source.append((t, float(g.group(1)), float(g.group(2))))
    return ble, vision, rejects, perf, mapping_events, ble_source, raw_sensor, ble_state


def state_at(t, events, default=False):
    """Last value of a (time, value) event list at time t."""
    value = default
    for te, v in events:
        if te > t:
            break
        value = v
    return value


def mapping_at(t, events):
    """Calibration + nudge in force at time t (TelemetrySplatAvatarController semantics:
    model = clamp(raw * mult + offset + nudge, min, max); a nudge survives recalibration)."""
    cal, nudge = None, 0.0
    for te, kind, v in events:
        if te > t:
            break
        if kind == "cal":
            cal = v
        else:
            nudge = v
    return cal, nudge


def to_model(raw, cal, nudge):
    v = raw * cal["mult"] + cal["offset"] + nudge
    return min(max(v, cal["model_min"]), cal["model_max"])


def angle_stats(err, ref):
    a = np.abs(err)
    out = dict(n=int(err.size), mae_deg=float(a.mean()), median_abs_deg=float(np.median(a)),
               p90_abs_deg=float(np.percentile(a, 90)), rmse_deg=float(np.sqrt(np.mean(err ** 2))),
               bias_deg=float(err.mean()), within_5deg=float(np.mean(a <= 5)), within_10deg=float(np.mean(a <= 10)),
               ble_range_deg=[float(ref.min()), float(ref.max())])
    bins = {}
    for lo in range(-120, 0, 20):
        # 20-degree BLE bins; the last one includes full extension (0).
        sel = (ref >= lo) & ((ref < lo + 20) | (lo + 20 == 0))
        if sel.any():
            bins[f"{lo}..{lo + 20}"] = dict(n=int(sel.sum()), mae_deg=float(a[sel].mean()), bias_deg=float(err[sel].mean()))
    out["by_ble_angle"] = bins
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("log", type=Path)
    ap.add_argument("--max-bracket-s", type=float, default=2.5,
                    help="Max spacing of the two BLE samples bracketing a vision frame.")
    ap.add_argument("--max-motion-deg", type=float, default=20.0,
                    help="Headline pairs: BLE moved at most this much across its bracket, so linear "
                         "interpolation of the sparse BLE log cannot dominate the error.")
    ap.add_argument("--rx-near-s", type=float, default=2.0,
                    help="A BLE reference value must have a real RX packet within this many seconds "
                         "(the avatar controller keeps repeating the last value after a disconnect).")
    ap.add_argument("--kp-px", type=float, default=5.0)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()

    ble, vision, rejects, perf, events, ble_source, raw_sensor, ble_state = parse(args.log)
    report = dict(log=str(args.log), counts=dict(ble_rx_samples=len(ble), vision_angles=len(vision),
                                                  vision_rejections=len(rejects), perf_windows=len(perf)))

    # Mapping sanity check against what the app itself displayed in BLE mode.
    checks = []
    for t, shown, raw in ble_source:
        cal, nudge = mapping_at(t, events)
        if cal:
            checks.append(to_model(raw, cal, nudge) - shown)
    if checks:
        report["mapping_check"] = dict(n=len(checks), max_abs_residual_deg=float(np.max(np.abs(checks))))

    # Latency / rates, vision on, time-weighted. Windows longer than ~5 s are the app paused
    # (headset off, focus lost) and windows without detections had no camera frames; both
    # would report a stall, not the pipeline's latency.
    on = [p for p in perf if p["vision"] and p["span"] <= 6.0 and p["det_per_s"] > 0]
    report["latency_excluded_windows"] = sum(p["vision"] for p in perf) - len(on)
    if on:
        w = np.array([p["span"] for p in on])

        def wmean(key, rows=on, weights=w):
            return float(np.sum(weights * np.array([r[key] for r in rows])) / weights.sum())
        lag_rows = [p for p in on if p["cam_lag"] is not None]
        lw = np.array([p["span"] for p in lag_rows])
        report["latency"] = dict(
            vision_on_seconds=float(w.sum()), windows=len(on),
            e2e_ms_mean=wmean("e2e"), e2e_ms_median_window=float(np.median([p["e2e"] for p in on])),
            infer_ms_mean=wmean("infer"),
            camera_lag_ms_mean=wmean("cam_lag", lag_rows, lw) if lag_rows else None,
            camera_to_result_ms_mean=(wmean("cam_lag", lag_rows, lw) + wmean("e2e", lag_rows, lw)) if lag_rows else None,
            inferences_per_s=wmean("det_per_s"), camera_fps=wmean("cam_fps"), app_fps=wmean("app_fps"),
            definition="e2e = inference dispatch -> readback; camera_to_result adds the camera lag "
                       "(exposure -> frame available); all on-device [TrackingPerf] 5 s windows with vision on")

    # Angle vs BLE. Reference = RX packets + the avatar controller's raw-sensor samples, only
    # while BLE tracking is connected and a real packet is close by.
    rx_t = [b[0] for b in ble]

    def near_rx(t):
        i = bisect_left(rx_t, t)
        return any(0 <= j < len(rx_t) and abs(rx_t[j] - t) <= args.rx_near_s for j in (i - 1, i))
    ref_samples = sorted(r for r in ble + raw_sensor if state_at(r[0], ble_state) and near_rx(r[0]))
    bt = [r[0] for r in ref_samples]
    perf_t = [p["t"] for p in on]
    pairs = []
    for v in vision:
        p = on[min(bisect_left(perf_t, v["t"]), len(on) - 1)] if on else None
        delay = ((p["cam_lag"] or 0) + p["e2e"]) / 1000.0 if p else 0.0
        tc = v["t"] - delay            # the camera frame's capture time
        if not state_at(tc, ble_state):
            continue
        i = bisect_left(bt, tc)
        if i == 0 or i >= len(ref_samples):
            continue
        (t0, r0), (t1, r1) = ref_samples[i - 1], ref_samples[i]
        if t1 - t0 > args.max_bracket_s:
            continue
        cal, nudge = mapping_at(tc, events)
        if cal is None:
            continue
        m0, m1 = to_model(r0, cal, nudge), to_model(r1, cal, nudge)
        ref = m0 + (m1 - m0) * (tc - t0) / (t1 - t0)
        pairs.append(dict(t=tc, vision=v["angle"], ble=ref, motion=abs(m1 - m0), kp_dis=v["kp_dis"], conf=v["conf"]))
    if pairs:
        err = np.array([p["vision"] - p["ble"] for p in pairs])
        ref = np.array([p["ble"] for p in pairs])
        slow = np.array([p["motion"] <= args.max_motion_deg for p in pairs])
        report["angle_vs_ble"] = dict(
            definition="network direct angle (runtime-accepted detections, no vision calibration applied) "
                       "minus BLE in model space, BLE interpolated to the frame's capture time",
            headline=f"pairs where BLE moved <= {args.max_motion_deg:g} deg between its bracketing samples",
            headline_stats=angle_stats(err[slow], ref[slow]) if slow.any() else None,
            all_pairs_upper_bound=angle_stats(err, ref))

    # Keypoints: what a log can say.
    kp = np.array([v["kp_dis"] for v in vision])
    reasons = {}
    for _, r in rejects:
        reasons[r] = reasons.get(r, 0) + 1
    report["keypoints_proxy"] = dict(
        note="No ground truth without Capture. kpDis = disagreement between the network's own two keypoint "
             "estimates (keypoints_norm vs heatmap peaks); gate pass rate = sampled detections the runtime accepted.",
        gate_pass_rate=len(vision) / max(1, len(vision) + len(rejects)),
        rejection_reasons=dict(sorted(reasons.items(), key=lambda kv: -kv[1])),
        kp_dis_px_median=float(np.median(kp)) if kp.size else None,
        kp_dis_within_px=float(np.mean(kp <= args.kp_px)) if kp.size else None,
        kp_px=args.kp_px)

    print(json.dumps(report, indent=2))
    if args.out:
        args.out.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
