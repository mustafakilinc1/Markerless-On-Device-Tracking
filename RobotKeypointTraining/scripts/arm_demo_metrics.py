"""Poster/demo metrics for an ONNX keypoint model on real arm recordings.

Scores what the poster tiles claim, with the same definitions the training repo uses,
from data you can record on the physical arm (Quest 3 + BLE encoder as ground truth):

* Keypoint accuracy  - PCK@5 in 192x192 model-input pixels, VISIBLE keypoints only,
  model's in-graph decode (keypoints_norm) vs the encoder-derived label. Same as
  evaluate.score(); the legacy all-keypoint PCK@5 (hidden keypoints vs crop centre)
  is reported too because the August 2026 baseline's 91.94% predates the 10/14 change.
* Angle error        - angle_degrees head vs label hinge_angle_degrees (BLE, model space).
* Live angle error   - from on-device Calibrate Vision CSVs (raw model angle vs
  time-aligned BLE), i.e. what the headset actually computed.
* Rates / latency    - from [TrackingPerf] / [BLE] lines in a Quest logcat dump.

Frames are scored offline with onnxruntime on the exact training preprocessing
(dataset.RealCropDataset: runtime crop_rect -> 192 bilinear -> normalize, view vector
from the label), so a number here is comparable to evaluate.py's.

Usage (see ARM_DEMO_METRICS.md for the recording procedure):

    python scripts/arm_demo_metrics.py --model ft_014_epoch3_onnx/model.onnx \
        --captures pulled/real_captures_full --split test --secondary \
        --log pulled/headset-demo.log --cal-csv pulled/calibration/vision_cal_*.csv \
        --out runs/arm_demo_metrics.json

--secondary also scores the second passthrough camera (never trained on), with labels
motion-compensated to its exposure time; see build_secondary_dataset.

--captures runs ingest_real_sessions.py first (training-identical frame filters) into
--work-dir; --dataset scores an already-ingested dataset; --raw scores every labeled
frame of the given session dirs with no filtering (noisier ground truth).
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

INPUT_SIZE = 192
HEATMAP_SIZE = 48
VIEW_DIM = 8
SPAN = INPUT_SIZE / 2.0 * (HEATMAP_SIZE - 1) / HEATMAP_SIZE   # DSNT [-1,1] -> input px
KP_NAMES = ("tip", "mid", "hinge")


# ── Frames ──────────────────────────────────────────────────────────────

def ingest(captures: list[Path], work_dir: Path) -> Path:
    dest = work_dir / "ingested"
    if (dest / "labels").is_dir() and any((dest / "labels").glob("*.json")):
        print(f"[ingest] reusing {dest} (delete it to re-ingest)")
        return dest
    cmd = [sys.executable, str(Path(__file__).with_name("ingest_real_sessions.py")),
           "--dest", str(dest), "--expect-arm", "final_robot", "--qa-samples", "0"]
    for c in captures:
        cmd += ["--source", str(c)]
    print("[ingest]", " ".join(cmd))
    subprocess.run(cmd, check=True)
    return dest


def load_frames(root: Path, split: str):
    """RealCropDataset items for one split. 'all' = every frame (test_frac=1 puts every
    session window in the test slice); 'test' = the frozen grouped holdout (HOLDOUT_SEED,
    10 s session windows, test_frac 0.15) exactly as fine_tune.py carves it."""
    from dataset import RealCropDataset
    if split == "all":
        ds = RealCropDataset(root, split="test", test_frac=1.0, augment=False,
                             return_dict=True, view_dim=VIEW_DIM)
    else:
        ds = RealCropDataset(root, split=split, test_frac=0.15, augment=False,
                             return_dict=True, view_dim=VIEW_DIM)
    return ds


def score_frames(model_path: Path, ds, batch: int = 32) -> dict:
    import onnxruntime as ort
    sess = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    in_names = {i.name for i in sess.get_inputs()}
    out_names = [o.name for o in sess.get_outputs()]
    if "keypoints_norm" not in out_names:
        raise SystemExit(f"{model_path} has no keypoints_norm output ({out_names}); "
                         "re-export with scripts/export_onnx.py")

    dists, vis, ang_err, ang_true, sig, kept_stems = [], [], [], [], [], []
    for start in range(0, len(ds), batch):
        items = [ds[i] for i in range(start, min(start + batch, len(ds)))]
        feed = {"image": np.stack([it["image"].numpy() for it in items]).astype(np.float32)}
        if "view" in in_names:
            feed["view"] = np.stack([it["view"].numpy() for it in items]).astype(np.float32)
        out = dict(zip(out_names, sess.run(out_names, feed)))
        gt = np.stack([it["keypoints"].numpy() for it in items])
        dists.append(np.linalg.norm(out["keypoints_norm"] - gt, axis=-1) * SPAN)
        vis.append(np.stack([it["visible"].numpy() > 0.5 for it in items]))
        if "angle_degrees" in out:
            truth = np.array([float(it["angle"]) * 180.0 for it in items])
            ang_err.append(out["angle_degrees"].reshape(-1) - truth)
            ang_true.append(truth)
            if "angle_sigma_degrees" in out:
                sig.append(out["angle_sigma_degrees"].reshape(-1))
        kept_stems += ds.samples[start:start + len(items)]

    d, v = np.concatenate(dists), np.concatenate(vis)
    dv = d[v]
    res = {
        "n_frames": int(d.shape[0]),
        "definition": "PCK@T = share of VISIBLE keypoints whose keypoints_norm decode lies "
                      "within T px of the label in 192x192 model-input space",
        "visible_fraction": float(v.mean()),
        "pck3": float((dv < 3).mean()), "pck5": float((dv < 5).mean()),
        "pck10": float((dv < 10).mean()),
        "pck5_all_keypoints_legacy": float((d < 5).mean()),
        "mean_px_error": float(dv.mean()), "median_px_error": float(np.median(dv)),
        "p90_px_error": float(np.percentile(dv, 90)),
        "per_keypoint": {KP_NAMES[k] if k < len(KP_NAMES) else str(k): {
            "visible": int(v[:, k].sum()),
            "pck5": float((d[v[:, k], k] < 5).mean()) if v[:, k].any() else None}
            for k in range(d.shape[1])},
    }
    if ang_err:
        res["angle"] = angle_stats(np.concatenate(ang_err), np.concatenate(ang_true),
                                   np.concatenate(sig) if sig else None)
        res["angle"]["definition"] = ("angle_degrees head vs label hinge_angle_degrees "
                                      "(BLE encoder, model space), every scored frame")
    return res


def angle_stats(err: np.ndarray, truth: np.ndarray, sigma=None) -> dict:
    a = np.abs(err)
    pred = truth + err
    gain, offset = (np.polyfit(truth, pred, 1) if np.ptp(truth) > 1 else (float("nan"),) * 2)
    out = {"n": int(err.size), "mae_deg": float(a.mean()), "median_abs_deg": float(np.median(a)),
           "p90_abs_deg": float(np.percentile(a, 90)), "p95_abs_deg": float(np.percentile(a, 95)),
           "max_abs_deg": float(a.max()), "bias_deg": float(err.mean()),
           "within_10deg": float((a <= 10).mean()), "over_30deg": float((a > 30).mean()),
           "retained_gain": float(gain), "fit_offset_deg": float(offset),
           "truth_range_deg": [float(truth.min()), float(truth.max())], "by_20deg": {}}
    for lo in range(-140, 1, 20):
        m = (truth >= lo) & (truth < lo + 20)
        if m.any():
            out["by_20deg"][f"{lo}..{lo + 20}"] = {"n": int(m.sum()), "mae": float(a[m].mean()),
                                                    "bias": float(err[m].mean())}
    if sigma is not None:
        out["sigma_mean_deg"] = float(sigma.mean())
        out["within_1sigma"] = float((a <= sigma).mean())
    return out


# ── Secondary (stereo) camera frames ────────────────────────────────────
#
# Capture sessions also save the second passthrough camera (images_right/, described by
# label["stereo"]). The model only ever trains on the primary camera, so these are an
# extra real test set from a viewpoint it has not seen. Two facts make them usable only
# with care:
#   * stereo.camera_to_world_m is primary_pose(t) x primary_to_secondary: a pose at the
#     PRIMARY's exposure time. The secondary image was exposed at t + timestamp_offset_ms
#     (median ~-55 ms on 10/18, outliers of tens of seconds). We therefore re-derive the
#     label at t + offset: hinge angle and primary camera pose are interpolated between the
#     neighbouring 10 Hz labels, then the rigid primary_to_secondary is applied.
#   * The folder name is not the eye: stereo.camera names the secondary lens (10/18
#     sessions: "Left", 6.4 cm to the primary's left), so images_right/ held LEFT frames.

def _c2w(label_or_m) -> np.ndarray:
    m = label_or_m["camera_to_world_m"] if isinstance(label_or_m, dict) else label_or_m
    return np.array(m, dtype=float).reshape(4, 4)


def _interp_pose(a: np.ndarray, b: np.ndarray, w: float) -> np.ndarray:
    """Rigid pose between a (w=0) and b (w=1): lerp translation, rotate a toward b by w of
    the relative rotation (axis-angle, i.e. slerp)."""
    out = np.eye(4)
    out[:3, 3] = (1 - w) * a[:3, 3] + w * b[:3, 3]
    r = a[:3, :3].T @ b[:3, :3]
    ang = math.acos(np.clip((np.trace(r) - 1) / 2, -1, 1))
    if ang < 1e-9:
        out[:3, :3] = a[:3, :3]
        return out
    axis = np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]]) / (2 * math.sin(ang))
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    t = w * ang
    out[:3, :3] = a[:3, :3] @ (np.eye(3) + math.sin(t) * k + (1 - math.cos(t)) * (k @ k))
    return out


def build_secondary_dataset(session_dir: Path, dest: Path, max_offset_ms: float = 150.0,
                            max_neighbor_gap_s: float = 0.25, qa: int = 0) -> dict:
    """Write a RealCropDataset-compatible copy of one session's secondary-camera frames.

    Per frame: keypoints = label FK at the motion-compensated hinge angle projected
    through the secondary camera at the compensated pose; crop_rect = the runtime arc
    crop (rebuild_real_dataset.compute_arc_crop) computed for the secondary camera;
    intrinsics / camera_to_world_m = the secondary's, so the view vector matches it.
    Frames are kept only under the primary-frame gates ingest uses (aligned, priors
    valid, not a fallback crop, FK parity) plus |offset| <= max_offset_ms and labelled
    neighbours on both sides of t + offset."""
    import shutil
    from PIL import Image, ImageDraw
    from rebuild_real_dataset import (CropConfig, FrameGeometry, Intrinsics,
                                      compute_arc_crop, project)
    from ingest_real_sessions import parity_residual

    session = json.loads((session_dir / "session.json").read_text())
    cfg = CropConfig(session)
    labels = []
    for p in sorted((session_dir / "labels").glob("real_*.json")):
        d = json.loads(p.read_text())
        labels.append((p.stem, d))
    times = np.array([float(d.get("timestamp", np.nan)) for _, d in labels])

    (dest / "images").mkdir(parents=True, exist_ok=True)
    (dest / "labels").mkdir(parents=True, exist_ok=True)
    if qa:
        (dest / "qa").mkdir(exist_ok=True)
    counts = {"frames": len(labels)}

    def drop(reason):
        counts[reason] = counts.get(reason, 0) + 1

    kept, qa_left = [], qa
    for i, (stem, d) in enumerate(labels):
        st = d.get("stereo") or {}
        if not st.get("valid"):
            drop("no_stereo"); continue
        if not (d.get("alignment_confirmed") and d.get("priors_valid")) or d.get("crop_was_fallback"):
            drop("primary_gates"); continue
        if d.get("hinge_source") != "ble":
            drop("no_ble"); continue
        off = float(st.get("timestamp_offset_ms", np.nan))
        if not np.isfinite(off) or abs(off) > max_offset_ms:
            drop("offset_too_large"); continue
        try:
            if parity_residual(d) > 1.5:
                drop("fk_parity"); continue
        except (KeyError, TypeError, ValueError):
            drop("fk_parity"); continue
        img_path = session_dir / st["image_file"]
        if not img_path.exists():
            drop("missing_image"); continue

        # Compensate to the secondary exposure time.
        t2 = times[i] + off / 1000.0
        j = i - 1 if off < 0 else i + 1
        if not (0 <= j < len(labels)) or abs(times[j] - times[i]) > max_neighbor_gap_s \
                or labels[j][1].get("hinge_source") != "ble":
            drop("no_neighbor"); continue
        dn = labels[j][1]
        w = (t2 - times[i]) / (times[j] - times[i])
        theta_i, theta_j = float(d["hinge_angle_degrees"]), float(dn["hinge_angle_degrees"])
        theta2 = theta_i + w * (theta_j - theta_i)
        c2w_primary = _interp_pose(_c2w(d), _c2w(dn), w)
        rel = np.array(st["primary_to_secondary_m"], dtype=float).reshape(4, 4)
        c2w2 = c2w_primary @ rel
        # Cross-check: at w=0 the rel route must reproduce the stored secondary pose.
        stored_err = float(np.abs(_c2w(d) @ rel - _c2w(st["camera_to_world_m"])).max())

        # The crop port must reproduce the primary's recorded runtime crop, or a secondary
        # crop computed with it would not be what the headset would have fed the model.
        pcrop, pok = compute_arc_crop(FrameGeometry(d), Intrinsics.from_dict(d["intrinsics"]), cfg)
        counts["primary_crop_checked"] = counts.get("primary_crop_checked", 0) + 1
        if pok and all(pcrop[k] == d["crop_rect"][k] for k in ("x", "y", "width", "height")):
            counts["primary_crop_exact"] = counts.get("primary_crop_exact", 0) + 1

        geom = FrameGeometry(d)
        geom.hinge_deg = theta2
        geom.world_to_cam = np.linalg.inv(c2w2)
        intr2 = Intrinsics.from_dict(st["intrinsics"])
        crop, ok = compute_arc_crop(geom, intr2, cfg)
        if not ok:
            drop("arc_crop_failed"); continue
        worlds = geom.keypoints_world(theta2)
        kps, inside = [], 0
        for kp in d["keypoints"]:
            pt = project(worlds[kp["name"]], geom.world_to_cam, intr2)
            if pt is None:
                kps.append({**kp, "x": -1.0, "y": -1.0, "visible": False}); continue
            in_crop = (crop["x"] <= pt[0] < crop["x"] + crop["width"]
                       and crop["y"] <= pt[1] < crop["y"] + crop["height"])
            vis = bool(kp.get("visible", True) and not kp.get("hand_occluded", False) and in_crop)
            inside += vis
            kps.append({**kp, "x": float(pt[0]), "y": float(pt[1]), "visible": vis})
        hinge_vis = any(k["name"] == "elbow_hinge" and k["visible"] for k in kps)
        if not hinge_vis or inside < 2:
            drop("keypoints_outside_crop"); continue

        head_rot = math.degrees(math.acos(np.clip((np.trace(_c2w(d)[:3, :3].T @ c2w_primary[:3, :3]) - 1) / 2, -1, 1)))
        new = dict(d)
        new.update({
            "keypoints": kps, "intrinsics": st["intrinsics"], "camera_to_world_m": c2w2.reshape(-1).tolist(),
            "crop_rect": crop, "hinge_angle_degrees": theta2, "image_file": f"{stem}.jpg",
            "stereo_eval": {"source_label": stem, "camera": st.get("camera"), "offset_ms": off,
                            "hinge_shift_deg": theta2 - theta_i, "head_rot_shift_deg": head_rot,
                            "head_move_shift_m": float(np.linalg.norm(c2w_primary[:3, 3] - _c2w(d)[:3, 3])),
                            "stored_pose_crosscheck_max_abs": stored_err},
        })
        new.pop("view_features", None)          # recomputed by view_features.from_label
        shutil.copyfile(img_path, dest / "images" / f"{stem}.jpg")
        (dest / "labels" / f"{stem}.json").write_text(json.dumps(new))
        kept.append(new["stereo_eval"])

        if qa_left > 0 and (len(kept) % max(1, 40) == 1):
            im = Image.open(img_path).convert("RGB")
            dr = ImageDraw.Draw(im)
            dr.rectangle([crop["x"], crop["y"], crop["x"] + crop["width"], crop["y"] + crop["height"]],
                         outline=(255, 210, 0), width=3)
            for k, col in zip(kps, ((255, 140, 0), (0, 220, 0), (0, 200, 255))):
                if k["x"] >= 0:
                    dr.ellipse([k["x"] - 7, k["y"] - 7, k["x"] + 7, k["y"] + 7], outline=col, width=3)
            dr.text((10, 10), f"{stem} {st.get('camera')} off={off:.0f}ms theta={theta2:.1f}", fill=(255, 255, 0))
            im.save(dest / "qa" / f"qa_{stem}.jpg", quality=85)
            qa_left -= 1

    counts["kept"] = len(kept)
    if kept:
        off = np.array([k["offset_ms"] for k in kept])
        sh = np.abs([k["hinge_shift_deg"] for k in kept])
        counts.update({"camera": sorted({str(k["camera"]) for k in kept}),
                       "offset_ms_median": float(np.median(off)),
                       "hinge_shift_deg_median": float(np.median(sh)),
                       "hinge_shift_deg_p90": float(np.percentile(sh, 90)),
                       "pose_crosscheck_max_abs": float(max(k["stored_pose_crosscheck_max_abs"] for k in kept))})
    (dest / "build_report.json").write_text(json.dumps(counts, indent=2))
    return counts


def secondary_subsets(root: Path, static_deg: float, static_head_deg: float,
                      test_windows: set | None) -> dict:
    """Stems of the secondary dataset per subset: all / static (compensation barely moved
    the label) / in the primary's frozen-test windows (poses the model never trained on)."""
    out = {"all": [], "static": [], "test_windows": []}
    for p in sorted((root / "labels").glob("real_*.json")):
        d = json.loads(p.read_text())
        se = d["stereo_eval"]
        out["all"].append(p.stem)
        if abs(se["hinge_shift_deg"]) <= static_deg and se["head_rot_shift_deg"] <= static_head_deg:
            out["static"].append(p.stem)
        key = f"{d.get('capture_session')}:{int(float(d.get('timestamp', 0.0)) // 10.0)}"
        if test_windows is not None and key in test_windows:
            out["test_windows"].append(p.stem)
    return out


def frozen_test_windows(primary_root: Path) -> set:
    """(session:10 s window) keys of the primary dataset's frozen grouped test split."""
    ds = load_frames(primary_root, "test")
    keys = set()
    for stem in ds.samples:
        d = json.loads((primary_root / "labels" / f"{stem}.json").read_text())
        keys.add(f"{d.get('capture_session')}:{int(float(d.get('timestamp', 0.0)) // 10.0)}")
    return keys


# ── On-device calibration CSVs (live angle error) ───────────────────────

def score_cal_csvs(paths: list[str]) -> dict | None:
    rows = []
    for p in paths:
        with open(p, encoding="utf-8", errors="replace") as f:
            lines = [l for l in f if not l.startswith("#")]
        if not lines:
            continue
        hdr = lines[0].strip().split(",")
        for l in lines[1:]:
            vals = l.strip().split(",")
            if len(vals) == len(hdr):
                rows.append(dict(zip(hdr, vals)))
    if not rows:
        return None

    def col(name, sel):
        return np.array([float(r[name]) for r in rows if sel(r)])

    out = {"files": paths, "definition": "raw_model_angle_deg vs time-aligned BLE "
           "(ble_model_clamped_deg) as computed on the headset during Calibrate Vision"}
    for label, sel in (("all_paired", lambda r: True),
                       ("passed_runtime_gates", lambda r: r.get("passed_estimator_gates") == "1")):
        raw, ble = col("raw_model_angle_deg", sel), col("ble_model_clamped_deg", sel)
        if raw.size:
            out[label] = angle_stats(raw - ble, ble)
    n = len(rows)
    out["gate_pass_rate"] = sum(r.get("passed_estimator_gates") == "1" for r in rows) / n
    return out


# ── Logcat: rates and latency ───────────────────────────────────────────

PERF = re.compile(r"\[TrackingPerf\] ([\d.]+)s app=([\d.]+)fps .*?cam=([\d.]+)fps "
                  r"camLag=(\d+|n/a)m?s? .*?det=([\d.]+)/s emitted=(\d+) .*?infer avg=(\d+) .*?"
                  r"e2e avg=(\d+) .*?vision=(on|off)")
BLE_RX = re.compile(r"^(\d\d-\d\d \d\d:\d\d:\d\d\.\d+).*\[BLE\] RX #\d+ .*pkts=(\d+)")
MODEL = re.compile(r"\[ForearmKeypointDetector\] Model inputs=.*")


def score_logs(paths: list[str]) -> dict | None:
    perf, ble, model_lines = [], [], []
    for p in paths:
        with open(p, encoding="utf-8", errors="replace") as f:
            for line in f:
                m = PERF.search(line)
                if m:
                    perf.append(m.groups())
                m = BLE_RX.search(line)
                if m:
                    ble.append((datetime.strptime("2000-" + m.group(1), "%Y-%m-%d %H:%M:%S.%f"),
                                int(m.group(2))))
                m = MODEL.search(line)
                if m:
                    model_lines.append(m.group(0))
    if not perf and not ble:
        return None
    out = {"files": paths, "platform": "Quest logcat (on-device numbers)",
           "model_load_lines": sorted(set(model_lines))}
    on = [g for g in perf if g[8] == "on"]
    if on:
        span = np.array([float(g[0]) for g in on])
        w = span / span.sum()

        def wavg(i):
            return float(np.sum(w * np.array([float(g[i]) for g in on])))
        lag = [float(g[3]) for g in on if g[3] != "n/a"]
        out["vision_on"] = {
            "windows": len(on), "seconds": float(span.sum()),
            "app_fps": wavg(1), "camera_fps": wavg(2), "detections_per_s": wavg(4),
            "emitted_per_s": float(sum(int(g[5]) for g in on) / span.sum()),
            "inference_ms_avg": wavg(6), "end_to_end_ms_avg": wavg(7),
            "camera_lag_ms_avg": float(np.mean(lag)) if lag else None,
            "note": "detections_per_s = completed CNN inferences; emitted_per_s = results "
                    "handed to the estimator; e2e = dispatch -> readback (excludes camera lag)",
        }
    off = [g for g in perf if g[8] == "off"]
    if off:
        out["vision_off_app_fps"] = float(np.mean([float(g[1]) for g in off]))
    if len(ble) >= 2:
        # pkts is a running counter; rate over consecutive samples, skipping reconnects.
        rates = [(b[1] - a[1]) / (b[0] - a[0]).total_seconds() for a, b in zip(ble, ble[1:])
                 if b[1] > a[1] and 0 < (b[0] - a[0]).total_seconds() < 30]
        if rates:
            out["ble_packets_per_s_median"] = float(np.median(rates))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", type=Path, required=True)
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--captures", type=Path, action="append",
                     help="Pulled real_captures_full dir (contains session_*); ingested first.")
    src.add_argument("--dataset", type=Path, help="Already-ingested real dataset dir.")
    src.add_argument("--raw", type=Path, action="append",
                     help="Session dir scored as-is (no ingest filters).")
    ap.add_argument("--split", choices=("all", "test", "val", "train"), default="all")
    ap.add_argument("--secondary", action="store_true",
                    help="Also score the second passthrough camera (images_right/) of every "
                         "session, motion-compensated to its exposure time. Needs --captures or --raw.")
    ap.add_argument("--max-offset-ms", type=float, default=150.0)
    ap.add_argument("--static-deg", type=float, default=1.0,
                    help="'static' subset: compensation moved the hinge label by <= this.")
    ap.add_argument("--static-head-deg", type=float, default=0.5)
    ap.add_argument("--qa", type=int, default=12, help="Secondary QA overlays per session.")
    ap.add_argument("--work-dir", type=Path, default=None)
    ap.add_argument("--log", action="append", default=[], help="Quest logcat text dump(s).")
    ap.add_argument("--cal-csv", action="append", default=[], help="vision_cal_*.csv (globs ok).")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    report = {"model": str(args.model), "split": args.split}
    roots = []
    if args.captures:
        roots = [ingest(args.captures, args.work_dir or args.out.parent / "arm_demo_work")]
    elif args.dataset:
        roots = [args.dataset]
    elif args.raw:
        roots = args.raw
    for root in roots:
        ds = load_frames(root, args.split)
        report.setdefault("frames", {})[str(root)] = score_frames(args.model, ds)

    if args.secondary:
        sessions = ([s for c in args.captures for s in sorted(c.glob("session_*"))] if args.captures
                    else list(args.raw or []))
        if not sessions:
            raise SystemExit("--secondary needs --captures or --raw session dirs")
        work = args.work_dir or args.out.parent / "arm_demo_work"
        test_windows = frozen_test_windows(roots[0]) if args.captures else None
        for sdir in sessions:
            dest = work / "secondary" / sdir.name
            if dest.exists():
                import shutil
                shutil.rmtree(dest)
            build = build_secondary_dataset(sdir, dest, args.max_offset_ms, qa=args.qa)
            entry = {"build": build}
            if build["kept"]:
                subsets = secondary_subsets(dest, args.static_deg, args.static_head_deg, test_windows)
                ds = load_frames(dest, "all")
                full = list(ds.samples)
                for name, stems in subsets.items():
                    if not stems:
                        continue
                    keep = set(stems)
                    ds.samples = [s for s in full if s in keep]
                    entry[name] = score_frames(args.model, ds)
            report.setdefault("secondary", {})[str(sdir)] = entry

    cal = [p for pat in args.cal_csv for p in sorted(glob.glob(pat)) if not p.endswith("_tau.csv")]
    if cal:
        report["live_angle"] = score_cal_csvs(cal)
    if args.log:
        report["device"] = score_logs(args.log)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2))
    print_summary(report)
    print(f"\nwrote {args.out}")


def print_summary(r):
    for root, f in (r.get("frames") or {}).items():
        print(f"\n== frames: {root} [{r['split']}]  n={f['n_frames']}")
        print(f"   PCK@5 {f['pck5']:.1%} (visible kps; legacy all-kp {f['pck5_all_keypoints_legacy']:.1%})"
              f"  PCK@3 {f['pck3']:.1%}  PCK@10 {f['pck10']:.1%}  mean {f['mean_px_error']:.2f} px")
        print("   per kp: " + ", ".join(f"{k} {v['pck5']:.1%} (n={v['visible']})" if v["pck5"] is not None
                                       else f"{k} never visible" for k, v in f["per_keypoint"].items()))
        a = f.get("angle")
        if a:
            print(f"   angle vs BLE: MAE {a['mae_deg']:.2f}  median {a['median_abs_deg']:.2f}  "
                  f"p90 {a['p90_abs_deg']:.1f}  within10 {a['within_10deg']:.0%}  gain {a['retained_gain']:.2f}")
    for sdir, e in (r.get("secondary") or {}).items():
        b = e["build"]
        print(f"\n== secondary camera {b.get('camera')}: {sdir}\n   kept {b['kept']}/{b['frames']}"
              f"  offset median {b.get('offset_ms_median', float('nan')):.0f} ms"
              f"  compensation |dtheta| median {b.get('hinge_shift_deg_median', float('nan')):.2f}"
              f" p90 {b.get('hinge_shift_deg_p90', float('nan')):.2f} deg"
              f"  primary crop parity {b.get('primary_crop_exact', 0)}/{b.get('primary_crop_checked', 0)}")
        for name in ("all", "static", "test_windows"):
            f = e.get(name)
            if f:
                a = f.get("angle") or {}
                print(f"   [{name:12s}] n={f['n_frames']:4d}  PCK@5 {f['pck5']:.1%}  mean {f['mean_px_error']:.2f} px"
                      + (f"  angle MAE {a['mae_deg']:.2f} median {a['median_abs_deg']:.2f}" if a else ""))
    la = r.get("live_angle")
    if la:
        for k in ("all_paired", "passed_runtime_gates"):
            if k in la:
                a = la[k]
                print(f"\n== live (headset) angle, {k}: n={a['n']} MAE {a['mae_deg']:.2f}  "
                      f"median {a['median_abs_deg']:.2f}  p90 {a['p90_abs_deg']:.1f}")
        print(f"   gate pass rate {la['gate_pass_rate']:.0%}")
    dv = r.get("device")
    if dv and "vision_on" in dv:
        v = dv["vision_on"]
        print(f"\n== device (vision on, {v['seconds']:.0f} s): app {v['app_fps']:.1f} fps, camera "
              f"{v['camera_fps']:.1f} fps, CNN {v['detections_per_s']:.1f}/s, e2e {v['end_to_end_ms_avg']:.0f} ms"
              + (f", camLag {v['camera_lag_ms_avg']:.0f} ms" if v["camera_lag_ms_avg"] else ""))
    if dv and "ble_packets_per_s_median" in dv:
        print(f"   BLE {dv['ble_packets_per_s_median']:.1f} packets/s")


if __name__ == "__main__":
    main()
