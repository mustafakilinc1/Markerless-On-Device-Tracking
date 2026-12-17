"""Ingest pulled on-device capture sessions into a new real dataset version.

    adb pull /sdcard/Android/data/<package>/files/real_captures_full/ pulled/
    python scripts/ingest_real_sessions.py --source pulled/real_captures_full \
        --dest datasets/real/v004 --expect-arm final_robot

`rebuild_real_dataset.py` repairs v002-era labels and must NOT be run on a fresh session:
its intrinsics "correction" assumes the pre-2026-08-19 anisotropic squash. This script is
the path for new captures. It never modifies the source.

Per session it checks what the labels depend on but cannot prove themselves:

* **Arm geometry.** Labels are only valid for the model trained on the same keypoint
  definitions. Since 2026-10-13 the runtime uses the final_robot scan (tip
  (0.06,-1.66,0.45), identity base); older builds labelled the forearm2 scan's tip
  (0,1.27,-0.24) under a 180-degree base. `--expect-arm` refuses the wrong one.
* **Image orientation.** Builds before 2026-10-13 wrote every full frame upside-down
  relative to its labels (a fixed `flip_vertically: true`; EncodeArrayToJPG treats row 0
  as the image bottom), and their on-device QA overlays hid it. Those sessions have no
  `capture.readback_rows` and need `--legacy-orientation unflip`. Newer builds measure
  the readback order per session and write consistent images.
* **Editor sessions** (D3D12, simulated frames) are refused unless `--allow-editor`.

Per frame it keeps only labels that are trustworthy and useful:

* alignment confirmed, priors valid, fresh BLE (`--max-hinge-age`), not a fallback crop;
* FK parity: every keypoint is re-derived from the label's stored 3D state and must
  reproduce the stored pixel within `--parity-tol` px - catches serialization or FK drift;
* motion: at the arm's angular velocity, the sensor-to-exposure gap (hinge age + camera
  lag) must not move the angle by more than `--max-motion-error-deg`;
* visibility: elbow_hinge plus `--min-visible` keypoints inside the crop;
* near-duplicates of the previous kept frame (static arm, static head) are dropped, so a
  minute of standing still does not outweigh a sweep.

Output stems are `real_<session>_<index>`, so sessions never collide; every label carries
`capture_session` so splits can group on it. The manifest is stamped `pending_qa` until
the overlays in `<dest>/qa` (rendered from the FINAL labels on the FINAL pixels) are
reviewed and the script is rerun with `--qa-ack`, or the manifest is stamped by hand.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image

from rebuild_real_dataset import (
    KEYPOINT_ORDER,
    FrameGeometry,
    Intrinsics,
    atomic_json,
    project,
    render_overlay,
)

KNOWN_ARMS = {
    "final_robot": {"forearm_splat_asset": "robot_arm_150k_forearm",
                    "tip_local": (0.06, -1.66, 0.45)},
    "forearm2": {"forearm_splat_asset": "forearm2",
                 "tip_local": (0.0, 1.27, -0.24)},
}


# ── Session discovery and session-level checks ───────────────────────────────

def discover_sessions(sources: list[Path]) -> list[Path]:
    """A source is either one session directory or a directory of them.

    Builds before 2026-10-13 wrote a single flat real_captures_full/ (which a second
    app launch overwrote), so a flat directory is accepted as one legacy session.
    """
    found: list[Path] = []
    for source in sources:
        if (source / "session.json").exists() and (source / "labels").is_dir():
            found.append(source)
            continue
        nested = sorted(p for p in source.iterdir()
                        if p.is_dir() and (p / "session.json").exists()) if source.is_dir() else []
        if not nested:
            raise SystemExit(f"{source}: no session.json here or in any subdirectory")
        found.extend(nested)
    return found


def identify_arm(session: dict, first_label: dict | None) -> str:
    geometry = session.get("arm_geometry") or {}
    asset = geometry.get("forearm_splat_asset")
    for name, arm in KNOWN_ARMS.items():
        if asset and asset == arm["forearm_splat_asset"]:
            return name
    tip = None
    if geometry.get("tip_local"):
        tip = [geometry["tip_local"][k] for k in "xyz"]
    elif first_label:
        for kp in first_label.get("kp_local", []):
            if kp["name"] == "forearm_tip":
                tip = [kp["local_position"][k] for k in "xyz"]
    if tip is not None:
        for name, arm in KNOWN_ARMS.items():
            if np.allclose(tip, arm["tip_local"], atol=1e-3):
                return name
    return "unknown"


def orientation_of(session: dict) -> str:
    capture = session.get("capture") or {}
    rows = capture.get("readback_rows")
    if rows in ("bottom_up", "top_down"):
        return "probed"
    if rows is not None:
        return f"probe:{rows}"  # probe ran but was inconclusive or failed
    return "legacy_flip_true" if capture.get("flip_vertically", True) else "legacy_flip_false"


def session_tag(path: Path, session: dict) -> str:
    name = session.get("capture_session") or path.name
    tag = name[len("session_"):] if name.startswith("session_") else name
    if not tag or tag == "real_captures_full":
        started = session.get("started_at", "")
        tag = "legacy_" + "".join(ch for ch in started[:19] if ch.isdigit()) if started else "legacy"
    return tag


# ── Per-frame checks ─────────────────────────────────────────────────────────

def camera_pose(label: dict) -> tuple[np.ndarray, np.ndarray]:
    m = np.array(label["camera_to_world_m"], dtype=float).reshape(4, 4)
    return m[:3, 3], m[:3, :3]


def rotation_deg(a: np.ndarray, b: np.ndarray) -> float:
    cos = (np.trace(a.T @ b) - 1.0) * 0.5
    return math.degrees(math.acos(max(-1.0, min(1.0, cos))))


def parity_residual(label: dict) -> float:
    """Max distance between stored keypoints and ones re-derived from the 3D state."""
    geom = FrameGeometry(label)
    worlds = geom.keypoints_world()
    intr = Intrinsics.from_dict(label["intrinsics"])
    worst = 0.0
    for kp in label["keypoints"]:
        pt = project(worlds[kp["name"]], geom.world_to_cam, intr)
        if pt is None:
            if kp["visible"]:
                return math.inf
            continue
        worst = max(worst, math.hypot(pt[0] - kp["x"], pt[1] - kp["y"]))
    return worst


def visible_in_crop(label: dict) -> dict[str, bool]:
    c = label["crop_rect"]
    x0, y0, x1, y1 = c["x"], c["y"], c["x"] + c["width"], c["y"] + c["height"]
    return {kp["name"]: bool(kp["visible"] and x0 <= kp["x"] < x1 and y0 <= kp["y"] < y1)
            for kp in label["keypoints"]}


def angular_velocity(frames: list[dict], i: int, window_s: float = 0.35) -> float:
    """deg/s at frame i from the nearest neighbours within a window (central if possible)."""
    t = frames[i]["timestamp"]
    lo = hi = None
    for j in range(i - 1, -1, -1):
        if t - frames[j]["timestamp"] > window_s:
            break
        lo = j
    for j in range(i + 1, len(frames)):
        if frames[j]["timestamp"] - t > window_s:
            break
        hi = j
    a = lo if lo is not None else i
    b = hi if hi is not None else i
    dt = frames[b]["timestamp"] - frames[a]["timestamp"]
    if a == b or dt <= 1e-4:
        return 0.0
    return (frames[b]["hinge_angle_degrees"] - frames[a]["hinge_angle_degrees"]) / dt


# ── Driver ───────────────────────────────────────────────────────────────────

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--source", type=Path, action="append", required=True,
                    help="Pulled session dir, or a dir of session_* dirs. Repeatable.")
    ap.add_argument("--dest", type=Path, required=True, help="New dataset dir, e.g. datasets/real/v004.")
    ap.add_argument("--expect-arm", choices=sorted(KNOWN_ARMS), default="final_robot",
                    help="Arm geometry the labels must use (default final_robot).")
    ap.add_argument("--legacy-orientation", choices=("unflip", "keep"),
                    help="Required for sessions from builds before 2026-10-13: 'unflip' "
                         "flips their images vertically on copy so they match their labels.")
    ap.add_argument("--allow-editor", action="store_true", help="Accept Editor test sessions.")
    ap.add_argument("--max-hinge-age", type=float, default=0.15, help="Seconds (runtime gate is 0.3).")
    ap.add_argument("--max-motion-error-deg", type=float, default=2.0)
    ap.add_argument("--assumed-lag-ms", type=float, default=30.0,
                    help="Camera lag used when a label does not record one.")
    ap.add_argument("--parity-tol", type=float, default=1.5, help="Pixels.")
    ap.add_argument("--min-visible", type=int, default=2,
                    help="Keypoints that must be inside the crop (elbow_hinge always required).")
    ap.add_argument("--keep-fallback-crops", action="store_true")
    ap.add_argument("--no-dedupe", action="store_true")
    ap.add_argument("--dedupe-angle-deg", type=float, default=0.5)
    ap.add_argument("--dedupe-move-m", type=float, default=0.005)
    ap.add_argument("--dedupe-rot-deg", type=float, default=0.5)
    ap.add_argument("--qa-samples", type=int, default=60)
    ap.add_argument("--qa-ack", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="Check and report; write nothing.")
    args = ap.parse_args()

    dest = args.dest.resolve()
    if not args.dry_run and dest.exists() and any(dest.iterdir()):
        raise SystemExit(f"destination is not empty: {dest}")

    sessions = discover_sessions([s.resolve() for s in args.source])
    reasons: Counter = Counter()
    per_session: dict[str, Counter] = defaultdict(Counter)
    kept: list[tuple[Path, str, dict, str, bool]] = []  # (src_image, out_stem, label, session tag, unflip)
    session_meta: dict[str, dict] = {}
    blocking: list[str] = []

    for spath in sessions:
        session = json.loads((spath / "session.json").read_text(encoding="utf-8"))
        label_paths = sorted((spath / "labels").glob("*.json"))
        images = sorted((spath / "images").glob("*.jpg"))
        tag = session_tag(spath, session)
        first = json.loads(label_paths[0].read_text(encoding="utf-8")) if label_paths else None
        arm = identify_arm(session, first)
        orient = orientation_of(session)
        capture = session.get("capture") or {}
        print(f"\n[{tag}] {spath}")
        print(f"  frames {len(images)}, labels {len(label_paths)}, arm {arm}, orientation {orient}, "
              f"api {capture.get('graphics_api', '?')}")

        problems = []
        if arm != args.expect_arm:
            problems.append(f"arm geometry is '{arm}', expected '{args.expect_arm}' - these labels "
                            "describe a different keypoint definition than the model")
        if capture.get("editor") and not args.allow_editor:
            problems.append("Editor session (simulated frames); pass --allow-editor for tests")
        unflip = False
        if orient.startswith("legacy"):
            if orient == "legacy_flip_true":
                if args.legacy_orientation is None:
                    problems.append("captured by a pre-2026-10-13 build: images are upside-down "
                                    "relative to labels. Pass --legacy-orientation unflip "
                                    "(then confirm in the QA overlays)")
                unflip = args.legacy_orientation == "unflip"
        elif orient != "probed":
            problems.append(f"orientation probe did not conclude ({orient}); the serialized "
                            "fallback was used - verify the QA overlays and ingest it alone")
        intr = session.get("intrinsics") or {}
        if intr and abs(intr["fx"] - intr["fy"]) > 1e-3 * intr["fx"]:
            problems.append(f"anisotropic intrinsics fx={intr['fx']} fy={intr['fy']} - a pre-2026-08-19 "
                            "session; use rebuild_real_dataset.py")
        if problems:
            for p in problems:
                print(f"  BLOCKED: {p}")
            blocking.extend(f"{tag}: {p}" for p in problems)
            continue

        session_meta[tag] = {**session, "_source_dir": str(spath), "_arm": arm,
                             "_orientation": orient, "_unflipped": unflip}
        stats = per_session[tag]
        stats["images"] = len(images)
        stats["unlabeled"] = len(images) - len(label_paths)

        frames = []
        for lp in label_paths:
            label = json.loads(lp.read_text(encoding="utf-8"))
            label["_stem"] = lp.stem
            frames.append(label)
        frames.sort(key=lambda f: (f.get("timestamp", 0.0), f["_stem"]))

        last_kept = None
        for i, label in enumerate(frames):
            def reject(reason: str) -> None:
                reasons[reason] += 1
                stats[reason] += 1

            if label.get("schema_version") != 2:
                reject("not_schema_v2"); continue
            if not label.get("alignment_confirmed"):
                reject("alignment_unconfirmed"); continue
            if not label.get("priors_valid", True):
                reject("priors_invalid"); continue
            if label.get("hinge_age_seconds", math.inf) > args.max_hinge_age:
                reject("stale_hinge"); continue
            if label.get("crop_was_fallback") and not args.keep_fallback_crops:
                reject("fallback_crop"); continue

            vis = visible_in_crop(label)
            if not vis.get("elbow_hinge") or sum(vis.values()) < args.min_visible:
                reject("keypoints_outside_crop"); continue

            residual = parity_residual(label)
            if residual > args.parity_tol:
                reject("fk_parity"); continue

            lag_ms = label.get("camera_lag_ms", -1.0)
            lag = (lag_ms if lag_ms is not None and lag_ms >= 0 else args.assumed_lag_ms) / 1000.0
            motion_err = abs(angular_velocity(frames, i)) * (label["hinge_age_seconds"] + lag)
            if motion_err > args.max_motion_error_deg:
                reject("motion_blurred_label"); continue

            pos, rot = camera_pose(label)
            if last_kept is not None and not args.no_dedupe:
                lpos, lrot, lang = last_kept
                if (abs(label["hinge_angle_degrees"] - lang) < args.dedupe_angle_deg
                        and np.linalg.norm(pos - lpos) < args.dedupe_move_m
                        and rotation_deg(rot, lrot) < args.dedupe_rot_deg):
                    reject("near_duplicate"); continue

            image_name = label.get("image_file") or f"{label['_stem']}.jpg"
            src_image = spath / "images" / image_name
            if not src_image.exists():
                reject("missing_image"); continue
            try:
                with Image.open(src_image) as im:
                    size = im.size
                    im.load()  # truncated writes (app killed mid-encode) fail here
            except Exception:
                reject("corrupt_image"); continue
            if size != (label["image_width"], label["image_height"]):
                reject("size_mismatch"); continue

            last_kept = (pos, rot, label["hinge_angle_degrees"])
            out_stem = f"real_{tag}_{int(label.get('frame_index', i)):05d}"
            kept.append((src_image, out_stem, label, tag, unflip))
            stats["kept"] += 1

        print("  " + ", ".join(f"{k} {v}" for k, v in sorted(stats.items())))

    if blocking:
        print("\nINGEST BLOCKED:")
        for b in blocking:
            print(f"  - {b}")
        raise SystemExit(1)
    if not kept:
        raise SystemExit("no frames survived the filters")

    angles = np.array([k[2]["hinge_angle_degrees"] for k in kept])
    hist, edges = np.histogram(angles, bins=np.arange(-150, 11, 10))
    print(f"\nkept {len(kept)} frames from {len(session_meta)} session(s); rejected: "
          + (", ".join(f"{k} {v}" for k, v in reasons.most_common()) or "none"))
    print("hinge-angle coverage of kept frames (10-degree bins):")
    peak = max(hist.max(), 1)
    for count, lo in zip(hist, edges[:-1]):
        print(f"  {lo:5.0f}..{lo + 10:4.0f}  {count:6d}  {'#' * int(40 * count / peak)}")
    empty = [f"{lo:.0f}..{lo + 10:.0f}" for count, lo in zip(hist, edges[:-1]) if count == 0 and -140 <= lo < 0]
    if empty:
        print(f"  NOTE: no frames in {', '.join(empty)} - the fine-tune cannot learn those angles")

    if args.dry_run:
        print("\n--dry-run: nothing written")
        return

    for sub in ("images", "labels", "qa", "sessions"):
        (dest / sub).mkdir(parents=True, exist_ok=True)
    stereo_copied = 0

    qa_every = max(1, len(kept) // args.qa_samples) if args.qa_samples else 0
    rendered = 0
    for n, (src_image, out_stem, label, tag, unflip) in enumerate(kept):
        out_image = dest / "images" / f"{out_stem}.jpg"
        if unflip:
            with Image.open(src_image) as im:
                im.transpose(Image.Transpose.FLIP_TOP_BOTTOM).save(out_image, quality=95)
        else:
            shutil.copy2(src_image, out_image)

        out = {k: v for k, v in label.items() if not k.startswith("_")}
        out["image_file"] = out_image.name

        # Second-camera image (stereo pilot data, 2026-10-14). Copied beside the primary
        # under the same stem; a missing file just marks the pair invalid.
        stereo = out.get("stereo") or {}
        if stereo.get("valid") and stereo.get("image_file"):
            src_right = src_image.parent.parent / stereo["image_file"]
            if src_right.exists():
                (dest / "images_right").mkdir(parents=True, exist_ok=True)
                out_right = dest / "images_right" / f"{out_stem}.jpg"
                if unflip:
                    with Image.open(src_right) as im:
                        im.transpose(Image.Transpose.FLIP_TOP_BOTTOM).save(out_right, quality=95)
                else:
                    shutil.copy2(src_right, out_right)
                stereo["image_file"] = f"images_right/{out_right.name}"
                stereo_copied += 1
            else:
                stereo["valid"] = False
                stereo["invalid_reason"] = "image missing at ingest"
            out["stereo"] = stereo
        out["capture_session"] = out.get("capture_session") or f"session_{tag}"
        out["image_transform"] = {"horizontal_mirror": False, "vertical_mirror": False,
                                  "pixel_mapping": "identity"}
        out["ingest"] = {"source_stem": label["_stem"], "source_image": src_image.name,
                         "image_unflipped": unflip}
        atomic_json(dest / "labels" / f"{out_stem}.json", out)

        if qa_every and n % qa_every == 0:
            render_overlay(out_image, out, dest / "qa" / f"qa_{out_stem}.jpg")
            rendered += 1

    for tag, meta in session_meta.items():
        atomic_json(dest / "sessions" / f"session_{tag}.json", meta)
    first_tag = next(iter(session_meta))
    combined = {k: v for k, v in session_meta[first_tag].items() if not k.startswith("_")}
    combined["sessions"] = sorted(session_meta)
    combined["note"] = "Fields above are from the first session; per-session files are in sessions/."
    atomic_json(dest / "session.json", combined)

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "sources": [str(s) for s in sessions],
        "expect_arm": args.expect_arm,
        "kept": len(kept),
        "rejected": dict(reasons),
        "per_session": {k: dict(v) for k, v in per_session.items()},
        "angle_histogram": {f"{lo:.0f}": int(c) for c, lo in zip(hist, edges[:-1])},
        "filters": {k: getattr(args, k) for k in (
            "max_hinge_age", "max_motion_error_deg", "assumed_lag_ms", "parity_tol",
            "min_visible", "keep_fallback_crops", "no_dedupe", "dedupe_angle_deg",
            "dedupe_move_m", "dedupe_rot_deg", "legacy_orientation")},
    }
    atomic_json(dest / "ingest_report.json", report)
    status = "ready" if args.qa_ack else "pending_qa"
    atomic_json(dest / "manifest.json", {
        "schema_version": 1,
        "dataset_id": f"real-{dest.name}",
        "kind": "real",
        "version": dest.name,
        "status": status,
        "images": len(kept),
        "stereo_pairs": stereo_copied,
        "labels": len(kept),
        "holdout_seed": 1337,
        "arm_geometry": args.expect_arm,
        "notes": (f"Ingested from {len(session_meta)} on-device session(s) by "
                  "scripts/ingest_real_sessions.py; see ingest_report.json. Run "
                  "scripts/build_dataset_manifest.py to fill in hashes."),
    })
    print(f"\nWrote {dest} ({len(kept)} frames, {rendered} QA overlays, status: {status})")
    if not args.qa_ack:
        print(f"Review {dest / 'qa'} - every marker must sit on the arm, text must read upright -")
        print("then rerun with --qa-ack into a fresh --dest, or stamp the manifest by hand.")


if __name__ == "__main__":
    main()
