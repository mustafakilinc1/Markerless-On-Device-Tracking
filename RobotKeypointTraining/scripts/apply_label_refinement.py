"""Write a NEW real-dataset version whose labels are re-derived under the per-session
base-pose correction solved by the Unity replay harness (GeometryReplaySelfTest stage I).

    python scripts/apply_label_refinement.py --source datasets/real/v004 \
        --refinement datasets/real/v004/qa/session_refinement_YYYYMMDD_HHMMSS.json \
        --dest datasets/real/v004r

Why: real labels are forward kinematics from the anchor-derived base pose plus the BLE
angle, so every anchor error is baked into every label of that session. Stage I solves
the rigid correction (about the elbow) that best explains confident detections across
the whole session, with a holdout check; this script applies it.

What it does NOT do by default:
* apply the BLE angle offset (`--apply-ble-offset`). That changes the ground-truth angle
  itself, and moving the angle ground truth toward a detector would make every later
  angle evaluation on this data circular. Solve stage I with the offset off if you will
  not apply it.
* apply sessions whose verdict is not APPLY (`--force-session NAME` to override one).

Sessions without an applied correction are copied unchanged, so the version stays
complete. Every label records what was applied under `label_refinement`. The source is
never modified. Before trusting its own FK, the script reproduces each source label's
stored pixels (parity) and refuses to write if that fails.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from rebuild_real_dataset import (
    FrameGeometry,
    Intrinsics,
    atomic_json,
    axis_angle_to_matrix,
    make_keypoint,
    project,
    render_overlay,
)

KEYPOINTS = ("forearm_tip", "forearm_mid", "elbow_hinge")


def matrix_to_quat(m: np.ndarray) -> list[float]:
    """3x3 rotation -> Unity quaternion (x, y, z, w); inverse of quat_to_matrix."""
    t = m[0, 0] + m[1, 1] + m[2, 2]
    if t > 0:
        s = math.sqrt(t + 1.0) * 2
        w, x, y, z = 0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        w, x, y, z = (m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        w, x, y, z = (m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s
    else:
        s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
        w, x, y, z = (m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s
    return [float(x), float(y), float(z), float(w)]


def corrected_base(label: dict, corr: dict) -> tuple[np.ndarray, np.ndarray]:
    """Port of GeometryReplaySelfTest.CorrectedBase: rigid correction about the elbow,
    expressed in the base-local frame."""
    g = FrameGeometry(label)
    elbow_local, _ = g.locals["elbow_hinge"]
    c = g.base_pos + g.base_rot @ (elbow_local * g.scale)
    rv = np.array(corr["rotation_base_local_axis_angle_deg"], dtype=float)
    ang = float(np.linalg.norm(rv))
    dR = axis_angle_to_matrix(rv / ang, ang) if ang > 1e-9 else np.eye(3)
    Q = g.base_rot @ dR @ g.base_rot.T
    T = g.base_rot @ np.array(corr["translation_base_local_m"], dtype=float)
    return c + Q @ (g.base_pos - c) + T, Q @ g.base_rot


def rederive(label: dict) -> list[dict]:
    g = FrameGeometry(label)
    intr = Intrinsics.from_dict(label["intrinsics"])
    world = g.keypoints_world()
    return [make_keypoint(n, world[n], g, intr) for n in KEYPOINTS]


def parity_px(label: dict) -> float:
    g = FrameGeometry(label)
    intr = Intrinsics.from_dict(label["intrinsics"])
    world = g.keypoints_world()
    worst = 0.0
    for kp in label["keypoints"]:
        pt = project(world[kp["name"]], g.world_to_cam, intr)
        if pt is None or not kp.get("visible", True):
            continue
        worst = max(worst, math.hypot(pt[0] - kp["x"], pt[1] - kp["y"]))
    return worst


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", type=Path, required=True)
    ap.add_argument("--refinement", type=Path, required=True)
    ap.add_argument("--dest", type=Path, required=True)
    ap.add_argument("--apply-ble-offset", action="store_true")
    ap.add_argument("--force-session", action="append", default=[])
    ap.add_argument("--parity-tol", type=float, default=1.5)
    ap.add_argument("--qa-samples", type=int, default=40)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")

    if args.dest.exists() and any(args.dest.iterdir()):
        raise SystemExit(f"{args.dest} exists and is not empty - publish a new version instead")

    report = json.loads(args.refinement.read_text(encoding="utf-8"))
    corrections = {}
    for s in report.get("sessions", []):
        apply = s["verdict"].startswith("APPLY") or s["session"] in args.force_session
        if s.get("ble_offset_solved") and abs(s.get("ble_offset_deg", 0.0)) > 0.5 and not args.apply_ble_offset:
            print(f"  WARNING {s['session']}: stage I solved a {s['ble_offset_deg']:.2f} deg BLE offset jointly; "
                  "without --apply-ble-offset the pose correction alone is slightly off. "
                  "Re-run stage I with the offset disabled for a pose-only correction.")
        print(f"  {s['session']}: {'APPLY' if apply else 'keep'} - {s['verdict']}")
        if apply:
            corrections[s["session"]] = s

    lbl_dir = args.source / "labels"
    labels = sorted(lbl_dir.glob("*.json"))
    if not labels:
        raise SystemExit(f"no labels under {lbl_dir}")

    worst = 0.0
    for lp in labels:
        worst = max(worst, parity_px(json.loads(lp.read_text(encoding="utf-8"))))
    print(f"FK parity over {len(labels)} source labels: worst {worst:.2f} px (tol {args.parity_tol})")
    if worst > args.parity_tol:
        raise SystemExit("parity failed - this script's FK does not reproduce the source labels")

    if args.dry_run:
        print("--dry-run: nothing written")
        return

    for sub in ("images", "labels", "qa"):
        (args.dest / sub).mkdir(parents=True, exist_ok=True)

    moved, applied = [], 0
    qa_every = max(1, len(labels) // args.qa_samples) if args.qa_samples else 0
    for n, lp in enumerate(labels):
        label = json.loads(lp.read_text(encoding="utf-8"))
        session = label.get("capture_session") or "(no capture_session)"
        corr = corrections.get(session)
        record = {"applied": False, "source_dataset": args.source.name,
                  "refinement_file": args.refinement.name}
        if corr is not None:
            old = {k["name"]: (k["x"], k["y"]) for k in label["keypoints"]}
            pos, rot = corrected_base(label, corr)
            label["base_pose"]["position"] = {k: float(v) for k, v in zip("xyz", pos)}
            label["base_pose"]["rotation"] = dict(zip("xyzw", matrix_to_quat(rot)))
            if args.apply_ble_offset:
                label["hinge_angle_degrees"] = float(label["hinge_angle_degrees"]) + float(corr["ble_offset_deg"])
            label["keypoints"] = rederive(label)
            for kp in label["keypoints"]:
                ox, oy = old[kp["name"]]
                moved.append(math.hypot(kp["x"] - ox, kp["y"] - oy))
            record.update({
                "applied": True,
                "translation_base_local_m": corr["translation_base_local_m"],
                "rotation_base_local_axis_angle_deg": corr["rotation_base_local_axis_angle_deg"],
                "ble_offset_deg_applied": float(corr["ble_offset_deg"]) if args.apply_ble_offset else 0.0,
                "holdout_residual_px": [corr["holdout_residual_px_before"], corr["holdout_residual_px_after"]],
            })
            applied += 1
        label["label_refinement"] = record

        image_name = label.get("image_file") or f"{lp.stem}.jpg"
        shutil.copy2(args.source / "images" / image_name, args.dest / "images" / image_name)
        stereo = label.get("stereo") or {}
        if stereo.get("valid") and stereo.get("image_file"):
            src_right = args.source / stereo["image_file"]
            if src_right.exists():
                (args.dest / "images_right").mkdir(parents=True, exist_ok=True)
                shutil.copy2(src_right, args.dest / stereo["image_file"])
        atomic_json(args.dest / "labels" / lp.name, label)
        if qa_every and n % qa_every == 0 and corr is not None:
            render_overlay(args.dest / "images" / image_name, label, args.dest / "qa" / f"qa_{lp.stem}.jpg")

    for extra in ("session.json", "sessions"):
        src = args.source / extra
        if src.is_file():
            shutil.copy2(src, args.dest / extra)
        elif src.is_dir():
            shutil.copytree(src, args.dest / extra, dirs_exist_ok=True)

    shift = (f"mean {np.mean(moved):.2f} px, p95 {np.percentile(moved, 95):.2f} px" if moved else "n/a")
    atomic_json(args.dest / "manifest.json", {
        "schema_version": 1,
        "dataset_id": f"real-{args.dest.name}",
        "kind": "real",
        "version": args.dest.name,
        "status": "pending_qa",
        "images": len(labels),
        "labels": len(labels),
        "holdout_seed": 1337,
        "derived_from": args.source.name,
        "label_refinement": {
            "file": args.refinement.name,
            "sessions_applied": sorted(corrections),
            "labels_changed": applied,
            "ble_offset_applied": bool(args.apply_ble_offset),
            "label_shift": shift,
            "created_utc": datetime.now(timezone.utc).isoformat(),
        },
        "notes": "Labels re-derived under per-session base-pose corrections (Unity replay stage I). "
                 "Review qa/ overlays before use; never evaluate a detector on labels refined toward it.",
    })
    print(f"wrote {len(labels)} labels to {args.dest} ({applied} re-derived; shift {shift}); status pending_qa")


if __name__ == "__main__":
    main()
