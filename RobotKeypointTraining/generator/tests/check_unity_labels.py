"""Geometry parity against Unity-generated labels (oracle only; nothing is copied into output).

For every label in a Unity synthetic dataset (default: v007_sample1000) re-derive, from the
label's own camera pose, hinge angle, intrinsics and crop_rect:
  keypoints_full (render px), crop-local keypoints, in-bounds flags, view_features, and check the
  stored crop_rect is a +/-10% jitter of our arc crop.
v007 predates the isotropic-intrinsics fix, so the label's own (anisotropic) intrinsics are used.

    python -m generator.tests.check_unity_labels [--labels DIR]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from generator.camera import CameraPose, Intrinsics, world_to_screen
from generator.config import REPO_ROOT, ArmCfg, CameraCfg, CropCfg
from generator.crop import arc_crop
from generator.frame import _VF, crop_keypoints, project_keypoints
from generator.scene import ArmScene

DEFAULT = REPO_ROOT / "v007_sample1000" / "v007_sample1000" / "labels"


def check(label_dir: Path, verbose: bool = False) -> dict:
    scene = ArmScene(ArmCfg())
    cam_cfg, crop_cfg = CameraCfg(), CropCfg()
    errs_full, errs_crop, errs_view, errs_far = [], [], [], []
    vis_mismatch, jitter_bad, n = 0, 0, 0
    for p in sorted(label_dir.glob("*.json")):
        lab = json.loads(p.read_text())
        intr = lab["intrinsics"]
        k = Intrinsics(intr["fx"], intr["fy"], intr["cx"], intr["cy"], intr["width"], intr["height"])
        cp, cr = lab["camera_position"], lab["camera_rotation"]
        pose = CameraPose(np.array([cp["x"], cp["y"], cp["z"]]), np.array([cr["x"], cr["y"], cr["z"], cr["w"]]))
        hinge = lab["hinge_angle_degrees"]
        rendered = scene.clamp_angle(hinge)
        kps = project_keypoints(scene, pose, k, rendered)
        for ours, theirs in zip(kps, lab["keypoints_full"]):
            assert ours["name"] == theirs["name"]
            e = np.hypot(ours["x"] - theirs["x"], (k.height - ours["y"]) - theirs["y"])
            mag = max(abs(theirs["x"]), abs(theirs["y"]), 1.0)
            # Unity works in float32: compare near-frame points absolutely, far ones relatively
            (errs_full if mag < 2 * k.width else errs_far).append(e if mag < 2 * k.width else e / mag)
            # Unity's label visible = inBounds AND alpha-test; ours is inBounds only
            if theirs["visible"] and not ours["visible"]:
                vis_mismatch += 1
        cr_td = lab["crop_rect"]
        rect_bu = (cr_td["x"], k.height - cr_td["y"] - cr_td["height"], cr_td["width"], cr_td["height"])
        ck = crop_keypoints(kps, rect_bu, lab["image_width"])
        for ours, theirs in zip(ck, lab["keypoints"]):
            if max(abs(theirs["x"]), abs(theirs["y"])) < 4 * lab["image_width"]:
                errs_crop.append(np.hypot(ours["x"] - theirs["x"], ours["y"] - theirs["y"]))
        sweep = scene.arc_points_world(cam_cfg.hinge_range, crop_cfg.arc_samples)
        rect, _ = arc_crop(world_to_screen(pose, k, np.stack(sweep)), k.width, k.height, crop_cfg.padding,
                           crop_cfg.output_size, crop_cfg.min_side_factor, crop_cfg.centered_fraction)
        side, jside = rect[2], rect_bu[2]
        # jitter: side' = round(side * js), js in [0.9, 1.1]; centre moves <= 0.1 * side (+ frame clamping)
        if not (round(side * 0.9) - 1 <= jside <= min(round(side * 1.1) + 1, min(k.width, k.height))):
            jitter_bad += 1
        v = _VF.from_label(lab)
        if v is not None and lab.get("view_features"):
            errs_view.append(float(np.abs(v - np.array(lab["view_features"])).max()))
        n += 1
    res = {
        "labels": n,
        "keypoints_full_px_max": float(np.max(errs_full)),
        "keypoints_full_px_p99": float(np.percentile(errs_full, 99)),
        "far_offscreen_rel_err_max": float(np.max(errs_far)) if errs_far else 0.0,
        "crop_px_max": float(np.max(errs_crop)),
        "visible_in_unity_but_out_of_bounds_here": vis_mismatch,
        "crop_side_outside_jitter_range": jitter_bad,
        "view_features_max_abs": float(np.max(errs_view)) if errs_view else None,
    }
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", type=Path, default=DEFAULT)
    a = ap.parse_args()
    res = check(a.labels)
    print(json.dumps(res, indent=2))
    ok = res["keypoints_full_px_max"] < 0.01 and res["crop_px_max"] < 0.01 and res["far_offscreen_rel_err_max"] < 1e-4 and \
        res["visible_in_unity_but_out_of_bounds_here"] == 0 and res["crop_side_outside_jitter_range"] == 0
    print("PASS" if ok else "FAIL")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
