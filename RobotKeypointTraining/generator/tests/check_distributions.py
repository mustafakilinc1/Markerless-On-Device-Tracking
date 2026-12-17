"""Dataset statistics: a generated dataset vs Unity's random-prior frames (oracle only).

Unity's v007 drew 60% of camera poses from a real-label bank; only its `source == "synthetic"`
frames come from the random prior this generator implements, so those are the reference.
Note v007 used the older anisotropic intrinsics (fy 649 vs 866), which widens vertical extents;
compare crop sizes and visibility with that in mind.

    python -m generator.tests.check_distributions --ours DIR [--unity DIR]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from generator.config import REPO_ROOT

DEFAULT_UNITY = REPO_ROOT / "v007_sample1000" / "v007_sample1000" / "labels"


def collect(label_dir: Path, random_prior_only: bool):
    rows = []
    for p in label_dir.rglob("*.json"):
        if p.parent.name != "labels":
            continue
        lab = json.loads(p.read_text())
        if random_prior_only and lab.get("source") != "synthetic":
            continue
        cam = np.array([lab["camera_position"][a] for a in "xyz"])
        kps = lab["keypoints"]
        rows.append({
            "hinge": lab["hinge_angle_degrees"],
            "crop_side": lab["crop_rect"]["width"],
            "crop_full": lab["crop_rect"]["width"] >= 960,
            "visible": sum(k["visible"] for k in kps),
            "tip_vis": kps[0]["visible"], "mid_vis": kps[1]["visible"], "hinge_vis": kps[2]["visible"],
            "hands": bool(lab["synthetic_augmentation"].get("hands")),
            "hand_occluded_any": any(k.get("hand_occluded") for k in kps),
            "cam_dist_origin": float(np.linalg.norm(cam)),
            "brightness": lab["synthetic_augmentation"]["applied_brightness"],
        })
    return rows


def describe(rows):
    a = lambda k: np.array([r[k] for r in rows], dtype=float)
    q = lambda v: np.percentile(v, [5, 25, 50, 75, 95]).round(2).tolist()
    return {
        "frames": len(rows),
        "hinge_p5_25_50_75_95": q(a("hinge")),
        "crop_side_p5_25_50_75_95": q(a("crop_side")),
        "crop_full_frame_frac": round(a("crop_full").mean(), 3),
        "visible_count_hist_1_2_3": [round(float((a("visible") == n).mean()), 3) for n in (1, 2, 3)],
        "tip_mid_hinge_visible_frac": [round(a(k).mean(), 3) for k in ("tip_vis", "mid_vis", "hinge_vis")],
        "hands_frac": round(a("hands").mean(), 3),
        "hand_occluded_any_frac": round(a("hand_occluded_any").mean(), 3),
        "camera_dist_from_elbow_p5_50_95": np.percentile(a("cam_dist_origin"), [5, 50, 95]).round(3).tolist(),
        "brightness_min_max": [round(a("brightness").min(), 3), round(a("brightness").max(), 3)],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ours", type=Path, required=True)
    ap.add_argument("--unity", type=Path, default=DEFAULT_UNITY)
    a = ap.parse_args()
    res = {"unity_random_prior": describe(collect(a.unity, True)), "ours": describe(collect(a.ours, False))}
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
