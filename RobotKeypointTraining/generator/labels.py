"""FrameLabel JSON, field-for-field and in the key order of the Unity generator's JsonUtility output
(reference: v007 label part_0000_01480). Floats are float32 values widened to double, as Unity
prints them; fields the generator never fills keep JsonUtility's defaults.
"""

from __future__ import annotations

import json

import numpy as np


def f32(v) -> float:
    return float(np.float32(v))


def _v3(v):
    return {"x": f32(v[0]), "y": f32(v[1]), "z": f32(v[2])}


def _q(q):
    return {"x": f32(q[0]), "y": f32(q[1]), "z": f32(q[2]), "w": f32(q[3])}


def _kp(k):
    return {"name": k["name"], "x": f32(k["x"]), "y": f32(k["y"]), "confidence": f32(k["confidence"]),
            "visible": bool(k["visible"]), "hand_occluded": bool(k["hand_occluded"])}


def build_label(*, frame_index, hinge_angle, cam_pos, cam_rot, keypoints, image_size, image_file,
                mask_file, background_file, session_id, photometric, hands_summary, intrinsics,
                c2w_row_major, crop_rect_td, base_pos, base_rot, base_scale, view_features,
                keypoints_full) -> dict:
    return {
        "frame_index": int(frame_index),
        "hinge_angle_degrees": f32(hinge_angle),
        "camera_position": _v3(cam_pos),
        "camera_rotation": _q(cam_rot),
        "keypoints": [_kp(k) for k in keypoints],
        "image_width": int(image_size),
        "image_height": int(image_size),
        "source": "synthetic",
        "trust_flags": 0,
        "schema_version": 0,
        "capture_session": "",
        "image_file": image_file,
        "foreground_mask_file": mask_file,
        "background_file": background_file,
        "synthetic_augmentation": {
            "empirical_reference_stem": "",
            "session_id": session_id,
            "empirical_azimuth_delta_degrees": 0.0,
            "empirical_elevation_delta_degrees": 0.0,
            "empirical_distance_scale": 1.0,
            "empirical_reference_distance_meters": 0.0,
            "empirical_output_distance_meters": 0.0,
            "applied_gamma": f32(photometric["gamma"]),
            "applied_brightness": f32(photometric["brightness"]),
            "applied_contrast": f32(photometric["contrast"]),
            "applied_tint_r": f32(photometric["tint_r"]),
            "applied_tint_b": f32(photometric["tint_b"]),
            "hands": hands_summary,
        },
        "timestamp": 0.0,
        "hinge_source": "",
        "hinge_angle_raw": 0.0,
        "hinge_age_seconds": 0.0,
        "camera_lag_ms": -1.0,
        "alignment_confirmed": False,
        "intrinsics": {"fx": f32(intrinsics.fx), "fy": f32(intrinsics.fy), "cx": f32(intrinsics.cx),
                       "cy": f32(intrinsics.cy), "width": int(intrinsics.width), "height": int(intrinsics.height)},
        "camera_to_world_m": [f32(v) for v in c2w_row_major],
        "crop_rect": {"x": int(crop_rect_td[0]), "y": int(crop_rect_td[1]),
                      "width": int(crop_rect_td[2]), "height": int(crop_rect_td[3])},
        "crop_was_fallback": False,
        "priors_valid": False,
        "base_pose": {"position": _v3(base_pos), "rotation": _q(base_rot)},
        "base_scale": _v3(base_scale),
        "hinge_pivot_local": {"x": 0.0, "y": 0.0, "z": 0.0},
        "hinge_axis_local": {"x": 0.0, "y": 0.0, "z": 0.0},
        "forearm_rotation_offset": {"x": 0.0, "y": 0.0, "z": 0.0},
        "forearm_rotation_offset_delta": {"x": 0.0, "y": 0.0, "z": 0.0, "w": 0.0},
        "kp_local": [],
        "view_features": [] if view_features is None else [f32(v) for v in view_features],
        "keypoints_full": [_kp(k) for k in keypoints_full],
        "hands": [],
        "min_hand_dist_tip_px": -1.0,
        "min_hand_dist_mid_px": -1.0,
        "min_hand_dist_hinge_px": -1.0,
        "min_hand_dist_forearm_m": -1.0,
        "hands_timing": "",
        "stereo": {
            "valid": False, "camera": "", "image_file": "", "camera_to_world_m": [],
            "primary_to_secondary_m": [], "extrinsic_samples": 0, "baseline_m": 0.0,
            "intrinsics": {"fx": 0.0, "fy": 0.0, "cx": 0.0, "cy": 0.0, "width": 0, "height": 0},
            "timestamp_offset_ms": 0.0,
        },
    }


def dumps(label: dict) -> str:
    return json.dumps(label, indent=4)
