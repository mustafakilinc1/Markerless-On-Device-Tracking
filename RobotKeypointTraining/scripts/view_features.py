"""
Per-frame viewpoint vector fed to the angle head as the model's second input, "view".

The coordinate angle head sees only the 2D tip/mid/hinge triple. The same triple is
produced by different hinge angles seen from different viewpoints (foreshortening), so
without the viewpoint the head can only learn the average answer — the angle-dependent
~10 deg bias Phase 0 measured, worst at low camera elevation. This vector carries what
the runtime already knows when it builds the crop:

    [ ray_base(3), up_base(3), crop_width / fx, valid ]          VIEW_DIM = 8

  ray_base   unit ray through the CROP CENTRE, in the arm-base frame (rotation only)
  up_base    the camera's up axis (+Y, image up), in the arm-base frame
  crop/fx    angular size of the crop, i.e. how much of the view the 192 px cover
  valid      1 when computed; 0 with everything else 0 when unknown

The C# twin is Assets/Scripts/Tracking/ModelViewFeatures.cs and the two MUST stay
identical — the runtime computes the vector from live state, training computes it from
the label fields that state was written to. Conventions, from ForearmKeypointDetector:

  camera_to_world_m   row-major 4x4, Unity camera frame (+X right, +Y up, +Z forward)
  intrinsics          ProjectToFrame: u = X/Z*fx + cx,  v = height - (Y/Z*fy + cy)
                      (u, v) top-down pixels of the full frame
  crop_rect           top-down pixels of the full frame
  base_pose.rotation  Unity quaternion (x, y, z, w) of the arm base (priorWorldRot)

Base frame = base rotation only. The splat VISUALS carry the -1 X mirror; the base
transform that keypoints, labels and this vector are defined in does not.
"""

from __future__ import annotations

import math

import numpy as np

VIEW_DIM = 8


def _quat_rotate(q, v):
    """Rotate v by unit quaternion q = (x, y, z, w). Same formula as Unity's q * v."""
    qv = np.array(q[:3], dtype=np.float64)
    w = float(q[3])
    t = 2.0 * np.cross(qv, v)
    return v + w * t + np.cross(qv, t)


def _normalize(v):
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-9 else v


def compute(c2w_row_major, fx, fy, cx, cy, image_height,
            crop_x, crop_y, crop_w, crop_h, base_rot_xyzw) -> np.ndarray | None:
    """The view vector, or None when any input is missing/degenerate."""
    if c2w_row_major is None or len(c2w_row_major) < 16:
        return None
    if not (fx > 0 and fy > 0 and image_height > 0 and crop_w > 0 and crop_h > 0):
        return None
    q = np.array(base_rot_xyzw, dtype=np.float64)
    qn = float(np.linalg.norm(q))
    if not np.isfinite(qn) or qn < 0.5:
        return None
    q /= qn
    q_inv = np.array([-q[0], -q[1], -q[2], q[3]])

    m = np.array(c2w_row_major, dtype=np.float64).reshape(4, 4)
    rot = m[:3, :3]
    if not np.all(np.isfinite(rot)):
        return None

    u = crop_x + 0.5 * crop_w
    v = crop_y + 0.5 * crop_h
    ray_cam = _normalize(np.array([(u - cx) / fx, ((image_height - v) - cy) / fy, 1.0]))
    ray_world = _normalize(rot @ ray_cam)
    up_world = _normalize(rot @ np.array([0.0, 1.0, 0.0]))

    ray_base = _quat_rotate(q_inv, ray_world)
    up_base = _quat_rotate(q_inv, up_world)
    out = np.zeros(VIEW_DIM, dtype=np.float32)
    out[0:3] = ray_base
    out[3:6] = up_base
    out[6] = crop_w / fx
    out[7] = 1.0
    return out


def from_label(meta: dict) -> np.ndarray | None:
    """The view vector for one label dict, or None when the label lacks the fields.

    Synthetic labels from before 2026-10-14 carry no camera_to_world_m / intrinsics /
    base_pose and return None (the dataset then feeds the all-zero 'not valid' vector).
    """
    intr = meta.get("intrinsics") or {}
    crop = meta.get("crop_rect") or {}
    base = (meta.get("base_pose") or {}).get("rotation") or {}
    try:
        return compute(
            meta.get("camera_to_world_m"),
            float(intr.get("fx", 0)), float(intr.get("fy", 0)),
            float(intr.get("cx", 0)), float(intr.get("cy", 0)),
            float(intr.get("height", 0) or meta.get("full_frame_height", 0)),
            float(crop.get("x", 0)), float(crop.get("y", 0)),
            float(crop.get("width", 0)), float(crop.get("height", 0)),
            (float(base.get("x", 0)), float(base.get("y", 0)),
             float(base.get("z", 0)), float(base.get("w", 0))),
        )
    except (TypeError, ValueError):
        return None


def apply_image_rotation(view: np.ndarray, angle_deg: float) -> np.ndarray:
    """Update a view vector for an in-plane image rotation of angle_deg (counter-
    clockwise on screen, torchvision/PIL convention) about the crop centre.

    Rotating the picture CCW by theta is the camera rolling about the crop-centre ray;
    the new up axis is the old one rotated about that ray by -theta (Rodrigues; the
    numeric cross product is handedness-agnostic). The ray and crop size are unchanged.
    selftest_view_features.py checks this against an explicit re-projection.
    """
    if view is None or view[7] < 0.5 or abs(angle_deg) < 1e-6:
        return view
    out = view.copy()
    k = _normalize(view[0:3].astype(np.float64))
    up = view[3:6].astype(np.float64)
    a = math.radians(-angle_deg)
    up_r = (up * math.cos(a) + np.cross(k, up) * math.sin(a)
            + k * float(np.dot(k, up)) * (1.0 - math.cos(a)))
    out[3:6] = up_r
    return out
