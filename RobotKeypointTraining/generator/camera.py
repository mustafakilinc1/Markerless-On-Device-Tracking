"""Camera model and pose sampling (the scene's random prior).

Projection is Unity's `WorldToScreenPoint` for a pinhole with no lens shift: screen pixels
with a BOTTOM-LEFT origin, `x = fx*X/Z + W/2`, `y_bu = fy*Y/Z + H/2`, `z = Z`, where (X, Y, Z)
is the point in the camera frame (+X right, +Y up, +Z forward). Labels flip with
`y_td = H - y_bu` (pixel-edge convention, never H-1-y).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from . import unity_math as um
from .config import CameraCfg, RenderCfg


@dataclass
class Intrinsics:
    fx: float
    fy: float
    cx: float
    cy: float          # bottom-up; the frame is symmetric so it equals the top-down value
    width: int
    height: int

    @classmethod
    def from_render(cls, r: RenderCfg) -> "Intrinsics":
        t = math.tan(math.radians(r.vertical_fov_deg) * 0.5)
        return cls(fx=r.width * 0.5 / (r.aspect * t), fy=r.height * 0.5 / t,
                   cx=r.width * 0.5, cy=r.height * 0.5, width=r.width, height=r.height)


@dataclass
class CameraPose:
    position: np.ndarray       # world, Unity frame
    rotation: np.ndarray       # camera-to-world quaternion (x, y, z, w)

    @property
    def matrix(self) -> np.ndarray:
        """Rotation matrix camera->world (columns = right, up, forward)."""
        return um.quat_to_matrix(self.rotation)

    def c2w(self) -> np.ndarray:
        return um.trs(self.position, self.rotation, (1, 1, 1))


def world_to_camera(pose: CameraPose, p_world: np.ndarray) -> np.ndarray:
    """World points [..., 3] -> camera frame (+X right, +Y up, +Z forward)."""
    r = pose.matrix
    return (np.asarray(p_world, dtype=np.float64) - pose.position) @ r


def world_to_screen(pose: CameraPose, k: Intrinsics, p_world) -> np.ndarray:
    """Unity WorldToScreenPoint: [..., 3] -> (x, y_bottom_up, z)."""
    pc = world_to_camera(pose, p_world)
    z = pc[..., 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        x = k.fx * pc[..., 0] / z + k.cx
        y = k.fy * pc[..., 1] / z + k.cy
    return np.stack([x, y, z], axis=-1)


def sample_random_prior(rng: np.random.Generator, cfg: CameraCfg, render: RenderCfg,
                        target: np.ndarray) -> tuple[CameraPose, dict]:
    """ComputeCameraPose with SampleCameraAngles (orbitCamera off)."""
    def rr(r):
        return float(rng.uniform(r[0], r[1]))

    if rng.random() < cfg.close_range_bias:
        distance = float(rng.uniform(cfg.distance[0], min(cfg.close_range_max, cfg.distance[1])))
    else:
        distance = rr(cfg.distance)

    tail = rng.random() < cfg.full_sphere_tail_probability
    if tail:
        elevation = rr(cfg.elevation)
        azimuth = rr(cfg.azimuth)
    else:
        azimuth = cfg.front_azimuth_deg + rr(cfg.azimuth_offset_range)
        elevation = min(max(cfg.reference_elevation_deg + rr(cfg.elevation_offset_range), -89.0), 89.0)

    el, az = math.radians(elevation), math.radians(azimuth)
    cam_dir = np.array([math.cos(el) * math.sin(az), math.sin(el), math.cos(el) * math.cos(az)])
    cam_pos = target + cam_dir * distance

    jitter = um.inside_unit_sphere(rng) * cfg.look_at_jitter_m
    aim = um.normalized(target + jitter - cam_pos)
    up = (0.0, 0.0, 1.0) if abs(aim[1]) > 0.98 else (0.0, 1.0, 0.0)
    centered = um.look_rotation(aim, up)

    peripheral = rng.random() < cfg.off_axis_probability
    lo = max(0.0, min(cfg.off_axis_radius_fraction))
    hi = max(lo, max(cfg.off_axis_radius_fraction))
    rmin = max(lo, cfg.centered_band_fraction) if peripheral else 0.0
    rmax = hi if peripheral else cfg.centered_band_fraction
    rmax = max(rmin, rmax)
    radius = math.sqrt(rng.uniform(rmin * rmin, rmax * rmax))
    ang = float(rng.uniform(0.0, 2.0 * math.pi))
    nx, ny = math.cos(ang) * radius, math.sin(ang) * radius

    aspect = render.width / render.height
    vt = math.tan(math.radians(render.vertical_fov_deg) * 0.5)
    ray = um.normalized(np.array([nx * vt * aspect, ny * vt, 1.0]))
    off_axis = um.from_to_rotation((0, 0, 1), ray)
    rot = um.quat_mul(centered, um.quat_inverse(off_axis))

    roll = 0.0
    if cfg.roll_jitter_deg > 0:
        roll = float(rng.uniform(-cfg.roll_jitter_deg, cfg.roll_jitter_deg))
        rot = um.quat_mul(rot, um.angle_axis(roll, (0, 0, 1)))

    info = {"distance": distance, "elevation": elevation, "azimuth": azimuth, "tail": tail,
            "peripheral": peripheral, "offaxis_radius": radius, "roll": roll}
    return CameraPose(cam_pos, um.quat_normalize(rot)), info
