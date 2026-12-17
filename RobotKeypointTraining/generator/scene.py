"""Arm scene: the GaussianSplatArm hierarchy, hinge kinematics and the label keypoints.

Hierarchy (scene YAML; both TelemetrySplatAvatarControllers have zero offsets and no saved
PlayerPrefs offsets, so the hinge is a pure Rx(angle) on `Forearm`):

    GaussianSplatArm   pos 0, rot I, scale 0.2                 (baseTransform)
     |- GaussianSplatArm Visuals  pos (-0.015,0,-0.123)  rot +7 deg Y  scale (-1,1,1)   upper-arm splats
     |- Forearm        pos 0, rot Rx(clamp(angle,-140,0)), scale 1   (forearmTransform, hinge)
         |- Forearm Visuals  pos (-0.014,0,-0.114)  rot +7 deg Y  scale (-1,1,1)   forearm splats

(The second controller on `Forearm Visuals` drives that transform with simulatedAngle 0, i.e.
leaves its authored rotation untouched.)
"""

from __future__ import annotations

import numpy as np

from . import unity_math as um
from .config import ArmCfg


class ArmScene:
    def __init__(self, cfg: ArmCfg):
        self.cfg = cfg
        s = cfg.base_scale
        self.base_m = um.trs((0, 0, 0), (0, 0, 0, 1), (s, s, s))
        self.base_rot = np.array([0.0, 0.0, 0.0, 1.0])
        self.base_pos = np.zeros(3)
        self.upper_vis_m = um.trs(cfg.upper_vis_pos, cfg.vis_rot, cfg.vis_scale)
        self.forearm_vis_m = um.trs(cfg.forearm_vis_pos, cfg.vis_rot, cfg.vis_scale)
        self.elbow_local = np.asarray(cfg.elbow_local, dtype=np.float64)
        self.tip_local = np.asarray(cfg.tip_local, dtype=np.float64)
        self.pivot = np.asarray(cfg.hinge_pivot, dtype=np.float64)
        self.axis = np.asarray(cfg.hinge_axis, dtype=np.float64)

    def clamp_angle(self, angle: float) -> float:
        lo, hi = self.cfg.hinge_limits
        return float(min(max(angle, lo), hi))

    def forearm_m(self, rendered_angle: float) -> np.ndarray:
        """Local matrix of `Forearm`: Euler(initial + offset) * Euler(angle, 0, 0) = Rx(angle)."""
        return um.trs((0, 0, 0), um.euler(rendered_angle, 0, 0), (1, 1, 1))

    def part_object_to_world(self, rendered_angle: float) -> dict[str, np.ndarray]:
        return {
            "upperarm": self.base_m @ self.upper_vis_m,
            "forearm": self.base_m @ self.forearm_m(rendered_angle) @ self.forearm_vis_m,
        }

    def _hinge(self, p_local, angle):
        r = um.quat_to_matrix(um.angle_axis(angle, self.axis))
        return self.pivot + r @ (p_local - self.pivot)

    def _to_world(self, p_local):
        return (self.base_m @ np.append(p_local, 1.0))[:3]

    def elbow_tip_world(self, angle: float):
        """World elbow and tip for a hinge angle (the generator's TryGetForearmWorld; the elbow
        is in the base group so it does not rotate)."""
        return self._to_world(self.elbow_local), self._to_world(self._hinge(self.tip_local, angle))

    def keypoints_world(self, rendered_angle: float) -> dict[str, np.ndarray]:
        """tip / mid / hinge world positions at the RENDERED angle (ProjectKeypoints)."""
        tip_bl = self._hinge(self.tip_local, rendered_angle)
        mid_bl = (self.elbow_local + tip_bl) * 0.5
        return {
            "forearm_tip": self._to_world(tip_bl),
            "forearm_mid": self._to_world(mid_bl),
            "elbow_hinge": self._to_world(self.elbow_local),
        }

    def arm_target_world(self, angle: float) -> np.ndarray:
        """ArmTargetWorld: midpoint of elbow and tip, FK with the angle as given (unclamped)."""
        e, t = self.elbow_tip_world(angle)
        return (e + t) * 0.5

    def arc_points_world(self, hinge_range, samples: int) -> list[np.ndarray]:
        """Arc-crop sweep: the elbow once, the tip at samples+1 angles over the hinge range."""
        pts = [self._to_world(self.elbow_local)]
        for s in range(samples + 1):
            a = hinge_range[0] + (hinge_range[1] - hinge_range[0]) * (s / samples)
            pts.append(self._to_world(self._hinge(self.tip_local, a)))
        return pts
