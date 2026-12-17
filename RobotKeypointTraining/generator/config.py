"""Generator configuration.

Every default is the SERIALIZED value of `Assets/Scenes/MR Trainer 3DGS RobotDataset Generation 1.unity`
(the `__DataGenerator__`, `__DataGen Hands__`, `GaussianSplatArm` and `Tracking System` objects),
read 2026-12-04. Where this generator deliberately differs from that scene it is marked DEVIATION.

Override any field with a JSON file: nested keys mirror the dataclass sections, e.g.
    {"camera": {"distance": [0.3, 0.7]}, "hands": {"probability": 0.0}}
"""

from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
ASSET_DIR = Path(__file__).resolve().parent / "assets"


@dataclass
class RenderCfg:
    width: int = 1280                     # renderResolution
    height: int = 960
    vertical_fov_deg: float = 58.0142     # questVerticalFovDeg (useQuestCaptureProjection=1)
    aspect: float = 1.3333334             # questProjectionAspect
    near: float = 0.03                    # camera near clip
    opacity_scale: float = 2.0            # GaussianSplatRenderer.m_OpacityScale (both parts)
    splat_scale: float = 1.0              # m_SplatScale
    sh_order: int = 3                     # m_SHOrder
    eps2d: float = 0.3                    # CalcCovariance2D low-pass
    tile_size: int = 16


@dataclass
class ArmCfg:
    base_scale: float = 0.2               # GaussianSplatArm localScale
    # GaussianSplatArm Visuals (static upper arm) / Forearm Visuals local transforms
    upper_vis_pos: tuple = (-0.015, 0.0, -0.123)
    forearm_vis_pos: tuple = (-0.014, 0.0, -0.114)
    vis_rot: tuple = (0.0, 0.06104851, 0.0, 0.99813485)   # +7 deg about Y, both parts
    vis_scale: tuple = (-1.0, 1.0, 1.0)                    # X mirror on the visuals only
    hinge_limits: tuple = (-140.0, 0.0)   # TelemetrySplatAvatarController min/maxAngleLimit
    # SparsePoseSolver keypoints (base-local, unscaled)
    elbow_local: tuple = (0.0, 0.0, 0.0)
    tip_local: tuple = (0.06, -1.66, 0.45)
    hinge_pivot: tuple = (0.0, 0.0, 0.0)
    hinge_axis: tuple = (1.0, 0.0, 0.0)


@dataclass
class CameraCfg:
    hinge_range: tuple = (-145.0, 5.0)    # hingeAngleRange (sampled, unclamped)
    distance: tuple = (0.28, 0.8)         # cameraDistance
    close_range_bias: float = 0.2
    close_range_max: float = 0.35
    elevation: tuple = (-20.0, 75.0)      # cameraElevation (full-sphere tail)
    azimuth: tuple = (0.0, 360.0)         # cameraAzimuth (full-sphere tail)
    front_azimuth_deg: float = 0.0
    reference_elevation_deg: float = 8.176197
    azimuth_offset_range: tuple = (-90.0, 90.0)
    elevation_offset_range: tuple = (0.0, 90.0)
    full_sphere_tail_probability: float = 0.08
    look_at_jitter_m: float = 0.02
    off_axis_probability: float = 0.75
    off_axis_radius_fraction: tuple = (0.0, 1.1)
    centered_band_fraction: float = 0.15
    # DEVIATION: the scene replays 60% of camera poses from a real label bank
    # (empiricalPoseProbability 0.6, datasets/real/v002). This generator uses no previous
    # dataset, so every pose comes from the random prior above. Optional extra roll jitter
    # (0 = the scene's random prior exactly) stands in for the headset roll the bank carried.
    roll_jitter_deg: float = 0.0


@dataclass
class CropCfg:
    output_size: int = 192                # cropOutputSize
    arm_relative: bool = True             # armRelativeCrop
    padding: float = 2.0                  # cropPadding
    arc_samples: int = 10                 # arcCropSamples (11 sample points)
    min_side_factor: float = 0.55         # minimum side = RoundToInt(192 * 0.55 * 2) = 211
    centered_fraction: float = 0.65       # centeredCropFraction (fallback)
    jitter_fraction: float = 0.1          # cropJitterFraction


@dataclass
class PhotometricCfg:
    session_frames: int = 250             # photometricSessionFrames
    gamma_range: tuple = (1.0, 1.0)
    brightness_range: tuple = (0.8, 1.2)
    contrast_range: tuple = (1.0, 1.0)
    tint_r_range: tuple = (1.0, 1.0)
    tint_b_range: tuple = (1.0, 1.0)
    saturation: float = 1.0
    blur_sigma: float = 0.39


@dataclass
class BackgroundCfg:
    folder: str = "datasets/synthetic/backgrounds"   # relative to the training repo root
    probability: float = 1.0
    max_images: int = 100


@dataclass
class HandsCfg:
    enabled: bool = True
    probability: float = 0.45
    second_hand_probability: float = 0.25
    hover_probability: float = 0.25
    grip_along_forearm: tuple = (0.05, 1.05)
    hand_length_fraction: tuple = (0.34, 0.48)
    forearm_radius_fraction: tuple = (0.14, 0.17)
    hover_distance_fraction: tuple = (0.15, 0.6)
    finger_tilt_deg: float = 30.0
    grip_curl_deg: tuple = (35.0, 80.0)
    hover_curl_deg: tuple = (0.0, 30.0)
    glove_probability: float = 0.35
    skin_tones: tuple = ((0.98, 0.84, 0.75), (0.94, 0.75, 0.62), (0.82, 0.62, 0.48),
                         (0.66, 0.46, 0.33), (0.45, 0.30, 0.20), (0.30, 0.20, 0.14))
    glove_colors: tuple = ((0.30, 0.45, 0.85), (0.45, 0.35, 0.75),
                           (0.08, 0.08, 0.09), (0.92, 0.90, 0.85))
    key_light_intensity: tuple = (0.4, 1.6)
    ambient_fill: tuple = (0.15, 0.4)
    # Environment lighting of the Lit hands: the scene's skybox (ambient mode Skybox, no baked
    # data, so the Editor derives the ambient probe / reflection probe from Skybox01). "" = off
    # (key light + emission only). The scene's own directional light is at intensity 0.01.
    environment_sh: str = str(Path(__file__).resolve().parent / "assets" / "skybox_sh.npz")
    # The scene has no Lighting Data Asset, so the Editor lit the hands with Unity's built-in
    # default environment rather than Skybox01. That probe could not be read without disturbing
    # the open Editor, so the skybox's up/down gradient is kept and its brightness and saturation
    # were FITTED to the hand pixels of Unity's v007 frames (see generator/tests/check_hand_colours.py).
    environment_scale: float = 1.15
    environment_saturation: float = 0.1
    model_hand_length: float = 0.174      # wrist -> middle fingertip at scale 1


@dataclass
class VisibilityCfg:
    splat_alpha_validation: bool = True
    splat_alpha_threshold: float = 0.05
    mid_forward_dot: float = 0.05


@dataclass
class OutputCfg:
    frames_per_part: int = 10000          # framesPerPart (0 = flat images/labels/masks)
    export_mask: bool = True
    png_compression: int = 1              # zlib level for cv2.imwrite (pixels are identical at any level)


@dataclass
class LabelCfg:
    # DEVIATION (spec Q1): the scene writes the UNCLAMPED sampled hinge angle while the arm
    # and keypoints are rendered at clamp(angle, -140, 0), mislabelling ~6.7% of frames by up
    # to 5 deg. Default here: label the angle that was rendered. Set False for Unity parity.
    hinge_label_clamped: bool = True


@dataclass
class GeneratorConfig:
    seed: int = 20261204
    render: RenderCfg = field(default_factory=RenderCfg)
    arm: ArmCfg = field(default_factory=ArmCfg)
    camera: CameraCfg = field(default_factory=CameraCfg)
    crop: CropCfg = field(default_factory=CropCfg)
    photometric: PhotometricCfg = field(default_factory=PhotometricCfg)
    background: BackgroundCfg = field(default_factory=BackgroundCfg)
    hands: HandsCfg = field(default_factory=HandsCfg)
    visibility: VisibilityCfg = field(default_factory=VisibilityCfg)
    output: OutputCfg = field(default_factory=OutputCfg)
    label: LabelCfg = field(default_factory=LabelCfg)
    splat_asset: str = str(ASSET_DIR / "arm_splats.npz")
    hand_asset: str = str(ASSET_DIR / "hands.npz")

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)


def _merge(obj, overrides: dict, path: str = ""):
    for key, value in overrides.items():
        if not hasattr(obj, key):
            raise KeyError(f"unknown config key {path}{key}")
        current = getattr(obj, key)
        if dataclasses.is_dataclass(current):
            if not isinstance(value, dict):
                raise TypeError(f"{path}{key} must be an object")
            _merge(current, value, f"{path}{key}.")
        else:
            if isinstance(current, tuple) and isinstance(value, list):
                value = tuple(tuple(v) if isinstance(v, list) else v for v in value)
            setattr(obj, key, value)


def load_config(path: str | Path | None = None, overrides: dict[str, Any] | None = None) -> GeneratorConfig:
    cfg = GeneratorConfig()
    if path:
        _merge(cfg, json.loads(Path(path).read_text(encoding="utf-8")))
    if overrides:
        _merge(cfg, overrides)
    return cfg
