"""Runtime-matched crops for real full-frame captures: the crops the headset makes.

WHY: crop-scale augmentation (augment.sample_square_crop) draws random squares around the
keypoint bbox, so no crop size predicts the angle. The headset, though, only ever makes two
kinds of crop, both from ArcCropSolver over the anchored forearm FK:
  * the arc crop: the whole hinge sweep (session crop.hinge_range_deg, padding 2.0), and
  * the tracked crop (Unity #9, TrackedCropPolicy): the same solver over the predicted
    hinge angle +- a window, padding 1.5, unrotated.
On v004, ft_015 (random squares) handles the tracked crop overall but is weaker near full
extension (-20..0 deg: 5.8 -> 6.9/8.3 deg MAE). Training on exactly these crops, with the
prediction error the runtime will have, closes that gap without adding the angle cue back:
the window is centred on the (noisy) angle, so the crop follows the arm at every angle.

The solver is rebuild_real_dataset.compute_arc_crop, which reproduces every stored v004
crop_rect (580/580 held-out frames within 2 px). The window rule is TrackedCropPolicy.
HingeWindow with zero rate: centre clamped to the range, width kept at a stop.
"""
from __future__ import annotations

import json
import math
import random
import zlib
from pathlib import Path

from rebuild_real_dataset import CropConfig, FrameGeometry, Intrinsics, compute_arc_crop

DEFAULT_SESSION_CROP = {"hinge_range_deg": [-140.0, 0.0], "arc_samples": 10, "crop_padding": 2.0,
                        "model_input_size": 192, "half_side_floor_frac": 0.55}


def hinge_window(centre_deg: float, half_deg: float, lo: float, hi: float):
    """TrackedCropPolicy.HingeWindow at zero rate: (min, max), clipped to [lo, hi] with the
    full width kept by extending inward at a stop."""
    lo, hi = min(lo, hi), max(lo, hi)
    c = min(max(centre_deg, lo), hi)
    a, b = max(lo, c - half_deg), min(hi, c + half_deg)
    want = min(2.0 * half_deg, hi - lo)
    if b - a < want:
        if a <= lo:
            b = min(hi, a + want)
        else:
            a = max(lo, b - want)
    return a, b


class SessionCrops:
    """Per-session ArcCropSolver settings, read once from <real_root>/sessions/<id>.json."""

    def __init__(self, real_root: Path):
        self.root = Path(real_root) / "sessions"
        self._cache = {}

    def get(self, session_id: str) -> dict:
        if session_id not in self._cache:
            crop = None
            path = self.root / f"{session_id}.json"
            if session_id and path.exists():
                crop = json.loads(path.read_text()).get("crop")
            self._cache[session_id] = crop or DEFAULT_SESSION_CROP
        return self._cache[session_id]


def runtime_crop(meta: dict, session_crop: dict, window=None, padding=None):
    """(x, y, side) of the runtime crop for one label, or None when the solver degenerates.

    window: None for the arc crop over the session's whole hinge range, else (min, max) deg.
    padding: None for the session's crop_padding.
    """
    cfg = CropConfig({"crop": session_crop})
    if window is not None:
        cfg.hinge_range = tuple(window)
    if padding is not None:
        cfg.padding = float(padding)
    try:
        geom, intr = FrameGeometry(meta), Intrinsics.from_dict(meta["intrinsics"])
    except (KeyError, TypeError, ValueError):
        return None
    crop, ok = compute_arc_crop(geom, intr, cfg)
    if not ok:
        return None
    return crop["x"], crop["y"], crop["width"]


def tracked_crop(meta: dict, session_crop: dict, centre_deg: float, half_deg: float, padding: float):
    lo, hi = session_crop["hinge_range_deg"]
    return runtime_crop(meta, session_crop, hinge_window(centre_deg, half_deg, lo, hi), padding)


def frame_offset(stem: str, err_deg: float) -> float:
    """Deterministic U(+-err_deg) per frame, for scoring every model on the same noisy crops."""
    return (zlib.crc32(str(stem).encode()) / 0xFFFFFFFF * 2.0 - 1.0) * err_deg


def sample_runtime_crop(meta: dict, session_crop: dict, cfg, rng=random):
    """A random runtime crop: the arc crop, or (cfg.runtime_tracked_share) a tracked crop
    whose window is centred on the true angle plus U(+-runtime_centre_err_deg), with
    padding U(runtime_tracked_pad) and half-width runtime_window_half_deg[0] (arm still,
    share runtime_window_p_still) or U(runtime_window_half_deg) (arm moving). The runtime
    half-width is max(15, |rate| x 0.25 s x 1.5); on the 2026-11-11 headset log it was 15 deg
    on 75% of tracking frames, > 30 on 15% and > 66 on 5% (99th pct 126, where the window
    covers the whole range and the crop becomes the arc crop). A tracked crop that
    degenerates falls back to the arc crop, as the runtime does."""
    if rng.random() < cfg.runtime_tracked_share:
        true = float(meta.get("hinge_angle_degrees", 0.0))
        centre = true + rng.uniform(-cfg.runtime_centre_err_deg, cfg.runtime_centre_err_deg)
        lo_half, hi_half = cfg.runtime_window_half_deg
        half = lo_half if rng.random() < cfg.runtime_window_p_still else rng.uniform(lo_half, hi_half)
        pad = rng.uniform(*cfg.runtime_tracked_pad)
        crop = tracked_crop(meta, session_crop, centre, half, pad)
        if crop is not None:
            return crop
    return runtime_crop(meta, session_crop)
