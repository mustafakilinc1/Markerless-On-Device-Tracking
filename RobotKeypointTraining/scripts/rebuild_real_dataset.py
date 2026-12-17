"""Rebuild a schema-v2 real capture dataset with corrected labels.

`datasets/real/v002` shipped with two independent label defects:

1.  One extra vertical flip. `vertical_mirror_applied.json` mirrored images *and*
    labels; `vertical_image_orientation_repair_applied.json` then mirrored the
    images back with `"labels_updated": 0`, leaving the labels flipped relative
    to the pixels.
2.  Every keypoint was projected with `fy = 649.2075` instead of `865.61` - the
    anisotropic-squash bug in `ScaleIntrinsicsToFrame` that the Unity project
    fixed on 2026-08-19, after v002 was captured on 2026-08-11. The error grows
    with distance from the line `v = H - cy`, reaching ~57-68 px at full frame
    (~12-14 px in the 192px model input) on peripheral frames.

Neither is recoverable by patching the stored 2D coordinates alone, because the
crop rectangles were derived from the same bad projection. But every label also
stores the complete 3D state it was derived from, so the labels can be rebuilt
exactly rather than patched. That is what this script does: it re-derives world
keypoints via the same forward kinematics the runtime uses, re-projects them
with corrected intrinsics, and recomputes `crop_rect` with a port of
`ComputeArcCrop`.

Images are copied byte for byte. The source dataset is never modified.

Run `--parity` first: it rebuilds using the *legacy* intrinsics and reports the
residual against the stored labels. Small residuals prove the geometry port is
faithful before its corrected output is trusted.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

# Quest 3 passthrough sensor. RequestedResolution (1280x960) differs from
# SensorResolution, which is what made the legacy scaling wrong in the first
# place; the correct mapping is a centre crop plus an isotropic resample.
DEFAULT_SENSOR = (1280, 1280)

KEYPOINT_ORDER = ("forearm_tip", "forearm_mid", "elbow_hinge")


# ── Unity maths ──────────────────────────────────────────────────────────────

def quat_to_matrix(q) -> np.ndarray:
    """Unity quaternion (x, y, z, w) to a 3x3 rotation matrix."""
    x, y, z, w = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def axis_angle_to_matrix(axis, degrees: float) -> np.ndarray:
    """Unity Quaternion.AngleAxis as a rotation matrix."""
    axis = np.asarray(axis, dtype=float)
    norm = np.linalg.norm(axis)
    if norm < 1e-12:
        return np.eye(3)
    a = axis / norm
    t = math.radians(degrees)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(t) * K + (1 - math.cos(t)) * K @ K


def euler_to_matrix(euler) -> np.ndarray:
    """Unity Quaternion.Euler(x, y, z) applies Z, then X, then Y: R = Ry @ Rx @ Rz."""
    x, y, z = euler
    return (axis_angle_to_matrix((0, 1, 0), y)
            @ axis_angle_to_matrix((1, 0, 0), x)
            @ axis_angle_to_matrix((0, 0, 1), z))


def unity_round(value: float) -> int:
    """Mathf.RoundToInt: half-to-even, matching .NET Math.Round."""
    return int(round(value))


def clamp(value: int, low: int, high: int) -> int:
    return max(low, min(high, value))


# ── Intrinsics ───────────────────────────────────────────────────────────────

class Intrinsics:
    __slots__ = ("fx", "fy", "cx", "cy", "width", "height")

    def __init__(self, fx, fy, cx, cy, width, height):
        self.fx, self.fy = float(fx), float(fy)
        self.cx, self.cy = float(cx), float(cy)
        self.width, self.height = int(width), int(height)

    @classmethod
    def from_dict(cls, d: dict) -> "Intrinsics":
        return cls(d["fx"], d["fy"], d["cx"], d["cy"], d["width"], d["height"])

    def as_dict(self) -> dict:
        return {"fx": self.fx, "fy": self.fy, "cx": self.cx, "cy": self.cy,
                "width": self.width, "height": self.height}

    def __repr__(self) -> str:
        return (f"fx={self.fx:.4f} fy={self.fy:.4f} "
                f"cx={self.cx:.4f} cy={self.cy:.4f} {self.width}x{self.height}")


def unscale_legacy(frame: Intrinsics, sensor: tuple[int, int]) -> Intrinsics:
    """Invert the pre-2026-08-19 anisotropic scaling to recover sensor intrinsics.

    The buggy `ScaleIntrinsicsToFrame` scaled fx/cx by sx and fy/cy by sy
    independently, where sx = frameW / sensorW and sy = frameH / sensorH.
    """
    sensor_w, sensor_h = sensor
    sx = frame.width / sensor_w
    sy = frame.height / sensor_h
    return Intrinsics(frame.fx / sx, frame.fy / sy, frame.cx / sx, frame.cy / sy,
                      sensor_w, sensor_h)


def scale_to_frame(src: Intrinsics, frame_w: int, frame_h: int) -> Intrinsics:
    """Port of the FIXED `CameraFrameProvider.ScaleIntrinsicsToFrame`.

    The delivered frame is a centre crop of the sensor followed by an ISOTROPIC
    resample, never an anisotropic squash.
    """
    if src.width <= 0 or src.height <= 0 or frame_w <= 0 or frame_h <= 0:
        return src
    if frame_w == src.width and frame_h == src.height:
        return src

    sx = frame_w / src.width
    sy = frame_h / src.height
    norm = max(sx, sy)
    crop_w = src.width * (sx / norm)
    crop_h = src.height * (sy / norm)
    crop_x = (src.width - crop_w) * 0.5
    crop_y = (src.height - crop_h) * 0.5
    s = frame_w / crop_w  # == frame_h / crop_h by construction

    return Intrinsics(src.fx * s, src.fy * s,
                      (src.cx - crop_x) * s, (src.cy - crop_y) * s,
                      frame_w, frame_h)


def project(world: np.ndarray, world_to_cam: np.ndarray, intr: Intrinsics):
    """World point to top-down pixel coordinates, or None when behind the camera."""
    p = world_to_cam @ np.append(world, 1.0)
    if p[2] <= 0.001:
        return None
    u = p[0] / p[2] * intr.fx + intr.cx
    v = intr.height - (p[1] / p[2] * intr.fy + intr.cy)
    return u, v


# ── Forward kinematics (port of KeypointGeometry.ToWorld) ────────────────────

class FrameGeometry:
    """The 3D state one capture was labelled from, lifted out of its label."""

    def __init__(self, label: dict):
        bp = label["base_pose"]
        self.base_pos = np.array([bp["position"][k] for k in "xyz"])
        self.base_rot = quat_to_matrix([bp["rotation"][k] for k in "xyzw"])
        self.scale = np.array([label["base_scale"][k] for k in "xyz"])
        self.pivot = np.array([label["hinge_pivot_local"][k] for k in "xyz"])
        self.axis = np.array([label["hinge_axis_local"][k] for k in "xyz"])
        self.hinge_deg = float(label["hinge_angle_degrees"])
        # The runtime applies Euler(authoredZero + offset) * Inverse(Euler(authoredZero)),
        # which equals Euler(offset) only for an identity authored zero. Labels written
        # since 2026-10-13 carry that exact quaternion; an all-zero value means absent.
        delta = label.get("forearm_rotation_offset_delta")
        if delta and any(abs(float(delta[k])) > 1e-9 for k in "xyzw"):
            self.forearm_offset = quat_to_matrix([float(delta[k]) for k in "xyzw"])
        else:
            self.forearm_offset = euler_to_matrix(
                [label["forearm_rotation_offset"][k] for k in "xyz"])
        self.world_to_cam = np.linalg.inv(
            np.array(label["camera_to_world_m"], dtype=float).reshape(4, 4))
        self.locals = {
            kp["name"]: (np.array([kp["local_position"][a] for a in "xyz"]), kp["group"])
            for kp in label["kp_local"]
        }

    def world(self, name: str, hinge_deg: float | None = None) -> np.ndarray:
        """World position of one keypoint.

        Base-group keypoints (group 0) are static. Forearm-group keypoints
        (group 1) rotate about the pivot by the hinge angle, then receive the
        calibrated forearm rotation offset - matching the rendered
        `calibratedZero * jointRotation` composition.
        """
        local, group = self.locals[name]
        angle = self.hinge_deg if hinge_deg is None else hinge_deg
        if group == 1:
            rel = axis_angle_to_matrix(self.axis, angle) @ (local - self.pivot)
            local = self.pivot + self.forearm_offset @ rel
        return self.base_pos + self.base_rot @ (local * self.scale)

    def keypoints_world(self, hinge_deg: float | None = None) -> dict:
        """Tip and hinge from FK; mid is the WORLD midpoint of the two.

        `forearm_mid`'s own `derivation` field records
        `world_midpoint(elbow_hinge, forearm_tip)` - it is not FK'd from its
        stored `kp_local` position, which is only a nominal value.
        """
        tip = self.world("forearm_tip", hinge_deg)
        hinge = self.world("elbow_hinge", hinge_deg)
        return {"forearm_tip": tip,
                "forearm_mid": (tip + hinge) * 0.5,
                "elbow_hinge": hinge}


# ── Crop (port of ForearmKeypointDetector.ComputeArcCrop) ────────────────────

MIN_VISIBLE_EXTENT_PX = 48.0
LAST_VALID_CROP_MAX_AGE = 20


class CropConfig:
    def __init__(self, session: dict):
        crop = session["crop"]
        self.hinge_range = tuple(crop["hinge_range_deg"])
        self.arc_samples = int(crop["arc_samples"])
        self.padding = float(crop["crop_padding"])
        self.model_input = int(crop["model_input_size"])
        self.half_floor_frac = float(crop["half_side_floor_frac"])


def centered_square(width: int, height: int) -> dict:
    side = min(width, height)
    return {"x": (width - side) // 2, "y": (height - side) // 2,
            "width": side, "height": side}


def compute_arc_crop(geom: FrameGeometry, intr: Intrinsics, cfg: CropConfig):
    """Square crop covering the projected arm across the whole hinge range.

    Returns (crop, ok). `ok` is False when the projection degenerated and the
    caller must substitute a fallback, mirroring the runtime's two guards:
    fewer than two samples in front of the camera, or a projected bounding box
    with almost nothing inside the frame.
    """
    lo, hi = cfg.hinge_range
    min_u = min_v = math.inf
    max_u = max_v = -math.inf
    valid = 0

    def accumulate(world):
        nonlocal min_u, min_v, max_u, max_v, valid
        pt = project(world, geom.world_to_cam, intr)
        if pt is None:
            return
        u, v = pt
        min_u, max_u = min(min_u, u), max(max_u, u)
        min_v, max_v = min(min_v, v), max(max_v, v)
        valid += 1

    for i in range(cfg.arc_samples + 1):
        angle = lo + (hi - lo) * (i / cfg.arc_samples)
        tip = geom.world("forearm_tip", angle)
        hinge = geom.world("elbow_hinge", angle)
        accumulate(tip)
        accumulate((tip + hinge) * 0.5)
    accumulate(geom.world("elbow_hinge"))

    if valid < 2:
        return None, False

    vis_x0 = max(min_u, 0.0)
    vis_x1 = min(max_u, float(intr.width))
    vis_y0 = max(min_v, 0.0)
    vis_y1 = min(max_v, float(intr.height))
    if (vis_x1 - vis_x0 < MIN_VISIBLE_EXTENT_PX
            or vis_y1 - vis_y0 < MIN_VISIBLE_EXTENT_PX):
        return None, False

    center_x = (vis_x0 + vis_x1) * 0.5
    center_y = (vis_y0 + vis_y1) * 0.5
    floor = cfg.model_input * cfg.half_floor_frac
    half_x = max((vis_x1 - vis_x0) * 0.5 * cfg.padding, floor)
    half_y = max((vis_y1 - vis_y0) * 0.5 * cfg.padding, floor)

    # Square, shifted (not shrunk) to stay inside the frame.
    side = min(unity_round(max(half_x, half_y) * 2.0), min(intr.width, intr.height))
    x = clamp(unity_round(center_x) - side // 2, 0, intr.width - side)
    y = clamp(unity_round(center_y) - side // 2, 0, intr.height - side)
    return {"x": x, "y": y, "width": side, "height": side}, True


# ── Label rebuild ────────────────────────────────────────────────────────────

def make_keypoint(name: str, world, geom: FrameGeometry, intr: Intrinsics) -> dict:
    """Port of `MakeFrameKeypoint`.

    Coordinates are deliberately NOT clamped: an out-of-frame value records how
    far outside the arm actually is, which offline re-cropping needs. Behind the
    camera collapses to (0, 0) and invisible, matching the runtime.
    """
    pt = project(world, geom.world_to_cam, intr)
    if pt is None:
        return {"name": name, "x": 0, "y": 0, "confidence": 0.0, "visible": False}
    # float()/bool() rather than the numpy scalars project() returns: numpy
    # types are not JSON serializable and would only fail at write time.
    u, v = float(pt[0]), float(pt[1])
    in_frame = bool(0.0 <= u < intr.width and 0.0 <= v < intr.height)
    return {"name": name, "x": unity_round(u), "y": unity_round(v),
            "confidence": 1.0 if in_frame else 0.0, "visible": in_frame}


def rebuild_label(label: dict, intr: Intrinsics, cfg: CropConfig,
                  last_valid: dict | None, age: int) -> tuple[dict, bool]:
    """Return (new_label, crop_is_valid). `last_valid` supplies the fallback crop."""
    geom = FrameGeometry(label)
    worlds = geom.keypoints_world()

    out = json.loads(json.dumps(label))  # deep copy; preserves unknown fields
    out["keypoints"] = [make_keypoint(n, worlds[n], geom, intr) for n in KEYPOINT_ORDER]
    out["intrinsics"] = intr.as_dict()

    crop, ok = compute_arc_crop(geom, intr, cfg)
    if not ok:
        crop = (last_valid if last_valid is not None and age <= LAST_VALID_CROP_MAX_AGE
                else centered_square(intr.width, intr.height))
    out["crop_rect"] = crop
    out["crop_was_fallback"] = not ok

    # The images are already top-down as stored; the rebuilt projection targets
    # that orientation directly, so no mirror is outstanding.
    out["image_transform"] = {
        "horizontal_mirror": False,
        "vertical_mirror": False,
        "pixel_mapping": "identity",
    }
    return out, ok


def visible_outside_crop(label: dict) -> int:
    crop = label["crop_rect"]
    x0, y0 = crop["x"], crop["y"]
    x1, y1 = x0 + crop["width"], y0 + crop["height"]
    return sum(1 for kp in label["keypoints"]
               if kp["visible"] and not (x0 <= kp["x"] < x1 and y0 <= kp["y"] < y1))


# ── QA gate ──────────────────────────────────────────────────────────────────
#
# v002's capture-time overlays were correct. The corruption happened afterwards,
# in an offline repair, and nothing re-rendered overlays from the FINAL labels
# onto the FINAL pixels. So this gate does both halves:
#
#   * machine checks that can be decided without looking at the image, and
#   * overlays rendered from the written labels onto the written pixels, which a
#     human must sign off with --qa-ack before the manifest is stamped "ready".
#
# The second half is not automatable here - deciding whether a marker sits on the
# arm needs the very detector this dataset trains - so it blocks the status stamp
# instead of pretending to pass.

MARKER_COLORS = {
    "forearm_tip": (255, 140, 26),
    "forearm_mid": (51, 255, 64),
    "elbow_hinge": (26, 217, 255),
}


def machine_checks(label: dict, intr: Intrinsics, stem: str) -> list[str]:
    """Label-side invariants. Returns a list of failure messages."""
    problems = []

    if label["image_width"] != intr.width or label["image_height"] != intr.height:
        problems.append(f"{stem}: label dimensions disagree with intrinsics")

    transform = label.get("image_transform", {})
    if transform.get("horizontal_mirror") or transform.get("vertical_mirror"):
        problems.append(f"{stem}: labels carry an outstanding mirror against the pixels")

    crop = label["crop_rect"]
    if (crop["width"] <= 0 or crop["height"] <= 0
            or crop["x"] < 0 or crop["y"] < 0
            or crop["x"] + crop["width"] > intr.width
            or crop["y"] + crop["height"] > intr.height):
        problems.append(f"{stem}: crop_rect out of bounds: {crop}")

    # elbow_hinge is static and needs no forward kinematics, so it can be
    # re-derived independently of the code path that wrote it.
    geom = FrameGeometry(label)
    world = geom.base_pos + geom.base_rot @ (geom.pivot * geom.scale)
    pt = project(world, geom.world_to_cam, intr)
    stored = next(kp for kp in label["keypoints"] if kp["name"] == "elbow_hinge")
    if pt is None:
        if stored["visible"]:
            problems.append(f"{stem}: elbow_hinge visible but projects behind the camera")
    else:
        du, dv = abs(pt[0] - stored["x"]), abs(pt[1] - stored["y"])
        if du > 1.0 or dv > 1.0:
            problems.append(f"{stem}: elbow_hinge residual ({du:.2f}, {dv:.2f}) px exceeds 1 px")
    return problems


def render_overlay(image_path: Path, label: dict, out_path: Path) -> None:
    """Draw the FINAL label geometry onto the FINAL pixels."""
    from PIL import Image, ImageDraw

    with Image.open(image_path) as source:
        image = source.convert("RGB")
    draw = ImageDraw.Draw(image)

    crop = label["crop_rect"]
    draw.rectangle([crop["x"], crop["y"],
                    crop["x"] + crop["width"] - 1, crop["y"] + crop["height"] - 1],
                   outline=(255, 220, 0), width=3)

    points = {kp["name"]: (kp["x"], kp["y"]) for kp in label["keypoints"]}
    chain = [points[n] for n in ("elbow_hinge", "forearm_mid", "forearm_tip")]
    draw.line(chain, fill=(255, 255, 255), width=2)
    for kp in label["keypoints"]:
        x, y, color = kp["x"], kp["y"], MARKER_COLORS[kp["name"]]
        if kp["visible"]:
            draw.ellipse([x - 10, y - 10, x + 10, y + 10], outline=color, width=5)
        else:
            draw.rectangle([x - 8, y - 8, x + 8, y + 8], outline=color, width=3)

    draw.text((10, 10), f"{label['image_file']}  hinge {label['hinge_angle_degrees']:.1f}",
              fill=(255, 255, 255))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(out_path, quality=90)


# ── Drivers ──────────────────────────────────────────────────────────────────

def load_labels(source: Path) -> list[tuple[str, dict]]:
    paths = sorted((source / "labels").glob("*.json"))
    if not paths:
        raise SystemExit(f"no labels under {source / 'labels'}")
    return [(p.stem, json.loads(p.read_text(encoding="utf-8"))) for p in paths]


def legacy_frame_intrinsics(session: dict) -> Intrinsics:
    """Frame intrinsics as they were at capture time, before the offline mirror.

    The mirror rewrote `intrinsics.fy` to negative and `cy` to `H - 1 - cy`;
    undoing that recovers what `ScaleIntrinsicsToFrame` actually produced.
    """
    intr = Intrinsics.from_dict(session["intrinsics"])
    if intr.fy < 0:
        intr = Intrinsics(intr.fx, -intr.fy, intr.cx,
                          intr.height - 1 - intr.cy, intr.width, intr.height)
    return intr


def run_parity(source: Path, sensor: tuple[int, int], tolerance: float) -> None:
    """Rebuild with the LEGACY intrinsics and report residuals against v002.

    The stored labels are one vertical mirror away from the capture-time
    projection, so the comparison unflips them first. Residuals of order a pixel
    prove the geometry port is faithful; only then is its corrected output
    worth trusting.
    """
    session = json.loads((source / "session.json").read_text(encoding="utf-8"))
    legacy = legacy_frame_intrinsics(session)
    print(f"legacy frame intrinsics: {legacy}")

    worst = 0.0
    over = 0
    residuals = []
    for stem, label in load_labels(source):
        geom = FrameGeometry(label)
        worlds = geom.keypoints_world()
        height = label["image_height"]
        for kp in label["keypoints"]:
            pt = project(worlds[kp["name"]], geom.world_to_cam, legacy)
            if pt is None:
                continue
            # Undo the outstanding mirror on the stored label to compare.
            dx = pt[0] - kp["x"]
            dy = pt[1] - (height - 1 - kp["y"])
            distance = math.hypot(dx, dy)
            residuals.append(distance)
            worst = max(worst, distance)
            if distance > tolerance:
                over += 1
                if over <= 5:
                    print(f"  {stem} {kp['name']}: residual {distance:.2f} px "
                          f"(dx {dx:+.2f}, dy {dy:+.2f})")

    array = np.array(residuals)
    print(f"\nparity over {len(array)} keypoints: "
          f"mean {array.mean():.3f} px, p99 {np.percentile(array, 99):.3f} px, "
          f"max {worst:.3f} px")
    if over:
        raise SystemExit(f"PARITY FAILED: {over} keypoints above {tolerance} px")
    print(f"PARITY OK (all within {tolerance} px)")


def atomic_json(path: Path, payload: dict) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def run_rebuild(source: Path, dest: Path, sensor: tuple[int, int],
                qa_samples: int, qa_ack: bool) -> None:
    session = json.loads((source / "session.json").read_text(encoding="utf-8"))
    legacy = legacy_frame_intrinsics(session)
    # The correction below assumes the pre-2026-08-19 anisotropic squash (fy = fx * 0.75
    # at 1280x960). Applied to a session captured after the fix it would CORRUPT correct
    # intrinsics, so refuse; fresh sessions go through ingest_real_sessions.py instead.
    if abs(legacy.fx - legacy.fy) < 1e-3 * legacy.fx:
        raise SystemExit(
            f"{source.name}: intrinsics are already isotropic (fx={legacy.fx:.3f}, "
            f"fy={legacy.fy:.3f}) - this session was captured after the fix and must not be "
            "'corrected'. Use scripts/ingest_real_sessions.py for new captures.")
    corrected = scale_to_frame(unscale_legacy(legacy, sensor),
                               legacy.width, legacy.height)
    cfg = CropConfig(session)

    print(f"legacy    : {legacy}")
    print(f"corrected : {corrected}")

    if dest.exists() and any(dest.iterdir()):
        raise SystemExit(f"destination is not empty: {dest}")
    for sub in ("images", "labels", "qa"):
        (dest / sub).mkdir(parents=True, exist_ok=True)

    labels = load_labels(source)
    stride = max(1, len(labels) // qa_samples) if qa_samples else 0

    last_valid: dict | None = None
    age = LAST_VALID_CROP_MAX_AGE + 1
    problems: list[str] = []
    fallbacks = 0
    out_of_crop = 0
    rendered = 0

    for index, (stem, label) in enumerate(labels):
        new_label, ok = rebuild_label(label, corrected, cfg, last_valid, age)
        if ok:
            last_valid, age = new_label["crop_rect"], 0
        else:
            fallbacks += 1
            age += 1

        image_name = label.get("image_file") or f"{stem}.jpg"
        source_image = source / "images" / image_name
        if not source_image.exists():
            problems.append(f"{stem}: missing image {image_name}")
            continue
        shutil.copy2(source_image, dest / "images" / image_name)
        atomic_json(dest / "labels" / f"{stem}.json", new_label)

        problems.extend(machine_checks(new_label, corrected, stem))
        out_of_crop += visible_outside_crop(new_label)

        if stride and index % stride == 0:
            render_overlay(dest / "images" / image_name, new_label,
                           dest / "qa" / f"qa_{stem}.jpg")
            rendered += 1

    print(f"\nrebuilt {len(labels)} labels, {fallbacks} crop fallbacks, "
          f"{out_of_crop} visible keypoints outside their crop, "
          f"{rendered} QA overlays rendered")

    if problems:
        for message in problems[:20]:
            print(f"  FAIL {message}")
        raise SystemExit(f"QA GATE FAILED: {len(problems)} problem(s)")
    print("machine checks OK")

    atomic_json(dest / "rebuilt_from.json", {
        "operation": "rebuild_real_dataset",
        "source": source.name,
        "images": len(labels),
        "labels": len(labels),
        "corrections": [
            "labels re-derived from stored 3D geometry, not patched in 2D",
            "fy corrected from the anisotropic-squash bug fixed 2026-08-19",
            "outstanding vertical mirror on labels removed (pixels unchanged)",
            "crop_rect recomputed with ComputeArcCrop under corrected intrinsics",
        ],
        "intrinsics_before": legacy.as_dict(),
        "intrinsics_after": corrected.as_dict(),
        "sensor_resolution": list(sensor),
        "crop_fallbacks": fallbacks,
        "generated_at": datetime.now(timezone.utc).isoformat(),
    })

    new_session = json.loads(json.dumps(session))
    new_session["intrinsics"] = corrected.as_dict()
    new_session["intrinsics_model"] = "crop_v2"
    atomic_json(dest / "session.json", new_session)

    status = "ready" if qa_ack else "pending_qa"
    atomic_json(dest / "manifest.json", {
        "schema_version": 1,
        "dataset_id": f"real-{dest.name}",
        "kind": "real",
        "version": dest.name,
        "status": status,
        "images": len(labels),
        "labels": len(labels),
        "holdout_seed": session.get("holdout_seed", 1337),
        "notes": (f"Rebuilt from {source.name}: labels re-derived from stored 3D geometry "
                  f"with corrected fy and no outstanding mirror. Run "
                  f"scripts/build_dataset_manifest.py to fill in hashes."),
    })

    if qa_ack:
        print(f"\nWrote {dest} (status: ready)")
    else:
        print(f"\nWrote {dest} (status: pending_qa)")
        print(f"Review {dest / 'qa'} - every marker must sit on the arm - then rerun")
        print("with --qa-ack, or stamp the manifest by hand once satisfied.")
    print("Then: python scripts/build_dataset_manifest.py " + str(dest))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source", type=Path, required=True,
                        help="Source dataset directory, e.g. datasets/real/v002.")
    parser.add_argument("--dest", type=Path,
                        help="Destination directory. Required unless --parity.")
    parser.add_argument("--parity", action="store_true",
                        help="Verify the geometry port against the source instead of rebuilding.")
    parser.add_argument("--tolerance", type=float, default=2.5,
                        help="Parity residual tolerance in pixels (default: 2.5).")
    parser.add_argument("--sensor", type=int, nargs=2, default=list(DEFAULT_SENSOR),
                        metavar=("W", "H"), help="Passthrough sensor resolution.")
    parser.add_argument("--qa-samples", type=int, default=40,
                        help="Overlays to render for human review (default: 40).")
    parser.add_argument("--qa-ack", action="store_true",
                        help="Stamp the manifest ready; only after reviewing the overlays.")
    args = parser.parse_args()

    source = args.source.resolve()
    sensor = (args.sensor[0], args.sensor[1])

    if args.parity:
        run_parity(source, sensor, args.tolerance)
        return
    if args.dest is None:
        parser.error("--dest is required unless --parity is given")
    run_rebuild(source, args.dest.resolve(), sensor, args.qa_samples, args.qa_ack)


if __name__ == "__main__":
    main()
