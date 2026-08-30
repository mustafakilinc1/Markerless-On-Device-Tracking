#!/usr/bin/env python3
"""Calibrate synthetic tone response to real captures without copying spatial content.

The transfer is deliberately monotone and spatially preserving: synthetic pixels
keep their hue and their within-image luminance/saturation ranks.  Only the target
luminance and saturation distributions are borrowed from real calibration crops.
This reproduces the capture rig's exposure, shadows, highlights, and saturation
response while retaining the 3DGS geometry, edges, and texture layout.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter


LUMA = np.asarray([0.2126, 0.7152, 0.0722], dtype=np.float32)
IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("synthetic", type=Path)
    parser.add_argument("real", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=20260814)
    parser.add_argument("--size", type=int, default=192)
    parser.add_argument("--unsharp-radius", type=float, default=0.0)
    parser.add_argument("--unsharp-percent", type=int, default=0)
    parser.add_argument("--foreground-color-strength", type=float, default=1.0)
    parser.add_argument("--foreground-lightness-strength", type=float, default=1.0)
    parser.add_argument("--foreground-lightness-offset", type=float, default=0.0)
    parser.add_argument("--foreground-chroma-strength", type=float, default=1.0)
    parser.add_argument("--require-foreground-masks", action="store_true")
    parser.add_argument("--background-rebalance-iterations", type=int, default=4)
    parser.add_argument("--match-background-moments", action="store_true")
    parser.add_argument("--background-rgb-rebalance", action="store_true")
    return parser.parse_args()


def find_image(folder: Path, stem: str) -> Path | None:
    for extension in IMAGE_EXTENSIONS:
        candidate = folder / f"{stem}{extension}"
        if candidate.exists():
            return candidate
    return None


def select_real_labels(folder: Path, count: int, seed: int) -> list[Path]:
    labels = sorted(folder.glob("*.json"))
    if count > len(labels):
        raise ValueError(f"Requested {count} calibration targets from only {len(labels)} labels")
    if count == len(labels):
        return labels
    rng = np.random.default_rng(seed)
    indices = np.sort(rng.choice(len(labels), size=count, replace=False))
    return [labels[int(index)] for index in indices]


def rgb_to_hue_saturation_luma(rgb_u8: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rgb = rgb_u8.astype(np.float32) / 255.0
    high = rgb.max(axis=2)
    low = rgb.min(axis=2)
    delta = high - low
    saturation = np.divide(delta, high, out=np.zeros_like(delta), where=high > 1e-8)
    hue = np.zeros_like(high)
    chromatic = delta > 1e-8
    red, green, blue = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    mask = (high == red) & chromatic
    hue[mask] = ((green[mask] - blue[mask]) / delta[mask]) % 6.0
    mask = (high == green) & chromatic
    hue[mask] = (blue[mask] - red[mask]) / delta[mask] + 2.0
    mask = (high == blue) & chromatic
    hue[mask] = (red[mask] - green[mask]) / delta[mask] + 4.0
    return hue / 6.0, saturation, rgb @ LUMA


def rgb_to_lab(rgb_u8: np.ndarray) -> np.ndarray:
    srgb = rgb_u8.astype(np.float32) / 255.0
    linear = np.where(
        srgb <= 0.04045,
        srgb / 12.92,
        ((srgb + 0.055) / 1.055) ** 2.4,
    )
    xyz = linear @ np.asarray([
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041],
    ], dtype=np.float32).T
    xyz /= np.asarray([0.95047, 1.0, 1.08883], dtype=np.float32)
    delta = 6.0 / 29.0
    f = np.where(xyz > delta ** 3, np.cbrt(xyz), xyz / (3.0 * delta ** 2) + 4.0 / 29.0)
    return np.stack((
        116.0 * f[..., 1] - 16.0,
        500.0 * (f[..., 0] - f[..., 1]),
        200.0 * (f[..., 1] - f[..., 2]),
    ), axis=-1)


def lab_to_rgb(lab: np.ndarray) -> np.ndarray:
    fy = (lab[..., 0] + 16.0) / 116.0
    fx = fy + lab[..., 1] / 500.0
    fz = fy - lab[..., 2] / 200.0
    f = np.stack((fx, fy, fz), axis=-1)
    delta = 6.0 / 29.0
    xyz = np.where(f > delta, f ** 3, 3.0 * delta ** 2 * (f - 4.0 / 29.0))
    xyz *= np.asarray([0.95047, 1.0, 1.08883], dtype=np.float32)
    linear = xyz @ np.asarray([
        [3.2404542, -1.5371385, -0.4985314],
        [-0.9692660, 1.8760108, 0.0415560],
        [0.0556434, -0.2040259, 1.0572252],
    ], dtype=np.float32).T
    linear = np.clip(linear, 0.0, 1.0)
    srgb = np.where(
        linear <= 0.0031308,
        linear * 12.92,
        1.055 * np.power(linear, 1.0 / 2.4) - 0.055,
    )
    return np.clip(np.rint(srgb * 255.0), 0, 255).astype(np.uint8)


def forearm_capsule(label: dict, size: int) -> tuple[np.ndarray, np.ndarray]:
    points = {str(point.get("name", "")): point for point in label.get("keypoints", [])}
    tip = points.get("forearm_tip") or points.get("forearm_end")
    hinge = points.get("elbow_hinge")
    if tip is None or hinge is None:
        empty = np.zeros((size, size), dtype=np.float32)
        return empty.astype(bool), empty
    start = np.asarray([float(hinge["x"]), float(hinge["y"])], dtype=np.float32)
    end = np.asarray([float(tip["x"]), float(tip["y"])], dtype=np.float32)
    direction = end - start
    length_squared = max(float(direction @ direction), 1.0)
    length = np.sqrt(length_squared)
    yy, xx = np.mgrid[:size, :size]
    pixels = np.stack((xx, yy), axis=-1).astype(np.float32)
    along = ((pixels - start) @ direction) / length_squared
    closest = start + np.clip(along, 0.0, 1.0)[..., None] * direction
    distance = np.linalg.norm(pixels - closest, axis=2)

    core = (along >= 0.18) & (along <= 0.82) & (distance <= max(5.0, 0.13 * length))
    radial = np.clip((0.22 * length - distance) / max(0.09 * length, 1.0), 0.0, 1.0)
    start_fade = np.clip((along - 0.08) / 0.10, 0.0, 1.0)
    end_fade = np.clip((0.92 - along) / 0.10, 0.0, 1.0)
    return core, radial * start_fade * end_fade


def real_forearm_region(label: dict, size: int) -> np.ndarray:
    """Broad keypoint-aligned region containing the real forearm shell."""
    points = {str(point.get("name", "")): point for point in label.get("keypoints", [])}
    tip = points.get("forearm_tip") or points.get("forearm_end")
    hinge = points.get("elbow_hinge")
    if tip is None or hinge is None:
        return np.zeros((size, size), dtype=bool)
    start = np.asarray([float(hinge["x"]), float(hinge["y"])], dtype=np.float32)
    end = np.asarray([float(tip["x"]), float(tip["y"])], dtype=np.float32)
    direction = end - start
    length_squared = max(float(direction @ direction), 1.0)
    length = np.sqrt(length_squared)
    yy, xx = np.mgrid[:size, :size]
    pixels = np.stack((xx, yy), axis=-1).astype(np.float32)
    along = ((pixels - start) @ direction) / length_squared
    closest = start + np.clip(along, 0.0, 1.0)[..., None] * direction
    distance = np.linalg.norm(pixels - closest, axis=2)
    return (along >= 0.08) & (along <= 0.92) & (distance <= max(7.0, 0.24 * length))


def real_forearm_shell(lab: np.ndarray, label: dict) -> np.ndarray:
    """Select cold/neutral real shell pixels without using synthetic silhouette."""
    region = real_forearm_region(label, lab.shape[0])
    chroma = np.linalg.norm(lab[..., 1:3], axis=2)
    candidates = region & (lab[..., 0] >= 35.0) & (lab[..., 0] <= 96.0)
    if int(candidates.sum()) < 64:
        return candidates
    # The neutral robot shell is the lowest-chroma population in the broad
    # forearm region; this rejects hands, beige floor, and coloured equipment.
    chroma_cutoff = min(20.0, float(np.percentile(chroma[candidates], 35.0)))
    return candidates & (chroma <= chroma_cutoff)


def match_forearm_white_balance(source: np.ndarray, target: np.ndarray, label: dict) -> tuple[np.ndarray, tuple[float, float]]:
    """Match neutral forearm chroma to the paired capture using a soft Lab correction."""
    size = source.shape[0]
    core, soft_weight = forearm_capsule(label, size)
    _, source_saturation, source_luma = rgb_to_hue_saturation_luma(source)
    _, target_saturation, target_luma = rgb_to_hue_saturation_luma(target)
    neutral_core = (
        core
        & (source_saturation < 0.35)
        & (target_saturation < 0.35)
        & (source_luma > 0.12) & (source_luma < 0.95)
        & (target_luma > 0.12) & (target_luma < 0.95)
    )
    if int(neutral_core.sum()) < 32:
        return source, (0.0, 0.0)

    source_lab = rgb_to_lab(source)
    target_lab = rgb_to_lab(target)
    delta_a = float(np.clip(
        np.median(target_lab[..., 1][neutral_core]) - np.median(source_lab[..., 1][neutral_core]),
        -12.0, 12.0))
    delta_b = float(np.clip(
        np.median(target_lab[..., 2][neutral_core]) - np.median(source_lab[..., 2][neutral_core]),
        -12.0, 12.0))

    # Avoid recolouring hands and highly coloured background pixels that happen
    # to cross the geometric capsule.
    # Pixels accepted by the neutral core receive the full correction.  The
    # falloff starts only above S=0.35 and reaches zero at S=0.65.
    neutral_weight = np.clip((0.65 - source_saturation) / 0.30, 0.0, 1.0)
    weight = (soft_weight * neutral_weight)[..., None]
    adjusted = source_lab.copy()
    adjusted[..., 1:3] += weight * np.asarray([delta_a, delta_b], dtype=np.float32)
    return lab_to_rgb(adjusted), (delta_a, delta_b)


def load_foreground_mask(synthetic_root: Path, label: dict, stem: str, size: int) -> np.ndarray | None:
    """Load Unity's crop-aligned 3DGS alpha mask, if this batch exports one."""
    mask_name = str(label.get("foreground_mask_file", ""))
    mask_path = synthetic_root / "masks" / mask_name if mask_name else None
    if mask_path is None or not mask_path.exists():
        mask_path = find_image(synthetic_root / "masks", stem)
    if mask_path is None:
        return None
    with Image.open(mask_path) as image:
        image = image.convert("L").resize((size, size), Image.Resampling.BILINEAR)
        return np.asarray(image, dtype=np.float32) / 255.0


def robust_lab_axis(values: np.ndarray) -> tuple[float, float]:
    median = float(np.median(values))
    q10, q90 = np.percentile(values, (10.0, 90.0))
    return median, max(float(q90 - q10), 1.0)


def monotone_quantile_map(values: np.ndarray, source_samples: np.ndarray, target_samples: np.ndarray) -> np.ndarray:
    """Map one Lab axis through robust paired quantiles without spatial copying."""
    percentiles = (2.0, 10.0, 25.0, 50.0, 75.0, 90.0, 98.0)
    source_quantiles = np.percentile(source_samples, percentiles).astype(np.float32)
    target_quantiles = np.percentile(target_samples, percentiles).astype(np.float32)
    # np.interp requires strictly increasing knots.  Tiny offsets preserve a
    # monotone mapping when sensor clipping creates repeated quantiles.
    source_quantiles = np.maximum.accumulate(
        source_quantiles + np.arange(len(source_quantiles), dtype=np.float32) * 1e-4)
    return np.interp(values, source_quantiles, target_quantiles).astype(np.float32)


def match_masked_foreground_color(
    source: np.ndarray,
    target: np.ndarray,
    alpha: np.ndarray,
    label: dict,
    strength: float,
    lightness_strength: float,
    lightness_offset: float,
    chroma_strength: float,
) -> tuple[np.ndarray, dict[str, float]]:
    """Match the full rendered robot shell's Lab chroma distribution.

    The paired real crop supplies distribution statistics only; no real spatial
    pixels are copied.  Unity's alpha mask prevents background pixels from
    influencing or receiving the correction.  Dark joints and saturated details
    are softly protected while the warm, light robot shell receives full weight.
    """
    source_lab = rgb_to_lab(source)
    target_lab = rgb_to_lab(target)
    source_chroma = np.linalg.norm(source_lab[..., 1:3], axis=2)
    target_chroma = np.linalg.norm(target_lab[..., 1:3], axis=2)
    core = alpha >= 0.65
    source_shell = (
        core
        & (source_lab[..., 0] >= 25.0) & (source_lab[..., 0] <= 96.0)
        & (source_chroma <= 45.0)
    )
    target_shell = real_forearm_shell(target_lab, label)
    if int(source_shell.sum()) < 64 or int(target_shell.sum()) < 64:
        return source, {
            "source_shell_pixels": float(source_shell.sum()),
            "target_shell_pixels": float(target_shell.sum()),
            "delta_L": 0.0,
            "delta_a": 0.0,
            "delta_b": 0.0,
            "scale_L": 1.0,
            "scale_a": 1.0,
            "scale_b": 1.0,
        }

    adjusted = source_lab.copy()
    stats: dict[str, float] = {
        "source_shell_pixels": float(source_shell.sum()),
        "target_shell_pixels": float(target_shell.sum()),
    }
    mapped_lab = source_lab.copy()
    for lab_channel in (0, 1, 2):
        source_median, source_span = robust_lab_axis(source_lab[..., lab_channel][source_shell])
        target_median, target_span = robust_lab_axis(target_lab[..., lab_channel][target_shell])
        scale = float(target_span / source_span)
        mapped_lab[..., lab_channel] = monotone_quantile_map(
            source_lab[..., lab_channel],
            source_lab[..., lab_channel][source_shell],
            target_lab[..., lab_channel][target_shell],
        )
        axis = ("L", "a", "b")[lab_channel]
        stats[f"source_median_{axis}"] = source_median
        stats[f"target_median_{axis}"] = target_median
        stats[f"delta_{axis}"] = target_median - source_median
        stats[f"scale_{axis}"] = scale

    # Full-strength on the light low/moderate-chroma shell, feathered at alpha
    # edges.  Preserve black joints and genuinely saturated markings.
    alpha_weight = np.clip(alpha / 0.65, 0.0, 1.0)
    light_weight = np.clip((source_lab[..., 0] - 12.0) / 13.0, 0.0, 1.0)
    chroma_weight = np.clip((65.0 - source_chroma) / 20.0, 0.0, 1.0)
    base_weight = np.clip(alpha_weight * light_weight * chroma_weight * strength, 0.0, 1.0)
    adjusted[..., 0] = (
        source_lab[..., 0] * (1.0 - base_weight * lightness_strength)
        + mapped_lab[..., 0] * base_weight * lightness_strength
        + base_weight * lightness_offset
    )
    chroma_blend = (base_weight * chroma_strength)[..., None]
    adjusted[..., 1:3] = (
        source_lab[..., 1:3] * (1.0 - chroma_blend)
        + mapped_lab[..., 1:3] * chroma_blend
    )
    return lab_to_rgb(adjusted), stats


def hsv_unit_rgb(hue: np.ndarray, saturation: np.ndarray) -> np.ndarray:
    hue_sector = (hue * 6.0) % 6.0
    sector = np.floor(hue_sector).astype(np.int32)
    fraction = hue_sector - sector
    one = np.ones_like(hue)
    p = 1.0 - saturation
    q = 1.0 - fraction * saturation
    t = 1.0 - (1.0 - fraction) * saturation
    choices = (
        (one, t, p), (q, one, p), (p, one, t),
        (p, q, one), (t, p, one), (one, p, q),
    )
    result = np.empty(hue.shape + (3,), dtype=np.float32)
    for index, values in enumerate(choices):
        mask = sector == index
        for channel in range(3):
            result[..., channel][mask] = values[channel][mask]
    return result


def rank_map(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Assign sorted target values along stable source ranks."""
    order = np.argsort(source.ravel(), kind="stable")
    mapped = np.empty(source.size, dtype=np.float32)
    mapped[order] = np.sort(target.ravel())
    return mapped.reshape(source.shape)


def transfer_tone(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    source_hue, source_saturation, source_luma = rgb_to_hue_saturation_luma(source)
    _, target_saturation, target_luma = rgb_to_hue_saturation_luma(target)

    desired_saturation = rank_map(source_saturation, target_saturation)
    desired_luma = rank_map(source_luma, target_luma)

    # Reconstruct the source hue at the desired saturation, then choose value so
    # its luminance follows the desired monotone tone curve.
    unit_rgb = hsv_unit_rgb(source_hue, desired_saturation)
    unit_luma = unit_rgb @ LUMA
    value = np.minimum(1.0, desired_luma / np.maximum(unit_luma, 1e-8))
    result = np.clip(np.rint(unit_rgb * value[..., None] * 255.0), 0, 255).astype(np.uint8)

    # Preserve the capture's exact sensor-floor and highlight-clipping counts.
    result[desired_luma < 0.01] = 0
    result[desired_luma > 0.99] = 255
    return result


def transfer_rgb_marginals(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Match RGB channel distributions without copying spatial pixels."""
    return np.stack([
        np.clip(np.rint(rank_map(
            source[..., channel].astype(np.float32),
            target[..., channel].astype(np.float32),
        )), 0, 255).astype(np.uint8)
        for channel in range(3)
    ], axis=2)


def rebalance_background_tone(
    image: np.ndarray,
    target: np.ndarray,
    protected_foreground: np.ndarray,
    alpha: np.ndarray,
    iterations: int,
    match_moments: bool,
    rgb_rebalance: bool,
) -> np.ndarray:
    """Restore global capture statistics by changing only non-foreground pixels."""
    result = image
    protection = np.clip(alpha / 0.65, 0.0, 1.0)[..., None]
    for _ in range(max(0, iterations)):
        if rgb_rebalance:
            rgb_matched = transfer_rgb_marginals(result, target)
            result = np.clip(np.rint(
                rgb_matched * (1.0 - protection) + protected_foreground * protection
            ), 0, 255).astype(np.uint8)
        globally_matched = transfer_tone(result, target)
        result = np.clip(np.rint(
            globally_matched * (1.0 - protection) + protected_foreground * protection
        ), 0, 255).astype(np.uint8)

    if not match_moments:
        return result

    # The protected foreground necessarily perturbs whole-image moments.  Make
    # the small compensating correction in background pixels only so the final
    # RGB means and luma spread still match the capture target.
    rgb = result.astype(np.float32) / 255.0
    target_rgb = target.astype(np.float32) / 255.0
    background = 1.0 - protection
    pixel_count = float(rgb.shape[0] * rgb.shape[1])
    background_mass = max(float(background.sum()), 1.0)
    target_mean = target_rgb.reshape(-1, 3).mean(axis=0)

    def correct_means(value: np.ndarray) -> np.ndarray:
        for _ in range(4):
            current_mean = value.reshape(-1, 3).mean(axis=0)
            delta = (target_mean - current_mean) * pixel_count / background_mass
            value = np.clip(value + background * delta.reshape(1, 1, 3), 0.0, 1.0)
        return value

    rgb = correct_means(rgb)
    target_luma = target_rgb @ LUMA
    target_std = max(float(target_luma.std()), 1e-5)
    for _ in range(3):
        current_luma = rgb @ LUMA
        current_std = max(float(current_luma.std()), 1e-5)
        contrast = float(np.clip(target_std / current_std, 0.8, 1.25))
        rgb = np.clip(
            rgb + background * (contrast - 1.0) * (rgb - target_mean.reshape(1, 1, 3)),
            0.0,
            1.0,
        )
        rgb = correct_means(rgb)
    return np.clip(np.rint(rgb * 255.0), 0, 255).astype(np.uint8)


def load_real_crop(real_root: Path, label_path: Path, size: int, crop_override: dict | None = None) -> np.ndarray:
    label = json.loads(label_path.read_text(encoding="utf-8"))
    image_path = real_root / "images" / str(label.get("image_file", ""))
    if not image_path.exists():
        fallback = find_image(real_root / "images", label_path.stem)
        if fallback is None:
            raise FileNotFoundError(f"Missing real image for {label_path}")
        image_path = fallback
    crop = crop_override or label.get("crop_rect") or {}
    x, y = int(crop.get("x", 0)), int(crop.get("y", 0))
    width, height = int(crop.get("width", 0)), int(crop.get("height", 0))
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid crop_rect in {label_path}")
    with Image.open(image_path) as image:
        image = image.convert("RGB").crop((x, y, x + width, y + height))
        image = image.resize((size, size), Image.Resampling.BILINEAR)
        return np.asarray(image, dtype=np.uint8)


def main() -> int:
    args = parse_args()
    synthetic_labels = sorted((args.synthetic / "labels").glob("*.json"))
    if not synthetic_labels:
        raise FileNotFoundError(f"No synthetic labels in {args.synthetic / 'labels'}")
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(f"Refusing non-empty output directory: {args.output}")

    targets = select_real_labels(args.real / "labels", len(synthetic_labels), args.seed)
    images_out = args.output / "images"
    labels_out = args.output / "labels"
    masks_out = args.output / "masks"
    images_out.mkdir(parents=True, exist_ok=True)
    labels_out.mkdir(parents=True, exist_ok=True)

    white_balance_deltas: list[tuple[float, float]] = []
    foreground_color_stats: list[dict[str, float]] = []
    mask_count = 0
    for synthetic_label_path, target_label_path in zip(synthetic_labels, targets):
        synthetic_label = json.loads(synthetic_label_path.read_text(encoding="utf-8"))
        synthetic_image_path = args.synthetic / "images" / str(synthetic_label.get("image_file", ""))
        if not synthetic_image_path.exists():
            fallback = find_image(args.synthetic / "images", synthetic_label_path.stem)
            if fallback is None:
                raise FileNotFoundError(f"Missing synthetic image for {synthetic_label_path}")
            synthetic_image_path = fallback
        with Image.open(synthetic_image_path) as image:
            image = image.convert("RGB").resize((args.size, args.size), Image.Resampling.BILINEAR)
            if args.unsharp_radius > 0.0 and args.unsharp_percent > 0:
                image = image.filter(ImageFilter.UnsharpMask(
                    radius=args.unsharp_radius,
                    percent=args.unsharp_percent,
                    threshold=1,
                ))
            source = np.asarray(image, dtype=np.uint8)
        target = load_real_crop(args.real, target_label_path, args.size)
        calibrated = transfer_tone(source, target)
        foreground_mask = load_foreground_mask(
            args.synthetic, synthetic_label, synthetic_label_path.stem, args.size)
        if args.require_foreground_masks and foreground_mask is None:
            raise FileNotFoundError(f"Missing foreground mask for {synthetic_label_path}")
        paired_source = str(synthetic_label.get("source", ""))
        if paired_source.startswith("synthetic_empirical:"):
            paired_stem = paired_source.split(":", 1)[1]
            paired_label_path = args.real / "labels" / f"{paired_stem}.json"
            if paired_label_path.exists():
                paired_target = load_real_crop(
                    args.real,
                    paired_label_path,
                    args.size,
                    synthetic_label.get("crop_rect") or None,
                )
                if foreground_mask is not None:
                    calibrated, color_stats = match_masked_foreground_color(
                        calibrated,
                        paired_target,
                        foreground_mask,
                        synthetic_label,
                        args.foreground_color_strength,
                        args.foreground_lightness_strength,
                        args.foreground_lightness_offset,
                        args.foreground_chroma_strength,
                    )
                    foreground_color_stats.append(color_stats)
                    calibrated = rebalance_background_tone(
                        calibrated,
                        target,
                        calibrated.copy(),
                        foreground_mask,
                        args.background_rebalance_iterations,
                        args.match_background_moments,
                        args.background_rgb_rebalance,
                    )
                else:
                    calibrated, white_balance_delta = match_forearm_white_balance(
                        calibrated, paired_target, synthetic_label)
                    white_balance_deltas.append(white_balance_delta)
        Image.fromarray(calibrated, mode="RGB").save(images_out / f"{synthetic_label_path.stem}.png")
        shutil.copy2(synthetic_label_path, labels_out / synthetic_label_path.name)
        if foreground_mask is not None:
            mask_name = str(synthetic_label.get("foreground_mask_file", ""))
            source_mask_path = args.synthetic / "masks" / mask_name if mask_name else None
            if source_mask_path is None or not source_mask_path.is_file():
                source_mask_path = find_image(args.synthetic / "masks", synthetic_label_path.stem)
            if source_mask_path is not None and source_mask_path.is_file():
                masks_out.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source_mask_path, masks_out / f"{synthetic_label_path.stem}.png")
                mask_count += 1

    source_manifest_path = args.synthetic / "generation_manifest.json"
    manifest = json.loads(source_manifest_path.read_text(encoding="utf-8")) \
        if source_manifest_path.exists() else {}
    manifest["photometric_calibration"] = {
        "method": "masked_foreground_lab_quantiles+background_tone_rebalance@5",
        "source_dataset": str(args.synthetic.resolve()),
        "reference_dataset": str(args.real.resolve()),
        "seed": args.seed,
        "unsharp_radius": args.unsharp_radius,
        "unsharp_percent": args.unsharp_percent,
        "foreground_color_strength": args.foreground_color_strength,
        "foreground_lightness_strength": args.foreground_lightness_strength,
        "foreground_lightness_offset": args.foreground_lightness_offset,
        "foreground_chroma_strength": args.foreground_chroma_strength,
        "background_rebalance_iterations": args.background_rebalance_iterations,
        "match_background_moments": args.match_background_moments,
        "background_rgb_rebalance": args.background_rgb_rebalance,
        "spatial_pixels_copied": False,
        "foreground_color_transfer": "paired_full_3dgs_alpha_monotone_lab_quantiles" if foreground_color_stats else "unavailable",
        "foreground_mask_count": mask_count,
        "foreground_median_delta_L": float(np.median([value["delta_L"] for value in foreground_color_stats])) if foreground_color_stats else 0.0,
        "foreground_median_delta_a": float(np.median([value["delta_a"] for value in foreground_color_stats])) if foreground_color_stats else 0.0,
        "foreground_median_delta_b": float(np.median([value["delta_b"] for value in foreground_color_stats])) if foreground_color_stats else 0.0,
        "foreground_median_scale_L": float(np.median([value["scale_L"] for value in foreground_color_stats])) if foreground_color_stats else 1.0,
        "foreground_median_scale_a": float(np.median([value["scale_a"] for value in foreground_color_stats])) if foreground_color_stats else 1.0,
        "foreground_median_scale_b": float(np.median([value["scale_b"] for value in foreground_color_stats])) if foreground_color_stats else 1.0,
        "foreground_white_balance_fallback": "paired_neutral_forearm_lab",
        "foreground_white_balance_median_delta_a": float(np.median([value[0] for value in white_balance_deltas])) if white_balance_deltas else 0.0,
        "foreground_white_balance_median_delta_b": float(np.median([value[1] for value in white_balance_deltas])) if white_balance_deltas else 0.0,
        "preserves": ["synthetic_spatial_layout", "luminance_rank", "saturation_rank", "geometry", "edges"],
    }
    manifest["image_count"] = len(synthetic_labels)
    manifest["label_count"] = len(synthetic_labels)
    (args.output / "generation_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Calibrated {len(synthetic_labels)} images -> {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
