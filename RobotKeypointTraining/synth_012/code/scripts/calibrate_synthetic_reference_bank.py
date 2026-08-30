#!/usr/bin/env python3
"""Pose-conditioned photometric calibration for generated synthetic arms.

The script uses Unity's crop-aligned alpha mask to isolate the rendered arm,
selects the closest manually masked real appearance reference, aligns that
reference with the synthetic keypoints, and applies color, low-frequency
lighting, highlight, and alpha-edge corrections before recompositing the arm
over its original background.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from calibrate_synthetic_photometrics import lab_to_rgb, load_foreground_mask, rgb_to_lab
from match_masked_reference_colors import (
    apply_transfer,
    color_score,
    compress_excess_shell_highlights,
    crop_masked_real,
    fit_luminance_field,
    lighting_direction_similarity,
    real_foreground_mask,
    shell_mask,
    spatial_features,
    spatially_relight,
    tighten_alpha_matte,
    transfer_knots,
)


CALIBRATION_STEMS = ("real_00060", "real_00066", "real_00117", "real_01953", "real_02174")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("synthetic", type=Path)
    parser.add_argument("real", type=Path)
    parser.add_argument("pose_index", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--size", type=int, default=192)
    parser.add_argument("--relight-strength", type=float, default=1.5)
    parser.add_argument("--highlight-allowance", type=float, default=20.0)
    parser.add_argument("--highlight-compression", type=float, default=0.85)
    parser.add_argument("--alpha-low", type=float, default=0.08)
    parser.add_argument("--alpha-high", type=float, default=0.65)
    parser.add_argument("--contact-sheet-samples", type=int, default=12)
    parser.add_argument("--progress-every", type=int, default=100)
    parser.add_argument("--force-reference", choices=CALIBRATION_STEMS)
    return parser.parse_args()


def load_rgb(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"), dtype=np.uint8)


def real_crop_keypoints(label: dict, size: int) -> dict[str, np.ndarray]:
    crop = label["crop_rect"]
    width = float(crop["width"])
    height = float(crop["height"])
    result: dict[str, np.ndarray] = {}
    for point in label["keypoints"]:
        name = str(point["name"]).replace("forearm_end", "forearm_tip")
        result[name] = np.asarray([
            (float(point["x"]) - float(crop["x"])) * size / width,
            (float(point["y"]) - float(crop["y"])) * size / height,
        ], dtype=np.float64)
    return result


def synthetic_keypoints(label: dict) -> dict[str, np.ndarray]:
    return {
        str(point["name"]).replace("forearm_end", "forearm_tip"): np.asarray(
            [float(point["x"]), float(point["y"])], dtype=np.float64)
        for point in label["keypoints"]
    }


def estimate_similarity(source: dict[str, np.ndarray], target: dict[str, np.ndarray]) -> np.ndarray:
    names = [name for name in ("forearm_tip", "forearm_mid", "elbow_hinge")
             if name in source and name in target]
    if len(names) < 2:
        raise RuntimeError("At least two shared keypoints are required for reference alignment")
    design: list[list[float]] = []
    values: list[float] = []
    for name in names:
        x, y = source[name]
        u, v = target[name]
        design.extend(([x, -y, 1.0, 0.0], [y, x, 0.0, 1.0]))
        values.extend((u, v))
    a, b, tx, ty = np.linalg.lstsq(
        np.asarray(design, dtype=np.float64), np.asarray(values, dtype=np.float64), rcond=None)[0]
    return np.asarray([[a, -b, tx], [b, a, ty], [0.0, 0.0, 1.0]], dtype=np.float64)


def warp_array(array: np.ndarray, source_to_target: np.ndarray, size: int,
               mask: bool = False) -> np.ndarray:
    inverse = np.linalg.inv(source_to_target)
    coefficients = tuple(float(value) for value in inverse[:2].reshape(-1))
    image = Image.fromarray(array)
    warped = image.transform(
        (size, size), Image.Transform.AFFINE, coefficients,
        resample=Image.Resampling.BILINEAR,
        fillcolor=0 if mask else (255, 255, 255),
    )
    return np.asarray(warped, dtype=np.uint8)


def augmented_view(source_view: np.ndarray, augmentation: dict) -> np.ndarray:
    direction = source_view.astype(np.float64)
    direction /= max(float(np.linalg.norm(direction)), 1e-8)
    azimuth = math.atan2(direction[0], direction[2]) + math.radians(
        float(augmentation.get("empirical_azimuth_delta_degrees", 0.0)))
    elevation = math.asin(float(np.clip(direction[1], -1.0, 1.0))) + math.radians(
        float(augmentation.get("empirical_elevation_delta_degrees", 0.0)))
    elevation = float(np.clip(elevation, math.radians(-89.0), math.radians(89.0)))
    return np.asarray([
        math.cos(elevation) * math.sin(azimuth),
        math.sin(elevation),
        math.cos(elevation) * math.cos(azimuth),
    ], dtype=np.float64)


def choose_reference(label: dict, index: dict[str, np.ndarray], calibration_indices: np.ndarray) -> tuple[int, dict]:
    augmentation = label.get("synthetic_augmentation") or {}
    source_stem = str(augmentation.get("empirical_reference_stem", ""))
    stem_lookup = {str(stem): position for position, stem in enumerate(index["stems"])}
    if source_stem not in stem_lookup:
        raise RuntimeError(f"Reference {source_stem!r} is absent from the pose index")
    source_index = stem_lookup[source_stem]
    view = augmented_view(index["view_directions"][source_index], augmentation)
    output_distance = float(augmentation.get(
        "empirical_output_distance_meters", index["distances_m"][source_index]))
    hinge = float(label["hinge_angle_degrees"])

    candidate_views = index["view_directions"][calibration_indices].astype(np.float64)
    cosine = np.clip(candidate_views @ view, -1.0, 1.0)
    view_degrees = np.degrees(np.arccos(cosine))
    candidate_distances = index["distances_m"][calibration_indices].astype(np.float64)
    distance_log_ratio = np.abs(np.log(np.maximum(output_distance, 1e-5) /
                                       np.maximum(candidate_distances, 1e-5)))
    hinge_delta = np.abs(index["hinge_degrees"][calibration_indices].astype(np.float64) - hinge)
    normalized = (view_degrees / 25.0) ** 2 + (distance_log_ratio / math.log(1.4)) ** 2 + (hinge_delta / 40.0) ** 2
    local = int(np.argmin(normalized))
    chosen = int(calibration_indices[local])
    return chosen, {
        "pose_distance": float(math.sqrt(normalized[local])),
        "view_angle_degrees": float(view_degrees[local]),
        "distance_ratio": float(output_distance / candidate_distances[local]),
        "hinge_delta_degrees": float(hinge_delta[local]),
    }


def reconstruct_background(synthetic: Path, label: dict, manifest: dict, size: int,
                           composite: np.ndarray, alpha: np.ndarray) -> tuple[np.ndarray, float]:
    path = Path(manifest["background_folder"]) / str(label["background_file"])
    with Image.open(path) as image:
        resolution = manifest["render_resolution"]
        render_size = (int(resolution["x"]), int(resolution["y"]))
        image = image.convert("RGB").resize(render_size, Image.Resampling.BILINEAR)
        crop = label["crop_rect"]
        image = image.crop((int(crop["x"]), int(crop["y"]),
                            int(crop["x"] + crop["width"]), int(crop["y"] + crop["height"])))
        image = image.resize((size, size), Image.Resampling.BILINEAR)
        background = np.asarray(image, dtype=np.uint8)
    outside = alpha < 0.02
    residual = float(np.mean(np.abs(
        composite[outside].astype(np.float32) - background[outside].astype(np.float32)
    ))) if int(outside.sum()) else 0.0
    return background, residual


def recover_foreground(composite: np.ndarray, background: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    a = np.clip(alpha[..., None].astype(np.float32), 0.04, 1.0)
    foreground = (composite.astype(np.float32) - background.astype(np.float32) * (1.0 - a)) / a
    foreground = np.clip(np.rint(foreground), 0, 255).astype(np.uint8)
    foreground[alpha < 0.04] = composite[alpha < 0.04]
    return foreground


def composite_foreground(foreground: np.ndarray, background: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    a = np.clip(alpha[..., None].astype(np.float32), 0.0, 1.0)
    return np.clip(np.rint(
        foreground.astype(np.float32) * a + background.astype(np.float32) * (1.0 - a)
    ), 0, 255).astype(np.uint8)


def robust_matte_transfer(source_lab: np.ndarray, target_lab: np.ndarray,
                          source_shell: np.ndarray, target_shell: np.ndarray) -> np.ndarray:
    """Match robust Lab location/contrast without expanding splat highlights."""
    mapped = source_lab.copy()
    for channel in range(3):
        source_values = source_lab[..., channel][source_shell]
        target_values = target_lab[..., channel][target_shell]
        source_p10, source_median, source_p90 = np.percentile(source_values, (10, 50, 90))
        target_p10, target_median, target_p90 = np.percentile(target_values, (10, 50, 90))
        scale = float(target_p90 - target_p10) / max(float(source_p90 - source_p10), 1e-3)
        scale = float(np.clip(scale, 0.35, 1.35))
        mapped[..., channel] = target_median + (source_lab[..., channel] - source_median) * scale
        lower, upper = np.percentile(target_values, (1, 99))
        allowance = 2.0 if channel == 0 else 1.0
        mapped[..., channel] = np.clip(mapped[..., channel], lower - allowance, upper + allowance)
    return mapped


def bounded_spatial_relight(mapped_lab: np.ndarray, source_shell: np.ndarray,
                            target_lab: np.ndarray, target_shell: np.ndarray,
                            transfer_region: np.ndarray, strength: float) -> np.ndarray:
    """Move the broad light gradient while keeping luminance within a matte envelope."""
    features = spatial_features(mapped_lab.shape[:2])
    source_coefficients = fit_luminance_field(mapped_lab[..., 0], source_shell, features)
    target_coefficients = fit_luminance_field(target_lab[..., 0], target_shell, features)
    source_field = np.tensordot(features, source_coefficients, axes=([2], [0]))
    target_field = np.tensordot(features, target_coefficients, axes=([2], [0]))
    result = mapped_lab.copy()
    delta = np.clip(target_field - source_field, -8.0, 8.0) * float(np.clip(strength, 0.0, 1.5))
    result[..., 0][transfer_region] += delta[transfer_region]

    current = result[..., 0][source_shell]
    target = target_lab[..., 0][target_shell]
    current_p10, current_median, current_p90 = np.percentile(current, (10, 50, 90))
    target_p10, target_median, target_p90 = np.percentile(target, (10, 50, 90))
    scale = float(np.clip(
        (target_p90 - target_p10) / max(float(current_p90 - current_p10), 1e-3), 0.5, 1.25))
    luminance = target_median + (result[..., 0] - current_median) * scale
    lower, upper = np.percentile(target, (1, 99))
    result[..., 0] = np.clip(luminance, lower - 2.0, upper + 2.0)
    return result


def make_contact_sheet(rows: list[dict], path: Path, size: int) -> None:
    label_height = 26
    canvas = Image.new("RGB", (len(rows) * size, label_height + size * 3), "white")
    draw = ImageDraw.Draw(canvas)
    for column, row in enumerate(rows):
        x = column * size
        draw.text((x + 2, 3), f"{row['frame']}->{row['reference'][-5:]}", fill="black")
        canvas.paste(Image.fromarray(row["raw"]), (x, label_height))
        canvas.paste(Image.fromarray(row["corrected"]), (x, label_height + size))
        canvas.paste(Image.fromarray(row["target"]), (x, label_height + size * 2))
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)


def main() -> int:
    args = parse_args()
    if args.output.exists():
        raise FileExistsError(f"Output must not exist: {args.output}")
    manifest = json.loads((args.synthetic / "generation_manifest.json").read_text(encoding="utf-8"))
    archive = np.load(args.pose_index)
    index = {name: archive[name] for name in archive.files}
    stem_lookup = {str(stem): position for position, stem in enumerate(index["stems"])}
    calibration_indices = np.asarray([stem_lookup[stem] for stem in CALIBRATION_STEMS], dtype=np.int64)

    reference_data: dict[str, dict] = {}
    for stem in CALIBRATION_STEMS:
        label = json.loads((args.real / "labels" / f"{stem}.json").read_text(encoding="utf-8"))
        rgb = crop_masked_real(args.real / "masked" / f"{stem}.png", label["crop_rect"], args.size)
        coverage = real_foreground_mask(rgb)
        reference_data[stem] = {
            "label": label,
            "rgb": rgb,
            "coverage": coverage,
            "points": real_crop_keypoints(label, args.size),
        }

    for directory in ("images", "labels", "masks", "references"):
        (args.output / directory).mkdir(parents=True, exist_ok=(directory != "images"))

    report_rows: list[dict] = []
    contacts: list[dict] = []
    label_paths = sorted((args.synthetic / "labels").glob("*.json"))
    sample_count = min(max(args.contact_sheet_samples, 0), len(label_paths))
    contact_indices = set(np.linspace(
        0, len(label_paths) - 1, sample_count, dtype=np.int64).tolist()
    ) if sample_count else set()
    started_at = time.monotonic()
    for frame_index, label_path in enumerate(label_paths):
        label = json.loads(label_path.read_text(encoding="utf-8"))
        candidate_indices = calibration_indices
        if args.force_reference:
            candidate_indices = np.asarray(
                [stem_lookup[args.force_reference]], dtype=np.int64)
        chosen_index, pose = choose_reference(label, index, candidate_indices)
        reference_stem = str(index["stems"][chosen_index])
        reference = reference_data[reference_stem]
        transform = estimate_similarity(reference["points"], synthetic_keypoints(label))
        target_rgb = warp_array(reference["rgb"], transform, args.size)
        target_coverage = warp_array(
            (reference["coverage"].astype(np.uint8) * 255), transform, args.size, mask=True) >= 128
        target_support = np.asarray(
            Image.fromarray(target_coverage.astype(np.uint8) * 255).filter(
                ImageFilter.MaxFilter(31)), dtype=np.uint8) >= 128

        raw = load_rgb(args.synthetic / "images" / str(label["image_file"]))
        alpha = load_foreground_mask(args.synthetic, label, label_path.stem, args.size)
        if alpha is None:
            raise RuntimeError(f"Missing foreground mask for {label_path.stem}")
        # Correct the saved composite directly. Reconstructing Unity's background
        # from the source file is not exact because the generator center-squares it,
        # resamples it on the GPU, and applies session photometrics after compositing.
        # Using the saved pixels keeps the background bit-identical outside the mask.
        foreground = raw.copy()
        source_lab = rgb_to_lab(foreground)
        target_lab = rgb_to_lab(target_rgb)
        source_shell = shell_mask(source_lab, alpha >= 0.72, synthetic=True)
        target_shell = shell_mask(target_lab, target_coverage, synthetic=False)
        reference_alignment_fallback = int(target_shell.sum()) < 64
        if reference_alignment_fallback:
            # Extreme augmented poses can move almost the entire warped real
            # matte outside the crop. Color transfer only needs a material
            # distribution, so use the complete reference crop and omit the
            # spatial lighting-field transfer for those frames.
            target_rgb = reference["rgb"]
            target_coverage = reference["coverage"]
            target_lab = rgb_to_lab(target_rgb)
            target_shell = shell_mask(target_lab, target_coverage, synthetic=False)
        if int(source_shell.sum()) < 64 or int(target_shell.sum()) < 64:
            raise RuntimeError(
                f"Insufficient shell pixels for {label_path.stem}: "
                f"source={int(source_shell.sum())}, target={int(target_shell.sum())}")

        mapped_lab = robust_matte_transfer(
            source_lab, target_lab, source_shell, target_shell)
        chroma = np.linalg.norm(source_lab[..., 1:3], axis=2)
        transfer_region = (
            (alpha >= 0.08) & (source_lab[..., 0] >= 25.0) & (chroma <= 55.0)
        )
        if not reference_alignment_fallback:
            mapped_lab = bounded_spatial_relight(
                mapped_lab, source_shell, target_lab, target_shell,
                transfer_region, args.relight_strength)
        # A global real-shell ceiling is stable even when the real mask does not
        # cover identical geometry. The previous local polynomial ceiling could
        # extrapolate outside target support and create black/white patches.
        highlight_ceiling = float(np.percentile(
            target_lab[..., 0][target_shell], 99.0)) + max(0.0, args.highlight_allowance)
        highlight_excess = np.maximum(mapped_lab[..., 0] - highlight_ceiling, 0.0)
        mapped_lab[..., 0][transfer_region] -= float(np.clip(
            args.highlight_compression, 0.0, 1.0)) * highlight_excess[transfer_region]
        mapped_rgb = lab_to_rgb(mapped_lab)
        corrected_foreground = foreground.copy()
        corrected_foreground[transfer_region] = mapped_rgb[transfer_region]
        corrected_alpha = tighten_alpha_matte(alpha, args.alpha_low, args.alpha_high)
        corrected = raw.copy()
        blend = corrected_alpha[..., None].astype(np.float32)
        blended = np.clip(np.rint(
            raw.astype(np.float32) * (1.0 - blend) +
            corrected_foreground.astype(np.float32) * blend
        ), 0, 255).astype(np.uint8)
        corrected[transfer_region] = blended[transfer_region]

        corrected_lab = rgb_to_lab(corrected_foreground)
        corrected_shell = shell_mask(corrected_lab, alpha >= 0.72, synthetic=False)
        score = color_score(corrected_lab, corrected_shell, target_lab, target_shell)
        lighting = lighting_direction_similarity(
            corrected_lab, corrected_shell, target_lab, target_shell)
        raw_luminance = rgb_to_lab(raw)[..., 0]
        corrected_luminance = rgb_to_lab(corrected)[..., 0]
        edge = (corrected_alpha >= 0.02) & (corrected_alpha < 0.80)
        row = {
            "frame": label_path.stem,
            "reference": reference_stem,
            **pose,
            **score,
            "lighting_direction_similarity_percent": lighting,
            "background_reconstruction_mae": None,
            "reference_alignment_fallback": reference_alignment_fallback,
            "raw_bright_edge_pixels": int(np.sum(edge & (raw_luminance >= 80.0))),
            "corrected_bright_edge_pixels": int(np.sum(edge & (corrected_luminance >= 80.0))),
        }
        report_rows.append(row)

        Image.fromarray(corrected).save(args.output / "images" / f"{label_path.stem}.png")
        Image.fromarray(np.rint(corrected_alpha * 255.0).astype(np.uint8), mode="L").save(
            args.output / "masks" / f"{label_path.stem}.png")
        Image.fromarray(target_rgb).save(args.output / "references" / f"{label_path.stem}.png")
        shutil.copy2(label_path, args.output / "labels" / label_path.name)
        if frame_index in contact_indices:
            contacts.append({
                "frame": label_path.stem,
                "reference": reference_stem,
                "raw": raw,
                "corrected": corrected,
                "target": target_rgb,
            })
        completed = frame_index + 1
        if args.progress_every > 0 and (completed % args.progress_every == 0 or completed == len(label_paths)):
            elapsed = time.monotonic() - started_at
            rate = completed / max(elapsed, 1e-6)
            remaining = (len(label_paths) - completed) / max(rate, 1e-6)
            print(
                f"Processed {completed}/{len(label_paths)} frames "
                f"({rate:.2f} frames/s, ETA {remaining / 3600.0:.2f} h)",
                flush=True,
            )

    color = np.asarray([row["similarity_percent"] for row in report_rows], dtype=np.float64)
    lighting = np.asarray([
        row["lighting_direction_similarity_percent"] for row in report_rows], dtype=np.float64)
    report = {
        "schema": "synthetic_reference_bank_calibration@1",
        "source": str(args.synthetic.resolve()),
        "output": str(args.output.resolve()),
        "calibration_stems": list(CALIBRATION_STEMS),
        "frame_count": len(report_rows),
        "settings": {
            "relight_strength": args.relight_strength,
            "highlight_allowance": args.highlight_allowance,
            "highlight_compression": args.highlight_compression,
            "alpha_low": args.alpha_low,
            "alpha_high": args.alpha_high,
        },
        "median_color_similarity_percent": float(np.median(color)),
        "minimum_color_similarity_percent": float(np.min(color)),
        "median_lighting_direction_similarity_percent": float(np.median(lighting)),
        "minimum_lighting_direction_similarity_percent": float(np.min(lighting)),
        "all_frames_color_gate_95_percent": bool(np.min(color) >= 95.0),
        "all_frames_lighting_gate_95_percent": bool(np.min(lighting) >= 95.0),
        "per_frame": report_rows,
    }
    (args.output / "calibration_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8")
    shutil.copy2(args.synthetic / "generation_manifest.json", args.output / "source_generation_manifest.json")
    if contacts:
        make_contact_sheet(contacts, args.output / "calibration_contact_sheet.png", args.size)
    print(json.dumps({key: value for key, value in report.items() if key != "per_frame"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
