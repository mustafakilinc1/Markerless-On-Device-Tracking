#!/usr/bin/env python3
"""Match isolated synthetic arm colors to manually masked real reference frames."""

from __future__ import annotations

import argparse
import json
import math
import shutil
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from calibrate_synthetic_photometrics import lab_to_rgb, load_foreground_mask, rgb_to_lab


QUANTILES = np.linspace(0.0, 100.0, 201, dtype=np.float32)
SCORE_QUANTILES = (10, 25, 50, 75, 90)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("synthetic", type=Path)
    parser.add_argument("real", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--size", type=int, default=192)
    parser.add_argument("--mode", choices=("pooled", "per-frame"), default="pooled")
    parser.add_argument("--spatial-relight-strength", type=float, default=0.0)
    parser.add_argument("--highlight-control-stems", default="")
    parser.add_argument("--highlight-field-allowance", type=float, default=10.0)
    parser.add_argument("--highlight-compression", type=float, default=0.85)
    parser.add_argument("--alpha-matte-stems", default="")
    parser.add_argument("--alpha-matte-low", type=float, default=0.08)
    parser.add_argument("--alpha-matte-high", type=float, default=0.65)
    return parser.parse_args()


def load_rgb(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"), dtype=np.uint8)


def crop_masked_real(path: Path, crop: dict[str, int], size: int) -> np.ndarray:
    with Image.open(path) as image:
        image = image.convert("RGB")
        x = int(crop["x"])
        width = int(crop["width"])
        height = int(crop["height"])
        # crop_rect is stored in image (top-left) coordinates even though the
        # recorded keypoint y values use the capture's vertically mirrored axis.
        y = int(crop["y"])
        return np.asarray(
            image.crop((x, y, x + width, y + height)).resize(
                (size, size), Image.Resampling.LANCZOS),
            dtype=np.uint8,
        )


def keep_material_components(mask: np.ndarray) -> np.ndarray:
    """Remove tiny brush/edge remnants while retaining disconnected robot pieces."""
    height, width = mask.shape
    seen = np.zeros_like(mask, dtype=bool)
    components: list[list[int]] = []
    for y in range(height):
        for x in range(width):
            if not mask[y, x] or seen[y, x]:
                continue
            stack = [(y, x)]
            seen[y, x] = True
            component: list[int] = []
            while stack:
                cy, cx = stack.pop()
                component.append(cy * width + cx)
                for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
                    if 0 <= ny < height and 0 <= nx < width and mask[ny, nx] and not seen[ny, nx]:
                        seen[ny, nx] = True
                        stack.append((ny, nx))
            components.append(component)
    if not components:
        return mask
    largest = max(len(component) for component in components)
    minimum = max(12, int(round(largest * 0.006)))
    cleaned = np.zeros_like(mask, dtype=bool)
    flat = cleaned.ravel()
    for component in components:
        if len(component) >= minimum:
            flat[np.asarray(component, dtype=np.int32)] = True
    return cleaned


def real_foreground_mask(rgb: np.ndarray) -> np.ndarray:
    distance_from_white = np.max(255 - rgb.astype(np.int16), axis=2)
    return keep_material_components(distance_from_white >= 12)


def recover_foreground(composite: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    a = np.clip(alpha[..., None].astype(np.float32), 1.0 / 255.0, 1.0)
    recovered = (composite.astype(np.float32) - 255.0 * (1.0 - a)) / a
    return np.clip(np.rint(recovered), 0, 255).astype(np.uint8)


def shell_mask(lab: np.ndarray, coverage: np.ndarray, synthetic: bool) -> np.ndarray:
    chroma = np.linalg.norm(lab[..., 1:3], axis=2)
    return (
        coverage
        & (lab[..., 0] >= 27.0)
        & (lab[..., 0] <= 97.0)
        & (chroma <= (50.0 if synthetic else 32.0))
    )


def transfer_knots(source_pixels: np.ndarray, target_pixels: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    return [
        (
            np.percentile(source_pixels[:, channel], QUANTILES).astype(np.float32),
            np.percentile(target_pixels[:, channel], QUANTILES).astype(np.float32),
        )
        for channel in range(3)
    ]


def apply_transfer(lab: np.ndarray, knots: list[tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
    mapped = lab.copy()
    for channel, (source_knots, target_knots) in enumerate(knots):
        unique_source, unique_indices = np.unique(source_knots, return_index=True)
        unique_target = target_knots[unique_indices]
        mapped[..., channel] = np.interp(
            lab[..., channel], unique_source, unique_target,
            left=float(unique_target[0]), right=float(unique_target[-1]),
        )
    return mapped


def spatial_features(shape: tuple[int, int]) -> np.ndarray:
    height, width = shape
    yy, xx = np.indices((height, width), dtype=np.float32)
    x = (xx / max(width - 1, 1)) * 2.0 - 1.0
    y = (yy / max(height - 1, 1)) * 2.0 - 1.0
    return np.stack((np.ones_like(x), x, y, x * x, x * y, y * y), axis=-1)


def fit_luminance_field(luminance: np.ndarray, mask: np.ndarray,
                        features: np.ndarray) -> np.ndarray:
    design = features[mask]
    values = luminance[mask]
    keep = np.ones(values.shape[0], dtype=bool)
    coefficients = np.linalg.lstsq(design, values, rcond=None)[0]
    for _ in range(3):
        residual = values - design @ coefficients
        median = float(np.median(residual[keep]))
        mad = float(np.median(np.abs(residual[keep] - median))) + 1e-4
        keep = np.abs(residual - median) <= 2.8 * 1.4826 * mad
        if int(keep.sum()) < 64:
            break
        coefficients = np.linalg.lstsq(design[keep], values[keep], rcond=None)[0]
    return coefficients.astype(np.float32)


def spatially_relight(mapped_lab: np.ndarray, source_shell: np.ndarray,
                      real_lab: np.ndarray, target_shell: np.ndarray,
                      transfer_region: np.ndarray, strength: float) -> np.ndarray:
    if strength <= 0.0:
        return mapped_lab
    features = spatial_features(mapped_lab.shape[:2])
    source_coefficients = fit_luminance_field(mapped_lab[..., 0], source_shell, features)
    target_coefficients = fit_luminance_field(real_lab[..., 0], target_shell, features)
    source_field = np.tensordot(features, source_coefficients, axes=([2], [0]))
    target_field = np.tensordot(features, target_coefficients, axes=([2], [0]))

    relit = mapped_lab.copy()
    field_delta = np.clip(target_field - source_field, -22.0, 22.0)
    relit[..., 0][transfer_region] += strength * field_delta[transfer_region]

    # Restore the target luminance distribution after moving highlights spatially.
    source_knots = np.percentile(relit[..., 0][source_shell], QUANTILES).astype(np.float32)
    target_knots = np.percentile(real_lab[..., 0][target_shell], QUANTILES).astype(np.float32)
    unique_source, unique_indices = np.unique(source_knots, return_index=True)
    remapped_luminance = np.interp(
        relit[..., 0], unique_source, target_knots[unique_indices],
        left=float(target_knots[unique_indices][0]),
        right=float(target_knots[unique_indices][-1]),
    )
    relit[..., 0][transfer_region] = remapped_luminance[transfer_region]
    return relit


def compress_excess_shell_highlights(mapped_lab: np.ndarray, real_lab: np.ndarray,
                                     target_shell: np.ndarray, transfer_region: np.ndarray,
                                     allowance: float, compression: float) -> np.ndarray:
    """Suppress baked splat rims above the real shell's local matte-lighting field."""
    features = spatial_features(mapped_lab.shape[:2])
    target_coefficients = fit_luminance_field(real_lab[..., 0], target_shell, features)
    target_field = np.tensordot(features, target_coefficients, axes=([2], [0]))
    ceiling = target_field + max(0.0, allowance)
    excess = np.maximum(mapped_lab[..., 0] - ceiling, 0.0)
    result = mapped_lab.copy()
    amount = float(np.clip(compression, 0.0, 1.0))
    result[..., 0][transfer_region] -= amount * excess[transfer_region]
    return result


def lighting_direction_similarity(source_lab: np.ndarray, source_mask: np.ndarray,
                                  target_lab: np.ndarray, target_mask: np.ndarray) -> float:
    features = spatial_features(source_lab.shape[:2])
    source_coefficients = fit_luminance_field(source_lab[..., 0], source_mask, features)
    target_coefficients = fit_luminance_field(target_lab[..., 0], target_mask, features)
    yy, xx = np.nonzero(source_mask | target_mask)
    x = (float(np.mean(xx)) / max(source_lab.shape[1] - 1, 1)) * 2.0 - 1.0
    y = (float(np.mean(yy)) / max(source_lab.shape[0] - 1, 1)) * 2.0 - 1.0

    def gradient(coefficients: np.ndarray) -> np.ndarray:
        return np.asarray([
            coefficients[1] + 2.0 * coefficients[3] * x + coefficients[4] * y,
            coefficients[2] + coefficients[4] * x + 2.0 * coefficients[5] * y,
        ], dtype=np.float32)

    source_gradient = gradient(source_coefficients)
    target_gradient = gradient(target_coefficients)
    denominator = float(np.linalg.norm(source_gradient) * np.linalg.norm(target_gradient))
    if denominator < 1e-5:
        return 100.0
    cosine = float(np.clip(np.dot(source_gradient, target_gradient) / denominator, -1.0, 1.0))
    return 50.0 * (cosine + 1.0)


def composite_white(foreground: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    a = np.clip(alpha[..., None], 0.0, 1.0).astype(np.float32)
    return np.clip(np.rint(foreground.astype(np.float32) * a + 255.0 * (1.0 - a)), 0, 255).astype(np.uint8)


def tighten_alpha_matte(alpha: np.ndarray, low: float, high: float) -> np.ndarray:
    low = float(np.clip(low, 0.0, 0.99))
    high = float(np.clip(high, low + 0.01, 1.0))
    normalized = np.clip((alpha - low) / (high - low), 0.0, 1.0)
    return normalized * normalized * (3.0 - 2.0 * normalized)


def axis_quantiles(lab: np.ndarray, mask: np.ndarray) -> np.ndarray:
    return np.stack([
        np.percentile(lab[..., channel][mask], SCORE_QUANTILES)
        for channel in range(3)
    ], axis=1).astype(np.float32)


def color_score(synthetic_lab: np.ndarray, synthetic_mask: np.ndarray,
                real_lab: np.ndarray, real_mask: np.ndarray) -> dict[str, float]:
    source = axis_quantiles(synthetic_lab, synthetic_mask)
    target = axis_quantiles(real_lab, real_mask)
    quantile_delta = float(np.mean(np.linalg.norm(source - target, axis=1)))
    median_delta = float(np.linalg.norm(source[2] - target[2]))
    robust_delta = 0.5 * (quantile_delta + median_delta)
    return {
        "robust_delta_e": robust_delta,
        "similarity_percent": 100.0 * math.exp(-robust_delta / 20.0),
        "synthetic_median_L": float(source[2, 0]),
        "synthetic_median_a": float(source[2, 1]),
        "synthetic_median_b": float(source[2, 2]),
        "real_median_L": float(target[2, 0]),
        "real_median_a": float(target[2, 1]),
        "real_median_b": float(target[2, 2]),
    }


def keypoint_error(synthetic_label: dict, real_label: dict) -> list[float]:
    crop = synthetic_label["crop_rect"]
    scale_x = synthetic_label["image_width"] / float(crop["width"])
    scale_y = synthetic_label["image_height"] / float(crop["height"])
    real_by_name = {item["name"]: item for item in real_label["keypoints"]}
    errors: list[float] = []
    for point in synthetic_label["keypoints"]:
        real_point = real_by_name.get(point["name"])
        if real_point is None:
            continue
        expected_x = (float(real_point["x"]) - crop["x"]) * scale_x
        full_height = float(real_label["image_height"])
        expected_y = (
            full_height - 1.0 - float(real_point["y"]) - float(crop["y"])
        ) * scale_y
        errors.append(math.hypot(float(point["x"]) - expected_x, float(point["y"]) - expected_y))
    return errors


def make_contact_sheet(pairs: list[dict], output: Path, size: int) -> None:
    label_height = 24
    canvas = Image.new("RGB", (size * len(pairs), label_height + size * 3), "white")
    draw = ImageDraw.Draw(canvas)
    for index, pair in enumerate(pairs):
        x = index * size
        canvas.paste(Image.fromarray(pair["raw"]), (x, label_height))
        canvas.paste(Image.fromarray(pair["matched"]), (x, label_height + size))
        canvas.paste(Image.fromarray(pair["real"]), (x, label_height + size * 2))
        draw.text((x + 3, 3), pair["stem"], fill="black")
    output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output)


def main() -> int:
    args = parse_args()
    highlight_control_stems = {
        stem.strip() for stem in args.highlight_control_stems.replace(";", ",").split(",")
        if stem.strip()
    }
    alpha_matte_stems = {
        stem.strip() for stem in args.alpha_matte_stems.replace(";", ",").split(",")
        if stem.strip()
    }
    label_paths = sorted((args.synthetic / "labels").glob("*.json"))
    pairs: list[dict] = []
    all_source: list[np.ndarray] = []
    all_target: list[np.ndarray] = []

    for label_path in label_paths:
        label = json.loads(label_path.read_text(encoding="utf-8"))
        source = str(label.get("source", ""))
        if not source.startswith("synthetic_empirical:"):
            continue
        real_stem = source.split(":", 1)[1]
        real_masked_path = args.real / "masked" / f"{real_stem}.png"
        real_label_path = args.real / "labels" / f"{real_stem}.json"
        if not real_masked_path.is_file() or not real_label_path.is_file():
            raise FileNotFoundError(f"Missing masked frame or label for {real_stem}")

        synthetic_path = args.synthetic / "images" / str(label["image_file"])
        synthetic_rgb = load_rgb(synthetic_path)
        alpha = load_foreground_mask(args.synthetic, label, label_path.stem, args.size)
        if alpha is None:
            raise RuntimeError(f"Missing alpha mask for {label_path.stem}")
        recovered_rgb = recover_foreground(synthetic_rgb, alpha)
        source_lab = rgb_to_lab(recovered_rgb)
        source_shell = shell_mask(source_lab, alpha >= 0.72, synthetic=True)

        real_rgb = crop_masked_real(real_masked_path, label["crop_rect"], args.size)
        real_coverage = real_foreground_mask(real_rgb)
        real_lab = rgb_to_lab(real_rgb)
        target_shell = shell_mask(real_lab, real_coverage, synthetic=False)
        if int(source_shell.sum()) < 64 or int(target_shell.sum()) < 64:
            raise RuntimeError(f"Insufficient shell pixels for {real_stem}")
        all_source.append(source_lab[source_shell])
        all_target.append(real_lab[target_shell])
        pairs.append({
            "frame": label_path.stem,
            "stem": real_stem,
            "label": label,
            "real_label": json.loads(real_label_path.read_text(encoding="utf-8")),
            "synthetic_rgb": synthetic_rgb,
            "recovered_rgb": recovered_rgb,
            "alpha": alpha,
            "source_lab": source_lab,
            "source_shell": source_shell,
            "real_rgb": real_rgb,
            "real_lab": real_lab,
            "target_shell": target_shell,
        })

    if len(pairs) != 5:
        raise RuntimeError(f"Expected exactly five paired references, found {len(pairs)}")

    pooled_knots = transfer_knots(np.concatenate(all_source), np.concatenate(all_target))
    (args.output / "images").mkdir(parents=True, exist_ok=False)
    (args.output / "labels").mkdir()
    (args.output / "masks").mkdir()
    (args.output / "references").mkdir()
    per_frame: list[dict] = []
    all_keypoint_errors: list[float] = []
    contacts: list[dict] = []

    for pair in pairs:
        knots = pooled_knots if args.mode == "pooled" else transfer_knots(
            pair["source_lab"][pair["source_shell"]],
            pair["real_lab"][pair["target_shell"]],
        )
        mapped_lab = apply_transfer(pair["source_lab"], knots)
        # Preserve dark mechanical detail; color-transfer the neutral robot shell.
        chroma = np.linalg.norm(pair["source_lab"][..., 1:3], axis=2)
        transfer_region = (pair["source_lab"][..., 0] >= 25.0) & (chroma <= 55.0)
        mapped_lab = spatially_relight(
            mapped_lab, pair["source_shell"], pair["real_lab"],
            pair["target_shell"], transfer_region, args.spatial_relight_strength)
        highlight_controlled = pair["stem"] in highlight_control_stems
        if highlight_controlled:
            mapped_lab = compress_excess_shell_highlights(
                mapped_lab, pair["real_lab"], pair["target_shell"], transfer_region,
                args.highlight_field_allowance, args.highlight_compression)
        mapped_rgb = lab_to_rgb(mapped_lab)
        foreground = pair["recovered_rgb"].copy()
        foreground[transfer_region] = mapped_rgb[transfer_region]
        alpha_matte_controlled = pair["stem"] in alpha_matte_stems
        output_alpha = pair["alpha"]
        if alpha_matte_controlled:
            output_alpha = tighten_alpha_matte(
                pair["alpha"], args.alpha_matte_low, args.alpha_matte_high)
        matched = composite_white(foreground, output_alpha)
        matched_lab = rgb_to_lab(foreground)
        # Keep the color gate tied to the same exact Unity foreground support;
        # alpha tightening is evaluated separately as a compositing-edge change.
        matched_shell = shell_mask(matched_lab, pair["alpha"] >= 0.72, synthetic=False)
        composite_luminance = rgb_to_lab(matched)[..., 0]
        bright_fringe_pixels = int(np.sum(
            (output_alpha >= 0.02) & (output_alpha < 0.80) & (composite_luminance >= 80.0)))
        score = color_score(matched_lab, matched_shell, pair["real_lab"], pair["target_shell"])
        errors = keypoint_error(pair["label"], pair["real_label"])
        all_keypoint_errors.extend(errors)
        row = {
            "frame": pair["frame"],
            "real_stem": pair["stem"],
            "highlight_controlled": highlight_controlled,
            "alpha_matte_controlled": alpha_matte_controlled,
            "bright_fringe_pixels": bright_fringe_pixels,
            **score,
            "lighting_direction_similarity_percent": lighting_direction_similarity(
                matched_lab, matched_shell, pair["real_lab"], pair["target_shell"]),
            "median_keypoint_error_px": float(np.median(errors)) if errors else None,
        }
        per_frame.append(row)

        Image.fromarray(matched).save(args.output / "images" / f"{pair['frame']}.png")
        Image.fromarray(pair["real_rgb"]).save(args.output / "references" / f"{pair['stem']}.png")
        shutil.copy2(args.synthetic / "labels" / f"{pair['frame']}.json",
                     args.output / "labels" / f"{pair['frame']}.json")
        if alpha_matte_controlled:
            Image.fromarray(np.rint(output_alpha * 255.0).astype(np.uint8), mode="L").save(
                args.output / "masks" / f"{pair['frame']}.png")
        else:
            shutil.copy2(args.synthetic / "masks" / f"{pair['frame']}.png",
                         args.output / "masks" / f"{pair['frame']}.png")
        contacts.append({
            "stem": pair["stem"],
            "raw": pair["synthetic_rgb"],
            "matched": matched,
            "real": pair["real_rgb"],
        })

    similarities = np.asarray([row["similarity_percent"] for row in per_frame], dtype=np.float32)
    robust_delta = np.asarray([row["robust_delta_e"] for row in per_frame], dtype=np.float32)
    lighting_similarities = np.asarray([
        row["lighting_direction_similarity_percent"] for row in per_frame
    ], dtype=np.float32)
    report = {
        "schema": "manual_mask_color_match@1",
        "method": f"lab_quantile_{args.mode}",
        "spatial_relight_strength": args.spatial_relight_strength,
        "highlight_control_stems": sorted(highlight_control_stems),
        "highlight_field_allowance": args.highlight_field_allowance,
        "highlight_compression": args.highlight_compression,
        "alpha_matte_stems": sorted(alpha_matte_stems),
        "alpha_matte_low": args.alpha_matte_low,
        "alpha_matte_high": args.alpha_matte_high,
        "source": str(args.synthetic.resolve()),
        "manual_real_masks": str((args.real / "masked").resolve()),
        "output": str(args.output.resolve()),
        "frame_count": len(pairs),
        "median_color_similarity_percent": float(np.median(similarities)),
        "minimum_color_similarity_percent": float(np.min(similarities)),
        "median_robust_delta_e": float(np.median(robust_delta)),
        "median_lighting_direction_similarity_percent": float(np.median(lighting_similarities)),
        "minimum_lighting_direction_similarity_percent": float(np.min(lighting_similarities)),
        "median_keypoint_error_px": float(np.median(all_keypoint_errors)),
        "gate_95_percent": bool(np.median(similarities) >= 95.0),
        "all_frames_gate_95_percent": bool(np.min(similarities) >= 95.0),
        "per_frame": per_frame,
    }
    (args.output / "manual_mask_color_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8")
    make_contact_sheet(contacts, args.output / "manual_mask_contact_sheet.png", args.size)
    print(json.dumps({key: value for key, value in report.items() if key != "per_frame"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
