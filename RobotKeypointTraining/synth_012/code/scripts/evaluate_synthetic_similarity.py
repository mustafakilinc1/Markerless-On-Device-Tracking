#!/usr/bin/env python3
"""Compare a synthetic forearm dataset with full-frame real captures.

Real images are cropped with each label's ``crop_rect`` and resized to the
detector input size. Synthetic images are measured as stored. The script emits
per-domain summaries, normalized distribution distances, and a compact contact
sheet for visual inspection.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg")
QUANTILES = np.linspace(0.05, 0.95, 19)


@dataclass
class Sample:
    name: str
    image: np.ndarray
    label: dict


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("synthetic", type=Path)
    parser.add_argument("real", type=Path)
    parser.add_argument("--samples", type=int, default=500)
    parser.add_argument("--seed", type=int, default=20260814)
    parser.add_argument("--size", type=int, default=192)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--contact-sheet", type=Path)
    return parser.parse_args()


def find_image(images_dir: Path, stem: str) -> Path | None:
    for extension in IMAGE_EXTENSIONS:
        candidate = images_dir / f"{stem}{extension}"
        if candidate.exists():
            return candidate
    return None


def select_labels(root: Path, count: int, seed: int) -> list[Path]:
    labels = sorted((root / "labels").glob("*.json"))
    if not labels:
        raise FileNotFoundError(f"No JSON labels in {root / 'labels'}")
    if count >= len(labels):
        return labels
    rng = np.random.default_rng(seed)
    indices = np.sort(rng.choice(len(labels), size=count, replace=False))
    return [labels[int(index)] for index in indices]


def load_samples(root: Path, count: int, seed: int, size: int, real: bool) -> list[Sample]:
    images_dir = root / "images"
    result: list[Sample] = []
    for label_path in select_labels(root, count, seed):
        with label_path.open("r", encoding="utf-8") as handle:
            label = json.load(handle)
        image_path = find_image(images_dir, label_path.stem)
        if image_path is None:
            image_name = label.get("image_file", "")
            image_path = images_dir / image_name if image_name else None
        if image_path is None or not image_path.exists():
            continue
        with Image.open(image_path) as source:
            image = source.convert("RGB")
            if real:
                crop = label.get("crop_rect") or {}
                x = int(crop.get("x", 0))
                y = int(crop.get("y", 0))
                width = int(crop.get("width", 0))
                height = int(crop.get("height", 0))
                if width <= 0 or height <= 0:
                    continue
                image = image.crop((x, y, x + width, y + height))
            image = image.resize((size, size), Image.Resampling.BILINEAR)
            array = np.asarray(image, dtype=np.uint8)
        result.append(Sample(label_path.stem, array, label))
    if not result:
        raise RuntimeError(f"No usable image/label pairs in {root}")
    return result


def laplacian_variance(rgb: np.ndarray) -> float:
    gray = np.asarray(
        Image.fromarray(rgb).resize((96, 96), Image.Resampling.BILINEAR),
        dtype=np.float32,
    )
    gray = (0.2126 * gray[..., 0] + 0.7152 * gray[..., 1] + 0.0722 * gray[..., 2]) / 255.0
    core = gray[1:-1, 1:-1]
    lap = (
        gray[:-2, 1:-1]
        + gray[2:, 1:-1]
        + gray[1:-1, :-2]
        + gray[1:-1, 2:]
        - 4.0 * core
    )
    return float(np.var(lap))


def image_metrics(rgb_u8: np.ndarray) -> dict[str, float]:
    rgb = rgb_u8.astype(np.float32) / 255.0
    luma = 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]
    high = np.max(rgb, axis=2)
    low = np.min(rgb, axis=2)
    saturation = np.divide(high - low, high, out=np.zeros_like(high), where=high > 1e-6)
    means = rgb.reshape(-1, 3).mean(axis=0)
    return {
        "red_mean": float(means[0]),
        "green_mean": float(means[1]),
        "blue_mean": float(means[2]),
        "luma_mean": float(luma.mean()),
        "luma_std": float(luma.std()),
        "saturation": float(np.median(saturation)),
        "dark_fraction": float(np.mean(luma < 0.05)),
        "clipped_fraction": float(np.mean((luma < 0.01) | (luma > 0.99))),
        "sharpness": laplacian_variance(rgb_u8),
    }


def transformed_keypoints(sample: Sample, real: bool, size: int) -> dict[str, tuple[float, float]]:
    label = sample.label
    crop = label.get("crop_rect") or {}
    crop_x = float(crop.get("x", 0)) if real else 0.0
    crop_y = float(crop.get("y", 0)) if real else 0.0
    crop_w = float(crop.get("width", 0)) if real else float(label.get("image_width", size))
    crop_h = float(crop.get("height", 0)) if real else float(label.get("image_height", size))
    if crop_w <= 0 or crop_h <= 0:
        return {}
    points: dict[str, tuple[float, float]] = {}
    for point in label.get("keypoints", []):
        name = str(point.get("name", ""))
        if "forearm_end" in name:
            name = "forearm_tip"
        x = (float(point["x"]) - crop_x) / crop_w
        y = (float(point["y"]) - crop_y) / crop_h
        points[name] = (x, y)
    return points


def geometry_metrics(sample: Sample, real: bool, size: int) -> dict[str, float]:
    points = transformed_keypoints(sample, real, size)
    tip = points.get("forearm_tip")
    hinge = points.get("elbow_hinge")
    if tip is None or hinge is None:
        return {}
    dx = tip[0] - hinge[0]
    dy = tip[1] - hinge[1]
    angle = math.atan2(dy, dx)
    return {
        "tip_x": tip[0],
        "tip_y": tip[1],
        "hinge_x": hinge[0],
        "hinge_y": hinge[1],
        "chain_length": math.hypot(dx, dy),
        "angle_sin2": math.sin(2.0 * angle),
        "angle_cos2": math.cos(2.0 * angle),
    }


def collect(samples: list[Sample], real: bool, size: int) -> dict[str, np.ndarray]:
    rows: list[dict[str, float]] = []
    for sample in samples:
        row = image_metrics(sample.image)
        row.update(geometry_metrics(sample, real, size))
        rows.append(row)
    keys = sorted(set.intersection(*(set(row) for row in rows)))
    return {key: np.asarray([row[key] for row in rows], dtype=np.float64) for key in keys}


def summarize(values: dict[str, np.ndarray]) -> dict[str, dict[str, float]]:
    return {
        key: {
            "mean": float(np.mean(array)),
            "p10": float(np.quantile(array, 0.10)),
            "median": float(np.median(array)),
            "p90": float(np.quantile(array, 0.90)),
        }
        for key, array in values.items()
    }


def distribution_distance(synthetic: np.ndarray, real: np.ndarray) -> float:
    real_q = np.quantile(real, QUANTILES)
    synthetic_q = np.quantile(synthetic, QUANTILES)
    scale = max(float(np.quantile(real, 0.90) - np.quantile(real, 0.10)), 1e-4)
    return float(np.mean(np.abs(synthetic_q - real_q)) / scale)


def compare(synthetic: dict[str, np.ndarray], real: dict[str, np.ndarray]) -> dict:
    groups = {
        "photometric": [
            "red_mean", "green_mean", "blue_mean", "luma_mean", "luma_std",
            "saturation", "dark_fraction", "clipped_fraction", "sharpness",
        ],
        "geometry": [
            "tip_x", "tip_y", "hinge_x", "hinge_y", "chain_length",
            "angle_sin2", "angle_cos2",
        ],
    }
    distances: dict[str, float] = {}
    group_scores: dict[str, float] = {}
    for group, metrics in groups.items():
        available = [metric for metric in metrics if metric in synthetic and metric in real]
        for metric in available:
            distances[metric] = distribution_distance(synthetic[metric], real[metric])
        group_distance = float(np.mean([distances[metric] for metric in available]))
        group_scores[group] = 100.0 * math.exp(-group_distance)
    overall = 0.55 * group_scores["geometry"] + 0.45 * group_scores["photometric"]
    return {
        "overall_similarity": overall,
        "group_similarity": group_scores,
        "normalized_distribution_distance": distances,
    }


def make_contact_sheet(synthetic: list[Sample], real: list[Sample], path: Path) -> None:
    columns = 8
    rows_each = 2
    tile = 192
    margin = 24
    canvas = Image.new("RGB", (columns * tile, rows_each * tile + 2 * margin), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((4, 4), "Synthetic", fill="black")
    draw.text((4, margin + tile + 4), "Real crops", fill="black")
    for domain_index, samples in enumerate((synthetic, real)):
        if not samples:
            continue
        indices = np.linspace(0, len(samples) - 1, columns, dtype=int)
        y = margin + domain_index * (tile + margin)
        for column, index in enumerate(indices):
            canvas.paste(Image.fromarray(samples[int(index)].image), (column * tile, y))
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path, quality=92)


def main() -> int:
    args = parse_args()
    if args.samples < 1:
        raise ValueError("--samples must be positive")
    synthetic_samples = load_samples(args.synthetic, args.samples, args.seed, args.size, False)
    real_samples = load_samples(args.real, args.samples, args.seed, args.size, True)
    synthetic_values = collect(synthetic_samples, False, args.size)
    real_values = collect(real_samples, True, args.size)
    report = {
        "schema": "synthetic-real-similarity@1",
        "synthetic": str(args.synthetic.resolve()),
        "real": str(args.real.resolve()),
        "sample_count": {
            "synthetic": len(synthetic_samples),
            "real": len(real_samples),
        },
        "comparison": compare(synthetic_values, real_values),
        "synthetic_summary": summarize(synthetic_values),
        "real_summary": summarize(real_values),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if args.contact_sheet:
        make_contact_sheet(synthetic_samples, real_samples, args.contact_sheet)
    print(json.dumps(report["comparison"], indent=2))
    print(f"Report: {args.output}")
    if args.contact_sheet:
        print(f"Contact sheet: {args.contact_sheet}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
