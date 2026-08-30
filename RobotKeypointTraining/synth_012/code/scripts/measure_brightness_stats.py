#!/usr/bin/env python3
"""Measure and compare photometric statistics for robot-arm datasets.

The input may be a dataset directory or a .tar/.tgz archive.  A dataset root may
be nested; the script finds an ``images`` directory and its sibling ``labels``
directory automatically.  Luminance is measured in normalized sRGB space (the
stored pixel values, not linear-light values), which matches the inputs seen by
the training pipeline.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import tarfile
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg"}
PERCENTILES = (1, 5, 25, 50, 75, 95, 99)


@dataclass
class DatasetResult:
    name: str
    rows: list[dict[str, float | int | str]]
    luminance_sample: np.ndarray
    skipped_arm_regions: int


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Measure sRGB luminance/color statistics and compare capture sets."
    )
    parser.add_argument("source", type=Path, help="Dataset directory or .tar/.tgz archive")
    parser.add_argument(
        "--compare", type=Path, metavar="OTHER", help="Optional second dataset or archive"
    )
    parser.add_argument(
        "--arm-region",
        action="store_true",
        help="Measure the visible-keypoint bounding box with 25%% padding",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path.cwd(),
        help="Directory for CSV and histogram outputs (default: current directory)",
    )
    parser.add_argument(
        "--max-ks-pixels",
        type=int,
        default=1_000_000,
        help="Maximum deterministic luminance samples per dataset for KS comparison",
    )
    return parser.parse_args()


def _safe_extract(archive: Path, destination: Path) -> None:
    destination = destination.resolve()
    with tarfile.open(archive, "r:*") as handle:
        for member in handle.getmembers():
            target = (destination / member.name).resolve()
            if destination != target and destination not in target.parents:
                raise ValueError(f"Unsafe archive path: {member.name}")
            if member.issym() or member.islnk():
                raise ValueError(f"Archive links are not supported: {member.name}")
        handle.extractall(destination)


def _find_images_dir(root: Path) -> Path:
    candidates: list[tuple[int, Path]] = []
    for directory in [root, *root.rglob("images")]:
        if not directory.is_dir():
            continue
        count = sum(
            1
            for item in directory.iterdir()
            if item.is_file() and item.suffix.lower() in IMAGE_EXTENSIONS
        )
        if count:
            candidates.append((count, directory))
    if not candidates:
        raise FileNotFoundError(f"No populated images directory found below {root}")
    candidates.sort(key=lambda item: (-item[0], len(item[1].parts)))
    return candidates[0][1]


def _dataset_name(source: Path) -> str:
    name = source.name
    for suffix in (".tar.gz", ".tgz", ".tar"):
        if name.lower().endswith(suffix):
            return name[: -len(suffix)]
    return source.stem if source.is_file() else source.name


def _visible_arm_crop(
    image: np.ndarray, label_path: Path
) -> tuple[np.ndarray, bool]:
    if not label_path.exists():
        return image, False
    try:
        with label_path.open("r", encoding="utf-8") as handle:
            metadata = json.load(handle)
        points = [
            (float(kp["x"]), float(kp["y"]))
            for kp in metadata.get("keypoints", [])
            if kp.get("visible", True)
            and math.isfinite(float(kp["x"]))
            and math.isfinite(float(kp["y"]))
        ]
    except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError):
        return image, False
    if not points:
        return image, False

    xs, ys = zip(*points)
    width = max(max(xs) - min(xs), 1.0)
    height = max(max(ys) - min(ys), 1.0)
    pad_x, pad_y = width * 0.25, height * 0.25
    image_h, image_w = image.shape[:2]
    x0 = max(0, int(math.floor(min(xs) - pad_x)))
    y0 = max(0, int(math.floor(min(ys) - pad_y)))
    x1 = min(image_w, int(math.ceil(max(xs) + pad_x)) + 1)
    y1 = min(image_h, int(math.ceil(max(ys) + pad_y)) + 1)
    if x1 <= x0 or y1 <= y0:
        return image, False
    return image[y0:y1, x0:x1], True


def _image_stats(image: np.ndarray, filename: str) -> tuple[dict[str, float | int | str], np.ndarray]:
    rgb = image.astype(np.float32) / 255.0
    luminance = (
        0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]
    )
    channel_mean = rgb.reshape(-1, 3).mean(axis=0)
    epsilon = 1e-8
    low_clipped = np.any(image <= 1, axis=2)
    high_clipped = np.any(image >= 254, axis=2)
    quantiles = np.percentile(luminance, PERCENTILES)
    row: dict[str, float | int | str] = {
        "image": filename,
        "width": int(image.shape[1]),
        "height": int(image.shape[0]),
        "pixels": int(luminance.size),
        "luminance_mean": float(luminance.mean()),
        "luminance_std": float(luminance.std()),
        "red_mean": float(channel_mean[0]),
        "green_mean": float(channel_mean[1]),
        "blue_mean": float(channel_mean[2]),
        "red_green_ratio": float(channel_mean[0] / max(channel_mean[1], epsilon)),
        "blue_green_ratio": float(channel_mean[2] / max(channel_mean[1], epsilon)),
        "clipped_fraction": float(np.mean(low_clipped | high_clipped)),
        "low_clipped_fraction": float(np.mean(low_clipped)),
        "high_clipped_fraction": float(np.mean(high_clipped)),
    }
    for percentile, value in zip(PERCENTILES, quantiles):
        row[f"luminance_p{percentile}"] = float(value)
    return row, luminance.ravel()


def _sample_luminance(values: np.ndarray, quota: int) -> np.ndarray:
    if quota <= 0 or values.size <= quota:
        return values
    indices = np.linspace(0, values.size - 1, quota, dtype=np.int64)
    return values[indices]


def measure_dataset(
    source: Path,
    arm_region: bool,
    max_ks_pixels: int,
    temporary_root: Path,
) -> DatasetResult:
    source = source.expanduser().resolve()
    if not source.exists():
        raise FileNotFoundError(source)

    if source.is_file():
        extracted = temporary_root / _dataset_name(source)
        extracted.mkdir(parents=True, exist_ok=True)
        _safe_extract(source, extracted)
        root = extracted
    else:
        root = source

    images_dir = _find_images_dir(root)
    labels_dir = images_dir.parent / "labels"
    images = sorted(
        item
        for item in images_dir.iterdir()
        if item.is_file() and item.suffix.lower() in IMAGE_EXTENSIONS
    )
    quota = max(1, max_ks_pixels // len(images)) if max_ks_pixels > 0 else 0
    rows: list[dict[str, float | int | str]] = []
    samples: list[np.ndarray] = []
    skipped_arm_regions = 0

    for index, image_path in enumerate(images, start=1):
        with Image.open(image_path) as pil_image:
            image = np.asarray(pil_image.convert("RGB"))
        if arm_region:
            image, cropped = _visible_arm_crop(image, labels_dir / f"{image_path.stem}.json")
            if not cropped:
                skipped_arm_regions += 1
                continue
        row, luminance = _image_stats(image, image_path.name)
        rows.append(row)
        samples.append(_sample_luminance(luminance, quota))
        if index % 250 == 0:
            print(f"  measured {index}/{len(images)} images", flush=True)

    if not rows:
        detail = " with usable visible-keypoint labels" if arm_region else ""
        raise RuntimeError(f"No images could be measured{detail} in {images_dir}")
    sample = np.concatenate(samples) if samples else np.empty(0, dtype=np.float32)
    return DatasetResult(_dataset_name(source), rows, sample, skipped_arm_regions)


def write_csv(result: DatasetResult, output_dir: Path, arm_region: bool) -> Path:
    suffix = "_arm_region" if arm_region else ""
    output = output_dir / f"{result.name}_brightness_stats{suffix}.csv"
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(result.rows[0].keys()))
        writer.writeheader()
        writer.writerows(result.rows)
    return output


def _summary(result: DatasetResult) -> dict[str, float]:
    numeric_keys = [
        key
        for key, value in result.rows[0].items()
        if key not in {"image", "width", "height", "pixels"} and isinstance(value, (int, float))
    ]
    return {
        key: float(np.mean([float(row[key]) for row in result.rows]))
        for key in numeric_keys
    }


def _print_summary(results: Iterable[DatasetResult]) -> None:
    results = list(results)
    summaries = [_summary(result) for result in results]
    columns = [result.name for result in results]
    metrics = [
        "luminance_mean", "luminance_std", "luminance_p1", "luminance_p5",
        "luminance_p25", "luminance_p50", "luminance_p75", "luminance_p95",
        "luminance_p99", "red_mean", "green_mean", "blue_mean",
        "red_green_ratio", "blue_green_ratio", "clipped_fraction",
    ]
    width = max(22, *(len(name) + 2 for name in columns))
    print("\nPer-image mean statistics")
    print(f"{'metric':<24}" + "".join(f"{name:>{width}}" for name in columns))
    print("-" * (24 + width * len(columns)))
    for metric in metrics:
        print(f"{metric:<24}" + "".join(f"{summary[metric]:>{width}.5f}" for summary in summaries))
    print(f"{'images':<24}" + "".join(f"{len(result.rows):>{width}d}" for result in results))


def _ks_statistic(first: np.ndarray, second: np.ndarray) -> float:
    first = np.sort(first.astype(np.float64, copy=False))
    second = np.sort(second.astype(np.float64, copy=False))
    values = np.concatenate((first, second))
    cdf_first = np.searchsorted(first, values, side="right") / first.size
    cdf_second = np.searchsorted(second, values, side="right") / second.size
    return float(np.max(np.abs(cdf_first - cdf_second)))


def write_histogram(first: DatasetResult, second: DatasetResult, output_dir: Path) -> Path:
    import matplotlib.pyplot as plt

    output = output_dir / f"{first.name}_vs_{second.name}_luminance_histogram.png"
    bins = np.linspace(0.0, 1.0, 101)
    fig, axis = plt.subplots(figsize=(9, 5.5))
    axis.hist(first.luminance_sample, bins=bins, density=True, alpha=0.55, label=first.name)
    axis.hist(second.luminance_sample, bins=bins, density=True, alpha=0.55, label=second.name)
    axis.set(title="sRGB luminance distributions", xlabel="sRGB luminance", ylabel="density")
    axis.set_xlim(0.0, 1.0)
    axis.grid(alpha=0.2)
    axis.legend()
    fig.tight_layout()
    fig.savefig(output, dpi=160)
    plt.close(fig)
    return output


def main() -> int:
    args = parse_args()
    if args.max_ks_pixels < 1:
        raise ValueError("--max-ks-pixels must be at least 1")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="brightness_stats_") as temp_directory:
        temporary_root = Path(temp_directory)
        first = measure_dataset(
            args.source, args.arm_region, args.max_ks_pixels, temporary_root
        )
        results = [first]
        if args.compare:
            results.append(
                measure_dataset(
                    args.compare, args.arm_region, args.max_ks_pixels, temporary_root
                )
            )

        csv_paths = [write_csv(result, args.output_dir, args.arm_region) for result in results]
        _print_summary(results)
        for result, csv_path in zip(results, csv_paths):
            print(f"CSV: {csv_path}")
            if result.skipped_arm_regions:
                print(
                    f"  skipped {result.skipped_arm_regions} images without a usable visible-keypoint region"
                )

        if len(results) == 2:
            ks = _ks_statistic(results[0].luminance_sample, results[1].luminance_sample)
            histogram = write_histogram(results[0], results[1], args.output_dir)
            print(
                f"KS statistic (deterministic samples: {len(results[0].luminance_sample):,} vs "
                f"{len(results[1].luminance_sample):,}): {ks:.6f}"
            )
            print(f"Histogram: {histogram}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
