#!/usr/bin/env python3
"""Create a one-page distribution audit for a keypoint dataset.

The report is designed to expose the failure modes that aggregate validation
loss hides: center-biased keypoints, missing/truncated arms, narrow apparent arm
scale, mismatched brightness, and synthetic camera coverage.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import TypeVar

import numpy as np
from PIL import Image


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg"}
KEYPOINT_ORDER = ("forearm_tip", "forearm_mid", "elbow_hinge")
KEYPOINT_TITLES = {
    "forearm_tip": "Forearm tip position",
    "forearm_mid": "Forearm midpoint position",
    "elbow_hinge": "Elbow hinge position",
}
T = TypeVar("T")


@dataclass
class AuditData:
    name: str
    paired: int = 0
    image_count: int = 0
    label_count: int = 0
    malformed_labels: int = 0
    positions: dict[str, list[tuple[float, float]]] = field(
        default_factory=lambda: defaultdict(list)
    )
    tip_hinge_distances: list[float] = field(default_factory=list)
    visible_counts: list[int] = field(default_factory=list)
    bbox_radii: list[float] = field(default_factory=list)
    brightness_means: list[float] = field(default_factory=list)
    camera_azimuths: list[float] = field(default_factory=list)
    camera_elevations: list[float] = field(default_factory=list)
    camera_distances: list[float] = field(default_factory=list)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate keypoint, periphery, brightness, and camera-distribution reports."
    )
    parser.add_argument("datasets", nargs="+", type=Path, help="Dataset root(s)")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path.cwd(),
        help="Report directory (default: current directory)",
    )
    parser.add_argument(
        "--max-brightness-images",
        type=int,
        default=5000,
        help="Maximum evenly sampled images used for brightness (default: 5000)",
    )
    parser.add_argument(
        "--max-labels",
        type=int,
        default=0,
        help="Maximum evenly sampled paired labels; 0 audits all labels",
    )
    parser.add_argument(
        "--summary-only",
        action="store_true",
        help="Print metrics without rendering a Matplotlib report",
    )
    return parser.parse_args()


def find_dataset_root(path: Path) -> Path:
    path = path.expanduser().resolve()
    if (path / "images").is_dir() and (path / "labels").is_dir():
        return path
    candidates = [
        item.parent
        for item in path.rglob("images")
        if item.is_dir() and (item.parent / "labels").is_dir()
    ]
    if not candidates:
        raise FileNotFoundError(f"No sibling images/labels directories found below {path}")
    candidates.sort(
        key=lambda root: -sum(1 for item in (root / "images").iterdir() if item.is_file())
    )
    return candidates[0]


def image_map(images_dir: Path) -> dict[str, Path]:
    return {
        item.stem: item
        for item in images_dir.iterdir()
        if item.is_file() and item.suffix.lower() in IMAGE_EXTENSIONS
    }


def evenly_sample(items: list[T], maximum: int) -> list[T]:
    if maximum <= 0 or len(items) <= maximum:
        return items
    indices = np.linspace(0, len(items) - 1, maximum, dtype=np.int64)
    return [items[int(index)] for index in indices]


def _finite_number(value: object) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def read_label(label_path: Path, data: AuditData) -> None:
    try:
        with label_path.open("r", encoding="utf-8") as handle:
            label = json.load(handle)
        width = float(label.get("image_width", 0))
        height = float(label.get("image_height", 0))
        if width <= 0 or height <= 0:
            raise ValueError("invalid image dimensions")
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        data.malformed_labels += 1
        return

    visible_by_name: dict[str, tuple[float, float]] = {}
    visible_count = 0
    for keypoint in label.get("keypoints", []):
        if not keypoint.get("visible", True):
            continue
        x = _finite_number(keypoint.get("x"))
        y = _finite_number(keypoint.get("y"))
        if x is None or y is None:
            continue
        visible_count += 1
        name = str(keypoint.get("name", f"keypoint_{visible_count}"))
        normalized = (x / width, y / height)
        data.positions[name].append(normalized)
        visible_by_name[name] = (x, y)
    data.visible_counts.append(visible_count)

    tip = visible_by_name.get("forearm_tip")
    hinge = visible_by_name.get("elbow_hinge")
    if tip and hinge:
        data.tip_hinge_distances.append(math.dist(tip, hinge))

    if visible_by_name:
        points = np.asarray(list(visible_by_name.values()), dtype=np.float64)
        center_x = float((points[:, 0].min() + points[:, 0].max()) * 0.5)
        center_y = float((points[:, 1].min() + points[:, 1].max()) * 0.5)
        # Radius is normalized by half-frame dimensions: 1.0 reaches an edge
        # along an axis and values above 1.0 reach corners/outside-frame labels.
        radius = math.hypot(
            (center_x - width * 0.5) / (width * 0.5),
            (center_y - height * 0.5) / (height * 0.5),
        )
        data.bbox_radii.append(radius)

    camera = label.get("camera_position")
    if isinstance(camera, dict):
        x = _finite_number(camera.get("x"))
        y = _finite_number(camera.get("y"))
        z = _finite_number(camera.get("z"))
        if x is not None and y is not None and z is not None:
            distance = math.sqrt(x * x + y * y + z * z)
            if distance > 1e-8:
                data.camera_azimuths.append(math.degrees(math.atan2(x, z)))
                data.camera_elevations.append(
                    math.degrees(math.asin(max(-1.0, min(1.0, y / distance))))
                )
                data.camera_distances.append(distance)


def measure_brightness(image_paths: list[Path]) -> list[float]:
    means: list[float] = []
    for index, path in enumerate(image_paths, start=1):
        try:
            with Image.open(path) as image:
                rgb = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
            luminance = (
                0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]
            )
            means.append(float(luminance.mean()))
        except (OSError, ValueError):
            continue
        if index % 1000 == 0:
            print(f"  brightness {index}/{len(image_paths)}", flush=True)
    return means


def audit_dataset(root: Path, max_labels: int, max_brightness_images: int) -> AuditData:
    root = find_dataset_root(root)
    images = image_map(root / "images")
    labels = {
        item.stem: item
        for item in (root / "labels").iterdir()
        if item.is_file() and item.suffix.lower() == ".json"
    }
    stems = sorted(images.keys() & labels.keys())
    selected_stems = evenly_sample(stems, max_labels)
    data = AuditData(
        name=root.name,
        paired=len(stems),
        image_count=len(images),
        label_count=len(labels),
    )

    print(
        f"Auditing {root}: {len(stems):,} paired, "
        f"{len(images) - len(stems):,} orphan images, "
        f"{len(labels) - len(stems):,} orphan labels"
    )
    for index, stem in enumerate(selected_stems, start=1):
        read_label(labels[stem], data)
        if index % 10000 == 0:
            print(f"  labels {index}/{len(selected_stems)}", flush=True)

    brightness_stems = evenly_sample(stems, max_brightness_images)
    data.brightness_means = measure_brightness([images[stem] for stem in brightness_stems])
    return data


def _position_histogram(axis: object, positions: list[tuple[float, float]], title: str) -> None:
    if positions:
        values = np.asarray(positions)
        axis.hist2d(
            values[:, 0], values[:, 1], bins=32, range=((0, 1), (0, 1)),
            cmap="magma", cmin=1,
        )
    else:
        axis.text(0.5, 0.5, "no visible samples", ha="center", va="center")
    axis.set(title=title, xlabel="normalized x", ylabel="normalized y")
    axis.set(xlim=(0, 1), ylim=(1, 0), aspect="equal")
    axis.axvline(0.5, color="white", alpha=0.35, linewidth=0.8)
    axis.axhline(0.5, color="white", alpha=0.35, linewidth=0.8)


def _hist(axis: object, values: list[float], bins: object, title: str, xlabel: str) -> None:
    if values:
        axis.hist(values, bins=bins, color="#4477aa", alpha=0.85)
    else:
        axis.text(0.5, 0.5, "no samples", ha="center", va="center", transform=axis.transAxes)
    axis.set(title=title, xlabel=xlabel, ylabel="frames")
    axis.grid(alpha=0.2)


def create_report(data: AuditData, output_dir: Path) -> Path:
    try:
        import matplotlib.pyplot as plt
    except ImportError as error:
        raise RuntimeError(
            "Matplotlib is required to render the audit report. "
            "Install the project's requirements.txt first."
        ) from error

    figure, axes = plt.subplots(3, 3, figsize=(15, 13))
    for axis, name in zip(axes[0], KEYPOINT_ORDER):
        _position_histogram(axis, data.positions.get(name, []), KEYPOINT_TITLES[name])

    _hist(
        axes[1, 0], data.tip_hinge_distances, 50,
        "Visible tip-hinge span", "distance (pixels)",
    )
    visible_bins = np.arange(-0.5, max(data.visible_counts, default=3) + 1.5, 1)
    _hist(axes[1, 1], data.visible_counts, visible_bins, "Visible keypoints", "count")
    _hist(
        axes[1, 2], data.brightness_means, np.linspace(0, 1, 51),
        "Per-image sRGB luminance", "mean luminance",
    )

    if data.camera_azimuths:
        axes[2, 0].hist2d(
            data.camera_azimuths,
            data.camera_elevations,
            bins=(48, 32),
            range=((-180, 180), (-90, 90)),
            cmap="viridis",
            cmin=1,
        )
    else:
        axes[2, 0].text(0.5, 0.5, "no camera positions", ha="center", va="center")
    axes[2, 0].set(
        title="Camera viewpoint", xlabel="azimuth (deg)", ylabel="elevation (deg)",
        xlim=(-180, 180), ylim=(-90, 90),
    )
    _hist(axes[2, 1], data.camera_distances, 50, "Camera distance", "distance (scene units)")

    center = sum(radius < 0.3 for radius in data.bbox_radii)
    middle = sum(0.3 <= radius < 0.7 for radius in data.bbox_radii)
    edge = sum(radius >= 0.7 for radius in data.bbox_radii)
    denominator = max(1, len(data.bbox_radii))
    fewer_than_three = sum(count < 3 for count in data.visible_counts)
    summary = (
        f"paired: {data.paired:,}\n"
        f"images / labels: {data.image_count:,} / {data.label_count:,}\n"
        f"orphan images: {data.image_count - data.paired:,}\n"
        f"orphan labels: {data.label_count - data.paired:,}\n"
        f"malformed sampled labels: {data.malformed_labels:,}\n\n"
        f"bbox center band (<0.3): {center / denominator:.1%}\n"
        f"bbox mid band (0.3-0.7): {middle / denominator:.1%}\n"
        f"bbox edge band (>=0.7): {edge / denominator:.1%}\n"
        f"frames with <3 visible: {fewer_than_three / max(1, len(data.visible_counts)):.1%}\n\n"
        f"brightness images: {len(data.brightness_means):,}"
    )
    axes[2, 2].axis("off")
    axes[2, 2].text(
        0.03, 0.97, summary, va="top", family="monospace", fontsize=11,
        bbox={"boxstyle": "round", "facecolor": "#eeeeee", "alpha": 0.8},
    )

    figure.suptitle(f"Dataset audit: {data.name}", fontsize=18)
    figure.tight_layout(rect=(0, 0, 1, 0.97))
    output = output_dir / f"{data.name}_dataset_audit.png"
    figure.savefig(output, dpi=150)
    plt.close(figure)
    return output


def print_summary(data: AuditData, output: Path | None) -> None:
    denominator = max(1, len(data.bbox_radii))
    edge = sum(radius >= 0.7 for radius in data.bbox_radii) / denominator
    truncated = sum(count < 3 for count in data.visible_counts) / max(1, len(data.visible_counts))
    if output is not None:
        print(f"Report: {output}")
    print(
        f"  paired={data.paired:,} orphan_labels={data.label_count - data.paired:,} "
        f"edge_band={edge:.1%} fewer_than_3_visible={truncated:.1%}"
    )


def main() -> int:
    args = parse_args()
    if args.max_brightness_images < 1:
        raise ValueError("--max-brightness-images must be at least 1")
    if args.max_labels < 0:
        raise ValueError("--max-labels cannot be negative")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for dataset in args.datasets:
        data = audit_dataset(dataset, args.max_labels, args.max_brightness_images)
        output = None if args.summary_only else create_report(data, args.output_dir)
        print_summary(data, output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
