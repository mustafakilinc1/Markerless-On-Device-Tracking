#!/usr/bin/env python3
"""Evaluate synthetic robot color against paired real crops using Unity alpha masks."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from calibrate_synthetic_photometrics import (
    IMAGE_EXTENSIONS,
    find_image,
    load_foreground_mask,
    load_real_crop,
    real_forearm_shell,
    rgb_to_lab,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("synthetic", type=Path)
    parser.add_argument("real", type=Path)
    parser.add_argument("--size", type=int, default=192)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--contact-count", type=int, default=12)
    return parser.parse_args()


def load_rgb(path: Path, size: int) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(
            image.convert("RGB").resize((size, size), Image.Resampling.BILINEAR),
            dtype=np.uint8,
        )


def shell_pixels(lab: np.ndarray, alpha: np.ndarray, target: bool) -> np.ndarray:
    chroma = np.linalg.norm(lab[..., 1:3], axis=2)
    return (
        (alpha >= 0.65)
        & (lab[..., 0] >= (30.0 if target else 25.0))
        & (lab[..., 0] <= 96.0)
        & (chroma <= (22.0 if target else 45.0))
    )


def axis_quantiles(lab: np.ndarray, mask: np.ndarray, channel: int) -> np.ndarray:
    return np.percentile(lab[..., channel][mask], (10, 25, 50, 75, 90)).astype(np.float32)


def mask_outline(alpha: np.ndarray) -> np.ndarray:
    binary = alpha >= 0.5
    interior = binary.copy()
    interior[1:-1, 1:-1] &= (
        binary[:-2, 1:-1] & binary[2:, 1:-1]
        & binary[1:-1, :-2] & binary[1:-1, 2:]
    )
    return binary & ~interior


def make_contact_sheet(rows: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, str]], output: Path) -> None:
    if not rows:
        return
    size = rows[0][0].shape[0]
    tile_width = size
    label_height = 18
    canvas = Image.new("RGB", (tile_width * len(rows), size * 4 + label_height), "white")
    draw = ImageDraw.Draw(canvas)
    for index, (synthetic, real, alpha, target_mask, label) in enumerate(rows):
        outline = mask_outline(alpha)
        target_outline = mask_outline(target_mask.astype(np.float32))
        synthetic_marked = synthetic.copy()
        real_marked = real.copy()
        synthetic_marked[outline] = (0, 255, 255)
        real_marked[target_outline] = (0, 255, 255)
        mask_weight = alpha[..., None]
        target_weight = target_mask[..., None].astype(np.float32)
        synthetic_isolated = np.rint(synthetic * mask_weight).astype(np.uint8)
        real_isolated = np.rint(real * target_weight).astype(np.uint8)
        x = index * tile_width
        canvas.paste(Image.fromarray(synthetic_marked), (x, label_height))
        canvas.paste(Image.fromarray(real_marked), (x, label_height + size))
        canvas.paste(Image.fromarray(synthetic_isolated), (x, label_height + size * 2))
        canvas.paste(Image.fromarray(real_isolated), (x, label_height + size * 3))
        draw.text((x + 2, 2), label[:22], fill="black")
    output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output)


def main() -> int:
    args = parse_args()
    labels = sorted((args.synthetic / "labels").glob("*.json"))
    per_frame: list[dict[str, float | str]] = []
    contacts: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, str]] = []

    for label_path in labels:
        label = json.loads(label_path.read_text(encoding="utf-8"))
        paired_source = str(label.get("source", ""))
        if not paired_source.startswith("synthetic_empirical:"):
            continue
        paired_stem = paired_source.split(":", 1)[1]
        paired_label = args.real / "labels" / f"{paired_stem}.json"
        if not paired_label.exists():
            continue
        image_path = args.synthetic / "images" / str(label.get("image_file", ""))
        if not image_path.is_file():
            image_path = find_image(args.synthetic / "images", label_path.stem)
        if image_path is None:
            continue
        alpha = load_foreground_mask(args.synthetic, label, label_path.stem, args.size)
        if alpha is None:
            continue

        synthetic = load_rgb(image_path, args.size)
        real = load_real_crop(
            args.real, paired_label, args.size, label.get("crop_rect") or None)
        synthetic_lab = rgb_to_lab(synthetic)
        real_lab = rgb_to_lab(real)
        synthetic_shell = shell_pixels(synthetic_lab, alpha, target=False)
        real_shell = real_forearm_shell(real_lab, label)
        if int(synthetic_shell.sum()) < 64 or int(real_shell.sum()) < 64:
            continue

        synthetic_quantiles = np.stack([
            axis_quantiles(synthetic_lab, synthetic_shell, channel) for channel in range(3)
        ], axis=1)
        real_quantiles = np.stack([
            axis_quantiles(real_lab, real_shell, channel) for channel in range(3)
        ], axis=1)
        quantile_delta_e = float(np.mean(np.linalg.norm(
            synthetic_quantiles - real_quantiles, axis=1)))
        median_delta_e = float(np.linalg.norm(
            synthetic_quantiles[2] - real_quantiles[2]))
        robust_delta_e = 0.5 * (quantile_delta_e + median_delta_e)
        chroma_quantile_delta = float(np.mean(np.linalg.norm(
            synthetic_quantiles[:, 1:3] - real_quantiles[:, 1:3], axis=1)))
        chroma_median_delta = float(np.linalg.norm(
            synthetic_quantiles[2, 1:3] - real_quantiles[2, 1:3]))
        robust_chroma_delta = 0.5 * (chroma_quantile_delta + chroma_median_delta)
        per_frame.append({
            "frame": label_path.stem,
            "synthetic_shell_pixels": float(synthetic_shell.sum()),
            "real_shell_pixels": float(real_shell.sum()),
            "synthetic_median_L": float(synthetic_quantiles[2, 0]),
            "synthetic_median_a": float(synthetic_quantiles[2, 1]),
            "synthetic_median_b": float(synthetic_quantiles[2, 2]),
            "real_median_L": float(real_quantiles[2, 0]),
            "real_median_a": float(real_quantiles[2, 1]),
            "real_median_b": float(real_quantiles[2, 2]),
            "median_delta_e": median_delta_e,
            "quantile_delta_e": quantile_delta_e,
            "robust_delta_e": robust_delta_e,
            "robust_chroma_delta_e": robust_chroma_delta,
        })
        if len(contacts) < args.contact_count:
            contacts.append((synthetic, real, alpha, real_shell, label_path.stem))

    if not per_frame:
        raise RuntimeError("No paired frames with usable foreground masks")

    robust_values = np.asarray([float(row["robust_delta_e"]) for row in per_frame])
    median_robust_delta_e = float(np.median(robust_values))
    chroma_values = np.asarray([float(row["robust_chroma_delta_e"]) for row in per_frame])
    median_robust_chroma_delta_e = float(np.median(chroma_values))
    # Strict perceptual score: 95% requires approximately <= 1 Delta-E.
    similarity = 100.0 * math.exp(-median_robust_delta_e / 20.0)
    report = {
        "schema": "masked_foreground_color_similarity@1",
        "synthetic": str(args.synthetic.resolve()),
        "real": str(args.real.resolve()),
        "paired_frame_count": len(per_frame),
        "foreground_color_similarity_percent": similarity,
        "foreground_chroma_similarity_percent": 100.0 * math.exp(
            -median_robust_chroma_delta_e / 20.0),
        "median_robust_delta_e": median_robust_delta_e,
        "median_robust_chroma_delta_e": median_robust_chroma_delta_e,
        "p90_robust_delta_e": float(np.percentile(robust_values, 90.0)),
        "gate_95_percent": similarity >= 95.0,
        "chroma_gate_95_percent": (100.0 * math.exp(
            -median_robust_chroma_delta_e / 20.0)) >= 95.0,
        "per_frame": per_frame,
    }
    output = args.output or (args.synthetic / "masked_foreground_color_report.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    make_contact_sheet(contacts, output.with_name(output.stem + "_contact_sheet.png"))
    print(json.dumps({key: value for key, value in report.items() if key != "per_frame"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
