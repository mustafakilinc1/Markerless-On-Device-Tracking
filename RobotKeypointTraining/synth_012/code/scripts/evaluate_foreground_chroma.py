#!/usr/bin/env python3
"""Measure paired synthetic/real neutral-forearm white-balance error."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from calibrate_synthetic_photometrics import (
    forearm_capsule,
    load_real_crop,
    rgb_to_hue_saturation_luma,
    rgb_to_lab,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("synthetic", type=Path)
    parser.add_argument("real", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--contact-sheet", type=Path)
    parser.add_argument("--size", type=int, default=192)
    return parser.parse_args()


def make_contact_sheet(pairs: list[tuple[np.ndarray, np.ndarray]], path: Path) -> None:
    columns = min(8, len(pairs))
    tile = pairs[0][0].shape[0]
    margin = 24
    canvas = Image.new("RGB", (columns * tile, 2 * tile + 2 * margin), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((4, 4), "Synthetic, paired", fill="black")
    draw.text((4, margin + tile + 4), "Real source crop", fill="black")
    indices = np.linspace(0, len(pairs) - 1, columns, dtype=int)
    for column, index in enumerate(indices):
        synthetic, real = pairs[int(index)]
        canvas.paste(Image.fromarray(synthetic), (column * tile, margin))
        canvas.paste(Image.fromarray(real), (column * tile, 2 * margin + tile))
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path, quality=92)


def main() -> int:
    args = parse_args()
    deltas: list[tuple[float, float]] = []
    pairs: list[tuple[np.ndarray, np.ndarray]] = []
    for synthetic_label_path in sorted((args.synthetic / "labels").glob("*.json")):
        label = json.loads(synthetic_label_path.read_text(encoding="utf-8"))
        source = str(label.get("source", ""))
        if not source.startswith("synthetic_empirical:"):
            continue
        real_stem = source.split(":", 1)[1]
        real_label_path = args.real / "labels" / f"{real_stem}.json"
        if not real_label_path.exists():
            continue
        image_name = str(label.get("image_file", f"{synthetic_label_path.stem}.png"))
        with Image.open(args.synthetic / "images" / image_name) as image:
            synthetic = np.asarray(image.convert("RGB").resize(
                (args.size, args.size), Image.Resampling.BILINEAR), dtype=np.uint8)
        real = load_real_crop(
            args.real,
            real_label_path,
            args.size,
            label.get("crop_rect") or None,
        )
        core, _ = forearm_capsule(label, args.size)
        _, synthetic_saturation, synthetic_luma = rgb_to_hue_saturation_luma(synthetic)
        _, real_saturation, real_luma = rgb_to_hue_saturation_luma(real)
        neutral = (
            core
            & (synthetic_saturation < 0.35) & (real_saturation < 0.35)
            & (synthetic_luma > 0.12) & (synthetic_luma < 0.95)
            & (real_luma > 0.12) & (real_luma < 0.95)
        )
        if int(neutral.sum()) < 32:
            continue
        synthetic_lab = rgb_to_lab(synthetic)
        real_lab = rgb_to_lab(real)
        delta_a = float(np.median(synthetic_lab[..., 1][neutral]) - np.median(real_lab[..., 1][neutral]))
        delta_b = float(np.median(synthetic_lab[..., 2][neutral]) - np.median(real_lab[..., 2][neutral]))
        deltas.append((delta_a, delta_b))
        pairs.append((synthetic, real))

    if not deltas:
        raise RuntimeError("No paired neutral forearm regions found")
    values = np.asarray(deltas, dtype=np.float64)
    chroma_error = np.linalg.norm(values, axis=1)
    report = {
        "schema": "paired-foreground-chroma@1",
        "synthetic": str(args.synthetic.resolve()),
        "real": str(args.real.resolve()),
        "pair_count": len(deltas),
        "delta_a": {
            "median": float(np.median(values[:, 0])),
            "p10": float(np.quantile(values[:, 0], 0.10)),
            "p90": float(np.quantile(values[:, 0], 0.90)),
        },
        "delta_b": {
            "median": float(np.median(values[:, 1])),
            "median_absolute": float(np.median(np.abs(values[:, 1]))),
            "p10": float(np.quantile(values[:, 1], 0.10)),
            "p90": float(np.quantile(values[:, 1], 0.90)),
            "warm_fraction_over_2": float(np.mean(values[:, 1] > 2.0)),
        },
        "chroma_delta_e": {
            "median": float(np.median(chroma_error)),
            "p90": float(np.quantile(chroma_error, 0.90)),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if args.contact_sheet:
        make_contact_sheet(pairs, args.contact_sheet)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
