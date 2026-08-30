#!/usr/bin/env python3
"""Check replayed synthetic crops against their paired real source labels/images."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("synthetic", type=Path)
    parser.add_argument("real", type=Path)
    args = parser.parse_args()
    keypoint_errors: list[float] = []
    image_mae = {"direct": [], "flip_v": [], "flip_h": [], "flip_hv": []}
    pairs = 0
    for synthetic_label_path in sorted((args.synthetic / "labels").glob("*.json")):
        synthetic_label = json.loads(synthetic_label_path.read_text(encoding="utf-8"))
        source = synthetic_label.get("source", "")
        if not source.startswith("synthetic_empirical:"):
            continue
        stem = source.split(":", 1)[1]
        real_label = json.loads((args.real / "labels" / f"{stem}.json").read_text(encoding="utf-8"))
        crop = synthetic_label["crop_rect"]
        side_x = float(crop["width"])
        side_y = float(crop["height"])
        synthetic_points = {point["name"]: point for point in synthetic_label["keypoints"]}
        for point in real_label["keypoints"]:
            if point["name"] not in synthetic_points:
                continue
            actual = synthetic_points[point["name"]]
            # Off-crop labels are intentionally clamped to the image edge and
            # marked invisible. They are not a reprojection-alignment sample.
            if not bool(actual.get("visible", True)) or not bool(point.get("visible", True)):
                continue
            expected_x = (float(point["x"]) - crop["x"]) / side_x * 192.0
            expected_y = (float(point["y"]) - crop["y"]) / side_y * 192.0
            keypoint_errors.append(float(np.hypot(actual["x"] - expected_x, actual["y"] - expected_y)))

        synthetic_image = np.asarray(Image.open(args.synthetic / "images" / f"{synthetic_label_path.stem}.png").convert("RGB"), dtype=np.float32)
        real_name = real_label.get("image_file", f"{stem}.jpg")
        real_image = Image.open(args.real / "images" / real_name).convert("RGB")
        real_crop = real_image.crop((crop["x"], crop["y"], crop["x"] + crop["width"], crop["y"] + crop["height"]))
        reference = np.asarray(real_crop.resize((192, 192), Image.Resampling.BILINEAR), dtype=np.float32)
        variants = {
            "direct": reference,
            "flip_v": reference[::-1],
            "flip_h": reference[:, ::-1],
            "flip_hv": reference[::-1, ::-1],
        }
        for name, variant in variants.items():
            image_mae[name].append(float(np.mean(np.abs(synthetic_image - variant)) / 255.0))
        pairs += 1
    if not pairs:
        raise RuntimeError("No instrumented empirical pairs found")
    errors = np.asarray(keypoint_errors)
    print(json.dumps({
        "pairs": pairs,
        "keypoint_error_px": {
            "median": float(np.median(errors)),
            "p90": float(np.quantile(errors, 0.9)),
            "max": float(np.max(errors)),
        },
        "image_mae": {name: float(np.mean(values)) for name, values in image_mae.items()},
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
