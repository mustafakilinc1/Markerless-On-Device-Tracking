#!/usr/bin/env python3
"""Apply small metric-balancing adjustments outside a protected Unity alpha mask."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

from calibrate_synthetic_photometrics import (
    LUMA,
    find_image,
    hsv_unit_rgb,
    rgb_to_hue_saturation_luma,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--offset-r", type=float, default=0.0)
    parser.add_argument("--offset-g", type=float, default=0.0)
    parser.add_argument("--offset-b", type=float, default=0.0)
    parser.add_argument("--contrast", type=float, default=1.0)
    parser.add_argument("--saturation", type=float, default=1.0)
    parser.add_argument("--hue-shift", type=float, default=0.0)
    parser.add_argument("--unsharp-radius", type=float, default=0.0)
    parser.add_argument("--unsharp-percent", type=int, default=0)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(f"Refusing non-empty output: {args.output}")
    for folder in ("images", "labels", "masks"):
        (args.output / folder).mkdir(parents=True, exist_ok=True)

    labels = sorted((args.source / "labels").glob("*.json"))
    offsets = np.asarray([args.offset_r, args.offset_g, args.offset_b], dtype=np.float32)
    for label_path in labels:
        label = json.loads(label_path.read_text(encoding="utf-8"))
        image_path = find_image(args.source / "images", label_path.stem)
        mask_path = find_image(args.source / "masks", label_path.stem)
        if image_path is None or mask_path is None:
            raise FileNotFoundError(label_path.stem)
        with Image.open(image_path) as image:
            rgb_u8 = np.asarray(image.convert("RGB"), dtype=np.uint8)
        with Image.open(mask_path) as image:
            alpha = np.asarray(image.convert("L"), dtype=np.float32) / 255.0
        protection = np.clip(alpha / 0.65, 0.0, 1.0)[..., None]
        original = rgb_u8.astype(np.float32) / 255.0
        original_luma = original @ LUMA
        # Keep sensor-floor/highlight pixels fixed so threshold fractions remain
        # exactly those produced by the validated global tone transfer.
        stable = ((original_luma >= 0.15) & (original_luma <= 0.85))[..., None]
        background = (1.0 - protection) * stable
        adjusted = original.copy()

        anchor = adjusted.reshape(-1, 3).mean(axis=0).reshape(1, 1, 3)
        contrasted = anchor + args.contrast * (adjusted - anchor)
        adjusted += background * (contrasted - adjusted)
        adjusted += background * offsets.reshape(1, 1, 3)
        luma = (adjusted @ LUMA)[..., None]
        saturated = luma + args.saturation * (adjusted - luma)
        adjusted += background * (saturated - adjusted)
        if args.hue_shift != 0.0:
            hue, saturation, _ = rgb_to_hue_saturation_luma(
                np.clip(np.rint(adjusted * 255.0), 0, 255).astype(np.uint8))
            value = adjusted.max(axis=2)
            hue_shifted = hsv_unit_rgb((hue + args.hue_shift) % 1.0, saturation) * value[..., None]
            adjusted += background * (hue_shifted - adjusted)
        adjusted = np.clip(adjusted, 0.0, 1.0)

        adjusted_u8 = np.clip(np.rint(adjusted * 255.0), 0, 255).astype(np.uint8)
        if args.unsharp_radius > 0.0 and args.unsharp_percent > 0:
            sharpened = np.asarray(
                Image.fromarray(adjusted_u8).filter(ImageFilter.UnsharpMask(
                    radius=args.unsharp_radius,
                    percent=args.unsharp_percent,
                    threshold=1,
                )),
                dtype=np.float32,
            ) / 255.0
            adjusted = adjusted * protection + sharpened * background
            adjusted_u8 = np.clip(np.rint(adjusted * 255.0), 0, 255).astype(np.uint8)

        Image.fromarray(adjusted_u8).save(args.output / "images" / f"{label_path.stem}.png")
        shutil.copy2(label_path, args.output / "labels" / label_path.name)
        shutil.copy2(mask_path, args.output / "masks" / f"{label_path.stem}.png")

    source_manifest = args.source / "generation_manifest.json"
    manifest = json.loads(source_manifest.read_text(encoding="utf-8")) if source_manifest.exists() else {}
    manifest["background_metric_tuning"] = {
        "source_dataset": str(args.source.resolve()),
        "foreground_protected": True,
        "offset_rgb": offsets.tolist(),
        "contrast": args.contrast,
        "saturation": args.saturation,
        "hue_shift": args.hue_shift,
        "unsharp_radius": args.unsharp_radius,
        "unsharp_percent": args.unsharp_percent,
    }
    (args.output / "generation_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Tuned {len(labels)} images -> {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
