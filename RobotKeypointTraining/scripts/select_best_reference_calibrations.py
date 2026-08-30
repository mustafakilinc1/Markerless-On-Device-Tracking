#!/usr/bin/env python3
"""Select the best color/lighting-gated reference result for each test frame."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("raw", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("candidates", nargs="+", type=Path)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.output.exists():
        raise FileExistsError(f"Output must not exist: {args.output}")
    reports = []
    for root in args.candidates:
        report = json.loads((root / "calibration_report.json").read_text(encoding="utf-8"))
        reports.append((root, {row["frame"]: row for row in report["per_frame"]}))
    frames = sorted(set.intersection(*(set(rows) for _, rows in reports)))
    for directory in ("images", "labels", "masks", "references"):
        (args.output / directory).mkdir(parents=True, exist_ok=(directory != "images"))

    selected = []
    contacts = []
    tile = 192
    for frame in frames:
        root, rows = max(
            reports,
            key=lambda item: min(
                float(item[1][frame]["similarity_percent"]),
                float(item[1][frame]["lighting_direction_similarity_percent"]),
            ),
        )
        row = dict(rows[frame])
        row["combined_gate_percent"] = min(
            float(row["similarity_percent"]),
            float(row["lighting_direction_similarity_percent"]),
        )
        selected.append(row)
        for directory, extension in (("images", ".png"), ("labels", ".json"),
                                     ("masks", ".png"), ("references", ".png")):
            shutil.copy2(root / directory / f"{frame}{extension}",
                         args.output / directory / f"{frame}{extension}")
        contacts.append((
            frame,
            row["reference"],
            np.asarray(Image.open(args.raw / "images" / f"{frame}.png").convert("RGB")),
            np.asarray(Image.open(root / "images" / f"{frame}.png").convert("RGB")),
            np.asarray(Image.open(root / "references" / f"{frame}.png").convert("RGB")),
        ))

    color = np.asarray([row["similarity_percent"] for row in selected], dtype=np.float64)
    lighting = np.asarray([
        row["lighting_direction_similarity_percent"] for row in selected], dtype=np.float64)
    combined = np.minimum(color, lighting)
    report = {
        "schema": "best_reference_calibration_selection@1",
        "frame_count": len(selected),
        "median_color_similarity_percent": float(np.median(color)),
        "minimum_color_similarity_percent": float(np.min(color)),
        "median_lighting_direction_similarity_percent": float(np.median(lighting)),
        "minimum_lighting_direction_similarity_percent": float(np.min(lighting)),
        "minimum_combined_gate_percent": float(np.min(combined)),
        "all_frames_color_gate_95_percent": bool(np.min(color) >= 95.0),
        "all_frames_lighting_gate_95_percent": bool(np.min(lighting) >= 95.0),
        "per_frame": selected,
    }
    (args.output / "calibration_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8")

    label_height = 26
    canvas = Image.new("RGB", (len(contacts) * tile, label_height + tile * 3), "white")
    draw = ImageDraw.Draw(canvas)
    for column, (frame, reference, raw, corrected, target) in enumerate(contacts):
        x = column * tile
        draw.text((x + 2, 3), f"{frame}->{reference[-5:]}", fill="black")
        canvas.paste(Image.fromarray(raw), (x, label_height))
        canvas.paste(Image.fromarray(corrected), (x, label_height + tile))
        canvas.paste(Image.fromarray(target), (x, label_height + tile * 2))
    canvas.save(args.output / "calibration_contact_sheet.png")
    print(json.dumps({key: value for key, value in report.items() if key != "per_frame"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
