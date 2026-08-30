#!/usr/bin/env python3
"""Build a compact pose-search index from v2 real-capture labels."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("real_root", type=Path)
    parser.add_argument("output", type=Path)
    return parser.parse_args()


def quaternion_inverse_rotate(quaternion: np.ndarray, vector: np.ndarray) -> np.ndarray:
    xyz = -quaternion[:3]
    w = quaternion[3]
    twice_cross = 2.0 * np.cross(xyz, vector)
    return vector + w * twice_cross + np.cross(xyz, twice_cross)


def main() -> int:
    args = parse_args()
    rows: list[dict] = []
    for label_path in sorted((args.real_root / "labels").glob("*.json")):
        label = json.loads(label_path.read_text(encoding="utf-8"))
        if int(label.get("schema_version", 0)) < 2 or not label.get("base_pose"):
            continue
        camera = np.asarray([
            label["camera_position"][axis] for axis in ("x", "y", "z")
        ], dtype=np.float64)
        base = np.asarray([
            label["base_pose"]["position"][axis] for axis in ("x", "y", "z")
        ], dtype=np.float64)
        base_rotation = np.asarray([
            label["base_pose"]["rotation"][axis] for axis in ("x", "y", "z", "w")
        ], dtype=np.float64)
        relative = quaternion_inverse_rotate(base_rotation, camera - base)
        distance = float(np.linalg.norm(relative))
        if distance <= 1e-6:
            continue
        rows.append({
            "stem": label_path.stem,
            "view": relative / distance,
            "distance": distance,
            "hinge": float(label["hinge_angle_degrees"]),
            "camera_position": camera,
            "camera_rotation": np.asarray([
                label["camera_rotation"][axis] for axis in ("x", "y", "z", "w")
            ], dtype=np.float64),
        })

    if not rows:
        raise RuntimeError("No valid v2 real labels were found")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    stems = np.asarray([row["stem"] for row in rows])
    views = np.stack([row["view"] for row in rows]).astype(np.float32)
    distances = np.asarray([row["distance"] for row in rows], dtype=np.float32)
    hinges = np.asarray([row["hinge"] for row in rows], dtype=np.float32)
    camera_positions = np.stack([row["camera_position"] for row in rows]).astype(np.float32)
    camera_rotations = np.stack([row["camera_rotation"] for row in rows]).astype(np.float32)
    np.savez_compressed(
        args.output,
        stems=stems,
        view_directions=views,
        distances_m=distances,
        hinge_degrees=hinges,
        camera_positions=camera_positions,
        camera_rotations_xyzw=camera_rotations,
    )
    summary = {
        "schema": "real_pose_reference_index@1",
        "real_root": str(args.real_root.resolve()),
        "index": str(args.output.resolve()),
        "reference_count": len(rows),
        "distance_m": {
            "minimum": float(np.min(distances)),
            "p05": float(np.percentile(distances, 5)),
            "median": float(np.median(distances)),
            "p95": float(np.percentile(distances, 95)),
            "maximum": float(np.max(distances)),
        },
        "hinge_degrees": {
            "minimum": float(np.min(hinges)),
            "p05": float(np.percentile(hinges, 5)),
            "median": float(np.median(hinges)),
            "p95": float(np.percentile(hinges, 95)),
            "maximum": float(np.max(hinges)),
        },
    }
    args.output.with_suffix(".json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
