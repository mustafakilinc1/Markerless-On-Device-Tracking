#!/usr/bin/env python3
"""Comprehensive photometric evaluation comparing synthetic datasets to real reference captures."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

import numpy as np
from PIL import Image

from calibrate_synthetic_photometrics import (
    LUMA,
    find_image,
    load_foreground_mask,
    load_real_crop,
    real_forearm_shell,
    rgb_to_hue_saturation_luma,
    rgb_to_lab,
)


QUANTILES = np.linspace(0.05, 0.95, 19)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", type=Path, default=Path("datasets/synthetic/synthetic-v004-wide-raw"))
    parser.add_argument("--calibrated", type=Path, default=Path("datasets/synthetic/synthetic-v004-wide-calibrated"))
    parser.add_argument("--real", type=Path, default=Path("datasets/real/v003"))
    parser.add_argument("--samples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=20260826)
    parser.add_argument("--size", type=int, default=192)
    parser.add_argument("--output", type=Path, default=Path("analysis/photometric_evaluation_report.json"))
    return parser.parse_args()


def load_rgb(path: Path, size: int) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(
            image.convert("RGB").resize((size, size), Image.Resampling.BILINEAR),
            dtype=np.uint8,
        )


def compute_frame_photometrics(rgb_u8: np.ndarray) -> dict[str, float]:
    rgb = rgb_u8.astype(np.float32) / 255.0
    luma = rgb @ LUMA
    high = np.max(rgb, axis=2)
    low = np.min(rgb, axis=2)
    delta = high - low
    saturation = np.divide(delta, high, out=np.zeros_like(high), where=high > 1e-6)
    means = rgb.reshape(-1, 3).mean(axis=0)

    # Sharpness (Laplacian variance)
    gray = np.asarray(
        Image.fromarray(rgb_u8).resize((96, 96), Image.Resampling.BILINEAR),
        dtype=np.float32,
    )
    gray = (gray @ LUMA) / 255.0
    core = gray[1:-1, 1:-1]
    lap = gray[:-2, 1:-1] + gray[2:, 1:-1] + gray[1:-1, :-2] + gray[1:-1, 2:] - 4.0 * core
    sharpness = float(np.var(lap))

    return {
        "r_mean": float(means[0]),
        "g_mean": float(means[1]),
        "b_mean": float(means[2]),
        "luma_mean": float(luma.mean()),
        "luma_std": float(luma.std()),
        "saturation_median": float(np.median(saturation)),
        "saturation_mean": float(np.mean(saturation)),
        "dark_fraction": float(np.mean(luma < 0.05)),
        "clipped_fraction": float(np.mean((luma < 0.01) | (luma > 0.99))),
        "sharpness": sharpness,
    }


def compute_distribution_distance(syn_values: np.ndarray, real_values: np.ndarray) -> float:
    syn_q = np.quantile(syn_values, QUANTILES)
    real_q = np.quantile(real_values, QUANTILES)
    scale = max(float(np.quantile(real_values, 0.90) - np.quantile(real_values, 0.10)), 1e-4)
    return float(np.mean(np.abs(syn_q - real_q)) / scale)


def shell_pixels(lab: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    chroma = np.linalg.norm(lab[..., 1:3], axis=2)
    return (
        (alpha >= 0.65)
        & (lab[..., 0] >= 25.0)
        & (lab[..., 0] <= 96.0)
        & (chroma <= 45.0)
    )


def main() -> int:
    args = parse_args()
    rng = np.random.default_rng(args.seed)

    # 1. Sample real captures
    real_label_paths = sorted((args.real / "labels").glob("*.json"))
    real_sample_count = min(args.samples, len(real_label_paths))
    chosen_real_indices = rng.choice(len(real_label_paths), size=real_sample_count, replace=False)
    chosen_real_labels = [real_label_paths[int(i)] for i in chosen_real_indices]

    real_frames: list[np.ndarray] = []
    real_stats: list[dict[str, float]] = []
    for p in chosen_real_labels:
        crop = load_real_crop(args.real, p, args.size)
        real_frames.append(crop)
        real_stats.append(compute_frame_photometrics(crop))

    # Convert real stats to arrays
    metric_keys = list(real_stats[0].keys())
    real_arrays = {k: np.asarray([s[k] for s in real_stats], dtype=np.float64) for k in metric_keys}

    # 2. Sample synthetic frames (paired selection across raw and calibrated)
    syn_label_paths = sorted((args.calibrated / "labels").glob("*.json"))
    syn_sample_count = min(args.samples, len(syn_label_paths))
    chosen_syn_indices = rng.choice(len(syn_label_paths), size=syn_sample_count, replace=False)
    chosen_syn_labels = [syn_label_paths[int(i)] for i in chosen_syn_indices]

    datasets_to_eval = [
        ("raw", args.raw),
        ("calibrated", args.calibrated),
    ]

    results = {
        "sample_count": {
            "real": len(real_frames),
            "synthetic": syn_sample_count,
        },
        "real_summary": {
            k: {
                "mean": float(np.mean(real_arrays[k])),
                "std": float(np.std(real_arrays[k])),
                "p10": float(np.percentile(real_arrays[k], 10)),
                "median": float(np.median(real_arrays[k])),
                "p90": float(np.percentile(real_arrays[k], 90)),
            }
            for k in metric_keys
        },
        "evaluations": {},
    }

    for name, path in datasets_to_eval:
        frame_stats: list[dict[str, float]] = []
        foreground_shell_diffs: list[dict[str, float]] = []

        for p in chosen_syn_labels:
            label = json.loads(p.read_text(encoding="utf-8"))
            img_path = path / "images" / f"{p.stem}.png"
            if not img_path.exists():
                fallback = find_image(path / "images", p.stem)
                if fallback is None:
                    continue
                img_path = fallback
            rgb = load_rgb(img_path, args.size)
            frame_stats.append(compute_frame_photometrics(rgb))

            # Foreground shell evaluation if paired
            paired_source = str(label.get("source", ""))
            if paired_source.startswith("synthetic_empirical:"):
                paired_stem = paired_source.split(":", 1)[1]
                paired_label_path = args.real / "labels" / f"{paired_stem}.json"
                if paired_label_path.exists():
                    alpha = load_foreground_mask(path, label, p.stem, args.size)
                    if alpha is not None:
                        real_target = load_real_crop(
                            args.real,
                            paired_label_path,
                            args.size,
                            label.get("crop_rect") or None,
                        )
                        syn_lab = rgb_to_lab(rgb)
                        real_lab = rgb_to_lab(real_target)
                        syn_shell = shell_pixels(syn_lab, alpha)
                        real_shell = real_forearm_shell(real_lab, label)
                        if int(syn_shell.sum()) >= 64 and int(real_shell.sum()) >= 64:
                            syn_l_med = float(np.median(syn_lab[..., 0][syn_shell]))
                            syn_a_med = float(np.median(syn_lab[..., 1][syn_shell]))
                            syn_b_med = float(np.median(syn_lab[..., 2][syn_shell]))
                            real_l_med = float(np.median(real_lab[..., 0][real_shell]))
                            real_a_med = float(np.median(real_lab[..., 1][real_shell]))
                            real_b_med = float(np.median(real_lab[..., 2][real_shell]))

                            delta_e = math.sqrt(
                                (syn_l_med - real_l_med) ** 2
                                + (syn_a_med - real_a_med) ** 2
                                + (syn_b_med - real_b_med) ** 2
                            )
                            chroma_delta_e = math.sqrt(
                                (syn_a_med - real_a_med) ** 2
                                + (syn_b_med - real_b_med) ** 2
                            )
                            foreground_shell_diffs.append({
                                "delta_e": delta_e,
                                "chroma_delta_e": chroma_delta_e,
                                "syn_L": syn_l_med,
                                "syn_a": syn_a_med,
                                "syn_b": syn_b_med,
                                "real_L": real_l_med,
                                "real_a": real_a_med,
                                "real_b": real_b_med,
                            })

        syn_arrays = {k: np.asarray([s[k] for s in frame_stats], dtype=np.float64) for k in metric_keys}
        distances = {k: compute_distribution_distance(syn_arrays[k], real_arrays[k]) for k in metric_keys}
        mean_dist = float(np.mean(list(distances.values())))
        photometric_similarity_pct = 100.0 * math.exp(-mean_dist)

        fg_delta_e_list = [d["delta_e"] for d in foreground_shell_diffs]
        fg_chroma_delta_e_list = [d["chroma_delta_e"] for d in foreground_shell_diffs]
        median_fg_delta_e = float(np.median(fg_delta_e_list)) if fg_delta_e_list else None
        median_fg_chroma_delta_e = float(np.median(fg_chroma_delta_e_list)) if fg_chroma_delta_e_list else None
        fg_color_similarity_pct = 100.0 * math.exp(-median_fg_delta_e / 20.0) if median_fg_delta_e is not None else None
        fg_chroma_similarity_pct = 100.0 * math.exp(-median_fg_chroma_delta_e / 20.0) if median_fg_chroma_delta_e is not None else None

        results["evaluations"][name] = {
            "photometric_similarity_percent": photometric_similarity_pct,
            "mean_distribution_distance": mean_dist,
            "distribution_distances": distances,
            "foreground_shell": {
                "paired_frames_evaluated": len(foreground_shell_diffs),
                "median_delta_e": median_fg_delta_e,
                "median_chroma_delta_e": median_fg_chroma_delta_e,
                "color_similarity_percent": fg_color_similarity_pct,
                "chroma_similarity_percent": fg_chroma_similarity_pct,
            },
            "summary": {
                k: {
                    "mean": float(np.mean(syn_arrays[k])),
                    "std": float(np.std(syn_arrays[k])),
                    "p10": float(np.percentile(syn_arrays[k], 10)),
                    "median": float(np.median(syn_arrays[k])),
                    "p90": float(np.percentile(syn_arrays[k], 90)),
                }
                for k in metric_keys
            },
        }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Photometric evaluation saved to {args.output}")
    print(json.dumps(results["evaluations"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
