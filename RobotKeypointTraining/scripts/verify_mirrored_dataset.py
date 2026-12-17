"""Verify a left-right mirrored dataset (scripts/mirror_synthetic_dataset.py) against its source.

Checks, all of which must pass (exit 1 otherwise):
  1. images/labels/masks stem sets equal the source's; every output file parses; no
     leftover *.tmp files.
  2. For N random stems: flipping the mirrored image/mask back reproduces the source
     bit for bit; source_W - x_mirrored == x_source for every unclamped keypoint; every
     other label field is identical apart from synthetic_augmentation.horizontal_flip.
  3. The group-wise val split (dataset._group_split, seed 42, ratio 0.9) of the mirrored
     set has exactly the source's val stems. The source split is read from its existing
     .split_groups.json cache (what training used), which is first checked against keys
     recomputed from the source labels; nothing is written to the source.
Also draws keypoint overlays for --overlays random mirrored frames into <dst>/qa/.

Writes a JSON report to <dst>/qa/verify_report.json.
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dataset import _group_split, group_key_for_label  # noqa: E402

KP_COLOURS = {"forearm_tip": (255, 40, 40), "forearm_mid": (40, 255, 40),
              "elbow_hinge": (60, 120, 255)}


def _stems(directory: Path, suffix: str) -> set[str]:
    return {p.stem for p in directory.iterdir() if p.suffix == suffix}


def _parse(args: tuple[str, str]) -> str | None:
    kind, path = args
    try:
        if kind == "json":
            meta = json.loads(Path(path).read_text(encoding="utf-8"))
            if meta.get("synthetic_augmentation", {}).get("horizontal_flip") is not True:
                return f"{path}: horizontal_flip missing"
        else:
            with Image.open(path) as im:
                im.load()
        return None
    except Exception as exc:  # noqa: BLE001 - any failure is a finding
        return f"{path}: {exc!r}"


def _source_key(args: tuple[str, str]) -> tuple[str, str]:
    lbl_dir, stem = args
    try:
        meta = json.loads((Path(lbl_dir) / f"{stem}.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        meta = {}
    return stem, group_key_for_label(meta, stem)


def check_pair(src: Path, dst: Path, stem: str) -> list[str]:
    errors = []
    for category in ("images", "masks"):
        with Image.open(src / category / f"{stem}.png") as a, \
             Image.open(dst / category / f"{stem}.png") as b:
            back = b.transpose(Image.FLIP_LEFT_RIGHT)
            if a.mode != b.mode or a.size != b.size or \
                    not np.array_equal(np.asarray(a), np.asarray(back)):
                errors.append(f"{stem}: {category} does not flip back to the source")
    s = json.loads((src / "labels" / f"{stem}.json").read_text(encoding="utf-8"))
    m = json.loads((dst / "labels" / f"{stem}.json").read_text(encoding="utf-8"))
    width = s["image_width"]
    unclamped = 0
    for ks, km in zip(s["keypoints"], m["keypoints"], strict=True):
        if ks["name"] != km["name"]:
            errors.append(f"{stem}: keypoint order/name changed")
        for field in ("y", "confidence", "visible"):
            if ks.get(field) != km.get(field):
                errors.append(f"{stem}: {ks['name']}.{field} changed")
        if 0 <= width - ks["x"] <= width - 1:
            unclamped += 1
            if width - km["x"] != ks["x"]:
                errors.append(f"{stem}: {ks['name']} x {ks['x']} -> {km['x']}")
        elif km["x"] != min(max(width - ks["x"], 0), width - 1):
            errors.append(f"{stem}: {ks['name']} clamped wrong")
    rest_s, rest_m = copy.deepcopy(s), copy.deepcopy(m)
    rest_s.pop("keypoints"), rest_m.pop("keypoints")
    if rest_m["synthetic_augmentation"].pop("horizontal_flip", None) is not True:
        errors.append(f"{stem}: horizontal_flip not set")
    if rest_s != rest_m:
        errors.append(f"{stem}: non-keypoint fields differ")
    return errors, unclamped


def draw_overlay(dst: Path, stem: str, scale: int = 3) -> Image.Image:
    meta = json.loads((dst / "labels" / f"{stem}.json").read_text(encoding="utf-8"))
    with Image.open(dst / "images" / f"{stem}.png") as im:
        img = im.convert("RGB").resize((im.width * scale, im.height * scale), Image.NEAREST)
    draw = ImageDraw.Draw(img)
    for kp in meta["keypoints"]:
        colour = KP_COLOURS.get(kp["name"], (255, 255, 0))
        cx, cy, r = kp["x"] * scale, kp["y"] * scale, 7
        if kp.get("visible", True):
            draw.ellipse([cx - r, cy - r, cx + r, cy + r], outline=colour, width=3)
        else:  # hidden (clamped to the border): hollow square
            draw.rectangle([cx - r, cy - r, cx + r, cy + r], outline=colour, width=1)
    draw.text((4, 4), f"{stem}  hinge={meta['hinge_angle_degrees']:.1f}", fill=(255, 255, 255))
    return img


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("src", type=Path)
    parser.add_argument("dst", type=Path)
    parser.add_argument("--samples", type=int, default=200)
    parser.add_argument("--overlays", type=int, default=30)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20261014)
    args = parser.parse_args()
    src, dst = args.src.resolve(), args.dst.resolve()
    qa = dst / "qa"
    qa.mkdir(exist_ok=True)
    report: dict = {"source": str(src), "mirrored": str(dst), "checks": {}}
    failures: list[str] = []

    # 1. counts + parse every output file
    counts = {}
    stem_sets = {}
    for category, suffix in (("images", ".png"), ("labels", ".json"), ("masks", ".png")):
        s_stems, d_stems = _stems(src / category, suffix), _stems(dst / category, suffix)
        counts[category] = {"source": len(s_stems), "mirrored": len(d_stems),
                            "missing": len(s_stems - d_stems), "extra": len(d_stems - s_stems)}
        if s_stems != d_stems:
            failures.append(f"{category}: stem sets differ {counts[category]}")
        stem_sets[category] = d_stems
    leftovers = [p.name for c in ("images", "labels", "masks")
                 for p in (dst / c).iterdir() if p.name.endswith(".tmp")]
    if leftovers:
        failures.append(f"{len(leftovers)} leftover .tmp files")
    jobs = [("png", str(dst / c / f"{s}.png")) for c in ("images", "masks") for s in stem_sets[c]]
    jobs += [("json", str(dst / "labels" / f"{s}.json")) for s in stem_sets["labels"]]
    with Pool(args.workers) as pool:
        unreadable = [e for e in pool.imap_unordered(_parse, jobs, chunksize=512) if e]
    failures += unreadable[:20]
    report["checks"]["counts"] = counts
    report["checks"]["files_parsed"] = len(jobs)
    report["checks"]["unreadable"] = len(unreadable)
    report["checks"]["leftover_tmp"] = len(leftovers)
    print(f"[verify] counts {counts}; parsed {len(jobs)} files, {len(unreadable)} unreadable",
          flush=True)

    # 2. random-stem round trip
    rng = random.Random(args.seed)
    common = sorted(stem_sets["images"] & stem_sets["labels"] & stem_sets["masks"])
    sample = rng.sample(common, min(args.samples, len(common)))
    pair_errors, unclamped = [], 0
    for stem in sample:
        errs, n = check_pair(src, dst, stem)
        pair_errors += errs
        unclamped += n
    failures += pair_errors[:20]
    report["checks"]["roundtrip"] = {"stems": len(sample), "unclamped_keypoints_checked": unclamped,
                                     "errors": len(pair_errors)}
    print(f"[verify] round trip: {len(sample)} stems, {unclamped} unclamped keypoints, "
          f"{len(pair_errors)} errors", flush=True)

    # 3. group split identity
    src_stems = sorted(_stems(src / "images", ".png") & _stems(src / "labels", ".json"))
    dst_stems = sorted(stem_sets["images"] & stem_sets["labels"])
    cache = json.loads((src / ".split_groups.json").read_text())
    with Pool(args.workers) as pool:
        fresh = dict(pool.imap_unordered(
            _source_key, ((str(src / "labels"), s) for s in src_stems), chunksize=512))
    cache_ok = (cache.get("valid_for", {}).get("n_frames") == len(src_stems)
                and cache["keys"] == fresh)
    if not cache_ok:
        failures.append("source .split_groups.json does not match its labels")
    src_val, src_stats = _group_split(src_stems, src / "labels", "val", 0.9, 42)
    dst_val, dst_stats = _group_split(dst_stems, dst / "labels", "val", 0.9, 42)
    split_ok = set(src_val) == set(dst_val) and src_stats["n_groups"] == dst_stats["n_groups"]
    if not split_ok:
        failures.append("val stem sets differ between source and mirrored")
    report["checks"]["split"] = {"source_cache_matches_labels": cache_ok,
                                 "source": src_stats, "mirrored": dst_stats,
                                 "val_identical": split_ok}
    (qa / "val_stems.txt").write_text("\n".join(sorted(dst_val)) + "\n")
    print(f"[verify] split: source {src_stats} / mirrored {dst_stats}; val identical={split_ok}",
          flush=True)

    # overlays
    overlay_stems = rng.sample(common, min(args.overlays, len(common)))
    tiles = []
    for stem in overlay_stems:
        tile = draw_overlay(dst, stem)
        tile.save(qa / f"overlay_{stem}.png")
        tiles.append(tile)
    if tiles:
        cols = 6
        w, h = tiles[0].size
        sheet = Image.new("RGB", (cols * w, -(-len(tiles) // cols) * h))
        for i, tile in enumerate(tiles):
            sheet.paste(tile, ((i % cols) * w, (i // cols) * h))
        sheet.save(qa / "overlay_contact_sheet.png")
    report["overlays"] = overlay_stems
    report["legend"] = {"forearm_tip": "red", "forearm_mid": "green", "elbow_hinge": "blue",
                        "circle": "visible", "square": "hidden (border-clamped)"}

    report["failures"] = failures
    report["passed"] = not failures
    (qa / "verify_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print("[verify] PASS" if not failures else "[verify] FAIL:\n  " + "\n  ".join(failures))
    sys.exit(0 if not failures else 1)


if __name__ == "__main__":
    main()
