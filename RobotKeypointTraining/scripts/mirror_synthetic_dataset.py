"""Build a left-right mirrored copy of a flat synthetic dataset (images/labels/masks).

Why: the 3DGS arm splat behind the Unity synthetic renders is a mirror image of the
real arm (the splat importer reads right-handed PLY into left-handed Unity with no axis
conversion). Mirroring every frame gives the training data the real arm's handedness.

Per frame:
  images/<stem>.png, masks/<stem>.png  -> Image.FLIP_LEFT_RIGHT, lossless PNG
  labels/<stem>.json                   -> keypoint x' = clamp(W - x, 0, W - 1)
Unity labels are WorldToScreenPoint + RoundToInt, i.e. continuous coordinates with pixel
i spanning [i, i+1), so the mirror is W - x (not W - 1 - x). No keypoint is renamed: tip,
mid and elbow all lie on the arm's centreline. hinge_angle_degrees and the group-split
fields (source, session_id, empirical_reference_stem) are unchanged, so the mirrored set
gets the same train/val split. camera_*/crop_rect still describe the unmirrored render;
synthetic_augmentation.horizontal_flip=true marks that.

The source is never written. The job is resumable: a stem whose three outputs exist and
parse is skipped; outputs are written to a temp name and renamed into place.

Usage (one shard of N, e.g. from a Slurm array):
  python scripts/mirror_synthetic_dataset.py SRC DST --num-shards 16 --shard-index 3
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

from PIL import Image

CATEGORIES = ("images", "labels", "masks")


def mirror_label(meta: dict) -> dict:
    width = meta["image_width"]
    for kp in meta["keypoints"]:
        kp["x"] = min(max(width - kp["x"], 0), width - 1)
    aug = meta.get("synthetic_augmentation")
    if not isinstance(aug, dict):
        raise ValueError("label has no synthetic_augmentation block")
    aug["horizontal_flip"] = True
    return meta


def _outputs_ok(dst: Path, stem: str) -> bool:
    try:
        for category in ("images", "masks"):
            with Image.open(dst / category / f"{stem}.png") as im:
                im.load()
        meta = json.loads((dst / "labels" / f"{stem}.json").read_text(encoding="utf-8"))
        return meta.get("synthetic_augmentation", {}).get("horizontal_flip") is True
    except Exception:
        return False


def _atomic_png(image: Image.Image, path: Path) -> None:
    tmp = path.with_name(path.name + ".tmp")
    image.save(tmp, format="PNG")
    os.replace(tmp, path)


def process(args: tuple[str, str, str]) -> str:
    src_s, dst_s, stem = args
    src, dst = Path(src_s), Path(dst_s)
    if _outputs_ok(dst, stem):
        return "skipped"
    for category in ("images", "masks"):
        with Image.open(src / category / f"{stem}.png") as im:
            im.load()
            _atomic_png(im.transpose(Image.FLIP_LEFT_RIGHT), dst / category / f"{stem}.png")
    meta = json.loads((src / "labels" / f"{stem}.json").read_text(encoding="utf-8"))
    out = dst / "labels" / f"{stem}.json"
    tmp = out.with_name(out.name + ".tmp")
    tmp.write_text(json.dumps(mirror_label(meta), indent=4), encoding="utf-8")
    os.replace(tmp, out)
    return "written"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("src", type=Path)
    parser.add_argument("dst", type=Path)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    args = parser.parse_args()

    src, dst = args.src.resolve(), args.dst.resolve()
    if src == dst:
        sys.exit("refusing to mirror a dataset onto itself")
    stems = sorted(p.stem for p in (src / "labels").iterdir() if p.suffix == ".json")
    shard = stems[args.shard_index::args.num_shards]
    for category in CATEGORIES:
        (dst / category).mkdir(parents=True, exist_ok=True)

    print(f"[mirror] {src} -> {dst}: shard {args.shard_index}/{args.num_shards}, "
          f"{len(shard)} of {len(stems)} stems, {args.workers} workers", flush=True)
    counts = {"written": 0, "skipped": 0}
    t0 = time.time()
    with Pool(args.workers) as pool:
        jobs = ((str(src), str(dst), s) for s in shard)
        for i, result in enumerate(pool.imap_unordered(process, jobs, chunksize=64), 1):
            counts[result] += 1
            if i % 20000 == 0:
                print(f"[mirror] {i}/{len(shard)} {counts} {time.time() - t0:.0f}s", flush=True)
    print(f"[mirror] done {counts} in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
