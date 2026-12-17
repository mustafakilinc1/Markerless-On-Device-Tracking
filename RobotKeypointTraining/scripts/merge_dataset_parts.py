"""Merge synthetic generator output into one flat dataset.

The Unity generator writes long runs as part_NNNN/{images,labels,masks,qa} because
the local dataset drive is exFAT, where file creation slows linearly with folder
size. Training (scripts/dataset.py) expects one flat images/ + labels/ folder, so
merge the parts after upload, on a filesystem that indexes directories.

Sources can be flat roots, parted roots, or a mix (e.g. an interrupted flat run
plus its parted continuation). Frame names must be globally unique across the
sources; the generator's frameIndexOffset exists for exactly that. Every
collision is reported before any file is touched.

    python scripts/merge_dataset_parts.py datasets/synthetic/v007 \
        datasets/synthetic/v008 --dest datasets/synthetic/v009
"""

import argparse
import json
import os
import shutil
from pathlib import Path

KINDS = ("images", "labels", "masks", "qa")


def frame_dirs(source: Path) -> list[Path]:
    """The source root itself plus each part_* folder, in order."""
    return [source] + sorted(p for p in source.glob("part_*") if p.is_dir())


def plan(sources: list[Path], dest: Path) -> dict[str, dict[str, Path]]:
    """Map kind -> file name -> source path, failing on any name collision."""
    planned: dict[str, dict[str, Path]] = {kind: {} for kind in KINDS}
    collisions = []
    for source in sources:
        for frame_dir in frame_dirs(source):
            for kind in KINDS:
                kind_dir = frame_dir / kind
                if not kind_dir.is_dir():
                    continue
                for entry in os.scandir(kind_dir):
                    if not entry.is_file():
                        continue
                    existing = planned[kind].get(entry.name)
                    if existing is not None:
                        collisions.append(f"{kind}/{entry.name}: {existing} and {entry.path}")
                    elif (dest / kind / entry.name).exists():
                        collisions.append(f"{kind}/{entry.name}: already in {dest}")
                    else:
                        planned[kind][entry.name] = Path(entry.path)
    if collisions:
        shown = "\n  ".join(collisions[:20])
        raise SystemExit(f"{len(collisions)} name collision(s), nothing moved:\n  {shown}")
    return planned


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("sources", type=Path, nargs="+", help="Generator output roots.")
    parser.add_argument("--dest", type=Path, required=True, help="Flat dataset to create or extend.")
    parser.add_argument("--copy", action="store_true",
                        help="Copy files instead of moving them (sources stay intact).")
    args = parser.parse_args()

    sources = [s.resolve() for s in args.sources]
    dest = args.dest.resolve()
    for source in sources:
        if not source.is_dir():
            raise SystemExit(f"source not found: {source}")
        if source == dest:
            raise SystemExit("--dest must differ from every source")

    planned = plan(sources, dest)
    transfer = shutil.copy2 if args.copy else shutil.move
    for kind, files in planned.items():
        if not files:
            continue
        (dest / kind).mkdir(parents=True, exist_ok=True)
        for name, path in files.items():
            transfer(str(path), str(dest / kind / name))

    manifests = dest / "generation_manifests"
    for source in sources:
        manifest = source / "generation_manifest.json"
        if manifest.is_file():
            manifests.mkdir(parents=True, exist_ok=True)
            shutil.copy2(manifest, manifests / f"{source.name}.json")

    images = planned["images"]
    missing = []
    for name in planned["labels"]:
        label = json.loads((dest / "labels" / name).read_text(encoding="utf-8"))
        image_file = label.get("image_file") or f"{Path(name).stem}.png"
        if image_file not in images and not (dest / "images" / image_file).exists():
            missing.append(name)

    verb = "copied" if args.copy else "moved"
    for kind in KINDS:
        print(f"{kind:7s} {len(planned[kind]):>9,d} {verb}")
    print(f"labels without an image: {len(missing)}" +
          (f" (e.g. {', '.join(missing[:5])})" if missing else ""))


if __name__ == "__main__":
    main()
