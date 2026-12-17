"""One-off: flatten a part_NNNN-sharded synthetic package (as unpacked from a
packages/<id> tar bundle) into the flat images/labels/masks layout that
dataset.py and build_dataset_manifest.py expect. Renames (does not copy) each
file to '<part>_<original-stem>' so stems stay globally unique and the
image/label/mask triplet for a frame keeps a matching stem after the move.
"""

import argparse
import re
import sys
from pathlib import Path

PART_RE = re.compile(r"^part_(\d+)$")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset_root", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    root = args.dataset_root.resolve()
    part_dirs = sorted(p for p in root.iterdir() if p.is_dir() and PART_RE.match(p.name))
    if not part_dirs:
        sys.exit(f"no part_NNNN directories found under {root}")

    categories = ("images", "labels", "masks")
    moved = {c: 0 for c in categories}
    for part_dir in part_dirs:
        for category in categories:
            src_dir = part_dir / category
            if not src_dir.is_dir():
                continue
            dest_dir = root / category
            for src in sorted(src_dir.iterdir()):
                if not src.is_file():
                    continue
                dest = dest_dir / f"{part_dir.name}_{src.name}"
                if dest.exists():
                    sys.exit(f"collision, refusing to overwrite: {dest}")
                if args.dry_run:
                    moved[category] += 1
                    continue
                dest_dir.mkdir(exist_ok=True)
                src.rename(dest)
                moved[category] += 1

    for category in categories:
        print(f"{category}: {moved[category]} files" + (" (dry run)" if args.dry_run else ""))

    if not args.dry_run:
        for part_dir in part_dirs:
            for category in categories:
                d = part_dir / category
                if d.is_dir() and not any(d.iterdir()):
                    d.rmdir()
            if not any(part_dir.iterdir()):
                part_dir.rmdir()
        print("Removed emptied part_NNNN directories.")


if __name__ == "__main__":
    main()
