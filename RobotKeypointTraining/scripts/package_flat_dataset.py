"""Pack a flat synthetic dataset (images/labels/masks with stems part_NNNN_<frame>) into the
packages/<id>/ tar-volume layout that cluster/stage_datasets.sh streams onto /scratch.local.

Archive paths mirror the v005 package: <id>/part_NNNN/{images,labels,masks}/<frame>.<ext>,
so staging (--strip-components=1, then flatten_sharded_dataset.py) recreates the same
stems. Volumes hold whole frames in stem order, <= --volume-gb each, and are written to a
temp name then renamed. Extra top-level files (--extra) go into volume 0 as <id>/<name>.
Writes <id>.volumes.json (same schema as v005's) and <id>.volumes.sha256.

Usage: python scripts/package_flat_dataset.py datasets/synthetic/v006 packages/v006 --id v006
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

STEM_RE = re.compile(r"^(part_\d+)_(.+)$")
LAYOUT = (("images", ".png"), ("labels", ".json"), ("masks", ".png"))


def tar_bytes(size: int) -> int:
    return 512 + -(-size // 512) * 512


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("dataset", type=Path)
    ap.add_argument("package", type=Path)
    ap.add_argument("--id", required=True)
    ap.add_argument("--volume-gb", type=float, default=5.0)
    ap.add_argument("--parallel", type=int, default=4)
    ap.add_argument("--extra", type=Path, action="append", default=[])
    args = ap.parse_args()
    root, pkg = args.dataset.resolve(), args.package.resolve()
    pkg.mkdir(parents=True, exist_ok=True)
    limit = int(args.volume_gb * 1e9)

    stems = sorted(p.stem for p in (root / "labels").iterdir() if p.suffix == ".json")
    volumes, current, current_bytes = [], [], 0
    for stem in stems:
        if not STEM_RE.match(stem):
            raise SystemExit(f"stem {stem!r} is not part_NNNN_<frame>")
        size = sum(tar_bytes((root / c / f"{stem}{e}").stat().st_size) for c, e in LAYOUT)
        if current and current_bytes + size > limit - 64 * 1024:
            volumes.append(current)
            current, current_bytes = [], 0
        current.append(stem)
        current_bytes += size
    if current:
        volumes.append(current)
    print(f"[package] {len(stems)} frames -> {len(volumes)} volumes", flush=True)

    transform = rf"s,^\(images\|labels\|masks\)/\(part_[0-9]*\)_,{args.id}/\2/\1/,"

    def build(index: int) -> dict:
        name = f"{args.id}.vol-{index:03d}.tar"
        members = [f"{c}/{s}{e}" for s in volumes[index] for c, e in LAYOUT]
        with tempfile.NamedTemporaryFile("w", delete=False, suffix=".lst") as lst:
            lst.write("\n".join(members) + "\n")
        tmp = pkg / (name + ".tmp")
        cmd = ["tar", "-cf", str(tmp), "-C", str(root), "--transform", transform]
        for extra in (args.extra if index == 0 else []):
            cmd += ["-C", str(extra.resolve().parent),
                    "--transform", rf"s,^{re.escape(extra.name)}$,{args.id}/{extra.name},",
                    extra.name, "-C", str(root)]
        cmd += ["--files-from", lst.name]
        subprocess.run(cmd, check=True)
        os.unlink(lst.name)
        digest = sha256(tmp)
        os.replace(tmp, pkg / name)
        first, last = (STEM_RE.match(s) for s in (volumes[index][0], volumes[index][-1]))
        print(f"[package] {name}: {len(volumes[index])} frames", flush=True)
        return {"file": name, "frames": len(volumes[index]),
                "files": len(members) + (len(args.extra) if index == 0 else 0),
                "first": f"{first.group(1)}/{first.group(2)}",
                "last": f"{last.group(1)}/{last.group(2)}",
                "bytes": (pkg / name).stat().st_size, "sha256": digest}

    with ThreadPoolExecutor(args.parallel) as pool:
        entries = list(pool.map(build, range(len(volumes))))
    index = {"dataset": args.id, "frames": len(stems),
             "files": sum(e["files"] for e in entries),
             "bytes": sum(e["bytes"] for e in entries),
             "volume_limit_bytes": limit, "volumes": entries}
    (pkg / f"{args.id}.volumes.json").write_text(json.dumps(index, indent=2) + "\n")
    (pkg / f"{args.id}.volumes.sha256").write_text(
        "".join(f"{e['sha256']}  {e['file']}\n" for e in entries))
    print(f"[package] wrote {pkg}", flush=True)


if __name__ == "__main__":
    main()
