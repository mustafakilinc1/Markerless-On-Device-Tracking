#!/usr/bin/env python3
"""Package a dataset directory as independent tar volumes of at most --volume-gb each.

Unlike package_raw_dataset.py (one .tgz byte-split into parts that only work once
all of them are reassembled), every volume here is a complete tar archive:

  * each one can be checksummed, re-uploaded and extracted on its own;
  * a frame's image, label and mask always land in the same volume;
  * extracting every volume into the same directory recreates the dataset.

Volumes are uncompressed: the payload is PNG, which gzip cannot shrink, and
compression would only add hours of CPU time on both ends.

    python scripts/package_dataset_volumes.py D:/RobotKeypointTraining/datasets/synthetic/v005 \\
        --output-dir D:/RobotKeypointTraining/datasets/packages/v005
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tarfile
import time
from pathlib import Path

KINDS = ("images", "labels", "masks", "qa")
BLOCK = 512


class HashingWriter:
    """Write-only file wrapper that hashes and counts bytes as tarfile writes them."""

    def __init__(self, path: Path):
        self._f = path.open("wb")
        self.sha256 = hashlib.sha256()
        self.bytes = 0

    def write(self, data: bytes) -> int:
        self._f.write(data)
        self.sha256.update(data)
        self.bytes += len(data)
        return len(data)

    def tell(self) -> int:
        return self.bytes

    def close(self) -> None:
        self._f.close()


def member_bytes(size: int) -> int:
    """On-disk cost of one ustar member: header block plus data padded to 512."""
    return BLOCK + (size + BLOCK - 1) // BLOCK * BLOCK


def frame_groups(root: Path):
    """Yield (frame_dir, stem, [files]) with every file of one frame together."""
    frame_dirs = [root] + sorted(p for p in root.glob("part_*") if p.is_dir())
    for frame_dir in frame_dirs:
        by_stem: dict[str, list[Path]] = {}
        for kind in KINDS:
            kind_dir = frame_dir / kind
            if not kind_dir.is_dir():
                continue
            for entry in os.scandir(kind_dir):
                if entry.is_file():
                    by_stem.setdefault(Path(entry.name).stem, []).append(Path(entry.path))
        for stem in sorted(by_stem, key=lambda s: (len(s), s)):
            yield frame_dir, stem, by_stem[stem]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("source", type=Path, help="Dataset directory to package.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--volume-gb", type=float, default=5.0,
                        help="Maximum volume size in GB (10^9 bytes, so also under GiB limits).")
    args = parser.parse_args()

    source = args.source.resolve()
    if not source.is_dir():
        raise SystemExit(f"source not found: {source}")
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if any(out.glob(f"{source.name}.vol-*.tar")):
        raise SystemExit(f"{out} already contains {source.name} volumes; refusing to mix runs")

    manifest = source / "generation_manifest.json"
    if manifest.is_file():
        state = json.loads(manifest.read_text(encoding="utf-8")).get("state")
        if state != "complete":
            print(f"WARNING: generation_manifest state is {state!r}, not 'complete'")

    # Leave room for the two end-of-archive blocks and tarfile's 10 KiB record padding.
    limit = int(args.volume_gb * 1e9) - 64 * 1024
    volumes: list[dict] = []
    tar = writer = None
    current = None

    def open_volume() -> None:
        nonlocal tar, writer, current
        index = len(volumes)
        path = out / f"{source.name}.vol-{index:03d}.tar"
        writer = HashingWriter(path)
        tar = tarfile.open(fileobj=writer, mode="w|", format=tarfile.USTAR_FORMAT)
        current = {"file": path.name, "frames": 0, "files": 0, "first": None, "last": None}
        volumes.append(current)

    def close_volume() -> None:
        tar.close()
        writer.close()
        current["bytes"] = writer.bytes
        current["sha256"] = writer.sha256.hexdigest()
        print(f"  {current['file']}: {current['frames']:,} frames, {current['files']:,} files, "
              f"{writer.bytes / 1e9:.2f} GB  ({current['first']} .. {current['last']})", flush=True)

    def add(path: Path) -> None:
        arcname = path.relative_to(source.parent).as_posix()
        info = tarfile.TarInfo(arcname)
        stat = path.stat()
        info.size = stat.st_size
        info.mtime = int(stat.st_mtime)  # int: a float mtime would add a pax header per file
        info.mode = 0o644
        with path.open("rb") as f:
            tar.addfile(info, f)
        current["files"] += 1

    t0 = time.time()
    open_volume()
    used = 0
    # Top-level files (generation_manifest.json, ...) go in the first volume.
    for entry in sorted(source.iterdir()):
        if entry.is_file():
            add(entry)
            used += member_bytes(entry.stat().st_size)

    total_frames = 0
    for frame_dir, stem, files in frame_groups(source):
        cost = sum(member_bytes(p.stat().st_size) for p in files)
        if used + cost > limit and current["frames"] > 0:
            close_volume()
            open_volume()
            used = 0
        frame_id = f"{frame_dir.name}/{stem}"
        current["first"] = current["first"] or frame_id
        current["last"] = frame_id
        for path in files:
            add(path)
        current["frames"] += 1
        used += cost
        total_frames += 1
    close_volume()

    oversize = [v["file"] for v in volumes if v["bytes"] > args.volume_gb * 1e9]
    if oversize:
        raise SystemExit(f"volume size limit exceeded: {oversize}")

    sums = out / f"{source.name}.volumes.sha256"
    # LF line endings: Windows' default CRLF makes `sha256sum -c` fail on the cluster.
    with sums.open("w", encoding="utf-8", newline="\n") as f:
        f.writelines(f"{v['sha256']}  {v['file']}\n" for v in volumes)
    index = out / f"{source.name}.volumes.json"
    with index.open("w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps({
            "dataset": source.name,
            "frames": total_frames,
            "files": sum(v["files"] for v in volumes),
            "bytes": sum(v["bytes"] for v in volumes),
            "volume_limit_bytes": int(args.volume_gb * 1e9),
            "volumes": volumes,
        }, indent=2) + "\n")

    total_gb = sum(v["bytes"] for v in volumes) / 1e9
    print(f"\n{len(volumes)} volumes, {total_frames:,} frames, {total_gb:.1f} GB in {time.time() - t0:.0f}s")
    print(f"checksums: {sums}")
    print(f"index:     {index}")
    print("\nOn the cluster, in the folder the volumes were uploaded to:")
    print(f"  sha256sum -c {sums.name}")
    print(f"  for v in {source.name}.vol-*.tar; do tar -xf \"$v\" -C <datasets/synthetic>; done")


if __name__ == "__main__":
    main()
