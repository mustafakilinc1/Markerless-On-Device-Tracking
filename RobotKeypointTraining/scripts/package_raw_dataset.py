#!/usr/bin/env python3
"""
Package a raw or synthetic dataset directory into a multi-part split tarball archive
ready for the institutional HPC cluster DTN upload and verification.
"""

from __future__ import annotations

import argparse
import hashlib
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path


def compute_sha256(path: Path, chunk_size: int = 1024 * 1024 * 16) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(chunk_size):
            hasher.update(chunk)
    return hasher.hexdigest()


def split_file(source_path: Path, num_parts: int = 5) -> list[Path]:
    """Split a binary file into exactly `num_parts` approximately equal chunks."""
    total_size = source_path.stat().st_size
    chunk_size = math.ceil(total_size / num_parts)
    part_paths: list[Path] = []

    print(f"Splitting {source_path.name} ({total_size:,} bytes) into {num_parts} parts (approx {chunk_size:,} bytes each)...")
    with source_path.open("rb") as src:
        for part_idx in range(num_parts):
            part_filename = source_path.with_name(f"{source_path.name}.part-{part_idx:02d}")
            bytes_to_write = min(chunk_size, total_size - part_idx * chunk_size)
            if bytes_to_write <= 0:
                break

            with part_filename.open("wb") as dst:
                bytes_left = bytes_to_write
                buffer_size = 1024 * 1024 * 16  # 16MB buffer
                while bytes_left > 0:
                    read_len = min(bytes_left, buffer_size)
                    buf = src.read(read_len)
                    if not buf:
                        break
                    dst.write(buf)
                    bytes_left -= len(buf)
            part_paths.append(part_filename)
            print(f"  Created {part_filename.name} ({part_filename.stat().st_size:,} bytes / {part_filename.stat().st_size / (1024**3):.2f} GB)")

    return part_paths


def main() -> None:
    parser = argparse.ArgumentParser(description="Package dataset into split multi-part archive for cluster upload.")
    parser.add_argument("--source", type=Path, default=Path("datasets/synthetic/synthetic-v004-wide-raw"),
                        help="Source dataset directory")
    parser.add_argument("--archive-name", type=str, default="synthetic-v004-wide-raw.tgz",
                        help="Output archive file name")
    parser.add_argument("--num-parts", type=int, default=5,
                        help="Number of parts to split archive into (default: 5)")
    parser.add_argument("--output-dir", type=Path, default=Path("."),
                        help="Output directory for archive and parts (default: project root)")
    args = parser.parse_args()

    project_root = Path.cwd()
    source_root = (project_root / args.source).resolve() if not args.source.is_absolute() else args.source.resolve()
    output_dir = (project_root / args.output_dir).resolve() if not args.output_dir.is_absolute() else args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    if not source_root.exists() or not source_root.is_dir():
        raise SystemExit(f"Source directory not found: {source_root}")

    archive_path = output_dir / args.archive_name
    sha256_file = output_dir / f"{args.archive_name}.sha256"
    parts_sha256_file = output_dir / f"{args.archive_name}.parts.sha256"

    print("=======================================================")
    print("Dataset Packaging Starting")
    print("=======================================================")
    print(f"  Source Directory: {source_root}")
    print(f"  Target Archive:   {archive_path}")
    print(f"  Target Parts:     {args.num_parts}")
    print("=======================================================")

    t0 = time.time()

    tar_cmd = shutil.which("tar")
    if not tar_cmd:
        raise SystemExit("System tar executable not found.")

    # Archive parent dir and folder name
    parent_dir = source_root.parent
    dir_name = source_root.name

    print(f"\nCompressing {dir_name} into {archive_path.name}...")
    # Run tar with gzip compression
    cmd = [tar_cmd, "-czf", str(archive_path), "-C", str(parent_dir), dir_name]
    subprocess.run(cmd, check=True)

    archive_size = archive_path.stat().st_size
    t_compress = time.time() - t0
    print(f"Archive created: {archive_path.name} ({archive_size:,} bytes, {archive_size / (1024**3):.2f} GB) in {t_compress:.1f}s")

    # Compute full archive checksum
    print(f"\nComputing SHA-256 for {archive_path.name}...")
    t_sha0 = time.time()
    archive_sha256 = compute_sha256(archive_path)
    sha256_file.write_text(f"{archive_sha256}  {archive_path.name}\n", encoding="utf-8")
    print(f"SHA-256: {archive_sha256} (computed in {time.time() - t_sha0:.1f}s)")
    print(f"Saved {sha256_file.name}")

    # Split into N parts
    print(f"\nSplitting into {args.num_parts} parts...")
    t_split0 = time.time()
    part_paths = split_file(archive_path, num_parts=args.num_parts)
    print(f"Split complete in {time.time() - t_split0:.1f}s")

    # Compute checksum for each part
    print(f"\nComputing SHA-256 for all {len(part_paths)} parts...")
    parts_sha256_lines = []
    for part in part_paths:
        part_sha = compute_sha256(part)
        parts_sha256_lines.append(f"{part_sha}  {part.name}")
        print(f"  {part.name}: {part_sha}")
    parts_sha256_file.write_text("\n".join(parts_sha256_lines) + "\n", encoding="utf-8")
    print(f"Saved {parts_sha256_file.name}")

    # Verify reassembly
    print("\nVerifying multi-part concatenation...")
    t_verify0 = time.time()
    reassembly_hasher = hashlib.sha256()
    reassembled_bytes = 0
    for part in part_paths:
        with part.open("rb") as f:
            while chunk := f.read(1024 * 1024 * 16):
                reassembly_hasher.update(chunk)
                reassembled_bytes += len(chunk)

    reassembled_sha = reassembly_hasher.hexdigest()
    if reassembled_bytes != archive_size:
        raise ValueError(f"Size mismatch: {reassembled_bytes} vs {archive_size}")
    if reassembled_sha != archive_sha256:
        raise ValueError(f"Hash mismatch: {reassembled_sha} vs {archive_sha256}")
    print(f"Verification SUCCESSFUL: reassembled SHA-256 matches {archive_sha256} (verified in {time.time() - t_verify0:.1f}s)")

    total_time = time.time() - t0
    print("\n=======================================================")
    print(f"Packaging Complete in {total_time:.1f}s!")
    print("=======================================================")
    print(f"  Full Archive:     {archive_path.name} ({archive_size / (1024**3):.2f} GB)")
    for idx, part in enumerate(part_paths):
        print(f"  Part {idx}:          {part.name} ({part.stat().st_size / (1024**3):.2f} GB)")
    print(f"  Archive Checksum: {sha256_file.name}")
    print(f"  Parts Checksum:   {parts_sha256_file.name}")
    print("\nUpload to cluster DTN:")
    for part in part_paths:
        print(f"  scp {part.name} anonuser@<CLUSTER_HOST>:/scratch/anonuser/RobotKeypointTraining/")
    print(f"  scp {sha256_file.name} {parts_sha256_file.name} anonuser@<CLUSTER_HOST>:/scratch/anonuser/RobotKeypointTraining/")
    print("\nReassemble and extract on cluster:")
    print("  cd /scratch/anonuser/RobotKeypointTraining")
    print(f"  sha256sum -c {parts_sha256_file.name}")
    print(f"  cat {archive_path.name}.part-* > {archive_path.name}")
    print(f"  sha256sum -c {sha256_file.name}")
    print("  mkdir -p datasets/synthetic")
    print(f"  tar -xzf {archive_path.name} -C datasets/synthetic/")


if __name__ == "__main__":
    main()
