#!/usr/bin/env python3
"""
Sample a random subset of paired images and labels from a synthetic dataset
and package it into a multi-part split tarball archive ready for cluster upload.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import shutil
import subprocess
import sys
import tarfile
from datetime import datetime, timezone
from pathlib import Path


def compute_sha256(path: Path, chunk_size: int = 1024 * 1024 * 8) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(chunk_size):
            hasher.update(chunk)
    return hasher.hexdigest()


def create_hardlink_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except FileExistsError:
        pass
    except (OSError, NotImplementedError):
        shutil.copy2(src, dst)


def split_file(source_path: Path, num_parts: int = 2) -> list[Path]:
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
                buffer_size = 1024 * 1024 * 8  # 8MB buffer
                while bytes_left > 0:
                    read_len = min(bytes_left, buffer_size)
                    buf = src.read(read_len)
                    if not buf:
                        break
                    dst.write(buf)
                    bytes_left -= len(buf)
            part_paths.append(part_filename)
            print(f"  Created {part_filename.name} ({part_filename.stat().st_size:,} bytes)")

    return part_paths


def main() -> None:
    parser = argparse.ArgumentParser(description="Sample N pairs from synthetic dataset and package for cluster.")
    parser.add_argument("--source", type=Path, default=Path("datasets/synthetic/synthetic-v003-500k"),
                        help="Source dataset path")
    parser.add_argument("--dest", type=Path, default=Path("datasets/synthetic/synthetic-v003-100k"),
                        help="Destination dataset path")
    parser.add_argument("--count", type=int, default=100000,
                        help="Number of paired samples to select (default: 100000)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for deterministic sampling")
    parser.add_argument("--num-parts", type=int, default=2,
                        help="Number of parts to split archive into (default: 2)")
    parser.add_argument("--archive-name", type=str, default="synthetic-v003-100k.tgz",
                        help="Output archive file name")
    parser.add_argument("--clean", action="store_true",
                        help="Clean destination directory before creating hardlinks")
    args = parser.parse_args()

    project_root = Path.cwd()
    source_root = (project_root / args.source).resolve() if not args.source.is_absolute() else args.source.resolve()
    dest_root = (project_root / args.dest).resolve() if not args.dest.is_absolute() else args.dest.resolve()

    if args.clean and dest_root.exists():
        print(f"Cleaning existing destination directory {dest_root}...")
        for p in dest_root.rglob("*"):
            if p.is_file():
                try:
                    p.unlink()
                except OSError:
                    pass
        try:
            shutil.rmtree(dest_root, ignore_errors=True)
        except OSError:
            pass

    if not source_root.exists():
        raise SystemExit(f"Source directory not found: {source_root}")

    source_img_dir = source_root / "images"
    source_lbl_dir = source_root / "labels"
    if not source_img_dir.is_dir() or not source_lbl_dir.is_dir():
        raise SystemExit(f"Source directory missing images/ or labels/ in {source_root}")

    print(f"Scanning pairs in {source_root}...")
    source_imgs = {p.stem for p in source_img_dir.glob("*.png")}
    source_lbls = {p.stem for p in source_lbl_dir.glob("*.json")}
    common_stems = sorted(source_imgs & source_lbls)
    total_available = len(common_stems)
    print(f"Found {total_available:,} valid paired samples (images & labels).")

    if args.count > total_available:
        raise SystemExit(f"Requested {args.count:,} samples, but only {total_available:,} are available.")

    print(f"Sampling {args.count:,} random samples using seed {args.seed}...")
    rng = random.Random(args.seed)
    sampled_stems = sorted(rng.sample(common_stems, args.count))

    # Create destination directories
    dest_img_dir = dest_root / "images"
    dest_lbl_dir = dest_root / "labels"
    dest_img_dir.mkdir(parents=True, exist_ok=True)
    dest_lbl_dir.mkdir(parents=True, exist_ok=True)

    print(f"Populating {dest_root} with hardlinks...")
    for idx, stem in enumerate(sampled_stems):
        create_hardlink_or_copy(source_img_dir / f"{stem}.png", dest_img_dir / f"{stem}.png")
        create_hardlink_or_copy(source_lbl_dir / f"{stem}.json", dest_lbl_dir / f"{stem}.json")
        if (idx + 1) % 25000 == 0 or idx + 1 == len(sampled_stems):
            print(f"  Linked {idx + 1:,} / {len(sampled_stems):,} samples...")

    # Copy / update generation_manifest.json
    gen_manifest_src = source_root / "generation_manifest.json"
    gen_manifest_dst = dest_root / "generation_manifest.json"
    if gen_manifest_src.exists():
        gen_data = json.loads(gen_manifest_src.read_text(encoding="utf-8"))
        gen_data["subset_sampling"] = {
            "source_dataset": source_root.name,
            "sample_count": len(sampled_stems),
            "sampling_seed": args.seed,
            "sampled_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        gen_manifest_dst.write_text(json.dumps(gen_data, indent=2) + "\n", encoding="utf-8")
        print(f"Written {gen_manifest_dst}")

    # Write sampled stems list
    sampled_stems_path = dest_root / "sampled_stems.json"
    sampled_stems_path.write_text(
        json.dumps({
            "count": len(sampled_stems),
            "seed": args.seed,
            "stems": sampled_stems,
        }, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Written {sampled_stems_path}")

    # Write initial manifest.json
    manifest_dst = dest_root / "manifest.json"
    manifest_data = {
        "schema_version": 1,
        "dataset_id": dest_root.name,
        "kind": "synthetic",
        "version": dest_root.name.replace("synthetic-", ""),
        "status": "needs_refresh",
        "source_dataset": source_root.name,
        "notes": f"Random {len(sampled_stems):,} subset sampled from {source_root.name} with seed {args.seed}.",
        "images": len(sampled_stems),
        "labels": len(sampled_stems),
        "backgrounds": 0,
        "qa": 0,
        "total_files": 0,
        "total_bytes": 0,
        "inventory_sha256": "",
        "content_sha256": "",
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }
    manifest_dst.write_text(json.dumps(manifest_data, indent=2) + "\n", encoding="utf-8")
    print(f"Written {manifest_dst}")

    # Run build_dataset_manifest.py to populate hashes and totals
    print("Computing dataset content hashes and manifest totals...")
    cmd = [sys.executable, "scripts/build_dataset_manifest.py", str(dest_root)]
    subprocess.run(cmd, check=True)

    # Package dataset into tarball
    archive_path = project_root / args.archive_name
    print(f"\nCreating compressed tarball {archive_path.name} from {dest_root.name}...")
    
    tar_cmd = shutil.which("tar")
    if tar_cmd:
        print(f"Using system tar ({tar_cmd}) for fast compression...")
        subprocess.run([tar_cmd, "-czf", str(archive_path), "-C", str(dest_root), "."], check=True)
    else:
        print("Using Python tarfile library...")
        with tarfile.open(archive_path, "w:gz") as tar:
            for item in sorted(dest_root.iterdir()):
                print(f"  Archiving {item.name}...")
                tar.add(item, arcname=item.name)

    archive_size = archive_path.stat().st_size
    print(f"Archive created: {archive_path.name} ({archive_size:,} bytes, {archive_size / (1024**3):.2f} GB)")

    # Compute SHA256 of the whole archive
    print(f"Computing SHA-256 for {archive_path.name}...")
    archive_sha256 = compute_sha256(archive_path)
    sha256_file = project_root / f"{args.archive_name}.sha256"
    sha256_file.write_text(f"{archive_sha256}  {archive_path.name}\n", encoding="utf-8")
    print(f"SHA-256: {archive_sha256}")
    print(f"Written {sha256_file.name}")

    # Split archive into parts
    part_paths = split_file(archive_path, num_parts=args.num_parts)

    # Compute SHA256 for parts
    parts_sha256_file = project_root / f"{args.archive_name}.parts.sha256"
    parts_sha256_lines = []
    for part in part_paths:
        part_sha = compute_sha256(part)
        parts_sha256_lines.append(f"{part_sha}  {part.name}")
        print(f"Part SHA-256: {part_sha}  {part.name}")
    parts_sha256_file.write_text("\n".join(parts_sha256_lines) + "\n", encoding="utf-8")
    print(f"Written {parts_sha256_file.name}")

    # Verify that reassembling parts gives exact same archive sha256
    print("\nVerifying multi-part concatenation...")
    reassembly_hasher = hashlib.sha256()
    reassembled_bytes = 0
    for part in part_paths:
        with part.open("rb") as f:
            while chunk := f.read(1024 * 1024 * 8):
                reassembly_hasher.update(chunk)
                reassembled_bytes += len(chunk)

    reassembled_sha = reassembly_hasher.hexdigest()
    assert reassembled_bytes == archive_size, f"Size mismatch: {reassembled_bytes} vs {archive_size}"
    assert reassembled_sha == archive_sha256, f"Hash mismatch: {reassembled_sha} vs {archive_sha256}"
    print(f"Verification SUCCESSFUL: reassembled SHA-256 matches {archive_sha256}")

    print("\n=======================================================")
    print("Dataset Packaging Complete!")
    print("=======================================================")
    print(f"  Dataset Directory: {dest_root}")
    print(f"  Full Archive:     {archive_path.name}")
    for idx, part in enumerate(part_paths):
        print(f"  Part {idx}:          {part.name} ({part.stat().st_size:,} bytes)")
    print(f"  Checksums:        {sha256_file.name}, {parts_sha256_file.name}")
    print("\nTo upload to cluster DTN:")
    for part in part_paths:
        print(f"  scp {part.name} anonuser@<CLUSTER_HOST>:/scratch/anonuser/RobotKeypointTraining/")
    print(f"  scp {sha256_file.name} {parts_sha256_file.name} anonuser@<CLUSTER_HOST>:/scratch/anonuser/RobotKeypointTraining/")
    print("\nTo reassemble and extract on cluster:")
    print(f"  cd /scratch/anonuser/RobotKeypointTraining")
    print(f"  sha256sum -c {parts_sha256_file.name}")
    print(f"  cat {archive_path.name}.part-* > {archive_path.name}")
    print(f"  sha256sum -c {sha256_file.name}")
    print(f"  mkdir -p datasets/synthetic/v003-100k")
    print(f"  tar -xzf {archive_path.name} -C datasets/synthetic/v003-100k")


if __name__ == "__main__":
    main()
