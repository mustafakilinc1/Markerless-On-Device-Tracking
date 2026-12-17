"""Build a reproducible inventory for a versioned dataset directory."""

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path


def atomic_json(path: Path, payload: dict) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


REPO_ROOT = Path(__file__).resolve().parent.parent


def package_fingerprint(package_dir: Path) -> dict:
    """Verify every tar volume of a packages/<id>/ bundle against its .volumes.sha256
    list and fingerprint the dataset by that list, instead of re-hashing millions of
    extracted files. Training jobs stage from these same volumes, so they are the
    dataset; the extracted copy under datasets/ is only the shared-storage fallback."""
    package_dir = package_dir.resolve()
    sums = sorted(package_dir.glob("*.volumes.sha256"))
    index = sorted(package_dir.glob("*.volumes.json"))
    if len(sums) != 1 or len(index) != 1:
        raise SystemExit(f"expected one *.volumes.sha256 and one *.volumes.json in {package_dir}")
    expected = {}
    for line in sums[0].read_text(encoding="utf-8").splitlines():
        if line.strip():
            digest, name = line.split(maxsplit=1)
            expected[name.strip().lstrip("*")] = digest
    for name, digest in sorted(expected.items()):
        h = hashlib.sha256()
        with (package_dir / name).open("rb") as handle:
            for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
                h.update(chunk)
        if h.hexdigest() != digest:
            raise SystemExit(f"package volume checksum mismatch: {name}")
        print(f"verified {name}")
    volumes = json.loads(index[0].read_text(encoding="utf-8"))
    listing = "".join(f"{expected[n]}  {n}\n" for n in sorted(expected))
    try:
        package_path = package_dir.relative_to(REPO_ROOT).as_posix()
    except ValueError:
        package_path = package_dir.as_posix()
    return {
        "status": "ready",
        "fingerprint": "package",
        "images": volumes["frames"],
        "labels": volumes["frames"],
        "backgrounds": 0,
        "qa": 0,
        "total_files": volumes["files"],
        "total_bytes": volumes["bytes"],
        "inventory_sha256": None,
        "content_sha256": hashlib.sha256(listing.encode("utf-8")).hexdigest(),
        "package": {"path": package_path, "volumes": len(expected)},
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", type=Path, help="Versioned dataset directory.")
    parser.add_argument("--quick", action="store_true",
                        help="Inventory names and sizes without hashing file contents.")
    parser.add_argument("--verify", action="store_true",
                        help="Compare with the existing full manifest without rewriting it.")
    parser.add_argument("--from-package", type=Path, default=None, metavar="PACKAGE_DIR",
                        help="Fingerprint by a verified packages/<id>/ tar bundle instead of "
                             "hashing every extracted file.")
    args = parser.parse_args()
    if args.quick and args.verify:
        raise SystemExit("--quick and --verify cannot be combined")
    if args.quick and args.from_package:
        raise SystemExit("--quick and --from-package cannot be combined")

    root = args.dataset.resolve()
    manifest_path = root / "manifest.json"
    if not manifest_path.exists():
        raise SystemExit(f"manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    package_dir = args.from_package
    if package_dir is None and args.verify and manifest.get("fingerprint") == "package":
        package_dir = REPO_ROOT / manifest["package"]["path"]
    if package_dir is not None:
        generated = package_fingerprint(package_dir)
        if args.verify:
            if manifest.get("content_sha256") != generated["content_sha256"]:
                raise SystemExit("dataset verification FAILED: content_sha256")
            print(f"Verified {manifest_path} against {package_dir}")
            return
        manifest.update(generated)
        atomic_json(manifest_path, manifest)
        print(f"Updated {manifest_path} from package {generated['package']['path']}")
        print(f"frames={generated['images']} status={manifest['status']}")
        return

    categories = ("images", "labels", "backgrounds", "qa")
    files = []
    counts = {}
    for category in categories:
        category_root = root / category
        category_files = sorted(p for p in category_root.rglob("*") if p.is_file()) \
            if category_root.is_dir() else []
        counts[category] = len(category_files)
        files.extend(category_files)

    inventory = hashlib.sha256()
    content = hashlib.sha256()
    total_bytes = 0
    for path in sorted(files, key=lambda p: p.relative_to(root).as_posix()):
        relative = path.relative_to(root).as_posix()
        size = path.stat().st_size
        total_bytes += size
        inventory.update(f"{relative}\0{size}\n".encode("utf-8"))
        if not args.quick:
            content.update(f"{relative}\0{size}\0".encode("utf-8"))
            with path.open("rb") as handle:
                for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                    content.update(chunk)

    generated = {
        "status": "metadata_only" if args.quick else "ready",
        "images": counts["images"],
        "labels": counts["labels"],
        "backgrounds": counts["backgrounds"],
        "qa": counts["qa"],
        "total_files": len(files),
        "total_bytes": total_bytes,
        "inventory_sha256": inventory.hexdigest(),
        "content_sha256": None if args.quick else content.hexdigest(),
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }
    if args.verify:
        fields = ("images", "labels", "backgrounds", "qa", "total_files",
                  "total_bytes", "inventory_sha256", "content_sha256")
        mismatches = [field for field in fields if manifest.get(field) != generated.get(field)]
        if mismatches:
            raise SystemExit("dataset verification FAILED: " + ", ".join(mismatches))
        print(f"Verified {manifest_path}")
        print(f"files={len(files)} bytes={total_bytes} content_sha256={generated['content_sha256']}")
        return

    manifest.update(generated)
    atomic_json(manifest_path, manifest)
    print(f"Updated {manifest_path}")
    print(f"files={len(files)} bytes={total_bytes} status={manifest['status']}")


if __name__ == "__main__":
    main()
