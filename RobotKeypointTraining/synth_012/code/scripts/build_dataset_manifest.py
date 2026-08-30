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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", type=Path, help="Versioned dataset directory.")
    parser.add_argument("--quick", action="store_true",
                        help="Inventory names and sizes without hashing file contents.")
    parser.add_argument("--verify", action="store_true",
                        help="Compare with the existing full manifest without rewriting it.")
    args = parser.parse_args()
    if args.quick and args.verify:
        raise SystemExit("--quick and --verify cannot be combined")

    root = args.dataset.resolve()
    manifest_path = root / "manifest.json"
    if not manifest_path.exists():
        raise SystemExit(f"manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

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
