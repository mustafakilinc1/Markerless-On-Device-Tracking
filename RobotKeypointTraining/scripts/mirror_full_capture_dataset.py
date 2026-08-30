"""Horizontally mirror schema-v2 full-frame captures and their labels in place.

The operation is resumable. Each replacement is journaled before and after the
atomic rename, so rerunning after interruption will not mirror a completed file
twice.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from PIL import Image


def load_journal(path: Path) -> dict[str, str]:
    states: dict[str, str] = {}
    if not path.exists():
        return states
    for line in path.read_text(encoding="utf-8").splitlines():
        state, relative = line.split("\t", 1)
        states[relative] = state
    return states


def journal(handle, state: str, relative: str) -> None:
    handle.write(f"{state}\t{relative}\n")
    handle.flush()
    os.fsync(handle.fileno())


def recover_ready(root: Path, states: dict[str, str], handle) -> None:
    for relative, state in list(states.items()):
        if state != "READY":
            continue
        target = root / relative
        temporary = target.with_name(target.name + ".mirror-tmp")
        if temporary.exists():
            os.replace(temporary, target)
        # If the temporary file is absent, the atomic replacement completed and
        # only the trailing DONE record was interrupted.
        journal(handle, "DONE", relative)
        states[relative] = "DONE"


def mirror_jpeg(
    root: Path, path: Path, states: dict[str, str], handle, transpose_method: int
) -> None:
    relative = path.relative_to(root).as_posix()
    if states.get(relative) == "DONE":
        return
    temporary = path.with_name(path.name + ".mirror-tmp")
    with Image.open(path) as image:
        mirrored = image.transpose(transpose_method)
        # Transpose returns a new image without the source format marker. Pillow
        # needs this marker to honor quality/subsampling="keep" for JPEG input.
        mirrored.format = image.format
        save_args = {"format": "JPEG", "quality": "keep", "subsampling": "keep"}
        if image.info.get("exif"):
            save_args["exif"] = image.info["exif"]
        if image.info.get("icc_profile"):
            save_args["icc_profile"] = image.info["icc_profile"]
        mirrored.save(temporary, **save_args)
    journal(handle, "READY", relative)
    states[relative] = "READY"
    os.replace(temporary, path)
    journal(handle, "DONE", relative)
    states[relative] = "DONE"


def transform_label(payload: dict, path: Path, axis: str) -> dict:
    width = int(payload["image_width"])
    height = int(payload["image_height"])
    if width <= 0 or height <= 0:
        raise ValueError(f"invalid dimensions in {path}: {width}x{height}")

    for keypoint in payload["keypoints"]:
        x = keypoint["x"]
        y = keypoint["y"]
        if keypoint.get("visible", True) and not (0 <= x < width and 0 <= y < height):
            raise ValueError(f"out-of-bounds keypoint in {path}: ({x}, {y})")
        if axis == "horizontal":
            keypoint["x"] = width - 1 - x
        else:
            keypoint["y"] = height - 1 - y

    crop = payload.get("crop_rect")
    if crop:
        x = crop["x"]
        y = crop["y"]
        crop_width = crop["width"]
        crop_height = crop["height"]
        if (
            x < 0
            or y < 0
            or crop_width < 0
            or crop_height < 0
            or x + crop_width > width
            or y + crop_height > height
        ):
            raise ValueError(f"invalid crop_rect in {path}: {crop}")
        if axis == "horizontal":
            crop["x"] = width - x - crop_width
        else:
            crop["y"] = height - y - crop_height

    intrinsics = payload.get("intrinsics")
    if intrinsics:
        intrinsic_width = int(intrinsics.get("width", width))
        intrinsic_height = int(intrinsics.get("height", height))
        if intrinsic_width != width or intrinsic_height != height:
            raise ValueError(
                f"intrinsic/image size mismatch in {path}: "
                f"{intrinsic_width}x{intrinsic_height} != {width}x{height}"
            )
        focal_key = "fx" if axis == "horizontal" else "fy"
        center_key = "cx" if axis == "horizontal" else "cy"
        extent = width if axis == "horizontal" else height
        focal = float(intrinsics[focal_key])
        if focal <= 0:
            raise ValueError(
                f"label may already be {axis}-mirrored ({focal_key}={focal}) in {path}"
            )
        intrinsics[focal_key] = -focal
        intrinsics[center_key] = extent - 1 - float(intrinsics[center_key])

    payload["image_transform"] = {
        "horizontal_mirror": axis == "horizontal",
        "vertical_mirror": axis == "vertical",
        "pixel_mapping": (
            "x' = image_width - 1 - x; y' = y"
            if axis == "horizontal"
            else "x' = x; y' = image_height - 1 - y"
        ),
    }
    return payload


def mirror_label(root: Path, path: Path, states: dict[str, str], handle, axis: str) -> None:
    relative = path.relative_to(root).as_posix()
    if states.get(relative) == "DONE":
        return
    temporary = path.with_name(path.name + ".mirror-tmp")
    payload = json.loads(path.read_text(encoding="utf-8"))
    transformed = transform_label(payload, path, axis)
    temporary.write_text(json.dumps(transformed, indent=4) + "\n", encoding="utf-8")
    journal(handle, "READY", relative)
    states[relative] = "READY"
    os.replace(temporary, path)
    journal(handle, "DONE", relative)
    states[relative] = "DONE"


def validate(root: Path) -> tuple[list[Path], list[Path], list[Path]]:
    images = sorted((root / "images").glob("real_*.jpg"))
    labels = sorted((root / "labels").glob("real_*.json"))
    qa_images = sorted((root / "qa").glob("qa_*.jpg"))
    if not images or len(images) != len(labels):
        raise ValueError(f"expected matching images and labels, got {len(images)} and {len(labels)}")
    image_stems = {path.stem for path in images}
    label_stems = {path.stem for path in labels}
    if image_stems != label_stems:
        raise ValueError("image/label filename sets do not match")
    return images, labels, qa_images


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--axis", choices=("horizontal", "vertical"), default="horizontal")
    parser.add_argument(
        "--repair-images-only",
        action="store_true",
        help="Mirror full-frame and QA images while preserving already-transformed labels.",
    )
    args = parser.parse_args()
    root = args.dataset.resolve()
    axis = args.axis
    marker = root / f"{axis}_mirror_applied.json"
    repair_marker = root / f"{axis}_image_orientation_repair_applied.json"
    if args.repair_images_only and repair_marker.exists():
        raise SystemExit(f"image-only repair already marked as applied: {repair_marker}")
    if marker.exists() and not args.repair_images_only:
        raise SystemExit(f"dataset already marked as {axis}-mirrored: {marker}")

    images, labels, qa_images = validate(root)
    journal_path = root / (
        f".{axis}_image_orientation_repair_journal.tsv"
        if args.repair_images_only
        else f".{axis}_mirror_journal.tsv"
    )
    states = load_journal(journal_path)
    transpose_method = (
        Image.Transpose.FLIP_LEFT_RIGHT
        if axis == "horizontal"
        else Image.Transpose.FLIP_TOP_BOTTOM
    )
    with journal_path.open("a", encoding="utf-8", newline="\n") as handle:
        recover_ready(root, states, handle)
        for path in images:
            mirror_jpeg(root, path, states, handle, transpose_method)
        for path in qa_images:
            mirror_jpeg(root, path, states, handle, transpose_method)
        if not args.repair_images_only:
            for path in labels:
                mirror_label(root, path, states, handle, axis)

    if args.repair_images_only:
        repair_marker.write_text(
            json.dumps(
                {
                    "operation": f"{axis}_image_orientation_repair",
                    "pixel_mapping": (
                        "x' = image_width - 1 - x; y' = y"
                        if axis == "horizontal"
                        else "x' = x; y' = image_height - 1 - y"
                    ),
                    "images": len(images),
                    "qa_images": len(qa_images),
                    "labels_updated": 0,
                    "reason": "pixels were out of sync with already-mirrored labels",
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        journal_path.unlink()
        print(
            f"{axis.title()}-mirrored {len(images)} images and {len(qa_images)} QA images; "
            "labels were preserved"
        )
        return

    # Re-open every label and verify transformed image-space geometry.
    for path in labels:
        payload = json.loads(path.read_text(encoding="utf-8"))
        width = int(payload["image_width"])
        height = int(payload["image_height"])
        for keypoint in payload["keypoints"]:
            if keypoint.get("visible", True) and not (
                0 <= keypoint["x"] < width and 0 <= keypoint["y"] < height
            ):
                raise ValueError(f"transformed keypoint out of bounds in {path}")
        crop = payload.get("crop_rect")
        if crop and not (0 <= crop["x"] <= width - crop["width"]):
            raise ValueError(f"transformed crop_rect out of bounds in {path}")
        focal_key = "fx" if axis == "horizontal" else "fy"
        if payload.get("intrinsics") and payload["intrinsics"][focal_key] >= 0:
            raise ValueError(f"transformed {focal_key} is not negative in {path}")

    pixel_mapping = (
        "x' = image_width - 1 - x; y' = y"
        if axis == "horizontal"
        else "x' = x; y' = image_height - 1 - y"
    )
    coordinate_field = "keypoints[].x" if axis == "horizontal" else "keypoints[].y"
    crop_field = "crop_rect.x" if axis == "horizontal" else "crop_rect.y"
    focal_field = "intrinsics.fx" if axis == "horizontal" else "intrinsics.fy"
    center_field = "intrinsics.cx" if axis == "horizontal" else "intrinsics.cy"
    marker.write_text(
        json.dumps(
            {
                "operation": f"{axis}_mirror",
                "pixel_mapping": pixel_mapping,
                "images": len(images),
                "labels": len(labels),
                "qa_images": len(qa_images),
                "label_fields_updated": [coordinate_field, crop_field, focal_field, center_field],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    journal_path.unlink()
    print(
        f"{axis.title()}-mirrored {len(images)} images, {len(qa_images)} QA images, "
        f"and {len(labels)} labels"
    )


if __name__ == "__main__":
    main()
