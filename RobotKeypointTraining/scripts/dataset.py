"""
KeypointHeatmapDataset — loads PNG images + JSON labels, produces
input tensors (192x192x3) and target heatmaps (48x48xK).

Labels: JSON files with keypoint pixel coordinates.
Heatmaps: 48x48 Gaussian blobs centred at each keypoint (sigma=2 px in heatmap space).

Augmentation: brightness/contrast, small rotation (±10°) with matching
keypoint transform, Gaussian blur + additive noise for passthrough realism.
"""

import json
import os
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms as T


def group_key_for_label(meta: dict, stem: str) -> str:
    """Return the split-group key for one label.

    Frames sharing a key are near-duplicates of each other and MUST NOT be split
    across train and val. Precedence:

      1. synthetic_augmentation.session_id   — written by the Unity generator (v004+)
      2. synthetic_augmentation.empirical_reference_stem — v003 and earlier
      3. source "synthetic_empirical:<stem>" — oldest synthetic labels
      4. capture_session / session_id at top level — real captures
      5. the frame's own stem — genuinely independent sample, its own group
    """
    aug = meta.get("synthetic_augmentation") or {}

    session_id = (aug.get("session_id") or "").strip()
    if session_id:
        return session_id

    ref_stem = (aug.get("empirical_reference_stem") or "").strip()
    if ref_stem:
        return f"ref:{ref_stem}"

    source = (meta.get("source") or "").strip()
    if source.startswith("synthetic_empirical:"):
        replayed = source.split(":", 1)[1].strip()
        if replayed:
            return f"ref:{replayed}"

    for field in ("capture_session", "session_id"):
        value = (meta.get(field) or "").strip() if isinstance(meta.get(field), str) else ""
        if value:
            return f"session:{value}"

    return f"frame:{stem}"


def _group_split(stems, lbl_dir: Path, split: str, train_ratio: float, seed: int = 42):
    """Deterministic train/val split that never splits a group of near-duplicates.

    WHY THIS EXISTS
    ---------------
    The previous split was `random.Random(42).shuffle(stems)` over FRAMES. The
    synthetic generator replays at most `maxEmpiricalSamples` (10,000) real camera
    poses across a 100k render batch — roughly 10 near-duplicate renders per
    reference pose, and ~50 for a 500k batch. A frame-level 90/10 split therefore
    put near-duplicates of essentially every validation frame into training, so the
    validation score measured memorisation, not generalisation.

    That is not a theoretical concern: it is the instrument that certified a
    training set covering 34 deg of a 132 deg operating range at 4.36 deg val MAE
    and 94.3% PCK@5, while the same model missed by 22.6 deg against BLE truth on
    device. Re-scoring an existing run under this split is EXPECTED to drop val PCK
    materially. That drop is the protocol working, not a regression.

    Groups are assigned to the train side until the train quota is filled, in a
    seeded-shuffled group order, so the split is deterministic and stable across
    the train and val constructions of the same dataset.
    """
    # Reading one JSON per frame costs a full pass over the label directory —
    # minutes for a 500k batch on cluster storage, and train.py builds both the
    # train and the val dataset. Cache the stem→group mapping next to the labels,
    # invalidated on frame count. Failure to write the cache is not fatal.
    cache_path = lbl_dir.parent / ".split_groups.json"
    cache_valid_for = {"n_frames": len(stems), "version": 1}
    keys: dict[str, str] | None = None
    missing = 0
    try:
        cached = json.loads(cache_path.read_text())
        if cached.get("valid_for") == cache_valid_for:
            keys = cached["keys"]
            missing = cached.get("labels_unreadable", 0)
    except (OSError, json.JSONDecodeError, KeyError, TypeError):
        keys = None

    if keys is None:
        keys = {}
        for stem in stems:
            try:
                with open(lbl_dir / f"{stem}.json") as f:
                    meta = json.load(f)
            except (OSError, json.JSONDecodeError):
                missing += 1
                meta = {}
            keys[stem] = group_key_for_label(meta, stem)
        try:
            cache_path.write_text(json.dumps(
                {"valid_for": cache_valid_for, "labels_unreadable": missing, "keys": keys}))
        except OSError:
            pass

    groups: dict[str, list[str]] = {}
    for stem in stems:
        groups.setdefault(keys.get(stem, f"frame:{stem}"), []).append(stem)

    group_names = sorted(groups)
    rng = random.Random(seed)
    rng.shuffle(group_names)

    n_target_train = int(len(stems) * train_ratio)
    train_stems, val_stems = [], []
    for name in group_names:
        if len(train_stems) < n_target_train:
            train_stems.extend(groups[name])
        else:
            val_stems.extend(groups[name])

    # A single group larger than the val quota would leave val empty. Fall back to
    # splitting the largest group only if there is no other way to populate val —
    # and say so loudly, because it reintroduces exactly the leakage this prevents.
    if not val_stems and len(stems) > 1:
        print("[Dataset] WARNING: every frame landed in one split group; falling back "
              "to a frame-level split. The validation score from this dataset is NOT "
              "trustworthy — check that labels carry session_id / "
              "empirical_reference_stem.")
        shuffled = sorted(stems)
        random.Random(seed).shuffle(shuffled)
        n_train = int(len(shuffled) * train_ratio)
        train_stems, val_stems = shuffled[:n_train], shuffled[n_train:]

    sizes = [len(v) for v in groups.values()]
    stats = {
        "n_groups": len(groups),
        "n_frames": len(stems),
        "max_group_size": max(sizes) if sizes else 0,
        "mean_group_size": (sum(sizes) / len(sizes)) if sizes else 0.0,
        "n_train": len(train_stems),
        "n_val": len(val_stems),
        "labels_unreadable": missing,
    }

    if split == "train":
        print(f"[Dataset] group split: {stats['n_groups']} groups over "
              f"{stats['n_frames']} frames "
              f"(mean {stats['mean_group_size']:.1f} frames/group, "
              f"max {stats['max_group_size']}) -> "
              f"{stats['n_train']} train / {stats['n_val']} val")
        if stats["max_group_size"] == 1:
            print("[Dataset] NOTE: every group has exactly one frame. Either this "
                  "dataset genuinely has no near-duplicates, or its labels are "
                  "missing session_id / empirical_reference_stem and the split has "
                  "silently degraded to a frame-level split.")

    return (train_stems if split == "train" else val_stems), stats


class KeypointHeatmapDataset(Dataset):
    def __init__(
        self,
        data_root: str,
        split: str = "train",
        train_ratio: float = 0.9,
        input_size: int = 192,
        heatmap_size: int = 48,
        heatmap_sigma: float = 2.0,
        augment: bool = True,
        return_angle: bool = False,
    ):
        """
        Args:
            data_root:    Path to folder containing 'images/' and 'labels/'.
            split:        'train' or 'val'.
            train_ratio:  Fraction of data for training (rest for validation).
            input_size:   Input image will be resized to (input_size, input_size).
            heatmap_size: Output heatmap width/height.
            heatmap_sigma: Sigma of the Gaussian blob drawn at each keypoint (px in heatmap space).
            augment:      Enable data augmentation (train only).
            return_angle: Also return the label's hinge_angle_degrees, normalized to
                          [-1, 1] via /180, as a third item. Opt-in so every existing
                          (img, heatmaps) caller keeps working unchanged.
        """
        super().__init__()
        self.data_root = Path(data_root)
        self.split = split
        self.input_size = input_size
        self.heatmap_size = heatmap_size
        self.heatmap_sigma = heatmap_sigma
        self.augment = augment and (split == "train")
        self.return_angle = return_angle

        # Collect image / label pairs
        img_dir = self.data_root / "images"
        lbl_dir = self.data_root / "labels"
        self.samples = sorted(
            [p.stem for p in img_dir.glob("*.png") if (lbl_dir / f"{p.stem}.json").exists()]
        )

        # Deterministic GROUP-WISE train/val split (see _group_split).
        self.samples, split_stats = _group_split(
            self.samples, lbl_dir, split=split, train_ratio=train_ratio, seed=42
        )
        self.split_stats = split_stats

        if not self.samples:
            raise RuntimeError(
                f"[Dataset] '{split}' split is empty for {self.data_root} "
                f"({split_stats['n_groups']} groups over {split_stats['n_frames']} frames). "
                f"With a group-wise split this happens when one group holds nearly every "
                f"frame — check that the labels carry distinct session_id values.")

        # Peek at one label to count keypoints
        with open(lbl_dir / f"{self.samples[0]}.json") as f:
            self.num_keypoints = len(json.load(f)["keypoints"])

        # Image normalisation (matches Unity KeypointDetector2D preprocessing)
        self.normalize = T.Normalize(mean=[0.45, 0.45, 0.45], std=[0.22, 0.22, 0.22])

        print(f"[Dataset] {split}: {len(self.samples)} samples, {self.num_keypoints} keypoints, "
              f"input={input_size}, heatmap={heatmap_size}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        stem = self.samples[idx]

        # --- load image ---
        img = Image.open(self.data_root / "images" / f"{stem}.png").convert("RGB")
        orig_w, orig_h = img.size

        # --- load labels ---
        with open(self.data_root / "labels" / f"{stem}.json") as f:
            meta = json.load(f)

        # Use recorded image dimensions from JSON (supersampled labels are stored at final output res)
        label_w = meta.get("image_width", orig_w)
        label_h = meta.get("image_height", orig_h)

        # Keep keypoints in image pixel space until after augment + resize
        kps_img = []
        for kp in meta["keypoints"]:
            kps_img.append((kp["x"], kp["y"], kp.get("visible", True)))

        # --- augment (training only) ---
        if self.augment:
            # Photometric jitter. Ranges are deliberately wide toward DARK:
            # measured real Quest passthrough crops have mean brightness ~0.22
            # (dim indoor scene) while raw synthetic frames average ~0.50.
            # brightness 0.35-1.25 x gamma 0.7-1.8 makes the synthetic
            # distribution span roughly 0.15-0.6 mean so the dim real domain
            # is inside the training distribution.
            brightness = random.uniform(0.35, 1.25)
            contrast = random.uniform(0.7, 1.3)
            gamma = random.uniform(0.7, 1.8)  # >1 darkens (out = in^gamma)
            img = T.functional.adjust_brightness(img, brightness)
            img = T.functional.adjust_contrast(img, contrast)
            img = T.functional.adjust_gamma(img, gamma)

            # Small rotation ±10° with matching keypoint transform.
            # Rotation applied in image pixel space (around image center) BEFORE
            # converting to heatmap coords — fixes previous bug where kps were
            # already in 0–48 space but rotated around the 0–192 center.
            rot_angle = random.uniform(-10.0, 10.0)
            if abs(rot_angle) > 0.5:
                cx = orig_w / 2.0
                cy = orig_h / 2.0
                cos_a = np.cos(np.radians(rot_angle))
                sin_a = np.sin(np.radians(rot_angle))
                for i, (kx, ky, vis) in enumerate(kps_img):
                    dx = kx - cx
                    dy = ky - cy
                    rx = dx * cos_a - dy * sin_a + cx
                    ry = dx * sin_a + dy * cos_a + cy
                    kps_img[i] = (rx, ry, vis)
                img = T.functional.rotate(img, rot_angle, fill=0)

        # --- resize and convert ---
        img = img.resize((self.input_size, self.input_size), Image.BILINEAR)
        img_tensor = T.functional.to_tensor(img)        # [0,1], CHW

        # --- passthrough-style blur + noise (after resize, before normalize) ---
        if self.augment:
            # Mild Gaussian blur (simulates Quest 3 passthrough optical softness)
            if random.random() < 0.7:
                kernel_size = random.choice([3, 5])
                img_tensor = T.functional.gaussian_blur(img_tensor, kernel_size=kernel_size)
            # Additive sensor noise (simulates low-light passthrough grain)
            if random.random() < 0.5:
                noise = torch.randn_like(img_tensor) * random.uniform(0.002, 0.008)
                img_tensor = (img_tensor + noise).clamp(0, 1)

        img_tensor = self.normalize(img_tensor)

        # --- convert keypoints to heatmap space (image px → heatmap px) ---
        scale_x = self.heatmap_size / self.input_size
        scale_y = self.heatmap_size / self.input_size
        kps = []
        for kx, ky, vis in kps_img:
            sx = kx * scale_x
            sy = ky * scale_y
            sx = max(0, min(self.heatmap_size - 1, sx))
            sy = max(0, min(self.heatmap_size - 1, sy))
            kps.append((sx, sy, vis))

        # --- build heatmaps ---
        heatmaps = self._build_heatmaps(kps)

        if self.return_angle:
            angle_norm = float(meta["hinge_angle_degrees"]) / 180.0
            angle_tensor = torch.tensor(angle_norm, dtype=torch.float32)
            return img_tensor, heatmaps, angle_tensor

        return img_tensor, heatmaps

    def _build_heatmaps(self, keypoints):
        """Create K heatmaps, each a Gaussian blob centred at the keypoint.
        Invisible keypoints (visible=False) produce a zero heatmap.
        """
        size = self.heatmap_size
        hm = np.zeros((self.num_keypoints, size, size), dtype=np.float32)

        # Pre-compute coordinate grid (in pixels)
        yy, xx = np.mgrid[0:size, 0:size]

        for k_idx, (cx, cy, visible) in enumerate(keypoints):
            if not visible:
                # Invisible keypoint — zero heatmap (no false peak)
                continue
            dx = xx - cx
            dy = yy - cy
            gauss = np.exp(-(dx * dx + dy * dy) / (2.0 * self.heatmap_sigma * self.heatmap_sigma))
            hm[k_idx] = gauss

        return torch.from_numpy(hm)
