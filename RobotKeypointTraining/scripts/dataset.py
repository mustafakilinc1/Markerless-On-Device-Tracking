"""
KeypointHeatmapDataset (synthetic) and RealCropDataset (device captures).

Both produce input tensors (192x192x3) and target heatmaps (48x48xK). With
return_dict=True a sample is a dict carrying everything the 10/14 losses need:

    image (3,S,S) | heatmaps (K,H,H) | keypoints (K,2) in the DSNT [-1,1] frame |
    visible (K,) | angle () (deg/180) | view (VIEW_DIM,) | is_real ()

`keypoints` is the label's own sub-pixel position in the heatmap grid and is used
directly as the coordinate target. The old target, soft-argmax of the rendered
Gaussian, was biased wherever the border clipped the Gaussian, and was the CROP CENTRE
for a hidden keypoint's all-zero heatmap.

Without return_dict the legacy tuples are returned unchanged, so evaluate.py and the
analysis scripts keep working.

Augmentation lives in augment.py: rotation with correctly-signed keypoints, wide camera
realism ranges, motion blur.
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

import augment as augment_mod
import view_features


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


def keypoint_to_norm(px: float, input_size: int, heatmap_size: int) -> float:
    """Model-input pixel -> the DSNT [-1, 1] frame (heatmap cell j sits at -1 + 2j/(H-1))."""
    return (px * heatmap_size / input_size) / (heatmap_size - 1) * 2.0 - 1.0


def build_heatmaps(keypoints, num_keypoints: int, size: int, sigma: float) -> torch.Tensor:
    """K Gaussian blobs at heatmap-space positions; hidden keypoints get an all-zero map
    (no false peak — the presence head and the masked losses handle them)."""
    hm = np.zeros((num_keypoints, size, size), dtype=np.float32)
    yy, xx = np.mgrid[0:size, 0:size]
    for k, (cx, cy, visible) in enumerate(keypoints):
        if not visible:
            continue
        hm[k] = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2.0 * sigma * sigma))
    return torch.from_numpy(hm)


class _SampleBuilder:
    """Shared tail of __getitem__: keypoints in model-input pixels -> targets."""

    def _targets(self, kps_in, view, augmenting):
        S, H = self.input_size, self.heatmap_size
        vis = [bool(v) and 0.0 <= x < S and 0.0 <= y < S for x, y, v in kps_in]
        hm_pts = [(x * H / S, y * H / S, v) for (x, y, _), v in zip(kps_in, vis)]
        heatmaps = build_heatmaps(hm_pts, self.num_keypoints, H, self.heatmap_sigma)
        kp_norm = torch.tensor([[keypoint_to_norm(x, S, H), keypoint_to_norm(y, S, H)]
                                for x, y, _ in kps_in], dtype=torch.float32)
        # Hidden keypoints keep their (possibly off-crop) coordinate; every loss masks
        # them, but clamp so a far-away value cannot produce inf/NaN under AMP.
        kp_norm = kp_norm.clamp(-4.0, 4.0)
        vis_t = torch.tensor(vis, dtype=torch.float32)

        v = np.zeros(self.view_dim, dtype=np.float32)
        if self.view_dim and view is not None and not (
                augmenting and random.random() < self.view_dropout):
            v = view[: self.view_dim].astype(np.float32)
        return heatmaps, kp_norm, vis_t, torch.from_numpy(np.ascontiguousarray(v))


class KeypointHeatmapDataset(_SampleBuilder, Dataset):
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
        return_dict: bool = False,
        view_dim: int = 0,
        view_dropout: float = 0.15,
        augment_config=None,
        photometric_strength: float = 1.0,
    ):
        """
        Args:
            data_root:    Path to folder containing 'images/' and 'labels/' (and 'masks/').
            split:        'train' or 'val'.
            augment:      Enable data augmentation (train only).
            return_angle: Legacy tuple mode: also return hinge_angle_degrees / 180.
            return_dict:  Return the dict sample described in the module docstring.
            view_dim:     Length of the view vector to return (0 = none).
            view_dropout: Training-time probability of zeroing the view vector, so the
                          model keeps working before the arm is aligned.
        """
        super().__init__()
        self.data_root = Path(data_root)
        self.split = split
        self.input_size = input_size
        self.heatmap_size = heatmap_size
        self.heatmap_sigma = heatmap_sigma
        self.augment = augment and (split == "train")
        self.return_angle = return_angle
        self.return_dict = return_dict
        self.view_dim = view_dim
        self.view_dropout = view_dropout
        self.aug_cfg = augment_config if isinstance(augment_config, augment_mod.AugmentConfig) \
            else augment_mod.AugmentConfig.from_dict(augment_config)
        self.photometric_strength = photometric_strength

        img_dir = self.data_root / "images"
        lbl_dir = self.data_root / "labels"
        self.mask_dir = self.data_root / "masks"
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
        img = Image.open(self.data_root / "images" / f"{stem}.png").convert("RGB")
        with open(self.data_root / "labels" / f"{stem}.json") as f:
            meta = json.load(f)

        # Labels are in the coordinates of the stored image (image_width/height); scale
        # them with the image instead of assuming it is already input_size.
        label_w = float(meta.get("image_width", img.size[0]) or img.size[0])
        label_h = float(meta.get("image_height", img.size[1]) or img.size[1])
        kps = [(float(kp["x"]), float(kp["y"]), bool(kp.get("visible", True)))
               for kp in meta["keypoints"]]
        view = view_features.from_label(meta) if self.view_dim else None

        if self.augment:
            cfg = self.aug_cfg
            # Forearm-only motion blur about the hinge (needs the mask, tip and hinge).
            if (random.random() < cfg.p_arm_blur * self.photometric_strength
                    and len(kps) >= 3 and kps[0][2] and kps[2][2]):
                mask_path = self.mask_dir / str(meta.get("foreground_mask_file") or f"{stem}.png")
                if mask_path.exists():
                    mask = Image.open(mask_path)
                    if mask.size == img.size:
                        img = augment_mod.arm_motion_blur(
                            img, mask, kps[2][:2], kps[0][:2],
                            random.uniform(*cfg.arm_blur_deg))

            rot = random.uniform(-cfg.rotation_deg, cfg.rotation_deg)
            if abs(rot) > 0.5:
                img, kps, _ = augment_mod.rotate_with_keypoints(img, kps, rot)
                if view is not None:
                    view = view_features.apply_image_rotation(view, rot)

        sx, sy = self.input_size / label_w, self.input_size / label_h
        if img.size != (self.input_size, self.input_size):
            img = img.resize((self.input_size, self.input_size), Image.BILINEAR)
        kps_in = [(x * sx, y * sy, v) for x, y, v in kps]

        img_tensor = T.functional.to_tensor(img)
        if self.augment:
            img_tensor = augment_mod.photometric(img_tensor, self.aug_cfg, self.photometric_strength)
        img_tensor = self.normalize(img_tensor)

        heatmaps, kp_norm, vis, view_t = self._targets(kps_in, view, self.augment)
        angle_norm = float(meta.get("hinge_angle_degrees", 0.0)) / 180.0

        if self.return_dict:
            return {"image": img_tensor, "heatmaps": heatmaps, "keypoints": kp_norm,
                    "visible": vis, "angle": torch.tensor(angle_norm, dtype=torch.float32),
                    "view": view_t, "is_real": torch.tensor(0.0)}
        if self.return_angle:
            return img_tensor, heatmaps, torch.tensor(angle_norm, dtype=torch.float32)
        return img_tensor, heatmaps

    def _build_heatmaps(self, keypoints):
        """Kept for callers of the old private API."""
        return build_heatmaps(keypoints, self.num_keypoints, self.heatmap_size, self.heatmap_sigma)


# --- Real captures -------------------------------------------------------------------

def _holdout_seed():
    """rkt_config.HOLDOUT_SEED — imported lazily so dataset.py has no config side effects."""
    import rkt_config
    return rkt_config.HOLDOUT_SEED


class RealCropDataset(_SampleBuilder, Dataset):
    """Loads legacy crops or schema-v2 full frames and their keypoints.

    split="train" | "val" | "test". The test slice is carved off first under
    HOLDOUT_SEED and is never returned by train/val, so a model can be scored on
    frames no fine-tune run has ever selected against.
    """

    # Frames of one session closer than this are treated as one split group.
    GROUP_WINDOW_S = 10.0

    def __init__(self, real_root, split="train", train_ratio=0.8,
                 test_frac=0.15,
                 input_size=192, heatmap_size=48,
                 heatmap_sigma=1.5, augment=True,
                 return_periphery=False, return_angle=False,
                 return_dict=False, view_dim=0, view_dropout=0.15,
                 augment_config=None, photometric_strength=0.35,
                 crop_override=None, crop_pairs=False):
        """
        crop_pairs: with return_dict and augment (train split), each sample also carries
            image2/view2, the same full frame re-cropped at an independent random size and
            position, plus pair_valid (0 when the frame cannot be re-cropped). Used by the
            crop-scale consistency loss.
        crop_override: None keeps each label's recorded crop_rect. "full", ("pad", p) or
            ("aligned", p) replaces it with a deterministic square around the keypoints
            (augment.fixed_square_crop; "aligned" also rotates it forearm-up) and recomputes
            the view vector, for scoring a model on crops other than the ones its data was
            recorded with. Full-frame (schema-v2) captures only; legacy pre-cropped images
            are left as they are.
            "arc" and ("tracked", p) use the headset's own crop rule instead (runtime_crop):
            the ArcCropSolver arc crop over the session's hinge range, or the tracked
            window true angle +- 15 deg at padding p. ("tracked", p, e) centres that
            window on the true angle plus a fixed per-frame offset in U(+-e), the
            headset's prior error.
        Training-time random re-cropping is configured in the augment block (p_recrop,
        p_recrop_align, p_recrop_runtime ...).
        """
        super().__init__()
        self.crop_override = crop_override
        self.crop_pairs = crop_pairs
        self._session_crops = None
        self.real_root = Path(real_root)
        self.labels_dir = self.real_root / "labels"
        self.input_size = input_size
        self.heatmap_size = heatmap_size
        self.heatmap_sigma = heatmap_sigma
        self.augment = augment and (split == "train")
        self.return_periphery = return_periphery
        self.return_angle = return_angle
        self.return_dict = return_dict
        self.view_dim = view_dim
        self.view_dropout = view_dropout
        self.aug_cfg = augment_config if isinstance(augment_config, augment_mod.AugmentConfig) \
            else augment_mod.AugmentConfig.from_dict(augment_config)
        self.photometric_strength = photometric_strength
        self.normalize = T.Normalize(mean=[0.45, 0.45, 0.45], std=[0.22, 0.22, 0.22])

        # Images sit either at the root or under images/. Schema-v2 captures are
        # full-frame JPEGs and carry the exact runtime crop in label["crop_rect"].
        self.images_dir = self.real_root
        extensions = {".png", ".jpg", ".jpeg"}
        found = sorted(
            p for p in self.real_root.glob("real_*.*")
            if p.suffix.lower() in extensions
        )
        if not found and (self.real_root / "images").is_dir():
            self.images_dir = self.real_root / "images"
            found = sorted(
                p for p in self.images_dir.glob("real_*.*")
                if p.suffix.lower() in extensions
            )
        self.image_paths = {p.stem: p for p in found}

        all_samples = [p.stem for p in found if (self.labels_dir / f"{p.stem}.json").exists()]
        if not all_samples:
            raise FileNotFoundError(
                f"No labeled real captures under {self.real_root}. Expected real_*.png/jpg "
                f"at the root or in images/, each with a matching labels/<stem>.json. "
                f"Found {len(found)} image(s), "
                f"{len(list(self.labels_dir.glob('*.json'))) if self.labels_dir.is_dir() else 0} label(s)."
            )

        # Frozen holdout, carved before anything else and under its own seed so that
        # changing train_ratio later cannot leak a test frame into training.
        ordered = sorted(all_samples)
        groups = self._time_groups(ordered)
        if groups is None:
            # Legacy frame-level split. Kept bit-for-bit for datasets whose labels carry
            # no capture_session (v003 and earlier) so their frozen holdout never moves.
            rng = np.random.RandomState(_holdout_seed())
            perm = rng.permutation(len(ordered))
            n_test = int(len(ordered) * test_frac)
            test_ids = {ordered[i] for i in perm[:n_test]}

            if split == "test":
                self.samples = [s for s in ordered if s in test_ids]
            else:
                pool = [s for s in ordered if s not in test_ids]
                rng2 = np.random.RandomState(42)
                rng2.shuffle(pool)
                n_train = int(len(pool) * train_ratio)
                self.samples = pool[:n_train] if split == "train" else pool[n_train:]
        else:
            # Captured at 10 Hz, neighbouring frames are near-duplicates; a frame-level
            # split puts them on both sides and val/test then score memorisation. Split
            # whole time windows of a session instead (same seeds, same quotas).
            names = sorted(groups)
            np.random.RandomState(_holdout_seed()).shuffle(names)
            n_test = int(len(ordered) * test_frac)
            test_ids, i = set(), 0
            while len(test_ids) < n_test and i < len(names):
                test_ids.update(groups[names[i]]); i += 1
            rest = names[i:]
            np.random.RandomState(42).shuffle(rest)
            n_train = int((len(ordered) - len(test_ids)) * train_ratio)
            train_ids = []
            for name in rest:
                if len(train_ids) >= n_train:
                    break
                train_ids.extend(groups[name])
            train_set = set(train_ids)
            if split == "test":
                self.samples = [s for s in ordered if s in test_ids]
            elif split == "train":
                self.samples = [s for s in ordered if s in train_set]
            else:
                self.samples = [s for s in ordered if s not in test_ids and s not in train_set]
            if split == "train":
                print(f"[RealDataset] grouped split: {len(groups)} windows of "
                      f"{self.GROUP_WINDOW_S:.0f} s across sessions")

        # Read K from any labeled frame, not from self.samples — a split can legitimately
        # be empty (tiny capture set) and K must still be known.
        with open(self.labels_dir / f"{ordered[0]}.json") as f:
            self.num_keypoints = len(json.load(f)["keypoints"])

        print(f"[RealDataset] {split}: {len(self.samples)} samples "
              f"(of {len(ordered)} labeled, {len(test_ids)} held out)")

    @staticmethod
    def _is_runtime_spec(spec):
        return spec == "arc" or (isinstance(spec, (tuple, list)) and len(spec) in (2, 3)
                                 and spec[0] == "tracked")

    def _session_crop(self, meta):
        import runtime_crop
        if self._session_crops is None:
            self._session_crops = runtime_crop.SessionCrops(self.real_root)
        return self._session_crops.get(meta.get("capture_session", ""))

    def _runtime_override(self, meta, spec, stem=""):
        import runtime_crop
        sc = self._session_crop(meta)
        if spec == "arc":
            return runtime_crop.runtime_crop(meta, sc)
        centre = float(meta.get("hinge_angle_degrees", 0.0))
        if len(spec) == 3 and spec[2]:
            # Noisy prior, as on the headset: a fixed per-frame offset U(+-err) so every
            # model is scored on the same crops.
            centre += runtime_crop.frame_offset(stem, float(spec[2]))
        return runtime_crop.tracked_crop(meta, sc, centre, 15.0, float(spec[1]))

    def _runtime_sample(self, meta):
        import runtime_crop
        return runtime_crop.sample_runtime_crop(meta, self._session_crop(meta), self.aug_cfg)

    def _time_groups(self, stems):
        """{group: [stems]} by (capture_session, timestamp window), or None when any label
        lacks capture_session — those datasets keep the legacy frame-level split."""
        groups = {}
        for stem in stems:
            with open(self.labels_dir / f"{stem}.json") as f:
                meta = json.load(f)
            session = meta.get("capture_session")
            if not isinstance(session, str) or not session.strip():
                return None
            window = int(float(meta.get("timestamp", 0.0)) // self.GROUP_WINDOW_S)
            groups.setdefault(f"{session}:{window}", []).append(stem)
        return groups

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        stem = self.samples[idx]
        with open(self.labels_dir / f"{stem}.json") as f:
            meta = json.load(f)

        img_full = Image.open(self.image_paths[stem]).convert("RGB")
        source_w, source_h = img_full.size
        label_w = int(meta.get("image_width", source_w))
        label_h = int(meta.get("image_height", source_h))
        if (label_w, label_h) != (source_w, source_h):
            raise ValueError(
                f"Image/label dimensions disagree for {stem}: "
                f"image={source_w}x{source_h}, label={label_w}x{label_h}"
            )

        img_tensor, kps_in, kps_crop, view, crop_w, crop_h, _ = self._render(stem, meta, img_full)

        heatmaps, kp_norm, vis, view_t = self._targets(kps_in, view, self.augment)
        angle_norm = float(meta.get("hinge_angle_degrees", 0.0)) / 180.0
        angle_tensor = torch.tensor(angle_norm, dtype=torch.float32)

        if self.return_dict:
            sample = {"image": img_tensor, "heatmaps": heatmaps, "keypoints": kp_norm,
                      "visible": vis, "angle": angle_tensor, "view": view_t,
                      "is_real": torch.tensor(1.0)}
            if self.crop_pairs and self.augment:
                # A second, independently re-cropped copy of the same frame for the
                # crop-scale consistency loss (training_common.crop_consistency_loss):
                # same arm, same BLE angle, different apparent size and crop_w/fx, so
                # any angle difference between the two is the crop-scale shortcut.
                img2, kps_in2, _, view2, _, _, recropped = self._render(
                    stem, meta, img_full, force_recrop=True)
                _, _, _, view2_t = self._targets(kps_in2, view2, self.augment)
                sample.update({"image2": img2, "view2": view2_t,
                               "pair_valid": torch.tensor(1.0 if recropped else 0.0)})
            return sample

        if self.return_periphery:
            visible = vis.bool()
            visible_points = [(kx, ky) for kx, ky, kv in kps_crop if kv]
            periphery_band = -1
            if visible_points:
                xs, ys = zip(*visible_points)
                bbox_cx = (min(xs) + max(xs)) * 0.5
                bbox_cy = (min(ys) + max(ys)) * 0.5
                radius = np.hypot(
                    (bbox_cx - crop_w * 0.5) / max(crop_w * 0.5, 1.0),
                    (bbox_cy - crop_h * 0.5) / max(crop_h * 0.5, 1.0),
                )
                periphery_band = 0 if radius < 0.3 else (1 if radius < 0.7 else 2)
            if self.return_angle:
                return img_tensor, heatmaps, torch.tensor(periphery_band), visible, angle_tensor
            return img_tensor, heatmaps, torch.tensor(periphery_band), visible

        if self.return_angle:
            return img_tensor, heatmaps, angle_tensor
        return img_tensor, heatmaps

    def _render(self, stem, meta, img, force_recrop=False):
        """Crop, resize and normalise one frame. Returns (image tensor, keypoints in
        model-input pixels, keypoints in crop pixels, view vector, crop_w, crop_h,
        re-cropped?). force_recrop draws a fresh random square (no rotation) whenever the
        image is a full frame, regardless of p_recrop; it is how the consistency pair is
        made."""
        source_w, source_h = img.size
        recropped = False
        crop = meta.get("crop_rect")
        crop_rot = 0.0      # counter-clockwise rotation of the crop about its centre, deg
        if crop and crop.get("width", 0) > 0 and crop.get("height", 0) > 0:
            crop_x, crop_y = int(crop["x"]), int(crop["y"])
            crop_w, crop_h = int(crop["width"]), int(crop["height"])
            if not (0 <= crop_x < source_w and 0 <= crop_y < source_h and
                    crop_x + crop_w <= source_w and crop_y + crop_h <= source_h):
                raise ValueError(f"Invalid crop_rect for {stem}: {crop}")

            # Re-crop the full frame: deterministically for evaluation, or at random in
            # training so crop scale and position carry no information about the angle.
            # The label and the view vector follow the new rectangle.
            new_crop = None
            if crop_w < source_w or crop_h < source_h:      # the image is a full frame
                kps_full = [(float(kp["x"]), float(kp["y"]), bool(kp.get("visible", True)))
                            for kp in meta["keypoints"]]
                align = False
                if self.crop_override is not None:
                    if self._is_runtime_spec(self.crop_override):
                        new_crop = self._runtime_override(meta, self.crop_override, stem)
                    else:
                        new_crop = augment_mod.fixed_square_crop(
                            kps_full, source_w, source_h, self.crop_override)
                        align = (isinstance(self.crop_override, (tuple, list))
                                 and self.crop_override[0] == "aligned")
                elif force_recrop:
                    new_crop = augment_mod.sample_square_crop(
                        kps_full, source_w, source_h, self.aug_cfg)
                elif self.augment and random.random() < self.aug_cfg.p_recrop:
                    if random.random() < self.aug_cfg.p_recrop_runtime:
                        new_crop = self._runtime_sample(meta)      # unrotated, as the runtime
                    if new_crop is None:
                        new_crop = augment_mod.sample_square_crop(
                            kps_full, source_w, source_h, self.aug_cfg)
                        align = random.random() < self.aug_cfg.p_recrop_align
                if new_crop is not None and align:
                    up = augment_mod.forearm_up_rotation_deg(kps_full)
                    if up is not None:
                        jitter = (0.0 if self.crop_override is not None else
                                  random.uniform(-1.0, 1.0) * self.aug_cfg.recrop_align_jitter_deg)
                        crop_rot = up + jitter
            if new_crop is not None:
                recropped = True
                crop_x, crop_y, crop_w = new_crop
                crop_h = crop_w
                meta = dict(meta)
                meta["crop_rect"] = {"x": crop_x, "y": crop_y, "width": crop_w, "height": crop_h}
            if crop_rot:
                img = augment_mod.rotated_square_crop(img, crop_x, crop_y, crop_w, crop_rot)
            else:
                img = img.crop((crop_x, crop_y, crop_x + crop_w, crop_y + crop_h))
        else:
            crop_x = crop_y = 0
            crop_w, crop_h = source_w, source_h

        kps_crop = [(float(kp["x"]) - crop_x, float(kp["y"]) - crop_y, bool(kp.get("visible", True)))
                    for kp in meta["keypoints"]]
        if crop_rot:
            kps_crop = augment_mod.rotate_points(kps_crop, crop_w / 2.0, crop_h / 2.0, crop_rot)
        kps_crop = [(kx, ky, vis and 0.0 <= kx < crop_w and 0.0 <= ky < crop_h)
                    for kx, ky, vis in kps_crop]

        img = img.resize((self.input_size, self.input_size), Image.BILINEAR)
        kps_in = [(x * self.input_size / crop_w, y * self.input_size / crop_h, v)
                  for x, y, v in kps_crop]
        view = view_features.from_label(meta) if self.view_dim else None
        if view is not None and crop_rot:
            # The crop rotated about its own centre: the ray is unchanged, the up axis rolls.
            view = view_features.apply_image_rotation(view, crop_rot)

        # No rotation on real frames: they already are the runtime crop. Mild camera
        # realism only (photometric_strength ~0.35).
        img_tensor = T.functional.to_tensor(img)
        if self.augment:
            img_tensor = augment_mod.photometric(img_tensor, self.aug_cfg, self.photometric_strength)
        img_tensor = self.normalize(img_tensor)
        return img_tensor, kps_in, kps_crop, view, crop_w, crop_h, recropped

    def _build_heatmaps(self, keypoints):
        return build_heatmaps(keypoints, self.num_keypoints, self.heatmap_size, self.heatmap_sigma)
