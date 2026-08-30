"""
Fine-tune the synthetic-trained keypoint model on real-device forearm crops.

Usage:
    cd D:/Unity/RobotKeypointTraining
    .venv/Scripts/python.exe scripts/fine_tune.py datasets/real/v001  [--epochs 15] [--real-frac 0.3]

The real_captures/ directory may use either layout — both are accepted:
    real_*.png  +  labels/real_*.json            (flat)
    images/real_*.png  +  labels/real_*.json     (as written by the device)

The script:
    1. Loads the synthetic train+val datasets
    2. Splits the real dataset into train / val / frozen test (see FROZEN TEST below)
    3. Resumes from checkpoints/best.pth (or RKT_RESUME_FROM)
    4. Trains mixed batches at low LR (~1e-4); mix set by --real-frac
    5. Early-stops on real-val PCK@5
    6. Saves checkpoints/fine_tuned.pth within a structured iteration
    7. Exports artifacts/model.onnx with provenance

FROZEN TEST SPLIT
    real-val PCK@5 is the early-stopping metric, so it is a selected-on number and
    drifts optimistic as you run more fine-tunes against the same captures. A fixed
    fraction (--test-frac, default 0.15) is carved off first under a seed that never
    changes, and this script never loads it. Score it with scripts/evaluate.py, which
    is the only place the holdout is read.

Overridable per-run via RKT_CONFIG / RKT_RUN_DIR / RKT_RESUME_FROM — see rkt_config.py.
"""

import json
import os
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from PIL import Image
from torchvision import transforms as T

sys.path.insert(0, str(Path(__file__).resolve().parent))

from model import KeypointHeatmapNet, load_inference_weights
import rkt_config


# --- Config ---
cfg = rkt_config.load_config()

DATA_ROOT = rkt_config.dataset_root(cfg)
RUN_PATHS = rkt_config.run_paths(cfg)
RUN_DIR = RUN_PATHS.root
CHECKPOINT_DIR = RUN_PATHS.checkpoints
ARTIFACT_DIR = RUN_PATHS.artifacts
PLOTS_DIR = RUN_PATHS.plots

INPUT_SIZE = cfg.get("input_size", 192)
HEATMAP_SIZE = cfg.get("heatmap_size", 48)
HEATMAP_SIGMA = cfg.get("heatmap_sigma", 1.5)
# Total samples per step. The synthetic/real split within it is derived from
# --real-frac at runtime rather than fixed here.
BATCH_SIZE = cfg.get("batch_size", 16)
LEARNING_RATE = cfg.get("learning_rate", 1e-4)
POS_WEIGHT = cfg.get("pos_weight", 10.0)
# Per-keypoint loss weight, channel order (tip, mid, hinge). See train.py.
KEYPOINT_LOSS_WEIGHTS = cfg.get("keypoint_loss_weights", [1.0, 1.0, 2.0])
DSNT_LAMBDA = cfg.get("dsnt_lambda", 0.5)
BASE_CHANNELS = cfg.get("base_channels", 32)
EPOCHS = cfg.get("epochs", 20)
REAL_FRAC = cfg.get("real_frac", 0.5)
TEST_FRAC = cfg.get("test_frac", 0.15)
NUM_WORKERS = cfg.get("num_workers", 8)  # the 100k synthetic loader dominates epoch time
# Auxiliary supervision from labels' hinge_angle_degrees (real: BLE-sourced, synthetic:
# exact ground truth). 0.0 keeps this off — every existing config/run is unaffected
# unless a run explicitly sets angle_loss_weight, per the "one variable per iteration" rule.
ANGLE_LOSS_WEIGHT = cfg.get("angle_loss_weight", 0.0)
PREDICT_ANGLE = ANGLE_LOSS_WEIGHT > 0
# Coordinate-conditioned angle head (see model.py). A fine-tune must use the
# SAME head as the checkpoint it resumes from, or the angle weights are dropped.
COORDINATE_ANGLE_HEAD = cfg.get("coordinate_angle_head", True)
# Wall-clock budget for THIS process, in minutes — see the matching comment in train.py.
# 0 (default) = unlimited. Set by chained 30-min Slurm jobs via RKT_TIME_BUDGET_MINUTES.
TIME_BUDGET_MIN = float(os.environ.get("RKT_TIME_BUDGET_MINUTES", cfg.get("time_budget_minutes", 0)))

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def split_batch(total: int, real_frac: float):
    """Split a batch into (synthetic, real) counts for a target real fraction.

    Both sides are clamped to >=1: a zero-size loader would either drop the real
    signal entirely or divide by zero in the epoch loop.
    """
    real = max(1, min(total - 1, round(total * real_frac)))
    return total - real, real


# --- Real-Data Dataset ---
class RealCropDataset(Dataset):
    """Loads legacy crops or schema-v2 full frames and their keypoints.

    split="train" | "val" | "test". The test slice is carved off first under
    HOLDOUT_SEED and is never returned by train/val, so a model can be scored on
    frames no fine-tune run has ever selected against.
    """

    def __init__(self, real_root, split="train", train_ratio=0.8,
                 test_frac=TEST_FRAC,
                 input_size=INPUT_SIZE, heatmap_size=HEATMAP_SIZE,
                 heatmap_sigma=HEATMAP_SIGMA, augment=True,
                 return_periphery=False, return_angle=False):
        super().__init__()
        self.real_root = Path(real_root)
        self.labels_dir = self.real_root / "labels"
        self.input_size = input_size
        self.heatmap_size = heatmap_size
        self.heatmap_sigma = heatmap_sigma
        self.augment = augment and (split == "train")
        self.return_periphery = return_periphery
        self.return_angle = return_angle
        self.normalize = T.Normalize(mean=[0.45, 0.45, 0.45], std=[0.22, 0.22, 0.22])

        # Images sit either at the root or under images/. Schema-v2 captures are
        # full-frame JPEGs and carry the exact runtime crop in label["crop_rect"].
        # Keep a stem->path map so both those and legacy 192px PNGs work.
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
                f"Found {len(found)} image(s), {len(list(self.labels_dir.glob('*.json'))) if self.labels_dir.is_dir() else 0} label(s)."
            )

        # Frozen holdout, carved before anything else and under its own seed so that
        # changing train_ratio later cannot leak a test frame into training.
        ordered = sorted(all_samples)
        rng = np.random.RandomState(rkt_config.HOLDOUT_SEED)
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

        # Read K from any labeled frame, not from self.samples — a split can legitimately
        # be empty (tiny capture set) and K must still be known.
        with open(self.labels_dir / f"{ordered[0]}.json") as f:
            self.num_keypoints = len(json.load(f)["keypoints"])

        print(f"[RealDataset] {split}: {len(self.samples)} samples "
              f"(of {len(ordered)} labeled, {n_test} held out)")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        stem = self.samples[idx]
        with open(self.labels_dir / f"{stem}.json") as f:
            meta = json.load(f)

        img = Image.open(self.image_paths[stem]).convert("RGB")
        source_w, source_h = img.size
        label_w = int(meta.get("image_width", source_w))
        label_h = int(meta.get("image_height", source_h))
        if (label_w, label_h) != (source_w, source_h):
            raise ValueError(
                f"Image/label dimensions disagree for {stem}: "
                f"image={source_w}x{source_h}, label={label_w}x{label_h}"
            )

        crop = meta.get("crop_rect")
        if crop and crop.get("width", 0) > 0 and crop.get("height", 0) > 0:
            crop_x = int(crop["x"])
            crop_y = int(crop["y"])
            crop_w = int(crop["width"])
            crop_h = int(crop["height"])
            if not (0 <= crop_x < source_w and 0 <= crop_y < source_h and
                    crop_x + crop_w <= source_w and crop_y + crop_h <= source_h):
                raise ValueError(f"Invalid crop_rect for {stem}: {crop}")
            img = img.crop((crop_x, crop_y, crop_x + crop_w, crop_y + crop_h))
        else:
            crop_x = crop_y = 0
            crop_w, crop_h = source_w, source_h

        kps_img = []
        for kp in meta["keypoints"]:
            kx = float(kp["x"]) - crop_x
            ky = float(kp["y"]) - crop_y
            visible = bool(kp.get("visible", True))
            visible = visible and 0.0 <= kx < crop_w and 0.0 <= ky < crop_h
            kps_img.append((kx, ky, visible))

        img = img.resize((self.input_size, self.input_size), Image.BILINEAR)

        # Mild augment on real data (no rotation — crops are already arc-cropped)
        if self.augment:
            if np.random.random() < 0.5:
                img = T.functional.adjust_brightness(img, np.random.uniform(0.85, 1.15))
            if np.random.random() < 0.5:
                img = T.functional.adjust_contrast(img, np.random.uniform(0.85, 1.15))

        img_tensor = T.functional.to_tensor(img)
        if self.augment:
            if np.random.random() < 0.3:
                noise = torch.randn_like(img_tensor) * np.random.uniform(0.002, 0.006)
                img_tensor = (img_tensor + noise).clamp(0, 1)
        img_tensor = self.normalize(img_tensor)

        # Keypoints to heatmap space
        scale_x = self.heatmap_size / crop_w
        scale_y = self.heatmap_size / crop_h
        kps = [(max(0, min(self.heatmap_size - 1, kx * scale_x)),
                max(0, min(self.heatmap_size - 1, ky * scale_y)), vis)
               for kx, ky, vis in kps_img]

        heatmaps = self._build_heatmaps(kps)
        angle_tensor = None
        if self.return_angle:
            angle_norm = float(meta["hinge_angle_degrees"]) / 180.0
            angle_tensor = torch.tensor(angle_norm, dtype=torch.float32)

        if self.return_periphery:
            visible = torch.tensor([bool(kp[2]) for kp in kps_img], dtype=torch.bool)
            visible_points = [(float(kp[0]), float(kp[1])) for kp in kps_img if kp[2]]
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

    def _build_heatmaps(self, keypoints):
        size = self.heatmap_size
        hm = np.zeros((self.num_keypoints, size, size), dtype=np.float32)
        yy, xx = np.mgrid[0:size, 0:size]
        for k_idx, (cx, cy, visible) in enumerate(keypoints):
            if not visible:
                continue
            dx = xx - cx
            dy = yy - cy
            gauss = np.exp(-(dx * dx + dy * dy) / (2.0 * self.heatmap_sigma * self.heatmap_sigma))
            hm[k_idx] = gauss
        return torch.from_numpy(hm)


# --- Weighted Heatmap Loss (same as train.py) ---
class WeightedHeatmapLoss(nn.Module):
    """See train.py for why channel_weights exists: hinge is both the weakest channel
    on device and the one the geometric solver needs, so a uniform pos_weight spends
    the same budget on the channels that already work. Channel order (tip, mid, hinge)."""

    def __init__(self, pos_weight=10.0, channel_weights=None):
        super().__init__()
        self.pos_weight = pos_weight
        if channel_weights is None:
            self.channel_weights = None
        else:
            self.register_buffer(
                "channel_weights",
                torch.as_tensor(channel_weights, dtype=torch.float32).view(1, -1, 1, 1))

    def forward(self, pred, target):
        diff = (pred - target) ** 2
        weight = 1.0 + (self.pos_weight - 1.0) * target
        if self.channel_weights is not None:
            weight = weight * self.channel_weights
        return (diff * weight).mean()


# --- DSNT (same as train.py) ---
def dsnt_normalized_coords(heatmap_size):
    r = torch.linspace(-1.0, 1.0, heatmap_size, device=DEVICE)
    gy, gx = torch.meshgrid(r, r, indexing="ij")
    return torch.stack([gx, gy], dim=-1)

dsnt_coords = dsnt_normalized_coords(HEATMAP_SIZE)

def soft_argmax(heatmaps, coords):
    B, K, H, W = heatmaps.shape
    hm = heatmaps.view(B, K, H * W)
    hm_sum = hm.sum(dim=-1, keepdim=True).clamp(min=1e-6)
    hm = hm / hm_sum
    c = coords.view(H * W, 2)
    return hm @ c

def dsnt_coordinate_loss(pred_heatmaps, target_heatmaps, coords):
    pk = soft_argmax(pred_heatmaps, coords)
    tk = soft_argmax(target_heatmaps, coords)
    return torch.abs(pk - tk).mean()


# --- Auxiliary angle loss (same idea as the heatmap/DSNT losses above) ---
angle_criterion = nn.SmoothL1Loss()


def unpack_batch(batch):
    """(imgs, hms) always; angle is None unless PREDICT_ANGLE loaders were built."""
    if PREDICT_ANGLE:
        imgs, hms, angle = batch
        return imgs.to(DEVICE), hms.to(DEVICE), angle.to(DEVICE)
    imgs, hms = batch
    return imgs.to(DEVICE), hms.to(DEVICE), None


def forward_model(imgs):
    """model(imgs) always returns (heatmaps, angle_or_None)."""
    if PREDICT_ANGLE:
        return model(imgs)
    return model(imgs), None


# --- Metrics ---
def compute_loss(loader):
    model.eval()
    total = 0.0
    with torch.no_grad():
        for batch in loader:
            imgs, hms, angle = unpack_batch(batch)
            pred, angle_pred = forward_model(imgs)
            l_hm = hm_criterion(pred, hms)
            l_dsnt = dsnt_coordinate_loss(pred, hms, dsnt_coords)
            loss = l_hm.item() + DSNT_LAMBDA * l_dsnt.item()
            if PREDICT_ANGLE:
                loss += ANGLE_LOSS_WEIGHT * angle_criterion(angle_pred.squeeze(-1), angle).item()
            total += loss * imgs.size(0)
    return total / len(loader.dataset)


def compute_pck(loader, threshold_px=5.0):
    model.eval()
    correct = 0
    total = 0
    scale = INPUT_SIZE / HEATMAP_SIZE
    with torch.no_grad():
        for batch in loader:
            imgs, hms, _angle = unpack_batch(batch)
            pred, _angle_pred = forward_model(imgs)
            pk = soft_argmax(pred, dsnt_coords)
            tk = soft_argmax(hms, dsnt_coords)
            pk_px = (pk + 1) * 0.5 * (HEATMAP_SIZE - 1)
            tk_px = (tk + 1) * 0.5 * (HEATMAP_SIZE - 1)
            dist = (pk_px - tk_px).pow(2).sum(-1).sqrt() * scale
            correct += (dist < threshold_px).sum().item()
            total += dist.numel()
    return correct / total


def compute_angle_mae_deg(loader):
    """Mean absolute angle error in degrees — diagnostic only, not a training loss."""
    if not PREDICT_ANGLE:
        return None
    model.eval()
    total = 0.0
    n = 0
    with torch.no_grad():
        for batch in loader:
            imgs, hms, angle = unpack_batch(batch)
            _pred, angle_pred = forward_model(imgs)
            err = (angle_pred.squeeze(-1) - angle).abs() * 180.0
            total += err.sum().item()
            n += err.numel()
    return total / n if n else None


def save_sample_grid(model, loader, epoch, save_path):
    """Save a 2x4 grid: [input, pred heatmaps, GT heatmaps, overlay] for one real val crop.

    Uses real_val_loader rather than synthetic — the domain-gap failure mode this
    is meant to catch only shows up against real crops.
    """
    model.eval()
    imgs, hms, _angle = unpack_batch(next(iter(loader)))
    with torch.no_grad():
        pred, _angle_pred = forward_model(imgs)

    img = imgs[0].cpu().permute(1, 2, 0).numpy()
    img = img * 0.22 + 0.45
    img = np.clip(img, 0, 1)

    gt_hm = hms[0].cpu().numpy()
    pred_hm = pred[0].cpu().numpy()
    gt_sum = gt_hm.mean(axis=0)
    pred_sum = pred_hm.mean(axis=0)

    fig, axes = plt.subplots(2, 4, figsize=(12, 6))
    axes[0, 0].imshow(img); axes[0, 0].set_title("Input (real)")
    axes[0, 1].imshow(pred_sum, cmap="hot"); axes[0, 1].set_title("Pred (avg)")
    axes[0, 2].imshow(gt_sum, cmap="hot"); axes[0, 2].set_title("GT (avg)")
    # extent= is required: gt_sum is heatmap-res and img is input-res, so without it
    # the overlay imshow rescales axes and the GT lands at the wrong position.
    axes[0, 3].imshow(img)
    axes[0, 3].imshow(gt_sum, cmap="hot", alpha=0.5,
                      extent=[0, img.shape[1], img.shape[0], 0])
    axes[0, 3].set_title("Overlay")
    for k in range(min(4, gt_hm.shape[0])):
        axes[1, k].imshow(pred_hm[k], cmap="hot")
        axes[1, k].set_title(f"Pred K{k}")
    for ax in axes.flat:
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(save_path, dpi=100)
    plt.close()


# --- Main ---
def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("real_dir", nargs="?", type=Path,
                        default=rkt_config.real_dataset_root(cfg),
                        help="Real dataset directory (default: configured versioned dataset).")
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--real-frac", type=float, default=REAL_FRAC, dest="real_frac",
                        help="Fraction of each batch drawn from real captures (default %(default)s). "
                             "Lower it if synthetic PCK collapses (catastrophic forgetting).")
    parser.add_argument("--test-frac", type=float, default=TEST_FRAC, dest="test_frac",
                        help="Fraction of labeled real frames reserved as a frozen holdout, "
                             "never trained or early-stopped on (default %(default)s).")
    args = parser.parse_args()

    # Derive the batch mix from --real-frac. This used to be parsed and ignored while
    # SYNTH_BATCH/REAL_BATCH stayed hardcoded, so "--real-frac 0.3" silently trained
    # at 0.5 — the documented fix for catastrophic forgetting did nothing.
    synth_batch, real_batch = split_batch(BATCH_SIZE, args.real_frac)

    real_path = rkt_config.resolve_repo_path(args.real_dir)
    if not real_path.exists():
        print(f"ERROR: Real data dir not found: {real_path}")
        sys.exit(1)

    # --- Synthetic datasets (from train.py) ---
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from dataset import KeypointHeatmapDataset

    print(f"Device: {DEVICE}")

    syn_train = KeypointHeatmapDataset(DATA_ROOT, split="train", input_size=INPUT_SIZE,
        heatmap_size=HEATMAP_SIZE, heatmap_sigma=HEATMAP_SIGMA, augment=True,
        return_angle=PREDICT_ANGLE)
    syn_val = KeypointHeatmapDataset(DATA_ROOT, split="val", input_size=INPUT_SIZE,
        heatmap_size=HEATMAP_SIZE, heatmap_sigma=HEATMAP_SIGMA, augment=False,
        return_angle=PREDICT_ANGLE)

    real_train = RealCropDataset(real_path, split="train", test_frac=args.test_frac, augment=True,
                                  return_angle=PREDICT_ANGLE)
    real_val = RealCropDataset(real_path, split="val", test_frac=args.test_frac, augment=False,
                                return_angle=PREDICT_ANGLE)

    print(f"\nSynthetic: train={len(syn_train)} val={len(syn_val)}")
    print(f"Real:      train={len(real_train)} val={len(real_val)} "
          f"(+ frozen holdout, scored separately by evaluate.py)")

    syn_train_loader = DataLoader(syn_train, batch_size=synth_batch, shuffle=True,
                                  num_workers=NUM_WORKERS, pin_memory=True,
                                  persistent_workers=NUM_WORKERS > 0)
    real_train_loader = DataLoader(real_train, batch_size=real_batch, shuffle=True,
                                   num_workers=min(4, NUM_WORKERS), pin_memory=True,
                                   persistent_workers=NUM_WORKERS > 0)
    syn_val_loader = DataLoader(syn_val, batch_size=BATCH_SIZE, shuffle=False,
                                num_workers=NUM_WORKERS, pin_memory=True)
    real_val_loader = DataLoader(real_val, batch_size=BATCH_SIZE, shuffle=False,
                                 num_workers=min(4, NUM_WORKERS), pin_memory=True)

    # --- Model: resume from best.pth ---
    num_keypoints = real_train.num_keypoints
    global model, hm_criterion
    model = KeypointHeatmapNet(num_keypoints=num_keypoints, base_channels=BASE_CHANNELS,
                                predict_angle=PREDICT_ANGLE, heatmap_size=HEATMAP_SIZE,
                                coordinate_angle_head=COORDINATE_ANGLE_HEAD).to(DEVICE)
    best_path = rkt_config.resume_from(cfg)
    if not best_path.exists():
        print(f"ERROR: resume checkpoint not found: {best_path}")
        sys.exit(1)
    print(f"\nLoading checkpoint: {best_path}")
    load_inference_weights(model, torch.load(str(best_path), map_location=DEVICE, weights_only=True))
    if PREDICT_ANGLE:
        print(f"Angle auxiliary head: enabled (angle_loss_weight={ANGLE_LOSS_WEIGHT})")
    if torch.cuda.device_count() > 1:
        print(f"Using DataParallel across {torch.cuda.device_count()} GPUs")
        model = nn.DataParallel(model)
    core_model = model.module if isinstance(model, nn.DataParallel) else model

    hm_criterion = WeightedHeatmapLoss(
        pos_weight=POS_WEIGHT,
        channel_weights=(KEYPOINT_LOSS_WEIGHTS
                         if KEYPOINT_LOSS_WEIGHTS
                         and len(KEYPOINT_LOSS_WEIGHTS) == num_keypoints else None),
    ).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    print(f"Run dir: {RUN_DIR}")
    print(f"Synthetic dataset: {DATA_ROOT}")
    print(f"Real dataset: {real_path}")
    print(f"Fine-tune LR: {LEARNING_RATE:.0e}, epochs: {args.epochs}")
    print(f"Batch: {synth_batch} syn + {real_batch} real "
          f"(~{real_batch/(synth_batch+real_batch)*100:.0f}% real, requested {args.real_frac:.0%})")

    # --- Training loop ---
    # Resume support: mirrors train.py — a chained 30-min job picks up from the last
    # epoch a prior chunk finished, restoring optimizer/scheduler state too.
    STATE_PATH = CHECKPOINT_DIR / "trainer_state.pth"
    COMPLETE_MARKER = CHECKPOINT_DIR / "TRAINING_COMPLETE"

    if COMPLETE_MARKER.exists():
        print(f"{COMPLETE_MARKER} exists — all {args.epochs} epochs already completed. Nothing to do.")
        sys.exit(0)

    start_epoch = 1
    best_real_val_loss = float("inf")
    best_real_pck5 = 0.0
    best_epoch = 0
    history = {"epoch": [], "syn_val_loss": [], "syn_val_pck5": [],
               "real_val_loss": [], "real_val_pck5": [], "real_val_angle_mae_deg": []}

    if STATE_PATH.exists():
        print(f"Resuming from {STATE_PATH} ...")
        state = torch.load(STATE_PATH, map_location=DEVICE, weights_only=False)
        core_model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        start_epoch = state["epoch"] + 1
        best_real_val_loss = state["best_real_val_loss"]
        best_real_pck5 = state["best_real_pck5"]
        best_epoch = state["best_epoch"]
        history = state["history"]
        print(f"Resumed at epoch {start_epoch}/{args.epochs} "
              f"(best_real_pck5={best_real_pck5:.1%} at epoch {best_epoch})")

    t0 = time.time()

    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        train_loss = 0.0
        n_batches = 0

        syn_iter = iter(syn_train_loader)
        real_iter = iter(real_train_loader)

        while True:
            try: syn_batch = next(syn_iter)
            except StopIteration: break
            try: real_batch_data = next(real_iter)
            except StopIteration:
                real_iter = iter(real_train_loader)
                real_batch_data = next(real_iter)

            syn_imgs, syn_hms, syn_angle = unpack_batch(syn_batch)
            real_imgs, real_hms, real_angle = unpack_batch(real_batch_data)

            imgs = torch.cat([syn_imgs, real_imgs], dim=0)
            hms = torch.cat([syn_hms, real_hms], dim=0)

            optimizer.zero_grad()
            pred, angle_pred = forward_model(imgs)
            l_hm = hm_criterion(pred, hms)
            l_dsnt = dsnt_coordinate_loss(pred, hms, dsnt_coords)
            loss = l_hm + DSNT_LAMBDA * l_dsnt
            step_loss = l_hm.item() + DSNT_LAMBDA * l_dsnt.item()
            if PREDICT_ANGLE:
                angle = torch.cat([syn_angle, real_angle], dim=0)
                l_angle = angle_criterion(angle_pred.squeeze(-1), angle)
                loss = loss + ANGLE_LOSS_WEIGHT * l_angle
                step_loss += ANGLE_LOSS_WEIGHT * l_angle.item()
            loss.backward()
            optimizer.step()

            train_loss += step_loss * imgs.size(0)
            n_batches += 1

        train_loss /= n_batches * (synth_batch + real_batch)
        scheduler.step()

        # Validate
        syn_val_loss = compute_loss(syn_val_loader)
        syn_val_pck5 = compute_pck(syn_val_loader)
        real_val_loss = compute_loss(real_val_loader) if len(real_val) > 0 else float("inf")
        real_val_pck5 = compute_pck(real_val_loader) if len(real_val) > 0 else 0.0
        real_val_angle_mae = compute_angle_mae_deg(real_val_loader) if len(real_val) > 0 else None

        elapsed = time.time() - t0
        angle_str = f" | angle_MAE={real_val_angle_mae:.1f}deg" if real_val_angle_mae is not None else ""
        print(f"Epoch {epoch:3d}/{args.epochs} | "
              f"syn_val={syn_val_loss:.6f} PCK5={syn_val_pck5:.1%} | "
              f"real_val={real_val_loss:.6f} PCK5={real_val_pck5:.1%}{angle_str} | "
              f"lr={scheduler.get_last_lr()[0]:.2e} | {elapsed:.0f}s")

        history["epoch"].append(epoch)
        history["syn_val_loss"].append(syn_val_loss)
        history["syn_val_pck5"].append(syn_val_pck5)
        history["real_val_loss"].append(real_val_loss)
        history["real_val_pck5"].append(real_val_pck5)
        history["real_val_angle_mae_deg"].append(real_val_angle_mae)

        # Save best by real metrics (early-stop on real PCK)
        if real_val_pck5 > best_real_pck5:
            best_real_pck5 = real_val_pck5
            best_real_val_loss = real_val_loss
            best_epoch = epoch
            torch.save(core_model.state_dict(), CHECKPOINT_DIR / "fine_tuned.pth")
            print(f"  -> saved fine_tuned.pth (real PCK@5={real_val_pck5:.1%})")

        # Sample plot against a real val crop (only if a real-val split exists)
        if len(real_val) > 0 and (epoch % 5 == 0 or epoch == 1):
            save_sample_grid(model, real_val_loader, epoch,
                              PLOTS_DIR / f"samples_epoch{epoch:03d}.png")

        # --- Time budget: checkpoint full trainer state and exit cleanly for a chained
        # resubmit, instead of letting Slurm SIGTERM this job mid-epoch. ---
        if TIME_BUDGET_MIN > 0 and (time.time() - t0) > TIME_BUDGET_MIN * 60:
            torch.save({
                "epoch": epoch, "model": core_model.state_dict(),
                "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                "best_real_val_loss": best_real_val_loss, "best_real_pck5": best_real_pck5,
                "best_epoch": best_epoch, "history": history,
            }, STATE_PATH)
            print(f"PAUSED: time budget ({TIME_BUDGET_MIN:.0f} min) reached after epoch "
                  f"{epoch}/{args.epochs}. Trainer state saved to {STATE_PATH} for the next chained job.")
            sys.exit(0)

    # All args.epochs finished naturally (the loop only reaches here without hitting the
    # time-budget sys.exit above). Mark complete so a stray extra chained job is a no-op,
    # and drop the resume state — no longer needed.
    COMPLETE_MARKER.touch()
    if STATE_PATH.exists():
        STATE_PATH.unlink()

    # --- Curves ---
    fig, ax = plt.subplots()
    ax.plot(history["epoch"], history["syn_val_loss"], label="syn val")
    ax.plot(history["epoch"], history["real_val_loss"], label="real val")
    ax.set_xlabel("Epoch"); ax.set_ylabel("Loss")
    ax.set_title(f"Fine-tune loss curve - best real PCK@5 epoch: {best_epoch}")
    ax.legend(); ax.grid(True, alpha=0.3)
    fig.savefig(PLOTS_DIR / "loss_curve.png", dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots()
    ax.plot(history["epoch"], [p * 100 for p in history["syn_val_pck5"]], label="syn PCK@5px")
    ax.plot(history["epoch"], [p * 100 for p in history["real_val_pck5"]], label="real PCK@5px")
    ax.set_xlabel("Epoch"); ax.set_ylabel("PCK@5px (%)")
    ax.set_title(f"Fine-tune PCK curve - best real: {best_real_pck5*100:.1f}% (epoch {best_epoch})")
    ax.legend(); ax.grid(True, alpha=0.3)
    fig.savefig(PLOTS_DIR / "pck_curve.png", dpi=120)
    plt.close(fig)

    # --- Re-export ONNX ---
    print(f"\nBest real PCK@5: {best_real_pck5*100:.1f}%")
    print(f"Re-exporting ONNX to {ARTIFACT_DIR / 'model.onnx'}...")

    # Always export an angle-head-free model: the ONNX/Sentis contract Unity consumes
    # (single "heatmaps" output) must not change regardless of whether this run trained
    # with the auxiliary angle head — load_inference_weights drops angle_head.* if present.
    export_model = KeypointHeatmapNet(num_keypoints=num_keypoints, base_channels=BASE_CHANNELS,
                                       predict_angle=False)
    load_inference_weights(export_model, torch.load(str(CHECKPOINT_DIR / "fine_tuned.pth"),
                                                     map_location="cpu", weights_only=True))
    export_model.eval()

    dummy = torch.randn(1, 3, INPUT_SIZE, INPUT_SIZE)  # CPU — must match model device
    onnx_path = ARTIFACT_DIR / "model.onnx"
    torch.onnx.export(
        export_model, dummy, str(onnx_path),
        input_names=["image"], output_names=["heatmaps"],
        dynamic_axes={"image": {0: "batch"}, "heatmaps": {0: "batch"}},
        opset_version=17, do_constant_folding=True, dynamo=False,
    )

    # Update run_info. When the fine-tune writes to its own run dir there is no
    # run_info.json there yet, so seed it from the synthetic run being resumed —
    # export_onnx.py and check_device_crop.py both read num_keypoints from it.
    info_path = RUN_DIR / "run_info.json"
    if not info_path.exists():
        parent_info = rkt_config.metadata_dir_for_checkpoint(best_path) / "run_info.json"
        info = json.load(open(parent_info)) if parent_info.exists() else {
            "input_size": INPUT_SIZE, "heatmap_size": HEATMAP_SIZE,
            "num_keypoints": num_keypoints,
        }
    else:
        with open(info_path) as f:
            info = json.load(f)

    info["fine_tuned"] = True
    info["fine_tune_real_samples"] = len(real_train) + len(real_val)
    info["fine_tune_epochs"] = args.epochs
    info["fine_tune_real_frac"] = args.real_frac
    info["fine_tune_batch"] = {"synthetic": synth_batch, "real": real_batch}
    info["fine_tune_best_real_pck5"] = best_real_pck5
    info["fine_tune_best_epoch"] = best_epoch
    info["fine_tune_resumed_from"] = str(best_path)
    info["fine_tune_history"] = history
    info["predict_angle"] = PREDICT_ANGLE
    info["angle_loss_weight"] = ANGLE_LOSS_WEIGHT
    with open(info_path, "w") as f:
        json.dump(info, f, indent=2)

    from provenance import write_provenance
    write_provenance(CHECKPOINT_DIR / "fine_tuned.pth", onnx_path, extra={
        "num_keypoints": num_keypoints,
        "predict_angle": PREDICT_ANGLE,
        "coordinate_angle_head": COORDINATE_ANGLE_HEAD,
        "keypoint_loss_weights": KEYPOINT_LOSS_WEIGHTS,
        "fine_tune_real_samples": len(real_train) + len(real_val),
        "fine_tune_best_real_pck5": best_real_pck5,
    })

    rkt_config.snapshot(cfg, RUN_DIR, extra={
        "script": "fine_tune.py",
        "real_dir": str(real_path),
        "real_frac": args.real_frac,
        "test_frac": args.test_frac,
        "epochs": args.epochs,
        "resumed_from": str(best_path),
        "best_real_val_pck5": best_real_pck5,
        "best_epoch": best_epoch,
    })

    print(f"Exported {onnx_path}")
    print(f"   Input:  (batch, 3, {INPUT_SIZE}, {INPUT_SIZE})")
    print(f"   Output: (batch, {num_keypoints}, {HEATMAP_SIZE}, {HEATMAP_SIZE})")
    print(f"\nCopy to Unity project (BOTH files):")
    print(f"  cp {onnx_path} ../MR\\ Neuro\\ Exam\\ Task\\ Trainer\\ -\\ Unity6/Assets/Training/checkpoints/model.onnx")
    print(f"  cp {onnx_path.parent / 'model_provenance.json'} ../MR\\ Neuro\\ Exam\\ Task\\ Trainer\\ -\\ Unity6/Assets/Training/checkpoints/model_provenance.json")


if __name__ == "__main__":
    main()
