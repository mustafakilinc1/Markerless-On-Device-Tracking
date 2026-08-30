"""
Training script for the keypoint heatmap network.

Usage:
    cd D:/Unity/RobotKeypointTraining
    .venv/Scripts/python.exe scripts/train.py

Every constant below can be overridden per-run without editing this file:

    RKT_CONFIG='{"epochs": 40, "learning_rate": 2e-3}' python scripts/train.py
    RKT_RUN_DIR=runs/synth_003 python scripts/train.py

With neither set, the values here are used and output goes to checkpoints/ —
identical to how this script has always behaved. See scripts/rkt_config.py.
"""

import json
import os
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # non-interactive backend
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

# Add scripts/ to path so we can import sibling modules
sys.path.insert(0, str(Path(__file__).resolve().parent))

from dataset import KeypointHeatmapDataset
from model import KeypointHeatmapNet
import rkt_config


# --- Config ---
# cfg values come from RKT_CONFIG; each .get() default is the value this script
# used before it was parameterised, so an unset RKT_CONFIG changes nothing.
cfg = rkt_config.load_config()

DATA_ROOT = rkt_config.dataset_root(cfg)
RUN_PATHS = rkt_config.run_paths(cfg)
RUN_DIR = RUN_PATHS.root
CHECKPOINT_DIR = RUN_PATHS.checkpoints
PLOTS_DIR = RUN_PATHS.plots

INPUT_SIZE = cfg.get("input_size", 192)
HEATMAP_SIZE = cfg.get("heatmap_size", 48)
HEATMAP_SIGMA = cfg.get("heatmap_sigma", 1.5)  # px in heatmap space — sharper peaks (was 2.0)
# 4x H100 profile: the model is tiny (~782k params), so training is DATA-LOADING bound.
# The biggest wins are NUM_WORKERS (parallel loading) and AMP; big batch + DataParallel
# help but with diminishing returns for a model this small. Tune BATCH_SIZE to VRAM.
BATCH_SIZE = cfg.get("batch_size", 128)    # large batch (split across GPUs by DataParallel)
EPOCHS = cfg.get("epochs", 80)
WARMUP_EPOCHS = cfg.get("warmup_epochs", 4)  # linear LR warmup before cosine
# Base LR 1e-3 was tuned at batch 16; scale up for the larger batch. Using a gentle
# ~4x (sub-linear) instead of the full 8x linear rule for stability on the small net.
LEARNING_RATE = cfg.get("learning_rate", 4e-3)
WEIGHT_DECAY = cfg.get("weight_decay", 1e-5)
POS_WEIGHT = cfg.get("pos_weight", 10.0)   # extra weight on bright pixels (prevents "all black" cheat)
# Per-keypoint loss weight, channel order (tip, mid, hinge). hinge is the weakest
# channel on device AND the one the geometric solver needs, so it is worth more than
# the channels that already work. None = uniform, i.e. the pre-existing behaviour.
KEYPOINT_LOSS_WEIGHTS = cfg.get("keypoint_loss_weights", [1.0, 1.0, 2.0])
DSNT_LAMBDA = cfg.get("dsnt_lambda", 0.5)  # weight of soft-argmax coordinate loss (was 0.1)
# Auxiliary supervision from labels' hinge_angle_degrees (synthetic: exact ground truth
# from the Unity generator). 0.0 keeps this off, matching every run before this existed.
ANGLE_LOSS_WEIGHT = cfg.get("angle_loss_weight", 0.0)
PREDICT_ANGLE = ANGLE_LOSS_WEIGHT > 0
# Coordinate-conditioned angle head (see model.py). The pooled head it replaces used
# AdaptiveAvgPool2d(1), which discards all spatial information — so it could not
# compute a positional quantity at all, only correlate the angle with appearance
# statistics. Set false only to reproduce a pre-2026-08-26 run exactly.
COORDINATE_ANGLE_HEAD = cfg.get("coordinate_angle_head", True)
BASE_CHANNELS = cfg.get("base_channels", 32)
NUM_WORKERS = cfg.get("num_workers", 12)   # parallel data loading for high-performance GPU nodes
USE_AMP = cfg.get("use_amp", True)         # mixed-precision (torch.cuda.amp)
USE_DATAPARALLEL = cfg.get("use_dataparallel", True)  # nn.DataParallel when >1 CUDA device
# Wall-clock budget for THIS process, in minutes. 0 (default) = unlimited, i.e. the
# original single-job behaviour. Set by chained 30-min Slurm jobs via
# RKT_TIME_BUDGET_MINUTES (env takes priority so it's a scheduling knob, not a
# scientific config value snapshotted per-run) — see cluster/train.sbatch. When the
# budget is hit mid-training, the run checkpoints full trainer state and exits 0 so
# Slurm never has to kill it mid-epoch, and the next chained job resumes from there.
TIME_BUDGET_MIN = float(os.environ.get("RKT_TIME_BUDGET_MINUTES", cfg.get("time_budget_minutes", 0)))

print(f"Run dir: {RUN_DIR}")
print(f"Dataset: {DATA_ROOT}")
if cfg:
    print(f"Config overrides: {cfg}")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {DEVICE}  |  visible CUDA devices: {torch.cuda.device_count()}")


# --- Weighted MSE Loss ---
# Pure MSE lets the network cheat by predicting all-zero heatmaps
# since most pixels are dark.  We up-weight pixels near keypoints.

class WeightedHeatmapLoss(nn.Module):
    """Weighted MSE over heatmaps, optionally with a per-CHANNEL weight too.

    pos_weight is uniform across keypoints, yet the channels are neither equally
    hard nor equally important. hinge is BOTH the weakest channel (25-36% valid on
    device) and the one the geometric solver requires, so a uniform weight spends
    the same budget on the channel that already works. channel_weights scales each
    keypoint's contribution and costs essentially nothing.

    Channel order is (tip, mid, hinge), matching the label order.
    """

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
        # pred, target: (B, K, H, W)
        diff = (pred - target) ** 2
        weight = 1.0 + (self.pos_weight - 1.0) * target
        if self.channel_weights is not None:
            weight = weight * self.channel_weights
        return (diff * weight).mean()


# --- DSNT (soft-argmax) Coordinate Loss ---
# Directly optimises for exact centroid location by applying a soft-argmax
# over the heatmap and measuring L1 distance to the ground-truth keypoint.
# This matches the runtime centroid decode in KeypointDetector2D.

def dsnt_normalized_coords(heatmap_size):
    """Returns a (H, W, 2) tensor of normalised coordinates in [-1, 1]."""
    r = torch.linspace(-1.0, 1.0, heatmap_size, device=DEVICE)
    gy, gx = torch.meshgrid(r, r, indexing="ij")
    return torch.stack([gx, gy], dim=-1)  # (H, W, 2)


def soft_argmax(heatmaps, coords):
    """
    heatmaps: (B, K, H, W) — assumed non-negative (after sigmoid)
    coords:   (H, W, 2)   — DSNT normalised coordinate grid
    Returns:  (B, K, 2)   — soft-argmax keypoints in [-1, 1]
    """
    B, K, H, W = heatmaps.shape
    hm = heatmaps.view(B, K, H * W)
    # Normalise each heatmap to sum to 1 (probability distribution)
    hm_sum = hm.sum(dim=-1, keepdim=True).clamp(min=1e-6)
    hm = hm / hm_sum
    # Weighted sum over spatial positions
    c = coords.view(H * W, 2)  # (HW, 2)
    kp = hm @ c  # (B*K, HW) @ (HW, 2) → (B*K, 2)  — but hm is (B, K, HW) so matmul works
    return kp  # (B, K, 2)


def dsnt_coordinate_loss(pred_heatmaps, target_heatmaps, coords):
    """
    L1 distance between soft-argmax centroids of pred and target heatmaps.
    Returns scalar loss.
    """
    pred_kp = soft_argmax(pred_heatmaps, coords)      # (B, K, 2)
    targ_kp = soft_argmax(target_heatmaps, coords)    # (B, K, 2)
    return torch.abs(pred_kp - targ_kp).mean()


# --- Pre-compute DSNT coordinate grid ---
dsnt_coords = dsnt_normalized_coords(HEATMAP_SIZE)


# --- Datasets ---
train_ds = KeypointHeatmapDataset(
    DATA_ROOT, split="train", input_size=INPUT_SIZE,
    heatmap_size=HEATMAP_SIZE, heatmap_sigma=HEATMAP_SIGMA, augment=True,
    return_angle=PREDICT_ANGLE,
)
val_ds = KeypointHeatmapDataset(
    DATA_ROOT, split="val", input_size=INPUT_SIZE,
    heatmap_size=HEATMAP_SIZE, heatmap_sigma=HEATMAP_SIGMA, augment=False,
    return_angle=PREDICT_ANGLE,
)

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                           num_workers=NUM_WORKERS, pin_memory=True,
                           persistent_workers=NUM_WORKERS > 0)
val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False,
                         num_workers=NUM_WORKERS, pin_memory=True,
                         persistent_workers=NUM_WORKERS > 0)


# --- Model, Loss, Optimiser ---
model = KeypointHeatmapNet(num_keypoints=train_ds.num_keypoints, base_channels=BASE_CHANNELS,
                           predict_angle=PREDICT_ANGLE, heatmap_size=HEATMAP_SIZE,
                           coordinate_angle_head=COORDINATE_ANGLE_HEAD).to(DEVICE)
if PREDICT_ANGLE:
    print(f"Angle auxiliary head: enabled (angle_loss_weight={ANGLE_LOSS_WEIGHT}, "
          f"head={'coordinate' if COORDINATE_ANGLE_HEAD else 'pooled'})")
if USE_DATAPARALLEL and torch.cuda.device_count() > 1:
    print(f"Wrapping model in nn.DataParallel across {torch.cuda.device_count()} GPUs")
    model = nn.DataParallel(model)
# core_model is the unwrapped net — always use it for saving/param counts so checkpoints
# stay DataParallel-agnostic (no 'module.' prefix) and reload cleanly for export/fine-tune.
core_model = model.module if isinstance(model, nn.DataParallel) else model

hm_criterion = WeightedHeatmapLoss(
    pos_weight=POS_WEIGHT,
    channel_weights=(KEYPOINT_LOSS_WEIGHTS
                     if KEYPOINT_LOSS_WEIGHTS
                     and len(KEYPOINT_LOSS_WEIGHTS) == train_ds.num_keypoints else None),
).to(DEVICE)
if KEYPOINT_LOSS_WEIGHTS and len(KEYPOINT_LOSS_WEIGHTS) != train_ds.num_keypoints:
    print(f"WARNING: keypoint_loss_weights has {len(KEYPOINT_LOSS_WEIGHTS)} entries but "
          f"K={train_ds.num_keypoints}; falling back to uniform channel weights.")
angle_criterion = nn.SmoothL1Loss()
optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
# Linear warmup → cosine anneal (SequentialLR), stepped once per epoch.
_warmup = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=0.1, total_iters=WARMUP_EPOCHS)
_cosine = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, EPOCHS - WARMUP_EPOCHS))
scheduler = torch.optim.lr_scheduler.SequentialLR(
    optimizer, schedulers=[_warmup, _cosine], milestones=[WARMUP_EPOCHS])
scaler = torch.cuda.amp.GradScaler(enabled=USE_AMP)

print(f"Parameters: {sum(p.numel() for p in core_model.parameters()):,}")


# --- Helpers ---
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


def compute_loss(loader):
    model.eval()
    total_loss = 0.0
    with torch.no_grad():
        for batch in loader:
            imgs, hms, angle = unpack_batch(batch)
            pred, angle_pred = forward_model(imgs)
            l_hm = hm_criterion(pred, hms)
            l_dsnt = dsnt_coordinate_loss(pred, hms, dsnt_coords)
            loss = l_hm.item() + DSNT_LAMBDA * l_dsnt.item()
            if PREDICT_ANGLE:
                loss += ANGLE_LOSS_WEIGHT * angle_criterion(angle_pred.squeeze(-1), angle).item()
            total_loss += loss * imgs.size(0)
    return total_loss / len(loader.dataset)


def compute_pck(loader, threshold_px=5.0):
    """Percentage of Correct Keypoints: fraction of keypoints within <threshold> px
    of ground truth.  Measured at input resolution (192×192).
    Returns fraction in [0, 1]."""
    model.eval()
    correct = 0
    total = 0
    scale = INPUT_SIZE / HEATMAP_SIZE  # heatmap px → input px
    with torch.no_grad():
        for batch in loader:
            imgs, hms, _angle = unpack_batch(batch)
            pred, _angle_pred = forward_model(imgs)
            pk = soft_argmax(pred, dsnt_coords)       # (B, K, 2) in [-1,1]
            tk = soft_argmax(hms, dsnt_coords)
            pk_px = (pk + 1) * 0.5 * (HEATMAP_SIZE - 1)  # → heatmap px
            tk_px = (tk + 1) * 0.5 * (HEATMAP_SIZE - 1)
            dist = (pk_px - tk_px).pow(2).sum(-1).sqrt() * scale  # → input px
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


def save_sample_grid(epoch, save_path):
    """Save a 2x4 grid: [input, pred heatmaps, GT heatmaps, overlay] for first sample."""
    model.eval()
    imgs, hms, _angle = unpack_batch(next(iter(val_loader)))
    with torch.no_grad():
        pred, _angle_pred = forward_model(imgs)

    # Use first sample in batch
    img = imgs[0].cpu().permute(1, 2, 0).numpy()
    img = img * 0.22 + 0.45
    img = np.clip(img, 0, 1)

    gt_hm = hms[0].cpu().numpy()
    pred_hm = pred[0].cpu().numpy()

    gt_sum = gt_hm.mean(axis=0)
    pred_sum = pred_hm.mean(axis=0)

    fig, axes = plt.subplots(2, 4, figsize=(12, 6))
    axes[0, 0].imshow(img); axes[0, 0].set_title("Input")
    axes[0, 1].imshow(pred_sum, cmap="hot"); axes[0, 1].set_title("Pred (avg)")
    axes[0, 2].imshow(gt_sum, cmap="hot"); axes[0, 2].set_title("GT (avg)")
    # extent= is required: gt_sum is 48x48 and img is 192x192, so without it the
    # second imshow resets the axes to 0-47 and you see the top-left quarter of the
    # input zoomed 4x with GT at 1/4 of its true position.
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


# --- Training Loop ---
# Resume support: a chained job picks up from the last epoch a prior chunk finished,
# using full optimizer/scheduler/scaler state (not just weights) so the LR schedule and
# AMP scaling continue exactly where they left off rather than restarting cold.
STATE_PATH = CHECKPOINT_DIR / "trainer_state.pth"
COMPLETE_MARKER = CHECKPOINT_DIR / "TRAINING_COMPLETE"

if COMPLETE_MARKER.exists():
    print(f"{COMPLETE_MARKER} exists — all {EPOCHS} epochs already completed. Nothing to do.")
    sys.exit(0)

start_epoch = 1
log = {"train_loss": [], "val_loss": [], "val_pck5": [], "epoch": [], "val_angle_mae_deg": []}
best_val_loss = float("inf")
best_pck5 = 0.0

if STATE_PATH.exists():
    print(f"Resuming from {STATE_PATH} ...")
    state = torch.load(STATE_PATH, map_location=DEVICE, weights_only=False)
    core_model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    scaler.load_state_dict(state["scaler"])
    start_epoch = state["epoch"] + 1
    best_val_loss = state["best_val_loss"]
    best_pck5 = state["best_pck5"]
    log = state["log"]
    print(f"Resumed at epoch {start_epoch}/{EPOCHS} "
          f"(best_val_loss={best_val_loss:.6f}, best_pck5={best_pck5:.1%})")

t_start = time.time()

for epoch in range(start_epoch, EPOCHS + 1):
    # Train
    model.train()
    train_loss = 0.0
    for batch in train_loader:
        imgs, hms, angle = unpack_batch(batch)
        optimizer.zero_grad()

        # Combined loss: weighted heatmap MSE + soft-argmax (DSNT) coordinate loss
        # (+ auxiliary hinge-angle regression when PREDICT_ANGLE is enabled)
        with torch.cuda.amp.autocast(enabled=USE_AMP):
            pred, angle_pred = forward_model(imgs)
            l_hm = hm_criterion(pred, hms)
            l_dsnt = dsnt_coordinate_loss(pred, hms, dsnt_coords)
            loss = l_hm + DSNT_LAMBDA * l_dsnt
            if PREDICT_ANGLE:
                l_angle = angle_criterion(angle_pred.squeeze(-1), angle)
                loss = loss + ANGLE_LOSS_WEIGHT * l_angle

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        step_loss = l_hm.item() + DSNT_LAMBDA * l_dsnt.item()
        if PREDICT_ANGLE:
            step_loss += ANGLE_LOSS_WEIGHT * l_angle.item()
        train_loss += step_loss * imgs.size(0)
    train_loss /= len(train_loader.dataset)

    # Validate
    val_loss = compute_loss(val_loader)
    val_pck5 = compute_pck(val_loader)
    val_angle_mae = compute_angle_mae_deg(val_loader)

    # Log
    log["epoch"].append(epoch)
    log["train_loss"].append(train_loss)
    log["val_loss"].append(val_loss)
    log["val_pck5"].append(val_pck5)
    log["val_angle_mae_deg"].append(val_angle_mae)
    scheduler.step()

    elapsed = time.time() - t_start
    epochs_this_session = epoch - start_epoch + 1  # not `epoch`: a resumed job's clock starts at 0
    eta = (elapsed / epochs_this_session) * (EPOCHS - epoch)
    angle_str = f" | angle_MAE={val_angle_mae:.1f}deg" if val_angle_mae is not None else ""
    print(f"Epoch {epoch:3d}/{EPOCHS} | train={train_loss:.6f} | val={val_loss:.6f} | "
          f"PCK@5={val_pck5:.1%}{angle_str} | lr={scheduler.get_last_lr()[0]:.2e} | "
          f"{elapsed:.0f}s | ETA {eta:.0f}s")

    # Checkpoint — track both best loss and best PCK
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        torch.save(core_model.state_dict(), CHECKPOINT_DIR / "best.pth")
        print(f"  -> saved best.pth (val_loss={val_loss:.6f}, PCK@5={val_pck5:.1%})")
    if val_pck5 > best_pck5:
        best_pck5 = val_pck5
        torch.save(core_model.state_dict(), CHECKPOINT_DIR / "best_pck.pth")
        print(f"  -> saved best_pck.pth (PCK@5={val_pck5:.1%})")

    # Sample plot
    if epoch % 5 == 0 or epoch == 1:
        save_sample_grid(epoch, PLOTS_DIR / f"samples_epoch{epoch:03d}.png")

    # --- Time budget: checkpoint full trainer state and exit cleanly for a chained
    # resubmit, instead of letting Slurm SIGTERM this job mid-epoch. ---
    if TIME_BUDGET_MIN > 0 and (time.time() - t_start) > TIME_BUDGET_MIN * 60:
        torch.save({
            "epoch": epoch, "model": core_model.state_dict(),
            "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(), "best_val_loss": best_val_loss,
            "best_pck5": best_pck5, "log": log,
        }, STATE_PATH)
        print(f"PAUSED: time budget ({TIME_BUDGET_MIN:.0f} min) reached after epoch "
              f"{epoch}/{EPOCHS}. Trainer state saved to {STATE_PATH} for the next chained job.")
        sys.exit(0)


# --- Save final model & loss plot ---
torch.save(core_model.state_dict(), CHECKPOINT_DIR / "last.pth")

# All EPOCHS finished naturally (the loop only reaches here without hitting the time-budget
# sys.exit above). Mark complete so a stray extra chained job becomes a no-op, and drop the
# resume state — it's no longer needed and its optimizer/scheduler blobs are sizeable.
COMPLETE_MARKER.touch()
if STATE_PATH.exists():
    STATE_PATH.unlink()

fig, ax = plt.subplots()
ax.plot(log["epoch"], log["train_loss"], label="train")
ax.plot(log["epoch"], log["val_loss"], label="val")
ax.set_xlabel("Epoch"); ax.set_ylabel("Loss")
ax.set_title(f"Training curve - best val loss: {best_val_loss:.6f}")
ax.legend(); ax.grid(True, alpha=0.3)
fig.savefig(PLOTS_DIR / "loss_curve.png", dpi=120)
plt.close()

# PCK curve
fig, ax = plt.subplots()
ax.plot(log["epoch"], [p * 100 for p in log["val_pck5"]], label="PCK@5px", color="green")
ax.set_xlabel("Epoch"); ax.set_ylabel("PCK@5px (%)")
ax.set_title(f"PCK curve - best: {best_pck5*100:.1f}%")
ax.legend(); ax.grid(True, alpha=0.3)
fig.savefig(PLOTS_DIR / "pck_curve.png", dpi=120)
plt.close()

with open(RUN_DIR / "run_info.json", "w") as f:
    json.dump({
        "input_size": INPUT_SIZE, "heatmap_size": HEATMAP_SIZE,
        "heatmap_sigma": HEATMAP_SIGMA, "batch_size": BATCH_SIZE,
        "epochs": EPOCHS, "learning_rate": LEARNING_RATE,
        "warmup_epochs": WARMUP_EPOCHS, "weight_decay": WEIGHT_DECAY,
        "pos_weight": POS_WEIGHT, "dsnt_lambda": DSNT_LAMBDA,
        "keypoint_loss_weights": KEYPOINT_LOSS_WEIGHTS,
        "coordinate_angle_head": COORDINATE_ANGLE_HEAD,
        "base_channels": BASE_CHANNELS,
        "predict_angle": PREDICT_ANGLE, "angle_loss_weight": ANGLE_LOSS_WEIGHT,
        "num_keypoints": train_ds.num_keypoints,
        "best_val_loss": best_val_loss, "best_pck5": best_pck5,
        "best_pck5_epoch": int(np.argmax(log["val_pck5"])) + 1,
        "train_samples": len(train_ds),
        "val_samples": len(val_ds), "params": sum(p.numel() for p in core_model.parameters()),
        # Per-epoch curves, so a later iteration can tell "plateaued at epoch 30"
        # from "still climbing when the budget ran out" without re-reading the log.
        "history": log,
    }, f, indent=2)

rkt_config.snapshot(cfg, RUN_DIR, extra={
    "script": "train.py",
    "best_val_loss": best_val_loss,
    "best_pck5": best_pck5,
})

print(f"\nDone! Best val loss: {best_val_loss:.6f}  |  Best PCK@5: {best_pck5*100:.1f}%")
print(f"Checkpoints saved to: {CHECKPOINT_DIR}")
