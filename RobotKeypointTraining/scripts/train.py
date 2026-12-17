"""
Training script for the keypoint heatmap network.

Usage:
    cd D:/data/RobotKeypointTraining
    .venv/Scripts/python.exe scripts/train.py

Every constant below can be overridden per-run without editing this file:

    RKT_CONFIG='{"epochs": 40, "learning_rate": 2e-3}' python scripts/train.py
    RKT_CONFIG=configs/synth_v2.json RKT_RUN_DIR=runs/synth_015 python scripts/train.py

With neither set, the values here are used and output goes to checkpoints/. See
scripts/rkt_config.py, and configs/synth_v2.json for the 2026-10-14 recommended setup.

2026-10-14 changes, ON BY DEFAULT for every run since 2026-10-17
(training_common.V2_DEFAULTS; a config overrides single keys, "legacy_model": true
restores the pre-10/14 model):
  * rotation augmentation keypoints were rotated the wrong way (~22 px label error at
    +/-10 deg) — fixed in augment.py; black rotation corners replaced by reflection
  * coordinate loss and PCK count visible keypoints only, against the LABEL position
  * wide camera-realism augmentation (augment.py) instead of narrow brightness/gamma
  * softmax decode, presence head, viewpoint input ("view_features"; needs labels with
    camera pose, e.g. v007 — older sets get the all-zero "not valid" vector), angle
    uncertainty, detached angle head. synth_014's peak inputs stay opt-in
    ("angle_confidence_inputs").
  * EMA weights (evaluated, selected and saved as best.pth)
  * checkpoint selection on real-frame angle error vs BLE when "select_real_root" is set
  * resume state written after every epoch (from the synth_014 cluster copy)
  * "init_from": start from an existing checkpoint (e.g. synth_014's best.pth)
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

from dataset import KeypointHeatmapDataset, RealCropDataset
from model import load_inference_weights
import rkt_config
import training_common as tc


# --- Config ---
# cfg values come from RKT_CONFIG; each .get() default is the value this script
# used before it was parameterised.
cfg = tc.with_defaults(rkt_config.load_config())   # full v2 model unless "legacy_model"

DATA_ROOT = rkt_config.dataset_root(cfg)
RUN_PATHS = rkt_config.run_paths(cfg)
RUN_DIR = RUN_PATHS.root
CHECKPOINT_DIR = RUN_PATHS.checkpoints
PLOTS_DIR = RUN_PATHS.plots

INPUT_SIZE = cfg.get("input_size", 192)
HEATMAP_SIZE = cfg.get("heatmap_size", 48)
HEATMAP_SIGMA = cfg.get("heatmap_sigma", 1.5)
# 4x H100 profile: the model is tiny (~782k params), so training is DATA-LOADING bound.
BATCH_SIZE = cfg.get("batch_size", 128)
EPOCHS = cfg.get("epochs", 80)
WARMUP_EPOCHS = cfg.get("warmup_epochs", 4)
LEARNING_RATE = cfg.get("learning_rate", 4e-3)
WEIGHT_DECAY = cfg.get("weight_decay", 1e-5)
NUM_WORKERS = cfg.get("num_workers", 12)
USE_AMP = cfg.get("use_amp", True)
USE_DATAPARALLEL = cfg.get("use_dataparallel", True)
EMA_DECAY = cfg.get("ema_decay", 0.999)          # 0 disables EMA
VIEW_DROPOUT = cfg.get("view_dropout", 0.15)
AUGMENT = cfg.get("augment", {})                   # augment.AugmentConfig overrides
PHOTOMETRIC_STRENGTH = cfg.get("photometric_strength", 1.0)
# Checkpoint selection. "val_loss" (synthetic, the old behaviour), "synth_angle_mae",
# "real_angle_mae" or "real_pck5". The real ones need select_real_root: a real dataset
# whose VAL split is scored every epoch (its frozen TEST split is never read here).
SELECT_REAL_ROOT = cfg.get("select_real_root")
MODEL_OPTS = tc.model_options(cfg)
PREDICT_ANGLE = MODEL_OPTS["predict_angle"]
# Default for angle models is "synth_combined" = (100 - PCK@5 %) + angle MAE (deg). NOT
# val_loss: with angle_uncertainty the angle term is a beta-NLL weighted by the predicted
# sigma, so it RISES as the model gets more confident even while the angle error falls
# (synth_017: angle MAE 11.9 -> 9.0 deg over epochs 1-4 while val loss went up), and
# best.pth froze at epoch 1. The loss is a training signal, not a quality measure.
SELECT_METRIC = cfg.get("select_metric") or (
    "real_angle_mae" if SELECT_REAL_ROOT and PREDICT_ANGLE
    else "synth_combined" if PREDICT_ANGLE else "val_loss")
# Wall-clock budget for THIS process, in minutes. 0 = unlimited. Env takes priority so
# it's a scheduling knob (chained Slurm jobs), not a snapshotted scientific value.
TIME_BUDGET_MIN = float(os.environ.get("RKT_TIME_BUDGET_MINUTES", cfg.get("time_budget_minutes", 0)))

print(f"Run dir: {RUN_DIR}")
print(f"Dataset: {DATA_ROOT}")
if cfg:
    print(f"Config overrides: {cfg}")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {DEVICE}  |  visible CUDA devices: {torch.cuda.device_count()}")
print(f"Model options: {MODEL_OPTS}")
print(f"Checkpoint selection: {SELECT_METRIC}")


# --- Datasets ---
_ds_kw = dict(input_size=INPUT_SIZE, heatmap_size=HEATMAP_SIZE, heatmap_sigma=HEATMAP_SIGMA,
              return_dict=True, view_dim=MODEL_OPTS["view_dim"], view_dropout=VIEW_DROPOUT,
              augment_config=AUGMENT)
train_ds = KeypointHeatmapDataset(DATA_ROOT, split="train", augment=True,
                                  photometric_strength=PHOTOMETRIC_STRENGTH, **_ds_kw)
val_ds = KeypointHeatmapDataset(DATA_ROOT, split="val", augment=False, **_ds_kw)

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                          num_workers=NUM_WORKERS, pin_memory=True, drop_last=True,
                          persistent_workers=NUM_WORKERS > 0)
val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False,
                        num_workers=NUM_WORKERS, pin_memory=True,
                        persistent_workers=NUM_WORKERS > 0)
real_val_loader = None
if SELECT_REAL_ROOT:
    real_val_ds = RealCropDataset(rkt_config.resolve_repo_path(SELECT_REAL_ROOT), split="val",
                                  augment=False, test_frac=cfg.get("test_frac", 0.15),
                                  **{k: v for k, v in _ds_kw.items() if k != "view_dropout"})
    real_val_loader = DataLoader(real_val_ds, batch_size=BATCH_SIZE, shuffle=False,
                                 num_workers=min(4, NUM_WORKERS), pin_memory=True)
elif SELECT_METRIC.startswith("real_"):
    sys.exit(f"select_metric={SELECT_METRIC} needs select_real_root")


# --- Model, Loss, Optimiser ---
model = tc.build_model(cfg, train_ds.num_keypoints).to(DEVICE)
INIT_FROM = cfg.get("init_from")
if INIT_FROM:
    init_path = rkt_config.resolve_repo_path(INIT_FROM)
    print(f"Initialising from {init_path}")
    load_inference_weights(model, torch.load(init_path, map_location=DEVICE, weights_only=True))
if USE_DATAPARALLEL and torch.cuda.device_count() > 1:
    print(f"Wrapping model in nn.DataParallel across {torch.cuda.device_count()} GPUs")
    model = nn.DataParallel(model)
core_model = tc.core(model)

losses = tc.KeypointLosses(cfg, train_ds.num_keypoints).to(DEVICE)
optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY) \
    if cfg.get("adamw", False) else \
    torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
_warmup = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=0.1, total_iters=WARMUP_EPOCHS)
_cosine = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, EPOCHS - WARMUP_EPOCHS))
scheduler = torch.optim.lr_scheduler.SequentialLR(
    optimizer, schedulers=[_warmup, _cosine], milestones=[WARMUP_EPOCHS])
scaler = torch.amp.GradScaler("cuda", enabled=USE_AMP and DEVICE.type == "cuda")
ema = tc.ModelEMA(model, decay=EMA_DECAY) if EMA_DECAY > 0 else None

print(f"Parameters: {sum(p.numel() for p in core_model.parameters()):,}")


def eval_model():
    """The weights that get evaluated, selected and saved: EMA when enabled."""
    return ema.ema if ema is not None else core_model


def selection_value(syn_m, real_m):
    """Lower is better."""
    if SELECT_METRIC == "val_loss":
        return syn_m["loss"]
    if SELECT_METRIC == "synth_angle_mae":
        return syn_m.get("angle_mae_deg", float("inf"))
    if SELECT_METRIC == "synth_combined":
        # 1 PCK@5 point weighs the same as 1 degree of angle error.
        return (1.0 - syn_m.get("pck5", 0.0)) * 100.0 + syn_m.get("angle_mae_deg", float("inf"))
    if SELECT_METRIC == "real_angle_mae":
        return real_m.get("angle_mae_deg", float("inf"))
    if SELECT_METRIC == "real_pck5":
        return -real_m.get("pck5", 0.0)
    raise ValueError(f"unknown select_metric {SELECT_METRIC}")


def save_sample_grid(epoch, save_path):
    """Input, predicted/GT heatmaps and an overlay for the first val sample."""
    m = eval_model()
    m.eval()
    batch = tc.to_device(next(iter(val_loader)), DEVICE)
    with torch.no_grad():
        out = tc.run_model(m, batch)
    img = np.clip(batch["image"][0].cpu().permute(1, 2, 0).numpy() * 0.22 + 0.45, 0, 1)
    gt_hm = batch["heatmaps"][0].cpu().numpy()
    pred_hm = out["heatmaps"][0].float().cpu().numpy()

    fig, axes = plt.subplots(2, 4, figsize=(12, 6))
    axes[0, 0].imshow(img); axes[0, 0].set_title("Input")
    axes[0, 1].imshow(pred_hm.mean(axis=0), cmap="hot"); axes[0, 1].set_title("Pred (avg)")
    axes[0, 2].imshow(gt_hm.mean(axis=0), cmap="hot"); axes[0, 2].set_title("GT (avg)")
    # extent= is required: the heatmap is 48x48 and the image 192x192.
    axes[0, 3].imshow(img)
    axes[0, 3].imshow(gt_hm.mean(axis=0), cmap="hot", alpha=0.5,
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
STATE_PATH = CHECKPOINT_DIR / "trainer_state.pth"
COMPLETE_MARKER = CHECKPOINT_DIR / "TRAINING_COMPLETE"

if COMPLETE_MARKER.exists():
    print(f"{COMPLETE_MARKER} exists — all {EPOCHS} epochs already completed. Nothing to do.")
    sys.exit(0)

start_epoch = 1
log = {"epoch": [], "train_loss": [], "val": [], "real_val": []}
best_value = float("inf")
best_epoch = 0

if STATE_PATH.exists():
    print(f"Resuming from {STATE_PATH} ...")
    state = torch.load(STATE_PATH, map_location=DEVICE, weights_only=False)
    core_model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    scaler.load_state_dict(state["scaler"])
    if ema is not None and state.get("ema"):
        ema.load_state_dict(state["ema"])
    start_epoch = state["epoch"] + 1
    best_value = state["best_value"]
    best_epoch = state["best_epoch"]
    log = state["log"]
    print(f"Resumed at epoch {start_epoch}/{EPOCHS} (best {SELECT_METRIC}={best_value:.4f} "
          f"at epoch {best_epoch})")

t_start = time.time()

for epoch in range(start_epoch, EPOCHS + 1):
    model.train()
    train_loss, n_seen = 0.0, 0
    for batch in train_loader:
        batch = tc.to_device(batch, DEVICE)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=DEVICE.type, enabled=USE_AMP and DEVICE.type == "cuda"):
            out = tc.run_model(model, batch)
        loss, terms = losses(out, batch)        # losses run in fp32
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        if ema is not None:
            ema.update(model)
        bs = batch["image"].shape[0]
        train_loss += terms["total"] * bs
        n_seen += bs
    train_loss /= max(n_seen, 1)
    scheduler.step()

    m_eval = eval_model()
    syn_m = tc.evaluate(m_eval, val_loader, losses, DEVICE, INPUT_SIZE, HEATMAP_SIZE)
    real_m = (tc.evaluate(m_eval, real_val_loader, losses, DEVICE, INPUT_SIZE, HEATMAP_SIZE)
              if real_val_loader is not None else {})

    log["epoch"].append(epoch)
    log["train_loss"].append(train_loss)
    log["val"].append(syn_m)
    log["real_val"].append(real_m)

    elapsed = time.time() - t_start
    epochs_this_session = epoch - start_epoch + 1  # a resumed job's clock starts at 0
    eta = (elapsed / epochs_this_session) * (EPOCHS - epoch)
    print(f"Epoch {epoch:3d}/{EPOCHS} | train={train_loss:.5f} | "
          f"{tc.format_metrics('val', syn_m)}"
          f"{' | ' + tc.format_metrics('real', real_m) if real_m else ''} | "
          f"lr={scheduler.get_last_lr()[0]:.2e} | {elapsed:.0f}s | ETA {eta:.0f}s")

    value = selection_value(syn_m, real_m)
    if value < best_value:
        best_value, best_epoch = value, epoch
        torch.save(m_eval.state_dict(), CHECKPOINT_DIR / "best.pth")
        print(f"  -> saved best.pth ({SELECT_METRIC}={value:.4f})")
    # Raw (non-EMA) weights too, so an EMA problem can always be ruled out.
    torch.save(core_model.state_dict(), CHECKPOINT_DIR / "last_raw.pth")

    if epoch % 5 == 0 or epoch == 1:
        save_sample_grid(epoch, PLOTS_DIR / f"samples_epoch{epoch:03d}.png")

    # Resume state after EVERY epoch (temp file, then swapped in), so a job Slurm kills
    # mid-epoch loses at most that epoch and the next chained job resumes.
    tmp_state = STATE_PATH.with_name(STATE_PATH.name + ".tmp")
    torch.save({
        "epoch": epoch, "model": core_model.state_dict(),
        "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
        "scaler": scaler.state_dict(), "ema": ema.state_dict() if ema is not None else None,
        "best_value": best_value, "best_epoch": best_epoch, "log": log,
    }, tmp_state)
    os.replace(tmp_state, STATE_PATH)

    # Pause before an epoch that would not finish inside the budget; exit 0 so the
    # chained resubmit picks up from STATE_PATH.
    if TIME_BUDGET_MIN > 0 and epoch < EPOCHS:
        session_s = time.time() - t_start
        if session_s + session_s / epochs_this_session > TIME_BUDGET_MIN * 60:
            print(f"PAUSED: another epoch (~{session_s / epochs_this_session / 60:.0f} min) would "
                  f"exceed the {TIME_BUDGET_MIN:.0f} min budget after epoch {epoch}/{EPOCHS}. "
                  f"Resume state is in {STATE_PATH} for the next chained job.")
            sys.exit(0)


# --- Save final model & curves ---
torch.save(eval_model().state_dict(), CHECKPOINT_DIR / "last.pth")
COMPLETE_MARKER.touch()
if STATE_PATH.exists():
    STATE_PATH.unlink()

fig, ax = plt.subplots()
ax.plot(log["epoch"], log["train_loss"], label="train")
ax.plot(log["epoch"], [m["loss"] for m in log["val"]], label="val")
ax.set_xlabel("Epoch"); ax.set_ylabel("Loss")
ax.set_title(f"Training curve - best {SELECT_METRIC} epoch {best_epoch}")
ax.legend(); ax.grid(True, alpha=0.3)
fig.savefig(PLOTS_DIR / "loss_curve.png", dpi=120)
plt.close()

fig, ax = plt.subplots()
ax.plot(log["epoch"], [m.get("pck5", 0) * 100 for m in log["val"]], label="synth PCK@5px", color="green")
if any(log["real_val"]):
    ax.plot(log["epoch"], [m.get("pck5", 0) * 100 for m in log["real_val"]], label="real PCK@5px")
ax.set_xlabel("Epoch"); ax.set_ylabel("PCK@5px (%), visible keypoints")
ax.legend(); ax.grid(True, alpha=0.3)
fig.savefig(PLOTS_DIR / "pck_curve.png", dpi=120)
plt.close()

if PREDICT_ANGLE:
    fig, ax = plt.subplots()
    ax.plot(log["epoch"], [m.get("angle_mae_deg") for m in log["val"]], label="synth val")
    if any(log["real_val"]):
        ax.plot(log["epoch"], [m.get("angle_mae_deg") for m in log["real_val"]], label="real val (BLE)")
    ax.set_xlabel("Epoch"); ax.set_ylabel("Angle MAE (deg)")
    ax.legend(); ax.grid(True, alpha=0.3)
    fig.savefig(PLOTS_DIR / "angle_curve.png", dpi=120)
    plt.close()

best_idx = log["epoch"].index(best_epoch) if best_epoch in log["epoch"] else -1
with open(RUN_DIR / "run_info.json", "w") as f:
    json.dump({
        "input_size": INPUT_SIZE, "heatmap_size": HEATMAP_SIZE,
        "heatmap_sigma": HEATMAP_SIGMA, "batch_size": BATCH_SIZE,
        "epochs": EPOCHS, "learning_rate": LEARNING_RATE,
        "warmup_epochs": WARMUP_EPOCHS, "weight_decay": WEIGHT_DECAY,
        "keypoint_loss_weights": cfg.get("keypoint_loss_weights", [1.0, 1.0, 2.0]),
        **MODEL_OPTS,
        "angle_loss_weight": cfg.get("angle_loss_weight", 0.0),
        "ema_decay": EMA_DECAY, "select_metric": SELECT_METRIC,
        "num_keypoints": train_ds.num_keypoints,
        "best_epoch": best_epoch, "best_value": best_value,
        "best_val": log["val"][best_idx] if log["val"] else None,
        "best_real_val": log["real_val"][best_idx] if log["real_val"] else None,
        "train_samples": len(train_ds), "val_samples": len(val_ds),
        "params": sum(p.numel() for p in core_model.parameters()),
        "history": log,
    }, f, indent=2)

rkt_config.snapshot(cfg, RUN_DIR, extra={
    "script": "train.py", "select_metric": SELECT_METRIC,
    "best_value": best_value, "best_epoch": best_epoch,
})

print(f"\nDone! Best {SELECT_METRIC}: {best_value:.4f} at epoch {best_epoch}")
print(f"Checkpoints saved to: {CHECKPOINT_DIR}")
