"""
Fine-tune the synthetic-trained keypoint model on real-device forearm crops.

Usage:
    cd D:/data/RobotKeypointTraining
    .venv/Scripts/python.exe scripts/fine_tune.py datasets/real/v004  [--epochs 15] [--real-frac 0.3]

The real dataset may use either layout — both are accepted:
    real_*.png  +  labels/real_*.json            (flat)
    images/real_*.png  +  labels/real_*.json     (as written by the device)

The script:
    1. Loads the synthetic train+val datasets
    2. Splits the real dataset into train / val / frozen test (see FROZEN TEST below)
    3. Resumes from checkpoints/best.pth (or RKT_RESUME_FROM / "resume_from"), building
       the SAME architecture the checkpoint was trained with unless the config
       explicitly changes it (e.g. "view_features": true on top of synth_014)
    4. Trains mixed batches at low LR (~1e-4); mix set by --real-frac
    5. Selects on real-val angle MAE vs BLE (angle models) or real-val PCK@5
    6. Saves checkpoints/fine_tuned.pth (EMA weights) within a structured iteration
    7. Exports artifacts/model.onnx WITH every head the model has, plus provenance.
       (It used to always export a heatmap-only graph, silently dropping the angle head.)

FROZEN TEST SPLIT
    real-val is the selection metric, so it drifts optimistic across repeated
    fine-tunes. A fixed fraction (--test-frac, default 0.15) is carved off first under
    a seed that never changes, and this script never loads it. Score it with
    scripts/evaluate.py, the only place the holdout is read.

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
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))

# RealCropDataset now lives in dataset.py; re-exported here because evaluate.py and
# evaluate_real_angle.py import it from fine_tune.
from dataset import KeypointHeatmapDataset, RealCropDataset  # noqa: F401
from model import KeypointHeatmapNet, load_inference_weights, model_kwargs_from_state
import rkt_config
import training_common as tc


# --- Config ---
cfg = rkt_config.load_config()

DATA_ROOT = rkt_config.dataset_root(cfg)
INPUT_SIZE = cfg.get("input_size", 192)
HEATMAP_SIZE = cfg.get("heatmap_size", 48)
HEATMAP_SIGMA = cfg.get("heatmap_sigma", 1.5)
# Total samples per step. The synthetic/real split within it is derived from
# --real-frac at runtime rather than fixed here.
BATCH_SIZE = cfg.get("batch_size", 16)
LEARNING_RATE = cfg.get("learning_rate", 1e-4)
EPOCHS = cfg.get("epochs", 20)
REAL_FRAC = cfg.get("real_frac", 0.5)
TEST_FRAC = cfg.get("test_frac", 0.15)
NUM_WORKERS = cfg.get("num_workers", 8)  # the synthetic loader dominates epoch time
EMA_DECAY = cfg.get("ema_decay", 0.998)
VIEW_DROPOUT = cfg.get("view_dropout", 0.15)
AUGMENT = cfg.get("augment", {})
REAL_PHOTOMETRIC_STRENGTH = cfg.get("real_photometric_strength", 0.35)
SYNTH_PHOTOMETRIC_STRENGTH = cfg.get("photometric_strength", 1.0)
# Cap on optimizer steps per epoch (0 = a full pass over the synthetic loader, the
# behaviour every cluster run has used). For quick local experiments on a large parent.
STEPS_PER_EPOCH = int(cfg.get("steps_per_epoch", 0))
# Crop-scale consistency (training_common.crop_consistency_loss): each real training frame
# is also re-cropped at an independent random size and the two angle outputs are pulled
# together. 0 = off (no pairs are built, behaviour identical to before).
CROP_CONSISTENCY_W = float(cfg.get("crop_consistency_weight", 0.0))
CROP_CONSISTENCY_HUBER = float(cfg.get("crop_consistency_huber_deg", 2.0))
# Wall-clock budget for THIS process, in minutes — see train.py.
TIME_BUDGET_MIN = float(os.environ.get("RKT_TIME_BUDGET_MINUTES", cfg.get("time_budget_minutes", 0)))

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Config keys that change the architecture. When none is set the fine-tune keeps the
# checkpoint's own architecture; any that IS set overrides it.
_ARCH_KEYS = {"decode": "decode", "presence_head": "presence_head",
              "angle_uncertainty": "angle_uncertainty", "angle_detach": "angle_detach",
              "angle_confidence_inputs": "angle_confidence_inputs",
              "coordinate_angle_head": "coordinate_angle_head",
              "base_channels": "base_channels", "heatmap_size": "heatmap_size"}


def split_batch(total: int, real_frac: float):
    """Split a batch into (synthetic, real) counts for a target real fraction.

    Both sides are clamped to >=1: a zero-size loader would either drop the real
    signal entirely or divide by zero in the epoch loop.
    """
    real = max(1, min(total - 1, round(total * real_frac)))
    return total - real, real


def resolve_architecture(resume_state: dict, num_keypoints: int) -> dict:
    kw = model_kwargs_from_state(resume_state, num_keypoints)
    explicit = tc.model_options(cfg)
    for cfg_key, kw_key in _ARCH_KEYS.items():
        if cfg_key in cfg:
            kw[kw_key] = explicit[kw_key]
    if "view_features" in cfg:
        kw["view_dim"] = explicit["view_dim"]
    if "angle_loss_weight" in cfg:
        kw["predict_angle"] = explicit["predict_angle"]
    return kw


def save_sample_grid(model, loader, save_path):
    """Input, predicted/GT heatmaps and an overlay for one real val crop — the
    domain-gap failure only shows up against real crops."""
    model.eval()
    batch = tc.to_device(next(iter(loader)), DEVICE)
    with torch.no_grad():
        out = tc.run_model(model, batch)
    img = np.clip(batch["image"][0].cpu().permute(1, 2, 0).numpy() * 0.22 + 0.45, 0, 1)
    gt_hm = batch["heatmaps"][0].cpu().numpy()
    pred_hm = out["heatmaps"][0].float().cpu().numpy()
    fig, axes = plt.subplots(2, 4, figsize=(12, 6))
    axes[0, 0].imshow(img); axes[0, 0].set_title("Input (real)")
    axes[0, 1].imshow(pred_hm.mean(axis=0), cmap="hot"); axes[0, 1].set_title("Pred (avg)")
    axes[0, 2].imshow(gt_hm.mean(axis=0), cmap="hot"); axes[0, 2].set_title("GT (avg)")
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
                             "never trained or selected on (default %(default)s).")
    args = parser.parse_args()

    run_paths = rkt_config.run_paths(cfg)
    run_dir, checkpoint_dir = run_paths.root, run_paths.checkpoints
    artifact_dir, plots_dir = run_paths.artifacts, run_paths.plots

    synth_batch, real_batch = split_batch(BATCH_SIZE, args.real_frac)
    real_path = rkt_config.resolve_repo_path(args.real_dir)
    if not real_path.exists():
        print(f"ERROR: Real data dir not found: {real_path}")
        sys.exit(1)

    # --- Model: architecture from the checkpoint being resumed ---
    best_path = rkt_config.resume_from(cfg)
    if not best_path.exists():
        print(f"ERROR: resume checkpoint not found: {best_path}")
        sys.exit(1)
    resume_state = torch.load(str(best_path), map_location="cpu", weights_only=True)
    num_keypoints = int(resume_state["head.3.weight"].shape[0])
    arch = resolve_architecture(resume_state, num_keypoints)
    model = KeypointHeatmapNet(**arch).to(DEVICE)
    print(f"\nLoading checkpoint: {best_path}")
    print(f"Architecture: {arch}")
    load_inference_weights(model, resume_state)
    predict_angle = model.predict_angle

    # Loss config: the angle loss only exists when the model has an angle head.
    loss_cfg = dict(cfg)
    if predict_angle and float(cfg.get("angle_loss_weight", 0.0)) <= 0:
        loss_cfg["angle_loss_weight"] = 0.3   # synth_014's value; keeps the head trained
    if not predict_angle:
        loss_cfg["angle_loss_weight"] = 0.0
    use_consistency = CROP_CONSISTENCY_W > 0 and predict_angle
    if CROP_CONSISTENCY_W > 0 and not predict_angle:
        print("WARNING: crop_consistency_weight is set but the model has no angle head; ignored.")

    # --- Datasets ---
    print(f"Device: {DEVICE}")
    ds_kw = dict(input_size=INPUT_SIZE, heatmap_size=HEATMAP_SIZE, heatmap_sigma=HEATMAP_SIGMA,
                 return_dict=True, view_dim=model.view_dim, view_dropout=VIEW_DROPOUT,
                 augment_config=AUGMENT)
    syn_train = KeypointHeatmapDataset(DATA_ROOT, split="train", augment=True,
                                       photometric_strength=SYNTH_PHOTOMETRIC_STRENGTH, **ds_kw)
    syn_val = KeypointHeatmapDataset(DATA_ROOT, split="val", augment=False, **ds_kw)
    real_train = RealCropDataset(real_path, split="train", test_frac=args.test_frac, augment=True,
                                 photometric_strength=REAL_PHOTOMETRIC_STRENGTH,
                                 crop_pairs=use_consistency, **ds_kw)
    real_val = RealCropDataset(real_path, split="val", test_frac=args.test_frac, augment=False,
                               **ds_kw)

    select_metric = cfg.get("select_metric") or ("real_angle_mae" if predict_angle else "real_pck5")
    # The same val frames re-cropped to the largest square around the arm. real_val alone
    # shares the training crops' angle/scale correlation, so selecting on it picks the
    # epoch that exploits crop scale best (ft_014: 6.3 deg there, +23 deg bias at flexion
    # with full-size crops — see evaluate_crop_robustness.py).
    real_val_full = (RealCropDataset(real_path, split="val", test_frac=args.test_frac,
                                     augment=False, crop_override="full", **ds_kw)
                     if select_metric == "real_angle_mae_crop_robust" else None)

    print(f"\nSynthetic: train={len(syn_train)} val={len(syn_val)}")
    print(f"Real:      train={len(real_train)} val={len(real_val)} "
          f"(+ frozen holdout, scored separately by evaluate.py)")

    syn_train_loader = DataLoader(syn_train, batch_size=synth_batch, shuffle=True,
                                  num_workers=NUM_WORKERS, pin_memory=True, drop_last=True,
                                  persistent_workers=NUM_WORKERS > 0)
    real_train_loader = DataLoader(real_train, batch_size=real_batch, shuffle=True,
                                   num_workers=min(4, NUM_WORKERS), pin_memory=True, drop_last=True,
                                   persistent_workers=NUM_WORKERS > 0)
    syn_val_loader = DataLoader(syn_val, batch_size=max(BATCH_SIZE, 64), shuffle=False,
                                num_workers=NUM_WORKERS, pin_memory=True)
    real_val_loader = DataLoader(real_val, batch_size=max(BATCH_SIZE, 64), shuffle=False,
                                 num_workers=min(4, NUM_WORKERS), pin_memory=True)
    real_val_full_loader = (DataLoader(real_val_full, batch_size=max(BATCH_SIZE, 64), shuffle=False,
                                       num_workers=min(4, NUM_WORKERS), pin_memory=True)
                            if real_val_full is not None else None)

    if torch.cuda.device_count() > 1:
        print(f"Using DataParallel across {torch.cuda.device_count()} GPUs")
        model = nn.DataParallel(model)
    core_model = tc.core(model)

    losses = tc.KeypointLosses(loss_cfg, num_keypoints).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    ema = tc.ModelEMA(model, decay=EMA_DECAY, ramp=200) if EMA_DECAY > 0 else None

    def selection_value(real_m, real_full_m=None):
        if select_metric == "real_angle_mae":
            return real_m.get("angle_mae_deg", float("inf"))
        if select_metric == "real_angle_mae_crop_robust":
            # The worse of the two: an epoch is only as good as its weaker crop.
            return max(real_m.get("angle_mae_deg", float("inf")),
                       (real_full_m or {}).get("angle_mae_deg", float("inf")))
        if select_metric == "real_pck5":
            return -real_m.get("pck5", 0.0)
        raise ValueError(f"unknown select_metric {select_metric}")

    print(f"Run dir: {run_dir}")
    print(f"Synthetic dataset: {DATA_ROOT}")
    print(f"Real dataset: {real_path}")
    print(f"Fine-tune LR: {LEARNING_RATE:.0e}, epochs: {args.epochs}, select on {select_metric}")
    print(f"Batch: {synth_batch} syn + {real_batch} real "
          f"(~{real_batch/(synth_batch+real_batch)*100:.0f}% real, requested {args.real_frac:.0%})")
    if use_consistency:
        print(f"Crop-scale consistency: weight {CROP_CONSISTENCY_W}, huber {CROP_CONSISTENCY_HUBER} deg "
              f"(+{real_batch} re-cropped real copies per step)")

    # --- Training loop ---
    STATE_PATH = checkpoint_dir / "trainer_state.pth"
    COMPLETE_MARKER = checkpoint_dir / "TRAINING_COMPLETE"
    if COMPLETE_MARKER.exists():
        print(f"{COMPLETE_MARKER} exists — all {args.epochs} epochs already completed. Nothing to do.")
        sys.exit(0)

    start_epoch = 1
    best_value, best_epoch = float("inf"), 0
    history = {"epoch": [], "syn_val": [], "real_val": [], "real_val_full": []}

    if STATE_PATH.exists():
        print(f"Resuming from {STATE_PATH} ...")
        state = torch.load(STATE_PATH, map_location=DEVICE, weights_only=False)
        core_model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        if ema is not None and state.get("ema"):
            ema.load_state_dict(state["ema"])
        start_epoch = state["epoch"] + 1
        best_value, best_epoch = state["best_value"], state["best_epoch"]
        history = state["history"]
        history.setdefault("real_val_full", [])
        print(f"Resumed at epoch {start_epoch}/{args.epochs} "
              f"(best {select_metric}={best_value:.4f} at epoch {best_epoch})")

    t0 = time.time()
    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        train_loss, n_batches = 0.0, 0
        cons_sum, gap_sum = 0.0, 0.0
        real_iter = iter(real_train_loader)
        for syn_batch in syn_train_loader:
            try:
                real_b = next(real_iter)
            except StopIteration:
                real_iter = iter(real_train_loader)
                real_b = next(real_iter)
            pair = {k: real_b.pop(k) for k in ("image2", "view2", "pair_valid") if k in real_b}
            batch = tc.to_device(tc.cat_batches(syn_batch, real_b), DEVICE)

            optimizer.zero_grad(set_to_none=True)
            if use_consistency:
                # One forward over [synthetic | real | real re-cropped] so BatchNorm sees a
                # single batch; the supervised losses read only the first two parts.
                pair = tc.to_device(pair, DEVICE)
                n_main = batch["image"].shape[0]
                out_all = tc.run_model(model, {
                    "image": torch.cat([batch["image"], pair["image2"]], 0),
                    "view": torch.cat([batch["view"], pair["view2"]], 0)})
                out = {k: v[:n_main] for k, v in out_all.items() if torch.is_tensor(v)}
                loss, terms = losses(out, batch)
                l_cons, gap = tc.crop_consistency_loss(
                    out_all["angle"][n_main - real_batch:n_main], out_all["angle"][n_main:],
                    pair["pair_valid"], CROP_CONSISTENCY_HUBER)
                loss = loss + CROP_CONSISTENCY_W * l_cons
                terms["total"] += CROP_CONSISTENCY_W * float(l_cons.detach())
                cons_sum += float(l_cons.detach())
                gap_sum += gap
            else:
                out = tc.run_model(model, batch)
                loss, terms = losses(out, batch)
            loss.backward()
            optimizer.step()
            if ema is not None:
                ema.update(model)
            train_loss += terms["total"]
            n_batches += 1
            if STEPS_PER_EPOCH > 0 and n_batches >= STEPS_PER_EPOCH:
                break
        train_loss /= max(n_batches, 1)
        scheduler.step()
        cons_txt = (f" | crop-cons={cons_sum / max(n_batches, 1):.4f} "
                    f"gap={gap_sum / max(n_batches, 1):.2f}deg" if use_consistency else "")

        m_eval = ema.ema if ema is not None else core_model
        syn_m = tc.evaluate(m_eval, syn_val_loader, losses, DEVICE, INPUT_SIZE, HEATMAP_SIZE,
                            max_batches=cfg.get("synth_val_max_batches", 200))
        real_m = (tc.evaluate(m_eval, real_val_loader, losses, DEVICE, INPUT_SIZE, HEATMAP_SIZE)
                  if len(real_val) > 0 else {})
        real_full_m = (tc.evaluate(m_eval, real_val_full_loader, losses, DEVICE, INPUT_SIZE, HEATMAP_SIZE)
                       if real_val_full_loader is not None and len(real_val_full) > 0 else {})
        history["epoch"].append(epoch)
        history["syn_val"].append(syn_m)
        history["real_val"].append(real_m)
        history["real_val_full"].append(real_full_m)

        full_txt = (f" | real full-crop angle MAE={real_full_m['angle_mae_deg']:.2f}deg "
                    f"bias={real_full_m['angle_bias_deg']:+.2f}"
                    if "angle_mae_deg" in real_full_m else "")
        print(f"Epoch {epoch:3d}/{args.epochs} | train={train_loss:.5f}{cons_txt} | "
              f"{tc.format_metrics('syn', syn_m)} | {tc.format_metrics('real', real_m)}{full_txt} | "
              f"lr={scheduler.get_last_lr()[0]:.2e} | {time.time() - t0:.0f}s")

        value = selection_value(real_m, real_full_m) if real_m else float("inf")
        if value < best_value:
            best_value, best_epoch = value, epoch
            torch.save(m_eval.state_dict(), checkpoint_dir / "fine_tuned.pth")
            print(f"  -> saved fine_tuned.pth ({select_metric}={value:.4f})")

        if len(real_val) > 0 and (epoch % 5 == 0 or epoch == 1):
            save_sample_grid(m_eval, real_val_loader, plots_dir / f"samples_epoch{epoch:03d}.png")

        tmp_state = STATE_PATH.with_name(STATE_PATH.name + ".tmp")
        torch.save({
            "epoch": epoch, "model": core_model.state_dict(),
            "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
            "ema": ema.state_dict() if ema is not None else None,
            "best_value": best_value, "best_epoch": best_epoch, "history": history,
        }, tmp_state)
        os.replace(tmp_state, STATE_PATH)

        if TIME_BUDGET_MIN > 0 and epoch < args.epochs:
            session_s = time.time() - t0
            per_epoch = session_s / (epoch - start_epoch + 1)
            if session_s + per_epoch > TIME_BUDGET_MIN * 60:
                print(f"PAUSED: another epoch (~{per_epoch / 60:.0f} min) would exceed the "
                      f"{TIME_BUDGET_MIN:.0f} min budget after epoch {epoch}/{args.epochs}. "
                      f"Resume state is in {STATE_PATH} for the next chained job.")
                sys.exit(0)

    COMPLETE_MARKER.touch()
    if STATE_PATH.exists():
        STATE_PATH.unlink()
    if best_epoch == 0:
        print("ERROR: no epoch produced a real-val score; nothing to export.")
        sys.exit(1)

    # --- Curves ---
    fig, ax = plt.subplots()
    ax.plot(history["epoch"], [m.get("pck5", 0) * 100 for m in history["syn_val"]], label="syn PCK@5px")
    ax.plot(history["epoch"], [m.get("pck5", 0) * 100 for m in history["real_val"]], label="real PCK@5px")
    ax.set_xlabel("Epoch"); ax.set_ylabel("PCK@5px (%), visible keypoints")
    ax.set_title(f"Fine-tune - best {select_metric} epoch {best_epoch}")
    ax.legend(); ax.grid(True, alpha=0.3)
    fig.savefig(plots_dir / "pck_curve.png", dpi=120)
    plt.close(fig)
    if predict_angle:
        fig, ax = plt.subplots()
        ax.plot(history["epoch"], [m.get("angle_mae_deg") for m in history["syn_val"]], label="synth")
        ax.plot(history["epoch"], [m.get("angle_mae_deg") for m in history["real_val"]], label="real (BLE)")
        ax.set_xlabel("Epoch"); ax.set_ylabel("Angle MAE (deg)")
        ax.legend(); ax.grid(True, alpha=0.3)
        fig.savefig(plots_dir / "angle_curve.png", dpi=120)
        plt.close(fig)

    # --- Export ONNX: every head the model has ---
    onnx_path = artifact_dir / "model.onnx"
    print(f"\nBest {select_metric}: {best_value:.4f} (epoch {best_epoch})")
    print(f"Exporting ONNX to {onnx_path} ...")
    export_state = torch.load(str(checkpoint_dir / "fine_tuned.pth"), map_location="cpu",
                              weights_only=True)
    export_model = tc.load_for_export(export_state, num_keypoints)
    outputs = tc.export_onnx(export_model, onnx_path, INPUT_SIZE)

    info_path = run_dir / "run_info.json"
    if not info_path.exists():
        parent_info = rkt_config.metadata_dir_for_checkpoint(best_path) / "run_info.json"
        info = json.load(open(parent_info)) if parent_info.exists() else {
            "input_size": INPUT_SIZE, "heatmap_size": HEATMAP_SIZE,
            "num_keypoints": num_keypoints,
        }
    else:
        with open(info_path) as f:
            info = json.load(f)
    info.update(arch)
    info.update({
        "fine_tuned": True,
        "fine_tune_real_samples": len(real_train) + len(real_val),
        "fine_tune_epochs": args.epochs,
        "fine_tune_real_frac": args.real_frac,
        "fine_tune_batch": {"synthetic": synth_batch, "real": real_batch},
        "fine_tune_select_metric": select_metric,
        "fine_tune_best_value": best_value,
        "fine_tune_best_epoch": best_epoch,
        "fine_tune_best_real_val": history["real_val"][history["epoch"].index(best_epoch)],
        "fine_tune_resumed_from": str(best_path),
        "fine_tune_history": history,
    })
    with open(info_path, "w") as f:
        json.dump(info, f, indent=2)

    from provenance import write_provenance
    write_provenance(checkpoint_dir / "fine_tuned.pth", onnx_path, extra={
        "num_keypoints": num_keypoints, "architecture": arch, "outputs": outputs,
        "inputs": ["image", "view"] if export_model.view_dim else ["image"],
        "fine_tune_real_samples": len(real_train) + len(real_val),
        "fine_tune_select_metric": select_metric, "fine_tune_best_value": best_value,
    })

    rkt_config.snapshot(cfg, run_dir, extra={
        "script": "fine_tune.py", "real_dir": str(real_path),
        "real_frac": args.real_frac, "test_frac": args.test_frac, "epochs": args.epochs,
        "resumed_from": str(best_path), "select_metric": select_metric,
        "best_value": best_value, "best_epoch": best_epoch,
    })

    print(f"Exported {onnx_path}  outputs={outputs}")
    print(f"\nCopy to the Unity project (BOTH files):")
    print(f"  {onnx_path}")
    print(f"  {onnx_path.parent / 'model_provenance.json'}")


if __name__ == "__main__":
    main()
