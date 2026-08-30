"""Train KeypointHeatmapNet from scratch using only labeled real captures.

The frozen real holdout defined by ``HOLDOUT_SEED`` is never loaded for training or
model selection. Synthetic data and synthetic checkpoints are not loaded at all.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))

import fine_tune as ft
import rkt_config
from model import KeypointHeatmapNet, load_inference_weights
from provenance import write_provenance


def main():
    cfg = rkt_config.load_config()
    paths = rkt_config.run_paths(cfg)
    parser = argparse.ArgumentParser()
    parser.add_argument("real_dir", nargs="?", type=Path,
                        default=rkt_config.real_dataset_root(cfg))
    parser.add_argument("--epochs", type=int, default=int(cfg.get("epochs", 100)))
    parser.add_argument("--test-frac", type=float,
                        default=float(cfg.get("test_frac", 0.15)))
    args = parser.parse_args()

    real_path = rkt_config.resolve_repo_path(args.real_dir)
    batch_size = int(cfg.get("batch_size", 32))
    learning_rate = float(cfg.get("learning_rate", 1e-3))
    weight_decay = float(cfg.get("weight_decay", 1e-5))
    num_workers = int(cfg.get("num_workers", 8))

    print(f"Device: {ft.DEVICE}")
    real_train = ft.RealCropDataset(real_path, split="train", test_frac=args.test_frac,
                                    augment=True, return_angle=ft.PREDICT_ANGLE)
    real_val = ft.RealCropDataset(real_path, split="val", test_frac=args.test_frac,
                                  augment=False, return_angle=ft.PREDICT_ANGLE)
    train_loader = DataLoader(real_train, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=True,
                              persistent_workers=num_workers > 0)
    val_loader = DataLoader(real_val, batch_size=batch_size, shuffle=False,
                            num_workers=num_workers, pin_memory=True,
                            persistent_workers=num_workers > 0)

    num_keypoints = real_train.num_keypoints
    model = KeypointHeatmapNet(num_keypoints=num_keypoints,
                               base_channels=ft.BASE_CHANNELS,
                               predict_angle=ft.PREDICT_ANGLE,
                               heatmap_size=ft.HEATMAP_SIZE,
                               coordinate_angle_head=ft.COORDINATE_ANGLE_HEAD).to(ft.DEVICE)
    if ft.PREDICT_ANGLE:
        print(f"Angle auxiliary head: enabled (angle_loss_weight={ft.ANGLE_LOSS_WEIGHT})")
    if torch.cuda.device_count() > 1:
        model = nn.DataParallel(model)
    ft.model = model
    ft.hm_criterion = ft.WeightedHeatmapLoss(
        pos_weight=ft.POS_WEIGHT,
        channel_weights=(ft.KEYPOINT_LOSS_WEIGHTS
                         if ft.KEYPOINT_LOSS_WEIGHTS
                         and len(ft.KEYPOINT_LOSS_WEIGHTS) == num_keypoints else None),
    ).to(ft.DEVICE)

    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate,
                                 weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    best_pck5 = -1.0
    best_loss = float("inf")
    best_epoch = 0
    history = {"epoch": [], "train_loss": [], "real_val_loss": [],
               "real_val_pck5": [], "real_val_angle_mae_deg": []}
    started = time.time()

    print(f"Run dir: {paths.root}")
    print(f"Real-only training: train={len(real_train)} val={len(real_val)} "
          f"holdout={int((len(real_train) + len(real_val)) * args.test_frac / (1 - args.test_frac))}")
    print("Initialization: random (no synthetic checkpoint)")
    print(f"LR: {learning_rate:.2e}, batch: {batch_size}, epochs: {args.epochs}")

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        seen = 0
        for batch in train_loader:
            images, heatmaps, angle = ft.unpack_batch(batch)
            optimizer.zero_grad()
            predicted, angle_pred = ft.forward_model(images)
            heatmap_loss = ft.hm_criterion(predicted, heatmaps)
            coordinate_loss = ft.dsnt_coordinate_loss(predicted, heatmaps, ft.dsnt_coords)
            loss = heatmap_loss + ft.DSNT_LAMBDA * coordinate_loss
            if ft.PREDICT_ANGLE:
                loss = loss + ft.ANGLE_LOSS_WEIGHT * ft.angle_criterion(angle_pred.squeeze(-1), angle)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * images.size(0)
            seen += images.size(0)
        scheduler.step()

        train_loss = total_loss / seen
        val_loss = ft.compute_loss(val_loader)
        val_pck5 = ft.compute_pck(val_loader)
        val_angle_mae = ft.compute_angle_mae_deg(val_loader)
        elapsed = time.time() - started
        angle_str = f" | angle_MAE={val_angle_mae:.1f}deg" if val_angle_mae is not None else ""
        print(f"Epoch {epoch:3d}/{args.epochs} | train={train_loss:.6f} | "
              f"real_val={val_loss:.6f} PCK5={val_pck5:.1%}{angle_str} | "
              f"lr={scheduler.get_last_lr()[0]:.2e} | {elapsed:.0f}s", flush=True)
        history["epoch"].append(epoch)
        history["train_loss"].append(train_loss)
        history["real_val_loss"].append(val_loss)
        history["real_val_pck5"].append(val_pck5)
        history["real_val_angle_mae_deg"].append(val_angle_mae)

        if val_pck5 > best_pck5:
            best_pck5 = val_pck5
            best_loss = val_loss
            best_epoch = epoch
            core = model.module if isinstance(model, nn.DataParallel) else model
            torch.save(core.state_dict(), paths.checkpoints / "real_only.pth")
            print(f"  -> saved real_only.pth (real PCK@5={val_pck5:.1%})", flush=True)

    # Always export an angle-head-free model — see the same rationale in fine_tune.py.
    export_model = KeypointHeatmapNet(num_keypoints=num_keypoints,
                                      base_channels=ft.BASE_CHANNELS, predict_angle=False)
    load_inference_weights(export_model, torch.load(paths.checkpoints / "real_only.pth",
                                                     map_location="cpu", weights_only=True))
    export_model.eval()
    onnx_path = paths.artifacts / "model.onnx"
    dummy = torch.randn(1, 3, ft.INPUT_SIZE, ft.INPUT_SIZE)
    torch.onnx.export(export_model, dummy, str(onnx_path), input_names=["image"],
                      output_names=["heatmaps"],
                      dynamic_axes={"image": {0: "batch"}, "heatmaps": {0: "batch"}},
                      opset_version=17, do_constant_folding=True, dynamo=False)
    write_provenance(paths.checkpoints / "real_only.pth", onnx_path, extra={
        "training_source": "real_only",
        "num_keypoints": num_keypoints,
        "predict_angle": ft.PREDICT_ANGLE,
        "coordinate_angle_head": ft.COORDINATE_ANGLE_HEAD,
        "real_train_samples": len(real_train),
        "real_val_samples": len(real_val),
    })

    info = {
        "training_source": "real_only",
        "initialization": "random",
        "input_size": ft.INPUT_SIZE,
        "heatmap_size": ft.HEATMAP_SIZE,
        "num_keypoints": num_keypoints,
        "base_channels": ft.BASE_CHANNELS,
        "predict_angle": ft.PREDICT_ANGLE,
        "coordinate_angle_head": ft.COORDINATE_ANGLE_HEAD,
        "angle_loss_weight": ft.ANGLE_LOSS_WEIGHT,
        "real_train_samples": len(real_train),
        "real_val_samples": len(real_val),
        "frozen_holdout_samples": int(round((len(real_train) + len(real_val)) * args.test_frac / (1 - args.test_frac))),
        "best_real_val_pck5": best_pck5,
        "best_real_val_loss": best_loss,
        "best_epoch": best_epoch,
        "history": history,
    }
    (paths.root / "run_info.json").write_text(json.dumps(info, indent=2) + "\n")
    rkt_config.snapshot(cfg, paths.root, extra={"script": "train_real_only.py",
                                               "real_dir": str(real_path)})
    print(f"REAL_ONLY_TRAINING_COMPLETE best_val_pck5={best_pck5:.4f} "
          f"best_epoch={best_epoch} weights={paths.checkpoints / 'real_only.pth'}", flush=True)


if __name__ == "__main__":
    main()
