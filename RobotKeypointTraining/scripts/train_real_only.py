"""Train KeypointHeatmapNet from scratch using only labeled real captures.

The frozen real holdout defined by ``HOLDOUT_SEED`` is never loaded for training or
model selection. Synthetic data and synthetic checkpoints are not loaded at all.

Uses the shared training code (training_common.py) and the same V2_DEFAULTS model as
train.py, so a real-only baseline is directly comparable with a synthetic run. Selects
on real-val angle MAE vs BLE when the model has an angle head, else real-val PCK@5.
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

import rkt_config
import training_common as tc
from dataset import RealCropDataset
from provenance import write_provenance


def main():
    cfg = tc.with_defaults(rkt_config.load_config())
    paths = rkt_config.run_paths(cfg)
    parser = argparse.ArgumentParser()
    parser.add_argument("real_dir", nargs="?", type=Path,
                        default=rkt_config.real_dataset_root(cfg))
    parser.add_argument("--epochs", type=int, default=int(cfg.get("epochs", 100)))
    parser.add_argument("--test-frac", type=float,
                        default=float(cfg.get("test_frac", 0.15)))
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    real_path = rkt_config.resolve_repo_path(args.real_dir)
    batch_size = int(cfg.get("batch_size", 32))
    learning_rate = float(cfg.get("learning_rate", 1e-3))
    weight_decay = float(cfg.get("weight_decay", 1e-5))
    num_workers = int(cfg.get("num_workers", 8))
    input_size = cfg.get("input_size", 192)
    heatmap_size = cfg.get("heatmap_size", 48)
    opts = tc.model_options(cfg)

    print(f"Device: {device}")
    ds_kw = dict(test_frac=args.test_frac, input_size=input_size, heatmap_size=heatmap_size,
                 heatmap_sigma=cfg.get("heatmap_sigma", 1.5), return_dict=True,
                 view_dim=opts["view_dim"], view_dropout=cfg.get("view_dropout", 0.15),
                 augment_config=cfg.get("augment", {}))
    real_train = RealCropDataset(real_path, split="train", augment=True,
                                 photometric_strength=cfg.get("real_photometric_strength", 0.35),
                                 **ds_kw)
    real_val = RealCropDataset(real_path, split="val", augment=False, **ds_kw)
    train_loader = DataLoader(real_train, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=True, drop_last=True,
                              persistent_workers=num_workers > 0)
    val_loader = DataLoader(real_val, batch_size=batch_size, shuffle=False,
                            num_workers=num_workers, pin_memory=True,
                            persistent_workers=num_workers > 0)

    num_keypoints = real_train.num_keypoints
    model = tc.build_model(cfg, num_keypoints).to(device)
    if torch.cuda.device_count() > 1:
        model = nn.DataParallel(model)
    core = tc.core(model)
    losses = tc.KeypointLosses(cfg, num_keypoints).to(device)
    ema = tc.ModelEMA(model, decay=cfg.get("ema_decay", 0.999), ramp=200) \
        if cfg.get("ema_decay", 0.999) > 0 else None

    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    select_metric = cfg.get("select_metric") or (
        "real_angle_mae" if opts["predict_angle"] else "real_pck5")
    best_value, best_epoch, best_metrics = float("inf"), 0, {}
    history = {"epoch": [], "train_loss": [], "real_val": []}
    started = time.time()

    print(f"Run dir: {paths.root}")
    print(f"Model options: {opts}")
    print(f"Real-only training: train={len(real_train)} val={len(real_val)} "
          f"(+ frozen holdout, never loaded here)")
    print("Initialization: random (no synthetic checkpoint)")
    print(f"LR: {learning_rate:.2e}, batch: {batch_size}, epochs: {args.epochs}, "
          f"select on {select_metric}")

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss, seen = 0.0, 0
        for batch in train_loader:
            batch = tc.to_device(batch, device)
            optimizer.zero_grad(set_to_none=True)
            loss, terms = losses(tc.run_model(model, batch), batch)
            loss.backward()
            optimizer.step()
            if ema is not None:
                ema.update(model)
            total_loss += terms["total"] * batch["image"].shape[0]
            seen += batch["image"].shape[0]
        scheduler.step()

        m_eval = ema.ema if ema is not None else core
        val = tc.evaluate(m_eval, val_loader, losses, device, input_size, heatmap_size)
        train_loss = total_loss / max(seen, 1)
        print(f"Epoch {epoch:3d}/{args.epochs} | train={train_loss:.5f} | "
              f"{tc.format_metrics('real_val', val)} | lr={scheduler.get_last_lr()[0]:.2e} | "
              f"{time.time() - started:.0f}s", flush=True)
        history["epoch"].append(epoch)
        history["train_loss"].append(train_loss)
        history["real_val"].append(val)

        value = val.get("angle_mae_deg", float("inf")) if select_metric == "real_angle_mae" \
            else -val.get("pck5", 0.0)
        if value < best_value:
            best_value, best_epoch, best_metrics = value, epoch, val
            torch.save(m_eval.state_dict(), paths.checkpoints / "real_only.pth")
            print(f"  -> saved real_only.pth ({select_metric}={value:.4f})", flush=True)

    if best_epoch == 0:
        sys.exit("ERROR: no epoch produced a real-val score; nothing to export.")

    # Export every head the model has (the old script always exported heatmaps only).
    onnx_path = paths.artifacts / "model.onnx"
    state = torch.load(paths.checkpoints / "real_only.pth", map_location="cpu", weights_only=True)
    export_model = tc.load_for_export(state, num_keypoints)
    outputs = tc.export_onnx(export_model, onnx_path, input_size)
    write_provenance(paths.checkpoints / "real_only.pth", onnx_path, extra={
        "training_source": "real_only", "num_keypoints": num_keypoints,
        "architecture": opts, "outputs": outputs,
        "inputs": ["image", "view"] if export_model.view_dim else ["image"],
        "real_train_samples": len(real_train), "real_val_samples": len(real_val),
    })

    info = {
        "training_source": "real_only", "initialization": "random",
        "input_size": input_size, "heatmap_size": heatmap_size,
        "num_keypoints": num_keypoints, **opts,
        "angle_loss_weight": cfg.get("angle_loss_weight", 0.0),
        "real_train_samples": len(real_train), "real_val_samples": len(real_val),
        "select_metric": select_metric, "best_value": best_value, "best_epoch": best_epoch,
        "best_real_val": best_metrics, "history": history,
    }
    (paths.root / "run_info.json").write_text(json.dumps(info, indent=2) + "\n")
    rkt_config.snapshot(cfg, paths.root, extra={"script": "train_real_only.py",
                                               "real_dir": str(real_path)})
    print(f"REAL_ONLY_TRAINING_COMPLETE {select_metric}={best_value:.4f} "
          f"best_epoch={best_epoch} weights={paths.checkpoints / 'real_only.pth'}", flush=True)


if __name__ == "__main__":
    main()
