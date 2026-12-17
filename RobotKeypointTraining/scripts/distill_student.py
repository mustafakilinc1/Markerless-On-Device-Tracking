"""
Train a smaller drop-in student of the ft_016_epoch1 teacher (Quest 3 student, 2026-11-30).

The student keeps the teacher's external contract exactly (inputs image [N,3,192,192] and
view [N,8]; outputs heatmaps, angle_degrees, keypoints_norm, presence, angle_sigma_degrees,
in that order, through training_common.ExportWrapper) and only narrows the backbone
(model.STUDENT_PRESETS). It is trained from scratch along the teacher's own recipe, in two
phases inside one run directory, with the frozen teacher distilled on top of the existing
supervised losses:

  phase "synth"  train.py's synthetic recipe (v007, batch 128, Adam + warmup/cosine, AMP,
                 EMA 0.999) - the stage synth_016/017/018 trained the teacher's trunk with.
  phase "ft"     fine_tune.py's runtime-crop recipe exactly as ft_016 ran it (v007 + real
                 v004_full train split, 8 syn + 8 real, Adam 1e-4 cosine, EMA 0.998, the
                 same augment block, fp32), starting from the phase-synth EMA weights.
                 Selection on real-val crop-robust angle MAE, like ft_016; every epoch's EMA
                 weights are kept for the development report.

Distillation (both phases): the teacher runs frozen, in eval mode and fp32, on EXACTLY the
transformed batch the student sees - same augmented crop, same view vector including view
dropout - so no cache is needed and none can go stale. Terms (weights in cfg["distill"]):
  hm     teacher-peak-weighted MSE between sigmoid heatmaps (what Unity's fusion reads)
  kl     per-channel spatial KL(softmax(teacher logits / T) || softmax(student logits / T))
  kp     L1 to the teacher's decoded keypoints_norm, GT-visible keypoints only
  angle  Huber to the teacher's angle (normalised units, like the supervised point loss)
  sigma  L1 to the teacher's log angle sigma
The supervised losses (heatmap, DSNT, presence BCE on GT visibility, angle beta-NLL) are
training_common.KeypointLosses unchanged. Presence is supervised only.

The frozen real test split is never constructed here (RealCropDataset "train"/"val" only,
HOLDOUT_SEED 1337 untouched).

Resume: checkpoints/trainer_state.pth after every epoch (phase, epoch, model, optimizer,
scheduler, scaler, EMA, history). RKT_TIME_BUDGET_MINUTES pauses before an epoch that would
not fit; RKT_MAX_EPOCHS_THIS_PROCESS (smoke tests) pauses after that many epochs.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))

from dataset import KeypointHeatmapDataset, RealCropDataset
from model import KeypointHeatmapNet, load_inference_weights, model_kwargs_from_state
import rkt_config
import training_common as tc

cfg = tc.with_defaults(rkt_config.load_config())
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
INPUT_SIZE = cfg.get("input_size", 192)
HEATMAP_SIZE = cfg.get("heatmap_size", 48)
HEATMAP_SIGMA = cfg.get("heatmap_sigma", 1.5)
TIME_BUDGET_MIN = float(os.environ.get("RKT_TIME_BUDGET_MINUTES", cfg.get("time_budget_minutes", 0)))
MAX_EPOCHS_THIS_PROCESS = int(os.environ.get("RKT_MAX_EPOCHS_THIS_PROCESS", "0"))
SMOKE = bool(int(os.environ.get("RKT_SMOKE", "0")))

PHASES = ("synth", "ft")
PHASE_DEFAULTS = {
    # train.py / configs/synth_v2.json
    "synth": {"epochs": 40, "learning_rate": 4e-3, "warmup_epochs": 4, "batch_size": 128,
              "weight_decay": 1e-5, "use_amp": True, "ema_decay": 0.999, "ema_ramp": 2000,
              "num_workers": 12, "photometric_strength": 1.0, "steps_per_epoch": 0,
              "synth_val_max_batches": 200, "epoch_minutes_estimate": 30},
    # fine_tune.py as ft_016 ran it (runs/ft_016/config.resolved.json)
    "ft": {"epochs": 6, "learning_rate": 1e-4, "batch_size": 16, "real_frac": 0.5,
           "test_frac": 0.15, "use_amp": False, "ema_decay": 0.998, "ema_ramp": 200,
           "num_workers": 8, "photometric_strength": 1.0, "real_photometric_strength": 0.35,
           "steps_per_epoch": 0, "synth_val_max_batches": 200,
           "select_metric": "real_angle_mae_crop_robust", "epoch_minutes_estimate": 100},
}
DISTILL_DEFAULTS = {"hm": 1.0, "kl": 0.02, "kl_temperature": 1.0, "kp": 0.25,
                    "angle": 0.1, "angle_huber_deg": 2.0, "sigma": 0.01}


def phase_cfg(name: str) -> dict:
    out = dict(PHASE_DEFAULTS[name])
    out.update(cfg.get("phases", {}).get(name, {}))
    return out


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def state_digest(module: nn.Module) -> str:
    h = hashlib.sha256()
    for k, v in sorted(module.state_dict().items()):
        h.update(k.encode())
        h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


# ----------------------------------------------------------------------------- teacher

def load_teacher() -> tuple[KeypointHeatmapNet, str]:
    path = rkt_config.resolve_repo_path(cfg["teacher_checkpoint"])
    digest = sha256_file(path)
    expected = cfg.get("teacher_sha256")
    if expected and digest != expected:
        raise SystemExit(f"teacher {path} sha256 {digest} != expected {expected}")
    state = torch.load(str(path), map_location="cpu", weights_only=True)
    teacher = tc.load_for_export(state, int(state["head.3.weight"].shape[0]))
    teacher = teacher.to(DEVICE).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    print(f"Teacher: {path} sha256={digest}")
    return teacher, digest


@torch.no_grad()
def teacher_outputs(teacher, batch) -> dict:
    with torch.autocast(device_type=DEVICE.type, enabled=False):
        return tc.run_model(teacher, batch)


class DistillLoss(nn.Module):
    def __init__(self, dcfg: dict, pos_weight: float):
        super().__init__()
        self.w = dcfg
        self.pos_weight = pos_weight

    def forward(self, s: dict, t: dict, batch: dict):
        w = self.w
        terms = {}
        t_hm = t["heatmaps"].float()
        weight = 1.0 + (self.pos_weight - 1.0) * t_hm
        terms["kd_hm"] = (((s["heatmaps"].float() - t_hm) ** 2) * weight).mean()

        T = float(w["kl_temperature"])
        s_lp = F.log_softmax(s["logits"].float().flatten(2) / T, dim=-1)
        t_lp = F.log_softmax(t["logits"].float().flatten(2) / T, dim=-1)
        terms["kd_kl"] = (t_lp.exp() * (t_lp - s_lp)).sum(-1).mean() * T * T

        vis = batch["visible"]
        err = (s["keypoints"].float() - t["keypoints"].float()).abs().sum(-1)
        terms["kd_kp"] = (err * vis).sum() / (2.0 * vis.sum()).clamp(min=1.0)

        if "angle" in s and "angle" in t:
            h = float(w["angle_huber_deg"]) / 180.0
            terms["kd_angle"] = F.smooth_l1_loss(s["angle"].float(), t["angle"].float(), beta=h) / h * 0.01
        if "angle_log_sigma" in s and "angle_log_sigma" in t:
            terms["kd_sigma"] = (s["angle_log_sigma"].float() - t["angle_log_sigma"].float()).abs().mean()

        total = sum(float(w[k[3:]]) * v for k, v in terms.items())
        return total, terms


# ----------------------------------------------------------------------------- metrics

@torch.no_grad()
def teacher_agreement(student, teacher, loader, max_batches=None) -> dict:
    """Student vs teacher on the same inputs: keypoint distance (input px), angle and
    sigma differences, and both models' heatmap peak heights."""
    student.eval()
    px = INPUT_SIZE / 2.0 * (HEATMAP_SIZE - 1) / HEATMAP_SIZE
    kd, ad, sd, sp, tp = [], [], [], [], []
    for bi, batch in enumerate(loader):
        if max_batches is not None and bi >= max_batches:
            break
        batch = tc.to_device(batch, DEVICE)
        s = tc.run_model(student, batch)
        t = teacher_outputs(teacher, batch)
        vis = batch["visible"] > 0.5
        kd.append(((s["keypoints"].float() - t["keypoints"]).norm(dim=-1) * px)[vis].cpu())
        ad.append(((s["angle"].float() - t["angle"]) * 180).abs().flatten().cpu())
        sd.append(((s["angle_log_sigma"].float() - t["angle_log_sigma"])).abs().flatten().cpu())
        sp.append(s["heatmaps"].float().flatten(2).amax(-1).cpu())
        tp.append(t["heatmaps"].flatten(2).amax(-1).cpu())
    if not kd:
        return {}
    kd, ad, sd = torch.cat(kd), torch.cat(ad), torch.cat(sd)
    sp, tp = torch.cat(sp), torch.cat(tp)
    return {"kp_dist_to_teacher_px_mean": float(kd.mean()),
            "kp_dist_to_teacher_px_p90": float(kd.quantile(0.9)),
            "angle_abs_diff_to_teacher_deg": float(ad.mean()),
            "log_sigma_abs_diff_to_teacher": float(sd.mean()),
            "student_peak_mean_per_kp": sp.mean(0).tolist(),
            "teacher_peak_mean_per_kp": tp.mean(0).tolist()}


# ------------------------------------------------------------------------------- setup

def build_student(num_keypoints: int) -> KeypointHeatmapNet:
    kw = tc.model_options(cfg)
    kw["widths"] = cfg["student_widths"]
    return KeypointHeatmapNet(num_keypoints=num_keypoints, **kw)


def ds_kwargs(view_dim: int, augment_cfg: dict) -> dict:
    return dict(input_size=INPUT_SIZE, heatmap_size=HEATMAP_SIZE, heatmap_sigma=HEATMAP_SIGMA,
                return_dict=True, view_dim=view_dim, view_dropout=cfg.get("view_dropout", 0.15),
                augment_config=augment_cfg)


def make_loader(ds, batch, workers, shuffle, drop_last=False):
    return DataLoader(ds, batch_size=batch, shuffle=shuffle, num_workers=workers,
                      pin_memory=True, drop_last=drop_last,
                      persistent_workers=workers > 0 and shuffle)


def real_val_sets(real_root: Path, view_dim: int, test_frac: float, augment_cfg: dict):
    kw = ds_kwargs(view_dim, augment_cfg)
    val = RealCropDataset(real_root, split="val", test_frac=test_frac, augment=False, **kw)
    full = RealCropDataset(real_root, split="val", test_frac=test_frac, augment=False,
                           crop_override="full", **kw)
    return val, full


def finite_grad_norm(params) -> torch.Tensor:
    grads = [p.grad.detach().float().norm() for p in params if p.grad is not None]
    return torch.stack(grads).norm() if grads else torch.zeros((), device=DEVICE)


# ------------------------------------------------------------------------------- train

def main() -> None:
    paths = rkt_config.run_paths(cfg)
    ckpt_dir, plots_dir, artifact_dir = paths.checkpoints, paths.plots, paths.artifacts
    state_path = ckpt_dir / "trainer_state.pth"
    complete = ckpt_dir / "TRAINING_COMPLETE"
    if complete.exists():
        print(f"{complete} exists - nothing to do.")
        return

    synth_root = rkt_config.dataset_root(cfg)
    real_root = rkt_config.real_dataset_root(cfg)
    teacher, teacher_sha = load_teacher()
    teacher_digest0 = state_digest(teacher)
    num_keypoints = teacher.num_keypoints
    student = build_student(num_keypoints).to(DEVICE)
    n_params = sum(p.numel() for p in student.parameters())
    print(f"Student widths {student.widths}  params {n_params:,}  device {DEVICE}"
          f"{' (' + torch.cuda.get_device_name(0) + ')' if DEVICE.type == 'cuda' else ''}")
    print(f"Synthetic: {synth_root}\nReal: {real_root}\nRun dir: {paths.root}")

    sup_losses = tc.KeypointLosses(cfg, num_keypoints).to(DEVICE)
    dcfg = {**DISTILL_DEFAULTS, **cfg.get("distill", {})}
    kd_loss = DistillLoss(dcfg, cfg.get("pos_weight", 10.0))
    print(f"Distill weights: {dcfg}")

    st = torch.load(state_path, map_location=DEVICE, weights_only=False) if state_path.exists() else None
    if st is not None:
        if st["teacher_sha256"] != teacher_sha:
            raise SystemExit("resume state was trained against a different teacher")
        print(f"Resuming: phase {st['phase']} after epoch {st['epoch']}")
    history = st["history"] if st else {p: [] for p in PHASES}
    t_process = time.time()
    epochs_this_process = 0

    for phase in PHASES:
        if st is not None and PHASES.index(st["phase"]) > PHASES.index(phase):
            continue
        pc = phase_cfg(phase)
        aug = cfg.get("augment", {}) if phase == "ft" else cfg.get("synth_augment", {})
        view_dim = student.view_dim
        kw = ds_kwargs(view_dim, aug)
        syn_train = KeypointHeatmapDataset(synth_root, split="train", augment=True,
                                           photometric_strength=pc["photometric_strength"], **kw)
        syn_val = KeypointHeatmapDataset(synth_root, split="val", augment=False, **kw)
        real_val, real_val_full = real_val_sets(real_root, view_dim, pc.get("test_frac", 0.15), aug)
        if phase == "synth":
            syn_bs, real_bs = pc["batch_size"], 0
        else:
            real_bs = max(1, min(pc["batch_size"] - 1, round(pc["batch_size"] * pc["real_frac"])))
            syn_bs = pc["batch_size"] - real_bs
        nw = pc["num_workers"]
        syn_loader = make_loader(syn_train, syn_bs, nw, True, drop_last=True)
        real_loader = None
        if real_bs:
            real_train = RealCropDataset(real_root, split="train", test_frac=pc["test_frac"], augment=True,
                                         photometric_strength=pc["real_photometric_strength"], **kw)
            real_loader = make_loader(real_train, real_bs, min(4, nw), True, drop_last=True)
            print(f"[{phase}] real train={len(real_train)} val={len(real_val)} (frozen test never built)")
        eval_bs = max(pc["batch_size"], 64)
        syn_val_loader = make_loader(syn_val, eval_bs, nw, False)
        real_val_loader = make_loader(real_val, eval_bs, min(4, nw), False)
        real_full_loader = make_loader(real_val_full, eval_bs, min(4, nw), False)

        # Phase B starts from phase A's final EMA weights.
        resuming = st is not None and st["phase"] == phase and st.get("model") is not None
        if phase == "ft" and not resuming:
            init = torch.load(ckpt_dir / "synth_last.pth", map_location=DEVICE, weights_only=True)
            load_inference_weights(student, init)
            print(f"[ft] initialised from {ckpt_dir / 'synth_last.pth'}")

        params = [p for p in student.parameters() if p.requires_grad]
        optimizer = torch.optim.Adam(params, lr=pc["learning_rate"], weight_decay=pc.get("weight_decay", 0.0))
        if phase == "synth":
            wu = pc["warmup_epochs"]
            scheduler = torch.optim.lr_scheduler.SequentialLR(optimizer, schedulers=[
                torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=0.1, total_iters=wu),
                torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, pc["epochs"] - wu))],
                milestones=[wu])
        else:
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=pc["epochs"])
        use_amp = bool(pc["use_amp"]) and DEVICE.type == "cuda"
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
        ema = tc.ModelEMA(student, decay=pc["ema_decay"], ramp=pc["ema_ramp"])
        start_epoch, best_value, best_epoch = 1, float("inf"), 0
        if resuming:
            student.load_state_dict(st["model"])
            optimizer.load_state_dict(st["optimizer"])
            scheduler.load_state_dict(st["scheduler"])
            scaler.load_state_dict(st["scaler"])
            ema.load_state_dict(st["ema"])
            start_epoch = st["epoch"] + 1
            best_value, best_epoch = st["best_value"], st["best_epoch"]
        print(f"[{phase}] epochs {pc['epochs']} lr {pc['learning_rate']} batch {syn_bs} syn + {real_bs} real "
              f"amp={use_amp} start epoch {start_epoch}")

        for epoch in range(start_epoch, pc["epochs"] + 1):
            est = (history[phase][-1]["epoch_s"] / 60.0 if history[phase] else pc["epoch_minutes_estimate"])
            elapsed = (time.time() - t_process) / 60.0
            if TIME_BUDGET_MIN > 0 and elapsed + est > TIME_BUDGET_MIN:
                print(f"PAUSED before {phase} epoch {epoch}: {elapsed:.0f} min used + ~{est:.0f} min "
                      f"would exceed the {TIME_BUDGET_MIN:.0f} min budget.")
                return
            if MAX_EPOCHS_THIS_PROCESS and epochs_this_process >= MAX_EPOCHS_THIS_PROCESS:
                print(f"PAUSED after {epochs_this_process} epoch(s) this process (RKT_MAX_EPOCHS_THIS_PROCESS).")
                return
            t0 = time.time()
            student.train()
            sums, n = {}, 0
            nonfinite_loss = torch.zeros((), device=DEVICE)
            nonfinite_grad = torch.zeros((), device=DEVICE)
            grad_norm_sum = torch.zeros((), device=DEVICE)
            real_iter = iter(real_loader) if real_loader is not None else None
            for syn_b in syn_loader:
                if real_iter is not None:
                    try:
                        real_b = next(real_iter)
                    except StopIteration:
                        real_iter = iter(real_loader)
                        real_b = next(real_iter)
                    batch = tc.cat_batches(syn_b, real_b)
                else:
                    batch = syn_b
                batch = tc.to_device(batch, DEVICE)
                t_out = teacher_outputs(teacher, batch)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type=DEVICE.type, enabled=use_amp):
                    s_out = tc.run_model(student, batch)
                sup, sup_terms = sup_losses(s_out, batch)
                kd, kd_terms = kd_loss(s_out, t_out, batch)
                loss = sup + kd
                nonfinite_loss += (~torch.isfinite(loss.detach())).float()
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                gn = finite_grad_norm(params)
                ok = torch.isfinite(gn)
                nonfinite_grad += (~ok).float()
                grad_norm_sum += torch.where(ok, gn, torch.zeros_like(gn))
                scaler.step(optimizer)
                scaler.update()
                ema.update(student)
                for k, v in sup_terms.items():
                    sums["sup_" + k] = sums.get("sup_" + k, 0.0) + v
                for k, v in kd_terms.items():
                    sums[k] = sums.get(k, 0.0) + float(v.detach())
                sums["total"] = sums.get("total", 0.0) + float(loss.detach())
                n += 1
                if pc["steps_per_epoch"] and n >= pc["steps_per_epoch"]:
                    break
            scheduler.step()
            train_terms = {k: v / max(n, 1) for k, v in sums.items()}
            nf_loss, nf_grad = int(nonfinite_loss.item()), int(nonfinite_grad.item())
            if not use_amp and (nf_loss or nf_grad):
                raise SystemExit(f"{nf_loss} non-finite losses / {nf_grad} non-finite grads in fp32 epoch {epoch}")
            if use_amp and nf_grad > max(5, 0.01 * n):
                raise SystemExit(f"{nf_grad}/{n} AMP steps with non-finite grads in epoch {epoch}")
            # Smoke: any non-finite loss is a bug. Non-finite grads under AMP are GradScaler overflow
            # (the step is skipped and the scale halved), held to the run's tolerance above.
            if SMOKE and nf_loss:
                raise SystemExit(f"smoke: {nf_loss} non-finite losses, {nf_grad} non-finite grads")
            if use_amp and nf_grad:
                print(f"[{phase}] epoch {epoch}: {nf_grad}/{n} AMP steps skipped by GradScaler "
                      f"(scale now {scaler.get_scale():.0f})")

            m_eval = ema.ema
            syn_m = tc.evaluate(m_eval, syn_val_loader, sup_losses, DEVICE, INPUT_SIZE, HEATMAP_SIZE,
                                max_batches=pc["synth_val_max_batches"])
            real_m = tc.evaluate(m_eval, real_val_loader, sup_losses, DEVICE, INPUT_SIZE, HEATMAP_SIZE)
            real_full_m = tc.evaluate(m_eval, real_full_loader, sup_losses, DEVICE, INPUT_SIZE, HEATMAP_SIZE)
            agree = teacher_agreement(m_eval, teacher, real_val_loader)
            teacher_unchanged = state_digest(teacher) == teacher_digest0 and not any(
                p.requires_grad for p in teacher.parameters()) and not teacher.training
            if not teacher_unchanged:
                raise SystemExit("teacher weights/mode changed during training")
            epoch_s = time.time() - t0
            rec = {"epoch": epoch, "epoch_s": epoch_s, "steps": n, "lr": scheduler.get_last_lr()[0],
                   "train": train_terms, "grad_norm_mean": float(grad_norm_sum.item()) / max(n, 1),
                   "nonfinite_loss_steps": nf_loss, "nonfinite_grad_steps": nf_grad,
                   "teacher_unchanged": teacher_unchanged, "syn_val": syn_m, "real_val": real_m,
                   "real_val_full": real_full_m, "teacher_agreement_real_val": agree}
            history[phase].append(rec)
            print(f"[{phase}] Epoch {epoch:3d}/{pc['epochs']} | steps={n} train={train_terms['total']:.5f} "
                  f"(sup hm {train_terms.get('sup_heatmap', 0):.5f} kd_hm {train_terms.get('kd_hm', 0):.5f} "
                  f"kd_kl {train_terms.get('kd_kl', 0):.4f} kd_kp {train_terms.get('kd_kp', 0):.4f} "
                  f"kd_ang {train_terms.get('kd_angle', 0):.4f} kd_sig {train_terms.get('kd_sigma', 0):.4f}) "
                  f"gn={rec['grad_norm_mean']:.3f} nonfinite={nf_loss}/{nf_grad} | "
                  f"{tc.format_metrics('syn', syn_m)} | {tc.format_metrics('real', real_m)} | "
                  f"real full angle MAE={real_full_m.get('angle_mae_deg', float('nan')):.2f} | "
                  f"vs teacher kp {agree.get('kp_dist_to_teacher_px_mean', float('nan')):.2f}px "
                  f"angle {agree.get('angle_abs_diff_to_teacher_deg', float('nan')):.2f}deg | "
                  f"lr={rec['lr']:.2e} | {epoch_s:.0f}s", flush=True)

            if phase == "ft":
                torch.save(m_eval.state_dict(), ckpt_dir / f"ft_epoch{epoch:03d}.pth")
                value = max(real_m.get("angle_mae_deg", float("inf")),
                            real_full_m.get("angle_mae_deg", float("inf")))
                if value < best_value:
                    best_value, best_epoch = value, epoch
                    torch.save(m_eval.state_dict(), ckpt_dir / "fine_tuned.pth")
                    print(f"  -> saved fine_tuned.pth (crop-robust real-val angle MAE {value:.3f})")
            elif epoch % 10 == 0:
                torch.save(m_eval.state_dict(), ckpt_dir / f"synth_epoch{epoch:03d}.pth")

            last_epoch = epoch == pc["epochs"]
            if phase == "synth" and last_epoch:
                torch.save(m_eval.state_dict(), ckpt_dir / "synth_last.pth")
                next_state = {"phase": "ft", "epoch": 0, "model": None, "best_value": float("inf"),
                              "best_epoch": 0}
            else:
                next_state = {"phase": phase, "epoch": epoch, "model": student.state_dict(),
                              "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                              "scaler": scaler.state_dict(), "ema": ema.state_dict(),
                              "best_value": best_value, "best_epoch": best_epoch}
            next_state.update({"history": history, "teacher_sha256": teacher_sha})
            tmp = state_path.with_name(state_path.name + ".tmp")
            torch.save(next_state, tmp)
            os.replace(tmp, state_path)
            epochs_this_process += 1
        st = None   # the next phase starts fresh from synth_last.pth

    # ---------------------------------------------------------------- finish + export
    ft_hist = history["ft"]
    best = min(ft_hist, key=lambda r: max(r["real_val"].get("angle_mae_deg", float("inf")),
                                          r["real_val_full"].get("angle_mae_deg", float("inf"))))
    for phase in PHASES:
        h = history[phase]
        if not h:
            continue
        fig, ax = plt.subplots(1, 2, figsize=(11, 4))
        ep = [r["epoch"] for r in h]
        ax[0].plot(ep, [r["syn_val"].get("pck5", 0) * 100 for r in h], label="syn PCK@5")
        ax[0].plot(ep, [r["real_val"].get("pck5", 0) * 100 for r in h], label="real-val PCK@5")
        ax[1].plot(ep, [r["syn_val"].get("angle_mae_deg") for r in h], label="syn")
        ax[1].plot(ep, [r["real_val"].get("angle_mae_deg") for r in h], label="real-val")
        ax[1].plot(ep, [r["real_val_full"].get("angle_mae_deg") for r in h], label="real-val full crop")
        ax[0].set_ylabel("PCK@5 (%)"); ax[1].set_ylabel("angle MAE (deg)")
        for a in ax:
            a.set_xlabel(f"{phase} epoch"); a.grid(True, alpha=0.3); a.legend()
        fig.tight_layout(); fig.savefig(plots_dir / f"curves_{phase}.png", dpi=110); plt.close(fig)

    onnx_path = artifact_dir / "model.onnx"
    export_state = torch.load(ckpt_dir / "fine_tuned.pth", map_location="cpu", weights_only=True)
    export_model = tc.load_for_export(export_state, num_keypoints)
    outputs = tc.export_onnx(export_model, onnx_path, INPUT_SIZE)
    arch = model_kwargs_from_state(export_state, num_keypoints)
    info = {"input_size": INPUT_SIZE, "heatmap_size": HEATMAP_SIZE, "num_keypoints": num_keypoints,
            **arch, "student": True, "teacher_checkpoint": cfg["teacher_checkpoint"],
            "teacher_sha256": teacher_sha, "student_params": n_params,
            "fine_tune_select_metric": "real_angle_mae_crop_robust",
            "fine_tune_best_epoch": best["epoch"], "history": history}
    (paths.root / "run_info.json").write_text(json.dumps(info, indent=2) + "\n")
    from provenance import write_provenance
    write_provenance(ckpt_dir / "fine_tuned.pth", onnx_path, extra={
        "num_keypoints": num_keypoints, "architecture": arch, "outputs": outputs,
        "inputs": ["image", "view"], "student_of": "ft_016_epoch1", "teacher_sha256": teacher_sha,
        "fine_tune_select_metric": "real_angle_mae_crop_robust",
        "fine_tune_best_epoch": best["epoch"]})
    rkt_config.snapshot(cfg, paths.root, extra={"script": "distill_student.py",
                                                "teacher_sha256": teacher_sha,
                                                "best_ft_epoch": best["epoch"]})
    if state_path.exists():
        state_path.unlink()
    complete.touch()
    print(f"TRAINING COMPLETE. fine_tuned.pth = ft epoch {best['epoch']}; exported {onnx_path} outputs={outputs}")


if __name__ == "__main__":
    main()
