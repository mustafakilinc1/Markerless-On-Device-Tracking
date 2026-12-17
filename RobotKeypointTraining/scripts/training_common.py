"""
Losses, metrics, weight EMA and ONNX export shared by train.py and fine_tune.py.

These used to be copy-pasted into both scripts and had drifted (the cluster copy that
trained synth_014 masked hidden keypoints in train.py; the local fine_tune.py did not).
Everything a run needs to agree on now lives here once.

Batches are the dict samples from dataset.py (return_dict=True).
"""

from __future__ import annotations

import copy
import io
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from model import KeypointHeatmapNet, model_kwargs_from_state
from view_features import VIEW_DIM


# ------------------------------------------------------------------------------ model

# The full 10/14 setup. Every training run gets these unless its config overrides a key
# or sets "legacy_model": true. (Until 2026-10-17 they were opt-in per config, which made
# it far too easy to launch a run that silently trained the old model.)
V2_DEFAULTS = {
    "decode": "softmax",
    "presence_head": True,
    "presence_loss_weight": 0.02,
    "view_features": True,
    "view_dropout": 0.15,
    "angle_loss_weight": 0.1,
    "angle_uncertainty": True,
    "angle_nll_beta": 0.5,
    "angle_detach": True,
    "ema_decay": 0.999,
}


def with_defaults(cfg: dict) -> dict:
    """The effective run config: V2_DEFAULTS under the run's own keys. Snapshot THIS, so
    config_used.json records what actually ran."""
    if cfg.get("legacy_model"):
        return dict(cfg)
    return {**V2_DEFAULTS, **cfg}


def model_options(cfg: dict) -> dict:
    """KeypointHeatmapNet kwargs for an (effective) run config. The fallbacks here are
    the pre-10/14 model; with_defaults() is what turns the new parts on."""
    angle_w = float(cfg.get("angle_loss_weight", 0.0))
    return {
        "base_channels": cfg.get("base_channels", 32),
        "heatmap_size": cfg.get("heatmap_size", 48),
        "predict_angle": angle_w > 0,
        "coordinate_angle_head": cfg.get("coordinate_angle_head", True),
        "angle_confidence_inputs": cfg.get("angle_confidence_inputs", False),
        "decode": cfg.get("decode", "global"),
        "presence_head": cfg.get("presence_head", False),
        "view_dim": VIEW_DIM if cfg.get("view_features", False) else 0,
        "angle_uncertainty": cfg.get("angle_uncertainty", False),
        "angle_detach": cfg.get("angle_detach", False),
    }


def build_model(cfg: dict, num_keypoints: int) -> KeypointHeatmapNet:
    return KeypointHeatmapNet(num_keypoints=num_keypoints, **model_options(cfg))


def core(model: nn.Module) -> KeypointHeatmapNet:
    return model.module if isinstance(model, nn.DataParallel) else model


def run_model(model: nn.Module, batch: dict) -> dict:
    view = batch.get("view")
    if view is not None and view.shape[-1] == 0:
        view = None
    return model(batch["image"], view, return_all=True)


def to_device(batch: dict, device) -> dict:
    return {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v)
            for k, v in batch.items()}


def cat_batches(a: dict, b: dict) -> dict:
    return {k: torch.cat([a[k], b[k]], dim=0) for k in a}


# ----------------------------------------------------------------------------- losses

class WeightedHeatmapLoss(nn.Module):
    """Weighted MSE over heatmaps, optionally with a per-CHANNEL weight too.

    pos_weight up-weights pixels near keypoints (pure MSE lets the network predict
    all-zero maps). channel_weights scales each keypoint's contribution; channel order
    (tip, mid, hinge). hinge is both the weakest channel on device and the one the
    geometric solver needs.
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
        diff = (pred - target) ** 2
        weight = 1.0 + (self.pos_weight - 1.0) * target
        if self.channel_weights is not None:
            weight = weight * self.channel_weights
        return (diff * weight).mean()


class KeypointLosses(nn.Module):
    """All loss terms for one batch. Returns (total, {name: float})."""

    def __init__(self, cfg: dict, num_keypoints: int):
        super().__init__()
        weights = cfg.get("keypoint_loss_weights", [1.0, 1.0, 2.0])
        self.hm = WeightedHeatmapLoss(
            pos_weight=cfg.get("pos_weight", 10.0),
            channel_weights=weights if weights and len(weights) == num_keypoints else None)
        self.dsnt_lambda = cfg.get("dsnt_lambda", 0.5)
        self.presence_w = cfg.get("presence_loss_weight", 0.02)
        self.angle_w = float(cfg.get("angle_loss_weight", 0.0))
        # Huber transition in degrees for the point-estimate angle loss. The old
        # SmoothL1 used beta=1.0 on angle/180, i.e. pure MSE below 180 deg: a 10 deg
        # error gave a 0.0015 loss and a vanishing gradient.
        self.angle_huber = cfg.get("angle_huber_deg", 5.0) / 180.0
        # beta-NLL (Seitzer et al. 2022): weighting the Gaussian NLL by sigma^(2*beta)
        # stops the model from "explaining away" hard samples with a large sigma.
        # Consequence: this term's VALUE rises as sigma shrinks (more confident model), so
        # the total loss is not a quality metric -- select checkpoints on PCK / angle MAE.
        self.nll_beta = cfg.get("angle_nll_beta", 0.5)

    def forward(self, out: dict, batch: dict):
        terms = {}
        l_hm = self.hm(out["heatmaps"], batch["heatmaps"])
        terms["heatmap"] = l_hm

        # Coordinate loss against the LABEL position, visible keypoints only.
        vis = batch["visible"]
        err = (out["keypoints"].float() - batch["keypoints"]).abs().sum(-1)   # (B, K)
        l_dsnt = (err * vis).sum() / (2.0 * vis.sum()).clamp(min=1.0)
        terms["dsnt"] = l_dsnt
        total = l_hm + self.dsnt_lambda * l_dsnt

        if "presence_logits" in out:
            l_pres = F.binary_cross_entropy_with_logits(out["presence_logits"].float(), vis)
            terms["presence"] = l_pres
            total = total + self.presence_w * l_pres

        if self.angle_w > 0 and "angle" in out:
            pred = out["angle"].float().squeeze(-1)
            target = batch["angle"]
            if "angle_log_sigma" in out:
                log_s = out["angle_log_sigma"].float().squeeze(-1)
                nll = 0.5 * ((pred - target) / log_s.exp()) ** 2 + log_s
                if self.nll_beta > 0:
                    nll = nll * (log_s.detach() * 2 * self.nll_beta).exp()
                l_angle = nll.mean()
            else:
                l_angle = F.smooth_l1_loss(pred, target, beta=self.angle_huber) / self.angle_huber * 0.01
            terms["angle"] = l_angle
            total = total + self.angle_w * l_angle

        terms["total"] = total
        return total, {k: float(v.detach()) for k, v in terms.items()}


def crop_consistency_loss(angle_a: torch.Tensor, angle_b: torch.Tensor, valid: torch.Tensor,
                          huber_deg: float = 2.0):
    """Angle agreement between two crops of the same real frame. Returns (loss, mean |gap|
    in degrees over valid pairs).

    WHY: v004 filmed flexion from farther away, so crop scale correlated with the angle
    and ft_014 learned it as an angle cue (+18 deg full-crop bias at -120..-100 on the
    frozen holdout). p_recrop decorrelates the two in the data; this term penalises the
    shortcut directly: the arm, the BLE angle and the camera ray are identical across the
    pair and only the apparent arm size and crop_w/fx differ, so any angle difference is
    crop dependence. It needs no label, which also makes it usable on frames whose BLE
    reading failed the ingest gates.

    Both crops receive gradient (no stop-gradient): the supervised angle loss on the first
    crop anchors the absolute value, this term only removes the scale dependence. Angles
    are in the model's normalised unit (deg / 180). The loss is a Huber on the gap in
    degrees divided by its transition, so it reads in degrees: |gap| - huber_deg/2 above
    the transition, gap^2 / (2 huber_deg) below it (an L1 pull on large gaps that does not
    chase sub-degree noise).
    """
    gap = (angle_a.float() - angle_b.float()).reshape(-1) * 180.0
    valid = valid.float().reshape(-1)
    n = valid.sum()
    if n < 1:
        zero = gap.sum() * 0.0
        return zero, 0.0
    per = F.huber_loss(gap, torch.zeros_like(gap), delta=huber_deg, reduction="none") / huber_deg
    loss = (per * valid).sum() / n
    mean_gap = float(((gap.detach().abs()) * valid).sum() / n)
    return loss, mean_gap


# ---------------------------------------------------------------------------- metrics

def view_elevation_deg(view: torch.Tensor) -> torch.Tensor:
    """Camera elevation above the arm base's horizontal plane, from the view vector
    (the ray looks DOWN at the arm when the camera is above it). NaN when not valid."""
    el = torch.rad2deg(torch.asin((-view[:, 1]).clamp(-1, 1)))
    return torch.where(view[:, 7] > 0.5, el, torch.full_like(el, float("nan")))


@torch.no_grad()
def evaluate(model, loader, losses: KeypointLosses, device, input_size=192, heatmap_size=48,
             max_batches: int | None = None) -> dict:
    """Loss, visible-keypoint PCK, presence accuracy and angle error (overall, by hinge
    angle and by viewing elevation — the two axes the angle head's bias lives on)."""
    model.eval()
    px = input_size / 2.0          # [-1,1] -> input px, matching the DSNT grid span
    span = px * (heatmap_size - 1) / heatmap_size
    sums = {}
    n_batches = 0
    dists, viss, ang_err, ang_true, elev, sig, pres_ok = [], [], [], [], [], [], []
    for bi, batch in enumerate(loader):
        if max_batches is not None and bi >= max_batches:
            break
        batch = to_device(batch, device)
        out = run_model(model, batch)
        _, terms = losses(out, batch)
        for k, v in terms.items():
            sums[k] = sums.get(k, 0.0) + v
        n_batches += 1

        d = (out["keypoints"].float() - batch["keypoints"]).norm(dim=-1) * span
        dists.append(d.cpu())
        viss.append(batch["visible"].cpu() > 0.5)
        if "presence_logits" in out:
            pres_ok.append(((out["presence_logits"] > 0).float() == batch["visible"]).float().cpu())
        if "angle" in out:
            e = (out["angle"].float().squeeze(-1) - batch["angle"]) * 180.0
            ang_err.append(e.cpu())
            ang_true.append(batch["angle"].cpu() * 180.0)
            if batch["view"].shape[-1] == VIEW_DIM:
                elev.append(view_elevation_deg(batch["view"]).cpu())
            if "angle_log_sigma" in out:
                sig.append(out["angle_log_sigma"].float().squeeze(-1).exp().cpu() * 180.0)

    res = {f"loss_{k}": v / max(n_batches, 1) for k, v in sums.items()}
    res["loss"] = res.get("loss_total", float("nan"))
    if dists:
        d = torch.cat(dists)
        v = torch.cat(viss)
        dv = d[v]
        res["visible_fraction"] = float(v.float().mean())
        for t in (3, 5, 10):
            res[f"pck{t}"] = float((dv < t).float().mean()) if dv.numel() else 0.0
        res["mean_px_error"] = float(dv.mean()) if dv.numel() else float("nan")
        res["per_keypoint_pck5"] = [
            float((d[v[:, k], k] < 5).float().mean()) if v[:, k].any() else None
            for k in range(d.shape[1])]
    if pres_ok:
        res["presence_accuracy"] = float(torch.cat(pres_ok).mean())
    if ang_err:
        e = torch.cat(ang_err)
        a = torch.cat(ang_true)
        res["angle_mae_deg"] = float(e.abs().mean())
        res["angle_bias_deg"] = float(e.mean())
        res["angle_p95_deg"] = float(e.abs().quantile(0.95))
        bins = {}
        for lo in range(-140, 1, 20):
            m = (a >= lo) & (a < lo + 20)
            if m.any():
                bins[f"{lo}..{lo + 20}"] = {"n": int(m.sum()), "mae": float(e[m].abs().mean()),
                                           "bias": float(e[m].mean())}
        res["angle_by_hinge"] = bins
        if elev:
            el = torch.cat(elev)
            ebins = {}
            for lo in range(-30, 90, 15):
                m = (el >= lo) & (el < lo + 15)
                if m.any():
                    ebins[f"{lo}..{lo + 15}"] = {"n": int(m.sum()), "mae": float(e[m].abs().mean()),
                                                "bias": float(e[m].mean())}
            res["angle_by_elevation"] = ebins
            res["view_valid_fraction"] = float((~el.isnan()).float().mean())
        if sig:
            s = torch.cat(sig)
            res["angle_sigma_mean_deg"] = float(s.mean())
            # Calibration: for a Gaussian, 68% of |err| should fall inside 1 sigma.
            res["angle_within_1sigma"] = float((e.abs() <= s).float().mean())
    return res


def format_metrics(prefix: str, m: dict) -> str:
    parts = [f"{prefix} loss={m.get('loss', float('nan')):.5f}"]
    if "pck5" in m:
        parts.append(f"PCK@5={m['pck5']:.1%}")
    if "presence_accuracy" in m:
        parts.append(f"pres={m['presence_accuracy']:.1%}")
    if "angle_mae_deg" in m:
        parts.append(f"angle MAE={m['angle_mae_deg']:.2f}deg bias={m['angle_bias_deg']:+.2f}")
    if "angle_within_1sigma" in m:
        parts.append(f"in1sig={m['angle_within_1sigma']:.0%}")
    return " ".join(parts)


# -------------------------------------------------------------------------------- EMA

class ModelEMA:
    """Exponential moving average of weights (and BN buffers).

    The averaged weights are what gets evaluated, selected and exported: a cheap,
    consistent gain for small nets trained with large LR and heavy augmentation.
    Decay ramps up over the first ~2k updates so early, bad weights wash out.
    """

    def __init__(self, model: nn.Module, decay: float = 0.999, ramp: int = 2000):
        self.ema = copy.deepcopy(core(model)).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)
        self.decay = decay
        self.ramp = ramp
        self.updates = 0

    @torch.no_grad()
    def update(self, model: nn.Module):
        self.updates += 1
        d = self.decay * (1.0 - math.exp(-self.updates / self.ramp))
        msd = core(model).state_dict()
        for k, v in self.ema.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(d).add_(msd[k].detach(), alpha=1.0 - d)
            else:
                v.copy_(msd[k])

    def state_dict(self):
        return {"ema": self.ema.state_dict(), "updates": self.updates}

    def load_state_dict(self, sd):
        self.ema.load_state_dict(sd["ema"])
        self.updates = sd["updates"]


# ----------------------------------------------------------------------------- export

class ExportWrapper(nn.Module):
    """The graph Unity loads.

    Inputs:  image (B,3,S,S)  [+ view (B,VIEW_DIM) when the model was trained with it]
    Outputs: heatmaps                          always
             angle_degrees (B,1)               predict_angle
             keypoints_norm (B,K,2)            predict_angle, or presence/decode upgrades
             presence (B,K)  sigmoid           presence_head
             angle_sigma_degrees (B,1)         angle_uncertainty
    Names, not positions, are the contract: ForearmKeypointDetector binds by name and
    treats every output but heatmaps as optional.
    """

    def __init__(self, inner: KeypointHeatmapNet):
        super().__init__()
        self.inner = inner

    def output_names(self):
        m = self.inner
        names = ["heatmaps"]
        if m.predict_angle:
            names.append("angle_degrees")
        if m.predict_angle or m.has_presence or m.decode == "softmax":
            names.append("keypoints_norm")
        if m.has_presence:
            names.append("presence")
        if m.predict_angle and m.angle_uncertainty:
            names.append("angle_sigma_degrees")
        return names

    def input_names(self):
        return ["image", "view"] if self.inner.view_dim else ["image"]

    def forward(self, image, view=None):
        out = self.inner.forward_all(image, view)
        res = [out["heatmaps"]]
        names = self.output_names()
        if "angle_degrees" in names:
            res.append(out["angle"] * 180.0)
        if "keypoints_norm" in names:
            res.append(out["keypoints"])
        if "presence" in names:
            res.append(torch.sigmoid(out["presence_logits"]))
        if "angle_sigma_degrees" in names:
            res.append(out["angle_log_sigma"].exp() * 180.0)
        return tuple(res)


def export_onnx(model: KeypointHeatmapNet, onnx_path, input_size: int = 192) -> list:
    """Export with the legacy (non-dynamo) exporter, the one Sentis has been verified
    against. Returns the output names."""
    model = copy.deepcopy(model).cpu().eval()
    wrapper = ExportWrapper(model).eval()
    inputs = [torch.randn(1, 3, input_size, input_size)]
    if model.view_dim:
        inputs.append(torch.zeros(1, model.view_dim))
    outputs = wrapper.output_names()
    dynamic = {n: {0: "batch"} for n in wrapper.input_names() + outputs}
    torch.onnx.export(
        wrapper, tuple(inputs), onnx_path if hasattr(onnx_path, "write") else str(onnx_path),
        input_names=wrapper.input_names(), output_names=outputs,
        dynamic_axes=dynamic, opset_version=17, do_constant_folding=True, dynamo=False,
    )
    return outputs


def load_for_export(state_dict: dict, num_keypoints: int) -> KeypointHeatmapNet:
    """Rebuild exactly the trained architecture from a checkpoint and load it."""
    from model import load_inference_weights
    m = KeypointHeatmapNet(**model_kwargs_from_state(state_dict, num_keypoints))
    load_inference_weights(m, state_dict)
    return m.eval()
