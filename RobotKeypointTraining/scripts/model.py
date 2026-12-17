"""
Small U-Net style CNN for keypoint heatmap prediction.

Input:  192x192x3 (or configurable), plus an optional per-frame viewpoint vector
Output: 48x48xK  (one heatmap per keypoint)

The encoder downsamples 192->96->48->24, the decoder upsamples
24->48, then a final conv projects to K channels.  Intentionally
lightweight so it runs well at ~15 ms on Quest 3 via Unity Sentis GPUCompute.

Optional parts, all off by default so every pre-2026-10-14 checkpoint and caller
behaves exactly as before:

  decode="softmax"   keypoints_norm = soft-argmax of softmax(beta * logits) with a learned
                     beta, instead of the GLOBAL average over sigmoid heatmaps. The global
                     average let every weak background activation pull the estimate toward
                     the crop centre (H2, confirmed in the 10/14 Phase 0 replay).
  presence_head      per-keypoint "is it inside this crop" logit. Out-of-crop keypoints are
                     41% of synthetic frames; without this the angle head had no way to
                     tell a real tip coordinate from the meaningless one of a missing tip.
  view_dim > 0       a second input, "view" (see view_features.py): crop-centre ray and
                     camera up in the arm-base frame, crop angular size, valid flag. The
                     2D keypoint triple alone cannot separate hinge angle from viewpoint.
  angle_uncertainty  the angle head also predicts its own sigma (exported in degrees), so
                     the fused estimator can use a learned prior width.
  angle_detach       stop the angle loss from flowing back into the heatmaps.
"""

import math

import torch
import torch.nn as nn


class DoubleConv(nn.Sequential):
    """Conv-BN-ReLU x 2."""
    def __init__(self, in_ch, out_ch):
        super().__init__(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )


def dsnt_normalized_coords(heatmap_size: int) -> torch.Tensor:
    """(H, W, 2) grid of normalized [-1, 1] coordinates, x in [..., 0], y in [..., 1].

    Same convention as train.py / fine_tune.py so the in-model soft-argmax and the
    DSNT coordinate loss agree exactly.
    """
    r = torch.linspace(-1.0, 1.0, heatmap_size)
    gy, gx = torch.meshgrid(r, r, indexing="ij")
    return torch.stack([gx, gy], dim=-1)


def soft_argmax(heatmaps: torch.Tensor, coords: torch.Tensor) -> torch.Tensor:
    """Sub-pixel keypoint coordinates in [-1, 1]. (B, K, H, W) -> (B, K, 2).

    Global normalised average of NON-NEGATIVE maps. Used for the legacy decode and for
    scoring target heatmaps; the softmax decode is spatial_softmax_argmax below.
    """
    B, K, H, W = heatmaps.shape
    flat = heatmaps.reshape(B, K, H * W)
    flat = flat / flat.sum(dim=-1, keepdim=True).clamp(min=1e-6)
    return flat @ coords.reshape(H * W, 2)


def spatial_softmax_argmax(logits: torch.Tensor, beta: torch.Tensor,
                           coords: torch.Tensor) -> torch.Tensor:
    """Soft-argmax of softmax(beta * logits). (B, K, H, W) -> (B, K, 2) in [-1, 1].

    Background logits sit far below the peak, so exp() suppresses them by orders of
    magnitude; the global sigmoid average instead weighted every background pixel by
    its (small but non-zero) sigmoid and summed ~2300 of them.
    """
    B, K, H, W = logits.shape
    flat = (logits * beta).reshape(B, K, H * W)
    flat = torch.softmax(flat, dim=-1)
    return flat @ coords.reshape(H * W, 2)


# Bounds of the predicted angle sigma, in the normalised units the angle is trained in
# (degrees / 180). 0.5 deg .. 60 deg: below that is fake precision, above it the prior
# carries no information and the fused estimator should ignore it anyway.
ANGLE_LOG_SIGMA_MIN = math.log(0.5 / 180.0)
ANGLE_LOG_SIGMA_MAX = math.log(60.0 / 180.0)


# Student widths (2026-11-30, Quest 3 student distillation). Keys, in graph order:
#   stem  single 3x3 conv at 192 (replaces the teacher's 192-res DoubleConv: "early pooling")
#   enc2  DoubleConv at 96, enc3 DoubleConv at 48 (the 48x48 skip), enc4 DoubleConv at 24
#   up    ConvTranspose 2x2 s2 output channels, dec DoubleConv at 48 after concat(up, enc3)
#   head  3x3 conv before the 1x1 logits conv
# Same operator families and graph shape as the teacher (Conv/ReLU, MaxPool, ConvTranspose,
# Concat skip at 48x48, 48x48 heatmaps, identical heads). Widths are multiples of 4/8.
STUDENT_WIDTH_KEYS = ("stem", "enc2", "enc3", "enc4", "up", "dec", "head")
STUDENT_PRESETS = {
    # ~0.5 GMAC: 16-ch stem, 32/64/96 stages.
    "s050": {"stem": 16, "enc2": 32, "enc3": 64, "enc4": 96, "up": 32, "dec": 48, "head": 24},
    # ~0.25 GMAC: ~70% of s050's widths rounded to multiples of 4/8.
    "s025": {"stem": 12, "enc2": 24, "enc3": 48, "enc4": 64, "up": 24, "dec": 32, "head": 16},
}


def conv_bn_relu(in_ch, out_ch):
    return nn.Sequential(nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
                         nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True))


class KeypointHeatmapNet(nn.Module):
    def __init__(self, num_keypoints=2, base_channels=32, predict_angle=False,
                 heatmap_size=48, coordinate_angle_head=True,
                 decode="global", presence_head=False, view_dim=0,
                 angle_uncertainty=False, angle_detach=False, decode_beta_init=2.0,
                 angle_confidence_inputs=False, widths=None):
        super().__init__()
        if widths is not None:
            if isinstance(widths, str):
                widths = STUDENT_PRESETS[widths]
            if isinstance(widths, dict):
                widths = [int(widths[k]) for k in STUDENT_WIDTH_KEYS]
            widths = [int(w) for w in widths]
            if len(widths) != len(STUDENT_WIDTH_KEYS):
                raise ValueError(f"widths needs {len(STUDENT_WIDTH_KEYS)} values {STUDENT_WIDTH_KEYS}")
            if heatmap_size != 48:
                raise ValueError("student widths support the 48x48 heatmap only")
        self.widths = widths
        if decode not in ("global", "softmax"):
            raise ValueError(f"decode must be 'global' or 'softmax' (got {decode!r})")
        self.predict_angle = predict_angle
        self.heatmap_size = heatmap_size
        self.coordinate_angle_head = coordinate_angle_head
        self.decode = decode
        self.has_presence = bool(presence_head)
        self.view_dim = int(view_dim)
        self.angle_uncertainty = bool(angle_uncertainty)
        self.angle_detach = bool(angle_detach)
        # synth_014's "coordinate_conf" head: each keypoint's (detached) heatmap peak
        # as K extra angle-head inputs. Kept so that checkpoint loads, exports and
        # fine-tunes as itself.
        self.angle_confidence_inputs = bool(angle_confidence_inputs)
        self.num_keypoints = num_keypoints
        # Architecture record saved WITH the weights, so export/evaluate rebuild the
        # exact graph instead of inferring it from tensor shapes (the angle head's
        # input width is ambiguous once peaks, presence and view can all feed it).
        self.register_buffer("arch", torch.tensor([
            1 if decode == "softmax" else 0, int(bool(presence_head)), int(view_dim),
            int(bool(angle_uncertainty)), int(bool(angle_confidence_inputs)),
            int(bool(angle_detach))], dtype=torch.int64))

        if widths is not None:
            # Student: persistent record so export/evaluate rebuild the same widths.
            self.register_buffer("widths_record", torch.tensor(widths, dtype=torch.int64))
            w_stem, w2, w3, w4, w_up, w_dec, w_head = widths
            self.enc1 = conv_bn_relu(3, w_stem)          # 192, single conv, then pool
            self.pool1 = nn.MaxPool2d(2)
            self.enc2 = DoubleConv(w_stem, w2)           # 96
            self.pool2 = nn.MaxPool2d(2)
            self.enc3 = DoubleConv(w2, w3)               # 48 (skip)
            self.pool3 = nn.MaxPool2d(2)
            self.enc4 = DoubleConv(w3, w4)               # 24 (bottleneck)
            self.up1 = nn.ConvTranspose2d(w4, w_up, 2, stride=2)
            self.dec1 = DoubleConv(w_up + w3, w_dec)
            dec_out, head_mid, bottleneck = w_dec, w_head, w4
        else:
            # --- Encoder: 192 -> 96 -> 48 -> 24 ---
            self.enc1 = DoubleConv(3, base_channels)
            self.pool1 = nn.MaxPool2d(2)
            self.enc2 = DoubleConv(base_channels, base_channels * 2)
            self.pool2 = nn.MaxPool2d(2)
            self.enc3 = DoubleConv(base_channels * 2, base_channels * 4)
            self.pool3 = nn.MaxPool2d(2)
            self.enc4 = DoubleConv(base_channels * 4, base_channels * 4)  # bottleneck

            # --- Decoder: 24 -> 48 ---
            # up1 takes bottleneck (base_channels*4) → base_channels*2 at 2× resolution
            # After cat with e3 (base_channels*4): total = base_channels*2 + base_channels*4 = base_channels*6
            self.up1 = nn.ConvTranspose2d(base_channels * 4, base_channels * 2, 2, stride=2)
            self.dec1 = DoubleConv(base_channels * 6, base_channels * 2)
            dec_out, head_mid, bottleneck = base_channels * 2, base_channels, base_channels * 4

        # --- Optional second decoder stage: 48 -> 96 ---
        # Halves localization quantization. The runtime decodes the heatmap over a
        # ~960 px crop, so a 48x48 grid quantizes every keypoint to 20 px per cell;
        # 96x96 makes that 10 px. Costs about +25% FLOPs.
        if heatmap_size == 96:
            self.up2 = nn.ConvTranspose2d(base_channels * 2, base_channels, 2, stride=2)
            self.dec2 = DoubleConv(base_channels * 3, base_channels * 2)
        elif heatmap_size != 48:
            raise ValueError(
                f"heatmap_size must be 48 or 96 (got {heatmap_size}); the decoder has "
                f"stages for those two only.")

        # --- Output head: logits; heatmaps = sigmoid(logits) ---
        # The Sigmoid used to be the last element of this Sequential. It has no
        # parameters, so moving it out keeps head.0..head.3 and every old checkpoint
        # loads unchanged — and the softmax decode needs the logits.
        self.head = nn.Sequential(
            nn.Conv2d(dec_out, head_mid, 3, padding=1, bias=False),
            nn.BatchNorm2d(head_mid),
            nn.ReLU(inplace=True),
            nn.Conv2d(head_mid, num_keypoints, 1),
        )

        self.register_buffer("dsnt", dsnt_normalized_coords(heatmap_size), persistent=False)
        if decode == "softmax":
            # Learned sharpness, parameterised in log space so it stays positive.
            self.decode_log_beta = nn.Parameter(torch.tensor(math.log(decode_beta_init)))

        # --- Presence head: is keypoint k inside this crop? ---
        # Pooled bottleneck (where is there arm at all) + each channel's peak logit
        # (did the decoder find a peak). Logits; sigmoid at export.
        if self.has_presence:
            self.presence_head = nn.Linear(bottleneck * 2 + num_keypoints, num_keypoints)

        # --- Auxiliary head: scalar elbow hinge angle ---
        if predict_angle:
            if coordinate_angle_head and num_keypoints < 3:
                raise ValueError(
                    f"The coordinate-conditioned angle head needs the tip/mid/hinge "
                    f"triple (K>=3), got K={num_keypoints}. Pass "
                    f"coordinate_angle_head=False to use the pooled head instead.")
            if coordinate_angle_head:
                # COORDINATE-CONDITIONED HEAD.
                #
                # Reads the sub-pixel keypoints the network already produces:
                #   v1 = tip - mid,  v2 = hinge - mid,  |v1|, |v2|, cos(v1, v2)
                # Differences are translation-invariant by construction, the lengths
                # carry foreshortening. Optional extra inputs: presence probabilities
                # (so a missing keypoint's coordinate can be discounted) and the view
                # vector (so foreshortening can be resolved against the viewpoint).
                #
                # No atan2: the graph gains only normalize, matmul, subtract, norm and
                # dot, all well covered by Sentis.
                n_in = (7 + (num_keypoints if self.angle_confidence_inputs else 0)
                        + (num_keypoints if self.has_presence else 0) + self.view_dim)
                n_out = 2 if self.angle_uncertainty else 1
                if not self.has_presence and not self.view_dim and n_out == 1:
                    # Exactly the pre-10/14 layouts — "coordinate" (7 inputs) and
                    # synth_014's "coordinate_conf" (7 + K peaks): angle_head.0 /
                    # angle_head.2, so those checkpoints keep their angle weights. Their
                    # trailing Tanh had no parameters; forward_all applies tanh.
                    self.angle_head = nn.Sequential(
                        nn.Linear(n_in, 32), nn.ReLU(inplace=True), nn.Linear(32, 1))
                else:
                    # More inputs than the 7 geometric features: one extra hidden layer.
                    self.angle_head = nn.Sequential(
                        nn.Linear(n_in, 64), nn.ReLU(inplace=True),
                        nn.Linear(64, 64), nn.ReLU(inplace=True),
                        nn.Linear(64, n_out))
            else:
                if (self.view_dim or self.angle_uncertainty or self.has_presence
                        or self.angle_confidence_inputs):
                    raise ValueError("view/presence/uncertainty need the coordinate angle head")
                # Legacy pooled head. Retained so synth_007 / synth_009 / ft_010
                # checkpoints still load and can be re-scored.
                if widths is not None:
                    raise ValueError("student widths need the coordinate angle head")
                self.angle_head = nn.Sequential(
                    nn.AdaptiveAvgPool2d(1),
                    nn.Flatten(),
                    nn.Linear(base_channels * 4, base_channels),
                    nn.ReLU(inplace=True),
                    nn.Linear(base_channels, 1),
                    nn.Tanh(),
                )

    # ------------------------------------------------------------------ helpers
    @property
    def decode_beta(self) -> torch.Tensor:
        return self.decode_log_beta.exp()

    def decode_keypoints(self, logits: torch.Tensor) -> torch.Tensor:
        """Sub-pixel keypoints in [-1, 1] from head LOGITS. (B, K, 2)."""
        if self.decode == "softmax":
            return spatial_softmax_argmax(logits, self.decode_beta, self.dsnt)
        return soft_argmax(torch.sigmoid(logits), self.dsnt)

    def keypoints_norm(self, heatmaps: torch.Tensor) -> torch.Tensor:
        """Sub-pixel keypoints in [-1, 1] from a SIGMOID heatmap tensor. (B, K, 2).

        Kept for callers that only hold heatmaps. For the softmax decode the logits
        are recovered with logit(); the clamp keeps saturated pixels finite.
        """
        if self.decode == "softmax":
            h = heatmaps.clamp(1e-6, 1.0 - 1e-6)
            return spatial_softmax_argmax(torch.log(h) - torch.log1p(-h),
                                          self.decode_beta, self.dsnt)
        return soft_argmax(heatmaps, self.dsnt)

    def _trunk(self, x):
        e1 = self.enc1(x)                    # 192
        e2 = self.enc2(self.pool1(e1))       #  96
        e3 = self.enc3(self.pool2(e2))       #  48
        e4 = self.enc4(self.pool3(e3))       #  24
        d1 = self.up1(e4)
        d1 = torch.cat([d1, e3], dim=1)
        d1 = self.dec1(d1)
        if self.heatmap_size == 96:
            d1 = self.up2(d1)
            d1 = torch.cat([d1, e2], dim=1)
            d1 = self.dec2(d1)
        return e4, self.head(d1)

    def forward_all(self, x, view=None):
        """Every output as a dict (training and export use this):

            logits, heatmaps, keypoints (B,K,2)        always
            presence_logits (B,K)                      with presence_head
            angle (B,1) in [-1,1]                      with predict_angle
            angle_log_sigma (B,1)                      with angle_uncertainty

        Absent outputs are left out rather than set to None — nn.DataParallel cannot
        gather None values.
        """
        e4, logits = self._trunk(x)
        heatmaps = torch.sigmoid(logits)
        out = {"logits": logits, "heatmaps": heatmaps}

        kp = self.decode_keypoints(logits)
        out["keypoints"] = kp

        if self.has_presence:
            pooled = torch.cat([e4.mean(dim=(2, 3)), e4.amax(dim=(2, 3)),
                                logits.amax(dim=(2, 3))], dim=1)
            out["presence_logits"] = self.presence_head(pooled)

        if not self.predict_angle:
            return out

        if not self.coordinate_angle_head:
            out["angle"] = self.angle_head(e4)
            return out

        kpa = kp.detach() if self.angle_detach else kp
        v1 = kpa[:, 0] - kpa[:, 1]              # tip   - mid
        v2 = kpa[:, 2] - kpa[:, 1]              # hinge - mid
        l1 = v1.norm(dim=-1)
        l2 = v2.norm(dim=-1)
        cos = (v1 * v2).sum(-1) / (l1 * l2).clamp(min=1e-6)
        parts = [v1, v2, l1[:, None], l2[:, None], cos[:, None]]
        if self.angle_confidence_inputs:
            # detached: the angle loss must not reshape peak heights, which the runtime
            # confidence gate reads.
            parts.append(heatmaps.flatten(2).amax(dim=-1).detach())
        if self.has_presence:
            parts.append(torch.sigmoid(out["presence_logits"]).detach())
        if self.view_dim:
            if view is None:
                # No viewpoint known: the all-zero vector is exactly what training
                # shows the head for "view not valid" (view dropout, legacy labels).
                view = kpa.new_zeros(kpa.shape[0], self.view_dim)
            parts.append(view)
        raw = self.angle_head(torch.cat(parts, dim=-1))
        out["angle"] = torch.tanh(raw[:, :1])   # target is hinge_angle_degrees / 180
        if self.angle_uncertainty:
            out["angle_log_sigma"] = ANGLE_LOG_SIGMA_MIN + (
                ANGLE_LOG_SIGMA_MAX - ANGLE_LOG_SIGMA_MIN) * torch.sigmoid(raw[:, 1:2])
        return out

    def forward(self, x, view=None, return_all=False):
        """Legacy contract: heatmaps, or (heatmaps, angle) when predict_angle.
        return_all=True returns forward_all's dict (routable through DataParallel)."""
        out = self.forward_all(x, view)
        if return_all:
            return out
        if not self.predict_angle:
            return out["heatmaps"]
        return out["heatmaps"], out["angle"]


def angle_head_kind(state_dict: dict) -> str:
    """Which angle head a checkpoint was trained with: 'coordinate', 'pooled', or 'none'.

    The two heads are distinguishable by key layout, so a checkpoint never has to be
    trusted to describe itself:
      pooled     — AdaptiveAvgPool2d, Flatten, Linear, ReLU, Linear, Tanh → angle_head.2
      coordinate      — Linear(7), ReLU, Linear                          → angle_head.0
      coordinate_conf — Linear(7 + K peaks) (synth_014)                  → angle_head.0
      coordinate_v2   — any coordinate head saved with an `arch` record (10/14+)
    """
    if "angle_head.0.weight" in state_dict:
        if "arch" in state_dict:
            a = [int(x) for x in state_dict["arch"].tolist()]
            if not (a[1] or a[2] or a[3]):     # no presence / view / uncertainty: legacy layout
                return "coordinate_conf" if a[4] else "coordinate"
            return "coordinate_v2"
        return ("coordinate" if state_dict["angle_head.0.weight"].shape[1] == 7
                else "coordinate_conf")
    if "angle_head.2.weight" in state_dict:
        return "pooled"
    return "none"


def angle_head_options(kind: str) -> dict:
    """Constructor kwargs for a LEGACY angle-head kind (cluster utilities such as
    compare_mirror_eval.py / check_onnx_export.py use this). For anything else, rebuild
    from the checkpoint with model_kwargs_from_state."""
    return {"coordinate_angle_head": kind in ("coordinate", "coordinate_conf", "coordinate_v2"),
            "angle_confidence_inputs": kind == "coordinate_conf"}


def model_kwargs_from_state(state_dict: dict, num_keypoints: int) -> dict:
    """Constructor arguments that reproduce a checkpoint's architecture from its keys.

    Lets export/evaluate rebuild exactly the graph that was trained instead of trusting
    run_info.json, which predates most of these options.
    """
    kw = {"num_keypoints": num_keypoints}
    kw["base_channels"] = int(state_dict["enc1.0.weight"].shape[0])
    if "widths_record" in state_dict:
        kw["widths"] = [int(x) for x in state_dict["widths_record"].tolist()]
    kw["heatmap_size"] = 96 if "up2.weight" in state_dict else 48
    kind = angle_head_kind(state_dict)
    kw["predict_angle"] = kind != "none"
    kw["coordinate_angle_head"] = kind != "pooled"
    if "arch" in state_dict:
        a = [int(x) for x in state_dict["arch"].tolist()]
        kw.update(decode="softmax" if a[0] else "global", presence_head=bool(a[1]),
                  view_dim=a[2], angle_uncertainty=bool(a[3]),
                  angle_confidence_inputs=bool(a[4]), angle_detach=bool(a[5]))
        return kw
    # Pre-10/14 checkpoints: only the two legacy coordinate layouts existed.
    kw["angle_confidence_inputs"] = kind == "coordinate_conf"
    return kw


# Keys a checkpoint may legitimately lack when it predates an optional part. A model
# resumed from such a checkpoint starts those parts from their initialisation.
_OPTIONAL_PREFIXES = ("angle_head.", "presence_head.", "decode_log_beta", "arch",
                      "widths_record")


def load_inference_weights(model: "KeypointHeatmapNet", state_dict: dict) -> None:
    """Load a checkpoint, tolerating a mismatched or missing optional head.

    A checkpoint trained with predict_angle=True carries angle_head.* keys that an
    inference-mode model built with predict_angle=False doesn't have, and vice versa;
    the coordinate and pooled heads also differ in SHAPE, and load_state_dict raises
    on a size mismatch rather than reporting it as missing/unexpected — so incompatible
    optional keys are dropped here explicitly. The presence head and the softmax
    sharpness are new (10/14): an older checkpoint simply lacks them.

    Any mismatch in the trunk is a real bug and must still fail loudly.
    """
    own = model.state_dict()
    filtered, dropped = {}, []
    for key, value in state_dict.items():
        if key in ("arch", "widths_record"):
            continue  # the model's own architecture record always wins
        if key.startswith(_OPTIONAL_PREFIXES) and (
            key not in own or own[key].shape != getattr(value, "shape", None)
        ):
            dropped.append(key)
            continue
        filtered[key] = value

    if any(k.startswith("angle_head.") for k in dropped):
        print(f"[model] dropped incompatible angle_head parameter(s) "
              f"({angle_head_kind(state_dict)} checkpoint into a "
              f"{'coordinate' if getattr(model, 'coordinate_angle_head', False) else 'pooled'} "
              f"head with a different input/output layout). The angle output of this model "
              f"is NOT the checkpoint's — retrain/fine-tune it before trusting it.")

    result = model.load_state_dict(filtered, strict=False)
    missing_optional = [k for k in result.missing_keys
                        if k.startswith(_OPTIONAL_PREFIXES) and k not in ("arch", "widths_record")]
    if missing_optional:
        print(f"[model] checkpoint lacks {len(missing_optional)} optional parameter(s) "
              f"({', '.join(sorted({k.split('.')[0] for k in missing_optional}))}); "
              f"they start from initialisation.")
    bad_missing = [k for k in result.missing_keys if not k.startswith(_OPTIONAL_PREFIXES)]
    bad_unexpected = [k for k in result.unexpected_keys if not k.startswith(_OPTIONAL_PREFIXES)]
    if bad_missing or bad_unexpected:
        raise RuntimeError(
            f"Checkpoint/model mismatch beyond the optional heads — "
            f"missing={bad_missing} unexpected={bad_unexpected}"
        )
