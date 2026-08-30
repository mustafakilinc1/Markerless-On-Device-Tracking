"""
Small U-Net style CNN for keypoint heatmap prediction.

Input:  192x192x3 (or configurable)
Output: 48x48xK  (one heatmap per keypoint, K=2 for forearm-only model)

The encoder downsamples 192->96->48->24, the decoder upsamples
24->48, then a final conv projects to K channels.  Intentionally
lightweight so it runs well at ~15 ms on Quest 3 via Unity Sentis GPUCompute.
"""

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
    """Sub-pixel keypoint coordinates in [-1, 1]. (B, K, H, W) -> (B, K, 2)."""
    B, K, H, W = heatmaps.shape
    flat = heatmaps.reshape(B, K, H * W)
    flat = flat / flat.sum(dim=-1, keepdim=True).clamp(min=1e-6)
    return flat @ coords.reshape(H * W, 2)


class KeypointHeatmapNet(nn.Module):
    def __init__(self, num_keypoints=2, base_channels=32, predict_angle=False,
                 heatmap_size=48, coordinate_angle_head=True):
        super().__init__()
        self.predict_angle = predict_angle
        self.heatmap_size = heatmap_size
        self.coordinate_angle_head = coordinate_angle_head

        # --- Encoder: 512 -> 256 -> 128 -> 64 ---
        self.enc1 = DoubleConv(3, base_channels)                     # 512
        self.pool1 = nn.MaxPool2d(2)                                 # 256
        self.enc2 = DoubleConv(base_channels, base_channels * 2)     # 256
        self.pool2 = nn.MaxPool2d(2)                                 # 128
        self.enc3 = DoubleConv(base_channels * 2, base_channels * 4) # 128
        self.pool3 = nn.MaxPool2d(2)                                 #  64
        self.enc4 = DoubleConv(base_channels * 4, base_channels * 4) #  64  (bottleneck)

        # --- Decoder: 64 -> 128 ---
        # up1 takes bottleneck (base_channels*4) → base_channels*2 at 2× resolution
        # After cat with e3 (base_channels*4): total = base_channels*2 + base_channels*4 = base_channels*6
        self.up1 = nn.ConvTranspose2d(base_channels * 4, base_channels * 2, 2, stride=2)  # 48
        self.dec1 = DoubleConv(base_channels * 6, base_channels * 2)                      # 48  (skip from enc3)

        # --- Optional second decoder stage: 48 -> 96 ---
        # Halves localization quantization. The runtime decodes the heatmap over a
        # ~960 px crop, so a 48x48 grid quantizes every keypoint to 20 px per cell;
        # 96x96 makes that 10 px. Costs about +25% FLOPs (~2.0 -> 2.5 GMACs), which the
        # measured 179 ms end-to-end budget absorbs easily (the network is ~15 ms of it).
        #
        # This is the one sizing change worth making — and only AFTER the dataset
        # coverage (P1) and the evaluation protocol (P2) are fixed. Scaling the model
        # while the training distribution covers a quarter of the operating range just
        # buys a better fit to the wrong support.
        if heatmap_size == 96:
            self.up2 = nn.ConvTranspose2d(base_channels * 2, base_channels, 2, stride=2)  # 96
            self.dec2 = DoubleConv(base_channels * 3, base_channels * 2)                  # 96 (skip from enc2)
        elif heatmap_size != 48:
            raise ValueError(
                f"heatmap_size must be 48 or 96 (got {heatmap_size}); the decoder has "
                f"stages for those two only.")

        # --- Output head: 48x48xK ---
        self.head = nn.Sequential(
            nn.Conv2d(base_channels * 2, base_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(base_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_channels, num_keypoints, 1),   # 48x48xK
            nn.Sigmoid(),                                  # [0,1] range
        )

        # --- Auxiliary head: scalar elbow hinge angle from labels ---
        # Signal from dataset.py return_angle / hinge_angle_degrees. When a checkpoint
        # was trained with predict_angle=True, export_onnx.py also exposes this as an
        # ONNX output ("angle_degrees") for Unity's vision-only tracking path — see
        # model_provenance for whether a given exported model has it.
        if predict_angle:
            if coordinate_angle_head and num_keypoints < 3:
                raise ValueError(
                    f"The coordinate-conditioned angle head needs the tip/mid/hinge "
                    f"triple (K>=3), got K={num_keypoints}. Pass "
                    f"coordinate_angle_head=False to use the pooled head instead.")
            if coordinate_angle_head:
                # COORDINATE-CONDITIONED HEAD (default).
                #
                # The previous head was AdaptiveAvgPool2d(1) over the bottleneck. That
                # pool discards ALL spatial information, so the head structurally
                # cannot compute a positional quantity — it can only correlate the
                # angle with global appearance statistics. This is a correctness fix,
                # not a capacity change: the model already reaches 94.3% PCK@5 on its
                # own distribution, so capacity was never the binding constraint.
                #
                # Instead, read the sub-pixel keypoints the network already produces
                # and hand the head the GEOMETRY:
                #   v1 = tip   - mid,   v2 = hinge - mid
                # Differences of coordinates are translation-invariant BY
                # CONSTRUCTION, so a crop shift can no longer move the output — which
                # is the failure the pooled head had no defence against.
                #
                # The two lengths |v1|, |v2| carry foreshortening, which is the cue
                # needed to lift a projected 2D angle to the 3D hinge angle. That
                # ambiguity is what collapses tip confidence to 0.00 under deep
                # flexion, when tip and mid project almost on top of each other.
                #
                # 7 inputs: v1(2) + v2(2) + |v1| + |v2| + cos(angle between them).
                # ~290 parameters, down from ~4k.
                #
                # Deliberately NO atan2: the graph gains only normalize, matmul,
                # subtract, norm and dot, all well covered by Sentis. atan2 is the one
                # op likely to fail export.
                self.register_buffer("dsnt", dsnt_normalized_coords(heatmap_size),
                                     persistent=False)
                self.angle_head = nn.Sequential(
                    nn.Linear(7, 32),
                    nn.ReLU(inplace=True),
                    nn.Linear(32, 1),
                    nn.Tanh(),  # target is hinge_angle_degrees / 180, bounded [-1, 1]
                )
            else:
                # Legacy pooled head. Retained so synth_007 / synth_009 / ft_010
                # checkpoints still load and can be re-scored under the new protocol.
                self.angle_head = nn.Sequential(
                    nn.AdaptiveAvgPool2d(1),
                    nn.Flatten(),
                    nn.Linear(base_channels * 4, base_channels),
                    nn.ReLU(inplace=True),
                    nn.Linear(base_channels, 1),
                    nn.Tanh(),
                )

    def forward(self, x):
        # Encode: 192 -> 96 -> 48 -> 24
        e1 = self.enc1(x)                    # 192
        e2 = self.enc2(self.pool1(e1))       #  96
        e3 = self.enc3(self.pool2(e2))       #  48
        e4 = self.enc4(self.pool3(e3))       #  24

        # Decode: 24 -> 48
        d1 = self.up1(e4)                    #  48
        d1 = torch.cat([d1, e3], dim=1)      # skip connection from 48
        d1 = self.dec1(d1)                   #  48

        if self.heatmap_size == 96:
            d1 = self.up2(d1)                #  96
            d1 = torch.cat([d1, e2], dim=1)  # skip connection from 96
            d1 = self.dec2(d1)               #  96

        # Head
        out = self.head(d1)                  # heatmap_size^2 x K

        if not self.predict_angle:
            return out

        if not self.coordinate_angle_head:
            return out, self.angle_head(e4)   # legacy pooled head

        kp = soft_argmax(out, self.dsnt)      # (B, K, 2) sub-pixel, in [-1, 1]
        v1 = kp[:, 0] - kp[:, 1]              # tip   - mid
        v2 = kp[:, 2] - kp[:, 1]              # hinge - mid
        l1 = v1.norm(dim=-1)
        l2 = v2.norm(dim=-1)                  # lengths carry foreshortening
        cos = (v1 * v2).sum(-1) / (l1 * l2).clamp(min=1e-6)
        feat = torch.cat([v1, v2, l1[:, None], l2[:, None], cos[:, None]], dim=-1)
        angle = self.angle_head(feat)         # (B, 1) in [-1, 1]; x180 in the export wrapper
        return out, angle

    def keypoints_norm(self, heatmaps: torch.Tensor) -> torch.Tensor:
        """Sub-pixel keypoints in [-1, 1] from a heatmap tensor. (B, K, 2).

        Exported as a third ONNX output. The runtime currently decodes a 48x48 heatmap
        over a ~960 px crop, i.e. it quantizes every keypoint to 20 px per cell; these
        coordinates feed the geometric solver directly at sub-pixel precision instead.
        """
        coords = self.dsnt if hasattr(self, "dsnt") else \
            dsnt_normalized_coords(self.heatmap_size).to(heatmaps.device)
        return soft_argmax(heatmaps, coords)


def angle_head_kind(state_dict: dict) -> str:
    """Which angle head a checkpoint was trained with: 'coordinate', 'pooled', or 'none'.

    The two heads are distinguishable by key layout, so a checkpoint never has to be
    trusted to describe itself:
      pooled     — AdaptiveAvgPool2d, Flatten, Linear, ReLU, Linear, Tanh → angle_head.2
      coordinate — Linear, ReLU, Linear, Tanh                            → angle_head.0
    """
    if "angle_head.0.weight" in state_dict:
        return "coordinate"
    if "angle_head.2.weight" in state_dict:
        return "pooled"
    return "none"


def load_inference_weights(model: "KeypointHeatmapNet", state_dict: dict) -> None:
    """Load a checkpoint for inference/export, tolerating a mismatched angle head.

    A checkpoint trained with predict_angle=True carries angle_head.* keys that an
    inference-mode model built with predict_angle=False (evaluate.py always scores the
    deployed heatmap-only path; export_onnx.py builds predict_angle=False only for
    checkpoints that were trained that way) doesn't have, and vice versa for a model
    being resumed into a run that newly enables the angle head.

    Since the coordinate-conditioned head replaced the pooled one, the mismatch can
    also be in SHAPE rather than in key presence: the pooled head's first Linear takes
    base_channels*4 inputs, the coordinate head's takes 7. load_state_dict raises on a
    size mismatch rather than reporting it as missing/unexpected, so those keys are
    dropped here explicitly — otherwise every pre-existing angle-trained checkpoint
    (synth_007, synth_009, ft_010) becomes unloadable and unre-scorable.

    Any other mismatch is a real bug and must still fail loudly.
    """
    own = model.state_dict()
    filtered, dropped = {}, []
    for key, value in state_dict.items():
        if key.startswith("angle_head.") and (
            key not in own or own[key].shape != getattr(value, "shape", None)
        ):
            dropped.append(key)
            continue
        filtered[key] = value

    if dropped:
        print(f"[model] dropped {len(dropped)} incompatible angle_head parameter(s) "
              f"({angle_head_kind(state_dict)} checkpoint into a "
              f"{'coordinate' if getattr(model, 'coordinate_angle_head', False) else 'pooled'} "
              f"head). The angle output of this model is NOT the checkpoint's — score "
              f"keypoints only, or rebuild the model with the matching head.")

    result = model.load_state_dict(filtered, strict=False)
    bad_missing = [k for k in result.missing_keys if not k.startswith("angle_head.")]
    bad_unexpected = [k for k in result.unexpected_keys if not k.startswith("angle_head.")]
    if bad_missing or bad_unexpected:
        raise RuntimeError(
            f"Checkpoint/model mismatch beyond the angle head — "
            f"missing={bad_missing} unexpected={bad_unexpected}"
        )
