"""
Training-time augmentation shared by the synthetic and real datasets.

Two jobs:

1. GEOMETRY — in-plane rotation with keypoints that actually follow the pixels.
   The previous dataset.py rotated the image counter-clockwise (torchvision/PIL) and
   the keypoints clockwise, so at +/-10 deg a keypoint 66 px from the centre landed
   ~22 px from its label (measured with a dot test, 2026-10-14). It also filled the
   corners black, which leaked the rotation to the network. Here the image is
   reflect-padded before rotating and the keypoints use the matching transform.

2. CAMERA REALISM WITHOUT REAL FRAMES — calibrating synthetic photometrics to measured
   real frames did not hold up, so instead the network sees a deliberately wide range
   of what a passthrough camera does to an image: white balance and tint, exposure,
   contrast, gamma, saturation, signal-dependent sensor noise (incl. the blotchy low-
   frequency noise a denoiser leaves), defocus, camera motion blur and the forearm's
   own motion blur about the hinge. Each effect is drawn independently per sample, so
   every epoch sees a new combination; `strength` scales every range toward identity
   (1.0 for synthetic, ~0.35 for real frames that already are real).

Order follows the physical pipeline: object/camera blur -> exposure -> sensor noise ->
ISP (white balance, contrast, gamma, saturation) -> 8-bit quantisation.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field, fields

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


@dataclass
class AugmentConfig:
    """All ranges at strength 1. Read from the run config's "augment" block."""
    rotation_deg: float = 10.0
    # Photometric (each effect has its own probability; ranges are [lo, hi]).
    p_white_balance: float = 0.8
    temperature: float = 0.22          # R *= 1+t*T, B *= 1-t*T, t ~ U(-1, 1)
    tint: float = 0.08                 # G *= 1 + U(-tint, tint)
    channel_jitter: float = 0.04       # independent per-channel gain
    p_exposure: float = 0.9
    exposure: tuple = (0.35, 1.4)      # log-uniform gain (dim indoor passthrough ~0.22 mean)
    p_contrast: float = 0.7
    contrast: tuple = (0.6, 1.4)
    p_gamma: float = 0.7
    gamma: tuple = (0.6, 1.8)          # log-uniform, out = in ** gamma
    p_saturation: float = 0.6
    saturation: tuple = (0.5, 1.35)
    p_noise: float = 0.8
    read_noise: tuple = (0.002, 0.03)  # sigma at black, [0,1] units
    shot_noise: tuple = (0.0, 0.015)   # variance per unit signal
    p_noise_lowfreq: float = 0.4       # denoiser-style blotches (noise drawn at 1/2-1/4 res)
    p_defocus: float = 0.6
    defocus_sigma: tuple = (0.3, 1.3)  # px at 192
    p_camera_blur: float = 0.3
    camera_blur_px: tuple = (2.0, 9.0) # linear kernel length at 192
    p_arm_blur: float = 0.3
    arm_blur_deg: tuple = (1.0, 8.0)   # hinge sweep during the exposure
    p_quantize: float = 0.5
    # Crop-scale augmentation for full-frame real captures (see sample_square_crop).
    # Off by default so an unset config reproduces earlier runs exactly.
    p_recrop: float = 0.0              # share of train samples whose recorded crop is replaced
    p_recrop_full: float = 0.3         # of those: use the largest square the frame allows
    recrop_pad: tuple = (1.3, 4.0)     # otherwise side = keypoint-bbox long side * logU(pad)
    recrop_min_side: int = 192         # never upsample past the model input
    recrop_jitter: float = 1.0         # 0 = arm centred, 1 = anywhere it still fits
    # Rotation-aligned crops (BlazePose-style tracked crop): of the re-cropped samples,
    # this share is also rotated so hinge->tip points up, within +/- the jitter. Keep 0
    # until the runtime rotates its crop the same way.
    p_recrop_align: float = 0.0
    recrop_align_jitter_deg: float = 20.0
    # Runtime-matched crops (runtime_crop.py): of the re-cropped samples, this share uses the
    # headset's own crop rule (ArcCropSolver arc crop, or the #9 tracked window) instead of
    # a random square. Off by default.
    p_recrop_runtime: float = 0.0
    runtime_tracked_share: float = 0.5         # of those: tracked window instead of the arc
    runtime_window_half_deg: tuple = (15.0, 70.0)  # (still, widest moving); 70 ~ the arc crop
    runtime_window_p_still: float = 0.7        # share of tracked crops at the still width
    runtime_centre_err_deg: float = 10.0       # window centre = true angle + U(+-this)
    runtime_tracked_pad: tuple = (1.5, 2.0)

    @classmethod
    def from_dict(cls, d: dict | None) -> "AugmentConfig":
        cfg = cls()
        for f in fields(cls):
            if d and f.name in d:
                v = d[f.name]
                setattr(cfg, f.name, tuple(v) if isinstance(v, list) else v)
        return cfg


def _lerp_range(rng: tuple, strength: float, identity: float):
    lo, hi = rng
    return identity + (lo - identity) * strength, identity + (hi - identity) * strength


def _log_uniform(lo: float, hi: float) -> float:
    return math.exp(random.uniform(math.log(lo), math.log(hi)))


# ---------------------------------------------------------------------------- geometry

def rotate_with_keypoints(img: Image.Image, kps, angle_deg: float, extra: Image.Image = None):
    """Rotate img (and an optional aligned mask) by angle_deg counter-clockwise about
    the image centre; return the keypoints moved the same way.

    kps: list of (x, y, visible) in continuous pixel coordinates of img. Returns
    (img, kps, extra). Visibility is not touched here — the caller re-tests "inside".
    """
    if abs(angle_deg) < 1e-3:
        return img, list(kps), extra
    w, h = img.size
    a = math.radians(angle_deg)
    c, s = math.cos(a), math.sin(a)
    # Margin the rotated frame reaches past the original edges, plus slack.
    m = int(math.ceil(0.5 * max(w, h) * (abs(s) + abs(c) - 1.0))) + 2
    m = min(m, min(w, h) - 1)

    def _rot(im, resample):
        arr = np.asarray(im)
        pad = ((m, m), (m, m)) + (((0, 0),) if arr.ndim == 3 else ())
        big = Image.fromarray(np.pad(arr, pad, mode="reflect"))
        big = big.rotate(angle_deg, resample=resample, center=(w / 2.0 + m, h / 2.0 + m))
        return big.crop((m, m, m + w, m + h))

    out_img = _rot(img, Image.BILINEAR)
    out_extra = _rot(extra, Image.BILINEAR) if extra is not None else None

    cx, cy = w / 2.0, h / 2.0
    out = []
    for x, y, vis in kps:
        dx, dy = x - cx, y - cy
        # Counter-clockwise ON SCREEN in y-down coordinates.
        out.append((cx + dx * c + dy * s, cy - dx * s + dy * c, vis))
    return out_img, out, out_extra


# Margin kept between the keypoint bbox and the crop edge when the crop is large enough.
_CROP_FIT_MARGIN = 1.1


def _keypoint_bbox(kps, frame_w: int, frame_h: int):
    """(cx, cy, long_side) of the labelled keypoints that lie inside the frame, or None
    when fewer than two do (nothing to frame a crop around)."""
    pts = [(x, y) for x, y, vis in kps if vis and 0.0 <= x < frame_w and 0.0 <= y < frame_h]
    if len(pts) < 2:
        return None
    xs, ys = zip(*pts)
    long_side = max(max(xs) - min(xs), max(ys) - min(ys), 16.0)
    return 0.5 * (min(xs) + max(xs)), 0.5 * (min(ys) + max(ys)), long_side


def _place_square(cx: float, cy: float, side: float, frame_w: int, frame_h: int):
    """Integer (x, y, side) of a square centred on (cx, cy), shifted to stay in the frame."""
    side = int(round(min(side, frame_w, frame_h)))
    x = int(round(min(max(cx - side / 2.0, 0.0), frame_w - side)))
    y = int(round(min(max(cy - side / 2.0, 0.0), frame_h - side)))
    return x, y, side


def sample_square_crop(kps, frame_w: int, frame_h: int, cfg: AugmentConfig, rng=random):
    """Random square crop of a full frame that still contains the arm.

    WHY: in real v004 the arm was filmed from farther away when flexed, so the recorded
    crop was small at flexion and full-size near extension (train rho(angle, crop) = +0.38,
    rho(angle, distance) = -0.64). ft_014 learned crop scale as an angle cue: scored with
    its recorded crops it was unbiased, but given the full-size crops the headset actually
    produced it read -110 deg as -95 deg (the 2026-10-24 device under-read). Drawing the
    crop size and position independently of the angle removes the cue from both inputs:
    the image (apparent arm size) and the view vector (crop_width / fx), which the caller
    must recompute for the returned rectangle.

    kps: (x, y, visible) in full-frame pixels. Returns (x, y, side) or None when the
    keypoints cannot frame a crop (the caller keeps the recorded one).
    """
    box = _keypoint_bbox(kps, frame_w, frame_h)
    if box is None:
        return None
    cx, cy, long_side = box
    max_side = float(min(frame_w, frame_h))
    if rng.random() < cfg.p_recrop_full:
        side = max_side
    else:
        lo, hi = cfg.recrop_pad
        side = long_side * math.exp(rng.uniform(math.log(lo), math.log(hi)))
        side = min(max(side, float(cfg.recrop_min_side)), max_side)
    # Slide the crop over the arm by up to the slack that still keeps the bbox inside.
    slack = max(0.0, side - long_side * _CROP_FIT_MARGIN) / 2.0 * cfg.recrop_jitter
    cx += rng.uniform(-slack, slack)
    cy += rng.uniform(-slack, slack)
    return _place_square(cx, cy, side, frame_w, frame_h)


def fixed_square_crop(kps, frame_w: int, frame_h: int, spec):
    """Deterministic re-crop for evaluation, centred on the keypoint bbox.

    spec: "full" (largest square the frame allows — what 91% of device arc crops were on
    2026-10-24), ("pad", p) for side = bbox long side * p, or ("aligned", p) for the same
    square that the caller also rotates forearm-up (see forearm_up_rotation_deg).
    Returns (x, y, side) or None.
    """
    box = _keypoint_bbox(kps, frame_w, frame_h)
    if box is None:
        return None
    cx, cy, long_side = box
    if spec == "full":
        side = float(min(frame_w, frame_h))
    elif isinstance(spec, (tuple, list)) and len(spec) == 2 and spec[0] in ("pad", "aligned"):
        side = long_side * float(spec[1])
    else:
        raise ValueError(f"unknown crop spec {spec!r}; use 'full', ('pad', p) or ('aligned', p)")
    return _place_square(cx, cy, side, frame_w, frame_h)


def forearm_up_rotation_deg(kps, tip_index: int = 0, hinge_index: int = 2):
    """Counter-clockwise image rotation (PIL convention) that makes hinge->tip point up.

    This is BlazePose's crop alignment (its ROI is rotated so the body points up), with our
    two rigid keypoints as the alignment pair. kps: (x, y, visible), y down. None when the
    pair is degenerate.
    """
    if len(kps) <= max(tip_index, hinge_index):
        return None
    dx = kps[tip_index][0] - kps[hinge_index][0]
    dy = kps[tip_index][1] - kps[hinge_index][1]
    if dx * dx + dy * dy < 4.0:
        return None
    screen_angle = math.degrees(math.atan2(-dy, dx))       # CCW from +x, y up
    return (90.0 - screen_angle + 180.0) % 360.0 - 180.0


def rotated_square_crop(frame: Image.Image, x: int, y: int, side: int, angle_deg: float):
    """The square (x, y, side) of a full frame, rotated by angle_deg counter-clockwise about
    its own centre. Pixels come from the surrounding frame, so the corners are real image
    content wherever the frame has it and reflect-padded only past the frame edge."""
    if abs(angle_deg) < 1e-3:
        return frame.crop((x, y, x + side, y + side))
    w, h = frame.size
    half = int(math.ceil(side * math.sqrt(2.0) / 2.0)) + 2
    cx, cy = x + side / 2.0, y + side / 2.0
    x0, y0 = int(math.floor(cx - half)), int(math.floor(cy - half))
    x1, y1 = x0 + 2 * half, y0 + 2 * half
    pad = max(0, -x0, -y0, x1 - w, y1 - h)
    if pad:
        pad = min(pad, min(w, h) - 1)
        arr = np.pad(np.asarray(frame), ((pad, pad), (pad, pad), (0, 0)), mode="reflect")
        src = Image.fromarray(arr)
        ox, oy = pad, pad
    else:
        src, ox, oy = frame, 0, 0
    # After padding the region may still poke out when the frame is smaller than it; PIL
    # then fills black, which only touches the far corners of a near-full-frame crop.
    region = src.crop((x0 + ox, y0 + oy, x1 + ox, y1 + oy))
    region = region.rotate(angle_deg, resample=Image.BILINEAR,
                           center=(cx - x0, cy - y0))
    left, top = cx - x0 - side / 2.0, cy - y0 - side / 2.0
    return region.crop((int(round(left)), int(round(top)),
                        int(round(left)) + side, int(round(top)) + side))


def rotate_points(points, cx: float, cy: float, angle_deg: float):
    """(x, y, visible) points rotated counter-clockwise on screen about (cx, cy); the same
    transform PIL's Image.rotate applies to the pixels."""
    a = math.radians(angle_deg)
    c, s = math.cos(a), math.sin(a)
    out = []
    for px, py, vis in points:
        dx, dy = px - cx, py - cy
        out.append((cx + dx * c + dy * s, cy - dx * s + dy * c, vis))
    return out


def arm_motion_blur(img: Image.Image, mask: Image.Image, hinge_xy, tip_xy, sweep_deg: float,
                    samples: int = 7) -> Image.Image:
    """Blur only the forearm, as a sweep of sweep_deg about the hinge.

    The synthetic mask covers the whole arm; the forearm is taken as the masked pixels
    on the tip side of the hinge. The labels stay at mid-exposure (the 0-deg sample).
    Background revealed by the moving forearm is filled from a normalised blur of the
    unmasked image — only the streak edges see it, and only faintly.
    """
    a = np.asarray(img).astype(np.float32) / 255.0
    msk = np.asarray(mask)
    msk = (msk[..., 0] if msk.ndim == 3 else msk).astype(np.float32) / 255.0
    h, w = msk.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32) + 0.5
    hx, hy = hinge_xy
    ax, ay = tip_xy[0] - hx, tip_xy[1] - hy
    fore = msk * (((xx - hx) * ax + (yy - hy) * ay) > 0).astype(np.float32)
    if fore.sum() < 20:
        return img

    # Background estimate under the forearm: normalised convolution of the rest.
    keep = torch.from_numpy(1.0 - fore)[None, None]
    src = torch.from_numpy(a).permute(2, 0, 1)[None] * keep
    k = 15
    num = F.avg_pool2d(F.pad(src, (k, k, k, k), mode="reflect"), 2 * k + 1, stride=1)
    den = F.avg_pool2d(F.pad(keep, (k, k, k, k), mode="reflect"), 2 * k + 1, stride=1)
    bg = (num / den.clamp(min=1e-3))[0].permute(1, 2, 0).numpy()
    bg = np.where(fore[..., None] > 0.5, bg, a)

    fg_rgb = Image.fromarray((a * fore[..., None] * 255).astype(np.uint8))
    fg_m = Image.fromarray((fore * 255).astype(np.uint8))
    acc = np.zeros_like(a)
    acc_m = np.zeros_like(fore)
    for d in np.linspace(-0.5, 0.5, samples) * sweep_deg:
        r = fg_rgb.rotate(float(d), resample=Image.BILINEAR, center=(hx, hy))
        rm = fg_m.rotate(float(d), resample=Image.BILINEAR, center=(hx, hy))
        acc += np.asarray(r).astype(np.float32) / 255.0
        acc_m += np.asarray(rm).astype(np.float32) / 255.0
    acc /= samples
    acc_m /= samples
    out = acc + bg * (1.0 - acc_m[..., None])
    return Image.fromarray((out.clip(0, 1) * 255 + 0.5).astype(np.uint8))


# ------------------------------------------------------------------------ photometric

def _linear_kernel(length: float, angle_deg: float) -> torch.Tensor:
    size = int(math.ceil(length)) | 1
    k = torch.zeros(size, size)
    c = (size - 1) / 2.0
    a = math.radians(angle_deg)
    for t in np.linspace(-length / 2.0, length / 2.0, max(2 * size, 3)):
        x, y = c + t * math.cos(a), c + t * math.sin(a)
        x0, y0 = int(math.floor(x)), int(math.floor(y))
        fx, fy = x - x0, y - y0
        for dx, dy, wgt in ((0, 0, (1 - fx) * (1 - fy)), (1, 0, fx * (1 - fy)),
                            (0, 1, (1 - fx) * fy), (1, 1, fx * fy)):
            if 0 <= x0 + dx < size and 0 <= y0 + dy < size:
                k[y0 + dy, x0 + dx] += wgt
    return k / k.sum()


def _gaussian_kernel(sigma: float) -> torch.Tensor:
    r = max(1, int(math.ceil(3 * sigma)))
    x = torch.arange(-r, r + 1, dtype=torch.float32)
    g = torch.exp(-x * x / (2 * sigma * sigma))
    g = g / g.sum()
    return g[:, None] * g[None, :]


def _convolve(t: torch.Tensor, kernel: torch.Tensor) -> torch.Tensor:
    """t (3,H,W), reflect-padded depthwise convolution."""
    kh, kw = kernel.shape
    x = F.pad(t[None], (kw // 2, kw // 2, kh // 2, kh // 2), mode="reflect")
    w = kernel[None, None].repeat(3, 1, 1, 1).to(t.dtype)
    return F.conv2d(x, w, groups=3)[0]


def photometric(t: torch.Tensor, cfg: AugmentConfig, strength: float = 1.0) -> torch.Tensor:
    """t: (3, H, W) float RGB in [0, 1], sRGB-encoded as stored. Returns the same."""
    if strength <= 0:
        return t
    s = strength

    def p(prob):
        return random.random() < prob * min(1.0, s * 1.5)

    # --- optics / motion ---
    if p(cfg.p_camera_blur):
        lo, hi = cfg.camera_blur_px
        length = random.uniform(lo, lo + (hi - lo) * s)
        if length >= 1.5:
            t = _convolve(t, _linear_kernel(length, random.uniform(0, 180)))
    if p(cfg.p_defocus):
        lo, hi = cfg.defocus_sigma
        t = _convolve(t, _gaussian_kernel(random.uniform(lo, lo + (hi - lo) * s)))

    # --- exposure, then sensor noise on the (roughly) linear signal ---
    lin = t.clamp(0, 1) ** 2.2
    if p(cfg.p_exposure):
        lin = lin * _log_uniform(*_lerp_range(cfg.exposure, s, 1.0))
    if p(cfg.p_noise):
        r_lo, r_hi = _lerp_range(cfg.read_noise, s, 0.0)
        k_lo, k_hi = _lerp_range(cfg.shot_noise, s, 0.0)
        read = random.uniform(r_lo, r_hi)
        shot = random.uniform(k_lo, k_hi)
        sigma = torch.sqrt(read * read + shot * lin.clamp(min=0))
        _, h, w = t.shape
        if random.random() < cfg.p_noise_lowfreq:
            f = random.choice((2, 4))
            n = torch.randn(3, h // f, w // f)
            n = F.interpolate(n[None], size=(h, w), mode="bilinear", align_corners=False)[0] * f ** 0.5
        else:
            n = torch.randn(3, h, w)
        chroma = random.uniform(0.2, 1.0)        # share of noise that is per-channel
        n = n * chroma + n.mean(0, keepdim=True) * (1 - chroma)
        lin = lin + sigma * n
    lin = lin.clamp(0, 1)

    # --- ISP: white balance + tint, then tone ---
    if p(cfg.p_white_balance):
        temp = random.uniform(-1, 1) * cfg.temperature * s
        gains = torch.tensor([1 + temp, 1 + random.uniform(-cfg.tint, cfg.tint) * s, 1 - temp])
        gains = gains * (1 + (torch.rand(3) * 2 - 1) * cfg.channel_jitter * s)
        gains = gains / gains[1].clamp(min=1e-3) * random.uniform(0.95, 1.05)
        lin = (lin * gains[:, None, None]).clamp(0, 1)
    t = lin ** (1 / 2.2)

    if p(cfg.p_contrast):
        c = random.uniform(*_lerp_range(cfg.contrast, s, 1.0))
        mean = (0.299 * t[0] + 0.587 * t[1] + 0.114 * t[2]).mean()
        t = ((t - mean) * c + mean).clamp(0, 1)
    if p(cfg.p_gamma):
        g = _log_uniform(*_lerp_range(cfg.gamma, s, 1.0))
        t = t.clamp(min=0) ** g
    if p(cfg.p_saturation):
        sat = random.uniform(*_lerp_range(cfg.saturation, s, 1.0))
        gray = (0.299 * t[0] + 0.587 * t[1] + 0.114 * t[2])[None]
        t = (gray + (t - gray) * sat).clamp(0, 1)
    if random.random() < cfg.p_quantize:
        t = torch.round(t * 255.0) / 255.0
    return t.clamp(0, 1)
