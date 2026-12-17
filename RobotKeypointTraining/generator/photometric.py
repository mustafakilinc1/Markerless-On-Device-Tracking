"""Photometric post-process on the 192x192 bytes (ApplyPhotometricFast, noise/colour-shift off).

Reproduced in float32 in Unity's operation order, including the truncating byte casts:
tone LUT -> saturation -> (int)(c*255); separable 3-tap blur (horizontal float, vertical
truncated); then the zero-noise requantise LUT `(int)(clamp01(v/255f)*255f)`.
"""

from __future__ import annotations

import math

import numpy as np

from .config import PhotometricCfg

f32 = np.float32


def needs_tone(gamma, brightness, contrast, tint_r, tint_b, saturation) -> bool:
    return any(abs(v - 1.0) > 0.001 for v in (gamma, brightness, contrast, tint_r, tint_b, saturation))


def tone(img: np.ndarray, gamma, brightness, contrast, tint_r, tint_b, saturation) -> np.ndarray:
    v = np.arange(256, dtype=f32) / f32(255.0)
    x = np.power(np.clip(v, 0, 1).astype(np.float64), 1.0 / float(f32(gamma))).astype(f32)
    base = (x - f32(0.5)) * f32(contrast) + f32(0.5)
    lut_r = np.clip(base * f32(brightness) * f32(tint_r), 0, 1).astype(f32)
    lut_g = np.clip(base * f32(brightness), 0, 1).astype(f32)
    lut_b = np.clip(base * f32(brightness) * f32(tint_b), 0, 1).astype(f32)
    r = lut_r[img[..., 0]]
    g = lut_g[img[..., 1]]
    b = lut_b[img[..., 2]]
    luma = f32(0.2126) * r + f32(0.7152) * g + f32(0.0722) * b
    s = f32(saturation)
    out = np.empty_like(img)
    for c, ch in enumerate((r, g, b)):
        val = np.clip(luma + (ch - luma) * s, 0, 1).astype(f32)
        out[..., c] = np.clip((val * f32(255.0)).astype(np.int32), 0, 255).astype(np.uint8)
    return out


def blur_kernel(sigma: float):
    s = f32(sigma)
    radius = min(max(int(round(float(s * f32(2.0)))), 1), 5)
    den = f32(2.0) * s * s
    k = [f32(math.exp(float(f32(-(i * i)) / den))) for i in range(-radius, radius + 1)]
    total = f32(0.0)
    for v in k:                                        # sequential float32 sum, as the C# loop
        total = f32(total + v)
    return radius, np.array([f32(v / total) for v in k], dtype=f32)


def blur(img: np.ndarray, sigma: float) -> np.ndarray:
    radius, k = blur_kernel(sigma)
    h, w = img.shape[:2]
    src = img[..., :3].astype(f32)
    xs = np.clip(np.arange(w)[:, None] + np.arange(-radius, radius + 1)[None, :], 0, w - 1)
    tmp = np.zeros((h, w, 3), dtype=f32)
    for j in range(2 * radius + 1):                    # sequential float32 accumulation
        tmp = (tmp + src[:, xs[:, j], :] * k[j]).astype(f32)
    ys = np.clip(np.arange(h)[:, None] + np.arange(-radius, radius + 1)[None, :], 0, h - 1)
    acc = np.zeros((h, w, 3), dtype=f32)
    for j in range(2 * radius + 1):
        acc = (acc + tmp[ys[:, j], :, :] * k[j]).astype(f32)
    out = img.copy()
    out[..., :3] = np.clip(acc.astype(np.int32), 0, 255).astype(np.uint8)
    return out


_REQUANT = np.clip((np.clip(np.arange(256, dtype=f32) / f32(255.0), 0, 1) * f32(255.0)).astype(np.int32),
                   0, 255).astype(np.uint8)


def apply(img: np.ndarray, params: dict, cfg: PhotometricCfg) -> np.ndarray:
    """img: [H, W, 3] uint8 (top-down; the operations are orientation-agnostic)."""
    if needs_tone(params["gamma"], params["brightness"], params["contrast"],
                  params["tint_r"], params["tint_b"], cfg.saturation):
        img = tone(img, params["gamma"], params["brightness"], params["contrast"],
                   params["tint_r"], params["tint_b"], cfg.saturation)
    if cfg.blur_sigma > 0.01:
        img = blur(img, cfg.blur_sigma)
    return _REQUANT[img]


def session_params(rng: np.random.Generator, cfg: PhotometricCfg) -> dict:
    """EnsurePhotometricSession draws (per-frame jitters are 0 in the scene)."""
    return {
        "gamma": max(0.05, float(f32(rng.uniform(*cfg.gamma_range)))),
        "brightness": max(0.0, float(f32(rng.uniform(*cfg.brightness_range)))),
        "contrast": max(0.0, float(f32(rng.uniform(*cfg.contrast_range)))),
        "tint_r": float(f32(rng.uniform(*cfg.tint_r_range))),
        "tint_b": float(f32(rng.uniform(*cfg.tint_b_range))),
    }
