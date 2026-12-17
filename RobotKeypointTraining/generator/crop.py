"""Arm-relative arc crop, crop jitter and the 192x192 resample.

All crop rectangles here are in Unity's BOTTOM-UP render-pixel convention (as
`ComputeArmRelativeCrop` / `ApplyCropJitter` compute them); `to_top_down` converts for labels.
"""

from __future__ import annotations

import numpy as np
import torch

from .unity_math import round_to_int


def centered_crop(w: int, h: int, fraction: float, out_size: int):
    size = max(round_to_int(min(w, h) * fraction), out_size * 2)
    x = min(max((w - size) // 2, 0), w - size)
    y = min(max((h - size) // 2, 0), h - size)
    return (x, y, size, size)


def arc_crop(screen_pts: np.ndarray, w: int, h: int, padding: float, out_size: int,
             min_side_factor: float, centered_fraction: float):
    """ComputeArmRelativeCrop. screen_pts: [N, 3] (x, y_bu, z) of the arc sweep points.
    Returns (rect, fallback)."""
    pts = screen_pts[screen_pts[:, 2] > 0]
    if len(pts) < 2:
        return centered_crop(w, h, centered_fraction, out_size), True
    min_x, max_x = float(pts[:, 0].min()), float(pts[:, 0].max())
    min_y, max_y = float(pts[:, 1].min()), float(pts[:, 1].max())
    vx0, vx1 = max(min_x, 0.0), min(max_x, float(w))
    vy0, vy1 = max(min_y, 0.0), min(max_y, float(h))
    if vx1 - vx0 < 48.0 or vy1 - vy0 < 48.0:
        return centered_crop(w, h, centered_fraction, out_size), True
    half_x = (vx1 - vx0) * 0.5 * padding
    half_y = (vy1 - vy0) * 0.5 * padding
    cx, cy = (vx0 + vx1) * 0.5, (vy0 + vy1) * 0.5
    side = round_to_int(max(half_x, half_y) * 2.0)
    side = max(side, round_to_int(out_size * min_side_factor * 2.0))
    side = min(side, min(w, h))
    x = min(max(round_to_int(cx) - side // 2, 0), w - side)
    y = min(max(round_to_int(cy) - side // 2, 0), h - side)
    return (x, y, side, side), False


def jitter_crop(rect, w: int, h: int, fraction: float, rng: np.random.Generator):
    """ApplyCropJitter (draw order jx, jy, js)."""
    if fraction <= 0:
        return rect
    x, y, rw, rh = rect
    jx = (rng.random() - 0.5) * 2.0 * fraction * rw
    jy = (rng.random() - 0.5) * 2.0 * fraction * rh
    js = 1.0 + (rng.random() - 0.5) * 2.0 * fraction
    side = min(max(round_to_int(rw * js), 32), min(w, h))
    nx = min(max(round_to_int(x + 0.5 * (rw - side) + jx), 0), w - side)
    ny = min(max(round_to_int(y + 0.5 * (rh - side) + jy), 0), h - side)
    return (nx, ny, side, side)


def to_top_down(rect, h: int):
    x, y, rw, rh = rect
    return (x, h - y - rh, rw, rh)


def crop_sample_grid(rect_bu, w: int, h: int, out: int, device) -> tuple[torch.Tensor, torch.Tensor]:
    """Continuous TOP-DOWN pixel-edge coordinates (X, Y) in the full frame sampled by each
    output pixel, as DataGenComposite: srcUV = cropOffset + uv * cropScale, clamped to
    [0, 0.9999] (bottom-up UV). Returns X [out, out], Y [out, out] (row 0 = top)."""
    x0, y0, side, _ = rect_bu
    i = torch.arange(out, device=device, dtype=torch.float64)
    u = (x0 + (i + 0.5) * side / out) / w
    # output row r (top-down) has bottom-up v = (out - r - 0.5) / out
    v = (y0 + (out - i - 0.5) * side / out) / h
    u = u.clamp(0.0, 0.9999)
    v = v.clamp(0.0, 0.9999)
    X = (u * w)[None, :].expand(out, out)
    Y = (h - v * h)[:, None].expand(out, out)     # top-down
    return X, Y


def bilinear(img: torch.Tensor, X: torch.Tensor, Y: torch.Tensor, wrap: bool = False) -> torch.Tensor:
    """Hardware-style bilinear tap of img [H, W, C] at continuous top-down pixel-edge coords.
    Texel centres at k + 0.5; clamp-to-edge (or repeat) addressing."""
    H, W = img.shape[:2]
    fx = X - 0.5
    fy = Y - 0.5
    x0 = torch.floor(fx)
    y0 = torch.floor(fy)
    ax = (fx - x0).to(img.dtype)[..., None]
    ay = (fy - y0).to(img.dtype)[..., None]
    x0 = x0.long()
    y0 = y0.long()
    if wrap:
        xa, xb = x0 % W, (x0 + 1) % W
        ya, yb = y0 % H, (y0 + 1) % H
    else:
        xa, xb = x0.clamp(0, W - 1), (x0 + 1).clamp(0, W - 1)
        ya, yb = y0.clamp(0, H - 1), (y0 + 1).clamp(0, H - 1)
    top = img[ya, xa] * (1 - ax) + img[ya, xb] * ax
    bot = img[yb, xa] * (1 - ax) + img[yb, xb] * ax
    return top * (1 - ay) + bot * ay
