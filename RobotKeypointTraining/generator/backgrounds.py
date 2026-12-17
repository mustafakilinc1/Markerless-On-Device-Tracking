"""Background bank: LoadBackgroundImages + CenterSquareResize (CPU, bytes), as the generator.

Each image is centre-cropped to min(w, h) and bilinearly resized to a renderWidth x renderWidth
square with Unity's exact sampling: sy = (dy + 0.5) * crop / target - 0.5, iy = clamp((int)sy,
0, crop - 2), unclamped fraction (so the outermost rows/cols extrapolate slightly), and a
truncating `(byte)` cast (.NET x64: truncate to int32, keep the low 8 bits). The square is
later squashed onto the 4:3 frame by the composite (bgUV = srcUV).
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

EXTS = (".png", ".jpg", ".jpeg")


def center_square_resize(img: np.ndarray, target: int) -> np.ndarray:
    """img: [H, W, 3] uint8 top-down. The operation is symmetric under a vertical flip, so the
    top-down array gives the same result as Unity's bottom-up one."""
    h, w = img.shape[:2]
    crop = min(w, h)
    cx, cy = (w - crop) // 2, (h - crop) // 2
    sq = img[cy:cy + crop, cx:cx + crop].astype(np.float32)
    d = np.arange(target, dtype=np.float32)
    s = (d + np.float32(0.5)) * np.float32(crop) / np.float32(target) - np.float32(0.5)
    i = np.clip(np.trunc(s).astype(np.int64), 0, crop - 2)
    f = (s - i).astype(np.float32)
    fy, fx = f[:, None, None], f[None, :, None]
    c00 = sq[i[:, None], i[None, :]]
    c10 = sq[i[:, None], i[None, :] + 1]
    c01 = sq[i[:, None] + 1, i[None, :]]
    c11 = sq[i[:, None] + 1, i[None, :] + 1]
    v = (1 - fx) * (1 - fy) * c00 + fx * (1 - fy) * c10 + (1 - fx) * fy * c01 + fx * fy * c11
    return (np.trunc(v).astype(np.int64) & 0xFF).astype(np.uint8)


def list_backgrounds(folder: Path) -> list[Path]:
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in EXTS)


def load_bank(folder: Path, target: int, max_images: int = 100) -> tuple[list[str], np.ndarray]:
    files = list_backgrounds(folder)[:max_images]
    if not files:
        raise FileNotFoundError(f"no backgrounds in {folder}")
    out = np.empty((len(files), target, target, 3), np.uint8)
    for n, p in enumerate(files):
        bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if bgr is None:
            raise IOError(f"cannot read {p}")
        out[n] = center_square_resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), target)
    return [p.name for p in files], out
