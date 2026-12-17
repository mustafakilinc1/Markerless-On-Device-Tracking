"""Pixel parity against Unity-generated frames (oracle only).

Re-renders hand-free frames of a Unity dataset from each label's own camera pose, hinge,
intrinsics, crop_rect, background file and applied photometric parameters, then compares the
192x192 image and mask with Unity's. Also scores the textbook alternative composite
(sRGB-space `C + (1-A) bg`) so the colour-path question is settled by data.

    python -m generator.tests.check_unity_render [--n 80] [--save DIR]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from generator import photometric
from generator.backgrounds import center_square_resize
from generator.camera import CameraPose, Intrinsics
from generator.config import REPO_ROOT, load_config
from generator.crop import bilinear, crop_sample_grid
from generator.frame import alpha_validate, project_keypoints
from generator.render import (SplatRenderer, composite_camera_target, crop_composite, linear_to_srgb,
                              quantize_rt, to_unorm8)
from generator.scene import ArmScene
from generator.splat_asset import load_npz

ROOT = REPO_ROOT / "v007_sample1000" / "v007_sample1000"


def read_rgb(p: Path) -> np.ndarray:
    return cv2.cvtColor(cv2.imread(str(p), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--n", type=int, default=80)
    ap.add_argument("--save", type=Path, default=None)
    a = ap.parse_args()
    cfg = load_config()
    dev = torch.device("cuda")
    scene = ArmScene(cfg.arm)
    rend = SplatRenderer(load_npz(cfg.splat_asset), cfg.render, dev)
    bg_dir = REPO_ROOT / cfg.background.folder
    bg_cache = {}
    labels = sorted((a.root / "labels").glob("*.json"))
    rows, alpha_flag_mismatch, kp_checked = [], 0, 0
    if a.save:
        a.save.mkdir(parents=True, exist_ok=True)
    for p in labels:
        lab = json.loads(p.read_text())
        if lab["synthetic_augmentation"].get("hands"):
            continue
        i = lab["intrinsics"]
        k = Intrinsics(i["fx"], i["fy"], i["cx"], i["cy"], i["width"], i["height"])
        cp, cr = lab["camera_position"], lab["camera_rotation"]
        pose = CameraPose(np.array([cp["x"], cp["y"], cp["z"]]), np.array([cr["x"], cr["y"], cr["z"], cr["w"]]))
        rendered = scene.clamp_angle(lab["hinge_angle_degrees"])
        C, A, wd = rend.render(scene.part_object_to_world(rendered), pose, k)
        rgb_lin, alpha = composite_camera_target(C, A, wd, None)
        rt_rgb8, rt_a8 = quantize_rt(rgb_lin, alpha)

        # alpha-test agreement with Unity's visible flags (render-res, before crop)
        kps = project_keypoints(scene, pose, k, rendered)
        alpha_validate(kps, rt_a8.cpu().numpy(), cfg.visibility.splat_alpha_threshold)
        for o, t in zip(kps, lab["keypoints_full"]):
            kp_checked += 1
            alpha_flag_mismatch += int(o["visible"] != t["visible"])

        bgf = lab["background_file"]
        if bgf not in bg_cache:
            bg_cache[bgf] = torch.as_tensor(center_square_resize(read_rgb(bg_dir / bgf), cfg.render.width), device=dev)
        cr_td = lab["crop_rect"]
        rect_bu = (cr_td["x"], k.height - cr_td["y"] - cr_td["height"], cr_td["width"], cr_td["height"])
        img_t, mask_t = crop_composite(rt_rgb8, rt_a8, bg_cache[bgf], rect_bu, 192)
        aug = lab["synthetic_augmentation"]
        params = {"gamma": aug["applied_gamma"], "brightness": aug["applied_brightness"],
                  "contrast": aug["applied_contrast"], "tint_r": aug["applied_tint_r"], "tint_b": aug["applied_tint_b"]}
        ours = photometric.apply(img_t.cpu().numpy(), params, cfg.photometric)
        ours_mask = mask_t.cpu().numpy()

        # textbook alternative: sRGB-space C + (1 - A) * bg, mask = A
        X, Y = crop_sample_grid(rect_bu, k.width, k.height, 192, dev)
        s_c = bilinear(torch.cat([C.double().clamp(0, 1), A.double()[..., None]], -1), X, Y)
        S = bg_cache[bgf].shape[0]
        bg_s = bilinear(bg_cache[bgf].double() / 255.0, X * (S / k.width), Y * (S / k.height))
        alt = to_unorm8(s_c[..., :3] + bg_s * (1 - s_c[..., 3:4])).cpu().numpy()
        alt = photometric.apply(alt, params, cfg.photometric)
        alt_mask = to_unorm8(s_c[..., 3]).cpu().numpy()

        unity = read_rgb(a.root / "images" / p.name.replace(".json", ".png"))
        unity_mask = cv2.imread(str(a.root / "masks" / p.name.replace(".json", ".png")), cv2.IMREAD_GRAYSCALE)
        m = unity_mask > 0
        d = np.abs(ours.astype(int) - unity.astype(int))
        d_alt = np.abs(alt.astype(int) - unity.astype(int))
        rows.append({
            "stem": p.stem,
            "img_mae": d.mean(), "img_mae_arm": d[m].mean() if m.any() else 0.0,
            "img_mae_bg": d[~m].mean() if (~m).any() else 0.0, "img_p99": np.percentile(d, 99),
            "alt_mae_arm": d_alt[m].mean() if m.any() else 0.0,
            "mask_mae": np.abs(ours_mask.astype(int) - unity_mask.astype(int)).mean(),
            "alt_mask_mae": np.abs(alt_mask.astype(int) - unity_mask.astype(int)).mean(),
            "u255_ours_lt245": float(((unity_mask == 255) & (ours_mask < 245)).sum() / max((unity_mask == 255).sum(), 1)),
            "o255_unity_lt245": float(((ours_mask == 255) & (unity_mask < 245)).sum() / max((ours_mask == 255).sum(), 1)),
            "mask_signed_mean": float((ours_mask.astype(int) - unity_mask.astype(int))[unity_mask > 128].mean()) if (unity_mask > 128).any() else 0.0,
            "mask_iou": ((ours_mask > 12) & (unity_mask > 12)).sum() / max(((ours_mask > 12) | (unity_mask > 12)).sum(), 1),
        })
        if a.save and len(rows) <= 12:
            vis = np.concatenate([unity, ours, np.clip(d * 8, 0, 255).astype(np.uint8),
                                  np.dstack([unity_mask] * 3), np.dstack([ours_mask] * 3)], 1)
            cv2.imwrite(str(a.save / f"{p.stem}.png"), cv2.cvtColor(vis, cv2.COLOR_RGB2BGR))
        if len(rows) >= a.n:
            break
    keys = [k for k in rows[0] if k != "stem"]
    summary = {k: float(np.mean([r[k] for r in rows])) for k in keys}
    summary["frames"] = len(rows)
    summary["alpha_visibility_flag_mismatch"] = f"{alpha_flag_mismatch}/{kp_checked}"
    worst = sorted(rows, key=lambda r: -r["img_mae_arm"])[:5]
    print(json.dumps(summary, indent=2))
    print("worst arm MAE:", [(r["stem"], round(r["img_mae_arm"], 2)) for r in worst])


if __name__ == "__main__":
    main()
