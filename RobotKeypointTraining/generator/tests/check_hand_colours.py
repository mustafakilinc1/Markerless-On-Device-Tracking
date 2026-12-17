"""Hand colour statistics: Unity v007 frames vs this generator (oracle only).

Hand pixels are selected identically on both sides: final mask >= 250 (hands write alpha 1)
where an arm-only re-render of the same crop has mask <= 5. Unity's pixels are divided by the
frame's applied brightness; ours are rendered with brightness 1. Frames whose hands mix skin
and glove are skipped. This is the measurement the hands.environment_scale/_saturation fit uses.

    python -m generator.tests.check_hand_colours [--frames 400]
"""

from __future__ import annotations

import argparse
import json

import cv2
import numpy as np
import torch

from generator import photometric
from generator.backgrounds import load_bank
from generator.camera import CameraPose, Intrinsics, sample_random_prior, world_to_screen
from generator.config import REPO_ROOT, load_config
from generator.crop import arc_crop, jitter_crop
from generator.frame import FrameGenerator
from generator.render import crop_composite
from generator.splat_asset import load_npz

ROOT = REPO_ROOT / "v007_sample1000" / "v007_sample1000"
LUMA = np.array([0.2126, 0.7152, 0.0722])


def summarize(px):
    px = np.concatenate(px).astype(np.float64)
    lum = px @ LUMA
    return {"pixels": int(len(px)), "mean_rgb": px.mean(0).round(1).tolist(),
            "luma_p10_p50_p90": np.percentile(lum, [10, 50, 90]).round(1).tolist(),
            "b_over_r": round(float(px[:, 2].mean() / px[:, 0].mean()), 3)}


def unity_hand_pixels(gen):
    out = {"skin": [], "glove": []}
    for p in sorted((ROOT / "labels").glob("*.json")):
        lab = json.loads(p.read_text())
        hs = lab["synthetic_augmentation"]["hands"]
        kinds = {h.split(":")[2] for h in hs.split(";")} if hs else set()
        if len(kinds) != 1:
            continue
        i = lab["intrinsics"]
        k = Intrinsics(i["fx"], i["fy"], i["cx"], i["cy"], i["width"], i["height"])
        cp, cr = lab["camera_position"], lab["camera_rotation"]
        pose = CameraPose(np.array([cp["x"], cp["y"], cp["z"]]), np.array([cr["x"], cr["y"], cr["z"], cr["w"]]))
        rt8, a8 = gen.render_rt(pose, gen.scene.clamp_angle(lab["hinge_angle_degrees"]), k, None)
        c = lab["crop_rect"]
        rect = (c["x"], k.height - c["y"] - c["height"], c["width"], c["height"])
        _, arm_mask = crop_composite(rt8, a8, torch.zeros(3), rect, 192)
        um = cv2.imread(str(ROOT / "masks" / f"{p.stem}.png"), cv2.IMREAD_GRAYSCALE)
        im = cv2.cvtColor(cv2.imread(str(ROOT / "images" / f"{p.stem}.png")), cv2.COLOR_BGR2RGB)
        sel = (um >= 250) & (arm_mask.cpu().numpy() <= 5)
        out[kinds.pop()].append(im[sel] / lab["synthetic_augmentation"]["applied_brightness"])
    return out


def our_hand_pixels(gen, cfg, frames):
    out = {"skin": [], "glove": []}
    neutral = {"gamma": 1.0, "brightness": 1.0, "contrast": 1.0, "tint_r": 1.0, "tint_b": 1.0}
    cfg.hands.probability = 1.0
    for fi in range(frames):
        rng, hr = gen._rng(fi, 0), gen._rng(fi, 1)
        hinge = float(rng.uniform(*cfg.camera.hinge_range))
        rendered = gen.scene.clamp_angle(hinge)
        pose, _ = sample_random_prior(rng, cfg.camera, cfg.render, gen.scene.arm_target_world(hinge))
        e, t = gen.scene.elbow_tip_world(hinge)
        hf = gen.hands.randomize(hr, e, t, pose.position)
        if hf is None:
            continue
        kinds = {h.split(":")[2] for h in hf.summary.split(";")}
        if len(kinds) != 1:
            continue
        rt8, a8 = gen.render_rt(pose, rendered, gen.k, hf)
        art8, aa8 = gen.render_rt(pose, rendered, gen.k, None)
        sp = world_to_screen(pose, gen.k, np.stack(gen.scene.arc_points_world(cfg.camera.hinge_range, 10)))
        rect, _ = arc_crop(sp, gen.k.width, gen.k.height, cfg.crop.padding, 192, cfg.crop.min_side_factor,
                           cfg.crop.centered_fraction)
        rect = jitter_crop(rect, gen.k.width, gen.k.height, cfg.crop.jitter_fraction, rng)
        bg = gen.bg_bank[fi % len(gen.bg_names)]
        img, mask = crop_composite(rt8, a8, bg, rect, 192)
        _, amask = crop_composite(art8, aa8, bg, rect, 192)
        img = photometric.apply(img.cpu().numpy(), neutral, cfg.photometric)
        sel = (mask.cpu().numpy() >= 250) & (amask.cpu().numpy() <= 5)
        out[kinds.pop()].append(img[sel].astype(np.float64))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=400)
    a = ap.parse_args()
    cfg = load_config()
    names, bank = load_bank(REPO_ROOT / cfg.background.folder, cfg.render.width)
    gen = FrameGenerator(cfg, load_npz(cfg.splat_asset), names, bank)
    res = {"unity": {k: summarize(v) for k, v in unity_hand_pixels(gen).items()},
           "ours": {k: summarize(v) for k, v in our_hand_pixels(gen, cfg, a.frames).items()}}
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
