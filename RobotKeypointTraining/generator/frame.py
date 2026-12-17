"""One frame of the generator: randomise -> render -> validate -> crop -> composite -> label.

Mirrors SyntheticKeypointDataGenerator.GenerationLoop for the random-prior branch. The pieces
are separate functions so tests can drive them with poses/crops taken from Unity labels.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch

from . import photometric, unity_math as um
from .camera import CameraPose, Intrinsics, sample_random_prior, world_to_screen
from .config import GeneratorConfig
from .crop import arc_crop, jitter_crop, to_top_down
from .environment import Environment
from .hands import HandOccluders, render_hands
from .labels import build_label
from .render import SplatRenderer, camera_rt_bytes, crop_composite
from .scene import ArmScene

KP_ORDER = ("forearm_tip", "forearm_mid", "elbow_hinge")


def project_keypoints(scene: ArmScene, pose: CameraPose, k: Intrinsics, rendered_angle: float,
                      mid_forward_dot: float = 0.05) -> list[dict]:
    """ProjectKeypoints: render-resolution labels, (x, y) BOTTOM-UP, unclamped, before the
    alpha test. Self-occlusion is off in the scene (baseRenderer is null)."""
    kw = scene.keypoints_world(rendered_angle)
    w, h = k.width, k.height
    out = []
    for name in ("forearm_tip", "elbow_hinge"):
        sx, sy, sz = world_to_screen(pose, k, kw[name])
        inb = 0 <= sx <= w and 0 <= sy <= h and sz > 0
        out.append({"name": name, "x": float(sx), "y": float(sy), "visible": inb,
                    "confidence": 1.0 if inb else 0.0, "hand_occluded": False})
    mid = {"name": "forearm_mid", "x": 0.0, "y": 0.0, "visible": False, "confidence": 0.0, "hand_occluded": False}
    fwd = pose.matrix[:, 2]
    to_mid = um.normalized(kw["forearm_mid"] - pose.position)
    if float(np.dot(fwd, to_mid)) > mid_forward_dot:
        sx, sy, sz = world_to_screen(pose, k, kw["forearm_mid"])
        mid["x"], mid["y"] = float(sx), float(sy)
        if 0 <= sx <= w and 0 <= sy <= h and sz > 0:
            mid["visible"], mid["confidence"] = True, 1.0
    out.append(mid)
    return sorted(out, key=lambda d: KP_ORDER.index(d["name"]))


def alpha_validate(labels: list[dict], rt_alpha8: np.ndarray, threshold: float) -> int:
    """ValidateKeypointAlpha: max alpha of the 5x5 block around each visible keypoint.
    rt_alpha8 is TOP-DOWN [H, W]; keypoint y is bottom-up."""
    h, w = rt_alpha8.shape
    alive = 0
    for kp in labels:
        if not kp["visible"]:
            continue
        px = min(max(int(np.floor(kp["x"])), 0), w - 1)
        py = min(max(int(np.floor(kp["y"])), 0), h - 1)
        x0 = min(max(px - 2, 0), max(0, w - 5))
        y0 = min(max(py - 2, 0), max(0, h - 5))
        rows_td = slice(h - (y0 + 5), h - y0)                  # bottom-up rows y0..y0+4
        if rt_alpha8[rows_td, x0:x0 + 5].max() / 255.0 >= threshold:
            alive += 1
        else:
            kp["visible"], kp["confidence"] = False, 0.0
    return alive


def crop_keypoints(labels: list[dict], rect_bu, out: int) -> list[dict]:
    x0, y0, side, _ = rect_bu
    s = np.float32(out) / np.float32(side)
    res = []
    for kp in labels:
        cx = kp["x"] - x0
        cy = kp["y"] - y0
        res.append({**kp, "x": float(np.float32(cx) * s), "y": float(out - np.float32(cy) * s),
                    "visible": kp["visible"] and cx >= 0 and cy >= 0 and cx < side and cy < side})
    return res


def full_keypoints(labels: list[dict], h: int) -> list[dict]:
    return [{**kp, "y": h - kp["y"]} for kp in labels]


def _load_view_features_module():
    """The training repo's scripts/view_features.py itself (the view vector must be identical)."""
    import importlib.util
    from .config import REPO_ROOT
    spec = importlib.util.spec_from_file_location("rkt_view_features", REPO_ROOT / "scripts" / "view_features.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_VF = _load_view_features_module()


def view_features(c2w_rm, k: Intrinsics, crop_td, base_rot):
    vf = _VF
    return vf.compute(c2w_rm, k.fx, k.fy, k.cx, k.cy, k.height, crop_td[0], crop_td[1],
                      crop_td[2], crop_td[3], tuple(base_rot))


@dataclass
class FrameResult:
    frame_index: int
    image: np.ndarray            # [S, S, 3] uint8
    mask: np.ndarray             # [S, S] uint8
    label: dict
    stats: dict = field(default_factory=dict)


class FrameGenerator:
    def __init__(self, cfg: GeneratorConfig, splats: dict, bg_names: list[str], bg_bank: np.ndarray | None,
                 device="cuda"):
        self.cfg = cfg
        self.device = torch.device(device)
        self.scene = ArmScene(cfg.arm)
        self.k = Intrinsics.from_render(cfg.render)
        self.renderer = SplatRenderer(splats, cfg.render, device)
        self.hands = HandOccluders(cfg.hands, cfg.hand_asset) if cfg.hands.enabled else None
        self.env = Environment(cfg.hands.environment_sh or None, cfg.hands.environment_scale,
                               cfg.hands.environment_saturation)
        self.bg_names = bg_names
        self.bg_bank = torch.as_tensor(bg_bank, device=self.device) if bg_bank is not None else None
        self._session = (None, None)

    # -- randomness: one independent stream per frame (parallel/sharding safe) --
    def _rng(self, frame_index: int, stream: int) -> np.random.Generator:
        return np.random.default_rng([self.cfg.seed, frame_index, stream])

    def session_params(self, frame_index: int) -> dict:
        idx = frame_index // max(1, self.cfg.photometric.session_frames)
        if self._session[0] != idx:
            rng = np.random.default_rng([self.cfg.seed, idx, 99])
            self._session = (idx, photometric.session_params(rng, self.cfg.photometric))
        return self._session[1]

    def render_rt(self, pose: CameraPose, rendered_angle: float, k: Intrinsics, hand_frame=None):
        o2w = self.scene.part_object_to_world(rendered_angle)
        C, A, wd = self.renderer.render(o2w, pose, k)
        hs = render_hands(hand_frame, pose, k, k.width, k.height, self.cfg.render.near, self.device,
                          self.env) if hand_frame is not None else None
        return camera_rt_bytes(C, A, wd, hs)

    def generate(self, frame_index: int) -> tuple[FrameResult | None, dict]:
        cfg = self.cfg
        rng = self._rng(frame_index, 0)
        hand_rng = self._rng(frame_index, 1)
        k = self.k
        stats = {"drop": None}

        hinge = float(rng.uniform(*cfg.camera.hinge_range))
        rendered = self.scene.clamp_angle(hinge)
        target = self.scene.arm_target_world(hinge)
        pose, pinfo = sample_random_prior(rng, cfg.camera, cfg.render, target)
        stats.update(pinfo)

        hand_frame = None
        if self.hands is not None:
            elbow_w, tip_w = self.scene.elbow_tip_world(hinge)
            hand_frame = self.hands.randomize(hand_rng, elbow_w, tip_w, pose.position)

        rt_rgb8, rt_a8 = self.render_rt(pose, rendered, k, hand_frame)

        labels = project_keypoints(self.scene, pose, k, rendered, cfg.visibility.mid_forward_dot)
        if hand_frame is not None:
            e_w, t_w = self.scene.elbow_tip_world(hinge)
            pts = {"forearm_tip": t_w, "forearm_mid": 0.5 * (e_w + t_w), "elbow_hinge": e_w}
            for kp in labels:
                kp["hand_occluded"] = HandOccluders.occludes(hand_frame, pose.position, pts[kp["name"]])

        rt_a_np = rt_a8.cpu().numpy()
        if cfg.visibility.splat_alpha_validation:
            alive = alpha_validate(labels, rt_a_np, cfg.visibility.splat_alpha_threshold)
        else:
            alive = sum(kp["visible"] for kp in labels)
        if alive == 0:
            stats["drop"] = "alpha"
            return None, stats

        sweep = self.scene.arc_points_world(cfg.camera.hinge_range, cfg.crop.arc_samples)
        sp = world_to_screen(pose, k, np.stack(sweep))
        rect, fallback = arc_crop(sp, k.width, k.height, cfg.crop.padding, cfg.crop.output_size,
                                  cfg.crop.min_side_factor, cfg.crop.centered_fraction) if cfg.crop.arm_relative \
            else (None, True)
        if rect is None:
            from .crop import centered_crop
            rect = centered_crop(k.width, k.height, cfg.crop.centered_fraction, cfg.crop.output_size)

        bg_name, bg = "", None
        if self.bg_bank is not None and rng.random() < cfg.background.probability:
            bi = int(rng.integers(len(self.bg_names)))
            bg_name, bg = self.bg_names[bi], self.bg_bank[bi]
        if bg is None:   # HSL solid colour fallback (only when backgrounds are off)
            import colorsys
            h, s, l = rng.random(), rng.uniform(0.05, 0.4), rng.uniform(0.1, 0.5)
            rgb = np.array(colorsys.hls_to_rgb(h, l, s))
            bg = torch.as_tensor(np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4))

        rect = jitter_crop(rect, k.width, k.height, cfg.crop.jitter_fraction, rng)
        img_t, mask_t = crop_composite(rt_rgb8, rt_a8, bg, rect, cfg.crop.output_size)

        crop_labels = crop_keypoints(labels, rect, cfg.crop.output_size)
        if not any(kp["visible"] for kp in crop_labels):
            stats["drop"] = "crop"
            return None, stats

        params = self.session_params(frame_index)
        img = photometric.apply(img_t.cpu().numpy(), params, cfg.photometric)
        mask = mask_t.cpu().numpy()

        crop_td = to_top_down(rect, k.height)
        c2w = pose.c2w()
        c2w_rm = c2w.reshape(-1).tolist()
        vfeat = view_features(c2w_rm, k, crop_td, self.scene.base_rot)
        name = f"{frame_index:05d}.png"
        label = build_label(
            frame_index=frame_index,
            hinge_angle=rendered if cfg.label.hinge_label_clamped else hinge,
            cam_pos=pose.position, cam_rot=pose.rotation, keypoints=crop_labels,
            image_size=cfg.crop.output_size, image_file=name,
            mask_file=name if cfg.output.export_mask else "", background_file=bg_name,
            session_id=f"random:{frame_index}", photometric=params,
            hands_summary=hand_frame.summary if hand_frame is not None else "",
            intrinsics=k, c2w_row_major=c2w_rm, crop_rect_td=crop_td,
            base_pos=self.scene.base_pos, base_rot=self.scene.base_rot,
            base_scale=(cfg.arm.base_scale,) * 3, view_features=vfeat,
            keypoints_full=full_keypoints(labels, k.height),
        )
        stats.update({"hinge": hinge, "crop_side": rect[2], "fallback": fallback,
                      "visible": sum(kp["visible"] for kp in crop_labels),
                      "hands": 0 if hand_frame is None else len(hand_frame.hands)})
        return FrameResult(frame_index, img, mask, label, stats), stats
