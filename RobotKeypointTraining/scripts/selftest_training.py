"""Self-test for the 2026-10-14 training changes. CPU only, no dataset required for the
core checks (real/synthetic dataset checks run when the folders exist).

    python scripts/selftest_training.py

1. rotation augmentation: a bright dot and its label stay together
2. view vector: in-plane image rotation == rolling the camera (explicit re-projection)
3. view vector on real labels: the crop-centre ray points at the arm
4. masked losses: a hidden keypoint contributes no coordinate gradient
5. every head: forward, ONNX export, onnxruntime parity, no export-risky ops
6. checkpoint round trips: legacy coordinate head, synth_014 (if present), arch record
7. photometric augmentation: finite, in range, identity at strength 0
8. datasets: dict samples from synthetic v005 / real v003 (if present)
9. crop-scale augmentation: random and fixed re-crops of full-frame real captures keep the
   label on the pixels, the view vector follows the crop, and the sampled crop size is
   independent of the hinge angle (needs a full-frame real set for the last check:
   datasets/real/v004 or RKT_SELFTEST_REAL_FULLFRAME)
"""

import io
import json
import math
import random
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))

import augment
import view_features as vf
import training_common as tc
from model import KeypointHeatmapNet, load_inference_weights, model_kwargs_from_state

REPO = Path(__file__).resolve().parent.parent
FAILURES = []


def check(name, cond, detail=""):
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f"  {detail}" if detail else ""))
    if not cond:
        FAILURES.append(name)


def dot_image(w, h, x, y):
    a = np.zeros((h, w, 3), np.uint8)
    a[int(y) - 1:int(y) + 2, int(x) - 1:int(x) + 2] = 255
    return Image.fromarray(a)


def centroid(img):
    a = np.asarray(img).astype(np.float64).sum(-1)
    a[a < 0.25 * a.max()] = 0
    ys, xs = np.nonzero(a)
    wgt = a[ys, xs]
    return (xs * wgt).sum() / wgt.sum() + 0.5, (ys * wgt).sum() / wgt.sum() + 0.5


def test_rotation():
    print("\n1. rotation augmentation keeps keypoints on the pixels")
    worst = 0.0
    for x, y in ((150, 60), (40, 170), (96, 96), (20, 20)):
        for ang in (-10, -4.5, 3.0, 10):
            img = dot_image(192, 192, x, y)
            r, kps, _ = augment.rotate_with_keypoints(img, [(x + 0.5, y + 0.5, True)], ang)
            cx, cy = centroid(r)
            worst = max(worst, math.hypot(cx - kps[0][0], cy - kps[0][1]))
    check("dot vs label after rotation", worst < 1.0, f"worst {worst:.2f}px (old code: ~22px)")
    corners = np.asarray(augment.rotate_with_keypoints(
        Image.new("RGB", (192, 192), (120, 130, 140)), [], 10)[0])
    check("no black corners", corners.min() > 100, f"min pixel {corners.min()}")


def _rot_x(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def _rot_y(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def _project(R, t, P, fx, fy, cx, cy, H):
    """ForearmKeypointDetector.ProjectToFrame with c2w = [R | t]."""
    p = R.T @ (P - t)
    return np.array([p[0] / p[2] * fx + cx, H - (p[1] / p[2] * fy + cy)])


def test_view_rotation():
    print("\n2. view vector follows an in-plane image rotation")
    fx = fy = 650.0
    W, H = 1280, 960
    cx, cy = 640.0, 480.0
    R = _rot_y(0.4) @ _rot_x(0.6)                       # camera pitched down, yawed
    t = np.array([0.1, 0.5, -0.4])
    c2w = np.eye(4); c2w[:3, :3] = R; c2w[:3, 3] = t
    base_q = (0.0, math.sin(0.15), 0.0, math.cos(0.15))  # base yawed 17 deg
    crop = (cx - 480, cy - 480, 960, 960)                # centred: ray == optical axis
    view = vf.compute(c2w.reshape(-1), fx, fy, cx, cy, H, *crop, base_q)
    check("view vector valid", view is not None and view[7] == 1.0)

    ang = 8.0
    # Rotate the crop image CCW by ang about the crop centre: the new picture equals a
    # camera rolled about its optical axis. Find which roll sign reproduces the pixels.
    P = t + R @ np.array([0.05, -0.03, 0.5])
    u0 = _project(R, t, P, fx, fy, cx, cy, H)
    S = 192 / 960.0
    k_in = ((u0[0] - crop[0]) * S, (u0[1] - crop[1]) * S, True)
    _, (k_out,), _ = augment.rotate_with_keypoints(Image.new("RGB", (192, 192)), [k_in], ang)
    target = np.array([k_out[0] / S + crop[0], k_out[1] / S + crop[1]])
    best = None
    for sign in (+1, -1):
        a = math.radians(sign * ang)
        roll = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])
        R2 = R @ roll
        err = np.linalg.norm(_project(R2, t, P, fx, fy, cx, cy, H) - target)
        if best is None or err < best[0]:
            best = (err, R2)
    check("a camera roll reproduces the rotated pixels", best[0] < 0.5, f"{best[0]:.3f}px")
    c2w2 = c2w.copy(); c2w2[:3, :3] = best[1]
    expected = vf.compute(c2w2.reshape(-1), fx, fy, cx, cy, H, *crop, base_q)
    got = vf.apply_image_rotation(view, ang)
    check("apply_image_rotation == re-computed view", np.abs(got - expected).max() < 1e-4,
          f"max diff {np.abs(got - expected).max():.2e}")


def test_view_on_real():
    print("\n3. view vector on real labels points at the arm")
    labels = sorted((REPO / "datasets/real/v003/labels").glob("*.json"))[:200]
    if not labels:
        print("  [SKIP] datasets/real/v003 not present")
        return
    angles = []
    for path in labels:
        meta = json.loads(path.read_text())
        v = vf.from_label(meta)
        if v is None:
            continue
        m = np.array(meta["camera_to_world_m"]).reshape(4, 4)
        bp = meta["base_pose"]
        q = np.array([bp["rotation"][k] for k in "xyzw"], float)
        q_inv = np.array([-q[0], -q[1], -q[2], q[3]])
        to_base = np.array([bp["position"][k] for k in "xyz"]) - m[:3, 3]
        to_base_b = vf._quat_rotate(q_inv, to_base / np.linalg.norm(to_base))
        angles.append(math.degrees(math.acos(np.clip(np.dot(to_base_b, v[:3]), -1, 1))))
    angles = np.array(angles)
    # The crop is built around the arm, so its centre ray should pass within roughly the
    # crop's half-angle (~36 deg for a full-height 960 crop) of the arm base.
    check("crop ray within the crop half-angle of the arm base",
          len(angles) > 0 and np.median(angles) < 36,
          f"n={len(angles)} median {np.median(angles):.1f} deg, p90 {np.percentile(angles, 90):.1f}")


def test_masked_losses():
    print("\n4. masked losses")
    torch.manual_seed(0)
    net = KeypointHeatmapNet(num_keypoints=3, predict_angle=True, decode="softmax",
                             presence_head=True, view_dim=vf.VIEW_DIM, angle_uncertainty=True)
    losses = tc.KeypointLosses({"angle_loss_weight": 0.1}, 3)
    batch = {"image": torch.randn(2, 3, 192, 192), "heatmaps": torch.zeros(2, 3, 48, 48),
             "keypoints": torch.zeros(2, 3, 2, requires_grad=False),
             "visible": torch.tensor([[1., 1., 0.], [1., 1., 0.]]),
             "angle": torch.tensor([-0.3, -0.5]), "view": torch.zeros(2, vf.VIEW_DIM)}
    # Coordinate + heatmap + presence terms only (the angle head legitimately reads all
    # three coordinates, so the angle loss is checked separately below).
    no_angle = tc.KeypointLosses({"angle_loss_weight": 0.0}, 3)
    out = net.forward_all(batch["image"], batch["view"])
    out["keypoints"].retain_grad()
    no_angle(out, batch)[0].backward()
    g = out["keypoints"].grad
    check("hidden keypoint gets no coordinate-loss gradient", float(g[:, 2].abs().max()) == 0.0)
    check("visible keypoints do", float(g[:, :2].abs().max()) > 0.0)
    out = net.forward_all(batch["image"], batch["view"])
    loss, terms = losses(out, batch)
    check("all loss terms finite", all(math.isfinite(v) for v in terms.values()), str(terms))


def test_export():
    print("\n5. every head exports and matches onnxruntime")
    try:
        import onnx
        import onnxruntime as ort
    except ImportError as exc:
        print(f"  [SKIP] onnx/onnxruntime not installed ({exc})")
        return
    torch.manual_seed(1)
    for name, kw in [
        ("legacy heatmap-only", {}),
        ("synth_014 layout", dict(predict_angle=True, angle_confidence_inputs=True)),
        ("v2 all heads", dict(predict_angle=True, decode="softmax", presence_head=True,
                              view_dim=vf.VIEW_DIM, angle_uncertainty=True, angle_detach=True)),
    ]:
        net = KeypointHeatmapNet(num_keypoints=3, **kw).eval()
        buf = io.BytesIO()
        outs = tc.export_onnx(net, buf)
        sess = ort.InferenceSession(buf.getvalue())
        x = torch.randn(1, 3, 192, 192)
        feeds = {"image": x.numpy()}
        view = None
        if net.view_dim:
            view = torch.randn(1, net.view_dim)
            feeds["view"] = view.numpy()
        got = dict(zip(outs, sess.run(None, feeds)))
        with torch.no_grad():
            ref = dict(zip(outs, tc.ExportWrapper(net)(x, view)))
        diff = max(float(np.abs(got[k] - ref[k].numpy()).max()) for k in outs)
        ops = sorted({n.op_type for n in onnx.load_from_string(buf.getvalue()).graph.node})
        risky = [o for o in ops if o in {"Atan", "Atan2", "GridSample", "NonZero", "Loop"}]
        check(f"{name}: outputs {outs}", diff < 1e-4 and not risky,
              f"max diff {diff:.1e}, inputs {[i.name for i in sess.get_inputs()]}"
              + (f", RISKY {risky}" if risky else ""))


def test_roundtrips():
    print("\n6. checkpoint round trips")
    legacy = KeypointHeatmapNet(num_keypoints=3, predict_angle=True)
    sd = {k: v for k, v in legacy.state_dict().items() if k != "arch"}
    kw = model_kwargs_from_state(sd, 3)
    m = KeypointHeatmapNet(**kw)
    load_inference_weights(m, sd)
    check("legacy 7-input coordinate head reloads with its angle weights",
          torch.equal(m.angle_head[0].weight, legacy.angle_head[0].weight), str(kw))

    v2 = KeypointHeatmapNet(num_keypoints=3, predict_angle=True, decode="softmax",
                            presence_head=True, view_dim=vf.VIEW_DIM, angle_uncertainty=True)
    kw2 = model_kwargs_from_state(v2.state_dict(), 3)
    check("arch record rebuilds the v2 model", kw2.get("view_dim") == vf.VIEW_DIM
          and kw2.get("presence_head") and kw2.get("angle_uncertainty")
          and kw2.get("decode") == "softmax", str(kw2))

    ck = REPO / "synth_014/checkpoints/best.pth"
    onnx_path = REPO / "synth_014/artifacts/model.onnx"
    if not (ck.exists() and onnx_path.exists()):
        print("  [SKIP] synth_014 run folder not present")
        return
    import onnxruntime as ort
    state = torch.load(ck, map_location="cpu", weights_only=True)
    net = tc.load_for_export(state, 3)
    x = torch.randn(1, 3, 192, 192)
    r = ort.InferenceSession(str(onnx_path)).run(None, {"image": x.numpy()})
    with torch.no_grad():
        o = net.forward_all(x)
    d = max(float(np.abs(r[0] - o["heatmaps"].numpy()).max()),
            abs(float(r[1].ravel()[0]) - float(o["angle"]) * 180) / 180,
            float(np.abs(r[2] - o["keypoints"].numpy()).max()))
    check("synth_014 checkpoint reproduces its deployed ONNX", d < 1e-4, f"max diff {d:.1e}")


def test_photometric():
    print("\n7. photometric augmentation")
    random.seed(0); torch.manual_seed(0)
    cfg = augment.AugmentConfig()
    t = torch.rand(3, 192, 192)
    bad = 0
    for _ in range(50):
        o = augment.photometric(t.clone(), cfg, 1.0)
        bad += int(not torch.isfinite(o).all() or o.min() < 0 or o.max() > 1)
    check("50 random draws finite and in [0,1]", bad == 0)
    check("strength 0 is identity", torch.equal(augment.photometric(t.clone(), cfg, 0.0), t))


def test_datasets():
    print("\n8. dict samples from the datasets")
    from dataset import KeypointHeatmapDataset, RealCropDataset
    syn = REPO / "datasets/synthetic/v005"
    if (syn / "labels").is_dir():
        sub = syn  # group split reads every label once (cached afterwards)
        ds = KeypointHeatmapDataset(sub, split="val", augment=False, return_dict=True,
                                    view_dim=vf.VIEW_DIM, heatmap_sigma=1.5)
        s = ds[0]
        check("synthetic sample keys/shapes",
              s["image"].shape == (3, 192, 192) and s["heatmaps"].shape == (3, 48, 48)
              and s["keypoints"].shape == (3, 2) and s["view"].shape == (vf.VIEW_DIM,))
        # Label position and the drawn Gaussian agree for visible keypoints.
        hm = s["heatmaps"]
        errs = []
        for k in range(3):
            if s["visible"][k] > 0.5:
                j = int(hm[k].argmax())
                n = torch.tensor([j % 48, j // 48], dtype=torch.float32) / 47 * 2 - 1
                errs.append(float((n - s["keypoints"][k]).abs().max() * 47 / 2))
        check("heatmap peak within 0.5 cell of the coordinate target", max(errs) <= 0.51,
              f"{errs}")
        ds_aug = KeypointHeatmapDataset(sub, split="val", augment=True, return_dict=True,
                                        view_dim=vf.VIEW_DIM, heatmap_sigma=1.5)
        ds_aug.augment = True
        s = ds_aug[3]
        check("augmented synthetic sample finite", torch.isfinite(s["image"]).all().item())
    else:
        print("  [SKIP] synthetic v005 not present")
    real = REPO / "datasets/real/v003"
    if (real / "labels").is_dir():
        rd = RealCropDataset(real, split="val", augment=False, return_dict=True,
                             view_dim=vf.VIEW_DIM)
        s = rd[0]
        check("real sample has a valid view vector", float(s["view"][7]) == 1.0,
              f"view={np.round(s['view'].numpy(), 3).tolist()}")
    else:
        print("  [SKIP] real v003 not present")


def test_recrop():
    """9. crop-scale augmentation: crops are valid, labels and view follow, scale is random."""
    print("\n9. crop-scale augmentation (re-cropping full-frame real captures)")
    import os
    import tempfile
    from dataset import RealCropDataset

    W, H = 1280, 960
    cfg = augment.AugmentConfig.from_dict({"p_recrop": 1.0})
    rng = random.Random(7)
    kps = [(700.0, 520.0, True), (660.0, 440.0, True), (620.0, 360.0, True)]   # bbox long side 160
    sides, contained, inside = [], 0, True
    for _ in range(2000):
        x, y, s = augment.sample_square_crop(kps, W, H, cfg, rng)
        sides.append(s)
        inside &= (0 <= x and 0 <= y and x + s <= W and y + s <= H and s >= cfg.recrop_min_side)
        contained += all(x <= kx < x + s and y <= ky < y + s for kx, ky, _ in kps)
    sides = np.array(sides)
    check("sampled crops stay inside the frame and above the minimum side", bool(inside))
    check("sampled crops contain the arm", contained == len(sides), f"{contained}/{len(sides)}")
    full_share = float((sides == 960).mean())
    check("crop side is spread, with the configured share of full-size crops",
          sides.min() < 260 and 0.25 < full_share < 0.45,
          f"min {sides.min()} median {int(np.median(sides))} full-size {full_share:.0%}")
    check("fewer than two in-frame keypoints -> no re-crop",
          augment.sample_square_crop([(700.0, 520.0, True), (-5.0, 10.0, True)], W, H, cfg, rng) is None)
    check("fixed 'full' crop is the largest square, centred on the arm",
          augment.fixed_square_crop(kps, W, H, "full") == (180, 0, 960),
          str(augment.fixed_square_crop(kps, W, H, "full")))
    check("fixed ('pad', 2) crop is bbox x 2",
          augment.fixed_square_crop(kps, W, H, ("pad", 2.0)) == (500, 280, 320),
          str(augment.fixed_square_crop(kps, W, H, ("pad", 2.0))))

    # End to end through RealCropDataset on a one-frame fixture: a bright dot at the tip
    # label must land where the returned keypoint says, and the view must match the crop.
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "labels").mkdir()
        dot_image(W, H, 700, 520).save(root / "real_000.jpg", quality=95)
        fx = 865.7
        meta = {"hinge_angle_degrees": -90.0, "image_width": W, "image_height": H,
                "capture_session": "s", "timestamp": 1.0,
                "keypoints": [{"x": x, "y": y, "visible": True} for x, y, _ in kps],
                "crop_rect": {"x": 300, "y": 100, "width": 700, "height": 700},
                "intrinsics": {"fx": fx, "fy": fx, "cx": 634.0, "cy": 478.0, "width": W, "height": H},
                "camera_to_world_m": [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1],
                "base_pose": {"rotation": {"x": 0, "y": 0, "z": 0, "w": 1}}}
        (root / "labels" / "real_000.json").write_text(json.dumps(meta))
        null, old = open(os.devnull, "w"), sys.stdout
        worst_px, worst_view, n_sides = 0.0, 0.0, set()
        try:
            sys.stdout = null
            # augment only applies to the train split: one frame, all of it in train.
            variants = [dict(split="test", test_frac=1.0, augment=False, crop_override=o)
                        for o in (None, "full", ("pad", 2.0))]
            variants += [dict(split="train", test_frac=0.0, train_ratio=1.0, augment=True,
                              augment_config={"p_recrop": 1.0}, photometric_strength=0.0)] * 12
            # Rotation-aligned crops: exact for the evaluation spec, within the jitter in training.
            rotated = [dict(split="test", test_frac=1.0, augment=False, crop_override=("aligned", 2.0))]
            rotated += [dict(split="train", test_frac=0.0, train_ratio=1.0, augment=True,
                             augment_config={"p_recrop": 1.0, "p_recrop_align": 1.0,
                                             "recrop_align_jitter_deg": 20.0},
                             photometric_strength=0.0)] * 12
            worst_rot_px, worst_tilt, exact_tilt = 0.0, 0.0, None
            for kw in variants + rotated:
                is_rotated = any(kw is r for r in rotated)
                ds = RealCropDataset(root, return_dict=True,
                                     view_dim=vf.VIEW_DIM, view_dropout=0.0, **kw)
                s = ds[0]
                img = (s["image"] * 0.22 + 0.45).clamp(0, 1).permute(1, 2, 0).numpy()
                cx, cy = centroid(Image.fromarray((img * 255).astype(np.uint8)))
                span = 96.0 * 47 / 48     # DSNT [-1,1] -> input px
                tx = (float(s["keypoints"][0, 0]) + 1) * span + 96.0 / 48 * 0.5
                ty = (float(s["keypoints"][0, 1]) + 1) * span + 96.0 / 48 * 0.5
                if is_rotated:
                    worst_rot_px = max(worst_rot_px, math.hypot(cx - tx, cy - ty))
                    hx = (float(s["keypoints"][2, 0]) + 1) * span
                    hy = (float(s["keypoints"][2, 1]) + 1) * span
                    # 0 deg = tip straight above the hinge on screen.
                    tilt = abs(math.degrees(math.atan2((tx - 2.0) - hx, hy - (ty - 2.0))))
                    worst_tilt = max(worst_tilt, tilt)
                    if kw.get("crop_override") is not None:
                        exact_tilt = tilt
                    continue
                worst_px = max(worst_px, math.hypot(cx - tx, cy - ty))
                side = float(s["view"][6]) * fx
                n_sides.add(round(side))
                # The crop-centre ray must point where the label's keypoints say the crop is:
                # recover the crop centre from the ray and compare with the tip's position.
                ray = s["view"][0:3].numpy()
                u_c = ray[0] / ray[2] * fx + 634.0
                v_c = H - (ray[1] / ray[2] * fx + 478.0)
                tip_u = u_c + (tx / 192.0 - 0.5) * side
                tip_v = v_c + (ty / 192.0 - 0.5) * side
                # In model-input px, so one tolerance covers every crop size.
                worst_view = max(worst_view, math.hypot(tip_u - 700.0, tip_v - 520.0) * 192.0 / side)
        finally:
            sys.stdout = old
            null.close()
        check("re-cropped label stays on the pixels (dot vs keypoint)", worst_px < 2.0,
              f"worst {worst_px:.2f} input px over {len(variants)} crops")
        check("view vector matches the new crop (ray + crop/fx place the tip correctly)",
              worst_view < 2.5, f"worst {worst_view:.2f} input px")
        check("training crops vary in size", len(n_sides) >= 5, f"{len(n_sides)} distinct sides")
        check("rotation-aligned crop: label stays on the pixels", worst_rot_px < 2.0,
              f"worst {worst_rot_px:.2f} input px over {len(rotated)} crops")
        check("rotation-aligned crop: hinge->tip points up (exact for evaluation, within the "
              "jitter in training)", exact_tilt is not None and exact_tilt < 1.5 and worst_tilt < 22.0,
              f"evaluation {exact_tilt:.2f} deg, worst training {worst_tilt:.1f} deg")

    # On a real full-frame set: the recorded crop size tracks the angle; the sampled one must not.
    real = Path(os.environ.get("RKT_SELFTEST_REAL_FULLFRAME", REPO / "datasets/real/v004"))
    labels = sorted((real / "labels").glob("*.json")) if (real / "labels").is_dir() else []
    if labels:
        ang, rec, new = [], [], []
        for p in labels:
            m = json.loads(p.read_text())
            k = [(float(q["x"]), float(q["y"]), bool(q.get("visible", True))) for q in m["keypoints"]]
            c = augment.sample_square_crop(k, int(m["image_width"]), int(m["image_height"]), cfg, rng)
            if c is None:
                continue
            ang.append(m["hinge_angle_degrees"]); rec.append(m["crop_rect"]["width"]); new.append(c[2])
        r_rec = float(np.corrcoef(ang, rec)[0, 1])
        r_new = float(np.corrcoef(ang, new)[0, 1])
        check("sampled crop size is (nearly) independent of the hinge angle",
              abs(r_new) < 0.12 and abs(r_new) < abs(r_rec),
              f"corr(angle, crop side): recorded {r_rec:+.2f} -> sampled {r_new:+.2f} (n={len(ang)})")
    else:
        print(f"  [SKIP] no full-frame real set at {real} (set RKT_SELFTEST_REAL_FULLFRAME)")


def test_crop_pairs():
    """10. crop-scale consistency: pairs are built only where they should be, differ in
    scale, and the loss is zero for agreement, degrees-valued for gaps, masked by pair_valid."""
    print("\n10. crop-scale consistency pairs + loss")
    import os
    import tempfile
    import torch
    import training_common as tc
    from dataset import RealCropDataset

    W, H, fx = 1280, 960, 865.7
    kps = [(700.0, 520.0), (660.0, 440.0), (620.0, 360.0)]

    def write(root, stem, crop):
        dot_image(W, H, 700, 520).save(root / f"{stem}.jpg", quality=95)
        meta = {"hinge_angle_degrees": -90.0, "image_width": W, "image_height": H,
                "capture_session": "s", "timestamp": 1.0,
                "keypoints": [{"x": x, "y": y, "visible": True} for x, y in kps],
                "crop_rect": crop,
                "intrinsics": {"fx": fx, "fy": fx, "cx": 634.0, "cy": 478.0, "width": W, "height": H},
                "camera_to_world_m": [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1],
                "base_pose": {"rotation": {"x": 0, "y": 0, "z": 0, "w": 1}}}
        (root / "labels" / f"{stem}.json").write_text(json.dumps(meta))

    train_kw = dict(split="train", test_frac=0.0, train_ratio=1.0, augment=True, return_dict=True,
                    view_dim=vf.VIEW_DIM, view_dropout=0.0, photometric_strength=0.0)
    null, old = open(os.devnull, "w"), sys.stdout
    with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryDirectory() as tmp2:
        full, legacy = Path(tmp), Path(tmp2)
        (full / "labels").mkdir(); (legacy / "labels").mkdir()
        write(full, "real_000", {"x": 300, "y": 100, "width": 700, "height": 700})
        write(legacy, "real_000", {"x": 0, "y": 0, "width": W, "height": H})   # pre-cropped
        try:
            sys.stdout = null
            ds = RealCropDataset(full, crop_pairs=True, **train_kw)
            pairs = [ds[0] for _ in range(20)]
            no_pairs = RealCropDataset(full, crop_pairs=False, **train_kw)[0]
            val = RealCropDataset(full, split="test", test_frac=1.0, augment=False, return_dict=True,
                                  view_dim=vf.VIEW_DIM, crop_pairs=True)[0]
            leg = RealCropDataset(legacy, crop_pairs=True, **train_kw)[0]
        finally:
            sys.stdout = old
            null.close()
        check("pairs exist only with crop_pairs on the augmented train split",
              all("image2" in s for s in pairs) and "image2" not in no_pairs and "image2" not in val)
        check("full-frame pair is valid and shaped like the main crop",
              all(float(s["pair_valid"]) == 1.0 and s["image2"].shape == s["image"].shape
                  and s["view2"].shape == s["view"].shape for s in pairs))
        ratio = [float(s["view2"][6]) / float(s["view"][6]) for s in pairs]
        check("the pair differs in crop scale from the recorded crop",
              sum(abs(math.log(r)) > math.log(1.15) for r in ratio) >= 12,
              f"crop-side ratios {np.round(sorted(ratio), 2).tolist()}")
        check("a pre-cropped (legacy) frame yields pair_valid = 0", float(leg["pair_valid"]) == 0.0)

    a = torch.tensor([[-0.5], [-0.2], [0.1]], requires_grad=True)
    l0, g0 = tc.crop_consistency_loss(a, a.detach().clone(), torch.ones(3))
    check("agreeing pair -> zero loss", float(l0) == 0.0 and g0 == 0.0)
    b = a.detach() + 10.0 / 180.0
    l10, g10 = tc.crop_consistency_loss(a, b, torch.ones(3), huber_deg=2.0)
    check("10 deg gap -> loss |gap| - huber/2 = 9, gap reported in degrees",
          abs(float(l10) - 9.0) < 1e-3 and abs(g10 - 10.0) < 1e-3, f"loss {float(l10):.4f} gap {g10:.3f}")
    l10.backward()
    check("gradient reaches the angle", a.grad is not None and float(a.grad.abs().sum()) > 0)
    b2 = a.detach().clone(); b2[2] += 60.0 / 180.0
    lm, gm = tc.crop_consistency_loss(a.detach(), b2, torch.tensor([1.0, 1.0, 0.0]))
    check("pair_valid = 0 rows are excluded", float(lm) == 0.0 and gm == 0.0)
    lz, _ = tc.crop_consistency_loss(a.detach(), b2, torch.zeros(3))
    check("no valid pairs -> zero, no NaN", float(lz) == 0.0)


def test_runtime_crop():
    """11. runtime-matched crops: the headset's arc and tracked crop rules on real labels."""
    print("\n11. runtime-matched crops (ArcCropSolver arc + tracked window)")
    import os
    import runtime_crop as rc
    offs = [rc.frame_offset(f"f{i}", 10.0) for i in range(2000)]
    check("noisy-prior offset is deterministic and spans +-10 deg",
          rc.frame_offset("f7", 10.0) == offs[7] and min(offs) < -9.5 and max(offs) > 9.5
          and abs(float(np.mean(offs))) < 1.0, f"min {min(offs):.1f} max {max(offs):.1f}")
    w = rc.hinge_window(-5.0, 15.0, -140.0, 0.0)
    check("tracked window keeps its width at the extension stop", abs((w[1] - w[0]) - 30.0) < 1e-6
          and w[1] == 0.0, f"{w}")
    w = rc.hinge_window(-150.0, 15.0, -140.0, 0.0)
    check("tracked window centre clamps to the range", w[0] == -140.0 and abs(w[1] + 110.0) < 1e-6, f"{w}")

    real = Path(os.environ.get("RKT_SELFTEST_REAL_FULLFRAME", REPO / "datasets/real/v004"))
    labels = sorted((real / "labels").glob("*.json"))[::4]
    if not labels:
        print(f"  [SKIP] {real} not present")
        return
    sessions = rc.SessionCrops(real)
    cfg = augment.AugmentConfig.from_dict({"p_recrop": 1.0, "p_recrop_runtime": 1.0})
    rng = random.Random(3)
    same = tracked_in = tracked_n = 0
    angles, sides, mixed_sides = [], [], []
    for path in labels:
        meta = json.loads(path.read_text())
        sc = sessions.get(meta.get("capture_session", ""))
        cr = meta["crop_rect"]
        arc = rc.runtime_crop(meta, sc)
        same += arc is not None and all(abs(a - b) <= 2 for a, b in
                                        zip(arc, (cr["x"], cr["y"], cr["width"])))
        t = rc.tracked_crop(meta, sc, float(meta["hinge_angle_degrees"]), 15.0, 1.5)
        if t is not None:
            x, y, side = t
            vis = [(k["x"], k["y"]) for k in meta["keypoints"] if k.get("visible", True)]
            tracked_n += 1
            tracked_in += all(x <= kx < x + side and y <= ky < y + side for kx, ky in vis)
        s = rc.sample_runtime_crop(meta, sc, cfg, rng)
        if s is not None:
            angles.append(float(meta["hinge_angle_degrees"]))
            sides.append(s[2])
            # the training mix: half runtime crops, half random squares
            kps = [(k["x"], k["y"], bool(k.get("visible", True))) for k in meta["keypoints"]]
            sq = augment.sample_square_crop(kps, meta["image_width"], meta["image_height"],
                                            augment.AugmentConfig.from_dict({"p_recrop": 1.0}), rng)
            mixed_sides.append(s[2] if rng.random() < 0.5 or sq is None else sq[2])
    check("arc crop reproduces the recorded crop_rect (+-2 px)", same == len(labels),
          f"{same}/{len(labels)}")
    check("tracked crop (true +-15 deg, pad 1.5) contains every visible keypoint",
          tracked_in >= 0.98 * tracked_n, f"{tracked_in}/{tracked_n}")
    rho = lambda a, b: float(np.corrcoef(np.argsort(np.argsort(a)), np.argsort(np.argsort(b)))[0, 1])
    r_rt, r_mix = rho(angles, sides), rho(angles, mixed_sides)
    print(f"  [INFO] Spearman(angle, crop side): runtime crops only {r_rt:+.2f}, "
          f"50/50 with random squares {r_mix:+.2f} (recorded v004 crops: +0.25)")
    # half-width mix: still share at 15 deg, the rest up to 70 deg (runtime rule max(15, |rate| x 0.375))
    class _Probe:
        runtime_tracked_share, runtime_centre_err_deg, runtime_tracked_pad = 1.0, 0.0, (1.5, 1.5)
        runtime_window_half_deg, runtime_window_p_still = cfg.runtime_window_half_deg, cfg.runtime_window_p_still
    halves = []
    orig = rc.tracked_crop
    rc.tracked_crop = lambda m, s_, c, h, p: halves.append(h) or (0, 0, 1)
    try:
        for _ in range(4000):
            rc.sample_runtime_crop({"hinge_angle_degrees": -60.0}, sc, _Probe, rng)
    finally:
        rc.tracked_crop = orig
    halves = np.array(halves)
    check("tracked half-width: still share at 15 deg, moving share up to 70 deg",
          abs(np.mean(halves == 15.0) - 0.7) < 0.03 and halves.max() <= 70.0 and np.mean(halves > 30) > 0.15,
          f"=15: {np.mean(halves == 15.0):.0%}, >30: {np.mean(halves > 30):.0%}, max {halves.max():.0f}")
    check("runtime crops sample both kinds", 0.2 < float(np.mean(np.array(sides) < 900)) < 0.95,
          f"share under 900 px {np.mean(np.array(sides) < 900):.0%}")


def main():
    test_rotation()
    test_view_rotation()
    test_view_on_real()
    test_masked_losses()
    test_export()
    test_roundtrips()
    test_photometric()
    test_datasets()
    test_recrop()
    test_crop_pairs()
    test_runtime_crop()
    print()
    if FAILURES:
        print(f"FAILED: {len(FAILURES)} check(s): {', '.join(FAILURES)}")
        sys.exit(1)
    print("All checks passed.")


if __name__ == "__main__":
    main()
