"""Playlist (SPEC section 6) helpers and the real-dataset frozen holdout."""
import json
import random
from pathlib import Path

import numpy as np

HOLDOUT_SEED = 1337          # d:/data/RobotKeypointTraining/scripts/rkt_config.py
GROUP_WINDOW_S = 10.0        # RealCropDataset.GROUP_WINDOW_S
TEST_FRAC = 0.15             # RealCropDataset default test_frac
KP_NAMES = ("forearm_tip", "forearm_mid", "elbow_hinge")


def load_playlist(path):
    with open(path, "r", encoding="utf-8") as f:
        pl = json.load(f)
    pl.setdefault("sync", {})
    s = pl["sync"]
    s.setdefault("start", True)
    s.setdefault("end", True)
    s.setdefault("segments", 24)
    s.setdefault("seed", 7)
    s.setdefault("min_ms", 120)
    s.setdefault("max_ms", 400)
    s.setdefault("style", "flash")
    pl.setdefault("default_hold_ms", 500)
    return pl


def sync_sequence(sync, which="start"):
    """Seeded blink schedule: list of (level, duration_ms). Level alternates, starting white.
    The end burst uses seed+1 so it differs from the start burst."""
    rng = random.Random(int(sync["seed"]) + (1 if which == "end" else 0))
    return [(1 - (i % 2), rng.randint(int(sync["min_ms"]), int(sync["max_ms"])))
            for i in range(int(sync["segments"]))]


def read_label_gt(label_path):
    """GT from a real label json: (angle, {name: (x, y)}, (image_w, image_h))."""
    with open(label_path, "r", encoding="utf-8") as f:
        d = json.load(f)
    kps = {}
    for k in d.get("keypoints", []):
        if k.get("visible", True) and k.get("name") in KP_NAMES:
            kps[k["name"]] = (float(k["x"]), float(k["y"]))
    return (d.get("hinge_angle_degrees"), kps, (d.get("image_width"), d.get("image_height")))


def holdout_stems(real_root, test_frac=TEST_FRAC, pattern="real_*.*"):
    """Reproduce RealCropDataset's frozen test split (scripts/dataset.py) without torch.

    Legacy frame-level split when any label lacks capture_session (v003); otherwise whole
    (capture_session, 10 s window) groups (v004)."""
    root = Path(real_root)
    labels = root / "labels"
    imgs = root / "images" if (root / "images").is_dir() else root
    exts = {".png", ".jpg", ".jpeg"}
    found = sorted(p for p in imgs.glob(pattern) if p.suffix.lower() in exts)
    ordered = sorted(p.stem for p in found if (labels / f"{p.stem}.json").exists())
    groups = {}
    for stem in ordered:
        with open(labels / f"{stem}.json", "r", encoding="utf-8") as f:
            meta = json.load(f)
        sess = meta.get("capture_session")
        if not isinstance(sess, str) or not sess.strip():
            groups = None
            break
        w = int(float(meta.get("timestamp", 0.0)) // GROUP_WINDOW_S)
        groups.setdefault(f"{sess}:{w}", []).append(stem)
    n_test = int(len(ordered) * test_frac)
    if groups is None:
        perm = np.random.RandomState(HOLDOUT_SEED).permutation(len(ordered))
        return {ordered[i] for i in perm[:n_test]}, ordered
    names = sorted(groups)
    np.random.RandomState(HOLDOUT_SEED).shuffle(names)
    test, i = set(), 0
    while len(test) < n_test and i < len(names):
        test.update(groups[names[i]])
        i += 1
    return test, ordered
