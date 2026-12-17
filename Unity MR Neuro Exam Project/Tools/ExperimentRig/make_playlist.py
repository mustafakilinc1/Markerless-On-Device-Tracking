"""Build a playlist (SPEC section 6).

Real frames, frozen holdout only, stratified by 10 degree hinge bins:
  python make_playlist.py --dataset v003 --n 60 --hold-ms 500 --seed 1 --out playlists/v003_holdout.json
Whole dataset instead of the holdout:  --all
Sim items for the Unity display:
  python make_playlist.py --sim --angles -20,-50,-80,-110 --views front,left --sweep -10:-130:30 --out sim.json
"""
import argparse
import json
import os
import random
from pathlib import Path

from rig.playlist import holdout_stems, read_label_gt

# Real datasets: $RKT_DATA_ROOT, else the RobotKeypointTraining checkout next to the Unity project
# (<parent>/RobotKeypointTraining/datasets/real). --root overrides both for one dataset dir.
DATA_ROOT = Path(os.environ.get("RKT_DATA_ROOT") or
                 Path(__file__).resolve().parents[3] / "RobotKeypointTraining" / "datasets" / "real")


def stratified(stems, angles, n, rng):
    bins = {}
    for s in stems:
        bins.setdefault(int(angles[s] // 10) * 10, []).append(s)
    for v in bins.values():
        rng.shuffle(v)
    keys = sorted(bins)
    out = []
    while len(out) < n and any(bins[k] for k in keys):       # round-robin over bins
        for k in keys:
            if bins[k] and len(out) < n:
                out.append(bins[k].pop())
    return out


def build_real(a):
    root = Path(a.root) if a.root else DATA_ROOT / a.dataset
    # --all: any image stem (e.g. synthetic part_* frames); the holdout keeps the real_* rule.
    test, ordered = holdout_stems(root, pattern="*.*" if a.all else "real_*.*")
    pool = ordered if a.all else [s for s in ordered if s in test]
    angles = {}
    for s in pool:
        ang = read_label_gt(root / "labels" / f"{s}.json")[0]
        if ang is not None:
            angles[s] = float(ang)
    pool = [s for s in pool if s in angles]
    rng = random.Random(a.seed)
    pick = stratified(pool, angles, a.n, rng)
    if a.order == "random":
        rng.shuffle(pick)
    else:
        pick.sort(key=lambda s: angles[s])
    imgs = root / "images" if (root / "images").is_dir() else root
    items = []
    for s in pick:
        img = next(p for p in imgs.glob(f"{s}.*") if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
        items.append({"id": s, "source": "real", "image": str(img).replace("\\", "/"),
                      "label": str(root / "labels" / f"{s}.json").replace("\\", "/"),
                      "hold_ms": a.hold_ms})
    return items, f"{root.name}_{'all' if a.all else 'holdout'}_n{len(items)}", \
        {"dataset": str(root), "holdout_total": len(test), "pool": len(pool)}


def build_sim(a):
    items = []
    angles = [float(x) for x in a.angles.split(",")]
    views = a.views.split(",")
    for v_i, v in enumerate(views):
        for ang in angles:
            items.append({"id": f"sim_a{ang:g}_v{v_i}", "source": "sim", "hinge_deg": ang,
                          "view": v, "hold_ms": a.hold_ms})
    if a.sweep:
        f, t, dps = (float(x) for x in a.sweep.split(":"))
        for v_i, v in enumerate(views):
            items.append({"id": f"sweep_{v_i}", "source": "sim_sweep", "from_deg": f, "to_deg": t,
                          "deg_per_s": dps, "view": v})
    return items, f"sim_{len(angles)}a_{len(views)}v", {}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--dataset", default="v003")
    ap.add_argument("--root", help="dataset root (overrides --dataset)")
    ap.add_argument("--all", action="store_true", help="whole dataset, not just the frozen holdout")
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--hold-ms", type=int, default=500)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--order", choices=["random", "sorted"], default="random")
    ap.add_argument("--sync-segments", type=int, default=24)
    ap.add_argument("--sync-seed", type=int, default=7)
    ap.add_argument("--sync-style", choices=["flash", "arm"], default="flash",
                    help="flash = white/black (luma); arm = fixed arm image/black (detection-signal sync)")
    ap.add_argument("--name")
    ap.add_argument("--out", required=True)
    ap.add_argument("--sim", action="store_true")
    ap.add_argument("--angles", default="-20,-40,-60,-80,-100,-120")
    ap.add_argument("--views", default="front")
    ap.add_argument("--sweep", help="from:to:deg_per_s, e.g. -10:-130:30")
    a = ap.parse_args()
    items, name, info = build_sim(a) if a.sim else build_real(a)
    pl = {"name": a.name or name,
          "sync": {"start": True, "end": True, "segments": a.sync_segments, "seed": a.sync_seed,
                   "min_ms": 120, "max_ms": 400, "style": a.sync_style},
          "default_hold_ms": a.hold_ms, "info": info, "items": items}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(pl, f, indent=1)
    print(f"wrote {a.out}: {len(items)} items {info}")


if __name__ == "__main__":
    main()
