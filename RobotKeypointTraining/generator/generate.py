"""Generate a synthetic forearm keypoint dataset (Python/gsplat port of the Unity generator).

    python -m generator.generate --out datasets/synthetic/py001 --start 0 --count 10000
    python -m generator.generate --out ... --part 3            # frames 30000..39999 (Slurm arrays)

Frame k is fully determined by (seed, k): any shard can be regenerated independently. Frames
that end with no visible keypoint are dropped and leave a gap in the numbering, as in Unity.
Layout: <out>/part_NNNN/{images,labels,masks}/<frame:05d>.png|.json (part = frame // 10000),
or flat with --flat. Each run writes <out>/manifests/frames_<start>_<end>.json.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import torch

from .backgrounds import load_bank
from .config import REPO_ROOT, load_config
from .frame import FrameGenerator
from .labels import dumps
from .splat_asset import load_npz

SCHEMA = "synthetic-generation-python@1"


def _git_commit() -> str:
    try:
        return subprocess.check_output(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"],
                                       stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        return ""


def _write_png(path: Path, rgb: np.ndarray, level: int):
    if rgb.ndim == 2:
        bgra = np.dstack([rgb, rgb, rgb, np.full_like(rgb, 255)])
    else:
        bgra = np.dstack([rgb[..., ::-1], np.full(rgb.shape[:2], 255, np.uint8)])
    if not cv2.imwrite(str(path), bgra, [cv2.IMWRITE_PNG_COMPRESSION, level]):
        raise IOError(f"failed to write {path}")


def _write_text(path: Path, text: str):
    path.write_text(text, encoding="utf-8")


def frame_dirs(out: Path, frame_index: int, frames_per_part: int, flat: bool) -> Path:
    if flat or frames_per_part <= 0:
        return out
    return out / f"part_{frame_index // frames_per_part:04d}"


def _worker(rank: int, procs: int, start: int, end: int, out: Path, flat: bool, writers: int,
            overwrite: bool, device: str, cfg_path, overrides: dict, log_every: int, queue):
    """Generate frames start+rank, start+rank+procs, ... (one process; several share a GPU)."""
    torch.backends.cuda.matmul.allow_tf32 = False
    cfg = load_config(cfg_path, overrides)
    fpp = cfg.output.frames_per_part
    bg_folder = Path(cfg.background.folder)
    if not bg_folder.is_absolute():
        bg_folder = REPO_ROOT / bg_folder
    bg_names, bg_bank = (load_bank(bg_folder, cfg.render.width, cfg.background.max_images)
                         if cfg.background.probability > 0 else ([], None))
    gen = FrameGenerator(cfg, load_npz(cfg.splat_asset), bg_names, bg_bank, device)
    pool = ThreadPoolExecutor(max_workers=writers)
    pending = []
    counts = {"written": 0, "drop_alpha": 0, "drop_crop": 0, "hands_frames": 0, "fallback_crops": 0}
    made_dirs = set()
    done = 0
    try:
        for fi in range(start + rank, end, procs):
            d = frame_dirs(out, fi, fpp, flat)
            if d not in made_dirs:
                for sub in ("images", "labels", "masks"):
                    (d / sub).mkdir(parents=True, exist_ok=True)
                made_dirs.add(d)
            stem = f"{fi:05d}"
            label_path = d / "labels" / f"{stem}.json"
            if label_path.exists() and not overwrite:
                raise FileExistsError(f"{label_path} exists (use --overwrite or another --out)")
            res, stats = gen.generate(fi)
            if res is None:
                counts["drop_" + stats["drop"]] += 1
            else:
                counts["written"] += 1
                counts["hands_frames"] += int(stats["hands"] > 0)
                counts["fallback_crops"] += int(stats["fallback"])
                lvl = cfg.output.png_compression
                pending.append(pool.submit(_write_png, d / "images" / f"{stem}.png", res.image, lvl))
                if cfg.output.export_mask:
                    pending.append(pool.submit(_write_png, d / "masks" / f"{stem}.png", res.mask, lvl))
                pending.append(pool.submit(_write_text, label_path, dumps(res.label)))
            if len(pending) > 512:
                for f in pending[:256]:
                    f.result()
                pending = pending[256:]
            done += 1
            if queue is not None and done % 50 == 0:
                queue.put(("progress", rank, 50))
        for f in pending:
            f.result()
    finally:
        pool.shutdown(wait=True)
    if queue is not None:
        queue.put(("progress", rank, done % 50))
        queue.put(("done", rank, counts))
    return counts


def _worker_entry(*a):
    queue = a[-1]
    try:
        _worker(*a)
    except BaseException as e:   # report, then let the parent fail the run
        queue.put(("error", a[0], repr(e)))
        raise


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--start", type=int, default=0, help="first frame index")
    ap.add_argument("--count", type=int, default=None, help="number of frame slots")
    ap.add_argument("--part", type=int, default=None, help="shorthand: start = part * frames_per_part, count = frames_per_part")
    ap.add_argument("--config", type=Path, default=None, help="JSON overrides (see generator/config.py)")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--procs", type=int, default=1,
                    help="generator processes sharing the GPU (the per-frame loop is launch/latency bound)")
    ap.add_argument("--flat", action="store_true", help="write images/labels/masks directly under --out")
    ap.add_argument("--writers", type=int, default=3, help="PNG writer threads per process")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--no-hands", action="store_true")
    ap.add_argument("--log-every", type=int, default=500)
    args = ap.parse_args(argv)

    overrides = {}
    if args.seed is not None:
        overrides["seed"] = args.seed
    if args.no_hands:
        overrides["hands"] = {"enabled": False}
    cfg = load_config(args.config, overrides)
    fpp = cfg.output.frames_per_part
    if args.part is not None:
        if fpp <= 0:
            ap.error("--part needs output.frames_per_part > 0")
        start, count = args.part * fpp, fpp
    else:
        if args.count is None:
            ap.error("give --count or --part")
        start, count = args.start, args.count
    end = start + count
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    bg_folder = Path(cfg.background.folder)
    if not bg_folder.is_absolute():
        bg_folder = REPO_ROOT / bg_folder

    manifest_dir = out / "manifests"
    manifest_dir.mkdir(exist_ok=True)
    manifest_path = manifest_dir / f"frames_{start:08d}_{end - 1:08d}.json"
    manifest = {
        "schema": SCHEMA, "state": "running",
        "started_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "generator": "RobotKeypointTraining/generator (python, gsplat)",
        "git_commit": _git_commit(), "torch": torch.__version__,
        "gsplat": __import__("gsplat").__version__, "python": sys.version.split()[0],
        "seed": cfg.seed, "frame_start": start, "frame_end_exclusive": end,
        "frames_per_part": 0 if args.flat else fpp, "processes": args.procs,
        "background_folder": str(bg_folder),
        "config": cfg.to_dict(),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[gen] frames {start}..{end - 1}, seed {cfg.seed}, {args.procs} process(es) on {args.device}", flush=True)

    counts = {"written": 0, "drop_alpha": 0, "drop_crop": 0, "hands_frames": 0, "fallback_crops": 0}
    t_start = time.time()
    try:
        import multiprocessing as mp
        ctx = mp.get_context("spawn")
        queue = ctx.Queue()
        worker_args = (start, end, out, args.flat, args.writers, args.overwrite, args.device,
                       args.config, overrides, args.log_every)
        procs = [ctx.Process(target=_worker_entry, args=(r, args.procs, *worker_args, queue), daemon=True)
                 for r in range(args.procs)]
        for pr in procs:
            pr.start()
        finished, done, next_log = 0, 0, args.log_every
        while finished < args.procs:
            try:
                kind, rank, payload = queue.get(timeout=5)
            except Exception:
                dead = [pr for pr in procs if not pr.is_alive() and pr.exitcode not in (0, None)]
                if dead:
                    raise RuntimeError(f"worker exited with code {dead[0].exitcode}")
                continue
            if kind == "progress":
                done += payload
                if args.log_every and done >= next_log:
                    el = time.time() - t_start
                    print(f"[gen] {done}/{count} slots, {done / el:.1f} slots/s", flush=True)
                    next_log += args.log_every
            elif kind == "done":
                for kk, vv in payload.items():
                    counts[kk] += vv
                finished += 1
            elif kind == "error":
                raise RuntimeError(f"worker {rank} failed: {payload}")
        for pr in procs:
            pr.join()
        manifest["state"] = "complete"
    except BaseException as e:
        manifest["state"] = "failed" if not isinstance(e, KeyboardInterrupt) else "stopped"
        manifest["error"] = repr(e)
        raise
    finally:
        manifest.update(counts)
        manifest["finished_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        manifest["seconds"] = round(time.time() - t_start, 1)
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    el = time.time() - t_start
    print(f"[gen] done in {el:.0f}s ({count / el:.1f} slots/s, {counts['written'] / el:.1f} images/s): {counts}", flush=True)


if __name__ == "__main__":
    main()
