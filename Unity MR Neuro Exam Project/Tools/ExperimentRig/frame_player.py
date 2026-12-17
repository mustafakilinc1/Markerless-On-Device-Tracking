"""Fullscreen player for `real` playlist items (SPEC sections 5 and 6) with display_log.csv.

  python frame_player.py --playlist pl.json --out display_log.csv                (fullscreen)
  python frame_player.py --playlist pl.json --out display_log.csv --windowed --size 1280x720
  python frame_player.py --playlist pl.json --preview-s 3     (first item only, no log: preflight view)

Esc aborts cleanly: the log gets an `end` row with src_path=aborted. Frames are composed (image
letterbox, markers, label, 16-bit code) in a background thread ahead of time, so a change on screen
is one blit + flip; pc_utc_ns is taken right after flip() returns with vsync on.
"""
import argparse
import csv
import ctypes
import os
import queue
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
# The default Direct3D renderer presented an all-black window on the MCK laptop (2026-12-07);
# OpenGL draws correctly. Override with SDL_RENDER_DRIVER if needed.
os.environ.setdefault("SDL_RENDER_DRIVER", "opengl")
import cv2
import numpy as np
import pygame

from rig import layout as L
from rig.common import DISPLAY_LOG_FIELDS, RIG_DIR, now_ns
from rig.playlist import KP_NAMES, load_playlist, read_label_gt, sync_sequence

FLIP_LEAD_S = 0.008      # call flip() this long before the deadline so it lands on the right vblank


class Abort(Exception):
    pass


def ensure_marker_assets():
    out = RIG_DIR / "assets"
    out.mkdir(exist_ok=True)
    for i in L.MARKER_IDS:
        p = out / f"aruco_4x4_50_id{i}.png"
        if not p.exists():
            cv2.imwrite(str(p), L.marker_tile(i, 400))


def gray_surface(arr):
    rgb = np.ascontiguousarray(np.dstack([arr, arr, arr]))
    return pygame.image.frombuffer(rgb.tobytes(), (arr.shape[1], arr.shape[0]), "RGB")


class Composer:
    """Builds the full-screen Surface for one item (called from the prefetch thread)."""

    def __init__(self, W, H):
        self.W, self.H = W, H
        self.font_name = pygame.font.match_font("consolas,dejavusansmono,couriernew,arial") or None
        tile = int(round(L.MARKER_TILE * H))
        self.markers = [gray_surface(L.marker_tile(i, tile)) for i in L.MARKER_IDS]

    def font_fit(self, text, max_w, max_h):
        size = max(8, int(max_h * 0.72))
        while True:
            f = pygame.font.Font(self.font_name, size)
            surf = f.render(text, True, (255, 255, 255))
            if surf.get_width() <= max_w or size <= 8:
                return surf
            size -= 1

    def frame(self, item, seq, planned_ns):
        W, H = self.W, self.H
        bgr = cv2.imread(item["image"], cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(item["image"])
        ih, iw = bgr.shape[:2]
        lay = L.compute_layout(W, H, iw, ih)
        x, y, w, h = lay["img_rect"]
        interp = cv2.INTER_AREA if w < iw else cv2.INTER_LINEAR
        rgb = cv2.cvtColor(cv2.resize(bgr, (w, h), interpolation=interp), cv2.COLOR_BGR2RGB)
        surf = pygame.Surface((W, H)).convert()
        surf.fill((0, 0, 0))
        surf.blit(pygame.image.frombuffer(rgb.tobytes(), (w, h), "RGB"), (x, y))
        for m, r in zip(self.markers, lay["marker_rects"]):
            surf.blit(m, (r[0], r[1]))
        shown = datetime.fromtimestamp(planned_ns / 1e9, tz=timezone.utc).strftime("%H:%M:%S.%f")[:-3]
        text = L.label_text(seq, item["id"], item.get("_gt_angle"), item["source"], shown)
        tx, ty, tw, th = lay["text_rect"]
        ts = self.font_fit(text, tw, th)
        surf.blit(ts, (tx, ty + (th - ts.get_height()) // 2))
        # code strip (gray) + cells
        c, pitch = lay["code_cell"], lay["code_pitch"]
        pad = (pitch - c) / 2
        strip = pygame.Rect(int(lay["code_x0"] - pad), int(lay["code_yc"] - c / 2 - pad),
                            int(L.CODE_CELLS * pitch + pad), int(c + 2 * pad))
        pygame.draw.rect(surf, (128, 128, 128), strip)
        for i, b in enumerate(L.code_bits(seq)):
            cx, cy = L.code_cell_centers(lay)[i]
            pygame.draw.rect(surf, (255, 255, 255) if b else (0, 0, 0),
                             pygame.Rect(int(cx - c / 2), int(cy - c / 2), int(round(c)), int(round(c))))
        return surf, lay


class Logger:
    def __init__(self, path):
        self.f = open(path, "w", newline="", encoding="utf-8") if path else None
        self.w = csv.DictWriter(self.f, fieldnames=DISPLAY_LOG_FIELDS) if self.f else None
        if self.w:
            self.w.writeheader()

    def row(self, **kw):
        if self.w:
            self.w.writerow({k: kw.get(k, "") for k in DISPLAY_LOG_FIELDS})
            self.f.flush()

    def close(self):
        if self.f:
            self.f.close()


def item_gt(item, lay):
    """GT for a real item mapped through the image rect to screen px."""
    ang, kps, (lw, lh) = read_label_gt(item["label"]) if item.get("label") else (None, {}, (None, None))
    x, y, w, h = lay["img_rect"]
    out = {"gt_angle_deg": "" if ang is None else f"{ang:.4f}"}
    for name, key in zip(KP_NAMES, ("tip", "mid", "hinge")):
        if name in kps and lw and lh:
            px, py = kps[name]
            out[f"gt_{key}_x"], out[f"gt_{key}_y"] = f"{x + px * w / lw:.2f}", f"{y + py * h / lh:.2f}"
    return out


class Player:
    def __init__(self, W, H, flags, display, log_path):
        self.W, self.H = W, H
        self.screen = pygame.display.set_mode((W, H), flags, display=display, vsync=1)
        pygame.mouse.set_visible(False)
        self.log = Logger(log_path)
        self.black = pygame.Surface((W, H)).convert()
        self.black.fill((0, 0, 0))
        self.white = pygame.Surface((W, H)).convert()
        self.white.fill((255, 255, 255))
        self.last_flip = time.perf_counter()
        self.arm_surf = None

    def check_abort(self):
        for e in pygame.event.get():
            if e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE):
                raise Abort()

    def wait_until(self, deadline):
        while True:
            self.check_abort()
            rem = deadline - time.perf_counter()
            if rem <= 0:
                return
            time.sleep(min(rem, 0.004))

    def present(self, surf, hold_s, **row):
        """Wait for the previous hold, blit + flip, log, return (flip perf time)."""
        self.screen.blit(surf, (0, 0))
        pygame.display.flip()
        t_ns = now_ns()
        self.last_flip = time.perf_counter()
        self.log.row(pc_utc_ns=t_ns, hold_ms=int(hold_s * 1000), screen_w=self.W, screen_h=self.H, **row)
        return self.last_flip

    def hold(self, hold_s):
        """Sleep until just before the next change is due."""
        self.wait_until(self.last_flip + hold_s - FLIP_LEAD_S)

    def burst(self, sync, which, seq):
        # style "flash": full-screen white/black. style "arm": a fixed ARM image / black (for the
        # detection-signal sync used when the camera mode has no per-frame luma).
        hi = self.arm_surf if (sync.get("style") == "arm" and self.arm_surf is not None) else self.white
        for level, ms in sync_sequence(sync, which):
            self.present(hi if level else self.black, ms / 1000.0, seq=seq,
                         item_id=f"sync_{which}", source="sync", event="blink", level=level)
            self.hold(ms / 1000.0)


def prefetch(items, composer, q, t0_ns, default_hold_ms, stop):
    planned = t0_ns
    for seq, item in enumerate(items, start=1):
        if stop.is_set():
            break
        try:
            if item.get("label"):
                ang = read_label_gt(item["label"])[0]
                item["_gt_angle"] = None if ang is None else float(ang)
            surf, lay = composer.frame(item, seq, planned)
            q.put((seq, item, surf, lay, None))
        except Exception as e:   # surface the failure in the main loop
            q.put((seq, item, None, None, e))
        planned += int(item.get("hold_ms", default_hold_ms) * 1e6)
    q.put(None)


def run(a):
    if sys.platform == "win32":
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass
    ensure_marker_assets()
    pl = load_playlist(a.playlist)
    items = [dict(i) for i in pl["items"] if i.get("source") == "real"]
    skipped = len(pl["items"]) - len(items)
    if skipped:
        print(f"[player] skipping {skipped} non-real items (Unity display plays those)")
    if a.limit:
        items = items[:a.limit]
    pygame.init()
    pygame.font.init()
    sizes = pygame.display.get_desktop_sizes()
    idx = min(a.screen_index, len(sizes) - 1)
    if a.windowed:
        W, H = (int(v) for v in a.size.lower().split("x"))
        flags = pygame.SCALED
    else:
        W, H = sizes[idx]
        flags = pygame.FULLSCREEN | pygame.SCALED
    sync = pl["sync"]
    log_path = None if a.preview_s else a.out
    player = Player(W, H, flags, idx, log_path)
    composer = Composer(W, H)
    dflt = pl["default_hold_ms"]
    if a.preview_s:
        items = items[:1]
        q = queue.Queue()
        prefetch(items, composer, q, now_ns(), dflt, threading.Event())
        seq, item, surf, lay, err = q.get()
        if err:
            raise err
        if a.save_frame:
            pygame.image.save(surf, a.save_frame)
        player.present(surf, a.preview_s, seq=0, item_id=item["id"], source="preview", event="show")
        # Keep re-presenting: a single flip right after a fullscreen set_mode can be lost
        # (window not exposed yet), which left the aim target black.
        t_end = time.perf_counter() + a.preview_s
        try:
            while time.perf_counter() < t_end:
                player.check_abort()
                player.screen.blit(surf, (0, 0))
                pygame.display.flip()
                time.sleep(0.1)
        except Abort:
            pass
        pygame.quit()
        return 0

    burst_ms = lambda w: sum(ms for _, ms in sync_sequence(sync, w)) if sync.get("start" if w == "start" else "end") else 0
    lead_ms = 600 + burst_ms("start") + 500
    q = queue.Queue(maxsize=4)
    stop = threading.Event()
    th = threading.Thread(target=prefetch, args=(items, composer, q, now_ns() + int(lead_ms * 1e6), dflt, stop),
                          daemon=True)
    th.start()
    seq = 0
    aborted = False
    if sync.get("style") == "arm" and items:
        player.arm_surf = composer.frame(items[0], 0, now_ns())[0]
    try:
        player.present(player.black, 0.6, seq=0, item_id="start", source="sync", event="start", level=0)
        player.hold(0.6)
        if sync.get("start"):
            player.burst(sync, "start", 0)
        player.present(player.black, 0.5, seq=0, item_id="sync_start", source="sync", event="blink", level=0)
        player.hold(0.5)
        while True:
            got = q.get()
            if got is None:
                break
            seq, item, surf, lay, err = got
            if err:
                print(f"[player] item {item['id']} failed to load: {err}", file=sys.stderr)
                continue
            hold_s = item.get("hold_ms", dflt) / 1000.0
            gt = item_gt(item, lay)
            x, y, w, h = lay["img_rect"]
            player.present(surf, hold_s, seq=seq, item_id=item["id"], source="real", event="show",
                           img_x=x, img_y=y, img_w=w, img_h=h, src_path=item["image"], **gt)
            player.hold(hold_s)
        if sync.get("end"):
            player.burst(sync, "end", seq)
    except Abort:
        aborted = True
        print("[player] aborted with Esc")
    finally:
        stop.set()
        try:
            while True:
                q.get_nowait()
        except queue.Empty:
            pass
        try:
            player.present(player.black, 0.5, seq=seq, item_id="end", source="sync", event="end", level=0,
                           src_path="aborted" if aborted else "")
            if not aborted:
                player.hold(0.5)
        except Exception:
            pass
        player.log.close()
        pygame.quit()
    return 1 if aborted else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--playlist", required=True)
    ap.add_argument("--out", default="display_log.csv")
    ap.add_argument("--windowed", action="store_true")
    ap.add_argument("--size", default="1280x720", help="window size for --windowed")
    ap.add_argument("--screen-index", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0, help="play only the first N items")
    ap.add_argument("--save-frame", help="with --preview-s: also save the composed frame as an image")
    ap.add_argument("--preview-s", type=float, default=0, help="show the first item for N s, no log")
    sys.exit(run(ap.parse_args()))


if __name__ == "__main__":
    main()
