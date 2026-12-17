"""Aim helper: launch the experiment app, hold a target frame on screen, and report what the headset sees.

Shows the first item of a playlist fullscreen (same layout as a run: ArUco tiles at the 4 screen corners) and
pulls a headset snapshot every few seconds, counting the corner markers found in it. Aim the headset until it
reports 4/4 markers with a large screen fraction; it stops by itself once that holds for --lock-n snapshots.

  py aim.py                                  # launch (full device prep) + aim, production camera mode
  py aim.py --no-launch                      # app already running
Latest snapshot: ExperimentRuns/_aim/latest.png (each one also kept as aim_NNN.png).
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from rig.adb import Adb
from rig.bridge import BridgeClient
from rig.common import BRIDGE_PORT, EXPERIMENT_APP_ID, RIG_DIR, RUNS_DIR

PY = sys.executable


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def wait_running(bridge, secs):
    t_end, last = time.time() + secs, None
    while time.time() < t_end:
        try:
            f = bridge.ping().get("app_frame")
        except Exception:
            f = None
        if last is not None and f is not None and f > last + 5:
            return True
        last = f if f is not None else last
        time.sleep(1.0)
    return False


def find_markers(path):
    img = cv2.imread(str(path))
    if img is None:
        return None, 0.0, None
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50),
                                  cv2.aruco.DetectorParameters())
    corners, ids, _ = det.detectMarkers(gray)
    found = sorted(int(i) for i in ids.flatten() if 0 <= i <= 3) if ids is not None else []
    frac = 0.0
    if corners:
        pts = np.concatenate([c.reshape(-1, 2) for c in corners]).astype(np.float32)
        if len(found) >= 3:
            frac = cv2.contourArea(cv2.convexHull(pts)) / float(img.shape[0] * img.shape[1])
    return found, frac, float(gray.mean())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--playlist", default=str(RIG_DIR / "playlists" / "first_real.json"))
    ap.add_argument("--seconds", type=float, default=300, help="max time to hold the target on screen")
    ap.add_argument("--interval", type=float, default=2.0)
    ap.add_argument("--lock-n", type=int, default=3, help="stop after N consecutive 4/4 snapshots (0 = never)")
    ap.add_argument("--camera-mode", default="production", choices=["production", "direct", "mruk"])
    ap.add_argument("--no-launch", action="store_true")
    ap.add_argument("--no-display", action="store_true", help="do not show the target frame")
    ap.add_argument("--screen-index", type=int, default=0)
    ap.add_argument("--port", type=int, default=BRIDGE_PORT)
    a = ap.parse_args()

    out = RUNS_DIR / "_aim"
    out.mkdir(parents=True, exist_ok=True)
    adb = Adb()
    adb.resolve_serial()
    adb.wake()
    adb.prox_close()
    adb.clear_guardian()
    if not a.no_launch:
        log("stopped other apps:", adb.stop_other_apps(EXPERIMENT_APP_ID))
        adb.stop(EXPERIMENT_APP_ID)
        adb.grant_permissions(EXPERIMENT_APP_ID)
        cam = adb.setup_camera_mode(a.camera_mode, EXPERIMENT_APP_ID)
        log("camera mode", a.camera_mode, cam["files"].get("camdirect.txt"))
        adb.start(EXPERIMENT_APP_ID)
    adb.forward(a.port)

    bridge = BridgeClient(port=a.port)
    bridge.on_reconnect = lambda: adb.forward(a.port)
    st = bridge.wait_status(90)
    log("app up:", st.get("scene"), "session", st.get("session_id"))
    if not wait_running(bridge, 25):
        log("app looks paused (Guardian?) - clearing")
        adb.clear_guardian()
        adb.shell("input keyevent KEYCODE_ENTER")
        if not wait_running(bridge, 25):
            log("WARNING: frame counter still not advancing")
    log("vision:", bridge.vision(True).get("vision"))

    proc = None
    if not a.no_display:
        proc = subprocess.Popen([PY, str(RIG_DIR / "frame_player.py"), "--playlist", a.playlist,
                                 "--preview-s", str(a.seconds), "--screen-index", str(a.screen_index)])
        time.sleep(1.5)

    n, streak, t_end = 0, 0, time.time() + a.seconds
    try:
        while time.time() < t_end and (proc is None or proc.poll() is None):
            try:
                r = bridge.snapshot(max_width=960)
                dst = out / f"aim_{n:03d}{Path(r['path']).suffix}"
                adb.pull(r["path"], dst)
                (out / f"latest{dst.suffix}").write_bytes(dst.read_bytes())
                found, frac, mean = find_markers(dst)
                s = bridge.status()
                last = s.get("last_detection") or {}
                log(f"snap {n:03d}: markers {len(found or [])}/4 {found}  screen {frac:5.1%} of image  "
                    f"mean {mean:5.1f}  cam fps {s.get('fps')}  det {s.get('detections')}  "
                    f"angle {last.get('angle_deg')}")
                streak = streak + 1 if found is not None and len(found) == 4 else 0
                n += 1
                if a.lock_n and streak >= a.lock_n:
                    log(f"LOCKED: 4/4 markers in {streak} consecutive snapshots - keep the headset where it is.")
                    break
            except Exception as e:
                log("snapshot failed:", e)
            time.sleep(a.interval)
    finally:
        if proc and proc.poll() is None:
            proc.terminate()
    log("latest snapshot:", out / "latest.png")


if __name__ == "__main__":
    main()
