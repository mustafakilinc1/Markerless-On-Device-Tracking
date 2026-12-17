"""Camera sensor->app lag probe: launch the experiment app with a given camera config, hold a real
frame on screen, and summarize the app's own 5 s logcat windows ([CamDirect] for Camera2 mode 3,
[CamLag] for the MRUK path). Much faster than a full run when only camera lag matters.

  py lagprobe.py --name mruk_base --camdirect none
  py lagprobe.py --name d3_plain --camdirect "3 fps=60"
  py lagprobe.py --name d3_exp3 --camdirect "3 fps=60 exp=3 iso=1600" --model ft_018
Results: ExperimentRuns/_lagprobe/<stamp>_<name>.log and ExperimentRuns/_lagprobe/ledger.csv.
"""
import argparse
import csv
import re
import statistics as st
import subprocess
import sys
import time
from datetime import datetime

from rig.adb import Adb
from rig.bridge import BridgeClient, parse_override
from rig.common import BRIDGE_PORT, EXPERIMENT_APP_ID, RIG_DIR, RUNS_DIR

PY = sys.executable
NUM = r"([-\d.]+)"


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def parse(lines):
    d = {"cd_fps": [], "cd_lag": [], "cd_min": [], "cd_max": [], "cd_exp": [], "cd_call": [],
         "cl_cam": [], "cl_app": [], "cl_lag": [], "cl_min": [], "cl_max": [], "cl_phase": []}
    for s in lines:
        if "[CamDirect]" in s and "lag avg" in s:
            m = re.search(r"fps=" + NUM + r".*lag avg/min/max=" + NUM + "/" + NUM + "/" + NUM, s)
            if m:
                for k, v in zip(("cd_fps", "cd_lag", "cd_min", "cd_max"), m.groups()):
                    d[k].append(float(v))
            m = re.search(r"exp avg/min/max=" + NUM, s)
            if m: d["cd_exp"].append(float(m.group(1)))
            m = re.search(r"callMs avg/max=" + NUM, s)
            if m: d["cd_call"].append(float(m.group(1)))
        elif "[CamLag] mode=" in s:
            m = re.search(r"cam=" + NUM + r"fps app=" + NUM + r"fps.*lag@notice avg=" + NUM + " min=" + NUM
                          + " max=" + NUM + r".*phaseInFrame avg=" + NUM, s)
            if m and float(m.group(1)) > 0:
                for k, v in zip(("cl_cam", "cl_app", "cl_lag", "cl_min", "cl_max", "cl_phase"), m.groups()):
                    d[k].append(float(v))
    return d


def summarize(d):
    out = {}
    for k, v in d.items():
        if not v:
            continue
        out[k] = min(v) if k.endswith("_min") else max(v) if k.endswith("_max") else st.median(v)
    out["windows"] = max(len(d["cd_lag"]), len(d["cl_lag"]))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--name", required=True)
    ap.add_argument("--camdirect", default="none", help='camdirect.txt line, or "none" (MRUK path)')
    ap.add_argument("--camfps", type=int, default=None, help="camfps.txt (MRUK MaxFramerate)")
    ap.add_argument("--camlag", default=None, help="camlag_mode.txt: 0/1/2/ab")
    ap.add_argument("--model", default="ft_018")
    ap.add_argument("--set", action="append", default=[], help="Type.member=value over the bridge")
    ap.add_argument("--warmup", type=float, default=15)
    ap.add_argument("--seconds", type=float, default=40)
    ap.add_argument("--playlist", default=str(RIG_DIR / "playlists" / "real_v004_s200.json"))
    ap.add_argument("--java", default=None, help='camdirect_java.txt, e.g. "imgs=6 copy=1"')
    ap.add_argument("--vision", default="on", choices=["on", "off"])
    ap.add_argument("--notes", default="")
    a = ap.parse_args()

    out = RUNS_DIR / "_lagprobe"
    out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    adb = Adb()
    adb.resolve_serial()
    adb.wake(); adb.prox_close(); adb.clear_guardian()
    adb.stop_other_apps(EXPERIMENT_APP_ID)
    adb.stop(EXPERIMENT_APP_ID)
    adb.grant_permissions(EXPERIMENT_APP_ID)
    adb.setup_camera_mode("mruk", EXPERIMENT_APP_ID)  # clears camdirect/camfps
    fd = adb.files_dir(EXPERIMENT_APP_ID)
    if a.camdirect.lower() != "none":
        adb.shell(f"echo '{a.camdirect}' > {fd}/camdirect.txt")
    if a.camfps:
        adb.shell(f"echo {a.camfps} > {fd}/camfps.txt")
    adb.shell(f"rm -f {fd}/camlag_mode.txt {fd}/camdirect_java.txt")
    if a.java:
        adb.shell(f"echo '{a.java}' > {fd}/camdirect_java.txt")
    if a.camlag is not None:
        adb.shell(f"echo {a.camlag} > {fd}/camlag_mode.txt")
    adb.setup_model(a.model, EXPERIMENT_APP_ID)
    adb.run("logcat", "-c")
    adb.start(EXPERIMENT_APP_ID)
    adb.forward(BRIDGE_PORT)
    bridge = BridgeClient(port=BRIDGE_PORT)
    bridge.on_reconnect = lambda: adb.forward(BRIDGE_PORT)
    st0 = bridge.wait_status(90)
    log("app up:", st0.get("session_id"))
    log("vision:", bridge.vision(a.vision == "on").get("vision"))
    for s in a.set:
        k, v = parse_override(s)
        log("set", k, v, bridge.set(k, v))
    proc = subprocess.Popen([PY, str(RIG_DIR / "frame_player.py"), "--playlist", a.playlist,
                             "--preview-s", str(a.warmup + a.seconds + 10)])
    try:
        time.sleep(a.warmup)
        t0 = time.time()
        time.sleep(a.seconds)
        stat = bridge.status()
        raw = adb.run("logcat", "-d", "-s", "Unity:*", timeout=60)
        text = raw if isinstance(raw, str) else getattr(raw, "stdout", "") or ""
    finally:
        if proc.poll() is None:
            proc.terminate()
    lines = text.splitlines()
    if a.java and "frames=1" in a.java:
        adb.pull(f"{fd}/camdirect_frames.csv", out / f"{stamp}_{a.name}_frames.csv")
    (out / f"{stamp}_{a.name}.log").write_text("\n".join(l for l in lines if "[Cam" in l or "[TrackingPerf]" in l or "backend" in l.lower()),
                                               encoding="utf-8")
    # only windows logged after warmup: keep the last N windows that fit in the measure span
    keep = max(1, int(a.seconds // 5))
    d = parse(lines)
    d = {k: v[-keep:] for k, v in d.items()}
    s = summarize(d)
    s.update({"backend": stat.get("backend"), "status_fps": stat.get("fps")})
    log("SUMMARY", a.name, {k: (round(v, 2) if isinstance(v, float) else v) for k, v in s.items()})
    led = out / "ledger.csv"
    cols = ["stamp", "name", "camdirect", "camfps", "camlag", "model", "sets", "windows",
            "cd_fps", "cd_lag", "cd_min", "cd_max", "cd_exp", "cd_call",
            "cl_cam", "cl_app", "cl_lag", "cl_min", "cl_max", "cl_phase", "backend", "notes"]
    new = not led.exists()
    with led.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        if new:
            w.writeheader()
        row = {"stamp": stamp, "name": a.name, "camdirect": a.camdirect, "camfps": a.camfps, "camlag": a.camlag,
               "model": a.model, "sets": ";".join(([f"java={a.java}"] if a.java else []) + a.set + ([] if a.vision == "on" else ["vision=off"])), "notes": a.notes}
        row.update({k: (f"{v:.2f}" if isinstance(v, float) else v) for k, v in s.items()})
        w.writerow(row)


if __name__ == "__main__":
    main()
