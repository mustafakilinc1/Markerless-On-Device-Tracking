"""Orchestrator (SPEC sections 7 and 9): device prep -> sync -> play -> pull -> analyze -> ledger.

Real headset, Python display:
  python run_experiment.py --camera-mode production --name v003_ft016 --playlist pl.json --condition 2 --set TrackedCrop.enabled=true
Unity display (Editor Play mode with the Arm Display scene listening on 47812):
  python run_experiment.py --name sim --playlist sim.json --display unity
No device (mock bridge + synthetic headset session with known truth):
  python run_experiment.py --name mocktest --playlist pl.json --mock --windowed
App already running, skip install/launch:  --no-device-app
"""
import argparse
import json
import shutil
import socket
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

from rig import analysis, clocksync
from rig.adb import Adb
from rig.bridge import BridgeClient, BridgeError, parse_override
from rig.common import (BRIDGE_PORT, DISPLAY_PORT, EXPERIMENT_APP_ID, RIG_DIR, RUNS_DIR, git_info, now_ns,
                        sha256_file, write_json)
from rig.playlist import load_playlist, sync_sequence

PY = sys.executable


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def estimated_duration_s(pl):
    s = pl["sync"]
    t = 2.0
    for w in ("start", "end"):
        if s.get(w):
            t += sum(ms for _, ms in sync_sequence(s, w)) / 1000
    for it in pl["items"]:
        if it.get("source") == "sim_sweep":
            t += abs(it["to_deg"] - it["from_deg"]) / max(it.get("deg_per_s", 30), 1e-6)
        else:
            t += it.get("hold_ms", pl["default_hold_ms"]) / 1000
    return t


def unity_call(port, req, timeout=10.0):
    with socket.create_connection(("127.0.0.1", port), timeout=timeout) as s:
        s.sendall((json.dumps(req) + "\n").encode())
        buf = b""
        while b"\n" not in buf:
            chunk = s.recv(65536)
            if not chunk:
                break
            buf += chunk
    return json.loads(buf.split(b"\n")[0] or b"{}")


def play_python(a, playlist, display_log, bridge):
    cmd = [PY, str(RIG_DIR / "frame_player.py"), "--playlist", str(playlist), "--out", str(display_log),
           "--screen-index", str(a.screen_index)]
    if a.windowed:
        cmd += ["--windowed", "--size", a.size]
    if a.player_limit:
        cmd += ["--limit", str(a.player_limit)]
    rc = subprocess.run(cmd).returncode
    if rc != 0:
        raise RuntimeError(f"frame_player exited with {rc} (aborted?)")


def play_unity(a, playlist, display_log, timeout_s):
    r = unity_call(a.unity_port, {"cmd": "play", "playlist": str(playlist), "display_log": str(display_log)})
    log("unity display:", r)
    t_end = time.time() + timeout_s
    while time.time() < t_end:
        st = unity_call(a.unity_port, {"cmd": "status"})
        if st.get("state") == "done":
            return
        if st.get("state") == "error" or st.get("ok") is False:
            raise RuntimeError(f"unity display error: {st}")
        time.sleep(0.5)
    raise RuntimeError("unity display did not finish in time")


def wait_running(bridge, secs=40):
    """After launch the app can sit paused behind a Guardian dialog: require the frame counter to advance."""
    t_end = time.time() + secs
    last = None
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


def preflight(a, bridge, adb, run_dir, playlist, mock, session_dir):
    """Show the first item for a few seconds and pull a headset snapshot of it."""
    proc = None
    if a.display == "python":
        cmd = [PY, str(RIG_DIR / "frame_player.py"), "--playlist", str(playlist), "--preview-s", "4",
               "--screen-index", str(a.screen_index)]
        if a.windowed:
            cmd += ["--windowed", "--size", a.size]
        proc = subprocess.Popen(cmd)
        time.sleep(1.5)
    try:
        r = bridge.snapshot(max_width=960)
        dst = run_dir / ("preflight" + Path(r["path"]).suffix)
        if mock:
            shutil.copy(r["path"], dst)
        else:
            adb.pull(r["path"], dst)
        log("preflight snapshot ->", dst)
    except Exception as e:
        log("preflight snapshot failed:", e)
    if proc:
        proc.wait()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--name", required=True)
    ap.add_argument("--playlist", required=True)
    ap.add_argument("--display", choices=["python", "unity"], default="python")
    ap.add_argument("--condition", help="TrackingSessionConditions label or index")
    ap.add_argument("--tracked-crop", choices=["on", "off"])
    ap.add_argument("--set", action="append", default=[], metavar="Type.member=value")
    ap.add_argument("--apk", help="experiment APK (sha256 recorded; installed with --install)")
    ap.add_argument("--install", action="store_true")
    ap.add_argument("--app-id", default=EXPERIMENT_APP_ID)
    ap.add_argument("--serial")
    ap.add_argument("--camera-mode", choices=["production", "direct", "mruk"], default="production",
                    help="production = copy the vpatient app's camdirect.txt/camdirect_calib.json/camfps.txt; "
                         "direct = fixed mode-3 line; mruk = remove camdirect.txt (default MRUK camera path)")
    ap.add_argument("--model", choices=["ft_016", "ft_017", "ft_018"],
                    help="model for this run: written to files/model_select.txt before launch (runtime switching "
                         "is not supported in camdirect mode 3); omitted = remove it, the scene's default model")
    ap.add_argument("--vision", choices=["on", "off"], default="on", help="Start Vision Tracking before the run")
    ap.add_argument("--mock", action="store_true", help="in-process mock bridge + synthetic session, no device")
    ap.add_argument("--no-device-app", action="store_true", help="do not install/launch; app already running")
    ap.add_argument("--port", type=int, default=BRIDGE_PORT)
    ap.add_argument("--unity-port", type=int, default=DISPLAY_PORT)
    ap.add_argument("--windowed", action="store_true")
    ap.add_argument("--size", default="1280x720")
    ap.add_argument("--screen-index", type=int, default=0)
    ap.add_argument("--player-limit", type=int, default=0)
    ap.add_argument("--sync-n", type=int, default=300)
    ap.add_argument("--guard-ms", type=float, default=60)
    ap.add_argument("--settle-ms", type=float, default=250)
    ap.add_argument("--baseline")
    ap.add_argument("--notes", default="")
    ap.add_argument("--runs-dir", default=str(RUNS_DIR))
    ap.add_argument("--dump-every-n", type=int, default=0)
    ap.add_argument("--keep-awake", action="store_true", help="do not send automation_disable at the end")
    ap.add_argument("--mock-d2c-ms", type=float, default=83.0)
    ap.add_argument("--mock-bias", type=float, default=3.0)
    a = ap.parse_args()

    run_id = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{a.name}"
    run_dir = Path(a.runs_dir) / run_id
    run_dir.mkdir(parents=True)
    playlist = run_dir / "playlist.json"
    shutil.copy(a.playlist, playlist)
    pl = load_playlist(playlist)
    display_log = run_dir / "display_log.csv"
    overrides = dict(parse_override(s) for s in a.set)
    adb = Adb(a.serial)
    mock = a.mock
    run = {"run_id": run_id, "args": vars(a), "playlist": {"name": pl.get("name"), "n_items": len(pl["items"])},
           "git": git_info(), "display": a.display, "overrides": overrides, "condition": a.condition or "",
           "app_id": a.app_id, "mock": mock, "started_pc_utc_ns": now_ns()}
    if a.apk:
        run["apk"] = {"path": str(a.apk), "sha256": sha256_file(a.apk)}
    write_json(run_dir / "run.json", run)
    log("run dir", run_dir)

    srv = None
    use_adb = not mock
    try:
        if mock:
            sys.path.insert(0, str(RIG_DIR / "tests"))
            import mock_bridge
            srv = mock_bridge.start(a.port, run_dir / "_mock_device_session")
            run["serial"] = "mock"
        else:
            run["serial"] = adb.resolve_serial()
            adb.wake()
            adb.prox_close()
            adb.clear_guardian()
            if not a.no_device_app:
                run["stopped_other_apps"] = adb.stop_other_apps(a.app_id)
                adb.stop(a.app_id)
                if a.install:
                    if not a.apk:
                        raise SystemExit("--install needs --apk")
                    log("installing", a.apk)
                    adb.install(a.apk)
                run["permissions"] = adb.grant_permissions(a.app_id)
                run["camera"] = adb.setup_camera_mode(a.camera_mode, a.app_id)
                log("camera mode", a.camera_mode, run["camera"]["files"].get("camdirect.txt"))
                run["model_select"] = adb.setup_model(a.model, a.app_id)
                log("model_select.txt", run["model_select"] or "(none: scene default)")
                log("start app")
                adb.start(a.app_id)
                adb.forward(a.port)
            else:
                adb.forward(a.port)
            run["siblings_running"] = adb.running_siblings(a.app_id)
            if run["siblings_running"]:
                log("WARNING sibling apps still running:", run["siblings_running"])
        bridge = BridgeClient(port=a.port)
        if not mock:
            bridge.on_reconnect = lambda: (log("bridge connection lost; re-forwarding"), adb.forward(a.port))
        st = bridge.wait_status(90)
        run["status_before"] = st
        run["app_id"] = st.get("app_id", a.app_id)
        session_dir = st["session_dir"]
        if not mock:
            for attempt in range(3):
                if wait_running(bridge, 25):
                    break
                log("app not advancing frames (paused?); clearing Guardian dialog, attempt", attempt + 1)
                adb.clear_guardian()
                adb.shell("input keyevent KEYCODE_ENTER")
            else:
                raise RuntimeError("app is paused (frame counter not advancing); is the Guardian dialog up?")
        log("bridge up: session", st.get("session_id"), "condition", st.get("condition"))
        if a.model and not mock:
            # Sentis serves first; wait for the model's qinfer session (every model has a qinfer export).
            deadline = time.time() + 45
            while True:
                backend = (bridge.status() or {}).get("backend") or ""
                if ("+" + a.model) in backend and backend.startswith("qinfer"):
                    break
                if time.time() > deadline:
                    raise RuntimeError(f"model {a.model} not active; backend={backend!r}")
                time.sleep(1.0)
            log("backend", backend)
            run["backend"] = backend
        run["model"] = a.model or ""

        log("clock sync (pre)")
        sync = clocksync.measure_all(adb.serial if use_adb else None, bridge, a.sync_n, use_adb=use_adb)
        write_json(run_dir / "clock_sync_pre.json", sync)
        log("  offsets ms:", {k: round(v["offset_ns"] / 1e6, 3) for k, v in sync["methods"].items()},
            "disagreement", sync["disagreement_ms"])

        # conditions / overrides
        if a.condition is not None:
            run["condition_reply"] = (bridge.set_condition(index=int(a.condition)) if a.condition.isdigit()
                                      else bridge.set_condition(label=a.condition))
        if a.tracked_crop:
            bridge.set_tracked_crop(a.tracked_crop == "on")
        sets = {}
        for tgt, val in overrides.items():
            try:
                prev = bridge.get(tgt).get("value")
            except BridgeError:
                prev = None
            sets[tgt] = {"previous": prev, "value": bridge.set(tgt, val).get("value")}
        run["set_replies"] = sets
        bridge.luma(True)
        run["vision_reply"] = bridge.vision(a.vision == "on")
        time.sleep(2.0)
        if a.dump_every_n:
            bridge.dump(a.dump_every_n)
        bridge.mark(f"experiment_start {run_id}")
        preflight(a, bridge, adb, run_dir, playlist, mock, session_dir)

        log("playing", a.display, f"(~{estimated_duration_s(pl):.0f} s)")
        run["play_start_pc_utc_ns"] = now_ns()
        if a.display == "python":
            play_python(a, playlist, display_log, bridge)
        else:
            play_unity(a, playlist, display_log, estimated_duration_s(pl) * 1.5 + 120)
        run["play_end_pc_utc_ns"] = now_ns()
        bridge.mark(f"experiment_end {run_id}")
        if mock:
            r = bridge.call("mock_generate", display_log=str(display_log), d2c_ms=a.mock_d2c_ms,
                            bias=a.mock_bias)
            run["mock_truth"] = r["truth"]
        time.sleep(0.5)
        bridge.luma(False)
        bridge.flush()

        log("clock sync (post)")
        sync2 = clocksync.measure_all(adb.serial if use_adb else None, bridge, a.sync_n, use_adb=use_adb)
        write_json(run_dir / "clock_sync_post.json", sync2)
        run["status_after"] = bridge.status()

        log("pull session", session_dir)
        if mock:
            shutil.copytree(session_dir, run_dir / "headset")
            shutil.rmtree(session_dir, ignore_errors=True)
        else:
            adb.pull(session_dir, run_dir / "headset")
        bridge.close()
    finally:
        run["ended_pc_utc_ns"] = now_ns()
        write_json(run_dir / "run.json", run)
        if use_adb and not a.keep_awake:
            try:
                adb.automation_disable()
            except Exception:
                pass
        if srv:
            srv.shutdown()

    log("analysis")
    m = analysis.analyze(run_dir, a.guard_ms, a.settle_ms, baseline=a.baseline, ledger=True, notes=a.notes)
    run["analysis_flags"] = m["flags"]
    write_json(run_dir / "run.json", run)
    o = m["overall"]
    print("\n==== RESULT", run_id, "====")
    print(f"items {o['items_shown']}, detection rate {o['detection_rate']}, angle error {o['angle_error']}")
    print("display_to_capture:", m["display_to_capture"])
    if mock:
        print("mock truth:", run["mock_truth"])
    for f in m["flags"]:
        print("!!! FLAG:", f)
    print("report:", run_dir / "analysis" / "report.md")
    sys.exit(2 if any("SCREEN NOT IN VIEW" in f for f in m["flags"]) else 0)


if __name__ == "__main__":
    main()
