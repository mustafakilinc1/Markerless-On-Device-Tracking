"""Mock headset bridge (SPEC section 3) for testing the client and orchestrator without a device.

  python tests/mock_bridge.py --port 47811 --session-dir <local dir> [--offset-ms 2439]

dev_utc_ns = PC time + offset (a fixed, known offset). Extra non-spec command `mock_generate`
{display_log, session_dir?, d2c_ms?, bias?, noise?} fabricates a synthetic session (tests/synth_session.py).
"""
import argparse
import json
import socketserver
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import synth_session  # noqa: E402

STATE = {}


def dev_now():
    return time.time_ns() + STATE["offset_ns"]


def handle(req):
    cmd = req.get("cmd")
    base = STATE["base_utc_ns"]
    sd = Path(STATE["session_dir"])
    if cmd == "ping":
        d = dev_now()
        return {"dev_utc_ns": d, "dev_realtime_s": (d - base) / 1e9, "app_frame": int((d - base) / 16e6)}
    if cmd == "status":
        return {"session_id": sd.name, "session_dir": str(sd), "scene": "MockScene", "app_id": "mock.app",
                "build_guid": "mock", "condition": STATE.get("condition", "scene"), "tracked_crop": False,
                "backend": "mock", "camera_streaming": True, "fps": 72.0, "detections": 0,
                "last_detection": {}, "luma": STATE.get("luma", False), "dump_every_n": 0}
    if cmd == "mark":
        d = dev_now()
        STATE.setdefault("marks", []).append((d, req.get("label")))
        return {"dev_utc_ns": d, "dev_realtime_s": (d - base) / 1e9}
    if cmd == "set_condition":
        STATE["condition"] = str(req.get("label", req.get("index")))
        return {"condition": STATE["condition"]}
    if cmd == "set_tracked_crop":
        return {"condition": STATE.get("condition", "scene") + ("+tc" if req.get("on") else "")}
    if cmd == "get":
        return {"value": STATE.setdefault("params", {}).get(req["target"], 0)}
    if cmd == "set":
        STATE.setdefault("params", {})[req["target"]] = req["value"]
        return {"value": req["value"]}
    if cmd == "vision":
        if "on" in req:
            STATE["vision"] = bool(req["on"])
        return {"vision": STATE.get("vision", False)}
    if cmd == "luma":
        STATE["luma"] = bool(req.get("on"))
        return {"luma": STATE["luma"]}
    if cmd == "snapshot":
        import cv2
        import numpy as np
        p = sd / "experiment_snapshots"
        p.mkdir(parents=True, exist_ok=True)
        f = p / f"snap_{int(time.time() * 1000)}.jpg"
        cv2.imwrite(str(f), (np.random.rand(48, 64, 3) * 255).astype("uint8"))
        d = dev_now()
        return {"path": str(f), "capture_utc": str(d), "realtime_s": (d - base) / 1e9}
    if cmd == "dump":
        return {"dump_every_n": int(req.get("every_n", 0))}
    if cmd in ("flush", "quit"):
        return {}
    if cmd == "commands":
        return {"commands": "ping status mark set_condition set_tracked_crop get set luma snapshot dump flush commands quit".split()}
    if cmd == "mock_generate":
        out = Path(req.get("session_dir") or sd)
        truth = synth_session.generate(req["display_log"], out, offset_ns=STATE["offset_ns"],
                                       d2c_ms=req.get("d2c_ms", 83.0), bias=req.get("bias", 3.0),
                                       noise=req.get("noise", 4.0), base_utc_ns=base)
        return {"truth": truth}
    raise ValueError(f"unknown cmd {cmd}")


class H(socketserver.StreamRequestHandler):
    def handle(self):
        for line in self.rfile:
            if not line.strip():
                continue
            try:
                req = json.loads(line)
                rep = {"id": req.get("id"), "ok": True, **handle(req)}
            except Exception as e:
                rep = {"id": json.loads(line).get("id") if line.strip() else None, "ok": False, "error": str(e)}
            self.wfile.write((json.dumps(rep) + "\n").encode())
            self.wfile.flush()


class Server(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True


def start(port, session_dir, offset_ns=2_439_000_000):
    STATE.update({"offset_ns": offset_ns, "session_dir": str(session_dir),
                  "base_utc_ns": time.time_ns() + offset_ns - 120_000_000_000})
    Path(session_dir).mkdir(parents=True, exist_ok=True)
    srv = Server(("127.0.0.1", port), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=47811)
    ap.add_argument("--session-dir", required=True)
    ap.add_argument("--offset-ms", type=float, default=2439)
    a = ap.parse_args()
    start(a.port, a.session_dir, int(a.offset_ms * 1e6))
    print(f"mock bridge on {a.port}", flush=True)
    while True:
        time.sleep(1)
