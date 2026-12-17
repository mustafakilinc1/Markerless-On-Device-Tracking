"""Clock offset measurement (SPEC section 2). offset_ns = dev_utc_ns - pc_utc_ns.

NTP style: request at t0, device time d, reply at t1: offset = d - (t0 + t1) / 2. Keep the 10%
lowest-RTT samples, report their median and spread.
"""
import statistics
import subprocess
import time

from .common import now_ns

AGREE_MS = 2.0


def parse_epochrealtime(text):
    """'1764800000.123456' -> integer ns without float rounding."""
    sec, _, frac = text.strip().partition(".")
    frac = (frac + "000000000")[:9]
    return int(sec) * 1_000_000_000 + int(frac)


class AdbShellClock:
    """Persistent `adb shell`, queried with `echo $EPOCHREALTIME`."""

    def __init__(self, serial=None, adb="adb"):
        cmd = [adb] + (["-s", serial] if serial else []) + ["shell"]
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=subprocess.DEVNULL, bufsize=0)

    def sample(self):
        t0 = now_ns()
        self.p.stdin.write(b"echo $EPOCHREALTIME\n")
        self.p.stdin.flush()
        line = self.p.stdout.readline()
        t1 = now_ns()
        return t0, t1, parse_epochrealtime(line.decode().strip()), None

    def close(self):
        try:
            self.p.stdin.write(b"exit\n")
            self.p.stdin.flush()
            self.p.wait(timeout=3)
        except Exception:
            self.p.kill()


class BridgeClock:
    def __init__(self, client):
        self.c = client

    def sample(self):
        t0 = now_ns()
        r = self.c.ping()
        t1 = now_ns()
        return t0, t1, int(r["dev_utc_ns"]), r.get("dev_realtime_s")

    def close(self):
        pass


def summarize(samples, method, keep_frac=0.10):
    """samples: [(t0, t1, dev_ns, dev_realtime_s|None)] -> result dict."""
    rows = []
    for t0, t1, d, rt in samples:
        rows.append((t1 - t0, d - (t0 + t1) // 2, (t0 + t1) // 2, d, rt))
    rows.sort(key=lambda r: r[0])
    k = max(3, int(len(rows) * keep_frac))
    best = rows[:k]
    offs = [r[1] for r in best]
    out = {
        "method": method,
        "n": len(rows),
        "n_best": len(best),
        "offset_ns": int(statistics.median(offs)),
        "spread_ns": int(max(offs) - min(offs)),
        "rtt_min_ms": rows[0][0] / 1e6,
        "rtt_median_ms": statistics.median(r[0] for r in rows) / 1e6,
        "rtt_p90_ms": sorted(r[0] for r in rows)[int(0.9 * (len(rows) - 1))] / 1e6,
        "pc_utc_ns": int(statistics.median(r[2] for r in best)),
    }
    rts = [(r[3], r[4]) for r in best if r[4] is not None]
    if rts:
        # device realtime_s -> device utc map as seen by the running app (utc - realtime*1e9)
        out["realtime_map_ns"] = int(statistics.median(d - int(rt * 1e9) for d, rt in rts))
        out["realtime_map_spread_ns"] = int(max(d - int(rt * 1e9) for d, rt in rts)
                                            - min(d - int(rt * 1e9) for d, rt in rts))
    return out


def measure(clock, method, n=300, warmup=5):
    for _ in range(warmup):
        clock.sample()
    return summarize([clock.sample() for _ in range(n)], method)


def measure_adb(serial=None, n=300):
    c = AdbShellClock(serial)
    try:
        return measure(c, "adb", n)
    finally:
        c.close()


def measure_bridge(client, n=300):
    return measure(BridgeClock(client), "bridge", n)


def measure_all(serial=None, bridge=None, n=300, use_adb=True):
    """Both methods (SPEC section 2). Returns {'pc_utc_ns', 'methods': {...}, 'disagreement_ms', 'flag'}."""
    methods = {}
    if use_adb:
        methods["adb"] = measure_adb(serial, n)
    if bridge is not None:
        methods["bridge"] = measure_bridge(bridge, n)
    res = {"pc_utc_ns": now_ns(), "methods": methods, "disagreement_ms": None, "flag": None}
    if "adb" in methods and "bridge" in methods:
        d = abs(methods["adb"]["offset_ns"] - methods["bridge"]["offset_ns"]) / 1e6
        res["disagreement_ms"] = d
        res["flag"] = "methods_disagree" if d > AGREE_MS else None
    return res


def primary(sync):
    """The method used for analysis: adb shell if present (tighter), else the bridge."""
    m = sync["methods"]
    return m.get("adb") or m.get("bridge")
