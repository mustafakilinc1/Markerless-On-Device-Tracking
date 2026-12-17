"""CLI: measure the headset-PC clock offset. offset_ns = dev_utc_ns - pc_utc_ns.

  python clock_sync.py --method adb --out sync.json
  python clock_sync.py --method both --out sync.json     (bridge must be reachable on localhost:47811)
"""
import argparse
import json

from rig import clocksync
from rig.bridge import BridgeClient
from rig.common import BRIDGE_PORT, write_json


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--method", choices=["adb", "bridge", "both"], default="adb")
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--serial")
    ap.add_argument("--port", type=int, default=BRIDGE_PORT)
    ap.add_argument("--out", help="write JSON here")
    a = ap.parse_args()
    bridge = None
    if a.method in ("bridge", "both"):
        bridge = BridgeClient(port=a.port).connect()
    res = clocksync.measure_all(a.serial, bridge, a.n, use_adb=a.method in ("adb", "both"))
    if bridge:
        bridge.close()
    print(json.dumps(res, indent=2))
    if a.out:
        write_json(a.out, res)


if __name__ == "__main__":
    main()
