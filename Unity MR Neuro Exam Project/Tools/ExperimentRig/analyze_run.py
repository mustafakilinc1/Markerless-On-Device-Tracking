"""Analyze a run directory (works on a copy, no device needed). SPEC section 8.

  python analyze_run.py ExperimentRuns/20261203_120000_name
  python analyze_run.py <run_dir> --baseline <run_id> --ledger --guard-ms 60 --settle-ms 250
  python analyze_run.py <run_dir> --d2c-ms 85        (override the luma-fit latency)
"""
import argparse
import json
import sys
from pathlib import Path

from rig.analysis import analyze


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("run_dir")
    ap.add_argument("--guard-ms", type=float, default=60)
    ap.add_argument("--settle-ms", type=float, default=250)
    ap.add_argument("--d2c-ms", type=float, help="override display_to_capture_ms")
    ap.add_argument("--baseline", help="run_id or path of a run to diff against")
    ap.add_argument("--ledger", action="store_true", help="upsert a row in ledger.csv")
    ap.add_argument("--notes", default="")
    ap.add_argument("--headset", help="session dir (default <run>/headset)")
    ap.add_argument("--out", help="output dir (default <run>/analysis)")
    ap.add_argument("--no-plots", action="store_true")
    a = ap.parse_args()
    m = analyze(a.run_dir, a.guard_ms, a.settle_ms, a.d2c_ms, a.baseline, a.ledger, a.notes,
                headset=a.headset, out_dir=a.out, plots=not a.no_plots)
    o = m["overall"]
    print(json.dumps({"flags": m["flags"], "overall": o, "display_to_capture": m["display_to_capture"]}, indent=1, default=str))
    for f in m["flags"]:
        print("FLAG:", f, file=sys.stderr)
    print("report:", Path(a.out or Path(a.run_dir) / "analysis") / "report.md")


if __name__ == "__main__":
    main()
