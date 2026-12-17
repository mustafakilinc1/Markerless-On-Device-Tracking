"""Run scripts/selftest_training.py section by section (ft_016 preflight driver).

The selftest's own main() aborts at the first exception. On HPC, section 8 crashes because
datasets/real/v003/labels was emptied by the /scratch purge (known env gap since
2026-11-10), which would hide section 10. This driver calls the same test functions in the
same order, records every check and every crash, and applies the ft_016 acceptance rule:

  * the only tolerated FAIL is section 10's "arc crop reproduces the recorded crop_rect",
    with a miss rate <= MAX_ARC_MISS (known ~3%: runtime_crop() returns None on degenerate
    solver frames, training falls back to random squares);
  * the only tolerated crash is section 8 when datasets/real/v003/labels is empty.

Exit 0 = acceptable, 1 = stop. The selftest code itself is not modified.
"""
import json
import os
import sys
import traceback
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts"))
import selftest_training as st  # noqa: E402

MAX_ARC_MISS = 0.06
ARC_CHECK = "arc crop reproduces the recorded crop_rect (+-2 px)"

records = []
_orig_check = st.check


def check(name, cond, detail=""):
    records.append({"name": name, "ok": bool(cond), "detail": detail})
    return _orig_check(name, cond, detail)


st.check = check

SECTIONS = [st.test_rotation, st.test_view_rotation, st.test_view_on_real, st.test_masked_losses,
            st.test_export, st.test_roundtrips, st.test_photometric, st.test_datasets,
            st.test_recrop, st.test_runtime_crop]
crashes = []
for fn in SECTIONS:
    try:
        fn()
    except Exception:  # noqa: BLE001
        tb = traceback.format_exc()
        print(f"  [CRASH] {fn.__name__}\n{tb}")
        crashes.append({"section": fn.__name__, "traceback": tb})

# Per-session breakdown of the arc-crop misses (same comparison as section 10).
real = Path(os.environ.get("RKT_SELFTEST_REAL_FULLFRAME", REPO / "datasets/real/v004"))
miss_by_session, none_by_session, n_by_session = Counter(), Counter(), Counter()
if (real / "labels").is_dir():
    import runtime_crop as rc
    sessions = rc.SessionCrops(real)
    for path in sorted((real / "labels").glob("*.json")):
        meta = json.loads(path.read_text())
        if "crop_rect" not in meta:
            continue
        sid = meta.get("capture_session", "")
        n_by_session[sid] += 1
        cr = meta["crop_rect"]
        arc = rc.runtime_crop(meta, sessions.get(sid))
        if arc is None:
            none_by_session[sid] += 1
            miss_by_session[sid] += 1
        elif not all(abs(a - b) <= 2 for a, b in zip(arc, (cr["x"], cr["y"], cr["width"]))):
            miss_by_session[sid] += 1

failed = [r for r in records if not r["ok"]]
problems = []
arc_rate = None
for r in failed:
    if r["name"] == ARC_CHECK:
        same, total = (int(x) for x in r["detail"].split("/"))
        arc_rate = 1 - same / total
        if arc_rate > MAX_ARC_MISS:
            problems.append(f"arc crop miss rate {arc_rate:.1%} > {MAX_ARC_MISS:.0%}")
    else:
        problems.append(f"FAIL: {r['name']} {r['detail']}")
v003_empty = not any((REPO / "datasets/real/v003/labels").glob("*.json"))
for c in crashes:
    if c["section"] == "test_datasets" and v003_empty:
        continue
    problems.append(f"CRASH: {c['section']}")

summary = {
    "checks": len(records), "passed": sum(r["ok"] for r in records),
    "failed": failed, "crashes": [c["section"] for c in crashes],
    "v003_labels_empty": v003_empty,
    "arc_miss_rate": arc_rate,
    "arc_miss_by_session": {s: {"miss": miss_by_session[s], "runtime_crop_none": none_by_session[s],
                                "n": n_by_session[s]} for s in sorted(n_by_session)},
    "problems": problems, "acceptable": not problems,
}
out = REPO / "analysis/ft016_prep/selftest_summary.json"
out.write_text(json.dumps(summary, indent=2))
print("\n=== ft_016 selftest summary ===")
print(json.dumps(summary, indent=2))
sys.exit(0 if not problems else 1)
