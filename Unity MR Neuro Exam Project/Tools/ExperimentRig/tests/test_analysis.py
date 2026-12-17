"""Synthetic-truth tests for offset interpolation, blink fit, matcher and the whole analysis.

  python tests/test_analysis.py        (or pytest)
"""
import csv
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import synth_session  # noqa: E402
from rig import analysis  # noqa: E402
from rig.common import DISPLAY_LOG_FIELDS, write_json  # noqa: E402
from rig.playlist import sync_sequence  # noqa: E402

SYNC = {"segments": 24, "seed": 7, "min_ms": 120, "max_ms": 400}


def make_display_log(path, t0=1_800_000_000_000_000_000, n_items=40, hold_ms=500, seed=5, sweep=False):
    rnd = np.random.RandomState(seed)
    rows, t = [], t0

    def add(**kw):
        nonlocal t
        r = {k: "" for k in DISPLAY_LOG_FIELDS}
        r.update(kw, pc_utc_ns=t)
        rows.append(r)

    add(seq=0, item_id="start", source="sync", event="start", level=0, hold_ms=600)
    t += 600_000_000
    for lv, ms in sync_sequence(SYNC, "start"):
        add(seq=0, item_id="sync_start", source="sync", event="blink", level=lv, hold_ms=ms)
        t += ms * 1_000_000
    add(seq=0, item_id="sync_start", source="sync", event="blink", level=0, hold_ms=500)
    t += 500_000_000
    for i in range(1, n_items + 1):
        add(seq=i, item_id=f"real_{i}", source="real", event="show", hold_ms=hold_ms,
            gt_angle_deg=f"{-rnd.uniform(5, 135):.3f}")
        t += hold_ms * 1_000_000
    for lv, ms in sync_sequence(SYNC, "end"):
        add(seq=n_items, item_id="sync_end", source="sync", event="blink", level=lv, hold_ms=ms)
        t += ms * 1_000_000
    add(seq=n_items, item_id="end", source="sync", event="end", level=0, hold_ms=500)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=DISPLAY_LOG_FIELDS)
        w.writeheader()
        w.writerows(rows)
    return rows


def test_offset_interpolation():
    pre = {"pc_utc_ns": 1_000_000_000_000, "offset_ns": 2_000_000_000}
    post = {"pc_utc_ns": 1_000_000_000_000 + 600_000_000_000, "offset_ns": 2_006_000_000}   # +6 ms over 10 min
    m = analysis.OffsetModel(pre, post)
    pc = 1_000_000_000_000 + 300_000_000_000
    dev = pc + 2_003_000_000
    assert abs(m.dev_to_pc([dev])[0] - pc) < 1000, "dev_to_pc off by > 1 us"
    assert abs(m.drift_ms_per_min() - 0.6) < 1e-6


def test_blink_fit_recovers_latency():
    with tempfile.TemporaryDirectory() as tmp:
        for d_true in (41.3, 83.0, 120.7, 7.0):
            log = Path(tmp) / "dl.csv"
            make_display_log(log)
            rows = analysis.load_display_log(log)
            rnd = np.random.RandomState(1)
            t = np.arange(rows[0]["t"] - 1e9, rows[-1]["t"] + 1e9, 1e9 / 30) + rnd.randint(0, 33_000_000)
            f = analysis.level_function(rows)
            s = f((t - d_true * 1e6).astype(np.int64))
            y = np.where(s == 1, 0.9, np.where(s == 0, 0.05, 0.35)) + rnd.normal(0, 0.01, len(t))
            fit = analysis.fit_display_to_capture(t.astype(np.int64), y, rows)
            assert fit["d_ms"] is not None and abs(fit["d_ms"] - d_true) < 2.0, (d_true, fit["d_ms"], fit["plateau_ms"])
            print(f"  blink fit: true {d_true} -> {fit['d_ms']:.2f} ms (plateau {fit['plateau_ms']:.1f}, quality {fit['quality']})")


def test_matcher_guard_and_sync():
    rows = [{"t": 0, "event": "start", "source": "sync"}, {"t": 1000_000_000, "event": "show", "source": "real"},
            {"t": 1500_000_000, "event": "show", "source": "real"}, {"t": 2000_000_000, "event": "blink", "source": "sync"}]
    ms = lambda x: x * 1_000_000
    r = analysis.match_detections([ms(500), ms(1030), ms(1200), ms(1470), ms(1700), ms(2100), ms(-5)], rows, 0.0, 60, 250)
    assert [x["status"] for x in r] == ["sync", "guard", "kept", "guard", "kept", "sync", "outside"], r
    assert not any(x["settled"] for x in r)  # none is >= 250 ms after a change
    assert analysis.match_detections([ms(1300)], rows, 0.0, 60, 250)[0]["settled"]
    # latency shifts the displayed seq: capture at 1530 with 80 ms latency saw the previous item
    r = analysis.match_detections([ms(1570)], rows, 80.0, 60, 250)
    assert r[0]["row"] == 1 and r[0]["status"] == "guard", r  # 1500 ms is 20 ms before the change -> guard
    r = analysis.match_detections([ms(1500)], rows, 80.0, 60, 250)
    assert r[0]["row"] == 1 and r[0]["status"] == "kept", r


def test_full_analysis_known_truth():
    with tempfile.TemporaryDirectory() as tmp:
        run = Path(tmp) / "run"
        run.mkdir()
        make_display_log(run / "display_log.csv")
        rows = analysis.load_display_log(run / "display_log.csv")
        off = 2_439_000_000
        truth = synth_session.generate(run / "display_log.csv", run / "headset", offset_ns=off, d2c_ms=83.0,
                                       bias=3.0, noise=4.0, seed=3)
        t0, t1 = rows[0]["t"] - 5_000_000_000, rows[-1]["t"] + 5_000_000_000
        for name, t, o in (("pre", t0, off - 20_000), ("post", t1, off + 30_000)):   # tiny drift
            write_json(run / f"clock_sync_{name}.json", {"pc_utc_ns": t, "methods": {
                "adb": {"pc_utc_ns": t, "offset_ns": o, "spread_ns": 30_000, "rtt_median_ms": 0.7}}, "disagreement_ms": None, "flag": None})
        m = analysis.analyze(run, plots=True)
        d = m["display_to_capture"]["ms"]
        ae = m["overall"]["angle_error"]
        print(f"  analysis: d2c {d:.2f} (true 83), bias {ae['bias']:.2f} (3), MAE {ae['mae']:.2f}, n {ae['n']}, "
              f"rate {m['overall']['detection_rate']}, status {m['status_counts']}, flags {m['flags']}")
        assert abs(d - 83.0) < 2.0
        assert abs(ae["bias"] - 3.0) < 1.0 and ae["n"] > 200
        assert m["overall"]["items_shown"] == 40 and m["overall"]["detection_rate"] == 1.0
        assert not m["flags"]
        assert m["screen_in_view"]["in_view"] is True
        assert (run / "analysis" / "report.md").exists() and (run / "analysis" / "timeline.png").exists()
        # a wrong d2c must matter: assuming 0 ms puts detections on the wrong item near changes
        m0 = analysis.analyze(run, d2c_ms=0.0, plots=False, out_dir=Path(tmp) / "a0")
        print(f"  with d2c forced to 0: MAE {m0['overall']['angle_error']['mae']:.2f} vs {ae['mae']:.2f}")
        # screen not in view: constant luma
        import csv as _c
        p = run / "headset" / "experiment_luma.csv"
        rows_l = list(_c.DictReader(open(p)))
        for r in rows_l:
            r["luma_mean"] = "0.3"
        with open(p, "w", newline="") as f:
            w = _c.DictWriter(f, fieldnames=list(rows_l[0].keys()))
            w.writeheader()
            w.writerows(rows_l)
        mb = analysis.analyze(run, plots=False, out_dir=Path(tmp) / "a1")
        assert any("SCREEN NOT IN VIEW" in f for f in mb["flags"]), mb["flags"]


def test_detection_signal_sync():
    """No luma (direct camera mode): arm/black blinks recovered from the detection signal."""
    with tempfile.TemporaryDirectory() as tmp:
        for d_true in (95.0, 40.0):
            run = Path(tmp) / f"run{int(d_true)}"
            run.mkdir()
            make_display_log(run / "display_log.csv")
            rows = analysis.load_display_log(run / "display_log.csv")
            off = 2_439_000_000
            synth_session.generate(run / "display_log.csv", run / "headset", offset_ns=off, d2c_ms=d_true,
                                   bias=3.0, noise=4.0, seed=4, with_luma=False, arm_sync=True, det_every=1)
            t0, t1 = rows[0]["t"] - 5_000_000_000, rows[-1]["t"] + 5_000_000_000
            for name, t in (("pre", t0), ("post", t1)):
                write_json(run / f"clock_sync_{name}.json", {"pc_utc_ns": t, "methods": {
                    "adb": {"pc_utc_ns": t, "offset_ns": off, "spread_ns": 30_000, "rtt_median_ms": 0.7}},
                    "disagreement_ms": None, "flag": None})
            m = analysis.analyze(run, plots=True)
            d = m["display_to_capture"]
            print(f"  signal sync: true {d_true} -> {d['ms']:.1f} ms via {d['sync_method']} ({d['quality']}), "
                  f"in_view {m['screen_in_view']['in_view']}, bias {m['overall']['angle_error']['bias']:.2f}")
            assert d["sync_method"] == "detection_signal" and abs(d["ms"] - d_true) < 12.0, d
            assert m["screen_in_view"]["in_view"] is True
            assert not any("SCREEN NOT IN VIEW" in f for f in m["flags"]), m["flags"]
            assert abs(m["overall"]["angle_error"]["bias"] - 3.0) < 1.0
        # arm never seen: detector silent throughout (screen not in view)
        import csv as _c
        p = run / "headset" / "detections.csv"
        rs = list(_c.DictReader(open(p)))
        for r in rs:
            r["emitted"], r["tip_conf"], r["mid_conf"], r["hinge_conf"] = "0", "0", "0", "0"
        with open(p, "w", newline="") as f:
            w = _c.DictWriter(f, fieldnames=list(rs[0].keys()))
            w.writeheader()
            w.writerows(rs)
        mb = analysis.analyze(run, plots=False, out_dir=Path(tmp) / "b")
        assert any("SCREEN NOT IN VIEW" in f for f in mb["flags"]), mb["flags"]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            print(name)
            fn()
    print("ALL OK")
