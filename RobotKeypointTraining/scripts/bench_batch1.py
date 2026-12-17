"""Batch-1 latency of ONNX graphs on the hardware this runs on (ORT FP32).

Reports median / p90 ms per inference after warm-up, for CPU with 1 thread and with all
allotted threads, and CUDA when onnxruntime-gpu provides it. Cluster numbers are a relative
cost check only; Quest 3 latency is measured on the headset.

    python scripts/bench_batch1.py handover/quest3-student-training/teacher.onnx runs/ft_017/artifacts/model.onnx --out bench.json
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort


def cpu_name() -> str:
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor()


def bench(path: Path, providers, threads: int | None, n: int, warm: int) -> dict:
    so = ort.SessionOptions()
    if threads:
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(path), so, providers=providers)
    rng = np.random.default_rng(0)
    feeds = {"image": rng.standard_normal((1, 3, 192, 192), dtype=np.float32),
             "view": np.zeros((1, 8), np.float32)}
    for _ in range(warm):
        sess.run(None, feeds)
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        sess.run(None, feeds)
        ts.append((time.perf_counter() - t0) * 1e3)
    ts = np.array(ts)
    return {"providers": sess.get_providers(), "threads": threads, "n": n,
            "median_ms": float(np.median(ts)), "p90_ms": float(np.percentile(ts, 90)),
            "min_ms": float(ts.min())}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("onnx", nargs="+", type=Path)
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--warm", type=int, default=30)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    ncpu = len(os.sched_getaffinity(0))
    res = {"host": platform.node(), "cpu": cpu_name(), "cpus_allotted": ncpu,
           "ort": ort.__version__, "available_providers": ort.get_available_providers(), "models": {}}
    for p in args.onnx:
        r = {"cpu_1thread": bench(p, ["CPUExecutionProvider"], 1, args.n, args.warm),
             f"cpu_{ncpu}threads": bench(p, ["CPUExecutionProvider"], ncpu, args.n, args.warm)}
        if "CUDAExecutionProvider" in ort.get_available_providers():
            r["cuda"] = bench(p, ["CUDAExecutionProvider"], None, args.n, args.warm)
        res["models"][str(p)] = r
        print(p, {k: round(v["median_ms"], 3) for k, v in r.items()}, flush=True)
    if args.out:
        args.out.write_text(json.dumps(res, indent=2) + "\n")


if __name__ == "__main__":
    main()
