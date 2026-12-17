"""
Remove floaters and broken splats from a 3DGS PLY before it is imported for dataset
rendering.

The final_robot scans carry ~3-4% floaters (forearm bounds reach 31.8 units for an arm of
~1.85) and a few NaN coordinates. In synthetic renders those become speckle the real arm
never shows, they inflate asset bounds (the generator's self-occlusion test uses them),
and they broke the avatar follower's PCA fit.

Removed, in order:
  1. any non-finite property (NaN/Inf position, scale, rotation, colour, opacity)
  2. far-field splats: outside the bulk box, i.e. the per-axis 0.5..99.5 percentile box
     of the clearly OPAQUE splats (sigmoid(opacity) >= `--bulk-opacity`), widened by
     `--margin` of its size on every side. Measured on final_robot: the splats > 0.8
     units off the forearm axis have mean opacity ~0.00 — they draw nothing but defined
     the bounds. Faint splats INSIDE the box are kept: on the surface many of them add up.
  3. isolated splats: distance to the k-th nearest neighbour above
     median + `--mad-k` * MAD (robust z-score), i.e. not part of any surface

Positions are NOT changed — the cleaned file shares the original's frame exactly, so the
keypoints placed on the original asset stay valid. Use `--check` to assert a list of
keypoint positions still lies inside the kept bounds.

    python scripts/clean_splat_ply.py IN.ply OUT.ply [--check 0.06,-1.66,0.45 --check 0,0,0]
"""

import argparse
import json
import sys

import numpy as np


def read_ply(path):
    with open(path, "rb") as f:
        header = b""
        while not header.endswith(b"end_header\n"):
            chunk = f.read(1)
            if not chunk:
                raise ValueError("no end_header")
            header += chunk
        lines = header.decode("ascii").splitlines()
        if "format binary_little_endian 1.0" not in lines:
            raise ValueError("only binary_little_endian PLY is supported")
        count, props = 0, []
        for ln in lines:
            parts = ln.split()
            if parts[:2] == ["element", "vertex"]:
                count = int(parts[2])
            elif parts[:1] == ["property"]:
                if parts[1] != "float":
                    raise ValueError(f"unsupported property type {parts[1]}")
                props.append(parts[2])
        data = np.frombuffer(f.read(count * 4 * len(props)), dtype="<f4").reshape(count, len(props))
    return lines, props, data.copy()


def write_ply(path, lines, data):
    out = []
    for ln in lines:
        if ln.startswith("element vertex"):
            ln = f"element vertex {data.shape[0]}"
        out.append(ln)
    with open(path, "wb") as f:
        f.write(("\n".join(out) + "\n").encode("ascii"))
        f.write(data.astype("<f4").tobytes())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--k", type=int, default=12)
    ap.add_argument("--mad-k", type=float, default=8.0)
    ap.add_argument("--margin", type=float, default=0.10)
    ap.add_argument("--bulk-opacity", type=float, default=0.05)
    ap.add_argument("--check", action="append", default=[],
                    help="x,y,z of a keypoint that must stay inside the kept bounds")
    ap.add_argument("--report", default=None, help="write a JSON report here")
    args = ap.parse_args()

    from scipy.spatial import cKDTree

    lines, props, d = read_ply(args.src)
    n0 = d.shape[0]
    xyz_i = [props.index(c) for c in ("x", "y", "z")]
    report = {"source": args.src, "splats_in": int(n0)}

    finite = np.isfinite(d).all(axis=1)
    report["removed_nonfinite"] = int((~finite).sum())
    d = d[finite]
    p = d[:, xyz_i].astype(np.float64)

    bulk = p
    if "opacity" in props:
        alpha = 1.0 / (1.0 + np.exp(-d[:, props.index("opacity")].astype(np.float64)))
        if (alpha >= args.bulk_opacity).sum() > 100:
            bulk = p[alpha >= args.bulk_opacity]
    lo, hi = np.percentile(bulk, 0.5, axis=0), np.percentile(bulk, 99.5, axis=0)
    size = hi - lo
    box_lo, box_hi = lo - args.margin * size, hi + args.margin * size
    inside = ((p >= box_lo) & (p <= box_hi)).all(axis=1)
    report["removed_far_field"] = int((~inside).sum())
    d, p = d[inside], p[inside]

    tree = cKDTree(p)
    dist, _ = tree.query(p, k=args.k + 1)
    kd = dist[:, -1]
    med = np.median(kd)
    mad = np.median(np.abs(kd - med)) * 1.4826
    thr = med + args.mad_k * mad
    dense = kd <= thr
    report["removed_isolated"] = int((~dense).sum())
    report["knn_threshold"] = float(thr)
    d, p = d[dense], p[dense]

    report["splats_out"] = int(d.shape[0])
    report["removed_fraction"] = float(1 - d.shape[0] / n0)
    report["bounds_before"] = None
    report["bounds_after"] = [p.min(0).round(4).tolist(), p.max(0).round(4).tolist()]

    ok = True
    for c in args.check:
        k = np.array([float(v) for v in c.split(",")])
        inb = bool(((k >= p.min(0) - 0.05) & (k <= p.max(0) + 0.05)).all())
        nearest = float(cKDTree(p).query(k)[0])
        report.setdefault("checks", []).append({"keypoint": k.tolist(), "inside_bounds": inb,
                                                "nearest_splat": nearest})
        ok &= inb

    write_ply(args.dst, lines, d)
    print(json.dumps(report, indent=2))
    if args.report:
        with open(args.report, "w") as f:
            json.dump(report, f, indent=2)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
