"""Decode the Unity GaussianSplatAsset binaries the generation scene renders, into an npz.

The scene renders `Assets/GaussianAssets/final_robot_clean/robot_arm_150k_{upperarm,forearm}_clean`
(asset guids 379d29f8... / d259b09a..., referenced by `GaussianSplatArm Visuals` and
`Forearm Visuals`). Their data is stored uncompressed (pos/scale/SH/colour formats all 0 = float32):

  *_pos.bytes  N x float3 position (PLY frame, raw: the importer does no axis conversion)
  *_oth.bytes  N x {uint32 rotation (smallest-3, 10.10.10.2), float3 linear scale}
  *_col.bytes  RGBA float32 texture, 2048 wide, 16x16 Morton tiles: (dc + 0.5 colour, sigmoid opacity)
  *_shs.bytes  N x {15 x float3 SH bands 1..15, interleaved rgb, padded to 192 bytes}

Decoding mirrors GaussianSplatting.hlsl (DecodePacked_10_10_10_2, DecodeRotation,
SplatIndexToPixelIndex, LoadSplatSH). Run once:

    python -m generator.splat_asset --unity-project "D:/data/Unity MR Neuro Exam Project"
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np

PARTS = {
    # part name -> asset base name in Assets/GaussianAssets/final_robot_clean
    "upperarm": "robot_arm_150k_upperarm_clean",
    "forearm": "robot_arm_150k_forearm_clean",
}
ASSET_SUBDIR = Path("Assets/GaussianAssets/final_robot_clean")
TEX_WIDTH = 2048


def _decode_morton_16x16(t: np.ndarray):
    t = t.astype(np.uint32)
    t = (t & 0xFF) | ((t & 0xFE) << 7)
    t &= 0x5555
    t = (t ^ (t >> 1)) & 0x3333
    t = (t ^ (t >> 2)) & 0x0F0F
    return t & 0xF, t >> 8


def splat_index_to_pixel(idx: np.ndarray):
    mx, my = _decode_morton_16x16(idx & 0xFF)
    tile = idx >> 8
    width_tiles = TEX_WIDTH // 16
    return (tile % width_tiles) * 16 + mx, (tile // width_tiles) * 16 + my


def decode_rotation(packed: np.ndarray) -> np.ndarray:
    """uint32 10.10.10.2 smallest-3 -> unit quaternion (x, y, z, w), as DecodeRotation."""
    p = packed.astype(np.uint32)
    pq = np.stack([(p & 1023) / 1023.0, ((p >> 10) & 1023) / 1023.0,
                   ((p >> 20) & 1023) / 1023.0, ((p >> 30) & 3) / 3.0], axis=1)
    idx = np.round(pq[:, 3] * 3.0).astype(np.int64)
    xyz = pq[:, :3] * np.sqrt(2.0) - 1.0 / np.sqrt(2.0)
    w = np.sqrt(1.0 - np.clip((xyz * xyz).sum(1), 0.0, 1.0))
    q = np.concatenate([xyz, w[:, None]], axis=1)            # (x, y, z, w) before the swizzle
    out = q.copy()
    # HLSL: idx 0 -> q.wxyz, 1 -> q.xwyz, 2 -> q.xywz, 3 -> unchanged
    m0, m1, m2 = idx == 0, idx == 1, idx == 2
    out[m0] = q[m0][:, [3, 0, 1, 2]]
    out[m1] = q[m1][:, [0, 3, 1, 2]]
    out[m2] = q[m2][:, [0, 1, 3, 2]]
    return out


def read_count(asset_file: Path) -> int:
    m = re.search(r"m_SplatCount:\s*(\d+)", asset_file.read_text(encoding="utf-8"))
    if not m:
        raise ValueError(f"no m_SplatCount in {asset_file}")
    text = asset_file.read_text(encoding="utf-8")
    for key in ("m_PosFormat", "m_ScaleFormat", "m_SHFormat", "m_ColorFormat"):
        fm = re.search(rf"{key}:\s*(\d+)", text)
        if fm is None or int(fm.group(1)) != 0:
            raise ValueError(f"{asset_file}: {key} is not 0 (float32); only uncompressed assets are supported")
    if re.search(r"m_ChunkData:\s*\{fileID: 0\}", text) is None:
        raise ValueError(f"{asset_file}: chunked asset; only unchunked assets are supported")
    return int(m.group(1))


def load_part(asset_dir: Path, base: str) -> dict:
    n = read_count(asset_dir / f"{base}.asset")
    pos = np.fromfile(asset_dir / f"{base}_pos.bytes", dtype="<f4")
    oth = np.fromfile(asset_dir / f"{base}_oth.bytes", dtype=np.uint8)
    col = np.fromfile(asset_dir / f"{base}_col.bytes", dtype="<f4")
    shs = np.fromfile(asset_dir / f"{base}_shs.bytes", dtype="<f4")
    # Unity pads the blobs to an 8-byte multiple; anything past n splats is padding.
    assert pos.size >= n * 3 and oth.size >= n * 16 and shs.size >= n * 48, (pos.size, oth.size, shs.size, n)
    assert pos.size * 4 - n * 12 < 8, "unexpected pos blob size"

    means = pos[: n * 3].reshape(n, 3)
    oth = oth[: n * 16].reshape(n, 16)
    shs = shs[: n * 48]
    rot = decode_rotation(oth[:, :4].copy().view("<u4").reshape(n))
    scales = oth[:, 4:].copy().view("<f4").reshape(n, 3)

    tex = col.reshape(-1, TEX_WIDTH, 4)
    px, py = splat_index_to_pixel(np.arange(n, dtype=np.uint32))
    texel = tex[py, px]                                    # (dc colour, opacity)
    sh = shs.reshape(n, 48)[:, :45].reshape(n, 15, 3)
    return {
        "means": means.astype(np.float32),
        "quats": rot.astype(np.float32),                   # (x, y, z, w), Unity/shader order
        "scales": scales.astype(np.float32),               # linear sigma
        "colors": texel[:, :3].astype(np.float32),         # f_dc * 0.2820948 + 0.5
        "opacities": texel[:, 3].astype(np.float32),       # sigmoid(raw)
        "sh": sh.astype(np.float32),                       # bands 1..15, [N, 15, 3]
    }


def export(unity_project: Path, out: Path) -> dict:
    asset_dir = unity_project / ASSET_SUBDIR
    arrays = {}
    for part, base in PARTS.items():
        d = load_part(asset_dir, base)
        for k, v in d.items():
            arrays[f"{part}_{k}"] = v
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **arrays)
    return arrays


def load_npz(path: str | Path) -> dict:
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--unity-project", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "assets" / "arm_splats.npz")
    args = ap.parse_args()
    arrays = export(args.unity_project, args.out)
    for part in PARTS:
        m = arrays[f"{part}_means"]
        print(f"{part}: {len(m)} splats, bounds {m.min(0)} .. {m.max(0)}, "
              f"opacity mean {arrays[f'{part}_opacities'].mean():.3f}")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
