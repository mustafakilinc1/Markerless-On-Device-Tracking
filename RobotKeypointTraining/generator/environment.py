"""Environment lighting of the generation scene, for the Lit hand meshes.

The scene (RenderSettings: ambient mode Skybox, intensity 1, reflection intensity 1, no baked
lighting data) uses `MRTemplateAssets/Materials/Skybox/Skybox01.mat`: Skybox/Cubemap,
_Tint (0.735849 sRGB = 0.5 linear), _Exposure 1, _Rotation 132.3, texture Skybox01.png (8192x6144
horizontal cross). With no baked data the Editor derives the ambient probe and the default
reflection probe from that skybox, which is what lit Unity's hands.

Sky radiance (Skybox-Cubed.shader, Linear colour space):
    L(d_world) = SRGB_decode(tex(R(-rot) d_world)) * tint_lin * unity_ColorSpaceDouble (4.5948) * exposure
Ambient (URP SampleSH): SH L2 projection with the cosine-lobe convolution and 1/pi folded in, so
`albedo_diffuse * SampleSH(n)` is the indirect diffuse. The reflection probe is approximated by the
same L2 radiance field (no cosine convolution) sampled at the reflection vector: the hands'
perceptual roughness (0.3-0.85) puts URP's probe lookup at mip 2-5 of a 128 px probe, i.e. blurry.

    python -m generator.environment --unity-project "D:/data/Unity MR Neuro Exam Project"
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import cv2
import numpy as np

SKYBOX_PNG = Path("Assets/MRTemplateAssets/Materials/Skybox/Skybox01.png")
TINT_SRGB = 0.735849
EXPOSURE = 1.0
ROTATION_DEG = 132.3
COLOR_SPACE_DOUBLE = 4.59479380   # unity_ColorSpaceDouble in Linear colour space

# Horizontal cross: (row, col) of each face and its (forward, right, up) axes, Unity frame.
FACES = {
    "+X": ((1, 2), (1, 0, 0), (0, 0, -1), (0, 1, 0)),
    "-X": ((1, 0), (-1, 0, 0), (0, 0, 1), (0, 1, 0)),
    "+Y": ((0, 1), (0, 1, 0), (1, 0, 0), (0, 0, -1)),
    "-Y": ((2, 1), (0, -1, 0), (1, 0, 0), (0, 0, 1)),
    "+Z": ((1, 1), (0, 0, 1), (1, 0, 0), (0, 1, 0)),
    "-Z": ((1, 3), (0, 0, -1), (-1, 0, 0), (0, 1, 0)),
}


def sh_basis(d: np.ndarray) -> np.ndarray:
    x, y, z = d[..., 0], d[..., 1], d[..., 2]
    return np.stack([
        0.282095 * np.ones_like(x),
        0.488603 * y, 0.488603 * z, 0.488603 * x,
        1.092548 * x * y, 1.092548 * y * z, 0.315392 * (3 * z * z - 1), 1.092548 * x * z,
        0.546274 * (x * x - y * y),
    ], -1)


def _srgb_decode(c):
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def project_skybox(png: Path, face_res: int = 128) -> dict:
    img = cv2.imread(str(png), cv2.IMREAD_COLOR)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    fs = img.shape[1] // 4
    assert img.shape[0] == 3 * fs, "expected a 4x3 horizontal cross"
    tint = _srgb_decode(np.float64(TINT_SRGB)) * COLOR_SPACE_DOUBLE * EXPOSURE
    coeffs = np.zeros((9, 3))
    total_w = 0.0
    t = (np.arange(face_res) + 0.5) / face_res * 2 - 1           # face coords in [-1, 1]
    uu, vv = np.meshgrid(t, -t)                                    # image row 0 = +up
    dA = (2.0 / face_res) ** 2 / (1 + uu ** 2 + vv ** 2) ** 1.5    # solid angle per texel
    for (r, c), fwd, right, up in FACES.values():
        face = img[r * fs:(r + 1) * fs, c * fs:(c + 1) * fs]
        face = cv2.resize(face, (face_res, face_res), interpolation=cv2.INTER_AREA).astype(np.float64) / 255.0
        rad = _srgb_decode(face) * tint
        d = np.asarray(fwd)[None, None] + uu[..., None] * np.asarray(right)[None, None] + \
            vv[..., None] * np.asarray(up)[None, None]
        d /= np.linalg.norm(d, axis=-1, keepdims=True)
        b = sh_basis(d)
        coeffs += np.einsum("hwk,hwc,hw->kc", b, rad, dA)
        total_w += dA.sum()
    coeffs *= 4 * math.pi / total_w
    band = np.array([math.pi, *(2 * math.pi / 3,) * 3, *(math.pi / 4,) * 5])
    return {"radiance_sh": coeffs, "irradiance_sh_over_pi": coeffs * band[:, None] / math.pi,
            "rotation_deg": np.float64(ROTATION_DEG)}


class Environment:
    def __init__(self, path: str | Path | None, scale: float = 1.0, saturation: float = 1.0):
        self.scale, self.saturation = scale, saturation
        self.enabled = path is not None and Path(path).exists()
        if self.enabled:
            with np.load(path) as z:
                self.rad = z["radiance_sh"]
                self.irr = z["irradiance_sh_over_pi"]
                self.rot = float(z["rotation_deg"])

    def _to_texture_frame(self, d: np.ndarray) -> np.ndarray:
        """World direction -> texture direction: the skybox mesh is rotated by +rot about Y."""
        a = math.radians(-self.rot)
        x, y, z = d[..., 0], d[..., 1], d[..., 2]
        return np.stack([math.cos(a) * x - math.sin(a) * z, y, math.sin(a) * x + math.cos(a) * z], -1)

    def ambient(self, n: np.ndarray) -> np.ndarray:
        """URP SampleSH(n): indirect diffuse colour (linear) for unit normals [..., 3]."""
        if not self.enabled:
            return np.zeros(n.shape)
        return np.maximum(sh_basis(self._to_texture_frame(n)) @ self.irr, 0)

    def reflection(self, r: np.ndarray) -> np.ndarray:
        if not self.enabled:
            return np.zeros(r.shape)
        return np.maximum(sh_basis(self._to_texture_frame(r)) @ self.rad, 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--unity-project", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "assets" / "skybox_sh.npz")
    a = ap.parse_args()
    res = project_skybox(a.unity_project / SKYBOX_PNG)
    np.savez(a.out, **res)
    env = Environment(a.out)
    for name, d in (("up", (0, 1, 0)), ("down", (0, -1, 0)), ("+x", (1, 0, 0)), ("+z", (0, 0, 1))):
        print(f"ambient {name}: {env.ambient(np.array(d, float))}")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
