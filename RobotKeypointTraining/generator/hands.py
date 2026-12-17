"""Examiner hand occluders: SyntheticHandOccluders.cs ported, plus the URP Lit hand render.

Rig data is the XR Hands sample RightHand.fbx / LeftHand.fbx exactly as Unity imported them
(exported from the Editor with `generator/unity/ExportHandRigs.cs`, converted by
`python -m generator.hands --convert <export dir>`): bind-pose mesh, 28-node hierarchy,
26 skinned bones, bindposes, bone weights.

Render model (generation scene, Editor quality level "Performant"):
  * skinning with 2 bone influences per vertex (QualitySettings.skinWeights = 2), renormalised
  * URP Lit, metallic 0, one directional key light (the scene's own light is intensity 0.01 and
    there is no baked ambient), emission = colour * fill; no shadows; output alpha 1
  * HDR off, MSAA 4x (URP-Performant): hand edges resolve from 4 samples, averaged in linear
  * hands are opaque and write depth; the splat composite is depth-tested against them per sample
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from . import unity_math as um
from .config import HandsCfg

FINGERS = ("Index", "Middle", "Ring", "Little")
SEGMENTS = ("Proximal", "Intermediate", "Distal")
SEGMENT_WEIGHTS = (1.0, 1.1, 0.8)
THUMB = ("ThumbProximal", "ThumbDistal")
# D3D11 standard 4x MSAA sample positions, 1/16 pixel units, y down.
MSAA4 = ((-2, -6), (6, -2), (-6, 2), (2, 6))


# ----------------------------------------------------------------------------- rig data

def convert_unity_export(export_dir: Path, out: Path):
    arrays = {}
    for side, prefix in (("right", "R_"), ("left", "L_")):
        d = json.loads((export_dir / f"{'Right' if side == 'right' else 'Left'}Hand.json").read_text())
        names = [n["name"] for n in d["nodes"]]
        arrays[f"{side}_parent"] = np.array([n["parent"] for n in d["nodes"]], np.int32)
        arrays[f"{side}_lp"] = np.array([n["lp"] for n in d["nodes"]], np.float64)
        arrays[f"{side}_lr"] = np.array([n["lr"] for n in d["nodes"]], np.float64)
        arrays[f"{side}_ls"] = np.array([n["ls"] for n in d["nodes"]], np.float64)
        arrays[f"{side}_names"] = np.array(names)
        arrays[f"{side}_bones"] = np.array(d["bones"], np.int32)
        arrays[f"{side}_bindposes"] = np.array(d["bindposes"], np.float64).reshape(-1, 4, 4)
        arrays[f"{side}_vertices"] = np.array(d["vertices"], np.float64)
        arrays[f"{side}_normals"] = np.array(d["normals"], np.float64)
        arrays[f"{side}_faces"] = np.array(d["triangles"], np.int64).reshape(-1, 3)
        w = np.array(d["weights"], np.float64)
        arrays[f"{side}_weight_idx"] = w[:, :4].astype(np.int64)
        arrays[f"{side}_weight_w"] = w[:, 4:]
        arrays[f"{side}_palm"] = np.int32(names.index(prefix + "Palm"))
        curl, curl_w = [], []
        for f in FINGERS:
            for s, wgt in zip(SEGMENTS, SEGMENT_WEIGHTS):
                if prefix + f + s in names:
                    curl.append(names.index(prefix + f + s))
                    curl_w.append(wgt)
        arrays[f"{side}_curl"] = np.array(curl, np.int32)
        arrays[f"{side}_curl_w"] = np.array(curl_w, np.float64)
        arrays[f"{side}_thumb"] = np.array([names.index(prefix + t) for t in THUMB if prefix + t in names], np.int32)
        arrays[f"{side}_material"] = np.array(json.dumps(d["material"]))
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **arrays)


@dataclass
class HandModel:
    side: str
    parent: np.ndarray
    lp: np.ndarray
    lr: np.ndarray
    ls: np.ndarray
    bones: np.ndarray
    bindposes: np.ndarray
    vertices: np.ndarray
    faces: np.ndarray
    widx: np.ndarray
    wval: np.ndarray
    palm: int
    curl: np.ndarray
    curl_w: np.ndarray
    thumb: np.ndarray

    @classmethod
    def load(cls, z, side: str, influences: int = 2) -> "HandModel":
        widx = z[f"{side}_weight_idx"]
        wval = z[f"{side}_weight_w"].copy()
        order = np.argsort(-wval, axis=1)
        widx = np.take_along_axis(widx, order, 1)
        wval = np.take_along_axis(wval, order, 1)
        wval[:, influences:] = 0.0
        wval /= np.maximum(wval.sum(1, keepdims=True), 1e-12)
        return cls(side, z[f"{side}_parent"], z[f"{side}_lp"], z[f"{side}_lr"], z[f"{side}_ls"],
                   z[f"{side}_bones"], z[f"{side}_bindposes"], z[f"{side}_vertices"], z[f"{side}_faces"],
                   widx, wval, int(z[f"{side}_palm"]), z[f"{side}_curl"], z[f"{side}_curl_w"], z[f"{side}_thumb"])

    def world_matrices(self, root_pos, root_rot, root_scale, local_rot_override: dict[int, np.ndarray]):
        n = len(self.parent)
        world = [None] * n
        for i in range(n):                                  # parents precede children
            if i == 0:
                local = um.trs(root_pos, root_rot, (root_scale,) * 3)
            else:
                local = um.trs(self.lp[i], local_rot_override.get(i, self.lr[i]), self.ls[i])
            world[i] = local if self.parent[i] < 0 else world[self.parent[i]] @ local
        return np.stack(world)

    def skin(self, world: np.ndarray):
        skin_m = world[self.bones] @ self.bindposes                      # [B, 4, 4]
        m = np.einsum("vk,vkij->vij", self.wval, skin_m[self.widx])      # [V, 4, 4]
        v = np.einsum("vij,vj->vi", m[:, :3, :3], self.vertices) + m[:, :3, 3]
        return v, m[:, :3, :3]


@dataclass
class PlacedHand:
    verts_world: np.ndarray         # [V, 3]
    normal_m: np.ndarray            # [V, 3, 3] skinning matrices for normals
    model: HandModel
    albedo_lin: np.ndarray          # [3]
    emission_lin: np.ndarray        # [3]
    smoothness: float
    normals_world: np.ndarray = None


@dataclass
class HandFrame:
    hands: list
    light_dir: np.ndarray           # unit vector TOWARD the light
    light_color_lin: np.ndarray     # colour.linear * intensity
    summary: str


def gamma_to_linear(c):
    """Mathf.GammaToLinearSpace (and Color.linear) per channel."""
    c = np.asarray(c, dtype=np.float64)
    return np.where(c <= 0.04045, c / 12.92,
                    np.where(c < 1.0, ((c + 0.055) / 1.055) ** 2.4, np.power(np.maximum(c, 0), 2.2)))


class HandOccluders:
    def __init__(self, cfg: HandsCfg, asset_path: str | Path, mesh_normals: bool = True):
        self.cfg = cfg
        with np.load(asset_path) as z:
            self.models = [HandModel.load(z, "right"), HandModel.load(z, "left")]
            self.mesh_normals = {s: z[f"{s}_normals"] for s in ("right", "left")}
            self.material = json.loads(str(z["right_material"]))

    def randomize(self, rng: np.random.Generator, elbow_w, tip_w, cam_pos) -> HandFrame | None:
        """SyntheticHandOccluders.Randomize (draw order kept)."""
        c = self.cfg

        def U(a, b=None):
            if b is None:
                a, b = a
            return a + (b - a) * rng.random()

        def chance(p):
            return rng.random() < p

        if not c.enabled or not chance(c.probability):
            return None
        axis = np.asarray(tip_w, float) - np.asarray(elbow_w, float)
        length = float(np.linalg.norm(axis))
        if length < 1e-4:
            return None
        axis /= length
        count = 2 if chance(c.second_hand_probability) else 1
        first = 0 if chance(0.5) else 1
        placed, summary = [], []
        for i in range(count):
            model = self.models[(first + i) % 2]
            hover = chance(c.hover_probability)
            t = U(c.grip_along_forearm)
            radius = U(c.forearm_radius_fraction) * length
            hand_len = U(c.hand_length_fraction) * length

            perp = um.normalized(um.project_on_plane(np.asarray(cam_pos) - elbow_w, axis))
            if np.dot(perp, perp) < 0.5:
                perp = um.normalized(um.project_on_plane((0, 1, 0), axis))
            phi = U(-70.0, 70.0) if chance(0.5) else U(0.0, 360.0)
            n = um.quat_rotate(um.angle_axis(phi, axis), perp)
            fingers = np.cross(axis, n) * (1.0 if chance(0.5) else -1.0)
            fingers = um.quat_rotate(um.angle_axis(U(-c.finger_tilt_deg, c.finger_tilt_deg), n), fingers)
            rot = um.look_rotation(fingers, n)
            if hover:
                ex, ey, ez = U(-40.0, 40.0), U(-60.0, 60.0), U(-40.0, 40.0)
                rot = um.quat_mul(rot, um.euler(ex, ey, ez))
            dist = radius + (U(c.hover_distance_fraction) * length if hover else 0.12 * hand_len)
            palm_target = elbow_w + axis * (t * length) + n * dist
            scale = hand_len / c.model_hand_length

            curl = U(c.hover_curl_deg) if hover else U(c.grip_curl_deg)
            overrides = {}
            for bone, w in zip(model.curl, model.curl_w):
                overrides[int(bone)] = um.quat_mul(model.lr[bone], um.angle_axis(curl * w * U(0.85, 1.15), (1, 0, 0)))
            for bone in model.thumb:
                overrides[int(bone)] = um.quat_mul(model.lr[bone], um.angle_axis(U(-15.0, 25.0), (1, 0, 0)))

            world0 = model.world_matrices((0, 0, 0), rot, scale, overrides)
            root_pos = palm_target - world0[model.palm][:3, 3]
            world = world0.copy()
            world[:, :3, 3] += root_pos

            glove = chance(c.glove_probability)
            palette = c.glove_colors if glove else c.skin_tones
            col = np.asarray(palette[int(rng.integers(len(palette)))], np.float64) * U(0.85, 1.1)
            smooth = U(0.35, 0.7) if glove else U(0.15, 0.45)
            fill = U(c.ambient_fill)

            verts, nm = model.skin(world)
            normals = np.einsum("vij,vj->vi", nm, self.mesh_normals[model.side])
            normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
            placed.append(PlacedHand(verts, nm, model, gamma_to_linear(col), gamma_to_linear(col * fill),
                                     smooth, normals))
            summary.append(f"{model.side}:{'hover' if hover else 'grip'}:{'glove' if glove else 'skin'}:t={t:.2f}")

        intensity = U(c.key_light_intensity)
        lt = rng.random()
        lcol = np.array([1.0, 0.9, 0.8]) + (np.array([0.85, 0.92, 1.0]) - np.array([1.0, 0.9, 0.8])) * lt
        lrot = um.euler(U(20.0, 80.0), U(0.0, 360.0), 0.0)
        light_dir = -um.quat_rotate(lrot, (0, 0, 1))
        return HandFrame(placed, light_dir, gamma_to_linear(lcol) * intensity, ";".join(summary))

    @staticmethod
    def occludes(frame: HandFrame | None, cam_pos, point) -> bool:
        """MeshCollider.Raycast against each hand (front faces only), max distance 0.995 * d."""
        if frame is None:
            return False
        cam_pos = np.asarray(cam_pos, float)
        d = np.asarray(point, float) - cam_pos
        dist = float(np.linalg.norm(d))
        if dist < 1e-5:
            return False
        d /= dist
        for h in frame.hands:
            tri = h.verts_world[h.model.faces]
            e1 = tri[:, 1] - tri[:, 0]
            e2 = tri[:, 2] - tri[:, 0]
            nrm = np.cross(e1, e2)
            front = nrm @ d < 0
            p = np.cross(d, e2)
            det = np.einsum("ij,ij->i", e1, p)
            ok = front & (np.abs(det) > 1e-12)
            inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
            s = cam_pos - tri[:, 0]
            u = np.einsum("ij,ij->i", s, p) * inv
            q = np.cross(s, e1)
            v = (q @ d) * inv
            t = np.einsum("ij,ij->i", e2, q) * inv
            hit = ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 0) & (t < dist * 0.995)
            if hit.any():
                return True
        return False


# ----------------------------------------------------------------------------- raster

def _project(cz, fx, fy, cx, cy, h):
    u = fx * cz[..., 0] / cz[..., 2] + cx
    v = h - (fy * cz[..., 1] / cz[..., 2] + cy)
    return torch.stack([u, v], -1)


def _screen_extent(sv, w, h):
    lo = sv.min(1).values
    hi = sv.max(1).values
    lim = torch.tensor([w, h], device=sv.device, dtype=sv.dtype)
    onscreen = (hi > 0).all(1) & (lo < lim).all(1)
    ext = (torch.minimum(hi, lim) - torch.maximum(lo, torch.zeros_like(lo))).max(1).values
    return onscreen, ext


def _subdivide(tri, corner_bary, face_id, max_px, proj, w, h, max_tris=300_000):
    """Split on-screen triangles whose (screen-clipped) bbox exceeds max_px into 4 (midpoints in
    camera space; flat triangles, so attributes stay exact). Off-screen triangles are dropped.
    Returns (small set, large set) where the large set could not be split further."""
    for _ in range(10):
        sv = proj(tri)
        onscreen, ext = _screen_extent(sv, w, h)
        tri, corner_bary, face_id, ext = tri[onscreen], corner_bary[onscreen], face_id[onscreen], ext[onscreen]
        big = ext > max_px
        if not big.any() or len(tri) + 3 * int(big.sum()) > max_tris:
            break
        keep = ~big
        cv, cb, fid = tri[big], corner_bary[big], face_id[big]
        m01, m12, m20 = (cv[:, 0] + cv[:, 1]) / 2, (cv[:, 1] + cv[:, 2]) / 2, (cv[:, 2] + cv[:, 0]) / 2
        b01, b12, b20 = (cb[:, 0] + cb[:, 1]) / 2, (cb[:, 1] + cb[:, 2]) / 2, (cb[:, 2] + cb[:, 0]) / 2
        tris = [(cv[:, 0], m01, m20), (m01, cv[:, 1], m12), (m20, m12, cv[:, 2]), (m01, m12, m20)]
        bars = [(cb[:, 0], b01, b20), (b01, cb[:, 1], b12), (b20, b12, cb[:, 2]), (b01, b12, b20)]
        tri = torch.cat([tri[keep], torch.cat([torch.stack(t, 1) for t in tris])])
        corner_bary = torch.cat([corner_bary[keep], torch.cat([torch.stack(b, 1) for b in bars])])
        face_id = torch.cat([face_id[keep], fid.repeat(4)])
    sv = proj(tri)
    _, ext = _screen_extent(sv, w, h)
    big = ext > max_px
    small = (~big)
    return (tri[small], corner_bary[small], face_id[small]), (tri[big], corner_bary[big], face_id[big])


def _fragments(tri, proj, w, h, near, offsets, span, x_lo=None, y_lo=None):
    """Coverage of triangles `tri` [T,3,3] on a span x span pixel window per triangle, at every
    sample offset [S, 2] at once. Returns (key = sample*H*W + pixel, depth, t, b0, b1, b2)."""
    dev, dt = tri.device, tri.dtype
    sv = proj(tri)
    if x_lo is None:
        lo = torch.floor(sv.min(1).values.clamp_min(0.0) - 1.0)    # screen-clipped; covers offsets in [-0.5, 0.5]
        x_lo, y_lo = lo[:, 0].long(), lo[:, 1].long()
    g = torch.arange(span, device=dev)
    gy, gx = torch.meshgrid(g, g, indexing="ij")
    px = (x_lo[:, None, None] + gx)[:, None]                       # [T, 1, S, S]
    py = (y_lo[:, None, None] + gy)[:, None]
    ox = offsets[:, 0][None, :, None, None]
    oy = offsets[:, 1][None, :, None, None]
    sx = px.to(dt) + 0.5 + ox                                      # [T, n, S, S]
    sy = py.to(dt) + 0.5 + oy
    a = sv[:, 0, :, None, None, None]
    b = sv[:, 1, :, None, None, None]
    c = sv[:, 2, :, None, None, None]

    def edge(p, q, x, y):
        return (q[:, 0] - p[:, 0]) * (y - p[:, 1]) - (q[:, 1] - p[:, 1]) * (x - p[:, 0])

    area = edge(a, b, c[:, 0], c[:, 1])
    w0 = edge(b, c, sx, sy) / area
    w1 = edge(c, a, sx, sy) / area
    w2 = 1.0 - w0 - w1
    z = tri[..., 2][:, :, None, None, None]
    depth = 1.0 / (w0 / z[:, 0] + w1 / z[:, 1] + w2 / z[:, 2])
    inb = (px >= 0) & (px < w) & (py >= 0) & (py < h)
    sel = (w0 >= 0) & (w1 >= 0) & (w2 >= 0) & inb & (area.abs() > 1e-12) & (depth > near)
    ti, si, yi, xi = torch.nonzero(sel, as_tuple=True)
    pix = py[ti, 0, yi, xi] * w + px[ti, 0, yi, xi]
    dsel = depth[ti, si, yi, xi]
    zt = tri[ti, :, 2]
    return (si * (h * w) + pix, dsel, ti,
            w0[ti, si, yi, xi] / zt[:, 0] * dsel, w1[ti, si, yi, xi] / zt[:, 1] * dsel,
            w2[ti, si, yi, xi] / zt[:, 2] * dsel)


def rasterize(verts_cam: torch.Tensor, faces: torch.Tensor, k, w: int, h: int, near: float,
              sample_offsets=((0.0, 0.0),), max_px: int = 10):
    """Z-buffered rasterisation of one mesh at one or more sample positions per pixel.

    verts_cam: [V, 3] camera frame (+X right, +Y up, +Z forward). Back faces (Unity winding:
    outward normal = cross(v1-v0, v2-v0)) and faces crossing the near plane are dropped.
    One subdivision and one fragment pass serve all samples; small triangles get small windows.
    Returns one (face [H, W] long, -1 = empty; bary [H, W, 3]; depth [H, W]) per sample."""
    dev, dt = verts_cam.device, verts_cam.dtype
    n_s = len(sample_offsets)
    offsets = torch.tensor(sample_offsets, dtype=dt, device=dev)
    face_out = torch.full((n_s * h * w,), -1, dtype=torch.long, device=dev)
    bary_out = torch.zeros((n_s * h * w, 3), dtype=dt, device=dev)
    depth_out = torch.full((n_s * h * w,), float("inf"), dtype=dt, device=dev)

    def split():
        return [(face_out.view(n_s, h, w)[i], bary_out.view(n_s, h, w, 3)[i], depth_out.view(n_s, h, w)[i])
                for i in range(n_s)]

    tri = verts_cam[faces]
    nrm = torch.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0], dim=1)
    ok = ((nrm * (-tri[:, 0])).sum(1) > 0) & (tri[..., 2] > near).all(1)
    keep = torch.nonzero(ok).squeeze(1)
    if len(keep) == 0:
        return split()

    def proj(cz):
        return _project(cz, k.fx, k.fy, k.cx, k.cy, h)

    corner = torch.eye(3, dtype=dt, device=dev).expand(len(keep), 3, 3).clone()
    (st, sc, sf), (lt, lc, lf) = _subdivide(tri[keep], corner, keep, max_px, proj, w, h)
    frags = []
    if len(st):
        sv = proj(st)
        _, ext = _screen_extent(sv, w, h)                          # screen-clipped extent
        lo = 0.0
        for span in (4, 6, 8, max_px + 3):                         # window must exceed extent + 2
            m = torch.nonzero((ext > lo) & (ext <= span - 3) if span < max_px + 3 else ext > lo).squeeze(1)
            lo = span - 3
            if len(m):
                frags.append((*_fragments(st[m], proj, w, h, near, offsets, span), sc[m], sf[m]))
    for i in range(len(lt)):                                       # rare: huge on-screen triangles
        sv = proj(lt[i:i + 1])[0]
        x0 = max(int(torch.floor(sv[:, 0].min() - 1)), 0)
        y0 = max(int(torch.floor(sv[:, 1].min() - 1)), 0)
        x1 = min(int(torch.ceil(sv[:, 0].max() + 1)), w)
        y1 = min(int(torch.ceil(sv[:, 1].max() + 1)), h)
        for yy in range(y0, y1, 128):
            for xx in range(x0, x1, 128):
                frags.append((*_fragments(lt[i:i + 1], proj, w, h, near, offsets, 128,
                                          torch.tensor([xx], device=dev), torch.tensor([yy], device=dev)),
                              lc[i:i + 1], lf[i:i + 1]))
    for key, d, *_ in frags:
        depth_out.scatter_reduce_(0, key, d, reduce="amin")
    for key, d, t, b0, b1, b2, cb, fid in frags:
        win = torch.nonzero(d == depth_out[key]).squeeze(1)
        kw, tw = key[win], t[win]
        face_out[kw] = fid[tw]
        bary_out[kw] = torch.einsum("ni,nij->nj", torch.stack([b0[win], b1[win], b2[win]], 1), cb[tw])
    return split()


def _sh_basis_t(d):
    x, y, z = d[..., 0], d[..., 1], d[..., 2]
    return torch.stack([0.282095 * torch.ones_like(x), 0.488603 * y, 0.488603 * z, 0.488603 * x,
                        1.092548 * x * y, 1.092548 * y * z, 0.315392 * (3 * z * z - 1), 1.092548 * x * z,
                        0.546274 * (x * x - y * y)], -1)


def _env_eval(env, coeffs_name, d):
    """Evaluate the environment SH at world directions d [..., 3] (torch)."""
    a = math.radians(-env.rot)
    x, y, z = d[..., 0], d[..., 1], d[..., 2]
    dt = torch.stack([math.cos(a) * x - math.sin(a) * z, y, math.sin(a) * x + math.cos(a) * z], -1)
    key = (coeffs_name, d.dtype, str(d.device))
    cache = env.__dict__.setdefault("_torch_cache", {})
    if key not in cache:
        cache[key] = (torch.as_tensor(getattr(env, coeffs_name), dtype=d.dtype, device=d.device),
                      torch.tensor([0.2126, 0.7152, 0.0722], dtype=d.dtype, device=d.device))
    c, w = cache[key]
    col = (_sh_basis_t(dt) @ c).clamp_min(0)
    lum = (col * w).sum(-1, keepdim=True)
    return env.scale * (lum + (col - lum) * env.saturation)


def urp_lit(albedo, emission, smoothness, normal, view_dir, light_dir, light_col, env=None):
    """URP Lit forward (metallic 0): main directional light (no shadows) + GlobalIllumination
    (SH ambient, environment reflection) + emission. torch, [..., 3], linear."""
    one_minus_refl = 0.96                     # kDielectricSpec.a * (1 - metallic)
    reflectivity = 1.0 - one_minus_refl
    diffuse = albedo * one_minus_refl
    specular = 0.04
    pr = 1.0 - smoothness
    roughness = max(pr * pr, 0.0078125)
    roughness2 = max(roughness * roughness, 6.103515625e-05)
    norm_term = roughness * 4.0 + 2.0
    l = light_dir[None, :]
    ndotl = (normal * l).sum(-1, keepdim=True).clamp(0, 1)
    half = l + view_dir
    half = half / half.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    noh = (normal * half).sum(-1, keepdim=True).clamp(0, 1)
    loh = (l * half).sum(-1, keepdim=True).clamp(0, 1)
    d = noh * noh * (roughness2 - 1.0) + 1.00001
    spec_term = roughness2 / ((d * d) * torch.clamp(loh * loh, min=0.1) * norm_term)
    color = (diffuse + specular * spec_term) * light_col[None, :] * ndotl
    if env is not None and env.enabled:
        nov = (normal * view_dir).sum(-1, keepdim=True).clamp(0, 1)
        fresnel = (1.0 - nov) ** 4
        grazing = min(max(smoothness + reflectivity, 0.0), 1.0)
        refl = 2.0 * nov * normal - view_dir                   # reflect(-V, N)
        env_spec = _env_eval(env, "rad", refl) * (1.0 / (roughness2 + 1.0)) * (specular + (grazing - specular) * fresnel)
        color = color + _env_eval(env, "irr", normal) * diffuse + env_spec
    return color + emission


def render_hands(frame: HandFrame | None, pose, k, w: int, h: int, near: float, device,
                 env=None, samples=MSAA4):
    """Per-sample hand colour (linear, LDR-clamped) and depth: list over MSAA samples of
    ([H, W, 3], [H, W]); depth = inf where no hand. None when there are no hands.
    All hands are rasterised as one mesh, so they also occlude each other correctly."""
    if frame is None or not frame.hands:
        return None
    f32 = torch.float32
    r = torch.tensor(pose.matrix, dtype=f32, device=device)
    cam = torch.tensor(pose.position, dtype=f32, device=device)
    light_dir = torch.tensor(frame.light_dir, dtype=f32, device=device)
    light_col = torch.tensor(frame.light_color_lin, dtype=f32, device=device)
    vws, nws, fcs, hid, off = [], [], [], [], 0
    for i, hand in enumerate(frame.hands):
        vws.append(torch.tensor(hand.verts_world, dtype=f32, device=device))
        nws.append(torch.tensor(hand.normals_world, dtype=f32, device=device))
        fcs.append(torch.tensor(hand.model.faces, dtype=torch.long, device=device) + off)
        hid.append(torch.full((len(hand.model.faces),), i, dtype=torch.long, device=device))
        off += len(hand.verts_world)
    vw, nw, faces, face_hand = torch.cat(vws), torch.cat(nws), torch.cat(fcs), torch.cat(hid)
    offsets = [(ox16 / 16.0, oy16 / 16.0) for ox16, oy16 in samples]
    out = []
    for f, bary, dep in rasterize((vw - cam) @ r, faces, k, w, h, near, offsets):
        col = torch.zeros((h, w, 3), dtype=f32, device=device)
        m = f >= 0
        if m.any():
            fsel = f[m]
            fi = faces[fsel]
            bb = bary[m]
            p = (vw[fi] * bb[..., None]).sum(1)
            n = (nw[fi] * bb[..., None]).sum(1)
            n = n / n.norm(dim=-1, keepdim=True).clamp_min(1e-12)
            v = cam[None, :] - p
            v = v / v.norm(dim=-1, keepdim=True).clamp_min(1e-12)
            shaded = torch.zeros_like(p)
            hsel = face_hand[fsel]
            for i, hand in enumerate(frame.hands):
                q = hsel == i
                if q.any():
                    shaded[q] = urp_lit(torch.tensor(hand.albedo_lin, dtype=f32, device=device),
                                        torch.tensor(hand.emission_lin, dtype=f32, device=device),
                                        hand.smoothness, n[q], v[q], light_dir, light_col, env)
            col[m] = shaded.clamp(0, 1)
        out.append((col, dep))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--convert", type=Path, required=True, help="dir with RightHand.json / LeftHand.json")
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "assets" / "hands.npz")
    a = ap.parse_args()
    convert_unity_export(a.convert, a.out)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
