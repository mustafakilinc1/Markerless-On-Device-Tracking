"""Splat render + camera-target composite + 192 crop composite, matching the Unity pipeline.

Per splat (SplatUtilities.compute CSCalcViewData, GaussianSplatting.hlsl):
  opacity = min(sigmoid * opacityScale, 65000), culled below 1/255
  Sigma_obj = (R S)(R S)^T * splatScale^2;  W = 3x3 of object->view (includes the 0.2 scale,
  the X mirror and the hinge);  EWA with ONE focal (fx) for both axes and the frustum limit
  1.3 * tanFovX on both axes;  cov2d += 0.3
  colour = max(dc + SH(dir), 0), dir = normalize(W2O3x3 (splat - camera)) in the OBJECT frame
  depth = view-space depth of the centre (sort key and the accumulated depth channel)
Rasterisation: gsplat tile rasteriser on our own projected 2D Gaussians.

Camera target (GaussianComposite.shader, Linear colour space, 8-bit sRGB RT, HDR off):
  splat pixel: rgb_lin = SRGBToLinear(C) where C = sum(c a T) (premultiplied, sRGB-valued), alpha A
  hands (opaque, depth-written) are under the splats where the splat's alpha-weighted depth is
  nearer, otherwise they hide them; MSAA 4x resolve in linear.

Crop (DataGenComposite.shader): one bilinear tap of the RT (decoded to linear) and of the
squashed square background, col = rt.rgb * rt.a + bg * (1 - rt.a) in LINEAR, written to an
sRGB 8-bit target. Mask = SRGB(alpha).
"""

from __future__ import annotations

import math

import numpy as np
import torch
from gsplat.cuda._wrapper import isect_offset_encode, isect_tiles, rasterize_to_pixels

from .config import RenderCfg
from .crop import bilinear, crop_sample_grid

SH_C1 = 0.4886025
SH_C2 = (1.0925484, -1.0925484, 0.3153916, -1.0925484, 0.5462742)
SH_C3 = (-0.5900436, 2.8906114, -0.4570458, 0.3731763, -0.4570458, 1.4453057, -0.5900436)


def srgb_to_linear(c: torch.Tensor) -> torch.Tensor:
    return torch.where(c <= 0.04045, c / 12.92, torch.pow((c.clamp_min(0) + 0.055) / 1.055, 2.4))


def linear_to_srgb(c: torch.Tensor) -> torch.Tensor:
    c = c.clamp(0.0, 1.0)
    return torch.where(c <= 0.0031308, c * 12.92, 1.055 * torch.pow(c, 1.0 / 2.4) - 0.055)


def to_unorm8(c: torch.Tensor) -> torch.Tensor:
    return torch.round(c.clamp(0, 1) * 255.0).to(torch.uint8)


SRGB_DECODE_LUT = srgb_to_linear(torch.arange(256, dtype=torch.float64) / 255.0)


def quat_to_rotmat(q: torch.Tensor) -> torch.Tensor:
    x, y, z, w = q.unbind(-1)
    return torch.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
    ], -1).reshape(q.shape[:-1] + (3, 3))


def shade_sh(col: torch.Tensor, sh: torch.Tensor, d: torch.Tensor, order: int) -> torch.Tensor:
    """ShadeSH with dir already negated: d = normalize(splat - camera) in the object frame."""
    x, y, z = d[:, 0:1], d[:, 1:2], d[:, 2:3]
    res = col.clone()
    if order >= 1:
        res = res + SH_C1 * (-sh[:, 0] * y + sh[:, 1] * z - sh[:, 2] * x)
        if order >= 2:
            xx, yy, zz, xy, yz, xz = x * x, y * y, z * z, x * y, y * z, x * z
            res = res + (SH_C2[0] * xy) * sh[:, 3] + (SH_C2[1] * yz) * sh[:, 4] + \
                (SH_C2[2] * (2 * zz - xx - yy)) * sh[:, 5] + (SH_C2[3] * xz) * sh[:, 6] + \
                (SH_C2[4] * (xx - yy)) * sh[:, 7]
            if order >= 3:
                res = res + (SH_C3[0] * y * (3 * xx - yy)) * sh[:, 8] + (SH_C3[1] * xy * z) * sh[:, 9] + \
                    (SH_C3[2] * y * (4 * zz - xx - yy)) * sh[:, 10] + \
                    (SH_C3[3] * z * (2 * zz - 3 * xx - 3 * yy)) * sh[:, 11] + \
                    (SH_C3[4] * x * (4 * zz - xx - yy)) * sh[:, 12] + (SH_C3[5] * z * (xx - yy)) * sh[:, 13] + \
                    (SH_C3[6] * x * (xx - 3 * yy)) * sh[:, 14]
    return res.clamp_min(0.0)


class SplatRenderer:
    """Both parts in one float32 batch (Unity computes in float32 too)."""

    def __init__(self, splats: dict, cfg: RenderCfg, device="cuda"):
        self.cfg = cfg
        self.device = torch.device(device)
        self.part_names = ("upperarm", "forearm")
        cols = {k: [] for k in ("means", "cov6", "opacity", "col", "sh", "part")}
        for pi, part in enumerate(self.part_names):
            t = lambda k: torch.as_tensor(splats[f"{part}_{k}"], device=self.device)
            op = torch.clamp(t("opacities").float() * cfg.opacity_scale, max=65000.0)
            keep = op >= 1.0 / 255.0
            m = quat_to_rotmat(t("quats").double()[keep]) * t("scales").double()[keep][:, None, :]
            cov = (m @ m.transpose(1, 2)) * (cfg.splat_scale ** 2)
            cols["means"].append(t("means").float()[keep])
            cols["cov6"].append(torch.stack([cov[:, 0, 0], cov[:, 0, 1], cov[:, 0, 2],
                                             cov[:, 1, 1], cov[:, 1, 2], cov[:, 2, 2]], -1).float())
            cols["opacity"].append(op[keep])
            cols["col"].append(t("colors").float()[keep])
            cols["sh"].append(t("sh").float()[keep])
            cols["part"].append(torch.full((int(keep.sum()),), pi, dtype=torch.long, device=self.device))
        self.data = {k: torch.cat(v) for k, v in cols.items()}
        # quad half-extent in eigen units (Unity SplatQuadExtent)
        self.extent = torch.clamp(torch.sqrt(torch.log(255.0 * self.data["opacity"]).clamp_min(0)), max=2.0)

    @staticmethod
    def _quad(c6, u, v):
        """u^T Sigma v for symmetric Sigma given as (xx, xy, xz, yy, yz, zz); u, v [N, 3]."""
        xx, xy, xz, yy, yz, zz = c6.unbind(-1)
        return (u[:, 0] * (xx * v[:, 0] + xy * v[:, 1] + xz * v[:, 2]) +
                u[:, 1] * (xy * v[:, 0] + yy * v[:, 1] + yz * v[:, 2]) +
                u[:, 2] * (xz * v[:, 0] + yz * v[:, 1] + zz * v[:, 2]))

    @torch.no_grad()
    def project(self, o2w: dict, pose, k):
        """Unity-exact 2D Gaussians for all splats (float32)."""
        dev, f32 = self.device, torch.float32
        d = self.data
        # the per-part 3x3 algebra is tiny: do it in numpy (float64) and upload once
        r_c = np.asarray(pose.matrix, dtype=np.float64)                              # cam->world
        m4 = np.stack([np.asarray(o2w[p], dtype=np.float64) for p in self.part_names])
        m3 = m4[:, :3, :3]
        mv = torch.as_tensor(r_c.T[None] @ m3, device=dev, dtype=f32)                # object -> camera
        t_cam = torch.as_tensor((m4[:, :3, 3] - pose.position) @ r_c, device=dev, dtype=f32)
        w2o_cam = torch.as_tensor(np.linalg.inv(m3) @ r_c[None], device=dev, dtype=f32)
        part = d["part"]
        MV = mv[part]
        pc = torch.einsum("nij,nj->ni", MV, d["means"]) + t_cam[part]
        z = pc[:, 2]
        lim = 1.3 * (self.cfg.width * 0.5 / k.fx)              # 1.3 * tanFovX on BOTH axes (Unity)
        f = k.fx                                               # one focal for both axes (Unity)
        zs = z.clamp_min(1e-6)
        tx = (pc[:, 0] / zs).clamp(-lim, lim) * zs
        ty = (pc[:, 1] / zs).clamp(-lim, lim) * zs
        T0 = (f / zs)[:, None] * MV[:, 0] - (f * tx / (zs * zs))[:, None] * MV[:, 2]     # rows of J @ MV
        T1 = (f / zs)[:, None] * MV[:, 1] - (f * ty / (zs * zs))[:, None] * MV[:, 2]
        c6 = d["cov6"]
        a = self._quad(c6, T0, T0) + self.cfg.eps2d
        b = -self._quad(c6, T0, T1)                            # bottom-up y -> top-down y
        c = self._quad(c6, T1, T1) + self.cfg.eps2d
        det = a * c - b * b
        u = k.fx * pc[:, 0] / zs + k.cx
        v = k.height - (k.fy * pc[:, 1] / zs + k.cy)
        mid = 0.5 * (a + c)
        rad = torch.sqrt(((a - c) * 0.5) ** 2 + b * b)
        l1 = mid + rad
        l2 = (mid - rad).clamp_min(0.1)
        ang = torch.stack([b, l1 - a], -1)
        nv = ang.norm(dim=-1, keepdim=True)
        fb = torch.where((a >= c)[:, None], torch.tensor([1.0, 0.0], device=dev), torch.tensor([0.0, 1.0], device=dev))
        ev = torch.where(nv > 1e-12, ang / nv.clamp_min(1e-12), fb)
        s1, s2 = torch.sqrt(2 * l1), torch.sqrt(2 * l2)
        e = self.extent
        ext_x = e * (s1 * ev[:, 0].abs() + s2 * ev[:, 1].abs())
        ext_y = e * (s1 * ev[:, 1].abs() + s2 * ev[:, 0].abs())
        vis = (z > self.cfg.near) & (det > 0) & (u + ext_x > 0) & (u - ext_x < self.cfg.width) & \
              (v + ext_y > 0) & (v - ext_y < self.cfg.height)
        idx = torch.nonzero(vis).squeeze(1)
        # view-dependent colour: direction splat - camera in the object (PLY) frame
        dirs = torch.einsum("nij,nj->ni", w2o_cam[part[idx]], pc[idx])
        dirs = dirs / dirs.norm(dim=-1, keepdim=True)
        rgb = shade_sh(d["col"][idx], d["sh"][idx], dirs, self.cfg.sh_order)
        inv_det = 1.0 / det[idx]
        return {
            "means2d": torch.stack([u[idx], v[idx]], -1),
            "conics": torch.stack([c[idx] * inv_det, -b[idx] * inv_det, a[idx] * inv_det], -1),
            "depths": z[idx],
            "radii": torch.stack([torch.ceil(ext_x[idx]), torch.ceil(ext_y[idx])], -1).int().clamp_min(1),
            "opac": d["opacity"][idx],
            "rgb": rgb,
        }

    @torch.no_grad()
    def render(self, o2w: dict, pose, k):
        """Returns C [H, W, 3] (premultiplied sRGB-valued accumulation), A [H, W],
        weighted depth sum [H, W]."""
        g = self.project(o2w, pose, k)
        W, H, ts = self.cfg.width, self.cfg.height, self.cfg.tile_size
        tw, th = math.ceil(W / ts), math.ceil(H / ts)
        if len(g["depths"]) == 0:
            z = torch.zeros((H, W), device=self.device)
            return torch.zeros((H, W, 3), device=self.device), z, z
        means2d = g["means2d"][None].contiguous()
        _, isect_ids, flatten_ids = isect_tiles(means2d, g["radii"][None].contiguous(),
                                                g["depths"][None].contiguous(), ts, tw, th, sort=True, packed=False)
        offsets = isect_offset_encode(isect_ids, 1, tw, th)
        colors = torch.cat([g["rgb"], g["depths"][:, None]], -1)[None].contiguous()   # rgb + depth
        render, alpha = rasterize_to_pixels(means2d, g["conics"][None].contiguous(), colors,
                                            g["opac"][None].contiguous(), W, H, ts, offsets, flatten_ids)
        return render[0, ..., :3], alpha[0, ..., 0], render[0, ..., 3]


def composite_camera_target(C, A, wdepth, hand_samples):
    """Camera RT (linear rgb, alpha) after the splat composite, MSAA-resolved (float32).
    hand_samples: None or list of (hand_rgb_lin [H,W,3], hand_depth [H,W])."""
    has_splat = A >= 1.0 / 255.0
    splat_lin = srgb_to_linear(C.clamp_min(0)) * has_splat[..., None]
    a = A * has_splat
    if not hand_samples:
        return splat_lin.clamp(0, 1), a
    eye_depth = torch.where(has_splat, wdepth / A.clamp_min(1e-12), torch.full_like(a, float("inf")))
    acc_rgb = torch.zeros_like(splat_lin)
    acc_a = torch.zeros_like(a)
    for hand_rgb, hand_depth in hand_samples:
        hand = torch.isfinite(hand_depth)
        splat_front = has_splat & (eye_depth <= hand_depth)
        rgb = torch.where(hand[..., None],
                          torch.where(splat_front[..., None], splat_lin + hand_rgb * (1 - a[..., None]), hand_rgb),
                          splat_lin)
        acc_rgb += rgb.clamp(0, 1)
        acc_a += torch.where(hand, torch.ones_like(a), a)
    s = float(len(hand_samples))
    return acc_rgb / s, acc_a / s


def quantize_rt(rgb_lin, alpha):
    """Store into the 8-bit sRGB camera RT. Returns (rgb bytes [H,W,3], alpha bytes [H,W])."""
    return to_unorm8(linear_to_srgb(rgb_lin)), to_unorm8(alpha)


def camera_rt_bytes(C, A, wdepth, hand_samples):
    """The 8-bit camera RT. Without hands SRGB(SRGBToLinear(C)) is the identity, so the bytes are
    C quantised directly."""
    if not hand_samples:
        has_splat = A >= 1.0 / 255.0
        return to_unorm8(C * has_splat[..., None]), to_unorm8(A * has_splat)
    return quantize_rt(*composite_camera_target(C, A, wdepth, hand_samples))


def _bilinear_lut(img8: torch.Tensor, X, Y, lut):
    """Bilinear tap of a byte image decoded per texel through `lut` (sRGB textures decode before
    filtering). Only the 4 taps of each output pixel are decoded."""
    H, W = img8.shape[:2]
    fx, fy = X - 0.5, Y - 0.5
    x0, y0 = torch.floor(fx), torch.floor(fy)
    ax, ay = (fx - x0)[..., None].float(), (fy - y0)[..., None].float()
    x0, y0 = x0.long(), y0.long()
    xa, xb = x0.clamp(0, W - 1), (x0 + 1).clamp(0, W - 1)
    ya, yb = y0.clamp(0, H - 1), (y0 + 1).clamp(0, H - 1)

    def g(yy, xx):
        return lut[img8[yy, xx].long()]

    top = g(ya, xa) * (1 - ax) + g(ya, xb) * ax
    bot = g(yb, xa) * (1 - ax) + g(yb, xb) * ax
    return top * (1 - ay) + bot * ay


_LUTS = {}


def _luts(dev):
    key = str(dev)
    if key not in _LUTS:
        _LUTS[key] = (SRGB_DECODE_LUT.to(dev).float(), (torch.arange(256, dtype=torch.float32) / 255.0).to(dev))
    return _LUTS[key]


def crop_composite(rt_rgb8, rt_a8, bg_square8, rect_bu, out: int):
    """DataGenComposite for one frame. rt_*: top-down byte tensors of the camera RT.
    bg_square8: [S, S, 3] uint8 (top-down, already CenterSquareResize'd) or a [3] float tensor
    (solid linear colour). Returns (image bytes [out,out,3], mask bytes [out,out])."""
    dev = rt_rgb8.device
    H, W = rt_a8.shape
    X, Y = crop_sample_grid(rect_bu, W, H, out, dev)
    srgb_lut, unorm_lut = _luts(dev)
    s_rgb = _bilinear_lut(rt_rgb8, X, Y, srgb_lut)
    s_a = _bilinear_lut(rt_a8[..., None], X, Y, unorm_lut)
    if bg_square8.dim() == 3:
        S = bg_square8.shape[0]
        # bgUV = srcUV: the square background is squashed onto the 4:3 frame
        bg = _bilinear_lut(bg_square8, X * (S / W), Y * (S / H), srgb_lut)
    else:
        bg = bg_square8.to(dev).float().expand(out, out, 3)
    col = s_rgb * s_a + bg * (1.0 - s_a)
    return to_unorm8(linear_to_srgb(col)), to_unorm8(linear_to_srgb(s_a[..., 0]))
