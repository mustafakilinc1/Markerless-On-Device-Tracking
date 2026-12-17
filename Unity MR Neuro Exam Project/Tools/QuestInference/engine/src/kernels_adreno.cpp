// Round A (Adreno 740 / Quest 3): tunable NCHW fp32 kernels that extend the fastest strict Quest path (oc4px4), plus
// F(4x4,3x3) Winograd in the channel-blocked family. Existing variants and defaults are unchanged.
//   conv3x3  a4 / a4p   NCHW, OCB x ROWS x PX register tile, vec4 input loads, optional shared-memory weight staging (shw),
//                       ci unroll (ciu), fused 2x2 maxpool (a4p); cfg wgx,wgy,ocb,px,rows,ciu,shw,sg
//            a4t / a4tp same, activations + weights through RGBA32F uniform texel buffers (Adreno TP / L1 path)
//   convt2x2 a4 / a4t   NCHW, OCB x PX tile; cfg wgx,wgy,ocb,px,sg
//   conv3x3  wg4 / wg4p / wg4tw / wg4twp   NC4HW4 fused Winograd F(4x4,3x3) (fp32 math, any storage); cfg wgx,wgy,ocb,sg
//            (factory in kernels_c4.cpp next to wg2: shares the weight-binding helpers)
// Presets: oca (a4p + fused pools + a4 convT + head_mlp par), ocat (texel path), opt4w / opt4wtw (Winograd F(4x4,3x3)).
#include <algorithm>
#include <cstring>
#include "engine.h"

namespace qi {

static uint32_t cdiv(uint32_t a, uint32_t b) { return (a + b - 1) / b; }
static int pow2ceil(int v) { int p = 1; while (p < v) p <<= 1; return p; }
static int c4of(int c) { return (c + 3) / 4; }

static bool wgOkA(const Engine& e, int wgx, int wgy) {
  return wgx >= 1 && wgy >= 1 && (uint32_t)(wgx * wgy) <= e.ctx.props.limits.maxComputeWorkGroupInvocations &&
         (uint32_t)wgx <= e.ctx.props.limits.maxComputeWorkGroupSize[0] && (uint32_t)wgy <= e.ctx.props.limits.maxComputeWorkGroupSize[1];
}

static void setCfgA(Engine& e, const LayerDesc& L, Kernel& k, const std::vector<int>& def) {
  std::vector<int> c = e.tunedCfg(L.name, k.variant, k.cfgNames);
  if (!c.empty() && k.reconfig(e, L, k, c)) return;
  if (!c.empty()) fprintf(stderr, "[engine] %s: tuned cfg rejected, using default\n", L.name.c_str());
  if (!k.reconfig(e, L, k, def)) fatal("%s: default cfg invalid", L.name.c_str());
}

// Bind binding i as an RGBA32F uniform texel buffer (texture path), or fail.
static void texBind(Engine& e, Kernel& k, size_t i, VkFormat fmt = VK_FORMAT_R32G32B32A32_SFLOAT, int texelBytes = 16) {
  if (k.btypes.empty()) {
    k.btypes.assign(k.binds.size(), VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
    k.bfmts.assign(k.binds.size(), VK_FORMAT_UNDEFINED);
  }
  if (!e.ctx.texelOk(fmt, k.binds[i].size / texelBytes))
    fatal("%s: uniform texel buffer format %d unsupported or too large (binding %zu)", k.layer.c_str(), (int)fmt, i);
  k.btypes[i] = VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER;
  k.bfmts[i] = fmt;
}

// ---------------- conv3x3 a4 / a4p / a4t / a4tp (NCHW fp32) ----------------
static bool a4Pool(const Kernel& k, const LayerDesc& L) { return isPoolVariant(k.variant) && !L.poolOut.empty(); }

static bool a4_reconfig(const Engine& e, const LayerDesc& L, Kernel& k, const std::vector<int>& cIn) {
  std::vector<int> c = cIn;
  if (!takeSg(e, k, c, 7)) return false;
  int wgx = c[0], wgy = c[1], ocb = c[2], px = c[3], rows = c[4], ciu = c[5], shw = c[6], G = L.cout / 4;
  bool pool = a4Pool(k, L);
  if (!wgOkA(e, wgx, wgy) || ocb < 1 || G % ocb || px < 4 || px % 4 || L.w % px || rows < 1 || L.h % rows || (pool && rows % 2)) return false;
  if (ocb * rows * px > e.maxAcc) return false;
  if (ciu < 1 || shw < 0) return false;
  if (shw == 0 && L.cin % ciu) return false;
  if (shw > 0 && (L.cin % shw || shw % ciu || (uint64_t)ocb * 9 * shw * 16 > e.ctx.props.limits.maxComputeSharedMemorySize)) return false;
  k.cfg = c; k.cfg.push_back((int)k.sg);
  k.spec = {(uint32_t)wgx, (uint32_t)wgy, (uint32_t)ocb, (uint32_t)px, (uint32_t)rows, pool ? 1u : 0u, (uint32_t)ciu, (uint32_t)shw};
  k.groups[0] = cdiv(L.w / px, wgx); k.groups[1] = cdiv(L.h / rows, wgy); k.groups[2] = G / ocb;
  return true;
}

static void conv3x3_a4(Engine& e, const LayerDesc& L, Kernel& k) {
  if (L.cout % 4 || L.w % 4) fatal("a4 needs cout%%4==0 and w%%4==0 (%s)", L.name.c_str());
  const float* w = e.weight(L.wname);
  const float* b = e.weight(L.bname);
  int G = L.cout / 4;
  std::vector<float> v((size_t)G * L.cin * 9 * 4 + (size_t)L.cout);
  for (int g = 0; g < G; ++g)
    for (int ci = 0; ci < L.cin; ++ci)
      for (int t = 0; t < 9; ++t)
        for (int c = 0; c < 4; ++c)
          v[(((size_t)g * L.cin + ci) * 9 + t) * 4 + c] = w[((size_t)(g * 4 + c) * L.cin + ci) * 9 + t];
  size_t boffF = (size_t)G * L.cin * 9 * 4;
  memcpy(v.data() + boffF, b, L.cout * 4);
  bool tex = k.variant == "a4t" || k.variant == "a4tp";
  bool pool = a4Pool(k, L), writeFull = !pool || L.keepFull;
  k.shader = tex ? "conv3x3_a4__t" : "conv3x3_a4__f32";
  k.binds = {e.actBind(L.in[0]), e.addPacked(v), e.actBind(L.out), e.actBind(pool ? L.poolOut : L.out)};
  if (tex) { texBind(e, k, 0); texBind(e, k, 1); }
  k.pushI(L.cin); k.pushI(L.cout); k.pushI(L.h); k.pushI(L.w); k.pushI(L.relu); k.pushI((int)(boffF / 4)); k.pushI(writeFull);
  if (pool) k.writes = writeFull ? std::vector<std::string>{L.out, L.poolOut} : std::vector<std::string>{L.poolOut};
  k.cfgNames = {"wgx", "wgy", "ocb", "px", "rows", "ciu", "shw", "sg"};
  k.reconfig = a4_reconfig;
  int wgx = std::min(16, pow2ceil(L.w / 4));
  setCfgA(e, L, k, {wgx, 64 / wgx, 1, 4, pool ? 2 : 1, 1, 0});
  double hw = (double)L.h * L.w;
  k.flops = 2.0 * L.cin * 9 * L.cout * hw;
  k.bytes = 4.0 * ((double)L.cin * hw + (writeFull ? (double)L.cout * hw : 0.0) + (pool ? (double)L.cout * hw / 4 : 0.0) + (double)v.size());
}

// ---------------- convt2x2 a4 / a4t (NCHW fp32) ----------------
static bool convt_a4_reconfig(const Engine& e, const LayerDesc& L, Kernel& k, const std::vector<int>& cIn) {
  std::vector<int> c = cIn;
  if (!takeSg(e, k, c, 4)) return false;
  int wgx = c[0], wgy = c[1], ocb = c[2], px = c[3], G = L.cout / 4;
  if (!wgOkA(e, wgx, wgy) || ocb < 1 || G % ocb || px < 4 || px % 4 || L.w % px || ocb * 4 * px > 2 * e.maxAcc) return false;
  k.cfg = c; k.cfg.push_back((int)k.sg);
  k.spec = {(uint32_t)wgx, (uint32_t)wgy, (uint32_t)ocb, (uint32_t)px};
  k.groups[0] = cdiv(L.w / px, wgx); k.groups[1] = cdiv(L.h, wgy); k.groups[2] = G / ocb;
  return true;
}

static void convt2x2_a4(Engine& e, const LayerDesc& L, Kernel& k) {
  if (L.cout % 4 || L.w % 4) fatal("convt a4 needs cout%%4==0 and w%%4==0 (%s)", L.name.c_str());
  const float* w = e.weight(L.wname);  // ConvTranspose [cin][cout][2][2]
  const float* b = e.weight(L.bname);
  int G = L.cout / 4;
  std::vector<float> v((size_t)G * L.cin * 4 * 4 + (size_t)L.cout);
  for (int g = 0; g < G; ++g)
    for (int ci = 0; ci < L.cin; ++ci)
      for (int t = 0; t < 4; ++t)
        for (int c = 0; c < 4; ++c)
          v[(((size_t)g * L.cin + ci) * 4 + t) * 4 + c] = w[((size_t)ci * L.cout + g * 4 + c) * 4 + t];
  size_t boffF = (size_t)G * L.cin * 16;
  memcpy(v.data() + boffF, b, L.cout * 4);
  bool tex = k.variant == "a4t";
  k.shader = tex ? "convt2x2_a4__t" : "convt2x2_a4__f32";
  k.binds = {e.actBind(L.in[0]), e.addPacked(v), e.actBind(L.out)};
  if (tex) { texBind(e, k, 0); texBind(e, k, 1); }
  k.pushI(L.cin); k.pushI(L.cout); k.pushI(L.h); k.pushI(L.w); k.pushI(L.relu); k.pushI((int)(boffF / 4));
  k.cfgNames = {"wgx", "wgy", "ocb", "px", "sg"};
  k.reconfig = convt_a4_reconfig;
  int wgx = std::min(16, pow2ceil(L.w / 4));
  setCfgA(e, L, k, {wgx, 64 / wgx, 1, 4});
  k.flops = 2.0 * L.cin * L.cout * (2 * L.h) * (2 * L.w);
  k.bytes = 4.0 * ((double)L.cin * L.h * L.w + (double)L.cout * 4 * L.h * L.w + (double)v.size());
}

// ---------------- round A2: conv3x3 b4 / b4p / b4tw / b4twp (NCHW fp32, oc4px4-shaped, bit-identical to oc4px4) ----------------
static bool b4_reconfig(const Engine& e, const LayerDesc& L, Kernel& k, const std::vector<int>& cIn) {
  std::vector<int> c = cIn;
  if (!takeSg(e, k, c, 7)) return false;
  int wgx = c[0], wgy = c[1], ocb = c[2], px = c[3], rows = c[4], wreg = c[5], vec = c[6], G = L.cout / 4;
  bool pool = a4Pool(k, L);
  if (!wgOkA(e, wgx, wgy) || ocb < 1 || G % ocb || px < 4 || px % 4 || L.w % px || rows < 1 || L.h % rows || (pool && rows % 2)) return false;
  if (ocb * rows * px > e.maxAcc || wreg < 0 || wreg > 1 || vec < 0 || vec > 1) return false;
  k.cfg = c; k.cfg.push_back((int)k.sg);
  k.spec = {(uint32_t)wgx, (uint32_t)wgy, (uint32_t)ocb, (uint32_t)px, (uint32_t)rows, pool ? 1u : 0u, (uint32_t)wreg, (uint32_t)vec};
  k.groups[0] = cdiv(L.w / px, wgx); k.groups[1] = cdiv(L.h / rows, wgy); k.groups[2] = G / ocb;
  return true;
}

static void conv3x3_b4(Engine& e, const LayerDesc& L, Kernel& k) {
  if (L.cout % 4 || L.w % 4) fatal("b4 needs cout%%4==0 and w%%4==0 (%s)", L.name.c_str());
  const float* w = e.weight(L.wname);
  const float* b = e.weight(L.bname);
  int G = L.cout / 4;
  std::vector<float> v((size_t)G * L.cin * 9 * 4 + (size_t)L.cout);
  for (int g = 0; g < G; ++g)
    for (int ci = 0; ci < L.cin; ++ci)
      for (int t = 0; t < 9; ++t)
        for (int c = 0; c < 4; ++c)
          v[(((size_t)g * L.cin + ci) * 9 + t) * 4 + c] = w[((size_t)(g * 4 + c) * L.cin + ci) * 9 + t];
  size_t boffF = (size_t)G * L.cin * 9 * 4;
  memcpy(v.data() + boffF, b, L.cout * 4);
  bool texin = k.variant == "b4t" || k.variant == "b4tp", tex = texin || k.variant == "b4tw" || k.variant == "b4twp";
  bool pool = a4Pool(k, L), writeFull = !pool || L.keepFull;
  k.shader = texin ? "conv3x3_b4__tt" : tex ? "conv3x3_b4__t" : "conv3x3_b4__f32";
  k.binds = {e.actBind(L.in[0]), e.addPacked(v), e.actBind(L.out), e.actBind(pool ? L.poolOut : L.out), e.actBind(L.in[0]), e.actBind(L.out)};
  if (tex) texBind(e, k, 1);
  if (texin) { texBind(e, k, 4); texBind(e, k, 0, VK_FORMAT_R32_SFLOAT, 4); }
  k.pushI(L.cin); k.pushI(L.cout); k.pushI(L.h); k.pushI(L.w); k.pushI(L.relu); k.pushI((int)(boffF / 4)); k.pushI(writeFull);
  k.ciPush = (int)(k.pushBytes / 4);
  k.pushI(0); k.pushI(L.cin); k.pushI(2);  // ci0, ci1, mode (finalize): the unsplit dispatch
  if (pool) k.writes = writeFull ? std::vector<std::string>{L.out, L.poolOut} : std::vector<std::string>{L.poolOut};
  k.cfgNames = {"wgx", "wgy", "ocb", "px", "rows", "wreg", "vec", "sg"};
  k.reconfig = b4_reconfig;
  setCfgA(e, L, k, {8, 8, 1, 4, pool ? 2 : 1, 0, 0});  // oc4px4 shape (8x8 threads, 4 oc x 4 px); 2 rows when the pool is fused
  double hw = (double)L.h * L.w;
  k.flops = 2.0 * L.cin * 9 * L.cout * hw;
  k.bytes = 4.0 * ((double)L.cin * hw + (writeFull ? (double)L.cout * hw : 0.0) + (pool ? (double)L.cout * hw / 4 : 0.0) + (double)v.size());
}

void registerKernelsA() {
  static bool done = false;
  if (done) return;
  done = true;
  KernelRegistry::add("conv3x3", "a4", conv3x3_a4);
  KernelRegistry::add("conv3x3", "a4p", conv3x3_a4);
  KernelRegistry::add("conv3x3", "a4t", conv3x3_a4);
  KernelRegistry::add("conv3x3", "a4tp", conv3x3_a4);
  KernelRegistry::add("convt2x2", "a4", convt2x2_a4);
  KernelRegistry::add("convt2x2", "a4t", convt2x2_a4);
  KernelRegistry::add("conv3x3", "b4", conv3x3_b4);  // round A2
  KernelRegistry::add("conv3x3", "b4p", conv3x3_b4);
  KernelRegistry::add("conv3x3", "b4tw", conv3x3_b4);
  KernelRegistry::add("conv3x3", "b4t", conv3x3_b4);
  KernelRegistry::add("conv3x3", "b4tp", conv3x3_b4);
  KernelRegistry::add("conv3x3", "b4twp", conv3x3_b4);
  KernelRegistry::presets()["ocb"] = "conv3x3=b4p,maxpool2=fused,convt2x2=a4";  // head_mlp v1: same bytes as oc4px4
  KernelRegistry::presets()["ocbt"] = "conv3x3=b4tp,maxpool2=fused,convt2x2=a4";
  KernelRegistry::presets()["ocbtw"] = "conv3x3=b4twp,maxpool2=fused,convt2x2=a4";
  KernelRegistry::presets()["oca"] = "conv3x3=a4p,maxpool2=fused,convt2x2=a4,head_mlp=par";
  KernelRegistry::presets()["ocat"] = "conv3x3=a4tp,maxpool2=fused,convt2x2=a4t,head_mlp=par";
  KernelRegistry::presets()["oca_nofuse"] = "conv3x3=a4,convt2x2=a4,head_mlp=par";
}

}  // namespace qi
