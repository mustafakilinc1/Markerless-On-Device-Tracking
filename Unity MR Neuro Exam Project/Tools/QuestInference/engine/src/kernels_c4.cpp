// Optimization round 1: channel-blocked (NC4HW4) kernels, fp32 / fp16-storage / fp16-math, register tiling with
// specialization constants (tunable per layer: qinfer tune), fused conv+ReLU+maxpool, convT into the concat buffer,
// c12 fused into the head reduction. Registered with layout L_C4: they cannot be mixed with the NCHW v1/oc4px4 kernels.
//   conv3x3:  c4  (OCB x PX register tile)   c4p (same, plus fused 2x2 maxpool on layers followed by a pool)
//   maxpool2: c4  (standalone)                fused (no dispatch; needs the producing conv = c4p)
//   convt2x2: c4                              conv1x1: fused (computed inside head_reduce=c4)
//   head_reduce: c4                           head_mlp: v1 / par (layout-agnostic, kernels_v1.cpp)
// Presets: opt1 (everything fused), opt1_nofuse (standalone pools; for A/B of the fusion).
#include <algorithm>
#include <cstring>
#include "engine.h"

namespace qi {

static uint32_t cdiv(uint32_t a, uint32_t b) { return (a + b - 1) / b; }
static int c4of(int c) { return (c + 3) / 4; }
static int pow2ceil(int v) { int p = 1; while (p < v) p <<= 1; return p; }

// Pack conv weights into 4x4 blocks: v[(((g*CI4 + j)*taps + t)*4 + col)*4 + row] = W[out 4g+row][in 4j+col][t]
// (one SVEC per column, so the shader builds mat4(col0..col3) and acc += M * in4). Bias (4 per group) follows.
// transposed: source layout is ConvTranspose [cin][cout][taps]; otherwise OIHW [cout][cin][taps]. Missing channels = 0.
static std::vector<float> packBlocks(const float* w, const float* b, int cin, int cout, int taps, bool transposed, int* boffVec) {
  int CI4 = c4of(cin), CO4 = c4of(cout);
  size_t nb = (size_t)CO4 * CI4 * taps * 16;
  std::vector<float> v(nb + (size_t)CO4 * 4, 0.0f);
  for (int g = 0; g < CO4; ++g)
    for (int j = 0; j < CI4; ++j)
      for (int t = 0; t < taps; ++t)
        for (int col = 0; col < 4; ++col)
          for (int row = 0; row < 4; ++row) {
            int oc = 4 * g + row, ic = 4 * j + col;
            if (oc >= cout || ic >= cin) continue;
            v[((((size_t)g * CI4 + j) * taps + t) * 4 + col) * 4 + row] =
                transposed ? w[((size_t)ic * cout + oc) * taps + t] : w[((size_t)oc * cin + ic) * taps + t];
          }
  for (int oc = 0; oc < cout; ++oc) v[nb + oc] = b[oc];
  *boffVec = (int)(nb / 4);
  return v;
}

static void setCfg(Engine& e, const LayerDesc& L, Kernel& k, const std::vector<int>& def) {
  std::vector<int> c = e.tunedCfg(L.name, k.variant, k.cfgNames);
  if (!c.empty() && k.reconfig(e, L, k, c)) return;
  if (!c.empty()) fprintf(stderr, "[engine] %s: tuned cfg rejected, using default\n", L.name.c_str());
  if (!k.reconfig(e, L, k, def)) fatal("%s: default cfg invalid", L.name.c_str());
}

static bool wgOk(const Engine& e, int wgx, int wgy) {
  return wgx >= 1 && wgy >= 1 && (uint32_t)(wgx * wgy) <= e.ctx.props.limits.maxComputeWorkGroupInvocations &&
         (uint32_t)wgx <= e.ctx.props.limits.maxComputeWorkGroupSize[0] && (uint32_t)wgy <= e.ctx.props.limits.maxComputeWorkGroupSize[1];
}

// Round 2: pack the weights into binding 1 and, if wantTex, bind them as a uniform texel buffer (texture path). With --wtex32
// and fp16 activations the texel weights stay fp32 (RGBA32F). Falls back to a storage buffer at the activation precision if the
// device lacks RGBA32F/RGBA16F uniform texel buffers or the blob is too large. *web = bytes per stored weight element.
static bool bindWeights(Engine& e, Kernel& k, const std::vector<float>& v, bool wantTex, int* web) {
  bool w32 = e.w32For(k.layer) && e.actEb() == 2;
  VkFormat tf = (e.actEb() == 4 || w32) ? VK_FORMAT_R32G32B32A32_SFLOAT : VK_FORMAT_R16G16B16A16_SFLOAT;
  bool tex = wantTex && e.ctx.texelOk(tf, (v.size() + 3) / 4);
  if (wantTex && !tex) fprintf(stderr, "[engine] %s: uniform texel buffer unsupported: weights stay in a storage buffer\n", k.layer.c_str());
  if (!tex && w32 && e.precisionFor(k.layer) == "f16s") k.shader += "_w32";  // fp32 storage-buffer weights (W32 shader)
  else if (!tex) w32 = false;
  k.binds[1] = w32 ? e.addPacked(v) : e.addPackedAct(v);
  *web = w32 ? 4 : e.actEb();
  if (!tex) return false;
  k.btypes.assign(k.binds.size(), VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
  k.bfmts.assign(k.binds.size(), VK_FORMAT_UNDEFINED);
  k.btypes[1] = VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER;
  k.bfmts[1] = tf;
  return true;
}

// ---------------- conv3x3 c4 / c4p ----------------
static bool convPool(const Kernel& k, const LayerDesc& L) { return isPoolVariant(k.variant) && !L.poolOut.empty(); }

static bool conv3x3_reconfig(const Engine& e, const LayerDesc& L, Kernel& k, const std::vector<int>& cIn) {
  std::vector<int> c = cIn;  // round A: optional trailing sg
  if (!takeSg(e, k, c, 4)) return false;
  int wgx = c[0], wgy = c[1], ocb = c[2], px = c[3];
  bool pool = convPool(k, L);
  int rows = pool ? 2 : 1, co4 = c4of(L.cout);
  if (!wgOk(e, wgx, wgy) || ocb < 1 || px < 1 || co4 % ocb || L.w % px || L.h % rows || (pool && px % 2)) return false;
  if (ocb * px * rows > e.maxAcc) return false;  // accumulator registers (vec4) cap (--max-acc; 32 desktop, <=16 mobile)
  k.cfg = c; k.cfg.push_back((int)k.sg);
  k.spec = {(uint32_t)wgx, (uint32_t)wgy, (uint32_t)ocb, (uint32_t)px, pool ? 1u : 0u};
  k.groups[0] = cdiv(L.w / px, wgx); k.groups[1] = cdiv(L.h / rows, wgy); k.groups[2] = co4 / ocb;
  return true;
}

// Round 3 Mali variant (c4m/c4mp, conv3x3_m.comp): cfg adds rm = output-row multiplier (ROWS = (pool+1)*rm)
static bool conv3x3m_reconfig(const Engine& e, const LayerDesc& L, Kernel& k, const std::vector<int>& cIn) {
  std::vector<int> c = cIn;  // round A: optional trailing sg
  if (!takeSg(e, k, c, 5)) return false;
  int wgx = c[0], wgy = c[1], ocb = c[2], px = c[3], rm = c[4];
  bool pool = convPool(k, L);
  int rows = (pool ? 2 : 1) * rm, co4 = c4of(L.cout);
  if (!wgOk(e, wgx, wgy) || ocb < 1 || px < 1 || rm < 1 || co4 % ocb || L.w % px || L.h % rows || (pool && px % 2)) return false;
  if (ocb * px * rows > e.maxAcc) return false;
  k.cfg = c; k.cfg.push_back((int)k.sg);
  k.spec = {(uint32_t)wgx, (uint32_t)wgy, (uint32_t)ocb, (uint32_t)px, pool ? 1u : 0u, (uint32_t)rm};
  k.groups[0] = cdiv(L.w / px, wgx); k.groups[1] = cdiv(L.h / rows, wgy); k.groups[2] = co4 / ocb;
  return true;
}

// Built-in default tile: an Adreno-oriented guess (64-thread workgroups = one full-precision wave).
// Round 2: register-conservative (<= 8 vec4 accumulators; round 1 used 16 on the pool-fused layers). The Pixel (Mali-G710)
// ran opt1 fp32 2x slower than the 4-accumulator oc4px4 kernel with the round-1 defaults (VERIFY_1 finding 2); mobile
// register files hold ~64 fp32 regs/thread at full occupancy. Tuned values (`qinfer tune`, --tune) override this.
static std::vector<int> conv3x3_default(const LayerDesc& L, bool pool) {
  int px = L.w >= 48 ? 4 : 2, ocb = (L.w >= 48 && !pool) ? 2 : 1;
  if (c4of(L.cout) % ocb) ocb = 1;
  int wgx = std::min(16, pow2ceil(L.w / px)), wgy = 64 / wgx;
  return {wgx, wgy, ocb, px};
}

static void conv3x3_c4(Engine& e, const LayerDesc& L, Kernel& k) {
  bool planar = L.in[0] == "image";
  // round 3 (--f32-tensors): fp32-stored input and/or output inside an fp16-storage network
  bool half = e.actEb() == 2;
  bool in32 = half && !planar && e.T(L.in[0]).eb == 4, out32 = half && e.T(L.out).eb == 4;
  bool full32 = out32 && (planar || in32);  // whole layer in fp32 storage: run the fp32 shader with fp32 weights
  // round 3 Mali variant c4m/c4mp: fp32 or f16s math, non-planar input, texel weights; otherwise falls back to c4tw/c4twp
  bool mali = k.variant == "c4m" || k.variant == "c4mp";
  if (mali && (planar || full32 || !(e.precisionFor(L.name) == "f16s" || !half))) {
    k.variant = k.variant == "c4mp" ? "c4twp" : "c4tw";
    mali = false;
  }
  // round 2 texture-path variants: c4t/c4tp = input + weights via uniform texel buffers, c4tw/c4twp = weights only
  bool texIn = (k.variant == "c4t" || k.variant == "c4tp") && !planar;
  bool texW = mali || k.variant == "c4t" || k.variant == "c4tp" || k.variant == "c4tw" || k.variant == "c4twp";
  if ((in32 || out32) && e.precisionFor(L.name) != "f16s")
    fatal("%s: fp32-stored tensors (--f32-tensors) need f16s math on this layer", L.name.c_str());
  if (out32 && !full32) fatal("%s: fp32 output %s needs a planar or fp32 input", L.name.c_str(), L.out.c_str());
  if (full32 && !L.poolOut.empty() && isPoolVariant(k.variant) && e.T(L.poolOut).eb != 4)
    fatal("%s: fp32 output with a fused fp16 pool is unsupported", L.name.c_str());
  if (in32 && !full32) texIn = false;  // fp32 input via storage buffer (IN_F32 shaders)
  VkFormat tf = half && !full32 ? VK_FORMAT_R16G16B16A16_SFLOAT : VK_FORMAT_R32G32B32A32_SFLOAT;
  if (texW && (!e.ctx.texelOk(tf, (uint64_t)c4of(L.cin) * L.h * L.w) || !e.ctx.texelOk(tf, 1u << 16))) {
    fprintf(stderr, "[engine] %s: uniform texel buffers unsupported for this format/size: using storage buffers\n", L.name.c_str());
    texIn = texW = false;
    if (mali) k.variant = k.variant == "c4mp" ? "c4p" : "c4", mali = false;
  }
  if (planar && L.cin > 4) fatal("%s: planar input supports <= 4 channels", L.name.c_str());
  int boff;
  std::vector<float> v = packBlocks(e.weight(L.wname), e.weight(L.bname), L.cin, L.cout, 9, false, &boff);
  // --w32: fp32 weights with fp16 activations (texel path any math; storage-buffer path f16s math only, W32 shader)
  bool w32sb = !full32 && !texW && e.w32For(L.name) && e.actEb() == 2 && e.precisionFor(L.name) == "f16s";
  bool w32 = full32 || (texW && e.w32For(L.name) && e.actEb() == 2) || w32sb;
  VkFormat wf = w32 ? VK_FORMAT_R32G32B32A32_SFLOAT : tf;
  Bind wb = w32 ? e.addPacked(v) : e.addPackedAct(v);
  int web = w32 ? 4 : e.actEb();
  bool pool = convPool(k, L);
  bool writeFull = !pool || L.keepFull;
  int CI4 = c4of(L.cin), CO4 = c4of(L.cout), eb = e.actEb();
  if (full32) eb = 4;
  if (mali)
    k.shader = std::string("conv3x3_m") + (!half ? "__f32" : in32 ? "__f16s_i32" : "__f16s");
  else if (full32)
    k.shader = std::string("conv3x3_c4__f32") + (planar ? "_pl" : "") + (texIn ? "_t" : texW ? (planar ? "tw" : "_tw") : "");
  else if (in32)
    k.shader = std::string("conv3x3_c4__f16s_i32") + (texW ? "tw" : w32sb ? "w32" : "");
  else
    k.shader = std::string("conv3x3_c4") + e.shaderSuffix(L.name) + (planar ? "_pl" : "") + (texIn ? "_t" : texW ? (planar ? "tw" : "_tw") : w32sb ? (planar ? "w32" : "_w32") : "");
  k.binds = {e.actBind(L.in[0]), wb, e.actBind(L.out), e.actBind(pool ? L.poolOut : L.out)};
  if (texW) {
    if (!e.ctx.texelOk(wf, wb.size / (web * 4))) fatal("%s: weight texel buffer too large", L.name.c_str());
    const VkDescriptorType SB = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, TB = VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER;
    k.btypes = {texIn ? TB : SB, TB, SB, SB};
    k.bfmts = {tf, wf, VK_FORMAT_UNDEFINED, VK_FORMAT_UNDEFINED};
  }
  k.pushI(planar ? 1 : CI4); k.pushI(CO4); k.pushI(L.h); k.pushI(L.w); k.pushI(L.relu); k.pushI(boff); k.pushI(writeFull);
  if (pool) k.writes = writeFull ? std::vector<std::string>{L.out, L.poolOut} : std::vector<std::string>{L.poolOut};
  if (mali) {
    k.cfgNames = {"wgx", "wgy", "ocb", "px", "rm", "sg"};
    k.reconfig = conv3x3m_reconfig;
    std::vector<int> d = conv3x3_default(L, pool);
    d.push_back(1);
    setCfg(e, L, k, d);
  } else {
    if (e.unroll) k.shader += "_u";
    k.cfgNames = {"wgx", "wgy", "ocb", "px", "sg"};
    k.reconfig = conv3x3_reconfig;
    setCfg(e, L, k, conv3x3_default(L, pool));
  }
  double hw = (double)L.h * L.w;
  k.flops = 2.0 * L.cin * 9 * L.cout * hw;  // ORIGINAL direct-conv FLOPs
  k.bytes = (planar ? 4.0 * L.cin * hw : (double)CI4 * 4 * hw * (in32 ? 4 : eb)) + (writeFull ? (double)CO4 * 4 * hw * eb : 0.0) +
            (pool ? (double)CO4 * 4 * hw / 4 * eb : 0.0) + (double)v.size() * web;
}

// Round A: fp32-stored input (--f32-tensors) of a Winograd layer in an fp16-storage network (f16s math; fp32 output unsupported).
static bool wgIn32(const Engine& e, const LayerDesc& L, const Kernel& k, bool pool) {
  if (e.actEb() != 2) return false;
  if (e.T(L.out).eb == 4 || (pool && e.T(L.poolOut).eb == 4)) fatal("%s (%s): fp32-stored output is unsupported", L.name.c_str(), k.variant.c_str());
  bool in32 = e.T(L.in[0]).eb == 4;
  if (in32 && e.precisionFor(L.name) != "f16s") fatal("%s: fp32-stored input %s needs f16s math", L.name.c_str(), L.in[0].c_str());
  return in32;
}

// ---------------- conv3x3 wg2 / wg2p: fused Winograd F(2x2,3x3) ----------------
static bool wg2_reconfig(const Engine& e, const LayerDesc& L, Kernel& k, const std::vector<int>& cIn) {
  std::vector<int> c = cIn;  // round A: optional trailing sg
  if (!takeSg(e, k, c, 3)) return false;
  int wgx = c[0], wgy = c[1], ocb = c[2], co4 = c4of(L.cout);
  if (!wgOk(e, wgx, wgy) || ocb < 1 || co4 % ocb || ocb > 2 || L.w % 2 || L.h % 2) return false;
  k.cfg = c; k.cfg.push_back((int)k.sg);
  k.spec = {(uint32_t)wgx, (uint32_t)wgy, (uint32_t)ocb, convPool(k, L) ? 1u : 0u};
  k.groups[0] = cdiv(L.w / 2, wgx); k.groups[1] = cdiv(L.h / 2, wgy); k.groups[2] = co4 / ocb;
  return true;
}

static void conv3x3_wg2(Engine& e, const LayerDesc& L, Kernel& k) {
  if (L.in[0] == "image") {  // c1 (3 planar input channels): Winograd gains nothing there; use the direct kernel
    k.variant = k.variant == "wg2p" ? "c4p" : k.variant == "wg2twp" ? "c4twp" : k.variant == "wg2tw" ? "c4tw" : "c4";
    conv3x3_c4(e, L, k);
    return;
  }
  const float* w = e.weight(L.wname);
  const float* b = e.weight(L.bname);
  int CI4 = c4of(L.cin), CO4 = c4of(L.cout), eb = e.actEb();
  // U = G g G^T per (oc, ic), in double; G = [1 0 0; .5 .5 .5; .5 -.5 .5; 0 0 1]
  const double G[4][3] = {{1, 0, 0}, {.5, .5, .5}, {.5, -.5, .5}, {0, 0, 1}};
  size_t nb = (size_t)CO4 * CI4 * 16 * 16;
  std::vector<float> v(nb + (size_t)CO4 * 4, 0.0f);
  for (int oc = 0; oc < L.cout; ++oc)
    for (int ic = 0; ic < L.cin; ++ic) {
      const float* g = w + ((size_t)oc * L.cin + ic) * 9;
      double t[4][3];
      for (int i = 0; i < 4; ++i)
        for (int c = 0; c < 3; ++c) t[i][c] = G[i][0] * g[c] + G[i][1] * g[3 + c] + G[i][2] * g[6 + c];
      for (int i = 0; i < 4; ++i)
        for (int jj = 0; jj < 4; ++jj) {
          double u = t[i][0] * G[jj][0] + t[i][1] * G[jj][1] + t[i][2] * G[jj][2];
          int gg = oc / 4, row = oc % 4, j = ic / 4, col = ic % 4, pos = i * 4 + jj;
          v[((((size_t)gg * CI4 + j) * 16 + pos) * 4 + col) * 4 + row] = (float)u;
        }
    }
  for (int oc = 0; oc < L.cout; ++oc) v[nb + oc] = b[oc];
  int boff = (int)(nb / 4);
  bool pool = convPool(k, L), writeFull = !pool || L.keepFull;
  bool in32 = wgIn32(e, L, k, pool);  // round A: --f32-tensors e1a feeding a Winograd layer
  k.shader = in32 ? std::string("conv3x3_wg2__f16s_i32") : std::string("conv3x3_wg2") + e.shaderSuffix(L.name);
  k.binds = {e.actBind(L.in[0]), Bind{}, e.actBind(L.out), e.actBind(pool ? L.poolOut : L.out)};
  int web;
  if (bindWeights(e, k, v, k.variant == "wg2tw" || k.variant == "wg2twp", &web)) k.shader += "_tw";
  k.pushI(CI4); k.pushI(CO4); k.pushI(L.h); k.pushI(L.w); k.pushI(L.relu); k.pushI(boff); k.pushI(writeFull);
  if (pool) k.writes = writeFull ? std::vector<std::string>{L.out, L.poolOut} : std::vector<std::string>{L.poolOut};
  if (e.unroll && !in32) k.shader += "_u";
  k.cfgNames = {"wgx", "wgy", "ocb", "sg"};
  k.reconfig = wg2_reconfig;
  int dx = std::min(16, pow2ceil(L.w / 2));
  setCfg(e, L, k, {dx, 64 / dx, 1});
  double hw = (double)L.h * L.w;
  k.flops = 2.0 * L.cin * 9 * L.cout * hw;  // ORIGINAL direct-conv FLOPs (Winograd shows as an effective rate)
  k.bytes = (double)CI4 * 4 * hw * eb + (writeFull ? (double)CO4 * 4 * hw * eb : 0.0) + (pool ? (double)CO4 * hw * eb : 0.0) +
            (double)v.size() * web;
}

// ---------------- round A: conv3x3 wg4 / wg4p / wg4tw / wg4twp: fused Winograd F(4x4,3x3), fp32 math ----------------
static bool wg4_reconfig(const Engine& e, const LayerDesc& L, Kernel& k, const std::vector<int>& cIn) {
  std::vector<int> c = cIn;
  if (!takeSg(e, k, c, 3)) return false;
  int wgx = c[0], wgy = c[1], ocb = c[2], co4 = c4of(L.cout);
  if (!wgOk(e, wgx, wgy) || ocb < 1 || ocb > 2 || co4 % ocb || L.w % 4 || L.h % 4) return false;
  k.cfg = c; k.cfg.push_back((int)k.sg);
  k.spec = {(uint32_t)wgx, (uint32_t)wgy, (uint32_t)ocb, convPool(k, L) ? 1u : 0u};
  k.groups[0] = cdiv(L.w / 4, wgx); k.groups[1] = cdiv(L.h / 4, wgy); k.groups[2] = co4 / ocb;
  return true;
}

static void conv3x3_wg4(Engine& e, const LayerDesc& L, Kernel& k) {
  if (L.in[0] == "image") {  // c1 (3 planar input channels): direct kernel, as for wg2
    k.variant = k.variant == "wg4p" ? "c4p" : k.variant == "wg4twp" ? "c4twp" : k.variant == "wg4tw" ? "c4tw" : "c4";
    conv3x3_c4(e, L, k);
    return;
  }
  std::string prec = e.precisionFor(L.name);
  if (prec != "fp32" && prec != "f16s") fatal("%s: wg4 runs fp32 math only (precision fp32 or f16s, got %s)", L.name.c_str(), prec.c_str());
  const float* w = e.weight(L.wname);
  const float* b = e.weight(L.bname);
  int CI4 = c4of(L.cin), CO4 = c4of(L.cout), eb = e.actEb();
  const double G[6][3] = {{1.0 / 4, 0, 0}, {-1.0 / 6, -1.0 / 6, -1.0 / 6}, {-1.0 / 6, 1.0 / 6, -1.0 / 6},
                          {1.0 / 24, 1.0 / 12, 1.0 / 6}, {1.0 / 24, -1.0 / 12, 1.0 / 6}, {0, 0, 1}};
  size_t nb = (size_t)CO4 * CI4 * 36 * 16;
  std::vector<float> v(nb + (size_t)CO4 * 4, 0.0f);
  for (int oc = 0; oc < L.cout; ++oc)
    for (int ic = 0; ic < L.cin; ++ic) {
      const float* g = w + ((size_t)oc * L.cin + ic) * 9;
      double t[6][3];
      for (int i = 0; i < 6; ++i)
        for (int c = 0; c < 3; ++c) t[i][c] = G[i][0] * g[c] + G[i][1] * g[3 + c] + G[i][2] * g[6 + c];
      for (int i = 0; i < 6; ++i)
        for (int jj = 0; jj < 6; ++jj) {
          double u = t[i][0] * G[jj][0] + t[i][1] * G[jj][1] + t[i][2] * G[jj][2];
          int gg = oc / 4, row = oc % 4, j = ic / 4, col = ic % 4, pos = i * 6 + jj;
          v[((((size_t)gg * CI4 + j) * 36 + pos) * 4 + col) * 4 + row] = (float)u;
        }
    }
  for (int oc = 0; oc < L.cout; ++oc) v[nb + oc] = b[oc];
  int boff = (int)(nb / 4);
  bool pool = convPool(k, L), writeFull = !pool || L.keepFull;
  bool in32 = wgIn32(e, L, k, pool);
  k.shader = std::string("conv3x3_wg4__") + (eb == 2 ? "f16s" : "f32") + (in32 ? "_i32" : "");
  k.binds = {e.actBind(L.in[0]), Bind{}, e.actBind(L.out), e.actBind(pool ? L.poolOut : L.out)};
  int web;
  if (bindWeights(e, k, v, k.variant == "wg4tw" || k.variant == "wg4twp", &web)) k.shader += "_tw";
  k.pushI(CI4); k.pushI(CO4); k.pushI(L.h); k.pushI(L.w); k.pushI(L.relu); k.pushI(boff); k.pushI(writeFull);
  if (pool) k.writes = writeFull ? std::vector<std::string>{L.out, L.poolOut} : std::vector<std::string>{L.poolOut};
  k.cfgNames = {"wgx", "wgy", "ocb", "sg"};
  k.reconfig = wg4_reconfig;
  int dx = std::min(16, pow2ceil(L.w / 4));
  setCfg(e, L, k, {dx, 64 / dx, 1});
  double hw = (double)L.h * L.w;
  k.flops = 2.0 * L.cin * 9 * L.cout * hw;  // ORIGINAL direct-conv FLOPs
  k.bytes = (double)CI4 * 4 * hw * (in32 ? 4 : eb) + (writeFull ? (double)CO4 * 4 * hw * eb : 0.0) + (pool ? (double)CO4 * hw * eb : 0.0) +
            (double)v.size() * web;
}

// ---------------- convt2x2 c4 ----------------
static bool convt_reconfig(const Engine& e, const LayerDesc& L, Kernel& k, const std::vector<int>& cIn) {
  std::vector<int> c = cIn;  // round A: optional trailing sg
  if (!takeSg(e, k, c, 3)) return false;
  int wgx = c[0], wgy = c[1], ocb = c[2], co4 = c4of(L.cout);
  if (!wgOk(e, wgx, wgy) || ocb < 1 || co4 % ocb || ocb * 4 > 32) return false;
  k.cfg = c; k.cfg.push_back((int)k.sg);
  k.spec = {(uint32_t)wgx, (uint32_t)wgy, (uint32_t)ocb};
  k.groups[0] = cdiv(L.w, wgx); k.groups[1] = cdiv(L.h, wgy); k.groups[2] = co4 / ocb;
  return true;
}

static void convt2x2_c4(Engine& e, const LayerDesc& L, Kernel& k) {
  int boff;
  std::vector<float> v = packBlocks(e.weight(L.wname), e.weight(L.bname), L.cin, L.cout, 4, true, &boff);
  int CI4 = c4of(L.cin), CO4 = c4of(L.cout), eb = e.actEb();
  k.shader = std::string("convt2x2_c4") + e.shaderSuffix(L.name);
  k.binds = {e.actBind(L.in[0]), Bind{}, e.actBind(L.out)};
  int web;
  if (bindWeights(e, k, v, k.variant == "c4tw", &web)) k.shader += "_tw";
  k.pushI(CI4); k.pushI(CO4); k.pushI(L.h); k.pushI(L.w); k.pushI(L.relu); k.pushI(boff);
  k.cfgNames = {"wgx", "wgy", "ocb", "sg"};
  k.reconfig = convt_reconfig;
  setCfg(e, L, k, {8, 8, 2});
  k.flops = 2.0 * L.cin * L.cout * (2 * L.h) * (2 * L.w);
  k.bytes = (double)CI4 * 4 * L.h * L.w * eb + (double)CO4 * 4 * 4 * L.h * L.w * eb + (double)v.size() * web;
}

// ---------------- maxpool2 c4 / fused ----------------
static void maxpool2_c4(Engine& e, const LayerDesc& L, Kernel& k) {
  int C4 = c4of(L.cin), eb = e.actEb();
  k.shader = std::string("maxpool2_c4") + e.shaderSuffix();
  k.binds = {e.actBind(L.in[0]), e.actBind(L.out)};
  k.pushI(C4); k.pushI(L.h); k.pushI(L.w);
  k.groups[0] = cdiv(L.w / 2, 16); k.groups[1] = cdiv(L.h / 2, 4); k.groups[2] = C4;
  double outN = (double)C4 * 4 * (L.h / 2) * (L.w / 2);
  k.flops = 3.0 * L.cin * (L.h / 2) * (L.w / 2);
  k.bytes = eb * (outN * 4 + outN);
}

static void fused_skip(Engine& e, const LayerDesc& L, Kernel& k) {
  k.skip = true;
  k.shader = "(fused)";
  (void)e; (void)L;
}

// ---------------- head_reduce c4 (with c12 fused) ----------------
static void head_reduce_c4(Engine& e, const LayerDesc& L, Kernel& k) {
  // head_reduce_c4.comp hard-codes the teacher's widths (8 hd0 groups, 32 e4b groups); the NCHW production path
  // (head_reduce v1) is the width-generic one.
  if (e.T("hd0").shape[1] != 32 || e.bottleneckCh != 128)
    fatal("head_reduce=c4 supports only the teacher widths (hd0 32, e4b 128); use the NCHW variants (e.g. ocbtw)");
  uint32_t n = 0;
  const float* grid = e.weight("kp_grid", nullptr, &n);
  const float* w = e.weight("c12.w");  // [3][32][1][1]
  const float* b = e.weight("c12.b");
  std::vector<float> v(128 + n, 0.0f);
  memcpy(v.data(), w, 96 * 4);
  memcpy(v.data() + 96, b, 3 * 4);
  memcpy(v.data() + 128, grid, n * 4);
  k.shader = std::string("head_reduce_c4") + e.shaderSuffix();
  k.binds = {e.actBind("hd0"), e.actBind("e4b"), e.addPacked(v), e.actBind("head"), e.actBind("logits")};
  k.pushF((float)e.constant("softmax_beta"));
  k.groups[0] = 3 + 32;
  k.writes = {"head", "logits"};
  int eb = e.actEb();
  k.flops = 2.0 * 3 * 32 * 2304 + 3.0 * 2304 * 8 + 128.0 * 576 * 2;
  k.bytes = (double)eb * (32 * 2304 + 128 * 576) + 4.0 * (3 * 2304 * 3 + 2304 * 2 + 3 * 2304);
  (void)L;
}

void registerKernelsC4() {
  static bool done = false;
  if (done) return;
  done = true;
  KernelRegistry::add("conv3x3", "c4", conv3x3_c4, L_C4);
  KernelRegistry::add("conv3x3", "c4p", conv3x3_c4, L_C4);
  KernelRegistry::add("conv3x3", "c4t", conv3x3_c4, L_C4);    // round 2: texture path (input + weights)
  KernelRegistry::add("conv3x3", "c4tp", conv3x3_c4, L_C4);
  KernelRegistry::add("conv3x3", "c4tw", conv3x3_c4, L_C4);   // round 2: texture path for weights only
  KernelRegistry::add("conv3x3", "c4twp", conv3x3_c4, L_C4);
  KernelRegistry::add("conv3x3", "c4m", conv3x3_c4, L_C4);    // round 3: Mali-oriented direct conv (conv3x3_m.comp)
  KernelRegistry::add("conv3x3", "c4mp", conv3x3_c4, L_C4);
  KernelRegistry::add("conv3x3", "wg2", conv3x3_wg2, L_C4);
  KernelRegistry::add("conv3x3", "wg2p", conv3x3_wg2, L_C4);
  KernelRegistry::add("maxpool2", "c4", maxpool2_c4, L_C4);
  KernelRegistry::add("maxpool2", "fused", fused_skip, L_ANY);  // round A: also fuses into the NCHW a4p/a4tp convs
  KernelRegistry::add("convt2x2", "c4", convt2x2_c4, L_C4);
  KernelRegistry::add("convt2x2", "c4tw", convt2x2_c4, L_C4);  // round 2: weights via texel buffer
  KernelRegistry::add("conv3x3", "wg2tw", conv3x3_wg2, L_C4);   // round 2: Winograd with U via texel buffer
  KernelRegistry::add("conv3x3", "wg2twp", conv3x3_wg2, L_C4);
  KernelRegistry::add("conv1x1", "fused", fused_skip, L_C4);
  KernelRegistry::add("conv3x3", "wg4", conv3x3_wg4, L_C4);     // round A: Winograd F(4x4,3x3), fp32 math
  KernelRegistry::add("conv3x3", "wg4p", conv3x3_wg4, L_C4);
  KernelRegistry::add("conv3x3", "wg4tw", conv3x3_wg4, L_C4);
  KernelRegistry::add("conv3x3", "wg4twp", conv3x3_wg4, L_C4);
  KernelRegistry::presets()["opt4w"] = "conv3x3=wg4p,maxpool2=fused,convt2x2=c4,conv1x1=fused,head_reduce=c4,head_mlp=par";
  KernelRegistry::presets()["opt4wtw"] = "conv3x3=wg4twp,maxpool2=fused,convt2x2=c4tw,conv1x1=fused,head_reduce=c4,head_mlp=par";
  KernelRegistry::add("head_reduce", "c4", head_reduce_c4, L_C4);
  KernelRegistry::presets()["opt1"] = "conv3x3=c4p,maxpool2=fused,convt2x2=c4,conv1x1=fused,head_reduce=c4,head_mlp=par";
  // Winograd for the >=32-input-channel 3x3 convs (c1 falls back to direct inside the factory)
  KernelRegistry::presets()["opt1w"] = "conv3x3=wg2p,maxpool2=fused,convt2x2=c4,conv1x1=fused,head_reduce=c4,head_mlp=par";
  // round 2: texture-path direct conv (A/B against opt1 on every device; Adreno-specific benefit unverified)
  KernelRegistry::presets()["opt2t"] = "conv3x3=c4tp,maxpool2=fused,convt2x2=c4tw,conv1x1=fused,head_reduce=c4,head_mlp=par";
  KernelRegistry::presets()["opt2tw"] = "conv3x3=c4twp,maxpool2=fused,convt2x2=c4tw,conv1x1=fused,head_reduce=c4,head_mlp=par";
  // opt2 = opt1 kernels (storage-buffer inputs AND weights): the fastest fp16-WEIGHT config on the Pixel 7 Pro (f16s, tuned on
  // device: opt1 19.0-20.7 ms vs opt2tw 25.5-27.0) and the AMD iGPU (5.56 vs 6.21 ms); only the RTX 3060 prefers opt2tw. It fails
  // the strict accuracy budget (fp16 weights). The resumed round 2 made opt2tw + f16s + --w32 the engine default instead (fp32
  // texel weights pass the strict budget; fp32 weights through storage buffers are 1.5-3x slower on Mali: 38.8 vs 25.5 ms).
  KernelRegistry::presets()["opt2"] = KernelRegistry::presets()["opt1"];
  // round 3: opt2tw with the Mali-oriented conv (c1 = planar falls back to c4twp inside the factory)
  KernelRegistry::presets()["opt3m"] = "conv3x3=c4mp,maxpool2=fused,convt2x2=c4tw,conv1x1=fused,head_reduce=c4,head_mlp=par";
  KernelRegistry::presets()["opt2wtw"] = "conv3x3=wg2twp,maxpool2=fused,convt2x2=c4tw,conv1x1=fused,head_reduce=c4,head_mlp=par";
  KernelRegistry::presets()["opt1_nofuse"] = "conv3x3=c4,maxpool2=c4,convt2x2=c4,conv1x1=fused,head_reduce=c4,head_mlp=par";
}

}  // namespace qi
