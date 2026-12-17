// v1 kernel factories: simple fp32 kernels for every op, plus one register-blocked conv3x3 variant (oc4px4)
// that demonstrates weight pre-packing and A/B selection. To add a variant: write shaders/<name>.comp,
// add a factory here and register it under (op, variant) in registerKernelsV1().
#include <cstring>
#include "engine.h"

namespace qi {

static uint32_t cdiv(uint32_t a, uint32_t b) { return (a + b - 1) / b; }

// fp32 OIHW weights followed by bias, as one packed region. Returns the bias offset in floats.
static Bind packIdentity(Engine& e, const LayerDesc& L, int* boff) {
  uint32_t nw = 0, nb = 0;
  const float* w = e.weight(L.wname, nullptr, &nw);
  const float* b = e.weight(L.bname, nullptr, &nb);
  std::vector<float> v(nw + nb);
  memcpy(v.data(), w, nw * 4);
  memcpy(v.data() + nw, b, nb * 4);
  *boff = (int)nw;
  return e.addPacked(v);
}

static void convStats(Kernel& k, const LayerDesc& L, int kk, int oh, int ow) {
  k.flops = 2.0 * L.cin * kk * L.cout * oh * ow;
  k.bytes = 4.0 * ((double)L.cin * L.h * L.w + (double)L.cout * oh * ow + (double)L.cin * kk * L.cout + L.cout);
}

// conv3x3 v1: one invocation per output element, OIHW weights.
static void conv3x3_v1(Engine& e, const LayerDesc& L, Kernel& k) {
  int boff;
  Bind wb = packIdentity(e, L, &boff);
  k.shader = "conv3x3_v1";
  k.binds = {e.actBind(L.in[0]), wb, e.actBind(L.out)};
  k.pushI(L.cin); k.pushI(L.cout); k.pushI(L.h); k.pushI(L.w); k.pushI(L.relu); k.pushI(boff);
  k.groups[0] = cdiv(L.w, 16); k.groups[1] = cdiv(L.h, 16); k.groups[2] = L.cout;
  convStats(k, L, 9, L.h, L.w);
}

// conv3x3 oc4px4: each invocation computes 4 output channels x 4 horizontal pixels.
// Weights packed as vec4[cout/4][cin][9] (component = output channel within group), bias vec4[cout/4].
static void conv3x3_oc4px4(Engine& e, const LayerDesc& L, Kernel& k) {
  if (L.cout % 4 || L.w % 4) fatal("oc4px4 needs cout%%4==0 and w%%4==0 (%s)", L.name.c_str());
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
  k.shader = "conv3x3_oc4px4";
  k.binds = {e.actBind(L.in[0]), e.addPacked(v), e.actBind(L.out)};
  k.pushI(L.cin); k.pushI(L.cout); k.pushI(L.h); k.pushI(L.w); k.pushI(L.relu); k.pushI((int)(boffF / 4));
  k.groups[0] = cdiv(L.w / 4, 8); k.groups[1] = cdiv(L.h, 8); k.groups[2] = G;
  convStats(k, L, 9, L.h, L.w);
}

static void maxpool2_v1(Engine& e, const LayerDesc& L, Kernel& k) {
  k.shader = "maxpool2_v1";
  k.binds = {e.actBind(L.in[0]), e.actBind(L.out)};
  k.pushI(L.cin); k.pushI(L.h); k.pushI(L.w);
  k.groups[0] = cdiv(L.w / 2, 16); k.groups[1] = cdiv(L.h / 2, 16); k.groups[2] = L.cin;
  double outN = (double)L.cin * (L.h / 2) * (L.w / 2);
  k.flops = 3.0 * outN;
  k.bytes = 4.0 * ((double)L.cin * L.h * L.w + outN);
}

// ConvTranspose k2 s2 (weight [cin,cout,2,2]); one invocation per output element.
static void convt2x2_v1(Engine& e, const LayerDesc& L, Kernel& k) {
  int boff;
  Bind wb = packIdentity(e, L, &boff);
  k.shader = "convt2x2_v1";
  k.binds = {e.actBind(L.in[0]), wb, e.actBind(L.out)};
  k.pushI(L.cin); k.pushI(L.cout); k.pushI(L.h); k.pushI(L.w); k.pushI(L.relu); k.pushI(boff);
  k.groups[0] = cdiv(2 * L.w, 16); k.groups[1] = cdiv(2 * L.h, 16); k.groups[2] = L.cout;
  k.flops = 2.0 * L.cin * L.cout * (2 * L.h) * (2 * L.w);
  k.bytes = 4.0 * ((double)L.cin * L.h * L.w + (double)L.cout * 4 * L.h * L.w + (double)L.cin * L.cout * 4 + L.cout);
}

static void conv1x1_v1(Engine& e, const LayerDesc& L, Kernel& k) {
  int boff;
  Bind wb = packIdentity(e, L, &boff);
  k.shader = "conv1x1_v1";
  k.binds = {e.actBind(L.in[0]), wb, e.actBind(L.out)};
  k.pushI(L.cin); k.pushI(L.cout); k.pushI(L.h); k.pushI(L.w); k.pushI(L.relu); k.pushI(boff);
  k.groups[0] = cdiv(L.w, 16); k.groups[1] = cdiv(L.h, 16); k.groups[2] = L.cout;
  convStats(k, L, 1, L.h, L.w);
}

// head_reduce: WGs 0..2 = sigmoid heatmaps + softmax(beta*logits) decode per keypoint; WGs 3..3+cb = e4b channel mean/max.
static void head_reduce_v1(Engine& e, const LayerDesc& L, Kernel& k) {
  uint32_t n = 0;
  const float* grid = e.weight("kp_grid", nullptr, &n);
  k.shader = "head_reduce_v1";
  k.binds = {e.actBind("logits"), e.actBind("e4b"), e.addPacked(std::vector<float>(grid, grid + n)), e.actBind("head")};
  const int cb = e.bottleneckCh;
  k.pushF((float)e.constant("softmax_beta"));
  k.pushI(cb);
  k.groups[0] = 3 + cb;
  k.flops = 3.0 * 2304 * 8 + (double)cb * 576 * 2;
  k.bytes = 4.0 * (3 * 2304 * 3 + 2304 * 2 + (double)cb * 576);
  (void)L;
}

// head_mlp: presence Gemm + sigmoid, angle features, MLP 18->64->64->2, tanh / sigma. One workgroup of 64.
static void head_mlp_v1(Engine& e, const LayerDesc& L, Kernel& k) {
  const char* names[] = {"pres.w", "pres.b", "a0.w", "a0.b", "a1.w", "a1.b", "a2.w", "a2.b"};
  std::vector<float> v;
  int offs[8];
  for (int i = 0; i < 8; ++i) {
    uint32_t n = 0;
    const float* p = e.weight(names[i], nullptr, &n);
    offs[i] = (int)v.size();
    v.insert(v.end(), p, p + n);
  }
  k.shader = "head_mlp_v1";
  k.binds = {e.actBind("head"), e.actBind("view"), e.addPacked(v)};
  for (int i = 0; i < 8; ++i) k.pushI(offs[i]);
  k.pushF((float)e.constant("sigma_a")); k.pushF((float)e.constant("sigma_b"));
  k.pushF((float)e.constant("angle_scale_deg")); k.pushF((float)e.constant("sigma_scale_deg"));
  k.pushF((float)e.constant("cos_clip_min"));
  const int np = 2 * e.bottleneckCh + 3;  // presence Gemm input: [mean | max | max logit]
  std::vector<int> ps, a0, a1, a2;
  e.weight("pres.w", &ps); e.weight("a0.w", &a0); e.weight("a1.w", &a1); e.weight("a2.w", &a2);
  if (ps != std::vector<int>{3, np} || a0 != std::vector<int>{64, 18} || a1 != std::vector<int>{64, 64} || a2 != std::vector<int>{2, 64})
    fatal("head_mlp: presence/angle weight shapes do not match the shader (pres [3,%d], angle 18->64->64->2)", np);
  k.pushI(np);
  k.groups[0] = 1;
  k.flops = 2.0 * (3 * np + 64 * 18 + 64 * 64 + 2 * 64);
  k.bytes = 4.0 * (v.size() + np + 8 + 20);
  (void)L;
}

// head_mlp 'par': identical packing, presence Gemm parallelised over the 64 threads (shaders/head_mlp_par.comp).
static void head_mlp_par(Engine& e, const LayerDesc& L, Kernel& k) {
  head_mlp_v1(e, L, k);
  k.shader = "head_mlp_par";
}

void registerKernelsV1() {
  static bool done = false;
  if (done) return;
  done = true;
  KernelRegistry::add("conv3x3", "v1", conv3x3_v1);
  KernelRegistry::add("conv3x3", "oc4px4", conv3x3_oc4px4);
  KernelRegistry::add("maxpool2", "v1", maxpool2_v1);
  KernelRegistry::add("convt2x2", "v1", convt2x2_v1);
  KernelRegistry::add("conv1x1", "v1", conv1x1_v1);
  KernelRegistry::add("head_reduce", "v1", head_reduce_v1);
  KernelRegistry::add("head_mlp", "v1", head_mlp_v1, L_ANY);  // reads/writes only the plain fp32 head region
  KernelRegistry::add("head_mlp", "par", head_mlp_par, L_ANY);
}

}  // namespace qi
