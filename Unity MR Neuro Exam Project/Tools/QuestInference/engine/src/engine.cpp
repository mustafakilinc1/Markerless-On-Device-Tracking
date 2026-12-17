#include "engine.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <cctype>
#include <cmath>
#include <sstream>

namespace qi {

std::map<std::string, std::map<std::string, KernelFactory>>& KernelRegistry::table() {
  static std::map<std::string, std::map<std::string, KernelFactory>> t;
  return t;
}
std::map<std::string, std::map<std::string, int>>& KernelRegistry::layouts() {
  static std::map<std::string, std::map<std::string, int>> t;
  return t;
}
std::map<std::string, std::string>& KernelRegistry::presets() {
  static std::map<std::string, std::string> t;
  return t;
}

uint16_t floatToHalf(float f) {
  uint32_t x;
  memcpy(&x, &f, 4);
  uint32_t sign = (x >> 16) & 0x8000u, mant = x & 0x7fffffu;
  int e = (int)((x >> 23) & 0xff);
  if (e == 255) return (uint16_t)(sign | 0x7c00u | (mant ? 0x200u : 0));
  int he = e - 127 + 15;
  if (he >= 31) return (uint16_t)(sign | 0x7c00u);
  if (he <= 0) {  // subnormal / zero
    if (he < -10) return (uint16_t)sign;
    mant |= 0x800000u;
    int shift = 14 - he;
    uint32_t hm = mant >> shift, rem = mant & ((1u << shift) - 1), half = 1u << (shift - 1);
    if (rem > half || (rem == half && (hm & 1))) ++hm;
    return (uint16_t)(sign | hm);
  }
  uint32_t hm = mant >> 13, rem = mant & 0x1fffu;
  uint32_t h = sign | ((uint32_t)he << 10) | hm;
  if (rem > 0x1000u || (rem == 0x1000u && (hm & 1))) ++h;  // a carry into the exponent is correct rounding
  return (uint16_t)h;
}

float halfToFloat(uint16_t h) {
  uint32_t sign = (uint32_t)(h & 0x8000u) << 16, e = (h >> 10) & 0x1f, m = h & 0x3ffu, x;
  if (e == 0) {
    if (m == 0) x = sign;
    else { e = 113; while (!(m & 0x400u)) { m <<= 1; --e; } m &= 0x3ffu; x = sign | (e << 23) | (m << 13); }
  } else if (e == 31) x = sign | 0x7f800000u | (m << 13);
  else x = sign | ((e + 112) << 23) | (m << 13);
  float f;
  memcpy(&f, &x, 4);
  return f;
}

void Engine::loadWeights(const std::string& dataDir) {
  std::vector<char> js = readFile(dataDir + "/weights.json");
  wjson = Json::parse(std::string(js.begin(), js.end()));
  wbin = readFile(dataDir + "/weights.bin");
  if (wbin.size() != (size_t)wjson["total_bytes"].num) fatal("weights.bin size mismatch");
}

const float* Engine::weight(const std::string& name, std::vector<int>* shape, uint32_t* count) const {
  for (const Json& t : wjson["tensors"].arr) {
    if (t["name"].str != name) continue;
    if (shape) { shape->clear(); for (const Json& d : t["shape"].arr) shape->push_back((int)d.num); }
    if (count) *count = (uint32_t)(t["bytes"].num / 4);
    return (const float*)(wbin.data() + (size_t)t["offset"].num);
  }
  fatal("weight %s not found", name.c_str());
}

Bind Engine::addPacked(const std::vector<float>& data) {
  size_t a = (size_t)(align_ / 4);
  size_t off = (packed.size() + a - 1) / a * a;
  packed.resize(off + data.size());
  memcpy(packed.data() + off, data.data(), data.size() * 4);
  packed.resize((packed.size() + a - 1) / a * a, 0.0f);
  return Bind{WGT, off * 4, data.size() * 4};
}

Bind Engine::addPackedAct(const std::vector<float>& data) {
  if (actEb() == 4) return addPacked(data);
  std::vector<float> w((data.size() + 1) / 2);
  for (size_t i = 0; i < data.size(); i += 2) {
    uint32_t lo = floatToHalf(data[i]), hi = i + 1 < data.size() ? floatToHalf(data[i + 1]) : 0;
    uint32_t u = lo | (hi << 16);
    memcpy(&w[i / 2], &u, 4);
  }
  return addPacked(w);
}

Tensor& Engine::alloc(const std::string& name, std::vector<int> shape) {
  Tensor t;
  t.name = name;
  t.shape = shape;
  t.count = 1;
  for (int d : shape) t.count *= (uint32_t)d;
  // c4 mode: every 4-D activation except the raw input image and the plain-fp32 logits is channel-blocked
  if (c4 && shape.size() == 4 && name != "image" && name != "logits") { t.c4 = true; t.eb = tensorEb(name); }
  t.off = arenaBytes_;
  arenaBytes_ += (t.bytes() + align_ - 1) / align_ * align_;
  tensorOrder.push_back(name);
  return tensors[name] = t;
}

Tensor& Engine::alias(const std::string& name, const std::string& base, uint32_t floatOff, std::vector<int> shape) {
  Tensor t;
  t.name = name;
  t.shape = shape;
  t.count = 1;
  for (int d : shape) t.count *= (uint32_t)d;
  t.off = T(base).off + (VkDeviceSize)floatOff * 4;
  tensorOrder.push_back(name);
  return tensors[name] = t;
}

Tensor& Engine::aliasChan(const std::string& name, const std::string& base, int chanOff, std::vector<int> shape) {
  const Tensor b = T(base);
  int HW = b.shape[2] * b.shape[3];
  if (b.c4 && chanOff % 4) fatal("aliasChan %s: channel offset %d not a multiple of 4", name.c_str(), chanOff);
  Tensor& t = alias(name, base, 0, shape);
  t.c4 = b.c4; t.eb = b.eb;
  t.off = b.off + (VkDeviceSize)chanOff * HW * b.eb;  // NCHW and NC4HW4 both: channel c starts at c*HW elements
  return t;
}

const Tensor& Engine::T(const std::string& n) const {
  auto it = tensors.find(n);
  if (it == tensors.end()) fatal("tensor %s not defined", n.c_str());
  return it->second;
}

Bind Engine::actBind(const std::string& tensor) const {
  const Tensor& t = T(tensor);
  if (t.off % ctx.props.limits.minStorageBufferOffsetAlignment) fatal("tensor %s misaligned for binding", tensor.c_str());
  return Bind{ACT, t.off, t.bytes()};
}

// Network topology (model_spec.md). Concat is free: `up` writes channels [0,cu) and the e3b producer writes [cu,cu+c3)
// of `cat`. Channel widths come from weights.json, so the teacher (ft_016: 32/64/128/128, up 64, dec 64, head 32) and the
// Quest 3 students (RobotKeypointTraining model.py STUDENT_PRESETS) share one graph. A student has a single-conv stem: no
// "c2.w", and the 2x2 pool follows c1 directly.
int Engine::outCh(const std::string& layer) const {
  std::vector<int> sh;
  weight(layer + ".w", &sh);
  return layer == "up" ? sh[1] : sh[0];  // ConvTranspose weight is [cin][cout][2][2]
}

bool Engine::hasWeight(const std::string& name) const {
  for (const Json& t : wjson["tensors"].arr)
    if (t["name"].str == name) return true;
  return false;
}

void Engine::defineNetwork() {
  const bool stem2 = hasWeight("c2.w");
  const int w1 = outCh("c1"), w2 = outCh("c3"), w3 = outCh("c5"), w4 = outCh("c7"), wu = outCh("up"), wd = outCh("c9"),
            wh = outCh("c11");
  if (stem2 && outCh("c2") != w1) fatal("weights: c2 must keep c1's width");
  if (outCh("c4") != w2 || outCh("c6") != w3 || outCh("c8") != w4 || outCh("c10") != wd) fatal("weights: DoubleConv widths differ");
  if (2 * w4 + 3 > (int)(head::PLOGIT - head::PMEAN)) fatal("weights: bottleneck %d too wide for the head scratch region", w4);
  for (int c : {w1, w2, w3, w4, wu, wd, wh})
    if (c % 4) fatal("weights: channel width %d is not a multiple of 4", c);
  bottleneckCh = w4;
  alloc("image", {1, 3, 192, 192});
  alloc("view", {1, 8});
  alloc("e1a", {1, w1, 192, 192});
  if (stem2) alloc("e1b", {1, w1, 192, 192});
  alloc("pool1", {1, w1, 96, 96});
  alloc("e2a", {1, w2, 96, 96});
  alloc("e2b", {1, w2, 96, 96});
  alloc("pool2", {1, w2, 48, 48});
  alloc("e3a", {1, w3, 48, 48});
  alloc("cat", {1, wu + w3, 48, 48});
  aliasChan("up", "cat", 0, {1, wu, 48, 48});
  aliasChan("e3b", "cat", wu, {1, w3, 48, 48});
  alloc("pool3", {1, w3, 24, 24});
  alloc("e4a", {1, w4, 24, 24});
  alloc("e4b", {1, w4, 24, 24});
  alloc("d1a", {1, wd, 48, 48});
  alloc("d1b", {1, wd, 48, 48});
  alloc("hd0", {1, wh, 48, 48});
  alloc("logits", {1, 3, 48, 48});
  alloc("head", {(int)head::TOTAL});
  alias("heatmaps", "head", head::HM, {1, 3, 48, 48});
  alias("kp_soft", "head", head::KPS, {1, 3, 2304});
  alias("keypoints_norm", "head", head::KP, {1, 3, 2});
  // pres_in = [mean(e4b) | max(e4b) | max logit] packed from PMEAN; with the teacher's 128 channels this is exactly
  // PMEAN / PMAXB / PMAXL, the fixed offsets head_common.glsl names.
  alias("presence_mean", "head", head::PMEAN, {1, w4});
  alias("presence_max_bott", "head", head::PMEAN + w4, {1, w4});
  alias("presence_max_logit", "head", head::PMEAN + 2 * w4, {1, 3});
  alias("pres_in", "head", head::PMEAN, {1, 2 * w4 + 3});
  alias("pres_logit", "head", head::PLOGIT, {1, 3});
  alias("presence", "head", head::PRES, {1, 3});
  alias("ang_in", "head", head::ANGIN, {1, 18});
  alias("ang_h0", "head", head::H0, {1, 64});
  alias("ang_h1", "head", head::H1, {1, 64});
  alias("ang_out", "head", head::AOUT, {1, 2});
  alias("angle_degrees", "head", head::ANG, {1, 1});
  alias("angle_sigma_degrees", "head", head::SIG, {1, 1});

  auto conv = [&](const char* n, const char* in, const char* out, int cin, int cout, int hw, bool relu = true,
                  const char* op = "conv3x3") {
    LayerDesc d;
    d.name = n; d.op = op; d.in = {in}; d.out = out; d.cin = cin; d.cout = cout; d.h = d.w = hw; d.relu = relu;
    d.wname = std::string(n) + ".w"; d.bname = std::string(n) + ".b";
    layers.push_back(d);
  };
  auto pool = [&](const char* n, const char* in, const char* out, int c, int hw) {
    LayerDesc d;
    d.name = n; d.op = "maxpool2"; d.in = {in}; d.out = out; d.cin = d.cout = c; d.h = d.w = hw;
    layers.push_back(d);
  };
  auto poolAfter = [&](const char* out, bool keepFull) { layers.back().poolOut = out; layers.back().keepFull = keepFull; };
  conv("c1", "image", "e1a", 3, w1, 192);
  if (stem2) conv("c2", "e1a", "e1b", w1, w1, 192);
  poolAfter("pool1", false);
  pool("p1", stem2 ? "e1b" : "e1a", "pool1", w1, 192);
  conv("c3", "pool1", "e2a", w1, w2, 96);
  conv("c4", "e2a", "e2b", w2, w2, 96);
  poolAfter("pool2", false);
  pool("p2", "e2b", "pool2", w2, 96);
  conv("c5", "pool2", "e3a", w2, w3, 48);
  conv("c6", "e3a", "e3b", w3, w3, 48);
  poolAfter("pool3", true);
  pool("p3", "e3b", "pool3", w3, 48);
  conv("c7", "pool3", "e4a", w3, w4, 24);
  conv("c8", "e4a", "e4b", w4, w4, 24);
  conv("up", "e4b", "up", w4, wu, 24, false, "convt2x2");
  conv("c9", "cat", "d1a", wu + w3, wd, 48);
  conv("c10", "d1a", "d1b", wd, wd, 48);
  conv("c11", "d1b", "hd0", wd, wh, 48);
  conv("c12", "hd0", "logits", wh, 3, 48, false, "conv1x1");
  LayerDesc hr;
  hr.name = "head_reduce"; hr.op = "head_reduce"; hr.in = {"logits", "e4b"}; hr.out = "head";
  layers.push_back(hr);
  LayerDesc hm;
  hm.name = "head_mlp"; hm.op = "head_mlp"; hm.in = {"head", "view"}; hm.out = "head";
  layers.push_back(hm);
}

static std::map<std::string, std::string> parseSpec(const std::string& spec, std::string& global) {
  std::map<std::string, std::string> m;
  std::stringstream ss(spec);
  std::string item;
  while (std::getline(ss, item, ',')) {
    if (item.empty()) continue;
    size_t eq = item.find('=');
    if (eq == std::string::npos) global = item;
    else m[item.substr(0, eq)] = item.substr(eq + 1);
  }
  return m;
}

std::vector<int> Engine::tunedCfg(const std::string& layer, const std::string& variant, const std::vector<std::string>& names) const {
  if (!hasTune || !tune.has("layers") || !tune["layers"].has(layer)) return {};
  const Json& e = tune["layers"][layer];
  if (!e.has("variant") || e["variant"].str != variant || !e.has("precision") || e["precision"].str != precisionFor(layer)) return {};
  std::vector<int> v;
  for (auto& n : names) {
    if (n == "sg" && !e["cfg"].has(n)) { v.push_back(0); continue; }  // round A: optional (older tune files have no sg)
    if (!e["cfg"].has(n)) return {};
    v.push_back((int)e["cfg"][n].num);
  }
  return v;
}

// Round A: a cfg may end with an optional subgroup size ("sg", 0 = default). Validates it, sets k.sg and strips it from c,
// so the reconfig hooks see their usual n-element cfg. Returns false if the arity or the subgroup size is invalid.
bool takeSg(const Engine& e, Kernel& k, std::vector<int>& c, size_t n) {
  if (c.size() == n) { k.sg = 0; return true; }
  if (c.size() != n + 1) return false;
  int sg = c.back();
  if (sg != 0) {
    if (sg < 0 || !e.ctx.subgroupSizeOk((uint32_t)sg)) return false;
    // workgroup must hold at least one full subgroup (c[0]*c[1] = wgx*wgy for every tunable kernel)
    if (c.size() >= 2 && c[0] * c[1] < sg) return false;
  }
  k.sg = (uint32_t)sg;
  c.pop_back();
  return true;
}

void Engine::build(const std::string& specIn) {
  registerKernelsV1();
  registerKernelsC4();
  registerKernelsA();
  std::string spec = specIn.empty() ? "v1" : specIn;
  {  // presets: a comma item naming a preset expands to its spec (later items override)
    std::stringstream ss(spec);
    std::string item, out;
    while (std::getline(ss, item, ',')) {
      auto pr = KernelRegistry::presets().find(item);
      out += (out.empty() ? "" : ",") + (pr != KernelRegistry::presets().end() ? pr->second : item);
    }
    spec = out;
  }
  variantSpec = specIn.empty() ? "v1" : specIn;
  if (variantSpec != spec) variantSpec += " (" + spec + ")";
  align_ = ctx.props.limits.minStorageBufferOffsetAlignment;
  if (align_ < 256) align_ = 256;
  if (precision != "fp32" && precision != "f16s" && precision != "f16" && precision != "f16a" && precision != "f16b") fatal("precision must be fp32|f16s|f16|f16a|f16b");
  if ((precision == "f16" || precision == "f16a" || precision == "f16b") && !ctx.feat.shaderFloat16) {
    fprintf(stderr, "[engine] shaderFloat16 not supported: precision f16 -> f16s (fp16 storage, fp32 math)\n");
    precision = "f16s";
  }
  for (auto& lp : layerPrecision) {
    bool ok = (lp.second == "f16s" || lp.second == "f16" || lp.second == "f16a" || lp.second == "f16b") && precision != "fp32";
    if (!ok) fatal("--layer-precision %s=%s: only f16s|f16|f16a|f16b, and only with a fp16 --precision", lp.first.c_str(), lp.second.c_str());
    if (lp.second != "f16s" && !ctx.feat.shaderFloat16) lp.second = "f16s";
  }
  c4 = false;
  defineNetwork();

  std::string global = "v1";
  auto m = parseSpec(spec, global);
  auto& reg = KernelRegistry::table();
  {  // a typo in a global variant name must not silently fall back to v1
    bool found = false;
    for (auto& op : reg) found |= op.second.count(global) != 0;
    if (!found) fatal("variant '%s' is not registered for any op", global.c_str());
  }
  std::vector<std::string> chosen;
  int lay = L_ANY;
  for (const LayerDesc& L : layers) {
    auto ops = reg.find(L.op);
    if (ops == reg.end()) fatal("no kernels registered for op %s", L.op.c_str());
    std::string v = "v1";
    if (ops->second.count(global)) v = global;
    if (m.count(L.op)) v = m[L.op];
    if (m.count(L.name)) v = m[L.name];
    if (!ops->second.count(v)) fatal("op %s has no variant '%s'", L.op.c_str(), v.c_str());
    int l = KernelRegistry::layouts()[L.op][v];
    if (l != L_ANY) {
      if (lay != L_ANY && lay != l) fatal("layer %s variant '%s' mixes NCHW (v1/oc4px4) and NC4HW4 (c4*) layouts", L.name.c_str(), v.c_str());
      lay = l;
    }
    chosen.push_back(v);
  }
  if (lay == L_C4) {  // re-define the network with channel-blocked tensors
    c4 = true;
    tensors.clear(); tensorOrder.clear(); layers.clear(); arenaBytes_ = 0;
    defineNetwork();
    for (auto& n : f32Tensors)
      if (!tensors.count(n) || !tensors[n].c4 || n == "cat" || n == "up" || n == "e3b")
        fatal("--f32-tensors: '%s' is not a stand-alone channel-blocked activation", n.c_str());
  } else if (precision != "fp32") {
    fprintf(stderr, "[engine] precision %s needs the c4 kernels; legacy NCHW variants run fp32\n", precision.c_str());
    precision = "fp32";
  }
  for (size_t i = 0; i < layers.size(); ++i) {  // fusion consistency
    const LayerDesc& L = layers[i];
    if (L.op == "maxpool2" && chosen[i] == "fused") {
      bool ok = false;
      for (size_t j = 0; j < layers.size(); ++j) ok |= layers[j].poolOut == L.out && isPoolVariant(chosen[j]);
      if (!ok) fatal("%s=fused needs the producing conv to use a pool-fused variant (c4p, c4tp, c4twp, wg2p, wg2twp)", L.name.c_str());
    }
    if (L.op == "conv1x1" && chosen[i] == "fused")
      for (size_t j = 0; j < layers.size(); ++j)
        if (layers[j].op == "head_reduce" && chosen[j] != "c4") fatal("conv1x1=fused needs head_reduce=c4");
    if (L.op == "head_reduce" && chosen[i] == "c4")
      for (size_t j = 0; j < layers.size(); ++j)
        if (layers[j].op == "conv1x1" && chosen[j] != "fused") fatal("head_reduce=c4 computes c12 itself: set conv1x1=fused");
    if (L.op == "maxpool2" && chosen[i] != "fused")
      for (size_t j = 0; j < layers.size(); ++j)
        if (layers[j].poolOut == L.out && isPoolVariant(chosen[j])) fatal("%s fuses %s: set %s=fused", layers[j].name.c_str(), L.name.c_str(), L.name.c_str());
  }
  for (size_t i = 0; i < layers.size(); ++i) {
    const LayerDesc& L = layers[i];
    Kernel k;
    k.layer = L.name; k.op = L.op; k.variant = chosen[i];
    reg[L.op][chosen[i]](*this, L, k);
    if (!k.skip && k.writes.empty()) k.writes = {L.out};
    if (!f32Tensors.empty() && actEb() == 2 && k.shader.rfind("conv3x3_c4", 0) != 0 && k.shader.rfind("conv3x3_m", 0) != 0 &&
        k.shader.rfind("conv3x3_wg2__f16s_i32", 0) != 0 && k.shader.rfind("conv3x3_wg4", 0) != 0) {  // round A: Winograd fp32 input  // only conv3x3_c4 / conv3x3_m (IN_F32) handle mixed storage
      std::vector<std::string> ts = L.in; ts.push_back(L.out); if (!L.poolOut.empty()) ts.push_back(L.poolOut);
      for (auto& t : ts)
        if (tensors.count(t) && tensors[t].c4 && tensors[t].eb != actEb())
          fatal("--f32-tensors %s: %s (%s=%s) cannot read/write mixed-precision tensors; only direct conv3x3 c4 kernels can",
                t.c_str(), L.name.c_str(), L.op.c_str(), chosen[i].c_str());
    }
    kernels.push_back(k);
  }

  // buffers
  VkBufferUsageFlags su = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                          VK_BUFFER_USAGE_UNIFORM_TEXEL_BUFFER_BIT;
  wbuf = ctx.createBuffer(packed.size() * 4, su, false);
  ctx.uploadViaStaging(wbuf, 0, packed.data(), packed.size() * 4);
  act = ctx.createBuffer(arenaBytes_, su, false);
  staging = ctx.createBuffer((T("image").count + T("view").count) * 4, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, true);
  readback = ctx.createBuffer(T("head").count * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT, true, true);
  dumpRb = ctx.createBuffer(arenaBytes_, VK_BUFFER_USAGE_TRANSFER_DST_BIT, true, true);
  {  // zero the arena once (deterministic dumps)
    VkCommandBuffer cb = ctx.allocCmd();
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    vkBeginCommandBuffer(cb, &bi);
    vkCmdFillBuffer(cb, act.buf, 0, VK_WHOLE_SIZE, 0);
    vkEndCommandBuffer(cb);
    ctx.submitAndWait(cb);
    vkFreeCommandBuffers(ctx.dev, ctx.cmdPool, 1, &cb);
  }

  // pipelines + descriptor sets
  for (Kernel& k : kernels) {
    if (k.skip) continue;
    k.pipe = &ctx.getPipeline(k.shader, (uint32_t)k.binds.size(), k.spec, k.btypes, k.sg);
    k.ds = ctx.allocSet(*k.pipe);
    std::vector<VkDescriptorBufferInfo> bi(k.binds.size());
    std::vector<VkWriteDescriptorSet> wr(k.binds.size());
    std::vector<VkBufferView> bv(k.binds.size(), VK_NULL_HANDLE);
    for (size_t i = 0; i < k.binds.size(); ++i) {
      if (!k.btypes.empty() && k.btypes[i] == VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER) {  // texture-path read (round 2)
        VkDeviceSize texel = k.bfmts[i] == VK_FORMAT_R16G16B16A16_SFLOAT ? 8 : 16;
        VkBufferViewCreateInfo vi{VK_STRUCTURE_TYPE_BUFFER_VIEW_CREATE_INFO};
        vi.buffer = k.binds[i].target == ACT ? act.buf : wbuf.buf;
        vi.format = k.bfmts[i];
        vi.offset = k.binds[i].off;
        vi.range = k.binds[i].size / texel * texel;
        if (vi.offset % ctx.props.limits.minTexelBufferOffsetAlignment) fatal("%s: texel view offset not aligned", k.layer.c_str());
        VKCHECK(vkCreateBufferView(ctx.dev, &vi, nullptr, &bv[i]));
        views.push_back(bv[i]);
        wr[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        wr[i].dstSet = k.ds;
        wr[i].dstBinding = (uint32_t)i;
        wr[i].descriptorCount = 1;
        wr[i].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER;
        wr[i].pTexelBufferView = &bv[i];
        continue;
      }
      bi[i].buffer = k.binds[i].target == ACT ? act.buf : wbuf.buf;
      bi[i].offset = k.binds[i].off;
      bi[i].range = k.binds[i].size;
      wr[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
      wr[i].dstSet = k.ds;
      wr[i].dstBinding = (uint32_t)i;
      wr[i].descriptorCount = 1;
      wr[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
      wr[i].pBufferInfo = &bi[i];
    }
    vkUpdateDescriptorSets(ctx.dev, (uint32_t)wr.size(), wr.data(), 0, nullptr);
  }

  record();

  fprintf(stderr, "[engine] %zu kernels, arena %.2f MB, weights %.2f MB, variant '%s', layout %s, precision %s%s\n", kernels.size(),
          arenaBytes_ / 1048576.0, packed.size() * 4 / 1048576.0, variantSpec.c_str(), c4 ? "NC4HW4" : "NCHW", precision.c_str(),
          hasTune ? ", tuned" : "");
}

static void leadBarrier(VkCommandBuffer cb) {  // make the previous submission's writes visible (cheap; avoids cross-submit hazards)
  VkMemoryBarrier g{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
  g.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
  g.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
  vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &g, 0, nullptr, 0, nullptr);
}

void Engine::recordDispatch(VkCommandBuffer cb, const Kernel& k, int part) {
  if (part < 0) {
    if (!k.partCi.empty()) vkCmdPushConstants(cb, k.pipe->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, k.pushBytes, k.push);
    vkCmdDispatch(cb, k.groups[0], k.groups[1], k.groups[2]);
    return;
  }
  if (!k.partCi.empty()) {  // ci split: per-part channel range + mode
    uint32_t pc[32];
    memcpy(pc, k.push, sizeof pc);
    for (int i = 0; i < 3; ++i) pc[k.ciPush + i] = (uint32_t)k.partCi[(size_t)part][i];
    vkCmdPushConstants(cb, k.pipe->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, k.pushBytes, pc);
  }
  const auto& p = k.parts[(size_t)part];
  vkCmdDispatchBase_(cb, p[0], p[1], p[2], p[3], p[4], p[5]);
}

// Records units [u0, u1). A barrier follows every unit except the last recorded one; parts of the same kernel are
// independent (disjoint outputs), so they get no barrier between them unless this is the per-unit timing buffer (qp)
// or --split-barrier is set.
void Engine::recordDispatches(VkCommandBuffer cb, VkQueryPool qp, size_t u0, size_t u1) {
  VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
  mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
  mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
  u1 = std::min(u1, units.size());
  const Kernel* bound = nullptr;
  for (size_t u = u0; u < u1; ++u) {
    const Kernel& k = kernels[(size_t)units[u].k];
    if (qp) vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp, 2 * (uint32_t)u);
    if (bound != &k) {
      vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, k.pipe->pipe);
      vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, k.pipe->layout, 0, 1, &k.ds, 0, nullptr);
      if (k.pushBytes) vkCmdPushConstants(cb, k.pipe->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, k.pushBytes, k.push);
      bound = &k;
    }
    recordDispatch(cb, k, units[u].part);
    if (qp) vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp, 2 * (uint32_t)u + 1);
    bool samePartsNext = u + 1 < u1 && units[u + 1].k == units[u].k;
    if (u + 1 < u1 && (!samePartsNext || qp || splitBarrier || !k.partCi.empty()))
      vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
  }
}

void Engine::freeCmds() {
  if (!ctx.dev) return;
  vkDeviceWaitIdle(ctx.dev);
  std::vector<VkCommandBuffer> all = cbChunks;
  for (VkCommandBuffer c : {cbInfer, cbPerKernel, cbDump}) if (c) all.push_back(c);
  if (!all.empty()) vkFreeCommandBuffers(ctx.dev, ctx.cmdPool, (uint32_t)all.size(), all.data());
  cbInfer = cbPerKernel = cbDump = VK_NULL_HANDLE;
  cbChunks.clear();
  if (qpKern) vkDestroyQueryPool(ctx.dev, qpKern, nullptr);
  if (qpChunk) vkDestroyQueryPool(ctx.dev, qpChunk, nullptr);
  if (qpNet) vkDestroyQueryPool(ctx.dev, qpNet, nullptr);
  qpKern = qpChunk = qpNet = VK_NULL_HANDLE;
}

void Engine::record() {
  freeCmds();
  units.clear();
  for (size_t i = 0; i < kernels.size(); ++i) {
    if (kernels[i].skip) continue;
    if (kernels[i].parts.empty()) units.push_back({(int)i, -1});
    else for (size_t p = 0; p < kernels[i].parts.size(); ++p) units.push_back({(int)i, (int)p});
  }
  int K = std::max(1, std::min(chunksWanted_, (int)units.size()));
  if (K > 1 && (chunkStart.size() != (size_t)K + 1 || chunkStart.back() != (int)units.size())) {  // no plan yet: equal unit counts
    chunkStart.assign(K + 1, 0);
    for (int c = 0; c <= K; ++c) chunkStart[c] = (int)(units.size() * c / K);
  }
  if (K == 1) chunkStart.clear();
  if (hasTimestamps()) {
    VkQueryPoolCreateInfo qi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
    qi.queryType = VK_QUERY_TYPE_TIMESTAMP;
    qi.queryCount = 2;
    VKCHECK(vkCreateQueryPool(ctx.dev, &qi, nullptr, &qpNet));
    qi.queryCount = 2 * (uint32_t)units.size();
    VKCHECK(vkCreateQueryPool(ctx.dev, &qi, nullptr, &qpKern));
    if (K > 1) { qi.queryCount = 2 * (uint32_t)K; VKCHECK(vkCreateQueryPool(ctx.dev, &qi, nullptr, &qpChunk)); }
  }
  VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
  auto upload = [&](VkCommandBuffer cb) {
    VkBufferCopy up[2] = {{0, T("image").off, T("image").count * 4}, {T("image").count * 4, T("view").off, T("view").count * 4}};
    vkCmdCopyBuffer(cb, staging.buf, act.buf, 2, up);
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
  };
  auto readbackHead = [&](VkCommandBuffer cb) {
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
    VkBufferCopy rb{T("head").off, 0, T("head").count * 4};
    vkCmdCopyBuffer(cb, act.buf, readback.buf, 1, &rb);
    mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
  };
  // cbInfer: upload -> network (2 timestamps around it) -> copy head region to readback
  cbInfer = ctx.allocCmd();
  vkBeginCommandBuffer(cbInfer, &bi);
  static const char* xp = getenv("QI_XP");  // TEMP experiment: letters n=no lead barrier u=no upload r=no readback t=no timestamps
  auto has = [&](char c) { return xp && strchr(xp, c); };
  if (!has('n')) leadBarrier(cbInfer);
  if (qpNet && !has('t')) vkCmdResetQueryPool(cbInfer, qpNet, 0, 2);
  if (!has('u')) upload(cbInfer);
  if (qpNet && !has('t')) vkCmdWriteTimestamp(cbInfer, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qpNet, 0);
  recordDispatches(cbInfer, VK_NULL_HANDLE);
  if (qpNet && !has('t')) vkCmdWriteTimestamp(cbInfer, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qpNet, 1);
  if (!has('r')) readbackHead(cbInfer);
  VKCHECK(vkEndCommandBuffer(cbInfer));
  // K chunks: the same sequence cut at chunkStart (each chunk is a separate submission, e.g. one per rendered frame)
  for (int c = 0; c < K && K > 1; ++c) {
    VkCommandBuffer cb = ctx.allocCmd();
    vkBeginCommandBuffer(cb, &bi);
    leadBarrier(cb);
    if (qpChunk) vkCmdResetQueryPool(cb, qpChunk, 2 * c, 2);
    if (c == 0) upload(cb);
    if (qpChunk) vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qpChunk, 2 * c);
    recordDispatches(cb, VK_NULL_HANDLE, (size_t)chunkStart[c], (size_t)chunkStart[c + 1]);
    if (qpChunk) vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qpChunk, 2 * c + 1);
    if (c == K - 1) readbackHead(cb);
    VKCHECK(vkEndCommandBuffer(cb));
    cbChunks.push_back(cb);
  }
  // cbPerKernel: network only, timestamp pair (and a barrier) around every dispatch unit (uses whatever input is in the arena)
  if (qpKern) {
    cbPerKernel = ctx.allocCmd();
    vkBeginCommandBuffer(cbPerKernel, &bi);
    leadBarrier(cbPerKernel);
    vkCmdResetQueryPool(cbPerKernel, qpKern, 0, 2 * (uint32_t)units.size());
    recordDispatches(cbPerKernel, qpKern);
    VKCHECK(vkEndCommandBuffer(cbPerKernel));
  }
  // cbDump: copy whole arena to host
  cbDump = ctx.allocCmd();
  vkBeginCommandBuffer(cbDump, &bi);
  leadBarrier(cbDump);
  VkBufferCopy all{0, 0, arenaBytes_};
  vkCmdCopyBuffer(cbDump, act.buf, dumpRb.buf, 1, &all);
  VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
  mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
  mb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
  vkCmdPipelineBarrier(cbDump, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
  VKCHECK(vkEndCommandBuffer(cbDump));
}

static bool splittableOp(const std::string& op) { return op == "conv3x3" || op == "convt2x2" || op == "maxpool2"; }

// Box grid split: ny row bands x nz output-channel-group slabs of the workgroup grid.
bool makeCiParts(Kernel& k, int nc, int cin) {
  k.parts.clear(); k.splitDesc.clear(); k.partCi.clear();
  if (k.ciPush < 0 || nc <= 1 || nc > cin) return nc <= 1;
  for (int a = 0; a < nc; ++a) {
    int c0 = cin * a / nc, c1 = cin * (a + 1) / nc;
    k.parts.push_back({0, 0, 0, k.groups[0], k.groups[1], k.groups[2]});
    k.partCi.push_back({c0, c1, (a > 0 ? 1 : 0) | (a == nc - 1 ? 2 : 0)});
  }
  k.splitDesc = std::to_string(nc) + "c";
  return true;
}

void makeSplitParts(Kernel& k, int ny, int nz) {
  k.partCi.clear();
  uint32_t gy = k.groups[1], gz = k.groups[2];
  ny = std::max(1, std::min<int>(ny, (int)gy));
  nz = std::max(1, std::min<int>(nz, (int)gz));
  k.parts.clear(); k.splitDesc.clear();
  if (ny * nz <= 1) return;
  for (int a = 0; a < nz; ++a)
    for (int b = 0; b < ny; ++b) {
      uint32_t z0 = gz * a / nz, z1 = gz * (a + 1) / nz, y0 = gy * b / ny, y1 = gy * (b + 1) / ny;
      k.parts.push_back({0, y0, z0, k.groups[0], y1 - y0, z1 - z0});
    }
  k.splitDesc = (ny > 1 ? std::to_string(ny) + "y" : "") + (nz > 1 ? std::to_string(nz) + "z" : "");
}

int Engine::splitKernel(size_t ki, int n, char axis) {
  Kernel& k = kernels.at(ki);
  k.parts.clear(); k.splitDesc.clear(); k.partCi.clear();
  if (n <= 1 || k.skip) return 1;
  if (!splittableOp(k.op)) fatal("--split: %s (%s) cannot be split", k.layer.c_str(), k.op.c_str());
  if (!vkCmdDispatchBase_ || !ctx.dispatchBase) fatal("--split needs vkCmdDispatchBase (Vulkan 1.1) and pipelines built with dispatch base");
  int gy = (int)k.groups[1], gz = (int)k.groups[2], ny = 1, nz = 1;
  if (axis == 'y') ny = n;
  else if (axis == 'z') nz = n;
  else if (gy >= gz) { ny = std::min(n, gy); nz = (n + ny - 1) / ny; }
  else { nz = std::min(n, gz); ny = (n + nz - 1) / nz; }
  makeSplitParts(k, ny, nz);
  return k.parts.empty() ? 1 : (int)k.parts.size();
}

void Engine::applySplitSpec(const std::string& spec) {
  std::stringstream ss(spec);
  std::string it;
  while (std::getline(ss, it, ',')) {
    if (it.empty()) continue;
    size_t eq = it.find('=');
    if (eq == std::string::npos) fatal("--split: expected layer=N[y|z] or layer=NyMz, got '%s'", it.c_str());
    std::string L = it.substr(0, eq), v = it.substr(eq + 1);
    int ny = 0, nz = 0, n = 0, nc = 0;
    char ax = 'a';
    for (size_t i = 0; i < v.size();) {  // "3" | "3y" | "4z" | "2y2z"
      size_t j = i;
      while (j < v.size() && isdigit((unsigned char)v[j])) ++j;
      if (j == i) fatal("--split: bad value '%s'", v.c_str());
      int x = std::stoi(v.substr(i, j - i));
      char a = j < v.size() ? v[j] : 'a';
      if (a == 'c') { nc = x; } else if (a == 'y') ny = x; else if (a == 'z') nz = x; else if (a == 'a') n = x; else fatal("--split: bad axis in '%s'", v.c_str());
      ax = a;
      i = j + 1;
    }
    bool found = false;
    for (size_t k = 0; k < kernels.size(); ++k) {
      if (kernels[k].layer != L || kernels[k].skip) continue;
      found = true;
      if (nc) {
        splitKernel(k, 2, 'y');  // validates op + dispatch base support
        if (!makeCiParts(kernels[k], nc, layers[k].cin)) fatal("--split: %s cannot be split by input channel", L.c_str());
      } else if (ny && nz) {
        splitKernel(k, 2, 'y');  // validates op + dispatch base support
        makeSplitParts(kernels[k], ny, nz);
      } else splitKernel(k, n ? n : (ny ? ny : nz), n ? 'a' : ax);
    }
    if (!found) fatal("--split: no dispatched layer '%s'", L.c_str());
  }
  record();
}

std::string Engine::tunedSplitSpec() const {
  std::string s;
  if (!hasTune || !tune.has("layers")) return s;
  for (auto& k : kernels) {
    if (k.skip || !tune["layers"].has(k.layer)) continue;
    const Json& e = tune["layers"][k.layer];
    if (!e.has("split") || e["split"].str.empty() || !e.has("variant") || e["variant"].str != k.variant ||
        !e.has("precision") || e["precision"].str != precisionFor(k.layer))
      continue;
    s += (s.empty() ? "" : ",") + k.layer + "=" + e["split"].str;
  }
  return s;
}

std::string Engine::splitPlan() const {
  std::string s;
  for (auto& k : kernels) if (!k.parts.empty()) s += (s.empty() ? "" : ",") + k.layer + "=" + k.splitDesc;
  return s;
}

double Engine::autoSplit(double maxUs, int iters) {
  std::vector<double> us;
  double worst = 0;
  struct Prev { std::vector<std::array<uint32_t, 6>> parts; std::string desc; double maxPart; };
  std::map<int, Prev> prev;   // kernel -> state before its last split
  std::set<int> frozen;       // splitting stopped helping (per-part floor or noise): keep the previous split
  for (int round = 0; round < 6; ++round) {
    for (int i = 0; i < 3; ++i) runPerKernel(us);  // warm
    std::vector<std::vector<double>> per(units.size());
    for (int i = 0; i < iters; ++i) { runPerKernel(us); for (size_t u = 0; u < units.size(); ++u) per[u].push_back(lastUnitUs[u]); }
    std::map<int, double> kMax;  // per kernel: slowest part (median)
    std::map<int, int> kParts;
    for (size_t u = 0; u < units.size(); ++u) {
      std::sort(per[u].begin(), per[u].end());
      double med = per[u][per[u].size() / 2];
      kMax[units[u].k] = std::max(kMax[units[u].k], med);
      kParts[units[u].k]++;
    }
    bool changed = false;
    for (auto& km : kMax) {
      Kernel& k = kernels[(size_t)km.first];
      auto pv = prev.find(km.first);
      if (pv != prev.end() && !frozen.count(km.first) && km.second > 0.8 * pv->second.maxPart) {  // the last split did not pay off
        k.parts = pv->second.parts; k.splitDesc = pv->second.desc;
        km.second = pv->second.maxPart;
        frozen.insert(km.first);
        changed = true;
        continue;
      }
      if (km.second <= maxUs || frozen.count(km.first) || !splittableOp(k.op)) continue;
      int cur = kParts[km.first];
      if (cur >= 32) { frozen.insert(km.first); continue; }
      int want = std::min(32, std::max(cur + 1, (int)std::ceil(cur * km.second / (0.9 * maxUs))));  // 10% margin
      Prev before{k.parts, k.splitDesc, km.second};
      if (splitKernel((size_t)km.first, want, 'a') > cur) { prev[km.first] = before; changed = true; }
      else frozen.insert(km.first);
    }
    worst = 0;
    for (auto& km : kMax) worst = std::max(worst, km.second);
    if (!changed) break;
    record();
  }
  return worst;
}

void Engine::setChunks(int K, std::vector<double> unitUs) {
  chunksWanted_ = std::max(1, K);
  chunkStart.clear();
  record();
  if (chunksWanted_ <= 1) return;
  if (unitUs.size() != units.size()) {
    std::vector<double> us;
    std::vector<std::vector<double>> per(units.size());
    for (int i = 0; i < 3; ++i) runPerKernel(us);
    for (int i = 0; i < 9; ++i) { runPerKernel(us); for (size_t u = 0; u < units.size(); ++u) per[u].push_back(lastUnitUs[u]); }
    unitUs.assign(units.size(), 0);
    for (size_t u = 0; u < units.size(); ++u) { std::sort(per[u].begin(), per[u].end()); unitUs[u] = per[u][per[u].size() / 2]; }
  }
  int Kc = std::min<int>(chunksWanted_, (int)units.size());
  std::vector<double> cum(units.size() + 1, 0);
  for (size_t u = 0; u < units.size(); ++u) cum[u + 1] = cum[u] + unitUs[u];
  // cut c at the unit boundary whose prefix time is closest to c*total/K (every chunk keeps >= 1 unit)
  chunkStart.assign(1, 0);
  for (int c = 1; c < Kc; ++c) {
    double target = cum.back() * c / Kc;
    int lo = chunkStart.back() + 1, hi = (int)units.size() - (Kc - c), best = lo;
    for (int b = lo; b <= hi; ++b) if (std::fabs(cum[b] - target) < std::fabs(cum[best] - target)) best = b;
    chunkStart.push_back(best);
  }
  chunkStart.push_back((int)units.size());
  record();
}

void Engine::runChunk(int i) {
  ctx.submitAndWait(cbChunks.at((size_t)i));
  if (i == (int)cbChunks.size() - 1) ctx.invalidate(readback);
}

double Engine::chunkGpuUs(int i) {
  if (!qpChunk) return -1;
  uint64_t t[2];
  VKCHECK(vkGetQueryPoolResults(ctx.dev, qpChunk, 2 * (uint32_t)i, 2, sizeof(t), t, 8, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
  return tsDeltaUs(t[0], t[1]);
}

void Engine::setInput(const float* image, const float* view) {
  memcpy(staging.mapped, image, T("image").count * 4);
  memcpy((char*)staging.mapped + T("image").count * 4, view, T("view").count * 4);
  ctx.flush(staging);
}

void Engine::run() {
  if (!cbChunks.empty()) { for (int i = 0; i < (int)cbChunks.size(); ++i) runChunk(i); return; }
  runWhole();
}

void Engine::runWhole() {
  ctx.submitAndWait(cbInfer);
  ctx.invalidate(readback);
}

void Engine::dumpAll() {
  ctx.submitAndWait(cbDump);
  ctx.invalidate(dumpRb);
}

const float* Engine::dumped(const std::string& tensor) const {
  return (const float*)((const char*)dumpRb.mapped + T(tensor).off);
}

double Engine::tsDeltaUs(uint64_t t0, uint64_t t1) const {
  uint64_t mask = ctx.timestampValidBits >= 64 ? ~0ull : ((1ull << ctx.timestampValidBits) - 1);
  uint64_t d = (t1 - t0) & mask;  // handles wrap within validBits
  return (double)d * ctx.props.limits.timestampPeriod / 1000.0;
}

double Engine::netGpuUs() {
  if (!cbChunks.empty()) { double s = 0; for (int i = 0; i < (int)cbChunks.size(); ++i) s += chunkGpuUs(i); return s; }
  if (!qpNet) return -1;
  uint64_t t[2];
  VKCHECK(vkGetQueryPoolResults(ctx.dev, qpNet, 0, 2, sizeof(t), t, 8, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
  return tsDeltaUs(t[0], t[1]);
}

void Engine::runPerKernel(std::vector<double>& us) {
  us.assign(kernels.size(), 0.0);
  lastUnitUs.assign(units.size(), -1);
  if (!cbPerKernel) { us.assign(kernels.size(), -1); return; }
  ctx.submitAndWait(cbPerKernel);
  std::vector<uint64_t> t(2 * units.size());
  VKCHECK(vkGetQueryPoolResults(ctx.dev, qpKern, 0, (uint32_t)t.size(), t.size() * 8, t.data(), 8,
                                VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
  for (size_t u = 0; u < units.size(); ++u) { lastUnitUs[u] = tsDeltaUs(t[2 * u], t[2 * u + 1]); us[(size_t)units[u].k] += lastUnitUs[u]; }
}

bool Engine::produced(const std::string& name) const {
  if (!c4) return true;
  const Tensor& t = T(name);
  if (name == "cat") return produced("up") && produced("e3b");
  for (const Kernel& k : kernels) {
    if (k.skip) continue;
    for (auto& w : k.writes) {
      const Tensor& o = T(w);
      if (t.off >= o.off && t.off + t.bytes() <= o.off + o.bytes()) return true;
    }
  }
  return false;
}

std::vector<float> Engine::dumpedF32(const std::string& name) const {
  const Tensor& t = T(name);
  const char* base = (const char*)dumpRb.mapped + t.off;
  std::vector<float> v(t.count);
  auto rd = [&](size_t i) -> float {
    if (t.eb == 4) { float f; memcpy(&f, base + i * 4, 4); return f; }
    uint16_t h; memcpy(&h, base + i * 2, 2); return halfToFloat(h);
  };
  if (!t.c4) { for (size_t i = 0; i < t.count; ++i) v[i] = rd(i); return v; }
  int C = t.shape[1], HW = t.shape[2] * t.shape[3];
  for (int c = 0; c < C; ++c)
    for (int i = 0; i < HW; ++i) v[(size_t)c * HW + i] = rd(((size_t)(c / 4) * HW + i) * 4 + (c % 4));
  return v;
}

double Engine::timeKernel(const Kernel& k, int reps, int trials, int part) {
  if (!qpNet || k.skip) return -1;
  VkCommandBuffer cb = ctx.allocCmd();
  VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
  vkBeginCommandBuffer(cb, &bi);
  vkCmdResetQueryPool(cb, qpNet, 0, 2);
  VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
  mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
  mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
  vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
  vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qpNet, 0);
  vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, k.pipe->pipe);
  vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, k.pipe->layout, 0, 1, &k.ds, 0, nullptr);
  if (k.pushBytes) vkCmdPushConstants(cb, k.pipe->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, k.pushBytes, k.push);
  for (int r = 0; r < reps; ++r) {  // barrier between repeats, as in the real network
    if (part == -2) {  // round A2: all parts in order (sequential ci-split parts need the barriers)
      for (size_t q = 0; q < k.parts.size(); ++q) {
        recordDispatch(cb, k, (int)q);
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
      }
      continue;
    }
    recordDispatch(cb, k, part);
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
  }
  vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qpNet, 1);
  VKCHECK(vkEndCommandBuffer(cb));
  std::vector<double> v;
  for (int t = 0; t < trials; ++t) {
    ctx.submitAndWait(cb);
    v.push_back(netGpuUs() / reps);
  }
  vkFreeCommandBuffers(ctx.dev, ctx.cmdPool, 1, &cb);
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

void Engine::destroy() {
  vkDeviceWaitIdle(ctx.dev);
  freeCmds();
  for (VkBufferView v : views) vkDestroyBufferView(ctx.dev, v, nullptr);
  views.clear();
  ctx.destroyBuffer(wbuf);
  ctx.destroyBuffer(act);
  ctx.destroyBuffer(staging);
  ctx.destroyBuffer(readback);
  ctx.destroyBuffer(dumpRb);
}

}  // namespace qi
