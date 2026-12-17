// Network engine: weights, activation arena, layer list, kernel registry, command-buffer recording.
#pragma once
#include <array>
#include <cstdint>
#include <map>
#include <set>
#include <string>
#include <vector>
#include "json_mini.h"
#include "vk_ctx.h"

namespace qi {
class Engine;

// A named view into the activation arena. Plain tensors are NCHW fp32. In channel-blocked mode (c4) activations
// [1,C,H,W] are stored NC4HW4: ceil(C/4) groups of H*W elements of 4 channels, each element fp32 (eb=4) or fp16 (eb=2).
struct Tensor {
  std::string name;
  VkDeviceSize off = 0;  // bytes into the activation buffer
  uint32_t count = 0;    // logical elements (C*H*W)
  std::vector<int> shape;
  bool c4 = false;
  int eb = 4;            // bytes per scalar
  VkDeviceSize bytes() const {
    if (!c4) return (VkDeviceSize)count * eb;
    int C = shape[1], HW = shape[2] * shape[3];
    return (VkDeviceSize)((C + 3) / 4) * 4 * HW * eb;
  }
};

// Layer description (what to compute). Kernels (how to compute) are created from it by a factory.
struct LayerDesc {
  std::string name;               // c1..c12, p1..p3, up, head_reduce, head_mlp
  std::string op;                 // conv3x3, maxpool2, convt2x2, conv1x1, head_reduce, head_mlp
  std::vector<std::string> in;    // input tensor names
  std::string out;                // output tensor name
  int cin = 0, cout = 0, h = 0, w = 0;  // input channels / output channels / input spatial dims
  bool relu = false;
  std::string wname, bname;       // weight tensor names in weights.json
  std::string poolOut;            // conv followed by maxpool2: that pool's output (lets a conv variant fuse the pool)
  bool keepFull = false;          // fused pool: the full-resolution conv output is still needed (c6 -> skip concat)
};

enum BindTarget { ACT = 0, WGT = 1 };
struct Bind {
  BindTarget target;
  VkDeviceSize off, size;  // bytes
};

// One dispatch. Built by a KernelFactory; recorded generically.
struct Kernel {
  std::string layer, op, variant, shader;
  std::vector<Bind> binds;
  uint32_t push[32] = {0};
  uint32_t pushBytes = 0;
  uint32_t groups[3] = {1, 1, 1};
  double flops = 0, bytes = 0;  // GFLOP/s reporting: ORIGINAL direct-conv FLOPs; bytes = min traffic at the storage precision
  std::vector<uint32_t> spec;   // specialization constants (constant_id i = spec[i]); tile / workgroup sizes
  uint32_t sg = 0;              // round A: required subgroup size of this pipeline (cfg "sg"; 0 = driver default / --subgroup)
  bool skip = false;            // fused into another kernel: no dispatch
  std::vector<std::string> writes;  // tensors this kernel produces (dumps only report produced tensors)
  // Tunable kernels: cfgNames (e.g. wgx,wgy,ocb,px), current cfg, and a reconfig hook that validates a cfg and
  // rewrites spec + groups (weight packing and bindings must NOT depend on the cfg).
  std::vector<std::string> cfgNames;
  std::vector<int> cfg;
  bool (*reconfig)(const Engine&, const LayerDesc&, Kernel&, const std::vector<int>&) = nullptr;
  // round 2: per-binding descriptor type (empty = all storage buffers) and, for UNIFORM_TEXEL_BUFFER bindings, the view format
  std::vector<VkDescriptorType> btypes;
  std::vector<VkFormat> bfmts;
  const Pipeline* pipe = nullptr;
  VkDescriptorSet ds = VK_NULL_HANDLE;
  // Round 4 dispatch splitting: if non-empty, the kernel is recorded as several vkCmdDispatchBase calls, each covering
  // a disjoint box of the workgroup grid {base x,y,z, count x,y,z}. The parts write disjoint outputs, so no barrier is
  // needed between them. Empty = one vkCmdDispatch of `groups`. Set by Engine::splitKernel (after build or tune).
  std::vector<std::array<uint32_t, 6>> parts;
  std::string splitDesc;  // e.g. "3y" or "2y2z" (for reports)
  // Round A2 input-channel split ("Nc"): every part covers the whole grid but only input channels [ci0, ci1); part 0
  // starts from zero, later parts resume from the fp32 partial sums the previous part stored in the output tensor, the
  // last part finalizes. Same fp32 op sequence as unsplit (bit-exact). Parts are sequential (barrier between them).
  // ciPush = index of {ci0, ci1, mode} in push[] (mode bit0 = load partial sums, bit1 = finalize); -1 = unsupported.
  int ciPush = -1;
  std::vector<std::array<int, 3>> partCi;
  void pushI(int v) { push[pushBytes / 4] = (uint32_t)v; pushBytes += 4; }
  void pushF(float v) { union { float f; uint32_t u; } c; c.f = v; push[pushBytes / 4] = c.u; pushBytes += 4; }
};

class Engine;
struct LayerDesc;
using KernelFactory = void (*)(Engine&, const LayerDesc&, Kernel&);

// Layout family a kernel variant works in: legacy NCHW fp32 (v1, oc4px4), channel-blocked NC4HW4 (c4*), or either.
enum Layout { L_NCHW = 0, L_C4 = 1, L_ANY = 2 };
struct KernelRegistry {
  static std::map<std::string, std::map<std::string, KernelFactory>>& table();
  static std::map<std::string, std::map<std::string, int>>& layouts();
  static std::map<std::string, std::string>& presets();  // name -> full spec
  static void add(const std::string& op, const std::string& variant, KernelFactory f, int layout = L_NCHW) {
    table()[op][variant] = f;
    layouts()[op][variant] = layout;
  }
};
// conv variants that fuse the following 2x2 maxpool (c4p, wg2p, c4tp, c4twp, wg2twp)
inline bool isPoolVariant(const std::string& v) { return v == "c4p" || v == "wg2p" || v == "c4tp" || v == "c4twp" || v == "wg2twp" || v == "c4mp" ||
                                                  v == "a4p" || v == "a4tp" || v == "wg4p" || v == "wg4twp" || v == "b4p" || v == "b4twp" || v == "b4tp"; }  // round A
void registerKernelsV1();  // kernels_v1.cpp
void registerKernelsC4();  // kernels_c4.cpp
void registerKernelsA();   // kernels_adreno.cpp (round A)
uint16_t floatToHalf(float f);  // round to nearest even
float halfToFloat(uint16_t h);

// Head scratch region layout (floats). Must match shaders/head_*.comp.
namespace head {
enum : uint32_t {
  HM = 0, KPS = 6912, KP = 13824, PMEAN = 13832, PMAXB = 13960, PMAXL = 14088,
  PLOGIT = 14092, PRES = 14096, ANGIN = 14100, H0 = 14120, H1 = 14184, AOUT = 14248, ANG = 14250, SIG = 14251, TOTAL = 14256
};
}

class Engine {
 public:
  explicit Engine(VkCtx& c) : ctx(c) {}
  VkCtx& ctx;
  Json wjson;
  std::vector<char> wbin;
  std::vector<float> packed;  // host copy of the packed weight blob (uploaded once)
  Buffer wbuf, act, staging, readback, dumpRb;
  std::map<std::string, Tensor> tensors;
  std::vector<std::string> tensorOrder;
  std::vector<LayerDesc> layers;
  std::vector<Kernel> kernels;
  VkCommandBuffer cbInfer = VK_NULL_HANDLE, cbPerKernel = VK_NULL_HANDLE, cbDump = VK_NULL_HANDLE;
  VkQueryPool qpNet = VK_NULL_HANDLE, qpKern = VK_NULL_HANDLE;
  std::string variantSpec;
  std::string precision = "fp32";  // c4 layout only: fp32 | f16s (fp16 storage, fp32 math) | f16 (fp16 storage + math)
                                   // | f16a (fp16 storage + math, fp32 accumulation across input-channel groups)
  bool c4 = false;                 // resolved from the variants (all kernels must agree)
  Json tune;                       // optional tuned configs (qinfer tune output), see tunedCfg()
  bool hasTune = false;
  // round 2: --wtex32 keeps the weights of the texel-weight variants (c4tw/c4twp/c4t/c4tp, wg2tw/wg2twp, convT c4tw) in fp32
  // (RGBA32F texel buffer) while activations stay fp16 (f16s/mix): removes the fp16 weight-rounding error for +1.5 MB/inference.
  bool w32tex = false;
  std::set<std::string> w32Layers;  // --w32-layers c9,c10: restrict --w32 to these layers (empty = all)
  bool w32For(const std::string& l) const { return w32tex && (w32Layers.empty() || w32Layers.count(l)); }
  // round 2: --unroll 1 selects the "_u" conv3x3 shaders ([[unroll]] hints on the register-tile loops; see c4_common.glsl)
  bool unroll = false;
  int maxAcc = 32;  // conv register-tile cap in vec4 accumulators (OCB*ROWS*PX); --max-acc (16 or less for mobile GPUs)
  std::vector<VkBufferView> views;  // texel-buffer views (round-2 texture-path variants)
  // Per-layer math precision override within the fp16-storage family (f16s/f16/f16a share the same tensors),
  // e.g. --layer-precision c1=f16,c2=f16,c3=f16,c4=f16 with --precision f16s.
  std::map<std::string, std::string> layerPrecision;
  std::string precisionFor(const std::string& layer) const {
    auto it = layerPrecision.find(layer);
    return it == layerPrecision.end() ? precision : it->second;
  }
  std::string shaderSuffix(const std::string& layer = "") const {
    std::string p = precisionFor(layer);
    return "__" + std::string(p == "fp32" ? "f32" : p);
  }
  int actEb() const { return c4 && precision != "fp32" ? 2 : 4; }
  // Round 3 (--f32-tensors e1a): keep these activation tensors in fp32 storage while the rest use the fp16 precision.
  // Supported only between direct conv3x3 c4 kernels with f16s math (the all-zero input shows coherent fp16 rounding of
  // the spatially constant e1a dominates the f16s error; see docs/PIXEL_RESULTS.md "Round 3 precision").
  std::set<std::string> f32Tensors;
  int tensorEb(const std::string& name) const { return actEb() == 2 && f32Tensors.count(name) ? 4 : actEb(); }
  // tuned cfg for (layer, variant) if the tune file has one with matching names, else empty
  std::vector<int> tunedCfg(const std::string& layer, const std::string& variant, const std::vector<std::string>& names) const;

  void loadWeights(const std::string& dataDir);
  // spec: "" or "v1" (all default), "oc4px4" (that variant wherever it exists), "conv3x3=oc4px4,c1=v1" (op or layer keys)
  void build(const std::string& spec);
  void destroy();

  // --- helpers for kernel factories ---
  const float* weight(const std::string& name, std::vector<int>* shape = nullptr, uint32_t* count = nullptr) const;
  double constant(const std::string& name) const { return wjson["constants"][name].num; }
  bool hasWeight(const std::string& name) const;
  int outCh(const std::string& layer) const;  // output channels of a conv layer, from its weight shape
  int bottleneckCh = 128;                     // e4b channels (set by defineNetwork from the weights)
  Bind addPacked(const std::vector<float>& data);  // append to weight blob (256-B aligned)
  Bind addPackedAct(const std::vector<float>& data);  // same, stored at the activation precision (fp16 halves if actEb()==2)
  Bind actBind(const std::string& tensor) const;
  const Tensor& T(const std::string& n) const;

  // --- execution ---
  void setInput(const float* image, const float* view);  // host -> staging (mapped)
  void run();                                            // submit cbInfer (or the K chunks in order), wait
  void runWhole();                                       // submit the single cbInfer even when chunked (A/B checks)
  const float* headOut() const { return (const float*)readback.mapped; }  // head region after run()
  void dumpAll();                                        // copy whole arena to dumpRb (after run())
  const float* dumped(const std::string& tensor) const;  // plain fp32 tensors only
  std::vector<float> dumpedF32(const std::string& tensor) const;  // any tensor, converted to NCHW fp32
  bool produced(const std::string& tensor) const;     // written by some dispatched kernel
  // median us per dispatch (kernel repeated back to back); part >= 0 times only that split part (round 5 split tune)
  double timeKernel(const Kernel& k, int reps, int trials, int part = -1);
  bool hasTimestamps() const { return ctx.timestampValidBits != 0; }
  double netGpuUs();                                     // from the last run() (sum over chunks when chunked)
  void runPerKernel(std::vector<double>& usOut);         // submit cbPerKernel, per-kernel times (sum of a split kernel's parts)

  // --- round 4: dispatch splitting and K-chunk recording (shared-GPU deployment) ---
  // A dispatch unit is one recorded dispatch: (kernel index, part index; part -1 = the whole, unsplit kernel).
  struct Unit { int k, part; };
  std::vector<Unit> units;
  std::vector<double> lastUnitUs;                        // per-unit GPU us from the last runPerKernel()
  // Split kernel k into n parts along 'y' (row bands), 'z' (output-channel groups) or 'a' (auto: the larger axis first,
  // then the other one if n exceeds it). n <= 1 removes the split. Returns the number of parts actually made.
  int splitKernel(size_t k, int n, char axis = 'a');
  // Parse "c2=3,c4=2z,c6=4y" and split those layers. Fatal on unknown or unsplittable layers.
  void applySplitSpec(const std::string& spec);
  // Measure per-unit times (current input in staging) and split every unit longer than maxUs until all are below it
  // (or cannot be split further). Re-records. Returns the resulting max unit us.
  double autoSplit(double maxUs, int iters = 10);
  std::string splitPlan() const;                         // "c2=3y,c4=2y" (empty if nothing split)
  // Round 5: the split plan stored in the tune file ("split" fields of entries that match this layer's variant and
  // precision, written by `qinfer tunesplit` + tools/r5/merge_split_tune.py). Used by --split tune.
  std::string tunedSplitSpec() const;
  // Record the network as K command buffers (chunk 0 does the upload, the last one the readback). The cut points
  // balance unitUs (empty = measure now). K = 1 restores the single cbInfer path. run() then submits the chunks in order.
  void setChunks(int K, std::vector<double> unitUs = {});
  int chunkCount() const { return (int)cbChunks.size() > 0 ? (int)cbChunks.size() : 1; }
  void runChunk(int i);                                  // submit chunk i and wait (chunked mode only)
  double chunkGpuUs(int i);                              // GPU time of chunk i's dispatches from its last run
  std::vector<int> chunkStart;                           // first unit index of each chunk (+ units.size() at the end)
  bool splitBarrier = false;                             // --split-barrier: also put a barrier between parts in cbInfer/chunks
  void record();                                         // (re)record cbInfer, cbPerKernel, cbDump, chunks after a split change

 private:
  VkDeviceSize align_ = 256, arenaBytes_ = 0;
  Tensor& alloc(const std::string& name, std::vector<int> shape);
  Tensor& alias(const std::string& name, const std::string& base, uint32_t floatOff, std::vector<int> shape);
  Tensor& aliasChan(const std::string& name, const std::string& base, int chanOff, std::vector<int> shape);
  void defineNetwork();
  void recordDispatches(VkCommandBuffer cb, VkQueryPool perUnit, size_t u0 = 0, size_t u1 = SIZE_MAX);
  void recordDispatch(VkCommandBuffer cb, const Kernel& k, int part);
  void freeCmds();
  std::vector<VkCommandBuffer> cbChunks;
  VkQueryPool qpChunk = VK_NULL_HANDLE;
  int chunksWanted_ = 1;
  double tsDeltaUs(uint64_t t0, uint64_t t1) const;
};

bool takeSg(const Engine& e, Kernel& k, std::vector<int>& c, size_t n);  // round A: optional trailing "sg" cfg value
// Round 5: set a kernel's parts to an ny x nz box split of its workgroup grid (row bands x output-channel slabs).
void makeSplitParts(Kernel& k, int ny, int nz);
bool makeCiParts(Kernel& k, int nc, int cin);  // round A2: input-channel split (needs k.ciPush >= 0)

// options.cpp: the CLI flags, shared with the Unity plugin. parseOptions("--variant opt3m --precision f16s --w32") -> map.
std::map<std::string, std::string> parseOptions(const std::string& s);
// Applies the flags that must be set before VkCtx::init() (--queue-priority high|default; default high).
void applyCtxOptions(VkCtx& ctx, const std::map<std::string, std::string>& a);
// Applies the pre-build flags (precision, w32, layer precision, f32 tensors, tune file, split pipeline flag); returns the variant spec.
std::string configureEngine(Engine& E, VkCtx& ctx, const std::map<std::string, std::string>& a, bool loadTune = true);
// After build(): --split, --split-max-us and --chunks (measured with this input). Returns a log line ("" if none given).
std::string applyRuntimeOptions(Engine& E, const std::map<std::string, std::string>& a, const float* image, const float* view);

}  // namespace qi
