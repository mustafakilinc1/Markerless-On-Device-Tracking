// qinfer: custom Vulkan compute inference engine for the forearm keypoint model (batch 1).
//   qinfer info  [--device N] [--json FILE]
//   qinfer run   [--tests DIR] [--out DIR] [--dump-intermediates] [--variant SPEC] [--data DIR] [--device N]
//   qinfer bench [--iters N] [--warmup W] [--variant SPEC] [--name NAME] [--case CASE] [--peak-gflops X] [--results DIR]
//   qinfer tune  [--variant SPEC] [--layers c2,c4] [--reps 20] [--trials 7] [--out FILE]   (sweeps spec constants per kernel)
//   qinfer tunesplit --tune BASE [--split-max-us 2000] [--split-target 1800] [--layers ..] [--out FILE]  (round 5: joint
//         tile x split search per long layer, bit-exact; merge the overlay with tools/r5/merge_split_tune.py, then
//         run with --tune MERGED --split tune)
// Common: --w32 (alias --wtex32): fp32 weights with fp16 activations (texel-weight variants: any math; storage-buffer
//         variants c4/c4p/wg2/wg2p/convT c4: f16s math only),
//         --unroll 0|1 (conv3x3 c4*/wg2* shaders with [[unroll]] loop hints),
//         --max-acc N (conv register-tile cap, vec4 accumulators; default 32, use 16 or 8 on mobile GPUs),
//         --subgroup N (pin the subgroup size of every pipeline via VK_EXT_subgroup_size_control; 0 = driver default),
//         defaults with no --variant/--precision: oc4px4 + fp32 (strict accuracy on the full reference suite).
// Common: --precision fp32|f16s|f16|f16a|mix (c4 kernels only; mix = f16s + f16a math on c2..c6),
//         --layer-precision c2=f16,..  (per-layer math override inside the fp16-storage family), --tune FILE (tuned configs),
//         --f32-tensors e1a (round 3: fp32 storage for these activations; direct conv3x3 c4 producers/consumers, f16s math).
// Round 4 (shared GPU): --split c2=3,c4=2z,c6=2y2z (split a layer's dispatch into row bands y / output-channel groups z
//         via vkCmdDispatchBase; N alone = auto axis), --split-max-us 1800 (measure, then split every dispatch longer
//         than this), --split-barrier (barrier between parts too), --chunks K (record the network as K command buffers
//         balanced by measured time; run/bench submit them one by one, bench reports per-chunk GPU and wall times).
// Round A (Adreno): presets oca / ocat / oca_nofuse (NCHW fp32 a4 kernels), opt4w / opt4wtw (Winograd F(4x4,3x3), fp32 math);
//         tune cfgs may carry "sg" (per-pipeline subgroup size, 0 = default); `tune` sweeps sg / ciu / shw in a second phase on
//         the best --tune-top N (default 4) phase-1 cfgs.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <thread>
#include <string>
#include <vector>
#include "engine.h"

namespace fs = std::filesystem;
using namespace qi;

static std::map<std::string, std::string> g_args;
static std::string arg(const std::string& k, const std::string& def = "") {
  auto it = g_args.find(k);
  return it == g_args.end() ? def : it->second;
}
static bool flag(const std::string& k) { return g_args.count(k) != 0; }

static std::string firstExisting(const std::vector<std::string>& c, const std::string& probe) {
  for (auto& d : c)
    if (fs::exists(fs::path(d) / probe)) return fs::path(d).lexically_normal().string();
  return "";
}

static std::vector<float> readF32(const fs::path& p, size_t expect) {
  std::vector<char> b = readFile(p.string());
  if (b.size() != expect * 4) fatal("%s: %zu bytes, expected %zu", p.string().c_str(), b.size(), expect * 4);
  std::vector<float> v(expect);
  memcpy(v.data(), b.data(), b.size());
  return v;
}
static void writeF32(const fs::path& p, const float* d, size_t n) {
  std::ofstream f(p, std::ios::binary);
  f.write((const char*)d, (std::streamsize)(n * 4));
}

struct Stats { double median, min, max, mean, p10, p90; };
static Stats stats(std::vector<double> v) {
  Stats s{};
  if (v.empty()) return s;
  std::sort(v.begin(), v.end());
  auto q = [&](double f) { return v[std::min(v.size() - 1, (size_t)(f * (v.size() - 1) + 0.5))]; };
  s.median = q(0.5); s.p10 = q(0.1); s.p90 = q(0.9); s.min = v.front(); s.max = v.back();
  double sum = 0; for (double x : v) sum += x; s.mean = sum / v.size();
  return s;
}
static std::string statsJson(const Stats& s) {
  char b[256];
  snprintf(b, sizeof b, "{\"median\":%.3f,\"min\":%.3f,\"p10\":%.3f,\"p90\":%.3f,\"mean\":%.3f,\"max\":%.3f}", s.median, s.min, s.p10, s.p90, s.mean, s.max);
  return b;
}

static const char* kOutputs[] = {"heatmaps", "angle_degrees", "keypoints_norm", "presence", "angle_sigma_degrees"};

static int cmdRun(Engine& E, const std::string& dataDir) {
  fs::path tests = arg("tests", (fs::path(dataDir) / "tests" / "inputs").string());
  fs::path out = arg("out", "out_engine");
  bool dump = flag("dump-intermediates");
  std::vector<fs::path> cases;
  for (auto& d : fs::directory_iterator(tests)) if (d.is_directory() && fs::exists(d.path() / "image.bin")) cases.push_back(d.path());
  std::sort(cases.begin(), cases.end());
  if (cases.empty()) fatal("no cases under %s", tests.string().c_str());
  for (auto& c : cases) {
    auto img = readF32(c / "image.bin", E.T("image").count);
    auto view = readF32(c / "view.bin", E.T("view").count);
    E.setInput(img.data(), view.data());
    E.run();
    fs::path od = out / c.filename();
    fs::create_directories(od);
    const float* h = E.headOut();
    for (const char* o : kOutputs) {
      const Tensor& t = E.T(o);
      writeF32(od / (std::string(o) + ".bin"), h + (t.off - E.T("head").off) / 4, t.count);
    }
    if (dump) {
      E.dumpAll();
      for (auto& n : E.tensorOrder) {
        if (n == "image" || n == "view" || n == "head" || !E.produced(n)) continue;  // fused-away tensors are not written
        std::vector<float> v = E.dumpedF32(n);
        writeF32(od / (n + ".bin"), v.data(), v.size());
      }
    }
    printf("%-34s angle %9.4f deg  sigma %8.4f  presence %.4f %.4f %.4f  gpu %.1f us\n", c.filename().string().c_str(),
           h[head::ANG], h[head::SIG], h[head::PRES], h[head::PRES + 1], h[head::PRES + 2], E.netGpuUs());
  }
  printf("wrote %zu cases to %s\n", cases.size(), out.string().c_str());
  return 0;
}

static std::string loadBenchCase(Engine& E, const std::string& dataDir, std::vector<float>& img, std::vector<float>& view) {
  img.assign(E.T("image").count, 0.0f);
  view.assign(E.T("view").count, 0.0f);
  std::string caseName = arg("case", "");
  fs::path tests = fs::path(dataDir) / "tests" / "inputs";
  if (caseName.empty() && fs::exists(tests)) {
    std::vector<std::string> names;
    for (auto& d : fs::directory_iterator(tests)) if (d.is_directory()) names.push_back(d.path().filename().string());
    std::sort(names.begin(), names.end());
    for (auto& n : names) if (n.rfind("real_", 0) == 0) { caseName = n; break; }  // prefer a real-image case
    if (caseName.empty() && !names.empty()) caseName = names.front();
  }
  if (!caseName.empty()) {
    img = readF32(tests / caseName / "image.bin", img.size());
    view = readF32(tests / caseName / "view.bin", view.size());
  }
  return caseName;
}

static std::string cfgJson(const Kernel& K) {
  std::ostringstream o;
  o << "{";
  for (size_t i = 0; i < K.cfgNames.size() && i < K.cfg.size(); ++i) o << (i ? "," : "") << "\"" << K.cfgNames[i] << "\":" << K.cfg[i];
  o << "}";
  return o.str();
}

static int cmdBench(Engine& E, VkCtx& ctx, const std::string& dataDir, const std::string& resultsDir) {
  int iters = std::stoi(arg("iters", "200")), warmup = std::stoi(arg("warmup", "30"));
  std::string name = arg("name", "engine_bench");
  double peak = std::stod(arg("peak-gflops", "0"));
  std::vector<float> img, view;
  std::string caseName = loadBenchCase(E, dataDir, img, view);
  std::vector<float> outHost(head::TOTAL);
  std::vector<double> phSet, phRun, phCopy;  // wall phases of once(): input memcpy+flush | submit+fence wait+invalidate | output memcpy
  auto once = [&]() {
    auto a = std::chrono::steady_clock::now();
    E.setInput(img.data(), view.data());
    auto b = std::chrono::steady_clock::now();
    E.run();
    auto c = std::chrono::steady_clock::now();
    memcpy(outHost.data(), E.headOut(), head::TOTAL * 4);  // readback of heatmaps + all head outputs (57 KB)
    auto d = std::chrono::steady_clock::now();
    phSet.push_back(std::chrono::duration<double, std::milli>(b - a).count());
    phRun.push_back(std::chrono::duration<double, std::milli>(c - b).count());
    phCopy.push_back(std::chrono::duration<double, std::milli>(d - c).count());
  };
  for (int i = 0; i < warmup; ++i) once();
  std::vector<double> e2e, net;
  // --pace-ms N sleeps N ms between iterations (an app calls sparsely, so the GPU clock may drop between runs);
  // the Adreno gpuclk (Hz) is sampled every 5 iterations and reported (0 when the sysfs node is unreadable).
  const int paceMs = std::stoi(arg("pace-ms", "0"));
  std::vector<double> clk;
  for (int i = 0; i < iters; ++i) {
    if (paceMs > 0) std::this_thread::sleep_for(std::chrono::milliseconds(paceMs));
    auto t0 = std::chrono::steady_clock::now();
    once();
    auto t1 = std::chrono::steady_clock::now();
    e2e.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    net.push_back(E.netGpuUs());
    if (i % 5 == 0) {
      std::ifstream cf("/sys/class/kgsl/kgsl-3d0/gpuclk");
      double hz = 0;
      if (cf >> hz) clk.push_back(hz / 1e6);
    }
  }
  if (flag("e2e-only")) {
    Stats se1 = stats(e2e), sn1 = stats(net), sc = stats(clk.empty() ? std::vector<double>{0} : clk);
    printf("K1 queue-priority %s variant %s: wall median %.3f ms  p90 %.3f  min %.3f  max %.3f | gpu-busy median %.1f us p90 %.1f | gpuclk MHz median %.0f min %.0f max %.0f (n=%d, pace %d ms)\n",
           ctx.queuePriorityGranted.c_str(), E.variantSpec.c_str(), se1.median, se1.p90, se1.min, se1.max, sn1.median, sn1.p90, sc.median, sc.min, sc.max, iters, paceMs);
    auto tail = [&](std::vector<double>& v) { v.erase(v.begin(), v.end() - std::min<size_t>(v.size(), (size_t)iters)); return stats(v).median; };
    printf("   phases (median ms): set-input %.3f | submit+wait %.3f | out-copy %.3f\n", tail(phSet), tail(phRun), tail(phCopy));
    return 0;
  }
  // per-kernel
  size_t nk = E.kernels.size();
  std::vector<std::vector<double>> per(nk);
  std::vector<double> us;
  for (int i = 0; i < std::min(warmup, 10); ++i) E.runPerKernel(us);
  for (int i = 0; i < iters; ++i) {
    E.runPerKernel(us);
    for (size_t k = 0; k < nk; ++k) per[k].push_back(us[k]);
  }
  Stats sn = stats(net), se = stats(e2e);
  double sumMed = 0, totFlops = 0;
  std::ostringstream kj;
  printf("%-12s %-11s %-8s %10s %10s %9s %8s %7s\n", "layer", "op", "variant", "median_us", "min_us", "GFLOP/s", "GB/s", "%peak");
  for (size_t k = 0; k < nk; ++k) {
    const Kernel& K = E.kernels[k];
    Stats s = stats(per[k]);
    sumMed += s.median;
    totFlops += K.flops;
    double gf = s.median > 0 ? K.flops / (s.median * 1e3) : 0, gb = s.median > 0 ? K.bytes / (s.median * 1e3) : 0;
    printf("%-12s %-11s %-8s %10.1f %10.1f %9.1f %8.1f %7.2f\n", K.layer.c_str(), K.op.c_str(), K.variant.c_str(), s.median, s.min, gf, gb,
           peak > 0 ? 100.0 * gf / peak : 0.0);
    kj << (k ? "," : "") << "{\"layer\":\"" << K.layer << "\",\"op\":\"" << K.op << "\",\"variant\":\"" << K.variant << "\",\"shader\":\""
       << K.shader << "\",\"groups\":[" << K.groups[0] << "," << K.groups[1] << "," << K.groups[2] << "],\"flops\":" << K.flops
       << ",\"bytes\":" << K.bytes << ",\"us\":" << statsJson(s) << ",\"gflops_at_median\":" << gf << ",\"gbps_at_median\":" << gb
       << ",\"pct_peak\":" << (peak > 0 ? 100.0 * gf / peak : 0.0) << ",\"skip\":" << (K.skip ? "true" : "false")
       << ",\"cfg\":" << cfgJson(K) << "}";
  }
  // round 4: per dispatch unit (split parts are separate units)
  std::ostringstream uj;
  double maxUnit = 0;
  std::string maxUnitName;
  double peakUnit = 0;
  std::string peakUnitName;
  const int unitSamples = std::min(iters, 50);
  {
    std::vector<std::vector<double>> pu(E.units.size());
    for (int i = 0; i < unitSamples; ++i) { E.runPerKernel(us); for (size_t u = 0; u < E.units.size(); ++u) pu[u].push_back(E.lastUnitUs[u]); }
    for (size_t u = 0; u < E.units.size(); ++u) {
      Stats s = stats(pu[u]);
      const Kernel& K = E.kernels[(size_t)E.units[u].k];
      std::string nm = K.layer + (E.units[u].part >= 0 ? "#" + std::to_string(E.units[u].part) : "");
      if (s.median > maxUnit) { maxUnit = s.median; maxUnitName = nm; }
      if (s.max > peakUnit) { peakUnit = s.max; peakUnitName = nm; }
      uj << (u ? "," : "") << "{\"unit\":\"" << nm << "\",\"us\":" << statsJson(s) << "}";
    }
  }
  printf("dispatch units: %zu, slowest median %s %.1f us, sampled peak %s %.1f us (%d samples/unit), split plan '%s'\n",
         E.units.size(), maxUnitName.c_str(), maxUnit, peakUnitName.c_str(), peakUnit, unitSamples, E.splitPlan().c_str());
  // round 4: K chunks (each a separate submit + fence wait, as if spread over K frames)
  std::ostringstream cj;
  double chunkDiff = -1;
  if (E.chunkCount() > 1) {
    int K = E.chunkCount();
    std::vector<std::vector<double>> cg(K), cw(K);
    for (int i = 0; i < iters; ++i) {
      E.setInput(img.data(), view.data());
      for (int c = 0; c < K; ++c) {
        auto t0 = std::chrono::steady_clock::now();
        E.runChunk(c);
        auto t1 = std::chrono::steady_clock::now();
        cw[c].push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
        cg[c].push_back(E.chunkGpuUs(c));
      }
    }
    std::vector<float> chunked(E.headOut(), E.headOut() + head::TOTAL);
    E.runWhole();
    double md = 0;
    for (int i = 0; i < (int)head::TOTAL; ++i) md = std::max(md, (double)std::fabs(chunked[i] - E.headOut()[i]));
    for (int c = 0; c < K; ++c) {
      Stats g = stats(cg[c]), w = stats(cw[c]);
      printf("chunk %d/%d units [%d,%d): gpu median %8.1f us  wall median %.3f ms\n", c, K, E.chunkStart[c], E.chunkStart[c + 1], g.median, w.median);
      cj << (c ? "," : "") << "{\"chunk\":" << c << ",\"units\":[" << E.chunkStart[c] << "," << E.chunkStart[c + 1] << "],\"gpu_us\":" << statsJson(g)
         << ",\"wall_ms\":" << statsJson(w) << "}";
    }
    printf("chunked vs single command buffer: max abs diff over head outputs %.3g\n", md);
    chunkDiff = md;
  }
  printf("sum of per-kernel medians : %9.1f us\n", sumMed);
  printf("whole network GPU (1 pair): median %9.1f us  min %9.1f  p10 %9.1f  p90 %9.1f   -> %.1f GFLOP/s\n", sn.median, sn.min, sn.p10,
         sn.p90, sn.median > 0 ? totFlops / (sn.median * 1e3) : 0);
  printf("end-to-end wall (upload+submit+wait+readback): median %.3f ms  min %.3f  p10 %.3f  p90 %.3f\n", se.median, se.min, se.p10, se.p90);
  printf("check: angle %.4f deg (case %s)\n", outHost[head::ANG], caseName.c_str());

  fs::create_directories(resultsDir);
  fs::path jp = fs::path(resultsDir) / (name + ".json");
  std::ofstream f(jp);
  f << "{\"name\":\"" << name << "\",\"engine\":\"qinfer\",\"precision\":\"" << E.precision << "\",\"wtex32\":" << (E.w32tex ? "true" : "false") << ",\"unroll\":" << (E.unroll ? "true" : "false") << ",\"layout\":\""
    << (E.c4 ? "NC4HW4" : "NCHW") << "\",\"layer_precision\":\"" << arg("layer-precision", "") << "\",\"f32_tensors\":\"" << arg("f32-tensors", "") << "\",\"tune_file\":\"" << arg("tune", "") << "\",\"variant\":\"" << E.variantSpec << "\",\"case\":\"" << caseName
    << "\",\"iters\":" << iters << ",\"warmup\":" << warmup << ",\"host_peak_gflops\":" << peak << ",\"total_flops\":" << totFlops
    << ",\"device\":" << ctx.infoJson() << ",\"kernels\":[" << kj.str() << "],\"sum_kernel_median_us\":" << sumMed
    << ",\"net_gpu_us\":" << statsJson(sn) << ",\"e2e_ms\":" << statsJson(se)
    << ",\"split_plan\":\"" << E.splitPlan() << "\",\"split_barrier\":" << (E.splitBarrier ? "true" : "false") << ",\"dispatch_base\":" << (ctx.dispatchBase ? "true" : "false")
    << ",\"max_unit_us\":" << maxUnit << ",\"max_unit\":\"" << maxUnitName << "\",\"unit_samples\":" << unitSamples
    << ",\"max_unit_sample_us\":" << peakUnit << ",\"max_unit_sample\":\"" << peakUnitName << "\""
    << ",\"units\":[" << uj.str() << "],\"chunks\":[" << cj.str() << "],\"chunk_vs_whole_max_abs_diff\":" << chunkDiff
    << ",\"notes\":\"per-kernel times from a separate command buffer with a BOTTOM_OF_PIPE timestamp pair around each dispatch; net_gpu_us from one pair around the whole network in the inference command buffer; e2e = host memcpy to staging + submit + fence wait + memcpy of the 57 KB head region\"}\n";
  printf("wrote %s\n", jp.string().c_str());
  return 0;
}

// The tile/workgroup candidates `qinfer tune` sweeps for a kernel, built from its cfg names (round A: by name, not arity).
// Phase-1 dims: wgx/wgy (workgroup list per kernel family), ocb, px, rm (c4m), rows (a4*). Phase-2 ("extra") dims
// sg / ciu / shw keep the kernel's current value here; cmdTune sweeps them afterwards on the best phase-1 cfgs, and
// tunesplit keeps the tuned values (only phase-1 dims are re-searched there).
static const VkCtx* g_ctx = nullptr;
static int cfgIdx(const Kernel& k, const char* n) {
  for (size_t i = 0; i < k.cfgNames.size(); ++i) if (k.cfgNames[i] == n) return (int)i;
  return -1;
}
static bool isExtraDim(const std::string& n) { return n == "sg" || n == "ciu" || n == "shw" || n == "wreg" || n == "vec"; }
static std::vector<int> extraVals(const std::string& n) {
  if (n == "ciu") return {1, 2, 4};
  if (n == "shw") return {0, 8, 16, 32};
  if (n == "wreg" || n == "vec") return {0, 1};
  std::vector<int> v = {0};  // sg: driver default, then every pinnable power of two (Adreno 740: 64, 128)
  if (g_ctx) for (int sg = 8; sg <= 128; sg *= 2) if (g_ctx->subgroupSizeOk((uint32_t)sg)) v.push_back(sg);
  return v;
}
static std::vector<std::vector<int>> tuneCands(const Kernel& k) {
  // rounds 1-2 list (c4 family, Winograd, convT c4) + round A Adreno shapes (64x2, 32x8, 8x32, 4x16)
  static const std::vector<std::array<int, 2>> wgs = {{64, 1}, {32, 2}, {16, 4}, {8, 8}, {128, 1}, {32, 4}, {16, 8}, {8, 16}, {64, 4}, {16, 16},
                                                      {64, 2}, {32, 8}, {8, 32}, {4, 16}};
  // round 3 Mali conv (c4m/c4mp): 16/32-thread workgroups (Mali subgroup = 16); round A adds 128/256-thread Adreno shapes
  static const std::vector<std::array<int, 2>> wgsM = {{16, 1}, {8, 2}, {4, 4}, {32, 1}, {16, 2}, {8, 4}, {64, 1}, {32, 2}, {16, 4}, {8, 8}, {16, 8}, {8, 16},
                                                       {32, 4}, {64, 2}, {128, 1}, {64, 4}, {32, 8}, {16, 16}};
  // round A Adreno kernels (a4* conv / convT, wg4*): whole waves of 64, 128, 256 threads in 1D and 2D shapes
  static const std::vector<std::array<int, 2>> wgsA = {{64, 1}, {32, 2}, {16, 4}, {8, 8}, {4, 16}, {128, 1}, {64, 2}, {32, 4}, {16, 8}, {8, 16},
                                                       {4, 32}, {64, 4}, {32, 8}, {16, 16}, {8, 32}};
  bool mali = cfgIdx(k, "rm") >= 0, adreno = k.variant.rfind("a4", 0) == 0 || k.variant.rfind("b4", 0) == 0 || k.variant.rfind("wg4", 0) == 0;
  const auto& wl = mali ? wgsM : adreno ? wgsA : wgs;
  std::map<std::string, std::vector<int>> vals;
  vals["ocb"] = mali || adreno ? std::vector<int>{1, 2, 4} : std::vector<int>{1, 2, 4, 8};
  vals["px"] = mali ? std::vector<int>{2, 4, 8} : adreno ? std::vector<int>{4, 8} : std::vector<int>{1, 2, 4, 8};
  vals["rm"] = {1, 2};
  vals["rows"] = {1, 2, 4};
  std::vector<std::vector<int>> cands;
  for (auto& wg : wl) {
    std::vector<std::vector<int>> part = {{}};
    for (size_t i = 0; i < k.cfgNames.size(); ++i) {
      const std::string& n = k.cfgNames[i];
      std::vector<int> vs;
      if (n == "wgx") vs = {wg[0]};
      else if (n == "wgy") vs = {wg[1]};
      else if (!isExtraDim(n) && vals.count(n)) vs = vals[n];
      else vs = {i < k.cfg.size() ? k.cfg[i] : 0};
      std::vector<std::vector<int>> nx;
      for (auto& pp : part) for (int v : vs) { auto q = pp; q.push_back(v); nx.push_back(q); }
      part.swap(nx);
    }
    cands.insert(cands.end(), part.begin(), part.end());
  }
  return cands;
}

// Workgroups that are mostly idle for this layer (wg dim > 2x the next pow2 of the threads needed, and > 8).
static bool mostlyIdle(const Kernel& kk, const LayerDesc& L, const std::vector<int>& c) {
  int ipx = cfgIdx(kk, "px"), irm = cfgIdx(kk, "rm"), irows = cfgIdx(kk, "rows");
  bool c4conv = ipx >= 0 && irows < 0 && kk.spec.size() > 4;  // c4 / c4m: spec[4] = fused pool (2 rows per thread)
  int nx = ipx >= 0 ? L.w / c[ipx] : L.w;
  int ny = irows >= 0 ? L.h / c[irows] : c4conv ? L.h / ((1 + (int)kk.spec[4]) * (irm >= 0 ? c[irm] : 1)) : L.h;
  auto p2 = [](int v) { int q = 1; while (q < v) q <<= 1; return q; };
  return (c[0] > 8 && c[0] > 2 * p2(nx)) || (c[1] > 8 && c[1] > 2 * p2(ny));
}

// Sweep the specialization constants (tile / workgroup) of every tunable kernel, verify each candidate's output
// against the current config, and write the fastest per layer as JSON that --tune loads. Run it ON the target device:
// configs that are best on the RTX 3060 are not expected to be best on Adreno.
static int cmdTune(Engine& E, VkCtx& ctx, const std::string& dataDir, const std::string& resultsDir) {
  if (!E.hasTimestamps()) fatal("tune needs GPU timestamps");
  int reps = std::stoi(arg("reps", "20")), trials = std::stoi(arg("trials", "7"));
  std::string only = "," + arg("layers", "") + ",";
  std::vector<float> img, view;
  std::string caseName = loadBenchCase(E, dataDir, img, view);
  E.setInput(img.data(), view.data());
  // populate every activation with real data, and warm the GPU up to its sustained clock before timing anything
  int warm = std::stoi(arg("warmup", "300"));
  for (int i = 0; i < warm; ++i) E.run();
  std::ostringstream lj;
  int nl = 0;
  double sumBase = 0, sumBest = 0;
  for (size_t i = 0; i < E.kernels.size(); ++i) {
    Kernel& k = E.kernels[i];
    const LayerDesc& L = E.layers[i];
    if (k.skip || !k.reconfig || (only != ",," && only.find("," + k.layer + ",") == std::string::npos)) continue;
    // reference output with the current cfg
    E.timeKernel(k, 1, 1);
    E.dumpAll();
    std::vector<std::vector<float>> ref;
    double refMax = 0;
    for (auto& w : k.writes) { ref.push_back(E.dumpedF32(w)); for (float x : ref.back()) refMax = std::max(refMax, (double)std::fabs(x)); }
    double base = E.timeKernel(k, reps, trials);
    std::vector<int> bestCfg = k.cfg;
    double best = base, worstDiff = 0;
    int tested = 0, rejected = 0;
    std::vector<std::vector<int>> cands = tuneCands(k);
    std::vector<std::pair<double, std::vector<int>>> passed;  // round A: phase-1 results for the phase-2 (sg/ciu/shw) sweep
    std::set<std::vector<int>> seen;
    bool phase2 = false;
    for (size_t ci = 0;; ++ci) {
      if (ci == cands.size()) {  // round A phase 2: extra dims (sg, ciu, shw) on the best phase-1 cfgs (--tune-top, default 4)
        if (phase2) break;
        phase2 = true;
        std::sort(passed.begin(), passed.end());
        int top = std::stoi(arg("tune-top", "4"));
        std::vector<std::vector<int>> base;
        for (auto& pc : passed) if ((int)base.size() < top) base.push_back(pc.second);
        if (std::find(base.begin(), base.end(), k.cfg) == base.end()) base.push_back(k.cfg);
        for (auto& b0 : base) {
          std::vector<std::vector<int>> part = {{}};
          for (size_t q = 0; q < k.cfgNames.size(); ++q) {
            std::vector<int> vs = isExtraDim(k.cfgNames[q]) ? extraVals(k.cfgNames[q]) : std::vector<int>{b0[q]};
            std::vector<std::vector<int>> nx;
            for (auto& pp : part) for (int v : vs) { auto r = pp; r.push_back(v); nx.push_back(r); }
            part.swap(nx);
          }
          for (auto& r : part) if (!seen.count(r)) cands.push_back(r);
        }
        if (ci == cands.size()) break;
      }
      const std::vector<int> c = cands[ci];
      Kernel kk = k;
      if (!kk.reconfig(E, L, kk, c) || mostlyIdle(kk, L, c) || !seen.insert(kk.cfg).second) continue;
      kk.pipe = &ctx.getPipeline(kk.shader, (uint32_t)kk.binds.size(), kk.spec, kk.btypes, kk.sg);
      double us = E.timeKernel(kk, reps, trials);
      E.dumpAll();
      double diff = 0;
      for (size_t w = 0; w < k.writes.size(); ++w) {
        std::vector<float> o = E.dumpedF32(k.writes[w]);
        for (size_t j = 0; j < o.size(); ++j) diff = std::max(diff, (double)std::fabs(o[j] - ref[w][j]));
      }
      ++tested;
      worstDiff = std::max(worstDiff, diff);
      if (diff > 1e-3 * (1.0 + refMax)) {
        ++rejected;
        std::string cs;
        for (size_t q = 0; q < kk.cfg.size(); ++q) cs += (q ? "," : "") + std::to_string(kk.cfg[q]);
        fprintf(stderr, "[tune] %s cfg rejected: max diff %.3g cfg %s\n", k.layer.c_str(), diff, cs.c_str());
        continue;
      }
      if (us < best) { best = us; bestCfg = kk.cfg; }
      if (!phase2) passed.push_back({us, kk.cfg});
    }
    // re-time start and best back to back (clock drift during the sweep would otherwise bias the ratio)
    Kernel bk = k;
    bk.reconfig(E, L, bk, bestCfg);
    bk.pipe = &ctx.getPipeline(bk.shader, (uint32_t)bk.binds.size(), bk.spec, bk.btypes, bk.sg);
    base = E.timeKernel(k, reps, trials);
    best = std::min(base, E.timeKernel(bk, reps, trials));
    if (best == base) bestCfg = k.cfg, bk = k;
    E.timeKernel(k, 1, 1);  // restore outputs from the original config
    printf("%-6s %-5s base %8.1f us  best %8.1f us  (%4.2fx)  cfg %s  tested %d rejected %d\n", k.layer.c_str(), k.variant.c_str(), base, best,
           base / best, cfgJson(bk).c_str(), tested, rejected);
    sumBase += base; sumBest += best;
    lj << (nl++ ? ",\n" : "") << "  \"" << k.layer << "\": {\"variant\":\"" << k.variant << "\",\"precision\":\"" << E.precisionFor(k.layer)
       << "\",\"shader\":\"" << k.shader << "\",\"cfg\":" << cfgJson(bk) << ",\"us\":" << best << ",\"start_us\":" << base
       << ",\"start_cfg\":" << cfgJson(k) << ",\"tested\":" << tested << ",\"rejected\":" << rejected << ",\"max_abs_diff_vs_start\":" << worstDiff << "}";
  }
  printf("sum over tuned kernels: start %.1f us -> best %.1f us\n", sumBase, sumBest);
  std::string dev = ctx.props.deviceName;
  for (char& ch : dev) if (!isalnum((unsigned char)ch)) ch = '_';
  std::string out = arg("out", (fs::path(resultsDir) / ("tune_" + dev + "_" + arg("precision", "fp32") + ".json")).string());
  std::ofstream f(out);
  f << "{\"device\":\"" << ctx.props.deviceName << "\",\"precision\":\"" << E.precision << "\",\"variant\":\"" << E.variantSpec
    << "\",\"case\":\"" << caseName << "\",\"reps\":" << reps << ",\"trials\":" << trials << ",\"max_acc\":" << E.maxAcc
    << ",\"required_subgroup_size\":" << ctx.requiredSubgroupSize
    << ",\"note\":\"per-dispatch median us, kernel repeated back to back with barriers; outputs verified against the start cfg\",\"layers\":{\n"
    << lj.str() << "\n}}\n";
  printf("wrote %s\n", out.c_str());
  return 0;
}

// Round 5 split tune: for every layer whose dispatch is longer than the target, search tile cfg x split (ny row bands x
// nz output-channel slabs) jointly, timing each part on its own (repeated back to back with barriers, as in the
// per-unit timing). Pick the plan with the lowest summed part time whose longest part is <= the target (else the lowest
// longest part). Every candidate must reproduce the start cfg's output BIT FOR BIT (tile changes and splits must not
// change the accumulation order). Run with the base --tune file loaded; writes an overlay JSON (only the split layers)
// that tools/r5/merge_split_tune.py merges into the base file for `--tune MERGED --split tune`.
static int cmdTuneSplit(Engine& E, VkCtx& ctx, const std::string& dataDir, const std::string& resultsDir) {
  if (!E.hasTimestamps()) fatal("tunesplit needs GPU timestamps");
  double maxUs = std::stod(arg("split-max-us", "2000"));
  double target = std::stod(arg("split-target", std::to_string(0.9 * maxUs)));
  int reps = std::stoi(arg("reps", "10")), trials = std::stoi(arg("trials", "5"));
  int topN = std::stoi(arg("top", "10")), extra = std::stoi(arg("extra-parts", "3"));
  std::string only = "," + arg("layers", "") + ",";
  std::vector<float> img, view;
  std::string caseName = loadBenchCase(E, dataDir, img, view);
  E.setInput(img.data(), view.data());
  int warm = std::stoi(arg("warmup", "300"));
  for (int i = 0; i < warm; ++i) E.run();
  std::ostringstream lj;
  int nl = 0;
  double sumStartAll = 0, sumBestAll = 0, sumR4All = 0;
  for (size_t i = 0; i < E.kernels.size(); ++i) {
    Kernel& k = E.kernels[i];
    const LayerDesc& L = E.layers[i];
    if (k.skip || !k.reconfig || (only != ",," && only.find("," + k.layer + ",") == std::string::npos)) continue;
    if (k.op != "conv3x3" && k.op != "convt2x2") continue;
    double start = E.timeKernel(k, reps, trials);
    if (only == ",," && start <= target) continue;
    E.timeKernel(k, 1, 1);
    E.dumpAll();
    std::vector<std::vector<float>> ref;
    for (auto& w : k.writes) ref.push_back(E.dumpedF32(w));
    auto exact = [&](const Kernel& kk) {
      E.dumpAll();
      for (size_t w = 0; w < kk.writes.size(); ++w) {
        std::vector<float> o = E.dumpedF32(kk.writes[w]);
        if (o.size() != ref[w].size() || memcmp(o.data(), ref[w].data(), o.size() * 4) != 0) return false;
      }
      return true;
    };
    // 1) whole-dispatch time of every candidate cfg (bit-exact output required)
    struct C { std::vector<int> cfg; double us; };
    std::vector<C> cs;
    int tested = 0, rejected = 0;
    std::vector<std::vector<int>> cands = tuneCands(k);
    cands.push_back(k.cfg);
    for (auto& c : cands) {
      Kernel kk = k;
      if (!kk.reconfig(E, L, kk, c) || (c != k.cfg && mostlyIdle(kk, L, c))) continue;
      bool dup = false;
      for (auto& x : cs) dup = dup || x.cfg == kk.cfg;
      if (dup) continue;
      kk.pipe = &ctx.getPipeline(kk.shader, (uint32_t)kk.binds.size(), kk.spec, kk.btypes, kk.sg);
      double us = E.timeKernel(kk, reps, trials);
      ++tested;
      if (!exact(kk)) { ++rejected; continue; }
      cs.push_back({kk.cfg, us});
    }
    std::sort(cs.begin(), cs.end(), [](const C& a, const C& b) { return a.us < b.us; });
    if ((int)cs.size() > topN) {
      std::vector<C> keep(cs.begin(), cs.begin() + topN);
      bool haveStart = false;
      for (auto& x : keep) haveStart = haveStart || x.cfg == k.cfg;
      if (!haveStart) for (auto& x : cs) if (x.cfg == k.cfg) keep.push_back(x);
      cs = keep;
    }
    // 2) splits of the kept cfgs: every ny x nz with nmin <= ny*nz <= nmin + extra
    struct P { std::vector<int> cfg; int ny, nz; std::string desc; std::vector<double> parts; double mx, sum, whole; };
    std::vector<P> ps;
    int splitRejected = 0;
    for (auto& c : cs) {
      Kernel kk = k;
      kk.reconfig(E, L, kk, c.cfg);
      kk.pipe = &ctx.getPipeline(kk.shader, (uint32_t)kk.binds.size(), kk.spec, kk.btypes, kk.sg);
      int gy = (int)kk.groups[1], gz = (int)kk.groups[2];
      int nmin = std::max(1, (int)std::ceil(c.us / target));
      for (int n = nmin; n <= std::min(32, nmin + extra); ++n)
        for (int ny = 1; ny <= std::min(n, gy); ++ny) {
          if (n % ny) continue;
          int nz = n / ny;
          if (nz > gz) continue;
          makeSplitParts(kk, ny, nz);
          if (ny * nz > 1 && (int)kk.parts.size() != ny * nz) continue;
          P p{c.cfg, ny, nz, kk.parts.empty() ? "1" : kk.splitDesc, {}, 0, 0, c.us};
          if (kk.parts.empty()) p.parts.push_back(c.us);
          else for (size_t q = 0; q < kk.parts.size(); ++q) p.parts.push_back(E.timeKernel(kk, reps, trials, (int)q));
          if (!kk.parts.empty() && !exact(kk)) { ++splitRejected; continue; }
          for (double x : p.parts) { p.mx = std::max(p.mx, x); p.sum += x; }
          ps.push_back(p);
        }
      // round A2: input-channel splits (sequential parts over the whole grid; nz = -nc marks them)
      if (kk.ciPush >= 0)
        for (int nc = std::max(2, nmin); nc <= std::min(L.cin, nmin + extra); ++nc) {
          if (!makeCiParts(kk, nc, L.cin)) continue;
          P p{c.cfg, 1, -nc, kk.splitDesc, {}, 0, 0, c.us};
          for (size_t q = 0; q < kk.parts.size(); ++q) p.parts.push_back(E.timeKernel(kk, reps, trials, (int)q));
          E.timeKernel(kk, 1, 1, -2);  // the parts once, in order (per-part timing repeats the resume parts)
          if (!exact(kk)) { ++splitRejected; continue; }
          for (double x : p.parts) { p.mx = std::max(p.mx, x); p.sum += x; }
          ps.push_back(p);
        }
    }
    if (ps.empty()) { fprintf(stderr, "[tunesplit] %s: no candidate\n", k.layer.c_str()); continue; }
    auto better = [&](const P& a, const P& b) {  // feasible first; then lowest sum (fewer parts within 1%); else lowest max
      bool fa = a.mx <= target, fb = b.mx <= target;
      if (fa != fb) return fa;
      if (!fa) return a.mx < b.mx;
      if (std::fabs(a.sum - b.sum) < 0.01 * std::min(a.sum, b.sum)) return a.parts.size() < b.parts.size() || (a.parts.size() == b.parts.size() && a.sum < b.sum);
      return a.sum < b.sum;
    };
    std::vector<P*> ranked;
    for (auto& p : ps) ranked.push_back(&p);
    std::stable_sort(ranked.begin(), ranked.end(), [&](const P* a, const P* b) {  // strict weak order: feasible, then sum / max
      bool fa = a->mx <= target, fb = b->mx <= target;
      if (fa != fb) return fa;
      return fa ? a->sum < b->sum : a->mx < b->mx;
    });
    // 3) the sweep is noisy (DVFS / thermal drift): re-time the best few plans (plus the start cfg's best plan) back to
    //    back with 2x reps and decide on the re-timed numbers
    auto retime = [&](const P& p, std::vector<double>& out) {
      Kernel kk = k;
      kk.reconfig(E, L, kk, p.cfg);
      kk.pipe = &ctx.getPipeline(kk.shader, (uint32_t)kk.binds.size(), kk.spec, kk.btypes, kk.sg);
      if (p.nz < 0) makeCiParts(kk, -p.nz, L.cin); else makeSplitParts(kk, p.ny, p.nz);
      out.clear();
      if (kk.parts.empty()) out.push_back(E.timeKernel(kk, 2 * reps, trials));
      else for (size_t q = 0; q < kk.parts.size(); ++q) out.push_back(E.timeKernel(kk, 2 * reps, trials, (int)q));
    };
    int finalists = std::stoi(arg("finalists", "5"));
    std::vector<P*> fin;
    for (P* p : ranked) if ((int)fin.size() < finalists) fin.push_back(p);
    P* r4 = nullptr;  // the best plan with the start cfg (the most a round-4 style split without retuning can reach)
    for (P* p : ranked) if (p->cfg == k.cfg) { r4 = p; break; }
    if (r4 && std::find(fin.begin(), fin.end(), r4) == fin.end()) fin.push_back(r4);
    for (P* p : fin) {
      std::vector<double> t;
      retime(*p, t);
      p->parts = t; p->mx = 0; p->sum = 0;
      for (double x : t) { p->mx = std::max(p->mx, x); p->sum += x; }
    }
    P* best = fin[0];
    for (P* p : fin) if (better(*p, *best)) best = p;
    std::vector<double> bp = best->parts, rp;
    if (r4) rp = r4->parts;
    double startRe = E.timeKernel(k, 2 * reps, trials);
    E.timeKernel(k, 1, 1);  // restore outputs from the start cfg
    double bsum = 0, bmx = 0, rsum = 0, rmx = 0;
    for (double x : bp) { bsum += x; bmx = std::max(bmx, x); }
    for (double x : rp) { rsum += x; rmx = std::max(rmx, x); }
    Kernel bk = k;
    bk.reconfig(E, L, bk, best->cfg);
    printf("%-5s start %7.1f us | start cfg %-5s max %7.1f sum %7.1f (%+5.1f%%) | retuned %s %-5s max %7.1f sum %7.1f (%+5.1f%%) [%zu cfgs, %zu plans, rej %d/%d]\n",
           k.layer.c_str(), startRe, r4 ? r4->desc.c_str() : "-", rmx, rsum, 100.0 * (rsum / startRe - 1), cfgJson(bk).c_str(), best->desc.c_str(), bmx, bsum,
           100.0 * (bsum / startRe - 1), cs.size(), ps.size(), rejected, splitRejected);
    fflush(stdout);
    sumStartAll += startRe; sumBestAll += bsum; sumR4All += r4 ? rsum : startRe;
    std::ostringstream pj, rj;
    for (size_t q = 0; q < bp.size(); ++q) pj << (q ? "," : "") << bp[q];
    for (size_t q = 0; q < rp.size(); ++q) rj << (q ? "," : "") << rp[q];
    lj << (nl++ ? ",\n" : "") << "  \"" << k.layer << "\": {\"variant\":\"" << k.variant << "\",\"precision\":\"" << E.precisionFor(k.layer)
       << "\",\"shader\":\"" << k.shader << "\",\"cfg\":" << cfgJson(bk) << ",\"split\":\"" << (best->parts.size() > 1 ? best->desc : "")
       << "\",\"parts_us\":[" << pj.str() << "],\"sum_us\":" << bsum << ",\"max_part_us\":" << bmx << ",\"unsplit_us_this_cfg\":" << best->whole
       << ",\"start_us\":" << startRe << ",\"start_cfg\":" << cfgJson(k) << ",\"start_cfg_split\":\"" << (r4 ? r4->desc : "")
       << "\",\"start_cfg_parts_us\":[" << rj.str() << "],\"cfgs_tested\":" << tested << ",\"cfgs_rejected_not_exact\":" << rejected
       << ",\"cfgs_split\":" << cs.size() << ",\"plans\":" << ps.size() << ",\"plans_rejected_not_exact\":" << splitRejected << "}";
  }
  printf("split layers: unsplit %.1f us | start-cfg split %.1f us (%+.1f%%) | retuned split %.1f us (%+.1f%%)\n", sumStartAll, sumR4All,
         100.0 * (sumR4All / std::max(1.0, sumStartAll) - 1), sumBestAll, 100.0 * (sumBestAll / std::max(1.0, sumStartAll) - 1));
  std::string out = arg("out", (fs::path(resultsDir) / "tunesplit.json").string());
  std::ofstream f(out);
  f << "{\"device\":\"" << ctx.props.deviceName << "\",\"precision\":\"" << E.precision << "\",\"variant\":\"" << E.variantSpec
    << "\",\"case\":\"" << caseName << "\",\"reps\":" << reps << ",\"trials\":" << trials << ",\"split_max_us\":" << maxUs
    << ",\"split_target_us\":" << target << ",\"base_tune\":\"" << arg("tune", "") << "\""
    << ",\"note\":\"overlay: only split layers; part times are per-part medians (part repeated back to back with barriers); "
       "every cfg and split is bit-exact vs the start cfg\",\"layers\":{\n"
    << lj.str() << "\n}}\n";
  printf("wrote %s\n", out.c_str());
  return 0;
}

int main(int argc, char** argv) {
  if (argc < 2) {
    fprintf(stderr, "usage: qinfer info|run|bench [--opts]  (see src/main.cpp header)\n");
    return 1;
  }
  std::string cmd = argv[1];
  for (int i = 2; i < argc; ++i) {
    std::string a = argv[i];
    if (a.rfind("--", 0) != 0) { fprintf(stderr, "unexpected arg %s\n", a.c_str()); return 1; }
    a = a.substr(2);
    if (i + 1 < argc && std::string(argv[i + 1]).rfind("--", 0) != 0) g_args[a] = argv[++i];
    else g_args[a] = "1";
  }
  std::string ed = exeDir();
  VkCtx ctx;
  ctx.shaderDir = arg("shaders", ed + "/shaders");
  applyCtxOptions(ctx, g_args);
  if (!ctx.init(std::stoi(arg("device", "-1")))) return 2;
  g_ctx = &ctx;
  if (cmd == "info") {
    ctx.printInfo();
    if (flag("json")) { std::ofstream f(arg("json")); f << ctx.infoJson() << "\n"; }
    ctx.destroy();
    return 0;
  }
  std::string dataDir = arg("data", firstExisting({ed + "/../../data", ed + "/data", "data", "../data"}, "weights.json"));
  if (dataDir.empty()) fatal("data dir with weights.json not found (use --data)");
  std::string resultsDir = arg("results", fs::exists(ed + "/../../results") ? ed + "/../../results" : ed + "/results");
  resultsDir = fs::path(resultsDir).lexically_normal().string();
  Engine E(ctx);
  E.loadWeights(dataDir);
  // texel weights: fp32 weights via storage buffers are 1.5-3x slower on Mali (opt2 f16s --w32 38.8 ms vs opt2tw 25.5 ms tuned)
  std::string variant = configureEngine(E, ctx, g_args, cmd != "tune");
  if (cmd == "tunesplit") {
    if (ctx.apiVersion < VK_API_VERSION_1_1) fatal("tunesplit needs Vulkan 1.1 (vkCmdDispatchBase)");
    ctx.dispatchBase = true;
  }
  E.build(variant);
  if (cmd != "tune" && cmd != "tunesplit") {
    std::vector<float> img, view;
    std::string cn = loadBenchCase(E, dataDir, img, view);
    std::string log = applyRuntimeOptions(E, g_args, img.data(), view.data());
    if (!log.empty()) fprintf(stderr, "[engine] case %s: %s\n", cn.c_str(), log.c_str());
  }
  int rc = 1;
  if (cmd == "run") rc = cmdRun(E, dataDir);
  else if (cmd == "bench") rc = cmdBench(E, ctx, dataDir, resultsDir);
  else if (cmd == "tune") rc = cmdTune(E, ctx, dataDir, resultsDir);
  else if (cmd == "tunesplit") rc = cmdTuneSplit(E, ctx, dataDir, resultsDir);
  else fprintf(stderr, "unknown command %s\n", cmd.c_str());
  E.destroy();
  ctx.destroy();
  return rc;
}
