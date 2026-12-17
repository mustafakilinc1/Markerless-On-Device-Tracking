// Shared option handling for the CLI (main.cpp) and the Unity plugin (qi_create_opts): the same flag names in both.
#include <cstdio>
#include <sstream>
#include "engine.h"

namespace qi {

std::map<std::string, std::string> parseOptions(const std::string& s) {
  std::map<std::string, std::string> m;
  std::stringstream ss(s);
  std::vector<std::string> tok;
  std::string t;
  while (ss >> t) tok.push_back(t);
  for (size_t i = 0; i < tok.size(); ++i) {
    if (tok[i].rfind("--", 0) != 0) fatal("option '%s': expected --name [value]", tok[i].c_str());
    std::string k = tok[i].substr(2);
    if (i + 1 < tok.size() && tok[i + 1].rfind("--", 0) != 0) m[k] = tok[++i];
    else m[k] = "1";
  }
  return m;
}

static std::string get(const std::map<std::string, std::string>& a, const std::string& k, const std::string& d = "") {
  auto it = a.find(k);
  return it == a.end() ? d : it->second;
}

void applyCtxOptions(VkCtx& ctx, const std::map<std::string, std::string>& a) {
  {
    auto sp = a.find("fence-spin");
    ctx.fenceSpin = sp != a.end() && sp->second != "0";
  }
  auto it = a.find("queue-priority");
  if (it == a.end()) return;
  if (it->second != "high" && it->second != "default") fatal("--queue-priority must be high or default");
  ctx.queuePriority = it->second;
}

std::string configureEngine(Engine& E, VkCtx& ctx, const std::map<std::string, std::string>& a, bool loadTune) {
  auto has = [&](const char* k) { return a.count(k) != 0; };
  // Keep the full-suite FP32 path as the no-flags default. An explicit precision without a variant selects opt2tw.
  std::string variant = get(a, "variant", has("precision") ? "opt2tw" : "oc4px4");
  E.precision = get(a, "precision", "fp32");
  E.maxAcc = std::stoi(get(a, "max-acc", "32"));
  E.w32tex = (has("w32") || has("wtex32")) && get(a, "w32", "1") != "0";
  E.unroll = std::stoi(get(a, "unroll", "0")) != 0;
  {  // --w32-layers c9,c10,c11,up (implies --w32)
    std::stringstream ss(get(a, "w32-layers"));
    std::string it;
    while (std::getline(ss, it, ',')) if (!it.empty()) { E.w32Layers.insert(it); E.w32tex = true; }
  }
  ctx.requiredSubgroupSize = (uint32_t)std::stoi(get(a, "subgroup", "0"));
  if (E.precision == "mix") {  // preset: fp16 storage everywhere; fp16 math (f16a) on c2..c6; c1, decoder and head fp32 math
    E.precision = "f16s";
    for (const char* l : {"c2", "c3", "c4", "c5", "c6"}) E.layerPrecision[l] = "f16a";
  }
  {  // round 3: --f32-tensors e1a (fp32 storage for these activations inside an fp16-storage network)
    std::stringstream ss(get(a, "f32-tensors"));
    std::string it;
    while (std::getline(ss, it, ',')) if (!it.empty()) E.f32Tensors.insert(it);
  }
  {  // --layer-precision c1=f16,c2=f16
    std::stringstream ss(get(a, "layer-precision"));
    std::string it;
    while (std::getline(ss, it, ','))
      if (it.find('=') != std::string::npos) E.layerPrecision[it.substr(0, it.find('='))] = it.substr(it.find('=') + 1);
  }
  if (has("tune") && loadTune) {
    std::vector<char> tj = readFile(get(a, "tune"));
    E.tune = Json::parse(std::string(tj.begin(), tj.end()));
    E.hasTune = true;
  }
  // round 4: split dispatches need pipelines created with VK_PIPELINE_CREATE_DISPATCH_BASE_BIT
  if (has("split") || has("split-max-us")) {
    if (ctx.apiVersion < VK_API_VERSION_1_1) fatal("--split needs Vulkan 1.1 (vkCmdDispatchBase)");
    ctx.dispatchBase = true;
  }
  if (has("dispatch-base")) ctx.dispatchBase = true;  // A/B: the pipeline flag alone, without splitting
  E.splitBarrier = has("split-barrier");
  return variant;
}

std::string applyRuntimeOptions(Engine& E, const std::map<std::string, std::string>& a, const float* image, const float* view) {
  auto has = [&](const char* k) { return a.count(k) != 0; };
  if (!has("split") && !has("split-max-us") && !has("chunks")) return "";
  E.setInput(image, view);
  for (int i = 0; i < std::stoi(get(a, "split-warmup", "30")); ++i) E.run();
  std::string log;
  char b[256];
  if (has("split")) {  // round 5: "--split tune" = the per-layer split plan stored in the (split-tuned) --tune file
    std::string sp = get(a, "split");
    if (sp == "tune") {
      sp = E.tunedSplitSpec();
      if (sp.empty()) fatal("--split tune: the --tune file has no split entries matching this config");
    }
    E.applySplitSpec(sp);
  }
  if (has("split-max-us")) {
    double w = E.autoSplit(std::stod(get(a, "split-max-us")));
    snprintf(b, sizeof b, "auto split (max %s us): plan '%s', last measured max unit %.1f us", get(a, "split-max-us").c_str(), E.splitPlan().c_str(), w);
    log += b;
  } else if (has("split")) log += "split plan '" + E.splitPlan() + "'";
  if (has("chunks")) {
    E.setChunks(std::stoi(get(a, "chunks")));
    std::string cs;
    for (size_t c = 0; c + 1 < E.chunkStart.size(); ++c) cs += (c ? " " : "") + std::to_string(E.chunkStart[c]) + "-" + std::to_string(E.chunkStart[c + 1]);
    snprintf(b, sizeof b, "%s%d chunks over %zu units: ", log.empty() ? "" : "; ", E.chunkCount(), E.units.size());
    log += b + cs;
  }
  return log;
}

}  // namespace qi
