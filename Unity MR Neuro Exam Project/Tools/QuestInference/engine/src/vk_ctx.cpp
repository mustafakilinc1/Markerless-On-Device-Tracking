#include "vk_ctx.h"
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#ifdef QINFER_PLUGIN
#include <stdexcept>
#endif
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <unistd.h>
#endif

namespace qi {

void fatal(const char* fmt, ...) {
  va_list ap;
  va_start(ap, fmt);
#ifdef QINFER_PLUGIN
  char message[1024];
  vsnprintf(message, sizeof(message), fmt, ap);
  va_end(ap);
  throw std::runtime_error(message);
#else
  fprintf(stderr, "FATAL: ");
  vfprintf(stderr, fmt, ap);
  fprintf(stderr, "\n");
  va_end(ap);
  fflush(stderr);
  exit(2);
#endif
}

std::string exeDir() {
  char buf[4096] = {0};
#ifdef _WIN32
  GetModuleFileNameA(nullptr, buf, sizeof(buf) - 1);
  std::string s(buf);
  size_t p = s.find_last_of("\\/");
#else
  ssize_t n = readlink("/proc/self/exe", buf, sizeof(buf) - 1);
  std::string s(n > 0 ? std::string(buf, (size_t)n) : std::string("./x"));
  size_t p = s.find_last_of('/');
#endif
  return p == std::string::npos ? std::string(".") : s.substr(0, p);
}

std::vector<char> readFile(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) fatal("cannot open %s", path.c_str());
  return std::vector<char>((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

static bool hasExt(const std::vector<std::string>& v, const char* e) {
  for (auto& s : v) if (s == e) return true;
  return false;
}

bool VkCtx::init(int deviceIndex) {
  if (!vkLoadLibrary()) return false;
  uint32_t loaderVer = VK_API_VERSION_1_0;
  if (vkEnumerateInstanceVersion_) vkEnumerateInstanceVersion_(&loaderVer);
  VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
  app.pApplicationName = "qinfer";
  app.apiVersion = loaderVer >= VK_API_VERSION_1_3 ? VK_API_VERSION_1_3 : (loaderVer >= VK_API_VERSION_1_1 ? loaderVer : VK_API_VERSION_1_0);
  std::vector<const char*> instExt;
  if (app.apiVersion < VK_API_VERSION_1_1) instExt.push_back("VK_KHR_get_physical_device_properties2");
  VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
  ici.pApplicationInfo = &app;
  ici.enabledExtensionCount = (uint32_t)instExt.size();
  ici.ppEnabledExtensionNames = instExt.data();
  VKCHECK(vkCreateInstance(&ici, nullptr, &instance));
  vkLoadInstance(instance);

  uint32_t n = 0;
  vkEnumeratePhysicalDevices(instance, &n, nullptr);
  if (!n) { fprintf(stderr, "no Vulkan devices\n"); return false; }
  std::vector<VkPhysicalDevice> devs(n);
  vkEnumeratePhysicalDevices(instance, &n, devs.data());
  int pick = -1;
  if (deviceIndex >= 0 && deviceIndex < (int)n) pick = deviceIndex;
  else {
    int best = -1;
    for (uint32_t i = 0; i < n; ++i) {
      VkPhysicalDeviceProperties p;
      vkGetPhysicalDeviceProperties(devs[i], &p);
      int score = p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU ? 3 : p.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU ? 2 : 1;
      if (score > best) { best = score; pick = (int)i; }
    }
  }
  phys = devs[pick];
  vkGetPhysicalDeviceProperties(phys, &props);
  vkGetPhysicalDeviceMemoryProperties(phys, &memProps);
  apiVersion = props.apiVersion < app.apiVersion ? props.apiVersion : app.apiVersion;
  for (uint32_t i = 0; i < n; ++i) {
    VkPhysicalDeviceProperties p;
    vkGetPhysicalDeviceProperties(devs[i], &p);
    fprintf(stderr, "[vk] device %u: %s%s\n", i, p.deviceName, (int)i == pick ? "  <== selected" : "");
  }

  // extensions
  uint32_t ne = 0;
  vkEnumerateDeviceExtensionProperties(phys, nullptr, &ne, nullptr);
  std::vector<VkExtensionProperties> exts(ne);
  vkEnumerateDeviceExtensionProperties(phys, nullptr, &ne, exts.data());
  for (auto& e : exts) deviceExtensions.push_back(e.extensionName);
  const bool v12 = apiVersion >= VK_API_VERSION_1_2, v13 = apiVersion >= VK_API_VERSION_1_3;

  // properties chain
  VkPhysicalDeviceSubgroupProperties sgp{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES};
  VkPhysicalDeviceDriverProperties drv{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES};
  VkPhysicalDeviceSubgroupSizeControlProperties sscp{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES};
  VkPhysicalDeviceShaderIntegerDotProductProperties idp{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_PROPERTIES};
  void** tail = nullptr;
  VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
  tail = &p2.pNext;
  if (apiVersion >= VK_API_VERSION_1_1) { *tail = &sgp; tail = &sgp.pNext; }
  bool hasDrv = v12 || hasExt(deviceExtensions, "VK_KHR_driver_properties");
  if (hasDrv) { *tail = &drv; tail = &drv.pNext; }
  bool hasSSC = v13 || hasExt(deviceExtensions, "VK_EXT_subgroup_size_control");
  if (hasSSC) { *tail = &sscp; tail = &sscp.pNext; }
  bool hasIDP = v13 || hasExt(deviceExtensions, "VK_KHR_shader_integer_dot_product");
  if (hasIDP) { *tail = &idp; tail = &idp.pNext; }
  if (vkGetPhysicalDeviceProperties2) vkGetPhysicalDeviceProperties2(phys, &p2);
  subgroupSize = sgp.subgroupSize;
  subgroupStages = sgp.supportedStages;
  subgroupOps = sgp.supportedOperations;
  if (hasDrv) { driverName = drv.driverName; driverInfo = drv.driverInfo; }
  if (hasSSC) { feat.minSubgroupSize = sscp.minSubgroupSize; feat.maxSubgroupSize = sscp.maxSubgroupSize; feat.requiredSubgroupSizeStages = sscp.requiredSubgroupSizeStages; }
  if (hasIDP) {
    feat.intDot4x8PackedSignedAccel = idp.integerDotProduct4x8BitPackedSignedAccelerated;
    feat.intDot4x8PackedUnsignedAccel = idp.integerDotProduct4x8BitPackedUnsignedAccelerated;
    feat.intDot8BitSignedAccel = idp.integerDotProduct8BitSignedAccelerated;
  }
  feat.coopMatKHR = hasExt(deviceExtensions, "VK_KHR_cooperative_matrix");
  feat.coopMatNV = hasExt(deviceExtensions, "VK_NV_cooperative_matrix");

  // features chain (query, then enable the same structs)
  VkPhysicalDevice16BitStorageFeatures f16s{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES};
  VkPhysicalDeviceShaderFloat16Int8Features f16i8{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES};
  VkPhysicalDevice8BitStorageFeatures f8s{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_8BIT_STORAGE_FEATURES};
  VkPhysicalDeviceShaderIntegerDotProductFeatures fidp{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES};
  VkPhysicalDeviceSubgroupSizeControlFeatures fssc{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES};
  VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
  std::vector<const char*> devExt;
  tail = &f2.pNext;
  bool has16s = apiVersion >= VK_API_VERSION_1_1 || hasExt(deviceExtensions, "VK_KHR_16bit_storage");
  if (has16s) { *tail = &f16s; tail = &f16s.pNext; if (apiVersion < VK_API_VERSION_1_1) devExt.push_back("VK_KHR_16bit_storage"); }
  bool hasF16 = v12 || hasExt(deviceExtensions, "VK_KHR_shader_float16_int8");
  if (hasF16) { *tail = &f16i8; tail = &f16i8.pNext; if (!v12) devExt.push_back("VK_KHR_shader_float16_int8"); }
  bool has8s = v12 || hasExt(deviceExtensions, "VK_KHR_8bit_storage");
  if (has8s) { *tail = &f8s; tail = &f8s.pNext; if (!v12) devExt.push_back("VK_KHR_8bit_storage"); }
  if (hasIDP) { *tail = &fidp; tail = &fidp.pNext; if (!v13) devExt.push_back("VK_KHR_shader_integer_dot_product"); }
  if (hasSSC) { *tail = &fssc; tail = &fssc.pNext; if (!v13) devExt.push_back("VK_EXT_subgroup_size_control"); }
  if (vkGetPhysicalDeviceFeatures2) vkGetPhysicalDeviceFeatures2(phys, &f2);
  else vkGetPhysicalDeviceFeatures(phys, &f2.features);
  feat.shaderInt16 = f2.features.shaderInt16;
  feat.storageBuffer16 = has16s && f16s.storageBuffer16BitAccess;
  feat.shaderFloat16 = hasF16 && f16i8.shaderFloat16;
  feat.shaderInt8 = hasF16 && f16i8.shaderInt8;
  feat.storageBuffer8 = has8s && f8s.storageBuffer8BitAccess;
  feat.intDot = hasIDP && fidp.shaderIntegerDotProduct;
  feat.subgroupSizeControl = hasSSC && fssc.subgroupSizeControl;
  feat.computeFullSubgroups = hasSSC && fssc.computeFullSubgroups;
  // enable only a safe subset of core features
  VkPhysicalDeviceFeatures want{};
  want.shaderInt16 = f2.features.shaderInt16;
  want.shaderInt64 = f2.features.shaderInt64;
  f2.features = want;

  // queue: first compute-capable family (prefer one with graphics, i.e. the universal queue)
  uint32_t nq = 0;
  vkGetPhysicalDeviceQueueFamilyProperties(phys, &nq, nullptr);
  queueFamilies.resize(nq);
  vkGetPhysicalDeviceQueueFamilyProperties(phys, &nq, queueFamilies.data());
  queueFamilies.resize(nq);
  const auto& qf = queueFamilies;
  int q = -1;
  for (uint32_t i = 0; i < nq; ++i)
    if ((qf[i].queueFlags & VK_QUEUE_COMPUTE_BIT) && (qf[i].queueFlags & VK_QUEUE_GRAPHICS_BIT)) { q = (int)i; break; }
  if (q < 0)
    for (uint32_t i = 0; i < nq; ++i) if (qf[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { q = (int)i; break; }
  if (q < 0) { fprintf(stderr, "no compute queue\n"); return false; }
  qfi = (uint32_t)q;
  timestampValidBits = qf[qfi].timestampValidBits;

  float prio = 1.0f;
  VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
  qci.queueFamilyIndex = qfi;
  qci.queueCount = 1;
  qci.pQueuePriorities = &prio;
  VkDeviceQueueGlobalPriorityCreateInfoKHR gpi{VK_STRUCTURE_TYPE_DEVICE_QUEUE_GLOBAL_PRIORITY_CREATE_INFO_KHR};
  // Global priority: list what the family supports, then ask for HIGH (fallback MEDIUM, then the driver default).
  const bool v14 = apiVersion >= VK_MAKE_API_VERSION(0, 1, 4, 0);
  const bool hasGP = v14 || hasExt(deviceExtensions, "VK_KHR_global_priority") || hasExt(deviceExtensions, "VK_EXT_global_priority");
  std::vector<VkQueueGlobalPriorityKHR> gpSupported;
  if (hasGP && vkGetPhysicalDeviceQueueFamilyProperties2) {
    std::vector<VkQueueFamilyGlobalPriorityPropertiesKHR> gpp(nq, VkQueueFamilyGlobalPriorityPropertiesKHR{VK_STRUCTURE_TYPE_QUEUE_FAMILY_GLOBAL_PRIORITY_PROPERTIES_KHR});
    std::vector<VkQueueFamilyProperties2> qp2(nq, VkQueueFamilyProperties2{VK_STRUCTURE_TYPE_QUEUE_FAMILY_PROPERTIES_2});
    for (uint32_t i = 0; i < nq; ++i) qp2[i].pNext = &gpp[i];
    uint32_t n2 = nq;
    vkGetPhysicalDeviceQueueFamilyProperties2(phys, &n2, qp2.data());
    for (uint32_t i = 0; i < gpp[qfi].priorityCount && i < VK_MAX_GLOBAL_PRIORITY_SIZE_KHR; ++i) gpSupported.push_back(gpp[qfi].priorities[i]);
    queuePriorityNote = "supported:";
    for (auto pr : gpSupported)
      queuePriorityNote += pr == VK_QUEUE_GLOBAL_PRIORITY_REALTIME_KHR ? " realtime" : pr == VK_QUEUE_GLOBAL_PRIORITY_HIGH_KHR ? " high" : pr == VK_QUEUE_GLOBAL_PRIORITY_MEDIUM_KHR ? " medium" : " low";
    if (gpSupported.empty()) queuePriorityNote += " (none reported)";
  } else queuePriorityNote = hasGP ? "global_priority present, family query unavailable" : "no global_priority extension";
  auto supports = [&](VkQueueGlobalPriorityKHR p) { for (auto x : gpSupported) if (x == p) return true; return false; };
  std::vector<std::pair<VkQueueGlobalPriorityKHR, const char*>> tries;
  if (hasGP && queuePriority != "default") {
    if (gpSupported.empty() || supports(VK_QUEUE_GLOBAL_PRIORITY_HIGH_KHR)) tries.push_back({VK_QUEUE_GLOBAL_PRIORITY_HIGH_KHR, "high"});
    if (gpSupported.empty() || supports(VK_QUEUE_GLOBAL_PRIORITY_MEDIUM_KHR)) tries.push_back({VK_QUEUE_GLOBAL_PRIORITY_MEDIUM_KHR, "medium"});
  }
  VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
  dci.pNext = vkGetPhysicalDeviceFeatures2 ? &f2 : nullptr;
  if (!vkGetPhysicalDeviceFeatures2) dci.pEnabledFeatures = &f2.features;
  dci.queueCreateInfoCount = 1;
  dci.pQueueCreateInfos = &qci;
  VkResult dr = VK_ERROR_INITIALIZATION_FAILED;
  queuePriorityGranted = "default";
  for (size_t t = 0; t <= tries.size(); ++t) {
    const bool withGp = t < tries.size();
    std::vector<const char*> ext = devExt;
    if (withGp && !v14) ext.push_back(hasExt(deviceExtensions, "VK_KHR_global_priority") ? "VK_KHR_global_priority" : "VK_EXT_global_priority");
    qci.pNext = nullptr;
    if (withGp) { gpi.globalPriority = tries[t].first; qci.pNext = &gpi; }
    dci.enabledExtensionCount = (uint32_t)ext.size();
    dci.ppEnabledExtensionNames = ext.data();
    dr = vkCreateDevice(phys, &dci, nullptr, &dev);
    if (dr == VK_SUCCESS) { if (withGp) queuePriorityGranted = tries[t].second; break; }
    fprintf(stderr, "[vk] vkCreateDevice%s%s failed (VkResult %d), falling back\n", withGp ? " with global priority " : "", withGp ? tries[t].second : "", (int)dr);
    dev = VK_NULL_HANDLE;
  }
  if (dr != VK_SUCCESS) fatal("vkCreateDevice failed: VkResult %d (%s:%d)", (int)dr, __FILE__, __LINE__);
  fprintf(stderr, "[vk] queue priority: requested %s, granted %s (%s)\n", queuePriority.c_str(), queuePriorityGranted.c_str(), queuePriorityNote.c_str());
  vkLoadDevice(dev);
  vkGetDeviceQueue(dev, qfi, 0, &queue);

  VkCommandPoolCreateInfo cpi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
  cpi.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
  cpi.queueFamilyIndex = qfi;
  VKCHECK(vkCreateCommandPool(dev, &cpi, nullptr, &cmdPool));
  VkDescriptorPoolSize ps[2] = {{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 4096}, {VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER, 2048}};
  VkDescriptorPoolCreateInfo dpi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
  dpi.maxSets = 1024;
  dpi.poolSizeCount = 2;
  dpi.pPoolSizes = ps;
  VKCHECK(vkCreateDescriptorPool(dev, &dpi, nullptr, &descPool));
  VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
  VKCHECK(vkCreateFence(dev, &fci, nullptr, &fence));
  return true;
}

void VkCtx::destroy() {
  if (!dev) {
    if (instance) vkDestroyInstance(instance, nullptr);
    instance = VK_NULL_HANDLE;
    return;
  }
  vkDeviceWaitIdle(dev);
  for (auto& kv : pipelines_) {
    vkDestroyPipeline(dev, kv.second.pipe, nullptr);
    vkDestroyPipelineLayout(dev, kv.second.layout, nullptr);
    vkDestroyDescriptorSetLayout(dev, kv.second.dsl, nullptr);
  }
  pipelines_.clear();
  vkDestroyFence(dev, fence, nullptr);
  vkDestroyDescriptorPool(dev, descPool, nullptr);
  vkDestroyCommandPool(dev, cmdPool, nullptr);
  vkDestroyDevice(dev, nullptr);
  vkDestroyInstance(instance, nullptr);
  dev = VK_NULL_HANDLE;
  instance = VK_NULL_HANDLE;
}

uint32_t VkCtx::findMem(uint32_t typeBits, VkMemoryPropertyFlags want, VkMemoryPropertyFlags prefer) {
  int fallback = -1;
  for (uint32_t i = 0; i < memProps.memoryTypeCount; ++i) {
    if (!(typeBits & (1u << i))) continue;
    VkMemoryPropertyFlags f = memProps.memoryTypes[i].propertyFlags;
    if ((f & want) != want) continue;
    if ((f & prefer) == prefer) return i;
    if (fallback < 0) fallback = (int)i;
  }
  if (fallback < 0) fatal("no memory type for flags 0x%x", want);
  return (uint32_t)fallback;
}

Buffer VkCtx::createBuffer(VkDeviceSize size, VkBufferUsageFlags usage, bool host, bool readback) {
  Buffer b;
  b.size = size;
  VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
  bci.size = size;
  bci.usage = usage;
  bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
  VKCHECK(vkCreateBuffer(dev, &bci, nullptr, &b.buf));
  VkMemoryRequirements mr;
  vkGetBufferMemoryRequirements(dev, b.buf, &mr);
  VkMemoryPropertyFlags want = host ? VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT : VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
  VkMemoryPropertyFlags prefer = host ? (readback ? (VK_MEMORY_PROPERTY_HOST_CACHED_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)
                                                  : VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)
                                      : VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
  uint32_t mt = findMem(mr.memoryTypeBits, want, prefer);
  b.coherent = (memProps.memoryTypes[mt].propertyFlags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0;
  VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
  mai.allocationSize = mr.size;
  mai.memoryTypeIndex = mt;
  VKCHECK(vkAllocateMemory(dev, &mai, nullptr, &b.mem));
  VKCHECK(vkBindBufferMemory(dev, b.buf, b.mem, 0));
  if (host) VKCHECK(vkMapMemory(dev, b.mem, 0, VK_WHOLE_SIZE, 0, &b.mapped));
  return b;
}

void VkCtx::destroyBuffer(Buffer& b) {
  if (!b.buf) return;
  if (b.mapped) vkUnmapMemory(dev, b.mem);
  vkDestroyBuffer(dev, b.buf, nullptr);
  vkFreeMemory(dev, b.mem, nullptr);
  b = Buffer();
}

void VkCtx::invalidate(const Buffer& b) {
  if (b.coherent || !b.mapped) return;
  VkMappedMemoryRange r{VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE};
  r.memory = b.mem;
  r.size = VK_WHOLE_SIZE;
  vkInvalidateMappedMemoryRanges(dev, 1, &r);
}

void VkCtx::flush(const Buffer& b) {
  if (b.coherent || !b.mapped) return;
  VkMappedMemoryRange r{VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE};
  r.memory = b.mem;
  r.size = VK_WHOLE_SIZE;
  vkFlushMappedMemoryRanges(dev, 1, &r);
}

VkCommandBuffer VkCtx::allocCmd() {
  VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
  ai.commandPool = cmdPool;
  ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
  ai.commandBufferCount = 1;
  VkCommandBuffer cb;
  VKCHECK(vkAllocateCommandBuffers(dev, &ai, &cb));
  return cb;
}

void VkCtx::submitAndWait(VkCommandBuffer cb) {
  VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
  si.commandBufferCount = 1;
  si.pCommandBuffers = &cb;
  VKCHECK(vkQueueSubmit(queue, 1, &si, fence));
  if (fenceSpin && vkGetFenceStatus) {
    VkResult fr;
    while ((fr = vkGetFenceStatus(dev, fence)) == VK_NOT_READY) {}
    VKCHECK(fr);
  } else VKCHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX));
  VKCHECK(vkResetFences(dev, 1, &fence));
}

void VkCtx::uploadViaStaging(Buffer& dst, VkDeviceSize dstOff, const void* data, VkDeviceSize size) {
  Buffer st = createBuffer(size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, true);
  memcpy(st.mapped, data, (size_t)size);
  flush(st);
  VkCommandBuffer cb = allocCmd();
  VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
  bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
  vkBeginCommandBuffer(cb, &bi);
  VkBufferCopy c{0, dstOff, size};
  vkCmdCopyBuffer(cb, st.buf, dst.buf, 1, &c);
  vkEndCommandBuffer(cb);
  submitAndWait(cb);
  vkFreeCommandBuffers(dev, cmdPool, 1, &cb);
  destroyBuffer(st);
}

bool VkCtx::texelOk(VkFormat fmt, uint64_t elements) const {
  if (!vkGetPhysicalDeviceFormatProperties) return false;
  VkFormatProperties fp{};
  vkGetPhysicalDeviceFormatProperties(phys, fmt, &fp);
  return (fp.bufferFeatures & VK_FORMAT_FEATURE_UNIFORM_TEXEL_BUFFER_BIT) && elements <= props.limits.maxTexelBufferElements;
}

const Pipeline& VkCtx::getPipeline(const std::string& shader, uint32_t nBindings, const std::vector<uint32_t>& spec,
                                   const std::vector<VkDescriptorType>& types, uint32_t sg) {
  if (!types.empty() && types.size() != nBindings) fatal("%s: %zu binding types for %u bindings", shader.c_str(), types.size(), nBindings);
  std::string key = shader;
  for (uint32_t v : spec) key += "|" + std::to_string(v);
  key += "#";
  for (VkDescriptorType t : types) key += std::to_string((int)t) + ",";
  uint32_t wantSg = sg ? sg : requiredSubgroupSize;
  key += "sg" + std::to_string(wantSg);
  auto it = pipelines_.find(key);
  if (it != pipelines_.end()) {
    if (it->second.nBindings != nBindings) fatal("shader %s used with different binding counts", shader.c_str());
    return it->second;
  }
  Pipeline p;
  p.nBindings = nBindings;
  std::vector<VkDescriptorSetLayoutBinding> b(nBindings);
  for (uint32_t i = 0; i < nBindings; ++i) {
    b[i] = {};
    b[i].binding = i;
    b[i].descriptorType = types.empty() ? VK_DESCRIPTOR_TYPE_STORAGE_BUFFER : types[i];
    b[i].descriptorCount = 1;
    b[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
  }
  VkDescriptorSetLayoutCreateInfo dli{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
  dli.bindingCount = nBindings;
  dli.pBindings = b.data();
  VKCHECK(vkCreateDescriptorSetLayout(dev, &dli, nullptr, &p.dsl));
  VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, 128};
  VkPipelineLayoutCreateInfo pli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
  pli.setLayoutCount = 1;
  pli.pSetLayouts = &p.dsl;
  pli.pushConstantRangeCount = 1;
  pli.pPushConstantRanges = &pcr;
  VKCHECK(vkCreatePipelineLayout(dev, &pli, nullptr, &p.layout));
  std::vector<char> code = readFile(shaderDir + "/" + shader + ".spv");
  VkShaderModuleCreateInfo smi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
  smi.codeSize = code.size();
  smi.pCode = (const uint32_t*)code.data();
  VkShaderModule sm;
  VKCHECK(vkCreateShaderModule(dev, &smi, nullptr, &sm));
  VkComputePipelineCreateInfo cpi{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
  cpi.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
  cpi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
  cpi.stage.module = sm;
  cpi.stage.pName = "main";
  std::vector<VkSpecializationMapEntry> sme(spec.size());
  for (uint32_t i = 0; i < (uint32_t)spec.size(); ++i) sme[i] = {i, i * 4, 4};
  VkSpecializationInfo si{(uint32_t)spec.size(), sme.data(), spec.size() * 4, spec.data()};
  if (!spec.empty()) cpi.stage.pSpecializationInfo = &si;
  VkPipelineShaderStageRequiredSubgroupSizeCreateInfoEXT rss{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO_EXT};
  if (sg) {  // round A: per-pipeline subgroup size (validated by the kernel's reconfig; fatal here if unsupported)
    if (!subgroupSizeOk(sg)) fatal("%s: subgroup size %u unsupported", shader.c_str(), sg);
    rss.requiredSubgroupSize = sg; cpi.stage.pNext = &rss;
  } else if (requiredSubgroupSize) {
    bool ok = feat.subgroupSizeControl && (feat.requiredSubgroupSizeStages & VK_SHADER_STAGE_COMPUTE_BIT) &&
              requiredSubgroupSize >= feat.minSubgroupSize && requiredSubgroupSize <= feat.maxSubgroupSize &&
              (requiredSubgroupSize & (requiredSubgroupSize - 1)) == 0;
    if (ok) { rss.requiredSubgroupSize = requiredSubgroupSize; cpi.stage.pNext = &rss; }
    else {
      fprintf(stderr, "[vk] requiredSubgroupSize %u unsupported (ctrl %d, range %u-%u): using driver default\n", requiredSubgroupSize,
              (int)feat.subgroupSizeControl, feat.minSubgroupSize, feat.maxSubgroupSize);
      requiredSubgroupSize = 0;
    }
  }
  cpi.layout = p.layout;
  if (dispatchBase) cpi.flags |= VK_PIPELINE_CREATE_DISPATCH_BASE_BIT;
  VKCHECK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpi, nullptr, &p.pipe));
  vkDestroyShaderModule(dev, sm, nullptr);
  return pipelines_[key] = p;
}

VkDescriptorSet VkCtx::allocSet(const Pipeline& p) {
  VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
  ai.descriptorPool = descPool;
  ai.descriptorSetCount = 1;
  ai.pSetLayouts = &p.dsl;
  VkDescriptorSet s;
  VKCHECK(vkAllocateDescriptorSets(dev, &ai, &s));
  return s;
}

static std::string driverVersionStr(uint32_t vendor, uint32_t v) {
  char b[64];
  if (vendor == 0x10DE) snprintf(b, sizeof b, "%u.%u.%u.%u", (v >> 22) & 0x3ff, (v >> 14) & 0xff, (v >> 6) & 0xff, v & 0x3f);
  else snprintf(b, sizeof b, "%u.%u.%u", VK_API_VERSION_MAJOR(v), VK_API_VERSION_MINOR(v), VK_API_VERSION_PATCH(v));
  return b;
}

static std::string esc(const std::string& s) {
  std::string o;
  for (char c : s) { if (c == '"' || c == '\\') o += '\\'; if ((unsigned char)c >= 32) o += c; }
  return o;
}

std::string VkCtx::infoJson() const {
  const VkPhysicalDeviceLimits& L = props.limits;
  std::ostringstream o;
  auto B = [](bool x) { return x ? "true" : "false"; };
  o << "{\"device\":\"" << esc(props.deviceName) << "\",\"vendor_id\":" << props.vendorID << ",\"device_id\":" << props.deviceID
    << ",\"device_type\":" << props.deviceType << ",\"api_version\":\"" << VK_API_VERSION_MAJOR(props.apiVersion) << "."
    << VK_API_VERSION_MINOR(props.apiVersion) << "." << VK_API_VERSION_PATCH(props.apiVersion) << "\",\"used_api\":\""
    << VK_API_VERSION_MAJOR(apiVersion) << "." << VK_API_VERSION_MINOR(apiVersion) << "\",\"driver_version\":\""
    << driverVersionStr(props.vendorID, props.driverVersion) << "\",\"driver_name\":\"" << esc(driverName) << "\",\"driver_info\":\""
    << esc(driverInfo) << "\",\"timestamp_period_ns\":" << L.timestampPeriod << ",\"timestamp_valid_bits\":" << timestampValidBits
    << ",\"timestamp_compute_and_graphics\":" << B(L.timestampComputeAndGraphics)
    << ",\"max_compute_shared_memory\":" << L.maxComputeSharedMemorySize << ",\"max_compute_wg_invocations\":"
    << L.maxComputeWorkGroupInvocations << ",\"max_compute_wg_size\":[" << L.maxComputeWorkGroupSize[0] << "," << L.maxComputeWorkGroupSize[1]
    << "," << L.maxComputeWorkGroupSize[2] << "],\"max_compute_wg_count\":[" << L.maxComputeWorkGroupCount[0] << ","
    << L.maxComputeWorkGroupCount[1] << "," << L.maxComputeWorkGroupCount[2] << "],\"max_storage_buffer_range\":" << L.maxStorageBufferRange
    << ",\"min_storage_buffer_offset_alignment\":" << L.minStorageBufferOffsetAlignment << ",\"max_push_constants\":" << L.maxPushConstantsSize
    << ",\"max_per_stage_storage_buffers\":" << L.maxPerStageDescriptorStorageBuffers << ",\"max_texel_buffer_elements\":" << L.maxTexelBufferElements
    << ",\"min_texel_buffer_offset_alignment\":" << L.minTexelBufferOffsetAlignment
    << ",\"uniform_texel_rgba32f\":" << B(texelOk(VK_FORMAT_R32G32B32A32_SFLOAT, 1)) << ",\"uniform_texel_rgba16f\":" << B(texelOk(VK_FORMAT_R16G16B16A16_SFLOAT, 1))
    << ",\"required_subgroup_size_stages\":" << feat.requiredSubgroupSizeStages << ",\"subgroup_size\":" << subgroupSize
    << ",\"subgroup_stages\":" << subgroupStages << ",\"subgroup_ops\":" << subgroupOps << ",\"subgroup_size_control\":" << B(feat.subgroupSizeControl)
    << ",\"min_subgroup_size\":" << feat.minSubgroupSize << ",\"max_subgroup_size\":" << feat.maxSubgroupSize
    << ",\"compute_full_subgroups\":" << B(feat.computeFullSubgroups) << ",\"shader_float16\":" << B(feat.shaderFloat16)
    << ",\"shader_int8\":" << B(feat.shaderInt8) << ",\"shader_int16\":" << B(feat.shaderInt16) << ",\"storage_buffer_16bit\":"
    << B(feat.storageBuffer16) << ",\"storage_buffer_8bit\":" << B(feat.storageBuffer8) << ",\"integer_dot_product\":" << B(feat.intDot)
    << ",\"int_dot_4x8_packed_signed_accelerated\":" << B(feat.intDot4x8PackedSignedAccel)
    << ",\"int_dot_4x8_packed_unsigned_accelerated\":" << B(feat.intDot4x8PackedUnsignedAccel)
    << ",\"int_dot_8bit_signed_accelerated\":" << B(feat.intDot8BitSignedAccel) << ",\"cooperative_matrix_khr\":" << B(feat.coopMatKHR)
    << ",\"cooperative_matrix_nv\":" << B(feat.coopMatNV) << ",\"memory_heaps_mb\":[";
  for (uint32_t i = 0; i < memProps.memoryHeapCount; ++i)
    o << (i ? "," : "") << "{\"mb\":" << (memProps.memoryHeaps[i].size >> 20) << ",\"device_local\":"
      << B(memProps.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) << "}";
  o << "],\"queue_priority\":\"" << queuePriorityGranted << "\",\"queue_priority_note\":\"" << esc(queuePriorityNote) << "\",\"selected_queue_family\":" << qfi << ",\"queue_families\":[";
  for (size_t i = 0; i < queueFamilies.size(); ++i) {
    const auto& family = queueFamilies[i];
    o << (i ? "," : "") << "{\"flags\":" << family.queueFlags << ",\"queues\":" << family.queueCount
      << ",\"timestamp_valid_bits\":" << family.timestampValidBits << "}";
  }
  o << "],\"device_extensions\":[";
  for (size_t i = 0; i < deviceExtensions.size(); ++i)
    o << (i ? "," : "") << "\"" << esc(deviceExtensions[i]) << "\"";
  o << "]}";
  return o.str();
}

void VkCtx::printInfo() const {
  const VkPhysicalDeviceLimits& L = props.limits;
  printf("device            : %s (vendor 0x%04x, device 0x%04x, type %d)\n", props.deviceName, props.vendorID, props.deviceID, props.deviceType);
  printf("vulkan api        : %u.%u.%u (using %u.%u)\n", VK_API_VERSION_MAJOR(props.apiVersion), VK_API_VERSION_MINOR(props.apiVersion),
         VK_API_VERSION_PATCH(props.apiVersion), VK_API_VERSION_MAJOR(apiVersion), VK_API_VERSION_MINOR(apiVersion));
  printf("driver            : %s  [%s] %s\n", driverVersionStr(props.vendorID, props.driverVersion).c_str(), driverName.c_str(), driverInfo.c_str());
  printf("timestamps        : period %.3f ns/tick, validBits %u (queue family %u), computeAndGraphics %u\n", L.timestampPeriod,
         timestampValidBits, qfi, L.timestampComputeAndGraphics);
  printf("compute limits    : shared %u B, wg invocations %u, wg size %u/%u/%u, wg count %u/%u/%u\n", L.maxComputeSharedMemorySize,
         L.maxComputeWorkGroupInvocations, L.maxComputeWorkGroupSize[0], L.maxComputeWorkGroupSize[1], L.maxComputeWorkGroupSize[2],
         L.maxComputeWorkGroupCount[0], L.maxComputeWorkGroupCount[1], L.maxComputeWorkGroupCount[2]);
  printf("buffer limits     : maxStorageBufferRange %u, minStorageBufferOffsetAlignment %llu, maxPushConstants %u, storage bufs/stage %u\n",
         L.maxStorageBufferRange, (unsigned long long)L.minStorageBufferOffsetAlignment, L.maxPushConstantsSize, L.maxPerStageDescriptorStorageBuffers);
  printf("subgroup          : size %u, stages 0x%x, ops 0x%x (basic1 vote2 arith4 ballot8 shuffle16 shufrel32 clustered64 quad128)\n",
         subgroupSize, subgroupStages, subgroupOps);
  printf("subgroup ctrl     : %s min %u max %u fullSubgroups %u\n", feat.subgroupSizeControl ? "yes" : "no", feat.minSubgroupSize,
         feat.maxSubgroupSize, feat.computeFullSubgroups);
  printf("texel buffers     : max %u elements, offset align %llu, rgba32f %d rgba16f %d\n", props.limits.maxTexelBufferElements,
         (unsigned long long)props.limits.minTexelBufferOffsetAlignment, (int)texelOk(VK_FORMAT_R32G32B32A32_SFLOAT, 1),
         (int)texelOk(VK_FORMAT_R16G16B16A16_SFLOAT, 1));
  printf("fp16/int8         : shaderFloat16 %u, shaderInt8 %u, shaderInt16 %u, storageBuffer16BitAccess %u, storageBuffer8BitAccess %u\n",
         feat.shaderFloat16, feat.shaderInt8, feat.shaderInt16, feat.storageBuffer16, feat.storageBuffer8);
  printf("int dot product   : feature %u, 4x8packed signed accel %u, unsigned accel %u, 8bit signed accel %u\n", feat.intDot,
         feat.intDot4x8PackedSignedAccel, feat.intDot4x8PackedUnsignedAccel, feat.intDot8BitSignedAccel);
  printf("cooperative matrix: KHR %u, NV %u\n", feat.coopMatKHR, feat.coopMatNV);
  for (uint32_t i = 0; i < memProps.memoryHeapCount; ++i)
    printf("memory heap %u     : %llu MB%s\n", i, (unsigned long long)(memProps.memoryHeaps[i].size >> 20),
           (memProps.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) ? " device-local" : "");
}

}  // namespace qi
