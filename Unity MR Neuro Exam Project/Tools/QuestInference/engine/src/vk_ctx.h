// Vulkan context: instance/device/queue, buffers, compute pipelines (cached by shader name), one-shot submits.
#pragma once
#include <map>
#include <string>
#include <vector>
#include "vk_loader.h"

namespace qi {

#define VKCHECK(x)                                                                   \
  do {                                                                               \
    VkResult r_ = (x);                                                               \
    if (r_ != VK_SUCCESS) qi::fatal("%s failed: VkResult %d (%s:%d)", #x, (int)r_, __FILE__, __LINE__); \
  } while (0)

[[noreturn]] void fatal(const char* fmt, ...);

struct Buffer {
  VkBuffer buf = VK_NULL_HANDLE;
  VkDeviceMemory mem = VK_NULL_HANDLE;
  VkDeviceSize size = 0;
  void* mapped = nullptr;
  bool coherent = true;
};

struct Pipeline {
  VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
  VkPipelineLayout layout = VK_NULL_HANDLE;
  VkPipeline pipe = VK_NULL_HANDLE;
  uint32_t nBindings = 0;
};

struct Features {  // what the device supports (and what we enabled)
  bool shaderFloat16 = false, shaderInt8 = false, shaderInt16 = false;
  bool storageBuffer16 = false, storageBuffer8 = false;
  bool intDot = false, intDot4x8PackedSignedAccel = false, intDot4x8PackedUnsignedAccel = false, intDot8BitSignedAccel = false;
  bool subgroupSizeControl = false, computeFullSubgroups = false;
  uint32_t minSubgroupSize = 0, maxSubgroupSize = 0, requiredSubgroupSizeStages = 0;
  bool coopMatKHR = false, coopMatNV = false;
};

class VkCtx {
 public:
  VkInstance instance = VK_NULL_HANDLE;
  VkPhysicalDevice phys = VK_NULL_HANDLE;
  VkDevice dev = VK_NULL_HANDLE;
  VkQueue queue = VK_NULL_HANDLE;
  uint32_t qfi = 0;
  VkPhysicalDeviceProperties props{};
  VkPhysicalDeviceMemoryProperties memProps{};
  uint32_t timestampValidBits = 0;
  uint32_t subgroupSize = 0, subgroupStages = 0, subgroupOps = 0;
  uint32_t apiVersion = 0;
  std::string driverName, driverInfo;
  Features feat;
  std::vector<std::string> deviceExtensions;
  std::vector<VkQueueFamilyProperties> queueFamilies;
  VkCommandPool cmdPool = VK_NULL_HANDLE;
  VkDescriptorPool descPool = VK_NULL_HANDLE;
  VkFence fence = VK_NULL_HANDLE;
  std::string shaderDir;
  // Fence wait mode of submitAndWait: false = vkWaitForFences (blocking), true = busy-poll vkGetFenceStatus (no wake-up latency; burns a core while waiting).
  bool fenceSpin = false;
  // Global queue priority (VK_KHR/EXT_global_priority). Set before init(): "high" (default) or "default" (driver default).
  // After init(), queuePriorityGranted is what the device was really created with ("high", "medium", "default") and
  // queuePriorityNote lists the driver's supported priorities.
  std::string queuePriority = "high";
  std::string queuePriorityGranted = "default";
  std::string queuePriorityNote;

  bool init(int deviceIndex);  // -1 = auto (prefer discrete, then integrated)
  void destroy();
  std::string infoJson() const;  // device info as a JSON object string
  void printInfo() const;

  Buffer createBuffer(VkDeviceSize size, VkBufferUsageFlags usage, bool host, bool readback = false);
  void destroyBuffer(Buffer& b);
  void invalidate(const Buffer& b);
  void flush(const Buffer& b);
  void uploadViaStaging(Buffer& dst, VkDeviceSize dstOff, const void* data, VkDeviceSize size);

  VkCommandBuffer allocCmd();
  void submitAndWait(VkCommandBuffer cb);
  // spec: specialization constants, constant_id i = spec[i] (32-bit each). Pipelines are cached by shader + spec.
  // types: per-binding descriptor type (default all STORAGE_BUFFER; round 2 adds UNIFORM_TEXEL_BUFFER bindings).
  const Pipeline& getPipeline(const std::string& shader, uint32_t nBindings, const std::vector<uint32_t>& spec = {},
                              const std::vector<VkDescriptorType>& types = {}, uint32_t sg = 0);
  // Round 2: pin the subgroup (wave) size of every pipeline created afterwards (0 = driver default). Needs
  // subgroupSizeControl and min <= n <= max (Adreno: 64 or 128; Mali 16; NVIDIA 32). Ignored with a warning otherwise.
  uint32_t requiredSubgroupSize = 0;
  // Round A (Adreno): getPipeline(..., sg) pins THIS pipeline's subgroup size (tune dimension "sg"; 0 = the global value above).
  bool subgroupSizeOk(uint32_t sg) const {
    return sg && feat.subgroupSizeControl && (feat.requiredSubgroupSizeStages & VK_SHADER_STAGE_COMPUTE_BIT) &&
           sg >= feat.minSubgroupSize && sg <= feat.maxSubgroupSize && (sg & (sg - 1)) == 0;
  }
  // Round 4: create every pipeline with VK_PIPELINE_CREATE_DISPATCH_BASE_BIT (needed for split dispatches via vkCmdDispatchBase)
  bool dispatchBase = false;
  // uniform texel buffer support for a format with `elements` texels (format feature + maxTexelBufferElements)
  bool texelOk(VkFormat fmt, uint64_t elements) const;
  size_t pipelineCount() const { return pipelines_.size(); }
  VkDescriptorSet allocSet(const Pipeline& p);

 private:
  std::map<std::string, Pipeline> pipelines_;
  uint32_t findMem(uint32_t typeBits, VkMemoryPropertyFlags want, VkMemoryPropertyFlags prefer);
};

std::string exeDir();
std::vector<char> readFile(const std::string& path);
}  // namespace qi
