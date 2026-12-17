// Minimal dynamic Vulkan loader (no external deps). Uses the NDK's Vulkan headers on every platform.
// Function pointers are global (vk* names) so code reads like normal Vulkan.
#pragma once
#ifndef VK_NO_PROTOTYPES
#define VK_NO_PROTOTYPES
#endif
#include <vulkan/vulkan.h>

#define QI_VK_GLOBAL_FUNCS(X) \
  X(vkCreateInstance) X(vkEnumerateInstanceExtensionProperties) X(vkEnumerateInstanceLayerProperties)

#define QI_VK_INSTANCE_FUNCS(X) \
  X(vkDestroyInstance) X(vkEnumeratePhysicalDevices) X(vkGetPhysicalDeviceProperties) \
  X(vkGetPhysicalDeviceProperties2) X(vkGetPhysicalDeviceFeatures) X(vkGetPhysicalDeviceFeatures2) \
  X(vkGetPhysicalDeviceQueueFamilyProperties) X(vkGetPhysicalDeviceMemoryProperties) \
  X(vkCreateDevice) X(vkGetDeviceProcAddr) X(vkEnumerateDeviceExtensionProperties) X(vkGetPhysicalDeviceFormatProperties) \
  X(vkGetPhysicalDeviceQueueFamilyProperties2)

#define QI_VK_DEVICE_FUNCS(X) \
  X(vkDestroyDevice) X(vkGetDeviceQueue) X(vkCreateBuffer) X(vkDestroyBuffer) \
  X(vkGetBufferMemoryRequirements) X(vkAllocateMemory) X(vkFreeMemory) X(vkBindBufferMemory) \
  X(vkMapMemory) X(vkUnmapMemory) X(vkInvalidateMappedMemoryRanges) X(vkFlushMappedMemoryRanges) \
  X(vkCreateShaderModule) X(vkDestroyShaderModule) X(vkCreateDescriptorSetLayout) \
  X(vkDestroyDescriptorSetLayout) X(vkCreatePipelineLayout) X(vkDestroyPipelineLayout) \
  X(vkCreateComputePipelines) X(vkDestroyPipeline) X(vkCreateDescriptorPool) X(vkDestroyDescriptorPool) \
  X(vkAllocateDescriptorSets) X(vkUpdateDescriptorSets) X(vkCreateCommandPool) X(vkDestroyCommandPool) \
  X(vkAllocateCommandBuffers) X(vkFreeCommandBuffers) X(vkBeginCommandBuffer) X(vkEndCommandBuffer) \
  X(vkCmdBindPipeline) X(vkCmdBindDescriptorSets) X(vkCmdPushConstants) X(vkCmdDispatch) \
  X(vkCmdPipelineBarrier) X(vkCmdCopyBuffer) X(vkCmdFillBuffer) X(vkCmdWriteTimestamp) X(vkCmdResetQueryPool) \
  X(vkCreateQueryPool) X(vkDestroyQueryPool) X(vkGetQueryPoolResults) X(vkCreateFence) X(vkDestroyFence) \
  X(vkWaitForFences) X(vkGetFenceStatus) X(vkResetFences) X(vkQueueSubmit) X(vkQueueWaitIdle) X(vkDeviceWaitIdle) \
  X(vkCreateBufferView) X(vkDestroyBufferView)

#define QI_DECL(f) extern PFN_##f f;
extern PFN_vkGetInstanceProcAddr vkGetInstanceProcAddr;
extern PFN_vkEnumerateInstanceVersion vkEnumerateInstanceVersion_;  // may be null (1.0 loader)
extern PFN_vkCmdDispatchBase vkCmdDispatchBase_;  // round 4 (dispatch splitting): core 1.1 or KHR_device_group; may be null
QI_VK_GLOBAL_FUNCS(QI_DECL)
QI_VK_INSTANCE_FUNCS(QI_DECL)
QI_VK_DEVICE_FUNCS(QI_DECL)
#undef QI_DECL

namespace qi {
bool vkLoadLibrary();             // vulkan-1.dll / libvulkan.so ; loads global funcs
void vkLoadInstance(VkInstance);  // instance-level funcs
void vkLoadDevice(VkDevice);      // device-level funcs (via vkGetDeviceProcAddr)
}
