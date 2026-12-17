#include "vk_loader.h"
#include <cstdio>
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <dlfcn.h>
#endif

PFN_vkGetInstanceProcAddr vkGetInstanceProcAddr = nullptr;
PFN_vkEnumerateInstanceVersion vkEnumerateInstanceVersion_ = nullptr;
PFN_vkCmdDispatchBase vkCmdDispatchBase_ = nullptr;
#define QI_DEF(f) PFN_##f f = nullptr;
QI_VK_GLOBAL_FUNCS(QI_DEF)
QI_VK_INSTANCE_FUNCS(QI_DEF)
QI_VK_DEVICE_FUNCS(QI_DEF)
#undef QI_DEF

namespace qi {

static bool loadLibrary() {
#ifdef _WIN32
  HMODULE lib = LoadLibraryA("vulkan-1.dll");
  if (!lib) { fprintf(stderr, "cannot load vulkan-1.dll\n"); return false; }
  vkGetInstanceProcAddr = (PFN_vkGetInstanceProcAddr)(void*)GetProcAddress(lib, "vkGetInstanceProcAddr");
#else
  void* lib = dlopen("libvulkan.so", RTLD_NOW | RTLD_LOCAL);
  if (!lib) lib = dlopen("libvulkan.so.1", RTLD_NOW | RTLD_LOCAL);
  if (!lib) { fprintf(stderr, "cannot load libvulkan.so: %s\n", dlerror()); return false; }
  vkGetInstanceProcAddr = (PFN_vkGetInstanceProcAddr)dlsym(lib, "vkGetInstanceProcAddr");
#endif
  if (!vkGetInstanceProcAddr) { fprintf(stderr, "vkGetInstanceProcAddr missing\n"); return false; }
#define QI_LOAD(f) f = (PFN_##f)vkGetInstanceProcAddr(nullptr, #f);
  QI_VK_GLOBAL_FUNCS(QI_LOAD)
#undef QI_LOAD
  vkEnumerateInstanceVersion_ = (PFN_vkEnumerateInstanceVersion)vkGetInstanceProcAddr(nullptr, "vkEnumerateInstanceVersion");
  return vkCreateInstance != nullptr;
}

bool vkLoadLibrary() {
  // The dispatch table is shared across contexts. Keep one loader reference
  // for its lifetime instead of acquiring another on each session creation.
  static const bool loaded = loadLibrary();
  return loaded;
}

void vkLoadInstance(VkInstance inst) {
#define QI_LOAD(f) f = (PFN_##f)vkGetInstanceProcAddr(inst, #f);
  QI_VK_INSTANCE_FUNCS(QI_LOAD)
#undef QI_LOAD
  if (!vkGetPhysicalDeviceProperties2)
    vkGetPhysicalDeviceProperties2 = (PFN_vkGetPhysicalDeviceProperties2)vkGetInstanceProcAddr(inst, "vkGetPhysicalDeviceProperties2KHR");
  if (!vkGetPhysicalDeviceQueueFamilyProperties2)
    vkGetPhysicalDeviceQueueFamilyProperties2 = (PFN_vkGetPhysicalDeviceQueueFamilyProperties2)vkGetInstanceProcAddr(inst, "vkGetPhysicalDeviceQueueFamilyProperties2KHR");
  if (!vkGetPhysicalDeviceFeatures2)
    vkGetPhysicalDeviceFeatures2 = (PFN_vkGetPhysicalDeviceFeatures2)vkGetInstanceProcAddr(inst, "vkGetPhysicalDeviceFeatures2KHR");
}

void vkLoadDevice(VkDevice dev) {
#define QI_LOAD(f) f = (PFN_##f)vkGetDeviceProcAddr(dev, #f); \
  if (!f) fprintf(stderr, "warning: missing device func %s\n", #f);
  QI_VK_DEVICE_FUNCS(QI_LOAD)
#undef QI_LOAD
  vkCmdDispatchBase_ = (PFN_vkCmdDispatchBase)vkGetDeviceProcAddr(dev, "vkCmdDispatchBase");
  if (!vkCmdDispatchBase_) vkCmdDispatchBase_ = (PFN_vkCmdDispatchBase)vkGetDeviceProcAddr(dev, "vkCmdDispatchBaseKHR");
}

}  // namespace qi
