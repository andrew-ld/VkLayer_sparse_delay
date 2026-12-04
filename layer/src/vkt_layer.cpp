// vkt_layer.cpp -- loader entry points: hooks and dispatch table.
#include <dlfcn.h>
#include <vulkan/vk_layer.h>
#include <vulkan/vulkan.h>

#include <algorithm>
#include <atomic>
#include <cstring>
#include <memory>
#include <vector>

#include "vkt_clock.h"
#include "vkt_device.h"
#include "vkt_instance.h"
#include "vkt_queue.h"
#include "vkt_swapchain.h"
#include "vkt_util.h"

#define VK_LAYER_EXPORT extern "C" __attribute__((visibility("default")))

namespace {

using namespace vktuning;

std::vector<QueueKind> queryQueueFamilyKinds(LayerInstance* li, VkPhysicalDevice phys,
                                             uint32_t* outTimestampBits,
                                             std::vector<bool>* outCanTimestamp) {
    std::vector<QueueKind> kinds;
    if (outTimestampBits) *outTimestampBits = 64;
    if (outCanTimestamp) outCanTimestamp->clear();
    if (!li || !li->nextGIPA || phys == VK_NULL_HANDLE) return kinds;

    auto getProps = reinterpret_cast<PFN_vkGetPhysicalDeviceQueueFamilyProperties>(
        li->nextGIPA(li->instance, "vkGetPhysicalDeviceQueueFamilyProperties"));
    if (!getProps) return kinds;

    uint32_t count = 0;
    getProps(phys, &count, nullptr);
    if (count == 0) return kinds;

    std::vector<VkQueueFamilyProperties> props(count);
    getProps(phys, &count, props.data());
    kinds.resize(count, QueueKind::Unknown);
    if (outCanTimestamp) outCanTimestamp->assign(count, false);

    constexpr VkQueueFlags kSubmitMask = VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT |
                                         VK_QUEUE_TRANSFER_BIT | VK_QUEUE_VIDEO_DECODE_BIT_KHR |
                                         VK_QUEUE_VIDEO_ENCODE_BIT_KHR;
    constexpr VkQueueFlags kGpuBusyMask = VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT;
    uint32_t tsBits = 0;
    for (uint32_t i = 0; i < count; ++i) {
        const VkQueueFlags f = props[i].queueFlags;
        if (f & kSubmitMask)
            kinds[i] = QueueKind::Submit;
        else if (f & VK_QUEUE_SPARSE_BINDING_BIT)
            kinds[i] = QueueKind::SparseOnly;
        if ((f & VK_QUEUE_GRAPHICS_BIT) && props[i].timestampValidBits > tsBits)
            tsBits = props[i].timestampValidBits;
        if (outCanTimestamp && (f & kGpuBusyMask) && props[i].timestampValidBits == 64)
            (*outCanTimestamp)[i] = true;
    }
    if (outTimestampBits && tsBits > 0) *outTimestampBits = tsBits;
    return kinds;
}

QueueKind familyKind(const DeviceState* ds, uint32_t family) {
    if (!ds || family >= ds->queueFamilyKinds.size()) return QueueKind::Unknown;
    return ds->queueFamilyKinds[family];
}

bool queryInstanceHasExt(PFN_vkEnumerateInstanceExtensionProperties fn, const char* extName) {
    std::vector<VkExtensionProperties> avail;
    return fn &&
           vkEnumerate([&](uint32_t* n, VkExtensionProperties* p) { return fn(nullptr, n, p); },
                       &avail) &&
           hasExtProp(avail, extName);
}

bool maybeInjectSurfaceCaps2(PFN_vkGetInstanceProcAddr nextGIPA, const VkInstanceCreateInfo* origCi,
                             VkInstanceCreateInfo* modifiedCi, std::vector<const char*>* instExts) {
    auto nextEnum = reinterpret_cast<PFN_vkEnumerateInstanceExtensionProperties>(
        nextGIPA(nullptr, "vkEnumerateInstanceExtensionProperties"));
    // Downstream layers (e.g. VVL) often omit loader/ICD extensions from their GIPA enumerator;
    // also check the loader's global symbol without linking libvulkan directly.
    auto loaderEnum = reinterpret_cast<PFN_vkEnumerateInstanceExtensionProperties>(
        dlsym(RTLD_DEFAULT, "vkEnumerateInstanceExtensionProperties"));
    const char* ext = VK_KHR_GET_SURFACE_CAPABILITIES_2_EXTENSION_NAME;
    if (!queryInstanceHasExt(nextEnum, ext) &&
        (loaderEnum == nextEnum || !queryInstanceHasExt(loaderEnum, ext)))
        return false;

    instExts->reserve(origCi->enabledExtensionCount + 1);
    for (uint32_t i = 0; i < origCi->enabledExtensionCount; ++i)
        instExts->push_back(origCi->ppEnabledExtensionNames[i]);
    instExts->push_back(ext);
    modifiedCi->enabledExtensionCount = static_cast<uint32_t>(instExts->size());
    modifiedCi->ppEnabledExtensionNames = instExts->data();
    return true;
}

void loadInstanceFns(PFN_vkGetInstanceProcAddr nextGIPA, LayerInstance* owner, bool hasSurface,
                     bool hasSurfaceCaps2) {
    loadInstanceFn(nextGIPA, owner->instance, "vkGetPhysicalDeviceProperties",
                   owner->GetPhysicalDeviceProperties);
    loadInstanceFn(nextGIPA, owner->instance, "vkGetPhysicalDeviceFeatures2",
                   owner->GetPhysicalDeviceFeatures2);
    loadInstanceFn(nextGIPA, owner->instance, "vkEnumerateDeviceExtensionProperties",
                   owner->EnumerateDeviceExtensionProperties);
    loadInstanceFn(nextGIPA, owner->instance, "vkGetPhysicalDeviceSurfacePresentModesKHR",
                   owner->GetPhysicalDeviceSurfacePresentModesKHR);
    loadInstanceFn(nextGIPA, owner->instance, "vkGetPhysicalDeviceSurfaceCapabilities2KHR",
                   owner->GetPhysicalDeviceSurfaceCapabilities2KHR);
    loadInstanceFn(nextGIPA, owner->instance, "vkGetPhysicalDeviceCalibrateableTimeDomainsKHR",
                   owner->GetPhysicalDeviceCalibrateableTimeDomainsKHR);

    owner->pacerSupported = hasSurface && hasSurfaceCaps2 &&
                            owner->GetPhysicalDeviceProperties != nullptr &&
                            owner->GetPhysicalDeviceFeatures2 != nullptr &&
                            owner->EnumerateDeviceExtensionProperties != nullptr &&
                            owner->GetPhysicalDeviceSurfacePresentModesKHR != nullptr &&
                            owner->GetPhysicalDeviceSurfaceCapabilities2KHR != nullptr &&
                            owner->GetPhysicalDeviceCalibrateableTimeDomainsKHR != nullptr;
}

struct DevicePacerCreatePatch {
    VkDeviceCreateInfo modifiedCi{};
    std::vector<const char*> devExts;
    VkPhysicalDevicePresentId2FeaturesKHR injectId2{};
    VkPhysicalDevicePresentWait2FeaturesKHR injectWait2{};
    VkPhysicalDevicePresentTimingFeaturesEXT injectTiming{};
    VkPhysicalDeviceTimelineSemaphoreFeatures injectTimeline{};
    bool eligible = false;
    bool timelineSemEnabled = false;
    bool modified = false;

    void ensureExt(const char* extName) {
        if (!hasExtName(devExts.data(), static_cast<uint32_t>(devExts.size()), extName)) {
            devExts.push_back(extName);
            modified = true;
        }
    }

    template <typename FeatT> void prependFeature(FeatT& feat) {
        feat.pNext = const_cast<void*>(modifiedCi.pNext);
        modifiedCi.pNext = &feat;
        modified = true;
    }

    const VkDeviceCreateInfo* prepare(LayerInstance* li, VkPhysicalDevice phys,
                                      const VkDeviceCreateInfo* origCi, const Config& devCfg,
                                      bool hasSwapchainExt) {
        modifiedCi = *origCi;
        injectId2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENT_ID_2_FEATURES_KHR;
        injectWait2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENT_WAIT_2_FEATURES_KHR;
        injectTiming.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENT_TIMING_FEATURES_EXT;
        injectTimeline.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES;

        if (!devCfg.paceEnabled || !hasSwapchainExt || !pacerPhysSupported(li, phys)) return origCi;

        const auto* appId2Feat = findPNext<VkPhysicalDevicePresentId2FeaturesKHR>(
            origCi->pNext, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENT_ID_2_FEATURES_KHR);
        const auto* appWait2Feat = findPNext<VkPhysicalDevicePresentWait2FeaturesKHR>(
            origCi->pNext, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENT_WAIT_2_FEATURES_KHR);
        const auto* appTimingFeat = findPNext<VkPhysicalDevicePresentTimingFeaturesEXT>(
            origCi->pNext, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENT_TIMING_FEATURES_EXT);
        const auto* appVk12Feat = findPNext<VkPhysicalDeviceVulkan12Features>(
            origCi->pNext, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES);
        const auto* appTlFeat = findPNext<VkPhysicalDeviceTimelineSemaphoreFeatures>(
            origCi->pNext, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES);

        const bool appBlocked =
            (appId2Feat && appId2Feat->presentId2 != VK_TRUE) ||
            (appWait2Feat && appWait2Feat->presentWait2 != VK_TRUE) ||
            (appTimingFeat && (appTimingFeat->presentTiming != VK_TRUE ||
                               appTimingFeat->presentAtAbsoluteTime != VK_TRUE));
        if (appBlocked) return origCi;

        devExts.reserve(origCi->enabledExtensionCount + 4);
        for (uint32_t i = 0; i < origCi->enabledExtensionCount; ++i)
            devExts.push_back(origCi->ppEnabledExtensionNames[i]);

        ensureExt(VK_KHR_CALIBRATED_TIMESTAMPS_EXTENSION_NAME);
        if (!appId2Feat) {
            ensureExt(VK_KHR_PRESENT_ID_2_EXTENSION_NAME);
            injectId2.presentId2 = VK_TRUE;
            prependFeature(injectId2);
        }
        if (!appWait2Feat) {
            ensureExt(VK_KHR_PRESENT_WAIT_2_EXTENSION_NAME);
            injectWait2.presentWait2 = VK_TRUE;
            prependFeature(injectWait2);
        }
        if (!appTimingFeat) {
            ensureExt(VK_EXT_PRESENT_TIMING_EXTENSION_NAME);
            injectTiming.presentTiming = VK_TRUE;
            injectTiming.presentAtAbsoluteTime = VK_TRUE;
            prependFeature(injectTiming);
        }

        if (appVk12Feat) {
            timelineSemEnabled = (appVk12Feat->timelineSemaphore == VK_TRUE);
        } else if (appTlFeat) {
            timelineSemEnabled = (appTlFeat->timelineSemaphore == VK_TRUE);
        } else if (li->GetPhysicalDeviceFeatures2) {
            VkPhysicalDeviceTimelineSemaphoreFeatures qTl{};
            qTl.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES;
            VkPhysicalDeviceFeatures2 qf2{};
            qf2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
            qf2.pNext = &qTl;
            li->GetPhysicalDeviceFeatures2(phys, &qf2);
            if (qTl.timelineSemaphore == VK_TRUE) {
                injectTimeline.timelineSemaphore = VK_TRUE;
                prependFeature(injectTimeline);
                timelineSemEnabled = true;
            }
        }

        eligible = true;
        if (!modified) return origCi;
        modifiedCi.enabledExtensionCount = static_cast<uint32_t>(devExts.size());
        modifiedCi.ppEnabledExtensionNames = devExts.data();
        return &modifiedCi;
    }
};

DriverFns loadDriverFns(PFN_vkGetDeviceProcAddr nextGDPA, VkDevice device) {
    DriverFns fns{};
    loadDeviceFn(nextGDPA, device, "vkAllocateMemory", fns.AllocateMemory);
    loadDeviceFn(nextGDPA, device, "vkFreeMemory", fns.FreeMemory);
    loadDeviceFn(nextGDPA, device, "vkMapMemory", fns.MapMemory);
    loadDeviceFn(nextGDPA, device, "vkUnmapMemory", fns.UnmapMemory);
    loadDeviceFn(nextGDPA, device, "vkMapMemory2", fns.MapMemory2);
    loadDeviceFn(nextGDPA, device, "vkUnmapMemory2", fns.UnmapMemory2);
    loadDeviceFn(nextGDPA, device, "vkMapMemory2KHR", fns.MapMemory2KHR);
    loadDeviceFn(nextGDPA, device, "vkUnmapMemory2KHR", fns.UnmapMemory2KHR);
    loadDeviceFn(nextGDPA, device, "vkSetDeviceMemoryPriorityEXT", fns.SetDeviceMemoryPriorityEXT);
    loadDeviceFn(nextGDPA, device, "vkCreateImage", fns.CreateImage);
    loadDeviceFn(nextGDPA, device, "vkDestroyImage", fns.DestroyImage);
    loadDeviceFn(nextGDPA, device, "vkCreateBuffer", fns.CreateBuffer);
    loadDeviceFn(nextGDPA, device, "vkDestroyBuffer", fns.DestroyBuffer);
    loadDeviceFn(nextGDPA, device, "vkGetBufferMemoryRequirements",
                 fns.GetBufferMemoryRequirements);
    loadDeviceFn(nextGDPA, device, "vkGetImageMemoryRequirements", fns.GetImageMemoryRequirements);
    loadDeviceFn(nextGDPA, device, "vkGetImageSparseMemoryRequirements",
                 fns.GetImageSparseMemoryRequirements);
    loadDeviceFn(nextGDPA, device, "vkQueueBindSparse", fns.QueueBindSparse);
    loadDeviceFn(nextGDPA, device, "vkQueueSubmit", fns.QueueSubmit);
    loadDeviceFn(nextGDPA, device, "vkQueueSubmit2", fns.QueueSubmit2);
    loadDeviceFn(nextGDPA, device, "vkQueueSubmit2KHR", fns.QueueSubmit2KHR);
    loadDeviceFn(nextGDPA, device, "vkQueuePresentKHR", fns.QueuePresentKHR);
    loadDeviceFn(nextGDPA, device, "vkCreateSwapchainKHR", fns.CreateSwapchainKHR);
    loadDeviceFn(nextGDPA, device, "vkDestroySwapchainKHR", fns.DestroySwapchainKHR);
    loadDeviceFn(nextGDPA, device, "vkWaitForPresent2KHR", fns.WaitForPresent2KHR);
    loadDeviceFn(nextGDPA, device, "vkSetSwapchainPresentTimingQueueSizeEXT",
                 fns.SetSwapchainPresentTimingQueueSizeEXT);
    loadDeviceFn(nextGDPA, device, "vkGetSwapchainTimingPropertiesEXT",
                 fns.GetSwapchainTimingPropertiesEXT);
    loadDeviceFn(nextGDPA, device, "vkGetSwapchainTimeDomainPropertiesEXT",
                 fns.GetSwapchainTimeDomainPropertiesEXT);
    loadDeviceFn(nextGDPA, device, "vkGetPastPresentationTimingEXT",
                 fns.GetPastPresentationTimingEXT);
    loadDeviceFn(nextGDPA, device, "vkGetCalibratedTimestampsKHR", fns.GetCalibratedTimestampsKHR);
    loadDeviceFn(nextGDPA, device, "vkAntiLagUpdateAMD", fns.AntiLagUpdateAMD);
    loadDeviceFn(nextGDPA, device, "vkCreateFence", fns.CreateFence);
    loadDeviceFn(nextGDPA, device, "vkDestroyFence", fns.DestroyFence);
    loadDeviceFn(nextGDPA, device, "vkGetFenceStatus", fns.GetFenceStatus);
    loadDeviceFn(nextGDPA, device, "vkResetFences", fns.ResetFences);
    loadDeviceFn(nextGDPA, device, "vkWaitForFences", fns.WaitForFences);
    loadDeviceFn(nextGDPA, device, "vkCreateCommandPool", fns.CreateCommandPool);
    loadDeviceFn(nextGDPA, device, "vkDestroyCommandPool", fns.DestroyCommandPool);
    loadDeviceFn(nextGDPA, device, "vkAllocateCommandBuffers", fns.AllocateCommandBuffers);
    loadDeviceFn(nextGDPA, device, "vkBeginCommandBuffer", fns.BeginCommandBuffer);
    loadDeviceFn(nextGDPA, device, "vkEndCommandBuffer", fns.EndCommandBuffer);
    loadDeviceFn(nextGDPA, device, "vkCmdResetQueryPool", fns.CmdResetQueryPool);
    loadDeviceFn(nextGDPA, device, "vkCmdWriteTimestamp", fns.CmdWriteTimestamp);
    loadDeviceFn(nextGDPA, device, "vkCreateQueryPool", fns.CreateQueryPool);
    loadDeviceFn(nextGDPA, device, "vkDestroyQueryPool", fns.DestroyQueryPool);
    loadDeviceFn(nextGDPA, device, "vkGetQueryPoolResults", fns.GetQueryPoolResults);
    loadDeviceFn(nextGDPA, device, "vkCreateSemaphore", fns.CreateSemaphore);
    loadDeviceFn(nextGDPA, device, "vkDestroySemaphore", fns.DestroySemaphore);
    loadDeviceFn(nextGDPA, device, "vkGetSemaphoreCounterValue", fns.GetSemaphoreCounterValue);
    loadDeviceFn(nextGDPA, device, "vkDeviceWaitIdle", fns.DeviceWaitIdle);
    loadDeviceFn(nextGDPA, device, "vkQueueWaitIdle", fns.QueueWaitIdle);
    loadDeviceFn(nextGDPA, device, "vkDestroyDevice", fns.DestroyDevice);
    loadDeviceFn(nextGDPA, device, "vkGetDeviceQueue", fns.GetDeviceQueue);
    loadDeviceFn(nextGDPA, device, "vkGetDeviceQueue2", fns.GetDeviceQueue2);
    return fns;
}

bool hasPacerAndTsDriverFns(const DriverFns& fns) {
    return fns.CreateSwapchainKHR && fns.DestroySwapchainKHR && fns.QueuePresentKHR &&
           fns.WaitForPresent2KHR && fns.SetSwapchainPresentTimingQueueSizeEXT &&
           fns.GetSwapchainTimingPropertiesEXT && fns.GetSwapchainTimeDomainPropertiesEXT &&
           fns.GetPastPresentationTimingEXT && fns.GetCalibratedTimestampsKHR &&
           fns.CreateCommandPool && fns.DestroyCommandPool && fns.AllocateCommandBuffers &&
           fns.BeginCommandBuffer && fns.EndCommandBuffer && fns.CmdResetQueryPool &&
           fns.CmdWriteTimestamp && fns.CreateQueryPool && fns.DestroyQueryPool &&
           fns.GetQueryPoolResults && fns.CreateSemaphore && fns.DestroySemaphore &&
           fns.GetSemaphoreCounterValue;
}

void registerCreatedQueues(const VkDeviceCreateInfo* ci, VkDevice device, DeviceState* ds,
                           const DriverFns& fns) {
    if (!ci->pQueueCreateInfos) return;
    // Protected queues must be retrieved via vkGetDeviceQueue2 (VUID-01841).
    for (uint32_t f = 0; f < ci->queueCreateInfoCount; ++f) {
        const VkDeviceQueueCreateInfo& qci = ci->pQueueCreateInfos[f];
        const QueueKind kind = familyKind(ds, qci.queueFamilyIndex);
        for (uint32_t i = 0; i < qci.queueCount; ++i) {
            VkQueue q = VK_NULL_HANDLE;
            if (qci.flags != 0) {
                if (!fns.GetDeviceQueue2) continue;
                VkDeviceQueueInfo2 qi2{};
                qi2.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_INFO_2;
                qi2.flags = qci.flags;
                qi2.queueFamilyIndex = qci.queueFamilyIndex;
                qi2.queueIndex = i;
                fns.GetDeviceQueue2(device, &qi2, &q);
            } else if (fns.GetDeviceQueue) {
                fns.GetDeviceQueue(device, qci.queueFamilyIndex, i, &q);
            }
            if (q != VK_NULL_HANDLE) registerQueue(q, ds, qci.queueFamilyIndex, kind);
        }
    }
}

// hooks

VKAPI_ATTR VkResult VKAPI_CALL hCreateInstance(const VkInstanceCreateInfo* pCreateInfo,
                                               const VkAllocationCallbacks* pAllocator,
                                               VkInstance* pInstance) {
    if (!pCreateInfo || !pInstance) return VK_ERROR_INITIALIZATION_FAILED;
    auto* chain =
        findLayerLinkInfo<VkLayerInstanceCreateInfo, VK_STRUCTURE_TYPE_LOADER_INSTANCE_CREATE_INFO>(
            pCreateInfo->pNext);
    if (!chain || !chain->u.pLayerInfo) return VK_ERROR_INITIALIZATION_FAILED;

    PFN_vkGetInstanceProcAddr nextGIPA = chain->u.pLayerInfo->pfnNextGetInstanceProcAddr;
    PFN_GetPhysicalDeviceProcAddr nextPDPA = chain->u.pLayerInfo->pfnNextGetPhysicalDeviceProcAddr;
    if (!nextGIPA) return VK_ERROR_INITIALIZATION_FAILED;

    // Advance in place so downstream layers and all application pNext structs stay intact.
    chain->u.pLayerInfo = chain->u.pLayerInfo->pNext;

    auto nextCreate = reinterpret_cast<PFN_vkCreateInstance>(nextGIPA(nullptr, "vkCreateInstance"));
    if (!nextCreate) return VK_ERROR_INITIALIZATION_FAILED;

    const Config instCfg = Config::fromEnv();
    const bool hasSurface =
        hasExtName(pCreateInfo->ppEnabledExtensionNames, pCreateInfo->enabledExtensionCount,
                   VK_KHR_SURFACE_EXTENSION_NAME);
    bool hasSurfaceCaps2 =
        hasExtName(pCreateInfo->ppEnabledExtensionNames, pCreateInfo->enabledExtensionCount,
                   VK_KHR_GET_SURFACE_CAPABILITIES_2_EXTENSION_NAME);

    VkInstanceCreateInfo modifiedCi = *pCreateInfo;
    std::vector<const char*> instExts;
    const VkInstanceCreateInfo* createCi = pCreateInfo;
    if (instCfg.paceEnabled && hasSurface && !hasSurfaceCaps2 &&
        maybeInjectSurfaceCaps2(nextGIPA, pCreateInfo, &modifiedCi, &instExts)) {
        hasSurfaceCaps2 = true;
        createCi = &modifiedCi;
    }

    const VkResult r = nextCreate(createCi, pAllocator, pInstance);
    if (r != VK_SUCCESS) return r;

    auto owner = std::make_unique<LayerInstance>();
    owner->instance = *pInstance;
    owner->nextGIPA = nextGIPA;
    owner->nextPDPA = nextPDPA;
    owner->cfg = instCfg;
    loadInstanceFns(nextGIPA, owner.get(), hasSurface, hasSurfaceCaps2);
    linkInstance(std::move(owner));
    return r;
}

VKAPI_ATTR VkResult VKAPI_CALL hGetPhysicalDeviceSurfacePresentModesKHR(
    VkPhysicalDevice physicalDevice, VkSurfaceKHR surface, uint32_t* pPresentModeCount,
    VkPresentModeKHR* pPresentModes) {
    LayerInstance* li = instanceOfPhysicalDevice(physicalDevice);
    if (!li || !li->GetPhysicalDeviceSurfacePresentModesKHR) return VK_ERROR_INITIALIZATION_FAILED;

    if (!pacerSurfaceSupported(li, physicalDevice, surface))
        return li->GetPhysicalDeviceSurfacePresentModesKHR(physicalDevice, surface,
                                                           pPresentModeCount, pPresentModes);

    uint32_t drvCount = 0;
    const VkResult vr =
        li->GetPhysicalDeviceSurfacePresentModesKHR(physicalDevice, surface, &drvCount, nullptr);
    if (vr < 0) return vr;
    if (!pPresentModeCount) return VK_SUCCESS;
    if (!pPresentModes) {
        *pPresentModeCount = 1;
        return VK_SUCCESS;
    }
    if (*pPresentModeCount == 0) return VK_INCOMPLETE;
    *pPresentModeCount = 1;
    pPresentModes[0] = VK_PRESENT_MODE_FIFO_KHR;
    return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL hGetPhysicalDeviceSurfaceCapabilities2KHR(
    VkPhysicalDevice physicalDevice, const VkPhysicalDeviceSurfaceInfo2KHR* pSurfaceInfo,
    VkSurfaceCapabilities2KHR* pSurfaceCapabilities) {
    LayerInstance* li = instanceOfPhysicalDevice(physicalDevice);
    if (!li || !li->GetPhysicalDeviceSurfaceCapabilities2KHR) return VK_ERROR_INITIALIZATION_FAILED;

    const VkResult vr = li->GetPhysicalDeviceSurfaceCapabilities2KHR(physicalDevice, pSurfaceInfo,
                                                                     pSurfaceCapabilities);
    if (vr >= 0 && pSurfaceInfo && pSurfaceCapabilities && li->cfg.paceEnabled) {
        for (auto* p = static_cast<VkBaseOutStructure*>(pSurfaceCapabilities->pNext); p;
             p = p->pNext) {
            if (p->sType != VK_STRUCTURE_TYPE_SURFACE_PRESENT_MODE_COMPATIBILITY_KHR) continue;
            if (!pacerSurfaceSupported(li, physicalDevice, pSurfaceInfo->surface)) break;
            auto* compat = reinterpret_cast<VkSurfacePresentModeCompatibilityKHR*>(p);
            if (!compat->pPresentModes) {
                compat->presentModeCount = 1;
            } else if (compat->presentModeCount >= 1) {
                compat->presentModeCount = 1;
                compat->pPresentModes[0] = VK_PRESENT_MODE_FIFO_KHR;
            }
        }
    }
    return vr;
}

VKAPI_ATTR void VKAPI_CALL hDestroyInstance(VkInstance instance,
                                            const VkAllocationCallbacks* pAllocator) {
    std::unique_ptr<LayerInstance> owner = unlinkInstance(instance);
    if (!owner) return;
    PFN_vkGetInstanceProcAddr gipa = owner->nextGIPA;
    auto destroy = reinterpret_cast<PFN_vkDestroyInstance>(gipa(instance, "vkDestroyInstance"));
    // Clean up queue slots for any devices the application left undestroyed.
    for (const DevicePtr& d : owner->devices)
        releaseQueues(d.get());
    owner.reset();
    if (destroy) destroy(instance, pAllocator);
}

VKAPI_ATTR VkResult VKAPI_CALL hCreateDevice(VkPhysicalDevice physicalDevice,
                                             const VkDeviceCreateInfo* pCreateInfo,
                                             const VkAllocationCallbacks* pAllocator,
                                             VkDevice* pDevice) {
    if (!pCreateInfo || !pDevice) return VK_ERROR_INITIALIZATION_FAILED;
    auto* chain =
        findLayerLinkInfo<VkLayerDeviceCreateInfo, VK_STRUCTURE_TYPE_LOADER_DEVICE_CREATE_INFO>(
            pCreateInfo->pNext);
    if (!chain || !chain->u.pLayerInfo) return VK_ERROR_INITIALIZATION_FAILED;

    LayerInstance* li = instanceOfPhysicalDevice(physicalDevice);
    if (!li) return VK_ERROR_INITIALIZATION_FAILED;

    PFN_vkGetInstanceProcAddr nextGIPA = chain->u.pLayerInfo->pfnNextGetInstanceProcAddr;
    PFN_vkGetDeviceProcAddr nextGDPA = chain->u.pLayerInfo->pfnNextGetDeviceProcAddr;
    if (!nextGIPA || !nextGDPA) return VK_ERROR_INITIALIZATION_FAILED;

    chain->u.pLayerInfo = chain->u.pLayerInfo->pNext;

    auto nextCreate =
        reinterpret_cast<PFN_vkCreateDevice>(nextGIPA(li->instance, "vkCreateDevice"));
    if (!nextCreate) return VK_ERROR_INITIALIZATION_FAILED;

    const Config devCfg = Config::fromEnv();
    PacerDeviceCaps pacerCaps{};
    if (li->GetPhysicalDeviceProperties) {
        VkPhysicalDeviceProperties props{};
        li->GetPhysicalDeviceProperties(physicalDevice, &props);
        if (props.limits.timestampPeriod > 0.0f)
            pacerCaps.timestampPeriod = props.limits.timestampPeriod;
    }

    const bool hasSwapchainExt =
        hasExtName(pCreateInfo->ppEnabledExtensionNames, pCreateInfo->enabledExtensionCount,
                   VK_KHR_SWAPCHAIN_EXTENSION_NAME);
    DevicePacerCreatePatch pacerPatch;
    const VkDeviceCreateInfo* createCi =
        pacerPatch.prepare(li, physicalDevice, pCreateInfo, devCfg, hasSwapchainExt);

    const VkResult r = nextCreate(physicalDevice, createCi, pAllocator, pDevice);
    if (r != VK_SUCCESS) return r;

    const DriverFns fns = loadDriverFns(nextGDPA, *pDevice);
    DevicePtr ds = deviceCreate(li->instance, physicalDevice, *pDevice, pCreateInfo, &fns);
    ds->nextGDPA = nextGDPA;
    ds->queueFamilyKinds = queryQueueFamilyKinds(li, physicalDevice, &pacerCaps.timestampBits,
                                                 &ds->queueFamilyCanTimestamp);
    const bool hasTsQueue =
        std::any_of(ds->queueFamilyCanTimestamp.begin(), ds->queueFamilyCanTimestamp.end(),
                    [](bool ok) { return ok; });
    if (devCfg.paceEnabled) {
        if (devCfg.paceCapIgnored)
            logMsg(ds->cfg,
                   "frame pacer: fixed FPS caps are unsupported; using dynamic auto pacing");
        if (pacerPatch.eligible && pacerPatch.timelineSemEnabled && hasPacerAndTsDriverFns(fns) &&
            hasTsQueue && pacerCaps.timestampBits == 64) {
            pacerCaps.supported = true;
            ds->pacer.gpuTracker.setEnabled(true);
            logMsg(ds->cfg, "frame pacer active (dynamic auto VRR, 64-bit HW GPU timestamps)");
        } else {
            ds->cfg.paceEnabled = false;
            pacerCaps.supported = false;
            if (hasSwapchainExt) {
                logMsg(devCfg, "frame pacer skipped: hardware or driver lacks required Vulkan 1.4 "
                               "presentation / 64-bit timestamp features");
            }
        }
    }
    ds->pacer.caps = pacerCaps;
    DeviceState* raw = ds.get();
    addDevice(li, std::move(ds));
    registerCreatedQueues(pCreateInfo, *pDevice, raw, fns);
    return r;
}

VKAPI_ATTR void VKAPI_CALL hDestroyDevice(VkDevice device,
                                          const VkAllocationCallbacks* pAllocator) {
    DevicePtr owned = takeDevice(device);
    if (!owned) return;
    PFN_vkDestroyDevice destroy = owned->drv.DestroyDevice;
    releaseQueues(owned.get());
    owned.reset(); // layer objects go before the device does
    if (destroy) destroy(device, pAllocator);
}

VKAPI_ATTR void VKAPI_CALL hGetDeviceQueue(VkDevice device, uint32_t queueFamilyIndex,
                                           uint32_t queueIndex, VkQueue* pQueue) {
    DeviceState* ds = findDevice(device);
    if (!ds || !ds->drv.GetDeviceQueue || !pQueue) return;
    ds->drv.GetDeviceQueue(device, queueFamilyIndex, queueIndex, pQueue);
    if (*pQueue != VK_NULL_HANDLE)
        registerQueue(*pQueue, ds, queueFamilyIndex, familyKind(ds, queueFamilyIndex));
}

VKAPI_ATTR void VKAPI_CALL hGetDeviceQueue2(VkDevice device, const VkDeviceQueueInfo2* pQueueInfo,
                                            VkQueue* pQueue) {
    DeviceState* ds = findDevice(device);
    if (!ds || !ds->drv.GetDeviceQueue2 || !pQueueInfo || !pQueue) return;
    ds->drv.GetDeviceQueue2(device, pQueueInfo, pQueue);
    if (*pQueue != VK_NULL_HANDLE)
        registerQueue(*pQueue, ds, pQueueInfo->queueFamilyIndex,
                      familyKind(ds, pQueueInfo->queueFamilyIndex));
}

VKAPI_ATTR VkResult VKAPI_CALL hAllocateMemory(VkDevice device,
                                               const VkMemoryAllocateInfo* pAllocateInfo,
                                               const VkAllocationCallbacks* pAllocator,
                                               VkDeviceMemory* pMemory) {
    DeviceState* ds = findDevice(device);
    if (!ds) return VK_ERROR_INITIALIZATION_FAILED;
    return dAllocateMemory(ds, pAllocateInfo, pAllocator, pMemory);
}

VKAPI_ATTR void VKAPI_CALL hFreeMemory(VkDevice device, VkDeviceMemory memory,
                                       const VkAllocationCallbacks* pAllocator) {
    DeviceState* ds = findDevice(device);
    if (!ds) return;
    dFreeMemory(ds, memory, pAllocator);
}

VKAPI_ATTR VkResult VKAPI_CALL hMapMemory(VkDevice device, VkDeviceMemory memory,
                                          VkDeviceSize offset, VkDeviceSize size,
                                          VkMemoryMapFlags flags, void** ppData) {
    DeviceState* ds = findDevice(device);
    if (!ds || !ds->drv.MapMemory) return VK_ERROR_INITIALIZATION_FAILED;
    return dMapMemory(ds, memory, offset, size, flags, ppData);
}

VKAPI_ATTR void VKAPI_CALL hUnmapMemory(VkDevice device, VkDeviceMemory memory) {
    DeviceState* ds = findDevice(device);
    if (!ds || !ds->drv.UnmapMemory) return;
    dUnmapMemory(ds, memory);
}

VKAPI_ATTR VkResult VKAPI_CALL hMapMemory2(VkDevice device, const VkMemoryMapInfo* pMemoryMapInfo,
                                           void** ppData) {
    DeviceState* ds = findDevice(device);
    if (!ds) return VK_ERROR_INITIALIZATION_FAILED;
    return dMapMemory2(ds, pMemoryMapInfo, ppData, false);
}

VKAPI_ATTR VkResult VKAPI_CALL hUnmapMemory2(VkDevice device,
                                             const VkMemoryUnmapInfo* pMemoryUnmapInfo) {
    DeviceState* ds = findDevice(device);
    if (!ds) return VK_ERROR_INITIALIZATION_FAILED;
    return dUnmapMemory2(ds, pMemoryUnmapInfo, false);
}

VKAPI_ATTR VkResult VKAPI_CALL hMapMemory2KHR(VkDevice device,
                                              const VkMemoryMapInfoKHR* pMemoryMapInfo,
                                              void** ppData) {
    DeviceState* ds = findDevice(device);
    if (!ds) return VK_ERROR_INITIALIZATION_FAILED;
    return dMapMemory2(ds, pMemoryMapInfo, ppData, true);
}

VKAPI_ATTR VkResult VKAPI_CALL hUnmapMemory2KHR(VkDevice device,
                                                const VkMemoryUnmapInfoKHR* pMemoryUnmapInfo) {
    DeviceState* ds = findDevice(device);
    if (!ds) return VK_ERROR_INITIALIZATION_FAILED;
    return dUnmapMemory2(ds, pMemoryUnmapInfo, true);
}

VKAPI_ATTR void VKAPI_CALL hSetDeviceMemoryPriorityEXT(VkDevice device, VkDeviceMemory memory,
                                                       float priority) {
    DeviceState* ds = findDevice(device);
    if (!ds) return;
    dSetDeviceMemoryPriorityEXT(ds, memory, priority);
}

VKAPI_ATTR VkResult VKAPI_CALL hCreateImage(VkDevice device, const VkImageCreateInfo* pCreateInfo,
                                            const VkAllocationCallbacks* pAllocator,
                                            VkImage* pImage) {
    DeviceState* ds = findDevice(device);
    if (!ds) return VK_ERROR_INITIALIZATION_FAILED;
    return dCreateImage(ds, pCreateInfo, pAllocator, pImage);
}

VKAPI_ATTR void VKAPI_CALL hDestroyImage(VkDevice device, VkImage image,
                                         const VkAllocationCallbacks* pAllocator) {
    DeviceState* ds = findDevice(device);
    if (!ds) return;
    dDestroyImage(ds, image, pAllocator);
}

VKAPI_ATTR VkResult VKAPI_CALL hCreateBuffer(VkDevice device, const VkBufferCreateInfo* pCreateInfo,
                                             const VkAllocationCallbacks* pAllocator,
                                             VkBuffer* pBuffer) {
    DeviceState* ds = findDevice(device);
    if (!ds) return VK_ERROR_INITIALIZATION_FAILED;
    return dCreateBuffer(ds, pCreateInfo, pAllocator, pBuffer);
}

VKAPI_ATTR void VKAPI_CALL hDestroyBuffer(VkDevice device, VkBuffer buffer,
                                          const VkAllocationCallbacks* pAllocator) {
    DeviceState* ds = findDevice(device);
    if (!ds) return;
    dDestroyBuffer(ds, buffer, pAllocator);
}

VKAPI_ATTR VkResult VKAPI_CALL hQueueBindSparse(VkQueue queue, uint32_t bindInfoCount,
                                                const VkBindSparseInfo* pBindInfo, VkFence fence) {
    QueueInfo qi;
    if (!findQueue(queue, &qi)) return VK_ERROR_INITIALIZATION_FAILED;
    return dQueueBindSparse(qi.ds, queue, qi.clockSlot, bindInfoCount, pBindInfo, fence);
}

VKAPI_ATTR VkResult VKAPI_CALL hQueueSubmit(VkQueue queue, uint32_t submitCount,
                                            const VkSubmitInfo* pSubmits, VkFence fence) {
    QueueInfo qi;
    if (!findQueue(queue, &qi)) return VK_ERROR_INITIALIZATION_FAILED;
    if (!qi.ds->drv.QueueSubmit) return VK_ERROR_FEATURE_NOT_PRESENT;
    const uint64_t submitIdx = beginSubmitted(qi, false);
    const VkResult r =
        qi.ds->pacer.gpuTracker.submitV1(qi.ds, queue, qi.family, submitCount, pSubmits, fence);
    endSubmitted(qi, submitIdx, r == VK_SUCCESS, false);
    return r;
}

VKAPI_ATTR VkResult VKAPI_CALL submit2Common(VkQueue queue, uint32_t submitCount,
                                             const VkSubmitInfo2* pSubmits, VkFence fence,
                                             bool preferKHR) {
    QueueInfo qi;
    if (!findQueue(queue, &qi)) return VK_ERROR_INITIALIZATION_FAILED;
    PFN_vkQueueSubmit2 fn =
        pickCoreOrExt(qi.ds->drv.QueueSubmit2, qi.ds->drv.QueueSubmit2KHR, preferKHR);
    if (!fn) return VK_ERROR_FEATURE_NOT_PRESENT;
    const uint64_t submitIdx = beginSubmitted(qi, false);
    const VkResult r =
        qi.ds->pacer.gpuTracker.submitV2(qi.ds, queue, qi.family, submitCount, pSubmits, fence, fn);
    endSubmitted(qi, submitIdx, r == VK_SUCCESS, false);
    return r;
}

VKAPI_ATTR VkResult VKAPI_CALL hQueueSubmit2(VkQueue queue, uint32_t submitCount,
                                             const VkSubmitInfo2* pSubmits, VkFence fence) {
    return submit2Common(queue, submitCount, pSubmits, fence, false);
}

VKAPI_ATTR VkResult VKAPI_CALL hQueueSubmit2KHR(VkQueue queue, uint32_t submitCount,
                                                const VkSubmitInfo2* pSubmits, VkFence fence) {
    return submit2Common(queue, submitCount, pSubmits, fence, true);
}

VKAPI_ATTR VkResult VKAPI_CALL hDeviceWaitIdle(VkDevice device) {
    DeviceState* ds = findDevice(device);
    if (!ds) return VK_ERROR_INITIALIZATION_FAILED;
    if (!ds->drv.DeviceWaitIdle) return VK_ERROR_FEATURE_NOT_PRESENT;
    const VkResult r = ds->drv.DeviceWaitIdle(device);
    if (r == VK_SUCCESS) deviceWaitIdle(ds);
    return r;
}

VKAPI_ATTR VkResult VKAPI_CALL hQueueWaitIdle(VkQueue queue) {
    QueueInfo qi;
    if (!findQueue(queue, &qi)) return VK_ERROR_INITIALIZATION_FAILED;
    if (!qi.ds->drv.QueueWaitIdle) return VK_ERROR_FEATURE_NOT_PRESENT;
    const VkResult r = qi.ds->drv.QueueWaitIdle(queue);
    if (r == VK_SUCCESS) deviceQueueWaitIdle(qi.ds, qi.clockSlot);
    return r;
}

VKAPI_ATTR VkResult VKAPI_CALL hCreateSwapchainKHR(VkDevice device,
                                                   const VkSwapchainCreateInfoKHR* pCreateInfo,
                                                   const VkAllocationCallbacks* pAllocator,
                                                   VkSwapchainKHR* pSwapchain) {
    DeviceState* ds = findDevice(device);
    if (!ds) return VK_ERROR_INITIALIZATION_FAILED;
    return dCreateSwapchainKHR(ds, findInstance(ds->instance), pCreateInfo, pAllocator, pSwapchain);
}

VKAPI_ATTR void VKAPI_CALL hDestroySwapchainKHR(VkDevice device, VkSwapchainKHR swapchain,
                                                const VkAllocationCallbacks* pAllocator) {
    DeviceState* ds = findDevice(device);
    if (!ds) return;
    dDestroySwapchainKHR(ds, swapchain, pAllocator);
}

VKAPI_ATTR VkResult VKAPI_CALL hWaitForPresent2KHR(VkDevice device, VkSwapchainKHR swapchain,
                                                   const VkPresentWait2InfoKHR* pPresentWait2Info) {
    DeviceState* ds = findDevice(device);
    if (!ds) return VK_ERROR_INITIALIZATION_FAILED;
    return dWaitForPresent2KHR(ds, swapchain, pPresentWait2Info);
}

VKAPI_ATTR VkResult VKAPI_CALL hSetSwapchainPresentTimingQueueSizeEXT(VkDevice device,
                                                                      VkSwapchainKHR swapchain,
                                                                      uint32_t size) {
    DeviceState* ds = findDevice(device);
    if (!ds) return VK_ERROR_INITIALIZATION_FAILED;
    return dSetSwapchainPresentTimingQueueSizeEXT(ds, swapchain, size);
}

VKAPI_ATTR VkResult VKAPI_CALL
hGetSwapchainTimingPropertiesEXT(VkDevice device, VkSwapchainKHR swapchain,
                                 VkSwapchainTimingPropertiesEXT* pSwapchainTimingProperties,
                                 uint64_t* pSwapchainTimingPropertiesCounter) {
    DeviceState* ds = findDevice(device);
    if (!ds) return VK_ERROR_INITIALIZATION_FAILED;
    return dGetSwapchainTimingPropertiesEXT(ds, swapchain, pSwapchainTimingProperties,
                                            pSwapchainTimingPropertiesCounter);
}

VKAPI_ATTR VkResult VKAPI_CALL hGetPastPresentationTimingEXT(
    VkDevice device, const VkPastPresentationTimingInfoEXT* pPastPresentationTimingInfo,
    VkPastPresentationTimingPropertiesEXT* pPastPresentationTimingProperties) {
    DeviceState* ds = findDevice(device);
    if (!ds) return VK_ERROR_INITIALIZATION_FAILED;
    return dGetPastPresentationTimingEXT(ds, pPastPresentationTimingInfo,
                                         pPastPresentationTimingProperties);
}

VKAPI_ATTR void VKAPI_CALL hAntiLagUpdateAMD(VkDevice device, const VkAntiLagDataAMD* pData) {
    DeviceState* ds = findDevice(device);
    if (!ds) return;
    dAntiLagUpdateAMD(ds, pData);
}

// Presents are the frame boundary for the statistics line and frame pacer.
VKAPI_ATTR VkResult VKAPI_CALL hQueuePresentKHR(VkQueue queue,
                                                const VkPresentInfoKHR* pPresentInfo) {
    QueueInfo qi;
    if (!findQueue(queue, &qi)) return VK_ERROR_INITIALIZATION_FAILED;
    if (!qi.ds->drv.QueuePresentKHR) return VK_ERROR_FEATURE_NOT_PRESENT;
    const VkResult r = dQueuePresentKHR(qi.ds, queue, pPresentInfo);
    if (qi.ds->cfg.enabled || qi.ds->cfg.paceEnabled) {
        const uint64_t every = qi.ds->cfg.statsEveryFrames;
        const uint64_t frame = qi.ds->frames.fetch_add(1, std::memory_order_relaxed) + 1;
        if (every && frame % every == 0) deviceReport(qi.ds);
    }
    return r;
}

// proc addresses

PFN_vkVoidFunction VKAPI_CALL layerGIPA(VkInstance instance, const char* pName);
PFN_vkVoidFunction VKAPI_CALL layerGDPA(VkDevice device, const char* pName);

struct ProcHookEntry {
    const char* name = nullptr;
    PFN_vkVoidFunction fn = nullptr;
};

PFN_vkVoidFunction lookupHookTable(const ProcHookEntry* table, size_t count, const char* pName) {
    for (size_t i = 0; i < count; ++i) {
        if (std::strcmp(pName, table[i].name) == 0) return table[i].fn;
    }
    return nullptr;
}

PFN_vkVoidFunction lookupCoreDeviceHook(const char* pName) {
    static const ProcHookEntry kCoreHooks[] = {
        {"vkGetDeviceProcAddr", reinterpret_cast<PFN_vkVoidFunction>(layerGDPA)},
        {"vkDestroyDevice", reinterpret_cast<PFN_vkVoidFunction>(hDestroyDevice)},
        {"vkGetDeviceQueue", reinterpret_cast<PFN_vkVoidFunction>(hGetDeviceQueue)},
        {"vkAllocateMemory", reinterpret_cast<PFN_vkVoidFunction>(hAllocateMemory)},
        {"vkFreeMemory", reinterpret_cast<PFN_vkVoidFunction>(hFreeMemory)},
        {"vkMapMemory", reinterpret_cast<PFN_vkVoidFunction>(hMapMemory)},
        {"vkUnmapMemory", reinterpret_cast<PFN_vkVoidFunction>(hUnmapMemory)},
        {"vkCreateImage", reinterpret_cast<PFN_vkVoidFunction>(hCreateImage)},
        {"vkDestroyImage", reinterpret_cast<PFN_vkVoidFunction>(hDestroyImage)},
        {"vkCreateBuffer", reinterpret_cast<PFN_vkVoidFunction>(hCreateBuffer)},
        {"vkDestroyBuffer", reinterpret_cast<PFN_vkVoidFunction>(hDestroyBuffer)},
        {"vkQueueBindSparse", reinterpret_cast<PFN_vkVoidFunction>(hQueueBindSparse)},
        {"vkQueueSubmit", reinterpret_cast<PFN_vkVoidFunction>(hQueueSubmit)},
        {"vkDeviceWaitIdle", reinterpret_cast<PFN_vkVoidFunction>(hDeviceWaitIdle)},
        {"vkQueueWaitIdle", reinterpret_cast<PFN_vkVoidFunction>(hQueueWaitIdle)},
    };
    return lookupHookTable(kCoreHooks, std::size(kCoreHooks), pName);
}

bool matchOptDeviceHook(const char* pName, DeviceState* ds, VkDevice device,
                        PFN_vkVoidFunction* out) {
    auto matchOpt = [&](const char* target, auto DriverFns::* member, auto hook) {
        if (std::strcmp(pName, target) != 0) return false;
        *out = (device != VK_NULL_HANDLE && (!ds || !(ds->drv.*member)))
                   ? nullptr
                   : reinterpret_cast<PFN_vkVoidFunction>(hook);
        return true;
    };
    return matchOpt("vkGetDeviceQueue2", &DriverFns::GetDeviceQueue2, hGetDeviceQueue2) ||
           matchOpt("vkQueueSubmit2", &DriverFns::QueueSubmit2, hQueueSubmit2) ||
           matchOpt("vkQueueSubmit2KHR", &DriverFns::QueueSubmit2KHR, hQueueSubmit2KHR) ||
           matchOpt("vkQueuePresentKHR", &DriverFns::QueuePresentKHR, hQueuePresentKHR) ||
           matchOpt("vkCreateSwapchainKHR", &DriverFns::CreateSwapchainKHR, hCreateSwapchainKHR) ||
           matchOpt("vkDestroySwapchainKHR", &DriverFns::DestroySwapchainKHR,
                    hDestroySwapchainKHR) ||
           matchOpt("vkWaitForPresent2KHR", &DriverFns::WaitForPresent2KHR, hWaitForPresent2KHR) ||
           matchOpt("vkSetSwapchainPresentTimingQueueSizeEXT",
                    &DriverFns::SetSwapchainPresentTimingQueueSizeEXT,
                    hSetSwapchainPresentTimingQueueSizeEXT) ||
           matchOpt("vkGetSwapchainTimingPropertiesEXT",
                    &DriverFns::GetSwapchainTimingPropertiesEXT,
                    hGetSwapchainTimingPropertiesEXT) ||
           matchOpt("vkGetPastPresentationTimingEXT", &DriverFns::GetPastPresentationTimingEXT,
                    hGetPastPresentationTimingEXT) ||
           matchOpt("vkAntiLagUpdateAMD", &DriverFns::AntiLagUpdateAMD, hAntiLagUpdateAMD) ||
           matchOpt("vkMapMemory2", &DriverFns::MapMemory2, hMapMemory2) ||
           matchOpt("vkUnmapMemory2", &DriverFns::UnmapMemory2, hUnmapMemory2) ||
           matchOpt("vkMapMemory2KHR", &DriverFns::MapMemory2KHR, hMapMemory2KHR) ||
           matchOpt("vkUnmapMemory2KHR", &DriverFns::UnmapMemory2KHR, hUnmapMemory2KHR) ||
           matchOpt("vkSetDeviceMemoryPriorityEXT", &DriverFns::SetDeviceMemoryPriorityEXT,
                    hSetDeviceMemoryPriorityEXT);
}

PFN_vkVoidFunction matchPhysicalDeviceHook(const char* pName) {
    static const ProcHookEntry kPhysHooks[] = {
        {"vkGetPhysicalDeviceSurfacePresentModesKHR",
         reinterpret_cast<PFN_vkVoidFunction>(hGetPhysicalDeviceSurfacePresentModesKHR)},
        {"vkGetPhysicalDeviceSurfaceCapabilities2KHR",
         reinterpret_cast<PFN_vkVoidFunction>(hGetPhysicalDeviceSurfaceCapabilities2KHR)},
    };
    return lookupHookTable(kPhysHooks, std::size(kPhysHooks), pName);
}

PFN_vkVoidFunction VKAPI_CALL layerPDPA(VkInstance instance, const char* pName) {
    if (!pName) return nullptr;
    PFN_GetPhysicalDeviceProcAddr pdpa = nextPDPAFor(instance);
    if (!pdpa) return nullptr;
    PFN_vkVoidFunction next = pdpa(instance, pName);
    if (!next) return nullptr;
    if (PFN_vkVoidFunction hook = matchPhysicalDeviceHook(pName)) return hook;
    return next;
}

PFN_vkVoidFunction VKAPI_CALL layerGIPA(VkInstance instance, const char* pName) {
    if (!pName) return nullptr;
    if (std::strcmp(pName, "vkGetInstanceProcAddr") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(layerGIPA);
    if (std::strcmp(pName, "vkCreateInstance") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(hCreateInstance);
    if (instance == VK_NULL_HANDLE) return nullptr;

    static const ProcHookEntry kInstanceHooks[] = {
        {"vkGetDeviceProcAddr", reinterpret_cast<PFN_vkVoidFunction>(layerGDPA)},
        {"vkGetPhysicalDeviceProcAddr", reinterpret_cast<PFN_vkVoidFunction>(layerPDPA)},
        {"vkDestroyInstance", reinterpret_cast<PFN_vkVoidFunction>(hDestroyInstance)},
        {"vkCreateDevice", reinterpret_cast<PFN_vkVoidFunction>(hCreateDevice)},
    };
    if (PFN_vkVoidFunction inst = lookupHookTable(kInstanceHooks, std::size(kInstanceHooks), pName))
        return inst;
    if (PFN_vkVoidFunction core = lookupCoreDeviceHook(pName)) return core;

    PFN_vkGetInstanceProcAddr gipa = nextGIPAFor(instance);
    if (!gipa) return nullptr;

    if (PFN_vkVoidFunction pdHook = matchPhysicalDeviceHook(pName))
        return gipa(instance, pName) ? pdHook : nullptr;

    // Only advertise optional/extension device hooks when the downstream chain exposes them.
    PFN_vkVoidFunction opt = nullptr;
    if (matchOptDeviceHook(pName, nullptr, VK_NULL_HANDLE, &opt))
        return gipa(instance, pName) ? opt : nullptr;

    return gipa(instance, pName);
}

PFN_vkVoidFunction VKAPI_CALL layerGDPA(VkDevice device, const char* pName) {
    if (!pName) return nullptr;
    if (PFN_vkVoidFunction core = lookupCoreDeviceHook(pName)) return core;

    DeviceState* ds = device != VK_NULL_HANDLE ? findDevice(device) : nullptr;
    PFN_vkVoidFunction opt = nullptr;
    if (matchOptDeviceHook(pName, ds, device, &opt)) return opt;

    if (!ds || !ds->nextGDPA) return nullptr;
    return ds->nextGDPA(device, pName);
}

} // namespace

VK_LAYER_EXPORT VKAPI_ATTR VkResult VKAPI_CALL
vkNegotiateLoaderLayerInterfaceVersion(VkNegotiateLayerInterface* pVersionStruct) {
    if (!pVersionStruct || pVersionStruct->loaderLayerInterfaceVersion < 2)
        return VK_ERROR_INITIALIZATION_FAILED;
    pVersionStruct->loaderLayerInterfaceVersion = 2;
    pVersionStruct->pfnGetInstanceProcAddr = layerGIPA;
    pVersionStruct->pfnGetDeviceProcAddr = layerGDPA;
    pVersionStruct->pfnGetPhysicalDeviceProcAddr = layerPDPA;
    return VK_SUCCESS;
}

VK_LAYER_EXPORT VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL vkGetInstanceProcAddr(VkInstance instance,
                                                                               const char* pName) {
    return layerGIPA(instance, pName);
}

VK_LAYER_EXPORT VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL vkGetDeviceProcAddr(VkDevice device,
                                                                             const char* pName) {
    return layerGDPA(device, pName);
}
