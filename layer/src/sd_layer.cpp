// sd_layer.cpp -- loader entry points: hooks and dispatch table.
#include <vulkan/vk_layer.h>
#include <vulkan/vulkan.h>

#include <atomic>
#include <cstring>
#include <memory>
#include <vector>

#include "sd_clock.h"
#include "sd_device.h"
#include "sd_instance.h"
#include "sd_queue.h"
#include "sd_util.h"

#ifndef VK_LAYER_EXPORT
#if defined(_WIN32)
#define VK_LAYER_EXPORT extern "C" __declspec(dllexport)
#else
#define VK_LAYER_EXPORT extern "C" __attribute__((visibility("default")))
#endif
#endif

namespace {

using namespace sdelay;

template <typename T>
void loadFn(PFN_vkGetDeviceProcAddr gdpa, VkDevice device, const char* name, T& out) {
    out = reinterpret_cast<T>(gdpa(device, name));
}

std::vector<QueueKind> queryQueueFamilyKinds(LayerInstance* li, VkPhysicalDevice phys) {
    std::vector<QueueKind> kinds;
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
    VkQueueFlags submitMask = VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT;
#ifdef VK_QUEUE_VIDEO_DECODE_BIT_KHR
    submitMask |= VK_QUEUE_VIDEO_DECODE_BIT_KHR;
#endif
#ifdef VK_QUEUE_VIDEO_ENCODE_BIT_KHR
    submitMask |= VK_QUEUE_VIDEO_ENCODE_BIT_KHR;
#endif
    for (uint32_t i = 0; i < count; ++i) {
        const VkQueueFlags f = props[i].queueFlags;
        if (f & submitMask)
            kinds[i] = QueueKind::Submit;
        else if (f & VK_QUEUE_SPARSE_BINDING_BIT)
            kinds[i] = QueueKind::SparseOnly;
    }
    return kinds;
}

QueueKind familyKind(const DeviceState* ds, uint32_t family) {
    if (!ds || family >= ds->queueFamilyKinds.size()) return QueueKind::Unknown;
    return ds->queueFamilyKinds[family];
}

// hooks

VKAPI_ATTR VkResult VKAPI_CALL hCreateInstance(const VkInstanceCreateInfo* pCreateInfo,
                                               const VkAllocationCallbacks* pAllocator,
                                               VkInstance* pInstance) {
    if (!pCreateInfo || !pInstance) return VK_ERROR_INITIALIZATION_FAILED;
    auto* chain = const_cast<VkLayerInstanceCreateInfo*>(
        reinterpret_cast<const VkLayerInstanceCreateInfo*>(pCreateInfo->pNext));
    while (chain && !(chain->sType == VK_STRUCTURE_TYPE_LOADER_INSTANCE_CREATE_INFO &&
                      chain->function == VK_LAYER_LINK_INFO))
        chain = const_cast<VkLayerInstanceCreateInfo*>(
            reinterpret_cast<const VkLayerInstanceCreateInfo*>(chain->pNext));
    if (!chain || !chain->u.pLayerInfo) return VK_ERROR_INITIALIZATION_FAILED;

    PFN_vkGetInstanceProcAddr nextGIPA = chain->u.pLayerInfo->pfnNextGetInstanceProcAddr;
    PFN_GetPhysicalDeviceProcAddr nextPDPA = chain->u.pLayerInfo->pfnNextGetPhysicalDeviceProcAddr;
    if (!nextGIPA) return VK_ERROR_INITIALIZATION_FAILED;

    // Advance in place so downstream layers and all application pNext structs stay intact.
    chain->u.pLayerInfo = chain->u.pLayerInfo->pNext;

    auto nextCreate = reinterpret_cast<PFN_vkCreateInstance>(nextGIPA(nullptr, "vkCreateInstance"));
    if (!nextCreate) return VK_ERROR_INITIALIZATION_FAILED;

    VkResult r = nextCreate(pCreateInfo, pAllocator, pInstance);
    if (r != VK_SUCCESS) return r;

    auto owner = std::make_unique<LayerInstance>();
    owner->instance = *pInstance;
    owner->nextGIPA = nextGIPA;
    owner->nextPDPA = nextPDPA;
    linkInstance(std::move(owner));
    return r;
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
    auto* chain = const_cast<VkLayerDeviceCreateInfo*>(
        reinterpret_cast<const VkLayerDeviceCreateInfo*>(pCreateInfo->pNext));
    while (chain && !(chain->sType == VK_STRUCTURE_TYPE_LOADER_DEVICE_CREATE_INFO &&
                      chain->function == VK_LAYER_LINK_INFO))
        chain = const_cast<VkLayerDeviceCreateInfo*>(
            reinterpret_cast<const VkLayerDeviceCreateInfo*>(chain->pNext));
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

    VkResult r = nextCreate(physicalDevice, pCreateInfo, pAllocator, pDevice);
    if (r != VK_SUCCESS) return r;

    DriverFns fns;
    loadFn(nextGDPA, *pDevice, "vkAllocateMemory", fns.AllocateMemory);
    loadFn(nextGDPA, *pDevice, "vkFreeMemory", fns.FreeMemory);
    loadFn(nextGDPA, *pDevice, "vkMapMemory", fns.MapMemory);
    loadFn(nextGDPA, *pDevice, "vkUnmapMemory", fns.UnmapMemory);
#ifdef VK_VERSION_1_4
    loadFn(nextGDPA, *pDevice, "vkMapMemory2", fns.MapMemory2);
    loadFn(nextGDPA, *pDevice, "vkUnmapMemory2", fns.UnmapMemory2);
#endif
#ifdef VK_KHR_map_memory2
    loadFn(nextGDPA, *pDevice, "vkMapMemory2KHR", fns.MapMemory2KHR);
    loadFn(nextGDPA, *pDevice, "vkUnmapMemory2KHR", fns.UnmapMemory2KHR);
#endif
#ifdef VK_EXT_pageable_device_local_memory
    loadFn(nextGDPA, *pDevice, "vkSetDeviceMemoryPriorityEXT", fns.SetDeviceMemoryPriorityEXT);
#endif
    loadFn(nextGDPA, *pDevice, "vkCreateImage", fns.CreateImage);
    loadFn(nextGDPA, *pDevice, "vkDestroyImage", fns.DestroyImage);
    loadFn(nextGDPA, *pDevice, "vkCreateBuffer", fns.CreateBuffer);
    loadFn(nextGDPA, *pDevice, "vkDestroyBuffer", fns.DestroyBuffer);
    loadFn(nextGDPA, *pDevice, "vkGetBufferMemoryRequirements", fns.GetBufferMemoryRequirements);
    loadFn(nextGDPA, *pDevice, "vkGetImageMemoryRequirements", fns.GetImageMemoryRequirements);
    loadFn(nextGDPA, *pDevice, "vkGetImageSparseMemoryRequirements",
           fns.GetImageSparseMemoryRequirements);
    loadFn(nextGDPA, *pDevice, "vkQueueBindSparse", fns.QueueBindSparse);
    loadFn(nextGDPA, *pDevice, "vkQueueSubmit", fns.QueueSubmit);
    loadFn(nextGDPA, *pDevice, "vkQueueSubmit2", fns.QueueSubmit2);
    loadFn(nextGDPA, *pDevice, "vkQueueSubmit2KHR", fns.QueueSubmit2KHR);
    loadFn(nextGDPA, *pDevice, "vkQueuePresentKHR", fns.QueuePresentKHR);
    loadFn(nextGDPA, *pDevice, "vkCreateFence", fns.CreateFence);
    loadFn(nextGDPA, *pDevice, "vkDestroyFence", fns.DestroyFence);
    loadFn(nextGDPA, *pDevice, "vkGetFenceStatus", fns.GetFenceStatus);
    loadFn(nextGDPA, *pDevice, "vkResetFences", fns.ResetFences);
    loadFn(nextGDPA, *pDevice, "vkWaitForFences", fns.WaitForFences);
    loadFn(nextGDPA, *pDevice, "vkDeviceWaitIdle", fns.DeviceWaitIdle);
    loadFn(nextGDPA, *pDevice, "vkQueueWaitIdle", fns.QueueWaitIdle);
    loadFn(nextGDPA, *pDevice, "vkDestroyDevice", fns.DestroyDevice);
    loadFn(nextGDPA, *pDevice, "vkGetDeviceQueue", fns.GetDeviceQueue);
    loadFn(nextGDPA, *pDevice, "vkGetDeviceQueue2", fns.GetDeviceQueue2);

    DevicePtr ds = deviceCreate(li->instance, physicalDevice, *pDevice, pCreateInfo, &fns);
    ds->nextGDPA = nextGDPA;
    ds->queueFamilyKinds = queryQueueFamilyKinds(li, physicalDevice);
    DeviceState* raw = ds.get();
    addDevice(li, std::move(ds));

    // Protected queues must be retrieved via vkGetDeviceQueue2 (VUID-01841).
    if (pCreateInfo->pQueueCreateInfos) {
        for (uint32_t f = 0; f < pCreateInfo->queueCreateInfoCount; ++f) {
            const VkDeviceQueueCreateInfo& qci = pCreateInfo->pQueueCreateInfos[f];
            const QueueKind kind = familyKind(raw, qci.queueFamilyIndex);
            for (uint32_t i = 0; i < qci.queueCount; ++i) {
                VkQueue q = VK_NULL_HANDLE;
                if (qci.flags != 0) {
                    if (!fns.GetDeviceQueue2) continue;
                    VkDeviceQueueInfo2 qi2{};
                    qi2.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_INFO_2;
                    qi2.flags = qci.flags;
                    qi2.queueFamilyIndex = qci.queueFamilyIndex;
                    qi2.queueIndex = i;
                    fns.GetDeviceQueue2(*pDevice, &qi2, &q);
                } else if (fns.GetDeviceQueue) {
                    fns.GetDeviceQueue(*pDevice, qci.queueFamilyIndex, i, &q);
                }
                if (q != VK_NULL_HANDLE) registerQueue(q, raw, qci.queueFamilyIndex, kind);
            }
        }
    }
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

#ifdef VK_VERSION_1_4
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
#endif

#ifdef VK_KHR_map_memory2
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
#endif

#ifdef VK_EXT_pageable_device_local_memory
VKAPI_ATTR void VKAPI_CALL hSetDeviceMemoryPriorityEXT(VkDevice device, VkDeviceMemory memory,
                                                       float priority) {
    DeviceState* ds = findDevice(device);
    if (!ds) return;
    dSetDeviceMemoryPriorityEXT(ds, memory, priority);
}
#endif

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
    VkResult r = qi.ds->drv.QueueSubmit(queue, submitCount, pSubmits, fence);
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
    VkResult r = fn(queue, submitCount, pSubmits, fence);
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
    VkResult r = ds->drv.DeviceWaitIdle(device);
    if (r == VK_SUCCESS) deviceWaitIdle(ds);
    return r;
}

VKAPI_ATTR VkResult VKAPI_CALL hQueueWaitIdle(VkQueue queue) {
    QueueInfo qi;
    if (!findQueue(queue, &qi)) return VK_ERROR_INITIALIZATION_FAILED;
    if (!qi.ds->drv.QueueWaitIdle) return VK_ERROR_FEATURE_NOT_PRESENT;
    VkResult r = qi.ds->drv.QueueWaitIdle(queue);
    if (r == VK_SUCCESS) deviceQueueWaitIdle(qi.ds, qi.clockSlot);
    return r;
}

// Presents are the frame boundary for the statistics line.
VKAPI_ATTR VkResult VKAPI_CALL hQueuePresentKHR(VkQueue queue,
                                                const VkPresentInfoKHR* pPresentInfo) {
    QueueInfo qi;
    if (!findQueue(queue, &qi)) return VK_ERROR_INITIALIZATION_FAILED;
    if (!qi.ds->drv.QueuePresentKHR) return VK_ERROR_FEATURE_NOT_PRESENT;
    if (qi.ds->cfg.enabled) {
        const uint64_t every = qi.ds->cfg.statsEveryFrames;
        const uint64_t frame = qi.ds->frames.fetch_add(1, std::memory_order_relaxed) + 1;
        if (every && frame % every == 0) deviceReport(qi.ds);
    }
    return qi.ds->drv.QueuePresentKHR(queue, pPresentInfo);
}

// proc addresses

PFN_vkVoidFunction VKAPI_CALL layerGIPA(VkInstance instance, const char* pName);
PFN_vkVoidFunction VKAPI_CALL layerGDPA(VkDevice device, const char* pName);

PFN_vkVoidFunction lookupCoreDeviceHook(const char* pName) {
    if (!strcmp(pName, "vkGetDeviceProcAddr"))
        return reinterpret_cast<PFN_vkVoidFunction>(layerGDPA);
    if (!strcmp(pName, "vkDestroyDevice"))
        return reinterpret_cast<PFN_vkVoidFunction>(hDestroyDevice);
    if (!strcmp(pName, "vkGetDeviceQueue"))
        return reinterpret_cast<PFN_vkVoidFunction>(hGetDeviceQueue);
    if (!strcmp(pName, "vkAllocateMemory"))
        return reinterpret_cast<PFN_vkVoidFunction>(hAllocateMemory);
    if (!strcmp(pName, "vkFreeMemory")) return reinterpret_cast<PFN_vkVoidFunction>(hFreeMemory);
    if (!strcmp(pName, "vkMapMemory")) return reinterpret_cast<PFN_vkVoidFunction>(hMapMemory);
    if (!strcmp(pName, "vkUnmapMemory")) return reinterpret_cast<PFN_vkVoidFunction>(hUnmapMemory);
    if (!strcmp(pName, "vkCreateImage")) return reinterpret_cast<PFN_vkVoidFunction>(hCreateImage);
    if (!strcmp(pName, "vkDestroyImage"))
        return reinterpret_cast<PFN_vkVoidFunction>(hDestroyImage);
    if (!strcmp(pName, "vkCreateBuffer"))
        return reinterpret_cast<PFN_vkVoidFunction>(hCreateBuffer);
    if (!strcmp(pName, "vkDestroyBuffer"))
        return reinterpret_cast<PFN_vkVoidFunction>(hDestroyBuffer);
    if (!strcmp(pName, "vkQueueBindSparse"))
        return reinterpret_cast<PFN_vkVoidFunction>(hQueueBindSparse);
    if (!strcmp(pName, "vkQueueSubmit")) return reinterpret_cast<PFN_vkVoidFunction>(hQueueSubmit);
    if (!strcmp(pName, "vkDeviceWaitIdle"))
        return reinterpret_cast<PFN_vkVoidFunction>(hDeviceWaitIdle);
    if (!strcmp(pName, "vkQueueWaitIdle"))
        return reinterpret_cast<PFN_vkVoidFunction>(hQueueWaitIdle);
    return nullptr;
}

bool matchOptDeviceHook(const char* pName, DeviceState* ds, VkDevice device,
                        PFN_vkVoidFunction* out) {
    auto matchOpt = [&](const char* target, auto DriverFns::* member, auto hook) {
        if (strcmp(pName, target) != 0) return false;
        *out = (device != VK_NULL_HANDLE && (!ds || !(ds->drv.*member)))
                   ? nullptr
                   : reinterpret_cast<PFN_vkVoidFunction>(hook);
        return true;
    };
    if (matchOpt("vkGetDeviceQueue2", &DriverFns::GetDeviceQueue2, hGetDeviceQueue2)) return true;
    if (matchOpt("vkQueueSubmit2", &DriverFns::QueueSubmit2, hQueueSubmit2)) return true;
    if (matchOpt("vkQueueSubmit2KHR", &DriverFns::QueueSubmit2KHR, hQueueSubmit2KHR)) return true;
    if (matchOpt("vkQueuePresentKHR", &DriverFns::QueuePresentKHR, hQueuePresentKHR)) return true;
#ifdef VK_VERSION_1_4
    if (matchOpt("vkMapMemory2", &DriverFns::MapMemory2, hMapMemory2)) return true;
    if (matchOpt("vkUnmapMemory2", &DriverFns::UnmapMemory2, hUnmapMemory2)) return true;
#endif
#ifdef VK_KHR_map_memory2
    if (matchOpt("vkMapMemory2KHR", &DriverFns::MapMemory2KHR, hMapMemory2KHR)) return true;
    if (matchOpt("vkUnmapMemory2KHR", &DriverFns::UnmapMemory2KHR, hUnmapMemory2KHR)) return true;
#endif
#ifdef VK_EXT_pageable_device_local_memory
    if (matchOpt("vkSetDeviceMemoryPriorityEXT", &DriverFns::SetDeviceMemoryPriorityEXT,
                 hSetDeviceMemoryPriorityEXT))
        return true;
#endif
    return false;
}

PFN_vkVoidFunction VKAPI_CALL layerPDPA(VkInstance instance, const char* pName) {
    PFN_GetPhysicalDeviceProcAddr pdpa = nextPDPAFor(instance);
    return pdpa ? pdpa(instance, pName) : nullptr;
}

PFN_vkVoidFunction VKAPI_CALL layerGIPA(VkInstance instance, const char* pName) {
    if (!pName) return nullptr;
    if (!strcmp(pName, "vkGetInstanceProcAddr"))
        return reinterpret_cast<PFN_vkVoidFunction>(layerGIPA);
    if (!strcmp(pName, "vkCreateInstance"))
        return reinterpret_cast<PFN_vkVoidFunction>(hCreateInstance);
    if (instance == VK_NULL_HANDLE) return nullptr;

    if (!strcmp(pName, "vkGetDeviceProcAddr"))
        return reinterpret_cast<PFN_vkVoidFunction>(layerGDPA);
    if (!strcmp(pName, "vkGetPhysicalDeviceProcAddr"))
        return reinterpret_cast<PFN_vkVoidFunction>(layerPDPA);
    if (!strcmp(pName, "vkDestroyInstance"))
        return reinterpret_cast<PFN_vkVoidFunction>(hDestroyInstance);
    if (!strcmp(pName, "vkCreateDevice"))
        return reinterpret_cast<PFN_vkVoidFunction>(hCreateDevice);

    if (PFN_vkVoidFunction core = lookupCoreDeviceHook(pName)) return core;

    PFN_vkGetInstanceProcAddr gipa = nextGIPAFor(instance);
    if (!gipa) return nullptr;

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
    if (!pVersionStruct) return VK_ERROR_INITIALIZATION_FAILED;
    if (pVersionStruct->loaderLayerInterfaceVersion < 2) return VK_ERROR_INITIALIZATION_FAILED;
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
