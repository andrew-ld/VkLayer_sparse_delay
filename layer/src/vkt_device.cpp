// vkt_device.cpp -- device lifecycle and per-memory reference counts.
#include "vkt_device.h"

#include <atomic>

#include "vkt_internal.h"
#include "vkt_util.h"

namespace vktuning {

namespace {

bool hasRequiredSparseFns(const DriverFns& drv) {
    return drv.AllocateMemory && drv.FreeMemory && drv.CreateImage && drv.DestroyImage &&
           drv.CreateBuffer && drv.DestroyBuffer && drv.QueueBindSparse && drv.QueueSubmit &&
           drv.DeviceWaitIdle && drv.CreateFence && drv.DestroyFence && drv.GetFenceStatus &&
           drv.ResetFences && drv.GetImageSparseMemoryRequirements;
}

bool isSparseBindingEnabled(const VkDeviceCreateInfo* ci) {
    if (!ci) return false;
    if (ci->pEnabledFeatures && ci->pEnabledFeatures->sparseBinding) return true;
    const auto* f2 = findPNext<VkPhysicalDeviceFeatures2>(
        ci->pNext, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2);
    return f2 && f2->features.sparseBinding;
}

void destroyResourceCache(DeviceState* ds) {
    for (const auto& c : ds->cache) {
        if (c.isImage && c.image != VK_NULL_HANDLE)
            ds->drv.DestroyImage(ds->device, c.image, nullptr);
        else if (!c.isImage && c.buffer != VK_NULL_HANDLE)
            ds->drv.DestroyBuffer(ds->device, c.buffer, nullptr);
    }
    ds->cache.clear();
    ds->cacheIndex.clear();
    ds->cacheFree.clear();
    ds->cacheFifo.clear();
}

void destroyQuarantinedMemory(DeviceState* ds) {
    std::lock_guard<std::mutex> memLk(ds->memMtx);
    for (auto& entry : ds->mem) {
        MemoryRec& rec = entry.second;
        if (rec.quarantined && ds->drv.FreeMemory)
            ds->drv.FreeMemory(ds->device, rec.handle, rec.hasAlloc ? &rec.alloc : nullptr);
    }
    ds->mem.clear();
    ds->memTrackers.clear();
}

} // namespace

DevicePtr deviceCreate(VkInstance instance, VkPhysicalDevice phys, VkDevice device,
                       const VkDeviceCreateInfo* ci, const DriverFns* fns) {
    DevicePtr ds(new DeviceState());
    ds->instance = instance;
    ds->phys = phys;
    ds->device = device;
    ds->drv = *fns;
    ds->cfg = Config::fromEnv();
    ds->clock.init(&ds->drv, device);

    if (!hasRequiredSparseFns(ds->drv)) {
        logMsg(ds->cfg, "missing driver entry points, running as pass-through");
        ds->cfg.enabled = false;
    } else if (ds->cfg.enabled && !isSparseBindingEnabled(ci)) {
        logMsg(ds->cfg, "device does not enable sparseBinding, running as pass-through");
        ds->cfg.enabled = false;
    }
    if (ds->cfg.enabled) {
        logMsg(ds->cfg,
               "active (quarantine %llu MB, retained %llu MB, deferUnbind %d, resourceCache %d)",
               asUll(ds->cfg.quarantineBudget >> 20), asUll(ds->cfg.retainedBudget >> 20),
               int(ds->cfg.deferUnbind), int(ds->cfg.resourceCache));
    }
    return ds;
}

void DeviceState::attachMemory(uint64_t key) {
    std::lock_guard<std::mutex> lk(memMtx);
    memTrackers[key]++;
}

void DeviceState::detachMemory(uint64_t key) {
    std::lock_guard<std::mutex> lk(memMtx);
    auto it = memTrackers.find(key);
    if (it != memTrackers.end() && --it->second == 0) memTrackers.erase(it);
}

void DeviceState::markUncacheable(uint64_t key) {
    std::lock_guard<std::mutex> lk(memMtx);
    auto it = mem.find(key);
    if (it != mem.end() && it->second.cacheable) {
        it->second.cacheable = false;
        if (it->second.quarantined && it->second.inPool && !it->second.dirtyPool) {
            it->second.dirtyPool = true;
            dirtyPoolCount.fetch_add(1, std::memory_order_relaxed);
        }
    }
}

void deviceDestroy(DeviceState* ds) {
    if (!ds) return;
    if (!ds->cfg.enabled) {
        if (ds->cfg.paceEnabled) deviceReport(ds);
        pacerDeviceDestroy(ds);
        ds->clock.destroy();
        delete ds;
        return;
    }

    if (ds->drv.DeviceWaitIdle) ds->drv.DeviceWaitIdle(ds->device);
    ds->clock.allIdle();
    destroyResourceCache(ds);

    std::vector<DeferredResDestroy> pendingRes;
    {
        std::lock_guard<std::mutex> lk(ds->mtx);
        releaseAllPendingLocked(ds);
        collectReadyResDestroysLocked(ds, pendingRes);
        for (VkFence f : ds->freeReleaseFences) {
            if (f != VK_NULL_HANDLE && ds->drv.DestroyFence)
                ds->drv.DestroyFence(ds->device, f, nullptr);
        }
        ds->freeReleaseFences.clear();
    }
    destroyDeferredResources(ds, pendingRes);
    destroyQuarantinedMemory(ds);

    ds->pools.clear();
    ds->quarantine.clear();
    ds->nonCacheableQuarantine.clear();
    ds->quarantineBytes.store(0, std::memory_order_relaxed);
    ds->nonCacheableCount.store(0, std::memory_order_relaxed);
    ds->dirtyPoolCount.store(0, std::memory_order_relaxed);
    ds->pendingReleaseCount.store(0, std::memory_order_relaxed);
    ds->releaseBusyCount.store(0, std::memory_order_relaxed);
    ds->deferredDestroyCount.store(0, std::memory_order_relaxed);
    ds->freePendingReleases.clear();
    ds->releaseBusyBuffers.clear();
    ds->releaseBusyImages.clear();
    ds->deferredResDestroys.clear();
    ds->retained.clear();
    ds->retainedBytes = 0;
    ds->retainedBytesAtomic.store(0, std::memory_order_relaxed);
    ds->imageTrackers.clear();
    ds->bufferTrackers.clear();
    ds->trackerById.clear();

    ds->clock.destroy();
    deviceReport(ds);
    pacerDeviceDestroy(ds);
    delete ds; // reached through DeviceStateDeleter
}

} // namespace vktuning
