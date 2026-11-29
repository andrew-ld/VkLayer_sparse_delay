// sd_device.cpp -- device lifecycle and per-memory reference counts.
#include "sd_device.h"

#include <atomic>

#include "sd_internal.h"
#include "sd_util.h"

namespace sdelay {

DevicePtr deviceCreate(VkInstance instance, VkPhysicalDevice phys, VkDevice device,
                       const VkDeviceCreateInfo* ci, const DriverFns* fns) {
    DevicePtr ds(new DeviceState());
    ds->instance = instance;
    ds->phys = phys;
    ds->device = device;
    ds->drv = *fns;
    ds->cfg = Config::fromEnv();
    ds->clock.init(&ds->drv, device);

    const bool ok = ds->drv.AllocateMemory && ds->drv.FreeMemory && ds->drv.CreateImage &&
                    ds->drv.DestroyImage && ds->drv.CreateBuffer && ds->drv.DestroyBuffer &&
                    ds->drv.QueueBindSparse && ds->drv.QueueSubmit && ds->drv.DeviceWaitIdle &&
                    ds->drv.CreateFence && ds->drv.DestroyFence && ds->drv.GetFenceStatus &&
                    ds->drv.ResetFences && ds->drv.GetImageSparseMemoryRequirements;
    if (!ok) {
        logMsg(ds->cfg, "missing driver entry points, running as pass-through");
        ds->cfg.enabled = false;
    } else if (ds->cfg.enabled) {
        // Sparse binding only exists when the application enabled the feature.
        bool sparseEnabled = false;
        const VkPhysicalDeviceFeatures* f = ci ? ci->pEnabledFeatures : nullptr;
        if (f && f->sparseBinding) sparseEnabled = true;
        if (ci) {
            const auto* f2 = findPNext<VkPhysicalDeviceFeatures2>(
                ci->pNext, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2);
            if (f2 && f2->features.sparseBinding) sparseEnabled = true;
        }
        if (!sparseEnabled) {
            logMsg(ds->cfg, "device does not enable sparseBinding, running as pass-through");
            ds->cfg.enabled = false;
        }
    }
    if (ds->cfg.enabled)
        logMsg(ds->cfg,
               "active (quarantine %llu MB, retained %llu MB, deferUnbind %d, resourceCache %d)",
               (unsigned long long)(ds->cfg.quarantineBudget >> 20),
               (unsigned long long)(ds->cfg.retainedBudget >> 20), (int)ds->cfg.deferUnbind,
               (int)ds->cfg.resourceCache);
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
        ds->clock.destroy();
        delete ds;
        return;
    }

    if (ds->drv.DeviceWaitIdle) ds->drv.DeviceWaitIdle(ds->device);
    ds->clock.allIdle();

    for (auto& c : ds->cache) {
        if (c.isImage && c.image != VK_NULL_HANDLE)
            ds->drv.DestroyImage(ds->device, c.image, nullptr);
        else if (!c.isImage && c.buffer != VK_NULL_HANDLE)
            ds->drv.DestroyBuffer(ds->device, c.buffer, nullptr);
    }
    ds->cache.clear();
    ds->cacheIndex.clear();
    ds->cacheFree.clear();
    ds->cacheFifo.clear();

    std::vector<DeferredResDestroy> pendingRes;
    {
        std::lock_guard<std::mutex> lk(ds->mtx);
        releaseAllPendingLocked(ds);
        collectReadyResDestroysLocked(ds, pendingRes);
        for (VkFence f : ds->freeReleaseFences)
            if (f != VK_NULL_HANDLE && ds->drv.DestroyFence)
                ds->drv.DestroyFence(ds->device, f, nullptr);
        ds->freeReleaseFences.clear();
    }
    destroyDeferredResources(ds, pendingRes);

    {
        std::lock_guard<std::mutex> memLk(ds->memMtx);
        for (auto& entry : ds->mem) {
            MemoryRec& rec = entry.second;
            if (rec.quarantined && ds->drv.FreeMemory)
                ds->drv.FreeMemory(ds->device, rec.handle, rec.hasAlloc ? &rec.alloc : nullptr);
        }
        ds->mem.clear();
        ds->memTrackers.clear();
    }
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
    delete ds; // reached through DeviceStateDeleter
}

} // namespace sdelay
