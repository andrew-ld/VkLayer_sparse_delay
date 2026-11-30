// sd_memory.cpp -- sparse memory: quarantine pool, reuse, eviction, host map tracking.
#include "sd_device.h"

#include <algorithm>
#include <cstdint>
#include <vector>

#include "sd_internal.h"
#include "sd_util.h"

namespace sdelay {
namespace {

// Keep empty pool buckets up to this limit to avoid deque realloc churn.
constexpr size_t kPoolRetainKeys = 64;

struct AllocParsed {
    uint32_t flags = 0;
    uint32_t priorityBits = kDefaultPriorityBits;
    uint32_t bdaAlignment = 0;
    bool dedicated = false;
    bool cacheable = true;
};

AllocParsed parseAlloc(const VkMemoryAllocateInfo* info) {
    AllocParsed a;
    if (!info) {
        a.cacheable = false;
        return a;
    }
    for (const VkBaseInStructure* p = static_cast<const VkBaseInStructure*>(info->pNext); p;
         p = p->pNext) {
        if (p->sType == VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO) {
            a.flags = reinterpret_cast<const VkMemoryAllocateFlagsInfo*>(p)->flags;
#ifdef VK_EXT_memory_priority
        } else if (p->sType == VK_STRUCTURE_TYPE_MEMORY_PRIORITY_ALLOCATE_INFO_EXT) {
            a.priorityBits = priorityToBits(
                reinterpret_cast<const VkMemoryPriorityAllocateInfoEXT*>(p)->priority);
#endif
#ifdef VK_VALVE_buffer_device_address_allocation_alignment
        } else if (p->sType ==
                   VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_ALIGNMENT_ALLOCATE_INFO_VALVE) {
            a.bdaAlignment =
                reinterpret_cast<const VkBufferDeviceAddressAlignmentAllocateInfoVALVE*>(p)
                    ->alignment;
#endif
        } else if (p->sType == VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO) {
            a.dedicated = true;
            a.cacheable = false;
        } else {
            // Import/export, capture address, and unknown pNext chains: never recycled.
            a.cacheable = false;
        }
    }
    // Only BDA (without capture-replay, device-mask, or zero-initialize) is safe to pool.
    constexpr uint32_t kCacheableAllocFlags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
    if ((a.flags & ~kCacheableAllocFlags) != 0) a.cacheable = false;
    return a;
}

// Caller holds memMtx.
bool referencedByTracker(const DeviceState* ds, VkDeviceMemory memory) {
    auto it = ds->memTrackers.find(keyOf(memory));
    return it != ds->memTrackers.end() && it->second != 0;
}

struct PendingFree {
    VkDeviceMemory memory = VK_NULL_HANDLE;
    bool hasAlloc = false;
    VkAllocationCallbacks alloc{};
};

void pushFree(std::vector<PendingFree>& v, VkDeviceMemory memory,
              const VkAllocationCallbacks* alloc) {
    PendingFree p;
    p.memory = memory;
    if (alloc) {
        p.hasAlloc = true;
        p.alloc = *alloc;
    }
    v.push_back(p);
}

void freePending(DeviceState* ds, std::vector<PendingFree>& v) {
    for (const PendingFree& p : v)
        ds->drv.FreeMemory(ds->device, p.memory, p.hasAlloc ? &p.alloc : nullptr);
    v.clear();
}

std::vector<PendingFree>& freeScratch() {
    static thread_local std::vector<PendingFree> v;
    return v;
}

// Caller holds mtx and memMtx.
void compactQuarantineLocked(DeviceState* ds) {
    if (ds->quarantineStale <= ds->quarantine.size() / 2 + 256) return;
    size_t kept = 0;
    for (VkDeviceMemory h : ds->quarantine) {
        auto it = ds->mem.find(keyOf(h));
        if (it != ds->mem.end() && it->second.quarantined) ds->quarantine[kept++] = h;
    }
    ds->quarantine.resize(kept);
    ds->quarantineStale = 0;
}

// Caller holds mtx and memMtx.
void evictOneLocked(DeviceState* ds, std::unordered_map<uint64_t, MemoryRec>::iterator it,
                    std::vector<PendingFree>& freeOut) {
    MemoryRec& rec = it->second;
    VkDeviceMemory h = rec.handle;
    if (rec.inPool) {
        PoolKey pk{rec.typeIndex, rec.allocFlags, rec.priorityBits, rec.bdaAlignment, rec.size};
        auto pit = ds->pools.find(pk);
        if (pit != ds->pools.end()) {
            auto& deq = pit->second;
            if (!deq.empty() && deq.front() == h)
                deq.pop_front();
            else
                deq.erase(std::remove(deq.begin(), deq.end(), h), deq.end());
            if (deq.empty() && ds->pools.size() > kPoolRetainKeys) ds->pools.erase(pit);
        }
        rec.inPool = false;
    }
    if (rec.dirtyPool) {
        rec.dirtyPool = false;
        ds->dirtyPoolCount.fetch_sub(1, std::memory_order_relaxed);
    }
    if (rec.customAlloc) ds->customAllocCount.fetch_sub(1, std::memory_order_relaxed);
    ds->quarantineBytes.fetch_sub(rec.size, std::memory_order_relaxed);
    ds->stats.memoryFreedEarly++;
    ds->stats.freedEarlyBytes.fetch_add(rec.size, std::memory_order_relaxed);
    PendingFree p;
    p.memory = h;
    p.hasAlloc = rec.hasAlloc;
    p.alloc = rec.alloc;
    freeOut.push_back(p);
    ds->mem.erase(it);
}

// Sums safe unreferenced quarantine bytes up to minBatch.  Caller holds mtx and memMtx.
VkDeviceSize safeQuarantineBytesUpToLocked(const DeviceState* ds, uint64_t safeBefore,
                                           VkDeviceSize minBatch) {
    VkDeviceSize ready = 0;
    for (VkDeviceMemory h : ds->quarantine) {
        auto it = ds->mem.find(keyOf(h));
        if (it == ds->mem.end() || !it->second.quarantined) continue;
        if (it->second.stamp >= safeBefore) break;
        if (referencedByTracker(ds, h)) continue;
        ready += it->second.size;
        if (ready >= minBatch) return ready;
    }
    return ready;
}

// Caller holds mtx and memMtx.  Always evicts safe unmapped non-cacheable
// memories; drains cacheable quarantine in batches down to the low watermark
// when forced or above quarantineBudget.
void collectEvictLocked(DeviceState* ds, std::vector<PendingFree>& freeOut, bool force) {
    const uint64_t safeBefore = ds->clock.safeBound();
    const size_t freeStart = freeOut.size();
    auto finish = [&]() {
        const uint64_t batch = uint64_t(freeOut.size() - freeStart);
        if (batch == 0) return;
        ds->stats.evictBatches.fetch_add(1, std::memory_order_relaxed);
        if (batch >= 2) ds->stats.evictMultiBatches.fetch_add(1, std::memory_order_relaxed);
        if (batch > ds->stats.evictMaxBatch.load(std::memory_order_relaxed))
            ds->stats.evictMaxBatch.store(batch, std::memory_order_relaxed);
    };

    // Pass 1: non-cacheable quarantine (separate list so normal allocations
    // never scan cacheable entries while a non-cacheable memory is pinned).
    if (!ds->nonCacheableQuarantine.empty()) {
        size_t i = 0;
        bool removed = false;
        while (i < ds->nonCacheableQuarantine.size()) {
            VkDeviceMemory h = ds->nonCacheableQuarantine[i];
            auto it = ds->mem.find(keyOf(h));
            if (it == ds->mem.end() || !it->second.quarantined) {
                ds->nonCacheableQuarantine[i] = VK_NULL_HANDLE;
                removed = true;
                ++i;
                continue;
            }
            if (it->second.stamp >= safeBefore) break;
            if (referencedByTracker(ds, h)) {
                ++i;
                continue;
            }
            evictOneLocked(ds, it, freeOut);
            ds->nonCacheableQuarantine[i] = VK_NULL_HANDLE;
            removed = true;
            ++i;
        }
        if (removed) {
            size_t kept = 0;
            for (VkDeviceMemory h : ds->nonCacheableQuarantine)
                if (h != VK_NULL_HANDLE) ds->nonCacheableQuarantine[kept++] = h;
            ds->nonCacheableQuarantine.resize(kept);
            ds->nonCacheableCount.store(uint32_t(kept), std::memory_order_relaxed);
        }
    }

    // Pass 2: cacheable quarantine (only on force, budget overflow, or dirty pool entries).
    const VkDeviceSize curQuarantine = ds->quarantineBytes.load(std::memory_order_relaxed);
    const VkDeviceSize budget = ds->cfg.quarantineBudget;
    const bool hasDirty = ds->dirtyPoolCount.load(std::memory_order_relaxed) != 0;
    bool budgetDrain = force || curQuarantine > budget;
    if (!budgetDrain && !hasDirty) {
        finish();
        return;
    }

    const VkDeviceSize targetBytes = force ? VkDeviceSize{0} : pressureDrainTarget(budget);
    if (!force && budgetDrain && curQuarantine <= pressureHardCeiling(budget)) {
        const VkDeviceSize minBatch = pressureMinBatch(budget);
        if (minBatch > 0) {
            const VkDeviceSize ready = safeQuarantineBytesUpToLocked(ds, safeBefore, minBatch);
            if (ready < minBatch) {
                if (ready > 0) ds->stats.evictSoftDeferred.fetch_add(1, std::memory_order_relaxed);
                budgetDrain = false;
                if (!hasDirty) {
                    finish();
                    return;
                }
            }
        }
    }

    size_t i = 0;
    bool removed = false;
    while (i < ds->quarantine.size()) {
        const bool drainingBudget =
            force ||
            (budgetDrain && ds->quarantineBytes.load(std::memory_order_relaxed) > targetBytes);
        if (!drainingBudget && ds->dirtyPoolCount.load(std::memory_order_relaxed) == 0) break;

        VkDeviceMemory h = ds->quarantine[i];
        auto it = ds->mem.find(keyOf(h));
        if (it == ds->mem.end() || !it->second.quarantined) {
            ds->quarantine[i] = VK_NULL_HANDLE;
            removed = true;
            ++i;
            continue;
        }
        const MemoryRec& rec = it->second;
        // Quarantine stamps only grow, so the first entry still in flight
        // means every later one is too.
        if (rec.stamp >= safeBefore) break;
        if (rec.cacheable && !drainingBudget) {
            ++i;
            continue;
        }
        if (referencedByTracker(ds, h)) {
            ++i;
            continue;
        }
        evictOneLocked(ds, it, freeOut);
        ds->quarantine[i] = VK_NULL_HANDLE;
        removed = true;
        ++i;
    }
    if (removed) {
        size_t kept = 0;
        for (size_t r = 0; r < ds->quarantine.size(); ++r)
            if (ds->quarantine[r] != VK_NULL_HANDLE) ds->quarantine[kept++] = ds->quarantine[r];
        ds->quarantine.resize(kept);
        ds->quarantineStale = 0;
    }
    finish();
}

bool needsEvictLocked(const DeviceState* ds) {
    return !ds->nonCacheableQuarantine.empty() ||
           ds->dirtyPoolCount.load(std::memory_order_relaxed) > 0 ||
           ds->quarantineBytes.load(std::memory_order_relaxed) > ds->cfg.quarantineBudget;
}

// Caller holds mtx and memMtx.
void holdLocked(DeviceState* ds, VkDeviceMemory memory, MemoryRec& rec, bool pool,
                std::vector<PendingFree>& freeOut) {
    rec.quarantined = true;
    rec.stamp = ds->clock.index();
    rec.inPool = pool;
    rec.dirtyPool = false;
    if (pool) {
        ds->quarantine.push_back(memory);
        PoolKey key{rec.typeIndex, rec.allocFlags, rec.priorityBits, rec.bdaAlignment, rec.size};
        ds->pools[key].push_back(memory);
    } else {
        rec.cacheable = false;
        ds->nonCacheableQuarantine.push_back(memory);
        ds->nonCacheableCount.store(uint32_t(ds->nonCacheableQuarantine.size()),
                                    std::memory_order_relaxed);
    }
    const VkDeviceSize held =
        ds->quarantineBytes.fetch_add(rec.size, std::memory_order_relaxed) + rec.size;
    ds->stats.memoryQuarantined++;
    if (held > ds->stats.peakQuarantine.load(std::memory_order_relaxed))
        ds->stats.peakQuarantine.store(held, std::memory_order_relaxed);
    if (needsEvictLocked(ds)) collectEvictLocked(ds, freeOut, false);
}

void setHostMapped(DeviceState* ds, VkDeviceMemory memory, bool mapped) {
    if (!ds->cfg.enabled || memory == VK_NULL_HANDLE) return;
    std::lock_guard<std::mutex> lk(ds->memMtx);
    auto it = ds->mem.find(keyOf(memory));
    if (it != ds->mem.end()) it->second.hostMapped = mapped;
}

} // namespace

// Caller holds memMtx.
void markSparseLocked(DeviceState* ds, VkDeviceMemory memory) {
    if (memory == VK_NULL_HANDLE) return;
    const uint64_t key = keyOf(memory);
    auto it = ds->mem.find(key);
    if (it != ds->mem.end()) {
        it->second.sparse = true;
    } else {
        MemoryRec rec;
        rec.handle = memory;
        rec.sparse = true;
        rec.cacheable = false;
        ds->mem[key] = rec;
    }
}

bool isCustomAllocMemory(DeviceState* ds, VkDeviceMemory memory) {
    if (memory == VK_NULL_HANDLE || ds->customAllocCount.load(std::memory_order_relaxed) == 0)
        return false;
    std::lock_guard<std::mutex> lk(ds->memMtx);
    auto it = ds->mem.find(keyOf(memory));
    return it != ds->mem.end() && it->second.customAlloc;
}

VkResult dAllocateMemory(DeviceState* ds, const VkMemoryAllocateInfo* info,
                         const VkAllocationCallbacks* alloc, VkDeviceMemory* out) {
    if (!ds->cfg.enabled) return ds->drv.AllocateMemory(ds->device, info, alloc, out);

    AllocParsed parsed = parseAlloc(info);
    // Pooled handles have no application allocation callbacks.
    const bool allowReuse = parsed.cacheable && (alloc == nullptr);
    VkDeviceMemory reused = VK_NULL_HANDLE;
    std::vector<PendingFree>& freeOut = freeScratch();
    freeOut.clear();
    std::vector<DeferredResDestroy> resReady;
    ds->stats.local().allocations.fetch_add(1, std::memory_order_relaxed);

    const bool mayHaveWork = ds->quarantineBytes.load(std::memory_order_relaxed) > 0 ||
                             ds->pendingReleaseCount.load(std::memory_order_relaxed) > 0 ||
                             ds->deferredDestroyCount.load(std::memory_order_relaxed) > 0 ||
                             ds->nonCacheableCount.load(std::memory_order_relaxed) > 0 ||
                             ds->dirtyPoolCount.load(std::memory_order_relaxed) > 0;
    if (mayHaveWork) {
        std::lock_guard<std::mutex> lk(ds->mtx);
        ds->clock.poll();
        sweepPendingReleasesLocked(ds);
        collectReadyResDestroysLocked(ds, resReady);
        bool needEvict = needsEvictLocked(ds);
        if (allowReuse || needEvict) {
            std::lock_guard<std::mutex> memLk(ds->memMtx);
            if (allowReuse) {
                PoolKey key{info->memoryTypeIndex, parsed.flags, parsed.priorityBits,
                            parsed.bdaAlignment, info->allocationSize};
                auto pit = ds->pools.find(key);
                if (pit != ds->pools.end()) {
                    auto& deq = pit->second;
                    const uint64_t safeBefore = ds->clock.safeBound();
                    for (size_t i = 0; i < deq.size();) {
                        VkDeviceMemory h = deq[i];
                        auto it = ds->mem.find(keyOf(h));
                        if (it == ds->mem.end() || !it->second.quarantined ||
                            !it->second.cacheable) {
                            if (it != ds->mem.end() && it->second.inPool) {
                                it->second.inPool = false;
                                needEvict = true;
                            }
                            deq.erase(deq.begin() + ptrdiff_t(i));
                            continue;
                        }
                        if (it->second.stamp >= safeBefore) break;
                        if (referencedByTracker(ds, h)) {
                            ++i;
                            continue;
                        }
                        deq.erase(deq.begin() + ptrdiff_t(i));
                        it->second.quarantined = false;
                        it->second.inPool = false;
                        ds->quarantineBytes.fetch_sub(it->second.size, std::memory_order_relaxed);
                        ds->stats.memoryReused++;
                        ds->stats.reusedBytes.fetch_add(it->second.size, std::memory_order_relaxed);
                        ds->quarantineStale++;
                        compactQuarantineLocked(ds);
                        reused = h;
                        break;
                    }
                    if (deq.empty() && ds->pools.size() > kPoolRetainKeys) ds->pools.erase(pit);
                }
            }
            if (needEvict) collectEvictLocked(ds, freeOut, false);
        }
    }
    destroyDeferredResources(ds, resReady);
    if (!freeOut.empty()) freePending(ds, freeOut);
    if (reused != VK_NULL_HANDLE) {
        *out = reused;
        return VK_SUCCESS;
    }

    VkResult r = ds->drv.AllocateMemory(ds->device, info, alloc, out);
    if (r == VK_ERROR_OUT_OF_DEVICE_MEMORY || r == VK_ERROR_OUT_OF_HOST_MEMORY) {
        ds->stats.oomRetries.fetch_add(1, std::memory_order_relaxed);
        freeOut.clear();
        resReady.clear();
        {
            std::lock_guard<std::mutex> lk(ds->mtx);
            ds->clock.poll();
            sweepPendingReleasesLocked(ds);
            collectReadyResDestroysLocked(ds, resReady);
            std::lock_guard<std::mutex> memLk(ds->memMtx);
            collectEvictLocked(ds, freeOut, true);
        }
        destroyDeferredResources(ds, resReady);
        if (!freeOut.empty()) {
            freePending(ds, freeOut);
            r = ds->drv.AllocateMemory(ds->device, info, alloc, out);
        }
    }
    if (r != VK_SUCCESS) return r;

    std::lock_guard<std::mutex> memLk(ds->memMtx);
    MemoryRec rec;
    rec.handle = *out;
    rec.size = info->allocationSize;
    rec.typeIndex = info->memoryTypeIndex;
    rec.allocFlags = parsed.flags;
    rec.priorityBits = parsed.priorityBits;
    rec.bdaAlignment = parsed.bdaAlignment;
    rec.customAlloc = (alloc != nullptr);
    rec.cacheable = parsed.cacheable && !parsed.dedicated && !rec.customAlloc;
    rec.hasAlloc = copyAlloc(alloc, &rec.alloc);
    if (!rec.cacheable) ds->stats.allocNonCacheable.fetch_add(1, std::memory_order_relaxed);
    if (rec.customAlloc) ds->customAllocCount.fetch_add(1, std::memory_order_relaxed);
    ds->mem[keyOf(*out)] = rec;
    return r;
}

VkResult dMapMemory(DeviceState* ds, VkDeviceMemory memory, VkDeviceSize offset, VkDeviceSize size,
                    VkMemoryMapFlags flags, void** ppData) {
    VkResult r = ds->drv.MapMemory(ds->device, memory, offset, size, flags, ppData);
    if (r == VK_SUCCESS) setHostMapped(ds, memory, true);
    return r;
}

void dUnmapMemory(DeviceState* ds, VkDeviceMemory memory) {
    setHostMapped(ds, memory, false);
    ds->drv.UnmapMemory(ds->device, memory);
}

#ifdef VK_KHR_map_memory2
VkResult dMapMemory2(DeviceState* ds, const VkMemoryMapInfoKHR* info, void** ppData,
                     bool preferKHR) {
#ifdef VK_VERSION_1_4
    PFN_vkMapMemory2KHR fn = pickCoreOrExt(ds->drv.MapMemory2, ds->drv.MapMemory2KHR, preferKHR);
#else
    (void)preferKHR;
    PFN_vkMapMemory2KHR fn = ds->drv.MapMemory2KHR;
#endif
    if (!fn) return VK_ERROR_FEATURE_NOT_PRESENT;
    VkResult r = fn(ds->device, info, ppData);
    if (r == VK_SUCCESS && info) setHostMapped(ds, info->memory, true);
    return r;
}

VkResult dUnmapMemory2(DeviceState* ds, const VkMemoryUnmapInfoKHR* info, bool preferKHR) {
#ifdef VK_VERSION_1_4
    PFN_vkUnmapMemory2KHR fn =
        pickCoreOrExt(ds->drv.UnmapMemory2, ds->drv.UnmapMemory2KHR, preferKHR);
#else
    (void)preferKHR;
    PFN_vkUnmapMemory2KHR fn = ds->drv.UnmapMemory2KHR;
#endif
    if (!fn) return VK_ERROR_FEATURE_NOT_PRESENT;
    VkResult r = fn(ds->device, info);
    if (r == VK_SUCCESS && info) setHostMapped(ds, info->memory, false);
    return r;
}
#endif

#ifdef VK_EXT_pageable_device_local_memory
void dSetDeviceMemoryPriorityEXT(DeviceState* ds, VkDeviceMemory memory, float priority) {
    if (!ds->drv.SetDeviceMemoryPriorityEXT) return;
    ds->drv.SetDeviceMemoryPriorityEXT(ds->device, memory, priority);
    if (!ds->cfg.enabled || memory == VK_NULL_HANDLE) return;
    std::lock_guard<std::mutex> lk(ds->memMtx);
    auto it = ds->mem.find(keyOf(memory));
    if (it != ds->mem.end() && !it->second.quarantined)
        it->second.priorityBits = priorityToBits(priority);
}
#endif

void dFreeMemory(DeviceState* ds, VkDeviceMemory memory, const VkAllocationCallbacks* alloc) {
    if (memory == VK_NULL_HANDLE) return;
    if (!ds->cfg.enabled) {
        ds->drv.FreeMemory(ds->device, memory, alloc);
        return;
    }
    ds->stats.local().frees.fetch_add(1, std::memory_order_relaxed);

    // Fast path for non-sparse, unreferenced frees: bypass ds->mtx and clock.poll().
    // For sparse/mapped memories left host-mapped, unmap before quarantining.
    bool freeNow = false;
    bool needUnmap = false;
    {
        std::lock_guard<std::mutex> memLk(ds->memMtx);
        auto it = ds->mem.find(keyOf(memory));
        const bool mapped = referencedByTracker(ds, memory);
        if (it == ds->mem.end()) {
            if (!mapped) freeNow = true;
        } else if (!it->second.sparse && !mapped) {
            if (it->second.customAlloc)
                ds->customAllocCount.fetch_sub(1, std::memory_order_relaxed);
            ds->mem.erase(it);
            freeNow = true;
        } else if (it->second.hostMapped) {
            needUnmap = true;
            it->second.hostMapped = false;
        }
    }
    if (freeNow) {
        ds->drv.FreeMemory(ds->device, memory, alloc);
        return;
    }
    if (needUnmap && ds->drv.UnmapMemory) ds->drv.UnmapMemory(ds->device, memory);

    std::vector<PendingFree>& freeOut = freeScratch();
    freeOut.clear();
    std::vector<DeferredResDestroy> resReady;
    {
        std::lock_guard<std::mutex> lk(ds->mtx);
        ds->clock.poll();
        sweepPendingReleasesLocked(ds);
        collectReadyResDestroysLocked(ds, resReady);
        std::lock_guard<std::mutex> memLk(ds->memMtx);
        auto it = ds->mem.find(keyOf(memory));
        const bool mapped = referencedByTracker(ds, memory);
        if (it == ds->mem.end()) {
            if (!mapped) {
                pushFree(freeOut, memory, alloc);
            } else {
                MemoryRec& stored = ds->mem[keyOf(memory)];
                stored.handle = memory;
                stored.sparse = true;
                stored.cacheable = false;
                stored.customAlloc = (alloc != nullptr);
                stored.hasAlloc = copyAlloc(alloc, &stored.alloc);
                if (stored.customAlloc)
                    ds->customAllocCount.fetch_add(1, std::memory_order_relaxed);
                holdLocked(ds, memory, stored, false, freeOut);
            }
        } else {
            MemoryRec& rec = it->second;
            const bool canPool = rec.sparse && rec.cacheable && (alloc == nullptr);
            if (!canPool && !mapped) {
                if (rec.customAlloc) ds->customAllocCount.fetch_sub(1, std::memory_order_relaxed);
                pushFree(freeOut, memory, alloc);
                ds->mem.erase(it);
            } else {
                if (alloc != nullptr) rec.hasAlloc = copyAlloc(alloc, &rec.alloc);
                holdLocked(ds, memory, rec, canPool, freeOut);
            }
        }
    }
    destroyDeferredResources(ds, resReady);
    freePending(ds, freeOut);
}

void deviceWaitIdle(DeviceState* ds) {
    if (!ds || !ds->cfg.enabled) return;
    std::vector<PendingFree>& freeOut = freeScratch();
    freeOut.clear();
    std::vector<DeferredResDestroy> resReady;
    {
        std::lock_guard<std::mutex> lk(ds->mtx);
        ds->clock.allIdle();
        releaseAllPendingLocked(ds);
        collectReadyResDestroysLocked(ds, resReady);
        std::lock_guard<std::mutex> memLk(ds->memMtx);
        collectEvictLocked(ds, freeOut, false);
    }
    destroyDeferredResources(ds, resReady);
    freePending(ds, freeOut);
}

void deviceQueueWaitIdle(DeviceState* ds, int clockSlot) {
    if (!ds || !ds->cfg.enabled) return;
    std::vector<PendingFree>& freeOut = freeScratch();
    freeOut.clear();
    std::vector<DeferredResDestroy> resReady;
    {
        std::lock_guard<std::mutex> lk(ds->mtx);
        ds->clock.queueIdle(clockSlot);
        releasePendingForQueueLocked(ds, clockSlot);
        collectReadyResDestroysLocked(ds, resReady);
        if (needsEvictLocked(ds)) {
            std::lock_guard<std::mutex> memLk(ds->memMtx);
            collectEvictLocked(ds, freeOut, false);
        }
    }
    destroyDeferredResources(ds, resReady);
    freePending(ds, freeOut);
}

} // namespace sdelay
