// sd_resource.cpp -- sparse images and buffers, trackers, resurrection cache.
#include "sd_device.h"

#include <algorithm>
#include <cstring>
#include <iterator>
#include <memory>
#include <vector>

#include "sd_internal.h"
#include "sd_util.h"

namespace sdelay {
namespace {

// Capture-replay handles cannot be held across destroy+recreate without failing
// with VK_ERROR_INVALID_OPAQUE_CAPTURE_ADDRESS.
bool identityIsObservable(const VkImageCreateInfo* ci) {
    return (ci->flags & VK_IMAGE_CREATE_DESCRIPTOR_BUFFER_CAPTURE_REPLAY_BIT_EXT) != 0;
}

bool identityIsObservable(const VkBufferCreateInfo* ci) {
    const VkBufferCreateFlags mask = VK_BUFFER_CREATE_DEVICE_ADDRESS_CAPTURE_REPLAY_BIT |
                                     VK_BUFFER_CREATE_DESCRIPTOR_BUFFER_CAPTURE_REPLAY_BIT_EXT;
    return (ci->flags & mask) != 0;
}

// Per Vulkan spec, queueFamilyIndexCount/pQueueFamilyIndices are ignored unless
// sharingMode is VK_SHARING_MODE_CONCURRENT.
void copyQueueFamilies(VkSharingMode mode, uint32_t count, const uint32_t* indices,
                       uint32_t* storedCount, std::vector<uint32_t>& out) {
    if (mode == VK_SHARING_MODE_CONCURRENT && count && indices) {
        out.assign(indices, indices + count);
    } else {
        *storedCount = 0;
    }
}

ImageDesc makeImageDesc(const VkImageCreateInfo* ci) {
    ImageDesc d;
    d.ci = *ci;
    d.ci.pNext = nullptr;
    d.ci.pQueueFamilyIndices = nullptr;
    bool pNextCacheable = true;
    for (const VkBaseInStructure* p = static_cast<const VkBaseInStructure*>(ci->pNext); p;
         p = p->pNext) {
        if (p->sType == VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO) {
            const auto* fl = reinterpret_cast<const VkImageFormatListCreateInfo*>(p);
            if (fl->viewFormatCount && fl->pViewFormats) {
                d.viewFormats.assign(fl->pViewFormats, fl->pViewFormats + fl->viewFormatCount);
                std::sort(d.viewFormats.begin(), d.viewFormats.end());
                d.viewFormats.erase(std::unique(d.viewFormats.begin(), d.viewFormats.end()),
                                    d.viewFormats.end());
            }
#ifdef VK_EXT_image_compression_control
        } else if (p->sType == VK_STRUCTURE_TYPE_IMAGE_COMPRESSION_CONTROL_EXT) {
            const auto* cc = reinterpret_cast<const VkImageCompressionControlEXT*>(p);
            d.hasCompressionControl = true;
            d.compressionFlags = cc->flags;
            if (cc->compressionControlPlaneCount && cc->pFixedRateFlags) {
                d.compressionFixedRateFlags.assign(
                    cc->pFixedRateFlags, cc->pFixedRateFlags + cc->compressionControlPlaneCount);
            }
#endif
        } else {
            pNextCacheable = false;
        }
    }
    // A resurrected image keeps its last layout, so only UNDEFINED is safe.
    d.cacheable = pNextCacheable && (ci->initialLayout == VK_IMAGE_LAYOUT_UNDEFINED) &&
                  !identityIsObservable(ci);
    copyQueueFamilies(ci->sharingMode, ci->queueFamilyIndexCount, ci->pQueueFamilyIndices,
                      &d.ci.queueFamilyIndexCount, d.queueFamilies);
    // Hash explicit fields rather than struct bytes to skip padding garbage.
    const uint32_t key[15] = {uint32_t(ci->flags),
                              uint32_t(ci->imageType),
                              uint32_t(ci->format),
                              ci->extent.width,
                              ci->extent.height,
                              ci->extent.depth,
                              ci->mipLevels,
                              ci->arrayLayers,
                              uint32_t(ci->samples),
                              uint32_t(ci->tiling),
                              uint32_t(ci->usage),
                              uint32_t(ci->sharingMode),
                              uint32_t(ci->initialLayout),
                              uint32_t(d.hasCompressionControl ? 1u : 0u),
                              d.compressionFlags};
    uint64_t h = hashBytes(1469598103934665603ull, key, sizeof(key));
    if (!d.queueFamilies.empty())
        h = hashBytes(h, d.queueFamilies.data(), d.queueFamilies.size() * sizeof(uint32_t));
    if (!d.viewFormats.empty())
        h = hashBytes(h, d.viewFormats.data(), d.viewFormats.size() * sizeof(VkFormat));
    if (!d.compressionFixedRateFlags.empty()) {
        h = hashBytes(h, d.compressionFixedRateFlags.data(),
                      d.compressionFixedRateFlags.size() * sizeof(uint32_t));
    }
    d.hash = h;
    return d;
}

bool sameImage(const ImageDesc& a, const ImageDesc& b) {
    const VkImageCreateInfo& x = a.ci;
    const VkImageCreateInfo& y = b.ci;
    if (x.flags != y.flags || x.imageType != y.imageType || x.format != y.format) return false;
    if (memcmp(&x.extent, &y.extent, sizeof(VkExtent3D)) != 0) return false;
    if (x.mipLevels != y.mipLevels || x.arrayLayers != y.arrayLayers || x.samples != y.samples ||
        x.tiling != y.tiling || x.usage != y.usage || x.sharingMode != y.sharingMode ||
        x.initialLayout != y.initialLayout) {
        return false;
    }
    if (a.hasCompressionControl != b.hasCompressionControl ||
        a.compressionFlags != b.compressionFlags ||
        a.compressionFixedRateFlags != b.compressionFixedRateFlags) {
        return false;
    }
    if (a.viewFormats != b.viewFormats) return false;
    return a.queueFamilies == b.queueFamilies;
}

BufferDesc makeBufferDesc(const VkBufferCreateInfo* ci) {
    BufferDesc d;
    d.ci = *ci;
    d.ci.pNext = nullptr;
    d.ci.pQueueFamilyIndices = nullptr;
    bool pNextCacheable = true;
    for (const VkBaseInStructure* p = static_cast<const VkBaseInStructure*>(ci->pNext); p;
         p = p->pNext) {
#ifdef VK_VALVE_buffer_device_address_allocation_alignment
        if (p->sType == VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_ALIGNMENT_ALLOCATE_INFO_VALVE) {
            d.bdaAlignment =
                reinterpret_cast<const VkBufferDeviceAddressAlignmentAllocateInfoVALVE*>(p)
                    ->alignment;
        } else
#endif
        {
            pNextCacheable = false;
        }
    }
    d.cacheable = pNextCacheable && !identityIsObservable(ci);
    copyQueueFamilies(ci->sharingMode, ci->queueFamilyIndexCount, ci->pQueueFamilyIndices,
                      &d.ci.queueFamilyIndexCount, d.queueFamilies);
    const uint32_t key[6] = {uint32_t(ci->flags),       uint32_t(ci->size),
                             uint32_t(ci->size >> 32),  uint32_t(ci->usage),
                             uint32_t(ci->sharingMode), d.bdaAlignment};
    uint64_t h = hashBytes(1469598103934665603ull, key, sizeof(key));
    if (!d.queueFamilies.empty())
        h = hashBytes(h, d.queueFamilies.data(), d.queueFamilies.size() * sizeof(uint32_t));
    d.hash = h;
    return d;
}

bool sameBuffer(const BufferDesc& a, const BufferDesc& b) {
    const VkBufferCreateInfo& x = a.ci;
    const VkBufferCreateInfo& y = b.ci;
    if (x.flags != y.flags || x.size != y.size || x.usage != y.usage ||
        x.sharingMode != y.sharingMode || a.bdaAlignment != b.bdaAlignment) {
        return false;
    }
    return a.queueFamilies == b.queueFamilies;
}

void destroyEvicted(DeviceState* ds, const std::vector<CachedRes>& evicted) {
    for (const auto& c : evicted) {
        if (c.isImage && c.image != VK_NULL_HANDLE)
            ds->drv.DestroyImage(ds->device, c.image, nullptr);
        else if (!c.isImage && c.buffer != VK_NULL_HANDLE)
            ds->drv.DestroyBuffer(ds->device, c.buffer, nullptr);
    }
}

bool cacheFifoEntryLive(const DeviceState* ds, size_t slot, uint64_t seq) {
    if (slot >= ds->cache.size()) return false;
    const CachedRes& c = ds->cache[slot];
    return c.seq == seq && (c.image != VK_NULL_HANDLE || c.buffer != VK_NULL_HANDLE);
}

void trimCacheFifoLocked(DeviceState* ds) {
    while (!ds->cacheFifo.empty()) {
        const auto [slot, seq] = ds->cacheFifo.front();
        if (cacheFifoEntryLive(ds, slot, seq)) break;
        ds->cacheFifo.pop_front();
    }
    const size_t limit = size_t(ds->cfg.resourceCacheMax) * 2 + 64;
    if (ds->cacheFifo.size() <= limit) return;
    std::deque<std::pair<size_t, uint64_t>> live;
    std::copy_if(
        ds->cacheFifo.begin(), ds->cacheFifo.end(), std::back_inserter(live),
        [ds](const auto& entry) { return cacheFifoEntryLive(ds, entry.first, entry.second); });
    ds->cacheFifo.swap(live);
}

// Retires an unmapped resource into the cache with FIFO eviction capped at
// resourceCacheMax.  Returns false if caching is disabled.
bool cacheRetireLocked(DeviceState* ds, CachedRes& e, std::vector<CachedRes>& evicted) {
    if (ds->cfg.resourceCacheMax == 0) return false;

    const size_t live = ds->cache.size() - ds->cacheFree.size();
    if (live >= ds->cfg.resourceCacheMax) {
        size_t victim = ds->cache.size();
        while (!ds->cacheFifo.empty()) {
            const auto [slot, seq] = ds->cacheFifo.front();
            ds->cacheFifo.pop_front();
            if (!cacheFifoEntryLive(ds, slot, seq)) continue;
            victim = slot;
            break;
        }
        if (victim == ds->cache.size()) return false;

        CachedRes& c = ds->cache[victim];
        const uint64_t hash = c.isImage ? c.imageDesc.hash : c.bufferDesc.hash;
        auto range = ds->cacheIndex.equal_range(hash);
        for (auto it = range.first; it != range.second; ++it) {
            if (it->second != victim) continue;
            ds->cacheIndex.erase(it);
            break;
        }
        evicted.push_back(std::move(c));
        c = CachedRes{};
        ds->cacheFree.push_back(victim);
    }

    trimCacheFifoLocked(ds);
    e.seq = ++ds->nextCacheSeq;
    size_t slot;
    if (!ds->cacheFree.empty()) {
        slot = ds->cacheFree.back();
        ds->cacheFree.pop_back();
        ds->cache[slot] = std::move(e);
    } else {
        slot = ds->cache.size();
        ds->cache.push_back(std::move(e));
    }
    const CachedRes& stored = ds->cache[slot];
    ds->cacheIndex.emplace(stored.isImage ? stored.imageDesc.hash : stored.bufferDesc.hash, slot);
    ds->cacheFifo.emplace_back(slot, stored.seq);
    ds->stats.resourcesDestroyDeferred++;
    return true;
}

} // namespace

void collectReadyResDestroysLocked(DeviceState* ds, std::vector<DeferredResDestroy>& out) {
    if (ds->deferredResDestroys.empty()) return;
    size_t kept = 0;
    for (size_t i = 0; i < ds->deferredResDestroys.size(); ++i) {
        const DeferredResDestroy& d = ds->deferredResDestroys[i];
        const bool busy = d.isImage ? (ds->releaseBusyImages.count(keyOf(d.image)) != 0)
                                    : (ds->releaseBusyBuffers.count(keyOf(d.buffer)) != 0);
        if (busy) {
            if (kept != i) ds->deferredResDestroys[kept] = d;
            ++kept;
        } else {
            out.push_back(d);
        }
    }
    ds->deferredResDestroys.resize(kept);
    ds->deferredDestroyCount.store(uint32_t(kept), std::memory_order_relaxed);
}

void destroyDeferredResources(DeviceState* ds, std::vector<DeferredResDestroy>& ready) {
    if (ready.empty()) return;
    for (const DeferredResDestroy& d : ready) {
        const VkAllocationCallbacks* alloc = d.hasAlloc ? &d.alloc : nullptr;
        if (d.isImage && d.image != VK_NULL_HANDLE)
            ds->drv.DestroyImage(ds->device, d.image, alloc);
        else if (!d.isImage && d.buffer != VK_NULL_HANDLE)
            ds->drv.DestroyBuffer(ds->device, d.buffer, alloc);
    }
    ready.clear();
}

Tracker* bufferTracker(DeviceState* ds, VkBuffer buffer) {
    auto it = ds->bufferTrackers.find(keyOf(buffer));
    if (it != ds->bufferTrackers.end()) return it->second.get();
    auto dit = ds->buffers.find(keyOf(buffer));
    if (dit == ds->buffers.end()) {
        ds->stats.trackerMissing++;
        return nullptr;
    }
    auto t = std::make_unique<Tracker>();
    t->id = ++ds->nextTrackerId;
    t->deferUnbind = ds->cfg.deferUnbind;
    t->setSink(ds);
    const VkDeviceSize trackSize = dit->second.memSize ? dit->second.memSize : dit->second.ci.size;
    t->initBuffer(buffer, trackSize, dit->second.alignment);
    Tracker* raw = t.get();
    {
        std::unique_lock<std::shared_mutex> tlk(ds->trackerMtx);
        ds->bufferTrackers[keyOf(buffer)] = std::move(t);
    }
    ds->trackerById[raw->id] = raw;
    return raw;
}

Tracker* imageTracker(DeviceState* ds, VkImage image) {
    auto it = ds->imageTrackers.find(keyOf(image));
    if (it != ds->imageTrackers.end()) return it->second.get();
    auto dit = ds->images.find(keyOf(image));
    if (dit == ds->images.end()) {
        ds->stats.trackerMissing++;
        return nullptr;
    }
    const ImageDesc& d = dit->second;
    auto t = std::make_unique<Tracker>();
    t->id = ++ds->nextTrackerId;
    t->deferUnbind = ds->cfg.deferUnbind;
    t->setSink(ds);
    t->initImage(image, d.ci.extent, d.ci.mipLevels, d.ci.arrayLayers, d.gran, d.aspectMask,
                 d.trackable, d.tileByteSize);
    Tracker* raw = t.get();
    {
        std::unique_lock<std::shared_mutex> tlk(ds->trackerMtx);
        ds->imageTrackers[keyOf(image)] = std::move(t);
    }
    ds->trackerById[raw->id] = raw;
    return raw;
}

// Returns true while the resource still maps memory; such handles are destroyed
// outright instead of cached with stale driver bindings.
bool dropTracker(DeviceState* ds, uint64_t handle, bool isImage) {
    std::unique_ptr<Tracker> owned;
    {
        std::unique_lock<std::shared_mutex> tlk(ds->trackerMtx);
        auto& map = isImage ? ds->imageTrackers : ds->bufferTrackers;
        auto it = map.find(handle);
        if (it == map.end()) return false;
        owned = std::move(it->second);
        map.erase(it);
    }
    const uint64_t id = owned->id;
    ds->trackerById.erase(id);
    bool mapped = false;
    VkDeviceSize trackerRetained = 0;
    {
        std::lock_guard<SpinLock> tlk(owned->mtx);
        mapped = owned->hasLivePages();
        trackerRetained = owned->retainedBytes;
        owned->releaseMemRefs();
    }
    owned.reset();

    // Dead entries for this id, if any, are lazily pruned by release/compaction.
    if (trackerRetained == 0) return mapped;

    ds->retainedBytes = subSat(ds->retainedBytes, trackerRetained);
    ds->retainedBytesAtomic.store(ds->retainedBytes, std::memory_order_relaxed);

    size_t kept = 0;
    for (size_t i = 0; i < ds->retained.size(); ++i) {
        if (ds->retained[i].trackerId == id) continue;
        if (kept != i) ds->retained[kept] = ds->retained[i];
        ++kept;
    }
    if (kept != ds->retained.size()) ds->retained.resize(kept);
    return mapped;
}

VkResult dCreateImage(DeviceState* ds, const VkImageCreateInfo* ci,
                      const VkAllocationCallbacks* alloc, VkImage* out) {
    const VkImageCreateFlags sparseMask = VK_IMAGE_CREATE_SPARSE_BINDING_BIT |
                                          VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT |
                                          VK_IMAGE_CREATE_SPARSE_ALIASED_BIT;
    if (!ds->cfg.enabled || !ci || (ci->flags & sparseMask) == 0)
        return ds->drv.CreateImage(ds->device, ci, alloc, out);

    ImageDesc desc = makeImageDesc(ci);
    if (ds->cfg.resourceCache && desc.cacheable && alloc == nullptr) {
        std::lock_guard<std::mutex> lk(ds->mtx);
        auto range = ds->cacheIndex.equal_range(desc.hash);
        for (auto it = range.first; it != range.second; ++it) {
            CachedRes& c = ds->cache[it->second];
            if (!c.isImage || c.image == VK_NULL_HANDLE) continue;
            if (!sameImage(c.imageDesc, desc)) continue;
            VkImage hit = c.image;
            const size_t slot = it->second;
            ds->images[keyOf(hit)] = std::move(c.imageDesc);
            ds->stats.resourceCreates++;
            ds->stats.resourcesResurrected++;
            c = CachedRes{};
            ds->cacheIndex.erase(it);
            ds->cacheFree.push_back(slot);
            *out = hit;
            return VK_SUCCESS;
        }
    }

    VkResult r = ds->drv.CreateImage(ds->device, ci, alloc, out);
    if (r != VK_SUCCESS) return r;

    // Only single-aspect resident images are tile-tracked; others stay identity-only.
    if (ci->flags & VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT) {
        if (ds->drv.GetImageMemoryRequirements) {
            VkMemoryRequirements memReq{};
            ds->drv.GetImageMemoryRequirements(ds->device, *out, &memReq);
            if (memReq.alignment != 0) desc.tileByteSize = memReq.alignment;
        }
        uint32_t count = 0;
        ds->drv.GetImageSparseMemoryRequirements(ds->device, *out, &count, nullptr);
        if (count) {
            constexpr uint32_t kStackReqs = 4;
            VkSparseImageMemoryRequirements stackReqs[kStackReqs];
            std::vector<VkSparseImageMemoryRequirements> heapReqs;
            VkSparseImageMemoryRequirements* reqs = stackReqs;
            if (count > kStackReqs) {
                heapReqs.resize(count);
                reqs = heapReqs.data();
            }
            ds->drv.GetImageSparseMemoryRequirements(ds->device, *out, &count, reqs);
            uint32_t aspectEntries = 0;
            for (uint32_t i = 0; i < count; ++i) {
                if (reqs[i].formatProperties.aspectMask & VK_IMAGE_ASPECT_METADATA_BIT) continue;
                aspectEntries++;
                if (aspectEntries == 1) {
                    desc.gran = reqs[i].formatProperties.imageGranularity;
                    desc.aspectMask = reqs[i].formatProperties.aspectMask;
                }
            }
            desc.trackable = (aspectEntries == 1) && desc.gran.width > 0 && desc.gran.height > 0 &&
                             desc.gran.depth > 0;
        }
    }

    std::lock_guard<std::mutex> lk(ds->mtx);
    ds->images[keyOf(*out)] = std::move(desc);
    ds->stats.resourceCreates++;
    return r;
}

void dDestroyImage(DeviceState* ds, VkImage image, const VkAllocationCallbacks* alloc) {
    if (image == VK_NULL_HANDLE) return;
    if (!ds->cfg.enabled) {
        ds->drv.DestroyImage(ds->device, image, alloc);
        return;
    }
    bool destroyNow = true;
    std::vector<CachedRes> evicted;
    std::vector<DeferredResDestroy> resReady;
    {
        bool found = false;
        bool mapped = false;
        ImageDesc desc;
        std::lock_guard<std::mutex> lk(ds->mtx);
        sweepPendingReleasesLocked(ds);
        collectReadyResDestroysLocked(ds, resReady);
        auto it = ds->images.find(keyOf(image));
        if (it != ds->images.end()) {
            found = true;
            ds->stats.resourceDestroys++;
            desc = std::move(it->second);
            ds->images.erase(it);
            mapped = dropTracker(ds, keyOf(image), true);
        }
        if (ds->releaseBusyImages.count(keyOf(image)) != 0) {
            // An in-flight releaseRetained bind still references this image.
            DeferredResDestroy d;
            d.isImage = true;
            d.image = image;
            d.hasAlloc = copyAlloc(alloc, &d.alloc);
            ds->deferredResDestroys.push_back(d);
            ds->deferredDestroyCount.store(uint32_t(ds->deferredResDestroys.size()),
                                           std::memory_order_relaxed);
            destroyNow = false;
        } else if (found && !mapped && alloc == nullptr && ds->cfg.resourceCache &&
                   desc.cacheable) {
            CachedRes e;
            e.isImage = true;
            e.image = image;
            e.imageDesc = std::move(desc);
            if (cacheRetireLocked(ds, e, evicted)) destroyNow = false;
        }
    }
    destroyDeferredResources(ds, resReady);
    destroyEvicted(ds, evicted);
    if (destroyNow) ds->drv.DestroyImage(ds->device, image, alloc);
}

VkResult dCreateBuffer(DeviceState* ds, const VkBufferCreateInfo* ci,
                       const VkAllocationCallbacks* alloc, VkBuffer* out) {
    const VkBufferCreateFlags sparseMask = VK_BUFFER_CREATE_SPARSE_BINDING_BIT |
                                           VK_BUFFER_CREATE_SPARSE_RESIDENCY_BIT |
                                           VK_BUFFER_CREATE_SPARSE_ALIASED_BIT;
    if (!ds->cfg.enabled || !ci || (ci->flags & sparseMask) == 0)
        return ds->drv.CreateBuffer(ds->device, ci, alloc, out);

    BufferDesc desc = makeBufferDesc(ci);
    if (ds->cfg.resourceCache && desc.cacheable && alloc == nullptr) {
        std::lock_guard<std::mutex> lk(ds->mtx);
        auto range = ds->cacheIndex.equal_range(desc.hash);
        for (auto it = range.first; it != range.second; ++it) {
            CachedRes& c = ds->cache[it->second];
            if (c.isImage || c.buffer == VK_NULL_HANDLE) continue;
            if (!sameBuffer(c.bufferDesc, desc)) continue;
            VkBuffer hit = c.buffer;
            const size_t slot = it->second;
            ds->buffers[keyOf(hit)] = std::move(c.bufferDesc);
            ds->stats.resourceCreates++;
            ds->stats.resourcesResurrected++;
            c = CachedRes{};
            ds->cacheIndex.erase(it);
            ds->cacheFree.push_back(slot);
            *out = hit;
            return VK_SUCCESS;
        }
    }

    VkResult r = ds->drv.CreateBuffer(ds->device, ci, alloc, out);
    if (r != VK_SUCCESS) return r;

    desc.memSize = ci->size;
    if (ds->drv.GetBufferMemoryRequirements) {
        VkMemoryRequirements req{};
        ds->drv.GetBufferMemoryRequirements(ds->device, *out, &req);
        if (req.alignment != 0) desc.alignment = req.alignment;
        if (req.size > desc.memSize) desc.memSize = req.size;
    }

    std::lock_guard<std::mutex> lk(ds->mtx);
    ds->buffers[keyOf(*out)] = std::move(desc);
    ds->stats.resourceCreates++;
    return r;
}

void dDestroyBuffer(DeviceState* ds, VkBuffer buffer, const VkAllocationCallbacks* alloc) {
    if (buffer == VK_NULL_HANDLE) return;
    if (!ds->cfg.enabled) {
        ds->drv.DestroyBuffer(ds->device, buffer, alloc);
        return;
    }
    bool destroyNow = true;
    std::vector<CachedRes> evicted;
    std::vector<DeferredResDestroy> resReady;
    {
        bool found = false;
        bool mapped = false;
        BufferDesc desc;
        std::lock_guard<std::mutex> lk(ds->mtx);
        sweepPendingReleasesLocked(ds);
        collectReadyResDestroysLocked(ds, resReady);
        auto it = ds->buffers.find(keyOf(buffer));
        if (it != ds->buffers.end()) {
            found = true;
            ds->stats.resourceDestroys++;
            desc = std::move(it->second);
            ds->buffers.erase(it);
            mapped = dropTracker(ds, keyOf(buffer), false);
        }
        if (ds->releaseBusyBuffers.count(keyOf(buffer)) != 0) {
            // An in-flight releaseRetained bind still references this buffer.
            DeferredResDestroy d;
            d.isImage = false;
            d.buffer = buffer;
            d.hasAlloc = copyAlloc(alloc, &d.alloc);
            ds->deferredResDestroys.push_back(d);
            ds->deferredDestroyCount.store(uint32_t(ds->deferredResDestroys.size()),
                                           std::memory_order_relaxed);
            destroyNow = false;
        } else if (found && !mapped && alloc == nullptr && ds->cfg.resourceCache &&
                   desc.cacheable) {
            CachedRes e;
            e.isImage = false;
            e.buffer = buffer;
            e.bufferDesc = std::move(desc);
            if (cacheRetireLocked(ds, e, evicted)) destroyNow = false;
        }
    }
    destroyDeferredResources(ds, resReady);
    destroyEvicted(ds, evicted);
    if (destroyNow) ds->drv.DestroyBuffer(ds->device, buffer, alloc);
}

} // namespace sdelay
