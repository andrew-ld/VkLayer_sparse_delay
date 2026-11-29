// sd_bind.cpp -- vkQueueBindSparse: filtering, deferred unbinds, fence-gated release.
#include "sd_device.h"

#include <algorithm>
#include <cstdint>
#include <mutex>
#include <shared_mutex>
#include <vector>

#include "sd_internal.h"
#include "sd_util.h"

namespace sdelay {
namespace {

struct BufGroup {
    VkBuffer buffer = VK_NULL_HANDLE;
    uint32_t first = 0;
    uint32_t count = 0;
};

struct ImgGroup {
    VkImage image = VK_NULL_HANDLE;
    uint32_t first = 0;
    uint32_t count = 0;
};

struct TouchedTracker {
    uint64_t trackerId = 0;
    VkDeviceSize prevRetained = 0;
};

struct Scratch {
    std::vector<VkBindSparseInfo> infos;
    std::vector<VkSparseBufferMemoryBindInfo> bufferInfos;
    std::vector<VkSparseMemoryBind> bufferBinds;
    std::vector<VkSparseImageMemoryBindInfo> imageInfos;
    std::vector<VkSparseImageMemoryBind> imageBinds;
    std::vector<Tracker*> bufTrackers;
    std::vector<Tracker*> imgTrackers;
    std::vector<Tracker*> opaqueTrackers;
    std::vector<RetainEvent> retains;
    std::vector<TouchedTracker> touchedTrackers;
    uint64_t lastTouchedId = 0;
    int64_t retainedDelta = 0;
    uint64_t filtered = 0;

    void clear() {
        infos.clear();
        bufferInfos.clear();
        bufferBinds.clear();
        imageInfos.clear();
        imageBinds.clear();
        bufTrackers.clear();
        imgTrackers.clear();
        opaqueTrackers.clear();
        retains.clear();
        touchedTrackers.clear();
        lastTouchedId = 0;
        retainedDelta = 0;
        filtered = 0;
    }
};

Scratch& tls() {
    static thread_local Scratch s;
    return s;
}

struct ReleaseScratch {
    std::vector<VkSparseMemoryBind> bufferBinds;
    std::vector<VkSparseImageMemoryBind> imageBinds;
    std::vector<BufGroup> bufferGroups;
    std::vector<ImgGroup> imageGroups;
    std::vector<VkSparseBufferMemoryBindInfo> bufferInfos;
    std::vector<VkSparseImageMemoryBindInfo> imageInfos;
    std::vector<uint64_t> memKeys;
    std::vector<uint64_t> bufferKeys;
    std::vector<uint64_t> imageKeys;
    std::vector<uint64_t> trackerIds;
    SmallIdSet seenMems;
    SmallIdSet seenBufs;
    SmallIdSet seenImgs;
    SmallIdSet seenTrackers;

    void clear() {
        bufferBinds.clear();
        imageBinds.clear();
        bufferGroups.clear();
        imageGroups.clear();
        bufferInfos.clear();
        imageInfos.clear();
        memKeys.clear();
        bufferKeys.clear();
        imageKeys.clear();
        trackerIds.clear();
        seenMems.clear();
        seenBufs.clear();
        seenImgs.clear();
        seenTrackers.clear();
    }
};

ReleaseScratch& releaseTls() {
    static thread_local ReleaseScratch r;
    return r;
}

void addBusyHandlesLocked(std::unordered_map<uint64_t, uint32_t>& map,
                          const std::vector<uint64_t>& keys) {
    for (uint64_t k : keys)
        map[k]++;
}

void subBusyHandlesLocked(std::unordered_map<uint64_t, uint32_t>& map,
                          const std::vector<uint64_t>& keys) {
    for (uint64_t k : keys) {
        auto it = map.find(k);
        if (it != map.end() && --it->second == 0) map.erase(it);
    }
}

void syncReleaseBusyCountLocked(DeviceState* ds, uint32_t extra = 0) {
    const uint32_t busy = uint32_t(ds->releaseBusyBuffers.size() + ds->releaseBusyImages.size()) +
                          ds->activeReleaseSubmits + extra;
    ds->releaseBusyCount.store(busy, std::memory_order_release);
}

void recyclePendingReleaseLocked(DeviceState* ds, PendingRelease& pr) {
    constexpr size_t kMaxFreePending = 64;
    if (ds->freePendingReleases.size() >= kMaxFreePending) return;
    pr.fence = VK_NULL_HANDLE;
    pr.queueSlot = -1;
    pr.stamp = 0;
    pr.fenceSignaled = false;
    pr.memKeys.clear();
    pr.bufferKeys.clear();
    pr.imageKeys.clear();
    pr.trackerIds.clear();
    ds->freePendingReleases.push_back(std::move(pr));
}

void appendUnbindRun(Tracker* t, uint32_t firstPage, uint32_t pageCount,
                     std::vector<VkSparseMemoryBind>& binds, std::vector<BufGroup>& groups,
                     uint32_t& ops) {
    const VkDeviceSize offset = VkDeviceSize(firstPage) * t->pageSize;
    const VkDeviceSize size = VkDeviceSize(pageCount) * t->pageSize;
    // Coalesce with the previous run when adjacent RetainedRanges continue the same buffer.
    bool merged = false;
    if (!groups.empty() && groups.back().buffer == t->buffer) {
        VkSparseMemoryBind& prev = binds.back();
        if (prev.resourceOffset + prev.size == offset) {
            prev.size += size;
            merged = true;
        }
    }
    if (!merged) {
        VkSparseMemoryBind b{};
        b.resourceOffset = offset;
        b.size = size;
        b.memory = VK_NULL_HANDLE;
        if (groups.empty() || groups.back().buffer != t->buffer)
            groups.push_back(BufGroup{t->buffer, uint32_t(binds.size()), 0});
        binds.push_back(b);
        groups.back().count++;
        ops++;
    }
    for (uint32_t p = firstPage; p < firstPage + pageCount; ++p)
        t->markReleased(p);
}

void appendImageUnbindRun(VkImage image, uint32_t aspect, uint32_t mip, uint32_t layer,
                          VkOffset3D off, VkExtent3D ext, ReleaseScratch& out, uint32_t& ops) {
    // Coalesce with the previous run when adjacent RetainedRanges continue the same tile row.
    if (!out.imageGroups.empty() && out.imageGroups.back().image == image) {
        VkSparseImageMemoryBind& prev = out.imageBinds.back();
        if (prev.subresource.aspectMask == aspect && prev.subresource.mipLevel == mip &&
            prev.subresource.arrayLayer == layer && prev.offset.y == off.y &&
            prev.offset.z == off.z && prev.extent.height == ext.height &&
            prev.extent.depth == ext.depth &&
            int64_t(prev.offset.x) + int64_t(prev.extent.width) == int64_t(off.x)) {
            prev.extent.width += ext.width;
            return;
        }
    }
    VkSparseImageMemoryBind b{};
    b.subresource.aspectMask = aspect;
    b.subresource.mipLevel = mip;
    b.subresource.arrayLayer = layer;
    b.offset = off;
    b.extent = ext;
    b.memory = VK_NULL_HANDLE;
    if (out.imageGroups.empty() || out.imageGroups.back().image != image)
        out.imageGroups.push_back(ImgGroup{image, uint32_t(out.imageBinds.size()), 0});
    out.imageBinds.push_back(b);
    out.imageGroups.back().count++;
    ops++;
}

// Caller holds ds->mtx.
VkFence acquireReleaseFenceLocked(DeviceState* ds) {
    if (!ds->freeReleaseFences.empty()) {
        VkFence f = ds->freeReleaseFences.back();
        if (ds->drv.ResetFences(ds->device, 1, &f) != VK_SUCCESS) return VK_NULL_HANDLE;
        ds->freeReleaseFences.pop_back();
        return f;
    }
    VkFenceCreateInfo fi{};
    fi.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    VkFence f = VK_NULL_HANDLE;
    if (ds->drv.CreateFence(ds->device, &fi, nullptr, &f) != VK_SUCCESS) return VK_NULL_HANDLE;
    return f;
}

bool rangeHasLiveMatch(const Tracker* t, const BindRecord& expected, uint32_t firstPage,
                       uint32_t pageCount) {
    const uint32_t end = firstPage + pageCount;
    for (uint32_t p = firstPage; p < end; ++p)
        if (t->matches(expected, p)) return true;
    return false;
}

// Removes dead entries from ds->retained while another tile keeps retainedBytes > 0.
// Caller holds ds->mtx.
void compactRetainedLocked(DeviceState* ds) {
    ds->stats.retainedCompactions.fetch_add(1, std::memory_order_relaxed);
    size_t kept = 0;
    for (size_t i = 0; i < ds->retained.size(); ++i) {
        const RetainedRange& r = ds->retained[i];
        auto tit = ds->trackerById.find(r.trackerId);
        if (tit == ds->trackerById.end()) continue;
        bool anyLive = false;
        {
            Tracker* t = tit->second;
            std::lock_guard<SpinLock> tlk(t->mtx);
            anyLive = rangeHasLiveMatch(t, r.expected, r.firstPage, r.pageCount);
        }
        if (anyLive) {
            if (kept != i) ds->retained[kept] = ds->retained[i];
            ++kept;
        }
    }
    ds->retained.resize(kept);
}

// Estimates GPU-safe live retained bytes up to minBatch.  Caller holds ds->mtx.
VkDeviceSize safeRetainedBytesUpToLocked(const DeviceState* ds, uint64_t safeBefore,
                                         VkDeviceSize minBatch) {
    VkDeviceSize est = 0;
    for (const RetainedRange& r : ds->retained) {
        if (r.pageCount == 0) continue;
        if (r.stamp >= safeBefore) break;
        auto tit = ds->trackerById.find(r.trackerId);
        if (tit == ds->trackerById.end()) continue;
        est += VkDeviceSize(r.pageCount) * tit->second->pageByteSize();
        if (est >= minBatch) return est;
    }
    return est;
}

struct ReleaseTotals {
    VkDeviceSize bytes = 0;
    uint64_t tiles = 0;
};

ReleaseTotals releaseRetainedLocked(DeviceState* ds, int clockSlot, VkDeviceSize targetBytes,
                                    uint64_t safeBefore, ReleaseScratch& out) {
    constexpr uint32_t kMaxOpsPerRelease = 8192;
    uint32_t ops = 0;
    bool tombstoned = false;
    ReleaseTotals totals;

    auto pinForRelease = [&](VkDeviceMemory mem) {
        if (mem == VK_NULL_HANDLE) return;
        const uint64_t key = keyOf(mem);
        if (out.seenMems.insert(key)) {
            ds->attachMemory(key);
            out.memKeys.push_back(key);
        }
    };

    auto noteResource = [&](const Tracker* t) {
        if (out.seenTrackers.insert(t->id)) out.trackerIds.push_back(t->id);
        if (t->isImage) {
            const uint64_t k = keyOf(t->image);
            if (out.seenImgs.insert(k)) out.imageKeys.push_back(k);
        } else {
            const uint64_t k = keyOf(t->buffer);
            if (out.seenBufs.insert(k)) out.bufferKeys.push_back(k);
        }
    };

    auto scanPass = [&](bool sameQueueOnly) {
        size_t i = 0;
        while (i < ds->retained.size() && ds->retainedBytes > targetBytes &&
               ops < kMaxOpsPerRelease) {
            RetainedRange& r = ds->retained[i];
            if (r.pageCount == 0) {
                ++i;
                continue;
            }
            if (r.stamp >= safeBefore) break; // stamps only grow: later entries are newer
            if (sameQueueOnly && r.queueSlot >= 0 && r.queueSlot != clockSlot) {
                ++i;
                continue;
            }
            auto tit = ds->trackerById.find(r.trackerId);
            Tracker* t = tit == ds->trackerById.end() ? nullptr : tit->second;
            if (!t) {
                r.pageCount = 0;
                tombstoned = true;
                ++i;
                continue;
            }
            std::lock_guard<SpinLock> tlk(t->mtx);
            const VkDeviceSize beforeRetained = t->retainedBytes;
            const uint64_t tilesBefore = totals.tiles;
            bool complete = true;
            if (!t->isImage) {
                const uint32_t end = r.firstPage + r.pageCount;
                uint32_t runStart = 0;
                uint32_t runLen = 0;
                auto flush = [&]() {
                    if (!runLen) return;
                    pinForRelease(r.expected.memory);
                    appendUnbindRun(t, runStart, runLen, out.bufferBinds, out.bufferGroups, ops);
                    totals.tiles += runLen;
                    runLen = 0;
                };
                for (uint32_t p = r.firstPage; p < end; ++p) {
                    if (!t->matches(r.expected, p)) {
                        flush();
                        continue;
                    }
                    if (ops >= kMaxOpsPerRelease) {
                        complete = false;
                        break;
                    }
                    if (runLen && runStart + runLen != p) flush();
                    if (!runLen) runStart = p;
                    runLen++;
                }
                if (complete) flush();
            } else {
                const uint32_t end = r.firstPage + r.pageCount;
                const uint32_t aspect =
                    r.expected.aspectMask ? r.expected.aspectMask : t->aspectMask;
                bool hasRun = false;
                uint32_t runMip = 0, runLayer = 0, runY = 0, runZ = 0, runNextX = 0;
                VkOffset3D runOff{};
                VkExtent3D runExt{};
                auto flushImageRun = [&]() {
                    if (!hasRun) return;
                    pinForRelease(r.expected.memory);
                    appendImageUnbindRun(t->image, aspect, runMip, runLayer, runOff, runExt, out,
                                         ops);
                    hasRun = false;
                };
                for (uint32_t p = r.firstPage; p < end; ++p) {
                    if (!t->matches(r.expected, p)) {
                        flushImageRun();
                        continue;
                    }
                    uint32_t mip = 0, layer = 0, x = 0, y = 0, z = 0;
                    if (!t->decodeTile(p, &mip, &layer, &x, &y, &z)) {
                        flushImageRun();
                        continue;
                    }
                    VkOffset3D off{};
                    VkExtent3D ext{};
                    t->tileGeometry(mip, x, y, z, &off, &ext);
                    const bool contiguous =
                        hasRun && mip == runMip && layer == runLayer && y == runY && z == runZ &&
                        x == runNextX && ext.height == runExt.height && ext.depth == runExt.depth;
                    if (!contiguous) {
                        flushImageRun();
                        if (ops >= kMaxOpsPerRelease) {
                            complete = false;
                            break;
                        }
                        hasRun = true;
                        runMip = mip;
                        runLayer = layer;
                        runY = y;
                        runZ = z;
                        runNextX = x + 1;
                        runOff = off;
                        runExt = ext;
                    } else {
                        runExt.width += ext.width;
                        runNextX = x + 1;
                    }
                    t->markReleasedTile(p, mip, layer, off, ext);
                    totals.tiles++;
                }
                flushImageRun();
            }
            if (totals.tiles > tilesBefore) noteResource(t);
            const VkDeviceSize released = subSat(beforeRetained, t->retainedBytes);
            totals.bytes += released;
            ds->retainedBytes = subSat(ds->retainedBytes, released);

            if (complete) {
                r.pageCount = 0;
                tombstoned = true;
                ++i;
            } else {
                break;
            }
        }
    };

    // Prefer releasing entries originally unbound on this queue so queue order
    // serializes against future binds without cross-queue fence waits.
    scanPass(true);
    if (ds->retainedBytes > targetBytes && ops < kMaxOpsPerRelease) scanPass(false);

    ds->retainedBytesAtomic.store(ds->retainedBytes, std::memory_order_relaxed);
    if (tombstoned) {
        size_t kept = 0;
        for (size_t k = 0; k < ds->retained.size(); ++k)
            if (ds->retained[k].pageCount != 0) ds->retained[kept++] = ds->retained[k];
        ds->retained.resize(kept);
    }
    return totals;
}

void recordTouched(Scratch& s, uint64_t trackerId, VkDeviceSize prevRetained) {
    if (trackerId == s.lastTouchedId) return;
    s.lastTouchedId = trackerId;
    s.touchedTrackers.push_back(TouchedTracker{trackerId, prevRetained});
}

// Prunes RetainEvents superseded within the same batch.  Caller holds t->mtx.
void pruneCancelledRetains(const Tracker* t, std::vector<RetainEvent>& retains, size_t start) {
    size_t out = start;
    for (size_t i = start; i < retains.size(); ++i) {
        const RetainEvent& ev = retains[i];
        if (rangeHasLiveMatch(t, ev.expected, ev.firstPage, ev.pageCount)) {
            if (out != i) retains[out] = retains[i];
            ++out;
        }
    }
    retains.resize(out);
}

bool hasDeviceGroupBindInfo(const VkBindSparseInfo& in) {
    return findPNext(in.pNext, VK_STRUCTURE_TYPE_DEVICE_GROUP_BIND_SPARSE_INFO) != nullptr;
}

bool batchUsesKey(uint64_t key, bool isImage, uint32_t bindInfoCount,
                  const VkBindSparseInfo* pBindInfo) {
    for (uint32_t i = 0; i < bindInfoCount; ++i) {
        const VkBindSparseInfo& in = pBindInfo[i];
        if (!isImage) {
            for (uint32_t j = 0; j < in.bufferBindCount; ++j)
                if (keyOf(in.pBufferBinds[j].buffer) == key) return true;
        } else {
            for (uint32_t j = 0; j < in.imageBindCount; ++j)
                if (keyOf(in.pImageBinds[j].image) == key) return true;
            for (uint32_t j = 0; j < in.imageOpaqueBindCount; ++j)
                if (keyOf(in.pImageOpaqueBinds[j].image) == key) return true;
        }
    }
    return false;
}

bool batchHitsBusyLocked(const DeviceState* ds, uint32_t bindInfoCount,
                         const VkBindSparseInfo* pBindInfo) {
    if (ds->releaseBusyBuffers.empty() && ds->releaseBusyImages.empty()) return false;
    for (uint32_t i = 0; i < bindInfoCount; ++i) {
        const VkBindSparseInfo& in = pBindInfo[i];
        if (!ds->releaseBusyBuffers.empty()) {
            for (uint32_t j = 0; j < in.bufferBindCount; ++j)
                if (ds->releaseBusyBuffers.count(keyOf(in.pBufferBinds[j].buffer)) != 0)
                    return true;
        }
        if (!ds->releaseBusyImages.empty()) {
            for (uint32_t j = 0; j < in.imageBindCount; ++j)
                if (ds->releaseBusyImages.count(keyOf(in.pImageBinds[j].image)) != 0) return true;
            for (uint32_t j = 0; j < in.imageOpaqueBindCount; ++j)
                if (ds->releaseBusyImages.count(keyOf(in.pImageOpaqueBinds[j].image)) != 0)
                    return true;
        }
    }
    return false;
}

// Waits for any in-flight releaseRetained unbind on another queue touching this
// batch's resources so cross-queue binds cannot race ahead of it.  Caller holds lk.
void waitCrossQueueReleasesLocked(DeviceState* ds, int clockSlot, uint32_t bindInfoCount,
                                  const VkBindSparseInfo* pBindInfo,
                                  std::unique_lock<std::mutex>& lk) {
    if (ds->releaseBusyBuffers.empty() && ds->releaseBusyImages.empty()) return;
    std::vector<VkFence> waitFences;
    while (batchHitsBusyLocked(ds, bindInfoCount, pBindInfo)) {
        if (ds->activeReleaseSubmits > 0) {
            ds->releaseCv.wait(lk);
            continue;
        }
        sweepPendingReleasesLocked(ds);
        waitFences.clear();
        for (const PendingRelease& pr : ds->pendingReleases) {
            if (pr.fenceSignaled || pr.queueSlot == clockSlot || pr.fence == VK_NULL_HANDLE)
                continue;
            const bool overlap =
                std::any_of(
                    pr.bufferKeys.begin(), pr.bufferKeys.end(),
                    [&](uint64_t k) { return batchUsesKey(k, false, bindInfoCount, pBindInfo); }) ||
                std::any_of(pr.imageKeys.begin(), pr.imageKeys.end(), [&](uint64_t k) {
                    return batchUsesKey(k, true, bindInfoCount, pBindInfo);
                });
            if (overlap) waitFences.push_back(pr.fence);
        }
        if (waitFences.empty() || !ds->drv.WaitForFences) break;
        ds->stats.releaseWaits.fetch_add(1, std::memory_order_relaxed);
        lk.unlock();
        const VkResult wr = ds->drv.WaitForFences(ds->device, uint32_t(waitFences.size()),
                                                  waitFences.data(), VK_TRUE, UINT64_MAX);
        lk.lock();
        sweepPendingReleasesLocked(ds);
        if (wr != VK_SUCCESS) break;
    }
}

// filtering
//
// The rebuilt batch points into scratch vectors reserved for the full bind count
// first, so its pointers stay valid.

uint64_t filterBufferBinds(DeviceState* ds, const VkBindSparseInfo& in, VkBindSparseInfo& out,
                           Scratch& s, size_t trackerBase) {
    if (in.bufferBindCount == 0) return 0;
    const uint32_t infoStart = uint32_t(s.bufferInfos.size());
    uint64_t dropped = 0;
    const bool checkCustom = ds->customAllocCount.load(std::memory_order_relaxed) != 0;
    for (uint32_t j = 0; j < in.bufferBindCount; ++j) {
        const VkSparseBufferMemoryBindInfo& bi = in.pBufferBinds[j];
        Tracker* t = s.bufTrackers[trackerBase + j];
        const size_t blockStart = s.bufferBinds.size();
        const size_t retainStart = s.retains.size();
        uint32_t kept = 0;
        VkDeviceSize beforeRetained = 0;
        std::unique_lock<SpinLock> resourceLock;
        if (t) {
            resourceLock = std::unique_lock<SpinLock>(t->mtx);
            beforeRetained = t->retainedBytes;
            recordTouched(s, t->id, beforeRetained);
        }
        for (uint32_t k = 0; k < bi.bindCount; ++k) {
            const VkSparseMemoryBind& b = bi.pBinds[k];
            const bool noDefer = checkCustom && isCustomAllocMemory(ds, b.memory);
            if (t) s.filtered++;
            if (t && t->filterBuffer(b, s.retains, noDefer)) {
                dropped++;
                continue;
            }
            s.bufferBinds.push_back(b);
            kept++;
        }
        if (t) {
            pruneCancelledRetains(t, s.retains, retainStart);
            s.retainedDelta += int64_t(t->retainedBytes) - int64_t(beforeRetained);
            resourceLock.unlock();
        }
        if (kept == 0) continue;
        VkSparseBufferMemoryBindInfo oi{};
        oi.buffer = bi.buffer;
        oi.bindCount = kept;
        oi.pBinds = s.bufferBinds.data() + blockStart;
        s.bufferInfos.push_back(oi);
    }
    const uint32_t added = uint32_t(s.bufferInfos.size()) - infoStart;
    if (added != in.bufferBindCount || dropped != 0) {
        out.bufferBindCount = added;
        out.pBufferBinds = added ? s.bufferInfos.data() + infoStart : nullptr;
    }
    return dropped;
}

uint64_t filterImageBinds(DeviceState* ds, const VkBindSparseInfo& in, VkBindSparseInfo& out,
                          Scratch& s, size_t trackerBase) {
    if (in.imageBindCount == 0) return 0;
    const uint32_t infoStart = uint32_t(s.imageInfos.size());
    uint64_t dropped = 0;
    const bool checkCustom = ds->customAllocCount.load(std::memory_order_relaxed) != 0;
    for (uint32_t j = 0; j < in.imageBindCount; ++j) {
        const VkSparseImageMemoryBindInfo& bi = in.pImageBinds[j];
        Tracker* t = s.imgTrackers[trackerBase + j];
        const size_t blockStart = s.imageBinds.size();
        const size_t retainStart = s.retains.size();
        uint32_t kept = 0;
        VkDeviceSize beforeRetained = 0;
        std::unique_lock<SpinLock> resourceLock;
        if (t) {
            resourceLock = std::unique_lock<SpinLock>(t->mtx);
            beforeRetained = t->retainedBytes;
            recordTouched(s, t->id, beforeRetained);
        }
        for (uint32_t k = 0; k < bi.bindCount; ++k) {
            const VkSparseImageMemoryBind& b = bi.pBinds[k];
            const bool noDefer = checkCustom && isCustomAllocMemory(ds, b.memory);
            if (t) s.filtered++;
            if (t && t->filterImage(b, s.retains, noDefer)) {
                dropped++;
                continue;
            }
            s.imageBinds.push_back(b);
            kept++;
        }
        if (t) {
            pruneCancelledRetains(t, s.retains, retainStart);
            s.retainedDelta += int64_t(t->retainedBytes) - int64_t(beforeRetained);
            resourceLock.unlock();
        }
        if (kept == 0) continue;
        VkSparseImageMemoryBindInfo oi{};
        oi.image = bi.image;
        oi.bindCount = kept;
        oi.pBinds = s.imageBinds.data() + blockStart;
        s.imageInfos.push_back(oi);
    }
    const uint32_t added = uint32_t(s.imageInfos.size()) - infoStart;
    if (added != in.imageBindCount || dropped != 0) {
        out.imageBindCount = added;
        out.pImageBinds = added ? s.imageInfos.data() + infoStart : nullptr;
    }
    return dropped;
}

void noteOpaqueBinds(const VkBindSparseInfo& in, const Scratch& s, size_t trackerBase) {
    for (uint32_t j = 0; j < in.imageOpaqueBindCount; ++j) {
        const VkSparseImageOpaqueMemoryBindInfo& bi = in.pImageOpaqueBinds[j];
        if (bi.bindCount == 0) continue;
        Tracker* t = s.opaqueTrackers[trackerBase + j];
        if (!t) continue;
        std::lock_guard<SpinLock> tlk(t->mtx);
        for (uint32_t k = 0; k < bi.bindCount; ++k)
            t->noteOpaqueBind(bi.pBinds[k].memory);
    }
}

void invalidateDeviceGroupBatch(DeviceState* ds, const VkBindSparseInfo& in, Scratch& s,
                                size_t bufBase, size_t imgBase, size_t opaqueBase) {
    auto invalidateWithBinds = [&](Tracker* t, uint32_t bindCount, const auto* binds) {
        if (!t) return;
        std::lock_guard<SpinLock> tlk(t->mtx);
        const VkDeviceSize before = t->retainedBytes;
        recordTouched(s, t->id, before);
        t->invalidateAll();
        ds->stats.trackerInvalidations.fetch_add(1, std::memory_order_relaxed);
        s.retainedDelta += int64_t(t->retainedBytes) - int64_t(before);
        for (uint32_t k = 0; k < bindCount; ++k)
            t->noteUntrackedBind(binds[k].memory);
    };
    for (uint32_t j = 0; j < in.bufferBindCount; ++j)
        invalidateWithBinds(s.bufTrackers[bufBase + j], in.pBufferBinds[j].bindCount,
                            in.pBufferBinds[j].pBinds);
    for (uint32_t j = 0; j < in.imageBindCount; ++j)
        invalidateWithBinds(s.imgTrackers[imgBase + j], in.pImageBinds[j].bindCount,
                            in.pImageBinds[j].pBinds);
    noteOpaqueBinds(in, s, opaqueBase);
}

// Marks every distinct memory the batch touches so a later free is quarantined,
// locking once per 16 handles.
void markBatchMemories(DeviceState* ds, uint32_t bindInfoCount, const VkBindSparseInfo* infos) {
    VkDeviceMemory last = VK_NULL_HANDLE;
    VkDeviceMemory batch[16];
    uint32_t batchCount = 0;
    auto flush = [&]() {
        if (!batchCount) return;
        std::lock_guard<std::mutex> lk(ds->memMtx);
        for (uint32_t i = 0; i < batchCount; ++i)
            markSparseLocked(ds, batch[i]);
        batchCount = 0;
    };
    auto note = [&](VkDeviceMemory m) {
        if (m == VK_NULL_HANDLE || m == last) return;
        last = m;
        for (uint32_t i = 0; i < batchCount; ++i)
            if (batch[i] == m) return;
        batch[batchCount++] = m;
        if (batchCount == 16) flush();
    };
    for (uint32_t i = 0; i < bindInfoCount; ++i) {
        const VkBindSparseInfo& in = infos[i];
        for (uint32_t j = 0; j < in.bufferBindCount; ++j) {
            const VkSparseBufferMemoryBindInfo& bi = in.pBufferBinds[j];
            for (uint32_t k = 0; k < bi.bindCount; ++k)
                note(bi.pBinds[k].memory);
        }
        for (uint32_t j = 0; j < in.imageBindCount; ++j) {
            const VkSparseImageMemoryBindInfo& bi = in.pImageBinds[j];
            for (uint32_t k = 0; k < bi.bindCount; ++k)
                note(bi.pBinds[k].memory);
        }
        for (uint32_t j = 0; j < in.imageOpaqueBindCount; ++j) {
            const VkSparseImageOpaqueMemoryBindInfo& bi = in.pImageOpaqueBinds[j];
            for (uint32_t k = 0; k < bi.bindCount; ++k)
                note(bi.pBinds[k].memory);
        }
    }
    flush();
}

void recycleReleaseFenceLocked(DeviceState* ds, PendingRelease& pr) {
    if (pr.fence != VK_NULL_HANDLE) {
        ds->freeReleaseFences.push_back(pr.fence);
        pr.fence = VK_NULL_HANDLE;
    }
    if (!pr.fenceSignaled) {
        subBusyHandlesLocked(ds->releaseBusyBuffers, pr.bufferKeys);
        subBusyHandlesLocked(ds->releaseBusyImages, pr.imageKeys);
        pr.bufferKeys.clear();
        pr.imageKeys.clear();
        pr.trackerIds.clear();
        pr.fenceSignaled = true;
        syncReleaseBusyCountLocked(ds);
    }
}

// Resolves already-created trackers under a shared reader lock when no release
// unbind or deferred destroy is pending; returns false to fall back to ds->mtx.
bool resolveTrackersFast(DeviceState* ds, uint32_t bindInfoCount, const VkBindSparseInfo* pBindInfo,
                         bool hasTrackers, Scratch& s) {
    if (ds->releaseBusyCount.load(std::memory_order_acquire) != 0 ||
        ds->deferredDestroyCount.load(std::memory_order_relaxed) != 0) {
        return false;
    }
    if (!hasTrackers) return true;

    std::shared_lock<std::shared_mutex> tlk(ds->trackerMtx);
    for (uint32_t i = 0; i < bindInfoCount; ++i) {
        const VkBindSparseInfo& in = pBindInfo[i];
        for (uint32_t j = 0; j < in.bufferBindCount; ++j) {
            auto it = ds->bufferTrackers.find(keyOf(in.pBufferBinds[j].buffer));
            if (it == ds->bufferTrackers.end()) return false;
            s.bufTrackers.push_back(it->second.get());
        }
        for (uint32_t j = 0; j < in.imageBindCount; ++j) {
            auto it = ds->imageTrackers.find(keyOf(in.pImageBinds[j].image));
            if (it == ds->imageTrackers.end()) return false;
            s.imgTrackers.push_back(it->second.get());
        }
        for (uint32_t j = 0; j < in.imageOpaqueBindCount; ++j) {
            auto it = ds->imageTrackers.find(keyOf(in.pImageOpaqueBinds[j].image));
            if (it == ds->imageTrackers.end()) return false;
            s.opaqueTrackers.push_back(it->second.get());
        }
    }
    return true;
}

} // namespace

void sweepPendingReleasesLocked(DeviceState* ds) {
    if (ds->pendingReleases.empty()) return;
    const uint64_t safeBefore = ds->clock.safeBound();
    size_t i = 0;
    while (i < ds->pendingReleases.size()) {
        PendingRelease& pr = ds->pendingReleases[i];
        if (!pr.fenceSignaled && pr.fence != VK_NULL_HANDLE && ds->drv.GetFenceStatus &&
            ds->drv.GetFenceStatus(ds->device, pr.fence) == VK_SUCCESS) {
            recycleReleaseFenceLocked(ds, pr);
        }
        // Detach only once both the release unbind finished and every submit
        // issued before the release (<= pr.stamp) has completed on all queues.
        if (pr.fenceSignaled && pr.stamp < safeBefore) {
            for (uint64_t key : pr.memKeys)
                ds->detachMemory(key);
            recyclePendingReleaseLocked(ds, pr);
            if (i + 1 < ds->pendingReleases.size())
                ds->pendingReleases[i] = std::move(ds->pendingReleases.back());
            ds->pendingReleases.pop_back();
        } else {
            ++i;
        }
    }
    ds->pendingReleaseCount.store(uint32_t(ds->pendingReleases.size()), std::memory_order_relaxed);
}

void releasePendingForQueueLocked(DeviceState* ds, int clockSlot) {
    for (PendingRelease& pr : ds->pendingReleases) {
        if (pr.queueSlot == clockSlot && !pr.fenceSignaled) recycleReleaseFenceLocked(ds, pr);
    }
    sweepPendingReleasesLocked(ds);
}

void releaseAllPendingLocked(DeviceState* ds) {
    for (PendingRelease& pr : ds->pendingReleases) {
        recycleReleaseFenceLocked(ds, pr);
        for (uint64_t key : pr.memKeys)
            ds->detachMemory(key);
        recyclePendingReleaseLocked(ds, pr);
    }
    ds->pendingReleases.clear();
    ds->pendingReleaseCount.store(0, std::memory_order_relaxed);
}

VkResult dQueueBindSparse(DeviceState* ds, VkQueue queue, int clockSlot, uint32_t bindInfoCount,
                          const VkBindSparseInfo* pBindInfo, VkFence fence) {
    if (!ds->cfg.enabled || bindInfoCount == 0 || !pBindInfo)
        return ds->drv.QueueBindSparse(queue, bindInfoCount, pBindInfo, fence);

    if (!ds->sparseActive.load(std::memory_order_relaxed))
        ds->sparseActive.store(true, std::memory_order_release);

    Scratch& s = tls();
    size_t totalBufferInfos = 0, totalBufferBinds = 0;
    size_t totalImageInfos = 0, totalImageBinds = 0;
    size_t totalOpaqueInfos = 0;
    for (uint32_t i = 0; i < bindInfoCount; ++i) {
        const VkBindSparseInfo& in = pBindInfo[i];
        totalBufferInfos += in.bufferBindCount;
        for (uint32_t j = 0; j < in.bufferBindCount; ++j)
            totalBufferBinds += in.pBufferBinds[j].bindCount;
        totalImageInfos += in.imageBindCount;
        for (uint32_t j = 0; j < in.imageBindCount; ++j)
            totalImageBinds += in.pImageBinds[j].bindCount;
        totalOpaqueInfos += in.imageOpaqueBindCount;
    }

    s.clear();
    s.infos.resize(bindInfoCount);
    s.bufferInfos.reserve(totalBufferInfos);
    s.bufferBinds.reserve(totalBufferBinds);
    s.imageInfos.reserve(totalImageInfos);
    s.imageBinds.reserve(totalImageBinds);
    s.bufTrackers.reserve(totalBufferInfos);
    s.imgTrackers.reserve(totalImageInfos);
    s.opaqueTrackers.reserve(totalOpaqueInfos);

    const bool hasTrackers = (totalBufferInfos | totalImageInfos | totalOpaqueInfos) != 0;
    const bool fastPath = resolveTrackersFast(ds, bindInfoCount, pBindInfo, hasTrackers, s);
    std::vector<DeferredResDestroy> resReady;
    if (!fastPath) {
        s.bufTrackers.clear();
        s.imgTrackers.clear();
        s.opaqueTrackers.clear();
        std::unique_lock<std::mutex> lk(ds->mtx);
        waitCrossQueueReleasesLocked(ds, clockSlot, bindInfoCount, pBindInfo, lk);
        collectReadyResDestroysLocked(ds, resReady);
        for (uint32_t i = 0; i < bindInfoCount; ++i) {
            const VkBindSparseInfo& in = pBindInfo[i];
            for (uint32_t j = 0; j < in.bufferBindCount; ++j)
                s.bufTrackers.push_back(bufferTracker(ds, in.pBufferBinds[j].buffer));
            for (uint32_t j = 0; j < in.imageBindCount; ++j)
                s.imgTrackers.push_back(imageTracker(ds, in.pImageBinds[j].image));
            for (uint32_t j = 0; j < in.imageOpaqueBindCount; ++j)
                s.opaqueTrackers.push_back(imageTracker(ds, in.pImageOpaqueBinds[j].image));
        }
    }
    destroyDeferredResources(ds, resReady);

    uint64_t dropped = 0;
    size_t bufBase = 0, imgBase = 0, opaqueBase = 0;
    // Filtering runs without mtx; each resource has its own lock.
    for (uint32_t i = 0; i < bindInfoCount; ++i) {
        const VkBindSparseInfo& in = pBindInfo[i];
        VkBindSparseInfo& out = s.infos[i];
        out = in;
        if (hasDeviceGroupBindInfo(in)) {
            invalidateDeviceGroupBatch(ds, in, s, bufBase, imgBase, opaqueBase);
        } else {
            dropped += filterBufferBinds(ds, in, out, s, bufBase);
            dropped += filterImageBinds(ds, in, out, s, imgBase);
            noteOpaqueBinds(in, s, opaqueBase);
        }
        bufBase += in.bufferBindCount;
        imgBase += in.imageBindCount;
        opaqueBase += in.imageOpaqueBindCount;
    }
    // Only surviving binds can make a memory sparse for the first time; a bind
    // that was dropped targets a memory an earlier bind already marked.
    markBatchMemories(ds, bindInfoCount, s.infos.data());

    const bool rebuilt = dropped != 0;
    const VkBindSparseInfo* callInfos = rebuilt ? s.infos.data() : pBindInfo;

    // An empty batch is skipped only when nothing observes it: a fence or
    // semaphore would never be signalled, and pNext may carry metadata.
    bool empty = rebuilt;
    for (uint32_t i = 0; i < bindInfoCount && empty; ++i) {
        const VkBindSparseInfo& b = s.infos[i];
        if (b.bufferBindCount || b.imageBindCount || b.imageOpaqueBindCount ||
            b.waitSemaphoreCount || b.signalSemaphoreCount || b.pNext != nullptr)
            empty = false;
    }
    const bool skipDriver = empty && fence == VK_NULL_HANDLE;

    VkResult r = VK_SUCCESS;
    if (!skipDriver) {
        const uint64_t submitIdx = ds->clock.beginSubmit(clockSlot, true, true);
        r = ds->drv.QueueBindSparse(queue, bindInfoCount, callInfos, fence);
        ds->clock.endSubmit(clockSlot, submitIdx, r == VK_SUCCESS, true);
    }

    if (r != VK_SUCCESS) {
        // The driver did not apply the batch: invalidate touched trackers so
        // retries are forwarded, and drop their pre-batch retained bytes.
        HotStatStripe& hs = ds->stats.local();
        hs.bindCalls.fetch_add(1, std::memory_order_relaxed);
        hs.bindsSubmitted.fetch_add(1, std::memory_order_relaxed);
        if (fastPath) hs.bindFastPath.fetch_add(1, std::memory_order_relaxed);
        hs.filterCalls.fetch_add(s.filtered, std::memory_order_relaxed);
        std::lock_guard<std::mutex> lk(ds->mtx);
        SmallIdSet seen;
        for (const TouchedTracker& tt : s.touchedTrackers) {
            if (!seen.insert(tt.trackerId)) continue;
            auto tit = ds->trackerById.find(tt.trackerId);
            if (tit == ds->trackerById.end()) continue;
            Tracker* t = tit->second;
            std::lock_guard<SpinLock> tlk(t->mtx);
            t->invalidateAll();
            ds->stats.trackerInvalidations.fetch_add(1, std::memory_order_relaxed);
            ds->retainedBytes = subSat(ds->retainedBytes, tt.prevRetained);
        }
        if (ds->retainedBytes == 0) ds->retained.clear();
        ds->retainedBytesAtomic.store(ds->retainedBytes, std::memory_order_relaxed);
        return r;
    }

    if (s.retainedDelta != 0 || !s.retains.empty()) {
        std::lock_guard<std::mutex> lk(ds->mtx);
        if (s.retainedDelta > 0) {
            ds->retainedBytes += VkDeviceSize(s.retainedDelta);
        } else if (s.retainedDelta < 0) {
            ds->retainedBytes = subSat(ds->retainedBytes, VkDeviceSize(-s.retainedDelta));
        }
        if (!s.retains.empty()) {
            const uint64_t stamp = ds->clock.index();
            for (const RetainEvent& ev : s.retains) {
                RetainedRange rr;
                rr.trackerId = ev.trackerId;
                rr.expected = ev.expected;
                rr.firstPage = ev.firstPage;
                rr.pageCount = ev.pageCount;
                rr.stamp = stamp;
                rr.queueSlot = clockSlot;
                ds->retained.push_back(rr);
                ds->stats.unbindsRetained++;
            }
        }
        constexpr size_t kCompactMin = 1024;
        if (ds->retainedBytes == 0) {
            ds->retained.clear();
        } else if (ds->retained.size() > kCompactMin &&
                   ds->retained.size() > (ds->retainedBytes / kBufferPageSize) * 4 + kCompactMin) {
            compactRetainedLocked(ds);
        }
        ds->retainedBytesAtomic.store(ds->retainedBytes, std::memory_order_relaxed);
        if (ds->retainedBytes > ds->stats.peakRetained.load(std::memory_order_relaxed))
            ds->stats.peakRetained.store(ds->retainedBytes, std::memory_order_relaxed);
    }

    HotStatStripe& hs = ds->stats.local();
    hs.filterCalls.fetch_add(s.filtered, std::memory_order_relaxed);
    hs.bindCalls.fetch_add(1, std::memory_order_relaxed);
    if (skipDriver)
        hs.bindsSkipped.fetch_add(1, std::memory_order_relaxed);
    else
        hs.bindsSubmitted.fetch_add(1, std::memory_order_relaxed);
    if (fastPath) hs.bindFastPath.fetch_add(1, std::memory_order_relaxed);
    if (dropped != 0) hs.bindsDropped.fetch_add(dropped, std::memory_order_relaxed);

    releaseRetained(ds, queue, clockSlot);
    return r;
}

void releaseRetained(DeviceState* ds, VkQueue queue, int clockSlot) {
    if (!ds || queue == VK_NULL_HANDLE) return;
    const bool overBudget =
        ds->cfg.deferUnbind &&
        ds->retainedBytesAtomic.load(std::memory_order_relaxed) > ds->cfg.retainedBudget;
    if (!overBudget && ds->pendingReleaseCount.load(std::memory_order_relaxed) == 0 &&
        ds->deferredDestroyCount.load(std::memory_order_relaxed) == 0) {
        return;
    }

    ReleaseScratch& r = releaseTls();
    r.clear();
    VkFence releaseFence = VK_NULL_HANDLE;
    ReleaseTotals released;
    std::vector<DeferredResDestroy> resReady;
    {
        std::lock_guard<std::mutex> lk(ds->mtx);
        ds->clock.poll();
        sweepPendingReleasesLocked(ds);
        collectReadyResDestroysLocked(ds, resReady);
        if (!ds->cfg.deferUnbind || ds->retainedBytes <= ds->cfg.retainedBudget) {
            if (resReady.empty()) return;
        } else {
            const VkDeviceSize budget = ds->cfg.retainedBudget;
            const VkDeviceSize target = pressureDrainTarget(budget);
            const VkDeviceSize minBatch = ds->retainedBytes > pressureHardCeiling(budget)
                                              ? VkDeviceSize{1}
                                              : pressureMinBatch(budget);
            const uint64_t safeBefore = ds->clock.safeBound();
            const VkDeviceSize safeEst = safeRetainedBytesUpToLocked(ds, safeBefore, minBatch);
            if (safeEst >= minBatch && safeEst > 0) {
                releaseFence = acquireReleaseFenceLocked(ds);
                if (releaseFence != VK_NULL_HANDLE) {
                    syncReleaseBusyCountLocked(ds, 1);
                    released = releaseRetainedLocked(ds, clockSlot, target, safeBefore, r);
                    if (r.bufferBinds.empty() && r.imageBinds.empty()) {
                        ds->freeReleaseFences.push_back(releaseFence);
                        releaseFence = VK_NULL_HANDLE;
                    } else {
                        addBusyHandlesLocked(ds->releaseBusyBuffers, r.bufferKeys);
                        addBusyHandlesLocked(ds->releaseBusyImages, r.imageKeys);
                        ds->activeReleaseSubmits++;
                    }
                    syncReleaseBusyCountLocked(ds);
                }
            } else if (safeEst > 0) {
                ds->stats.releaseSoftDeferred.fetch_add(1, std::memory_order_relaxed);
            }
        }
    }
    destroyDeferredResources(ds, resReady);
    if (releaseFence == VK_NULL_HANDLE) return;

    const uint64_t releaseOpCount = uint64_t(r.bufferBinds.size() + r.imageBinds.size());
    r.bufferInfos.reserve(r.bufferGroups.size());
    for (const BufGroup& g : r.bufferGroups) {
        VkSparseBufferMemoryBindInfo bi{};
        bi.buffer = g.buffer;
        bi.bindCount = g.count;
        bi.pBinds = r.bufferBinds.data() + g.first;
        r.bufferInfos.push_back(bi);
    }
    r.imageInfos.reserve(r.imageGroups.size());
    for (const ImgGroup& g : r.imageGroups) {
        VkSparseImageMemoryBindInfo bi{};
        bi.image = g.image;
        bi.bindCount = g.count;
        bi.pBinds = r.imageBinds.data() + g.first;
        r.imageInfos.push_back(bi);
    }

    VkBindSparseInfo info{};
    info.sType = VK_STRUCTURE_TYPE_BIND_SPARSE_INFO;
    info.bufferBindCount = uint32_t(r.bufferInfos.size());
    info.pBufferBinds = r.bufferInfos.empty() ? nullptr : r.bufferInfos.data();
    info.imageBindCount = uint32_t(r.imageInfos.size());
    info.pImageBinds = r.imageInfos.empty() ? nullptr : r.imageInfos.data();

    const VkResult res = ds->drv.QueueBindSparse(queue, 1, &info, releaseFence);
    {
        std::lock_guard<std::mutex> lk(ds->mtx);
        if (ds->activeReleaseSubmits > 0) ds->activeReleaseSubmits--;
        if (res == VK_SUCCESS) {
            PendingRelease pr;
            if (!ds->freePendingReleases.empty()) {
                pr = std::move(ds->freePendingReleases.back());
                ds->freePendingReleases.pop_back();
            }
            pr.fence = releaseFence;
            pr.queueSlot = clockSlot;
            pr.stamp = ds->clock.index();
            pr.fenceSignaled = false;
            pr.memKeys.swap(r.memKeys);
            pr.bufferKeys.swap(r.bufferKeys);
            pr.imageKeys.swap(r.imageKeys);
            pr.trackerIds.swap(r.trackerIds);
            ds->pendingReleases.push_back(std::move(pr));
            ds->pendingReleaseCount.store(uint32_t(ds->pendingReleases.size()),
                                          std::memory_order_relaxed);
            ds->stats.releases++;
            ds->stats.releaseOps.fetch_add(releaseOpCount, std::memory_order_relaxed);
            ds->stats.releaseTiles.fetch_add(released.tiles, std::memory_order_relaxed);
            ds->stats.releasedBytes.fetch_add(released.bytes, std::memory_order_relaxed);
        } else {
            // Submit failed: release handle busy marks and fence, keep r.memKeys
            // attached in memTrackers, and invalidate touched trackers so future
            // unbinds are never dropped as redundant.
            subBusyHandlesLocked(ds->releaseBusyBuffers, r.bufferKeys);
            subBusyHandlesLocked(ds->releaseBusyImages, r.imageKeys);
            ds->freeReleaseFences.push_back(releaseFence);
            for (uint64_t tid : r.trackerIds) {
                auto tit = ds->trackerById.find(tid);
                if (tit == ds->trackerById.end()) continue;
                Tracker* t = tit->second;
                std::lock_guard<SpinLock> tlk(t->mtx);
                const VkDeviceSize prev = t->retainedBytes;
                t->invalidateAll();
                ds->stats.trackerInvalidations.fetch_add(1, std::memory_order_relaxed);
                ds->retainedBytes = subSat(ds->retainedBytes, prev);
            }
            if (ds->retainedBytes == 0) ds->retained.clear();
            ds->retainedBytesAtomic.store(ds->retainedBytes, std::memory_order_relaxed);
            collectReadyResDestroysLocked(ds, resReady);
        }
        syncReleaseBusyCountLocked(ds);
        ds->releaseCv.notify_all();
    }
    destroyDeferredResources(ds, resReady);
}

} // namespace sdelay
