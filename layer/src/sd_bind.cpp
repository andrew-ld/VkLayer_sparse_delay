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
    std::vector<VkSparseImageOpaqueMemoryBindInfo> opaqueInfos;
    std::vector<VkSparseMemoryBind> opaqueBinds;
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
        opaqueInfos.clear();
        opaqueBinds.clear();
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

struct PendingBufUnbind {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceSize offset = 0;
    VkDeviceSize size = 0;
};

struct PendingImgUnbind {
    VkImage image = VK_NULL_HANDLE;
    VkExtent3D gran{1, 1, 1};
    uint32_t aspect = 0;
    uint32_t mip = 0;
    uint32_t layer = 0;
    VkOffset3D off{};
    VkExtent3D ext{};
};

struct ReleaseScratch {
    std::vector<PendingBufUnbind> rawBufUnbinds;
    std::vector<PendingImgUnbind> rawImgUnbinds;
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
        rawBufUnbinds.clear();
        rawImgUnbinds.clear();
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

inline uint64_t divCeilU64(uint32_t a, uint32_t b) {
    return (uint64_t(a) + b - 1) / b;
}

inline uint64_t imageBindTileBytes(const VkSparseImageMemoryBind& b, VkExtent3D gran,
                                   VkDeviceSize tileBytes) {
    return divCeilU64(b.extent.width, gran.width) * divCeilU64(b.extent.height, gran.height) *
           divCeilU64(b.extent.depth, gran.depth) * tileBytes;
}

inline bool canCoalesceImageTracker(const Tracker* t) {
    return t && t->trackingEnabled && t->gran.width > 0 && t->gran.height > 0 && t->gran.depth > 0;
}

bool tryMergeMemoryBind(VkSparseMemoryBind& prev, const VkSparseMemoryBind& cur,
                        bool allowMetadata) {
    if (prev.memory != cur.memory || prev.flags != cur.flags) return false;
    if (!allowMetadata && (prev.flags & VK_SPARSE_MEMORY_BIND_METADATA_BIT) != 0) return false;
    if (prev.size == 0 || cur.size == 0) return false;
    if (prev.resourceOffset + prev.size != cur.resourceOffset) return false;
    if (prev.memory != VK_NULL_HANDLE && prev.memoryOffset + prev.size != cur.memoryOffset)
        return false;
    prev.size += cur.size;
    return true;
}

bool sameImageBindHeader(const VkSparseImageMemoryBind& prev, const VkSparseImageMemoryBind& cur) {
    return prev.memory == cur.memory && prev.flags == cur.flags &&
           prev.subresource.aspectMask == cur.subresource.aspectMask &&
           prev.subresource.mipLevel == cur.subresource.mipLevel &&
           prev.subresource.arrayLayer == cur.subresource.arrayLayer && prev.offset.x >= 0 &&
           prev.offset.y >= 0 && prev.offset.z >= 0 && cur.offset.x >= 0 && cur.offset.y >= 0 &&
           cur.offset.z >= 0 && prev.extent.width > 0 && prev.extent.height > 0 &&
           prev.extent.depth > 0 && cur.extent.width > 0 && cur.extent.height > 0 &&
           cur.extent.depth > 0;
}

bool contiguousImageMem(const VkSparseImageMemoryBind& prev, const VkSparseImageMemoryBind& cur,
                        VkExtent3D gran, VkDeviceSize tileBytes) {
    return prev.memory == VK_NULL_HANDLE ||
           prev.memoryOffset + imageBindTileBytes(prev, gran, tileBytes) == cur.memoryOffset;
}

bool tryMergeImageX(VkSparseImageMemoryBind& prev, const VkSparseImageMemoryBind& cur,
                    VkExtent3D gran, VkDeviceSize tileBytes) {
    if (!sameImageBindHeader(prev, cur)) return false;
    if (prev.offset.y != cur.offset.y || prev.offset.z != cur.offset.z ||
        prev.extent.height != cur.extent.height || prev.extent.depth != cur.extent.depth) {
        return false;
    }
    if ((uint32_t(prev.offset.x) % gran.width) != 0 || (prev.extent.width % gran.width) != 0)
        return false;
    if (int64_t(prev.offset.x) + int64_t(prev.extent.width) != int64_t(cur.offset.x)) return false;
    if (prev.memory != VK_NULL_HANDLE &&
        (prev.extent.height > gran.height || prev.extent.depth > gran.depth)) {
        return false; // row-major memoryOffset along X requires a 1-tile-tall/deep strip
    }
    if (!contiguousImageMem(prev, cur, gran, tileBytes)) return false;
    prev.extent.width += cur.extent.width;
    return true;
}

bool tryMergeImageY(VkSparseImageMemoryBind& prev, const VkSparseImageMemoryBind& cur,
                    VkExtent3D gran, VkDeviceSize tileBytes) {
    if (!sameImageBindHeader(prev, cur)) return false;
    if (prev.offset.x != cur.offset.x || prev.offset.z != cur.offset.z ||
        prev.extent.width != cur.extent.width || prev.extent.depth != cur.extent.depth) {
        return false;
    }
    if ((uint32_t(prev.offset.y) % gran.height) != 0 || (prev.extent.height % gran.height) != 0)
        return false;
    if (int64_t(prev.offset.y) + int64_t(prev.extent.height) != int64_t(cur.offset.y)) return false;
    if (prev.memory != VK_NULL_HANDLE && prev.extent.depth > gran.depth)
        return false; // row-major memoryOffset along Y requires a 1-tile-deep slice
    if (!contiguousImageMem(prev, cur, gran, tileBytes)) return false;
    prev.extent.height += cur.extent.height;
    return true;
}

bool tryMergeImageZ(VkSparseImageMemoryBind& prev, const VkSparseImageMemoryBind& cur,
                    VkExtent3D gran, VkDeviceSize tileBytes) {
    if (!sameImageBindHeader(prev, cur)) return false;
    if (prev.offset.x != cur.offset.x || prev.offset.y != cur.offset.y ||
        prev.extent.width != cur.extent.width || prev.extent.height != cur.extent.height) {
        return false;
    }
    if ((uint32_t(prev.offset.z) % gran.depth) != 0 || (prev.extent.depth % gran.depth) != 0)
        return false;
    if (int64_t(prev.offset.z) + int64_t(prev.extent.depth) != int64_t(cur.offset.z)) return false;
    if (!contiguousImageMem(prev, cur, gran, tileBytes)) return false;
    prev.extent.depth += cur.extent.depth;
    return true;
}

// Collapses consecutive Y-adjacent rows into 2D rects and Z-adjacent rects into
// 3D boxes in place without reordering binds.
uint64_t coalesceImageSliceYZ(std::vector<VkSparseImageMemoryBind>& binds, size_t start,
                              VkExtent3D gran, VkDeviceSize tileBytes) {
    const size_t before = binds.size();
    if (before - start < 2) return 0;

    auto pass = [&](auto mergeFn) {
        size_t out = start;
        for (size_t i = start; i < binds.size(); ++i) {
            if (out > start && mergeFn(binds[out - 1], binds[i], gran, tileBytes)) continue;
            if (out != i) binds[out] = binds[i];
            ++out;
        }
        binds.resize(out);
    };
    pass(tryMergeImageY);
    if (binds.size() - start >= 2) pass(tryMergeImageZ);
    return uint64_t(before - binds.size());
}

void coalesceReleaseBuffers(ReleaseScratch& out) {
    if (out.rawBufUnbinds.empty()) return;
    std::sort(out.rawBufUnbinds.begin(), out.rawBufUnbinds.end(),
              [](const PendingBufUnbind& a, const PendingBufUnbind& b) {
                  const uint64_t ka = keyOf(a.buffer), kb = keyOf(b.buffer);
                  if (ka != kb) return ka < kb;
                  if (a.offset != b.offset) return a.offset < b.offset;
                  return a.size < b.size;
              });
    out.bufferBinds.reserve(out.rawBufUnbinds.size());
    for (const PendingBufUnbind& u : out.rawBufUnbinds) {
        if (!out.bufferGroups.empty() && out.bufferGroups.back().buffer == u.buffer) {
            VkSparseMemoryBind& prev = out.bufferBinds.back();
            if (u.offset <= prev.resourceOffset + prev.size) {
                const VkDeviceSize end =
                    std::max(prev.resourceOffset + prev.size, u.offset + u.size);
                prev.size = end - prev.resourceOffset;
                continue;
            }
        } else {
            out.bufferGroups.push_back(BufGroup{u.buffer, uint32_t(out.bufferBinds.size()), 0});
        }
        VkSparseMemoryBind b{};
        b.resourceOffset = u.offset;
        b.size = u.size;
        b.memory = VK_NULL_HANDLE;
        out.bufferBinds.push_back(b);
        out.bufferGroups.back().count++;
    }
}

void coalesceReleaseImages(ReleaseScratch& out) {
    auto& raw = out.rawImgUnbinds;
    if (raw.empty()) return;

    auto cmpSubres = [](const PendingImgUnbind& a, const PendingImgUnbind& b) -> int {
        const uint64_t ka = keyOf(a.image), kb = keyOf(b.image);
        if (ka != kb) return ka < kb ? -1 : 1;
        if (a.aspect != b.aspect) return a.aspect < b.aspect ? -1 : 1;
        if (a.mip != b.mip) return a.mip < b.mip ? -1 : 1;
        if (a.layer != b.layer) return a.layer < b.layer ? -1 : 1;
        return 0;
    };
    auto sameSubres = [](const PendingImgUnbind& a, const PendingImgUnbind& b) {
        return a.image == b.image && a.aspect == b.aspect && a.mip == b.mip && a.layer == b.layer;
    };
    auto compactMerge = [&](auto tryMerge) {
        size_t n = 0;
        for (size_t i = 0; i < raw.size(); ++i) {
            if (n > 0 && sameSubres(raw[n - 1], raw[i]) && tryMerge(raw[n - 1], raw[i])) continue;
            if (n != i) raw[n] = raw[i];
            ++n;
        }
        raw.resize(n);
    };

    // Pass 1: merge horizontally along X.
    std::sort(raw.begin(), raw.end(), [&](const PendingImgUnbind& a, const PendingImgUnbind& b) {
        if (const int c = cmpSubres(a, b); c != 0) return c < 0;
        if (a.off.z != b.off.z) return a.off.z < b.off.z;
        if (a.off.y != b.off.y) return a.off.y < b.off.y;
        return a.off.x < b.off.x;
    });
    compactMerge([](PendingImgUnbind& p, const PendingImgUnbind& c) {
        if (p.off.z != c.off.z || p.off.y != c.off.y || p.ext.height != c.ext.height ||
            p.ext.depth != c.ext.depth || (p.ext.width % p.gran.width) != 0 ||
            int64_t(p.off.x) + int64_t(p.ext.width) != int64_t(c.off.x)) {
            return false;
        }
        p.ext.width += c.ext.width;
        return true;
    });

    // Pass 2: merge vertically along Y so full-width bands collapse into 2D unmaps.
    if (raw.size() >= 2) {
        std::sort(raw.begin(), raw.end(),
                  [&](const PendingImgUnbind& a, const PendingImgUnbind& b) {
                      if (const int c = cmpSubres(a, b); c != 0) return c < 0;
                      if (a.off.z != b.off.z) return a.off.z < b.off.z;
                      if (a.off.x != b.off.x) return a.off.x < b.off.x;
                      if (a.ext.width != b.ext.width) return a.ext.width < b.ext.width;
                      return a.off.y < b.off.y;
                  });
        compactMerge([](PendingImgUnbind& p, const PendingImgUnbind& c) {
            if (p.off.z != c.off.z || p.off.x != c.off.x || p.ext.width != c.ext.width ||
                p.ext.depth != c.ext.depth || (p.ext.height % p.gran.height) != 0 ||
                int64_t(p.off.y) + int64_t(p.ext.height) != int64_t(c.off.y)) {
                return false;
            }
            p.ext.height += c.ext.height;
            return true;
        });
    }

    // Pass 3: merge 3D slices along Z when any slice has z > 0.
    const bool has3d =
        std::any_of(raw.begin(), raw.end(), [](const PendingImgUnbind& u) { return u.off.z != 0; });
    if (has3d && raw.size() >= 2) {
        std::sort(raw.begin(), raw.end(),
                  [&](const PendingImgUnbind& a, const PendingImgUnbind& b) {
                      if (const int c = cmpSubres(a, b); c != 0) return c < 0;
                      if (a.off.x != b.off.x) return a.off.x < b.off.x;
                      if (a.ext.width != b.ext.width) return a.ext.width < b.ext.width;
                      if (a.off.y != b.off.y) return a.off.y < b.off.y;
                      if (a.ext.height != b.ext.height) return a.ext.height < b.ext.height;
                      return a.off.z < b.off.z;
                  });
        compactMerge([](PendingImgUnbind& p, const PendingImgUnbind& c) {
            if (p.off.x != c.off.x || p.ext.width != c.ext.width || p.off.y != c.off.y ||
                p.ext.height != c.ext.height || (p.ext.depth % p.gran.depth) != 0 ||
                int64_t(p.off.z) + int64_t(p.ext.depth) != int64_t(c.off.z)) {
                return false;
            }
            p.ext.depth += c.ext.depth;
            return true;
        });
    }

    out.imageBinds.reserve(raw.size());
    for (const PendingImgUnbind& u : raw) {
        VkSparseImageMemoryBind b{};
        b.subresource.aspectMask = u.aspect;
        b.subresource.mipLevel = u.mip;
        b.subresource.arrayLayer = u.layer;
        b.offset = u.off;
        b.extent = u.ext;
        b.memory = VK_NULL_HANDLE;
        if (out.imageGroups.empty() || out.imageGroups.back().image != u.image)
            out.imageGroups.push_back(ImgGroup{u.image, uint32_t(out.imageBinds.size()), 0});
        out.imageBinds.push_back(b);
        out.imageGroups.back().count++;
    }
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
    constexpr uint64_t kMaxTilesPerRelease = 65536;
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
               totals.tiles < kMaxTilesPerRelease) {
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
                    out.rawBufUnbinds.push_back(
                        PendingBufUnbind{t->buffer, VkDeviceSize(runStart) * t->pageSize,
                                         VkDeviceSize(runLen) * t->pageSize});
                    for (uint32_t rp = runStart; rp < runStart + runLen; ++rp)
                        t->markReleased(rp);
                    totals.tiles += runLen;
                    runLen = 0;
                };
                for (uint32_t p = r.firstPage; p < end; ++p) {
                    if (!t->matches(r.expected, p)) {
                        flush();
                        continue;
                    }
                    if (totals.tiles + runLen >= kMaxTilesPerRelease) {
                        flush();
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
                    out.rawImgUnbinds.push_back(PendingImgUnbind{t->image, t->gran, aspect, runMip,
                                                                 runLayer, runOff, runExt});
                    hasRun = false;
                };
                for (uint32_t p = r.firstPage; p < end; ++p) {
                    if (!t->matches(r.expected, p)) {
                        flushImageRun();
                        continue;
                    }
                    if (totals.tiles >= kMaxTilesPerRelease) {
                        flushImageRun();
                        complete = false;
                        break;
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
                        x == runNextX && ext.height == runExt.height && ext.depth == runExt.depth &&
                        (runExt.width % t->gran.width) == 0;
                    if (!contiguous) {
                        flushImageRun();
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
                    t->markReleasedTile(p, mip, layer);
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
    if (ds->retainedBytes > targetBytes && totals.tiles < kMaxTilesPerRelease) scanPass(false);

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

struct FilterCounts {
    uint64_t dropped = 0;
    uint64_t coalesced = 0;
    bool infoMerged = false;
};

FilterCounts filterBufferBinds(DeviceState* ds, const VkBindSparseInfo& in, VkBindSparseInfo& out,
                               Scratch& s, size_t trackerBase) {
    FilterCounts res;
    if (in.bufferBindCount == 0) return res;
    const uint32_t infoStart = uint32_t(s.bufferInfos.size());
    const bool checkCustom = ds->customAllocCount.load(std::memory_order_relaxed) != 0;
    for (uint32_t j = 0; j < in.bufferBindCount; ++j) {
        const VkSparseBufferMemoryBindInfo& bi = in.pBufferBinds[j];
        Tracker* t = s.bufTrackers[trackerBase + j];
        const bool sameAsPrev =
            s.bufferInfos.size() > infoStart && s.bufferInfos.back().buffer == bi.buffer;
        const size_t blockStart = sameAsPrev
                                      ? size_t(s.bufferInfos.back().pBinds - s.bufferBinds.data())
                                      : s.bufferBinds.size();
        const size_t retainStart = s.retains.size();
        uint32_t kept = sameAsPrev ? s.bufferInfos.back().bindCount : 0;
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
                res.dropped++;
                continue;
            }
            if (kept > 0 && tryMergeMemoryBind(s.bufferBinds.back(), b, true)) {
                res.coalesced++;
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
        if (sameAsPrev) {
            s.bufferInfos.back().bindCount = kept;
            res.infoMerged = true;
        } else if (kept != 0) {
            VkSparseBufferMemoryBindInfo oi{};
            oi.buffer = bi.buffer;
            oi.bindCount = kept;
            oi.pBinds = s.bufferBinds.data() + blockStart;
            s.bufferInfos.push_back(oi);
        }
    }
    const uint32_t added = uint32_t(s.bufferInfos.size()) - infoStart;
    if (added != in.bufferBindCount || res.dropped != 0 || res.coalesced != 0 || res.infoMerged) {
        out.bufferBindCount = added;
        out.pBufferBinds = added ? s.bufferInfos.data() + infoStart : nullptr;
    }
    return res;
}

FilterCounts filterImageBinds(DeviceState* ds, const VkBindSparseInfo& in, VkBindSparseInfo& out,
                              Scratch& s, size_t trackerBase) {
    FilterCounts res;
    if (in.imageBindCount == 0) return res;
    const uint32_t infoStart = uint32_t(s.imageInfos.size());
    const bool checkCustom = ds->customAllocCount.load(std::memory_order_relaxed) != 0;
    Tracker* openTracker = nullptr;
    size_t openBlockStart = 0;
    bool hasOpen = false;

    auto finalizeOpenImage = [&]() {
        if (!hasOpen) return;
        if (canCoalesceImageTracker(openTracker)) {
            res.coalesced += coalesceImageSliceYZ(s.imageBinds, openBlockStart, openTracker->gran,
                                                  openTracker->tileByteSize);
            s.imageInfos.back().bindCount = uint32_t(s.imageBinds.size() - openBlockStart);
        }
        openTracker = nullptr;
        hasOpen = false;
    };

    for (uint32_t j = 0; j < in.imageBindCount; ++j) {
        const VkSparseImageMemoryBindInfo& bi = in.pImageBinds[j];
        Tracker* t = s.imgTrackers[trackerBase + j];
        const bool sameAsPrev = hasOpen && s.imageInfos.back().image == bi.image;
        if (!sameAsPrev) finalizeOpenImage();
        const size_t blockStart = sameAsPrev ? openBlockStart : s.imageBinds.size();
        const size_t retainStart = s.retains.size();
        uint32_t kept = sameAsPrev ? uint32_t(s.imageBinds.size() - openBlockStart) : 0;
        const bool canMerge = canCoalesceImageTracker(t);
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
                res.dropped++;
                continue;
            }
            if (canMerge && kept > 0 &&
                tryMergeImageX(s.imageBinds.back(), b, t->gran, t->tileByteSize)) {
                res.coalesced++;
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
        if (sameAsPrev) {
            s.imageInfos.back().bindCount = kept;
            res.infoMerged = true;
        } else if (kept != 0) {
            VkSparseImageMemoryBindInfo oi{};
            oi.image = bi.image;
            oi.bindCount = kept;
            oi.pBinds = s.imageBinds.data() + blockStart;
            s.imageInfos.push_back(oi);
            openTracker = t;
            openBlockStart = blockStart;
            hasOpen = true;
        }
    }
    finalizeOpenImage();

    const uint32_t added = uint32_t(s.imageInfos.size()) - infoStart;
    if (added != in.imageBindCount || res.dropped != 0 || res.coalesced != 0 || res.infoMerged) {
        out.imageBindCount = added;
        out.pImageBinds = added ? s.imageInfos.data() + infoStart : nullptr;
    }
    return res;
}

FilterCounts filterOpaqueBinds(const VkBindSparseInfo& in, VkBindSparseInfo& out, Scratch& s,
                               size_t trackerBase) {
    FilterCounts res;
    if (in.imageOpaqueBindCount == 0) return res;
    const uint32_t infoStart = uint32_t(s.opaqueInfos.size());
    for (uint32_t j = 0; j < in.imageOpaqueBindCount; ++j) {
        const VkSparseImageOpaqueMemoryBindInfo& bi = in.pImageOpaqueBinds[j];
        Tracker* t = s.opaqueTrackers[trackerBase + j];
        const bool sameAsPrev =
            s.opaqueInfos.size() > infoStart && s.opaqueInfos.back().image == bi.image;
        const size_t blockStart = sameAsPrev
                                      ? size_t(s.opaqueInfos.back().pBinds - s.opaqueBinds.data())
                                      : s.opaqueBinds.size();
        uint32_t kept = sameAsPrev ? s.opaqueInfos.back().bindCount : 0;
        std::unique_lock<SpinLock> resourceLock;
        if (t && bi.bindCount != 0) {
            resourceLock = std::unique_lock<SpinLock>(t->mtx);
            recordTouched(s, t->id, t->retainedBytes);
        }
        for (uint32_t k = 0; k < bi.bindCount; ++k) {
            const VkSparseMemoryBind& b = bi.pBinds[k];
            if (t) {
                s.filtered++;
                if (t->filterOpaque(b)) {
                    res.dropped++;
                    continue;
                }
            }
            // Never merge METADATA binds (resourceOffset need not be a linear VA offset).
            if (kept > 0 && tryMergeMemoryBind(s.opaqueBinds.back(), b, false)) {
                res.coalesced++;
                continue;
            }
            s.opaqueBinds.push_back(b);
            kept++;
        }
        if (resourceLock.owns_lock()) resourceLock.unlock();
        if (sameAsPrev) {
            s.opaqueInfos.back().bindCount = kept;
            res.infoMerged = true;
        } else if (kept != 0) {
            VkSparseImageOpaqueMemoryBindInfo oi{};
            oi.image = bi.image;
            oi.bindCount = kept;
            oi.pBinds = s.opaqueBinds.data() + blockStart;
            s.opaqueInfos.push_back(oi);
        }
    }
    const uint32_t added = uint32_t(s.opaqueInfos.size()) - infoStart;
    if (added != in.imageOpaqueBindCount || res.dropped != 0 || res.coalesced != 0 ||
        res.infoMerged) {
        out.imageOpaqueBindCount = added;
        out.pImageOpaqueBinds = added ? s.opaqueInfos.data() + infoStart : nullptr;
    }
    return res;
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
    size_t totalOpaqueInfos = 0, totalOpaqueBinds = 0;
    for (uint32_t i = 0; i < bindInfoCount; ++i) {
        const VkBindSparseInfo& in = pBindInfo[i];
        totalBufferInfos += in.bufferBindCount;
        for (uint32_t j = 0; j < in.bufferBindCount; ++j)
            totalBufferBinds += in.pBufferBinds[j].bindCount;
        totalImageInfos += in.imageBindCount;
        for (uint32_t j = 0; j < in.imageBindCount; ++j)
            totalImageBinds += in.pImageBinds[j].bindCount;
        totalOpaqueInfos += in.imageOpaqueBindCount;
        for (uint32_t j = 0; j < in.imageOpaqueBindCount; ++j)
            totalOpaqueBinds += in.pImageOpaqueBinds[j].bindCount;
    }

    s.clear();
    s.infos.resize(bindInfoCount);
    s.bufferInfos.reserve(totalBufferInfos);
    s.bufferBinds.reserve(totalBufferBinds);
    s.imageInfos.reserve(totalImageInfos);
    s.imageBinds.reserve(totalImageBinds);
    s.opaqueInfos.reserve(totalOpaqueInfos);
    s.opaqueBinds.reserve(totalOpaqueBinds);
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
    uint64_t coalesced = 0;
    bool infoMerged = false;
    size_t bufBase = 0, imgBase = 0, opaqueBase = 0;
    // Filtering runs without mtx; each resource has its own lock.
    for (uint32_t i = 0; i < bindInfoCount; ++i) {
        const VkBindSparseInfo& in = pBindInfo[i];
        VkBindSparseInfo& out = s.infos[i];
        out = in;
        if (hasDeviceGroupBindInfo(in)) {
            invalidateDeviceGroupBatch(ds, in, s, bufBase, imgBase, opaqueBase);
        } else {
            const FilterCounts bf = filterBufferBinds(ds, in, out, s, bufBase);
            const FilterCounts imf = filterImageBinds(ds, in, out, s, imgBase);
            const FilterCounts opf = filterOpaqueBinds(in, out, s, opaqueBase);
            dropped += bf.dropped + imf.dropped + opf.dropped;
            coalesced += bf.coalesced + imf.coalesced + opf.coalesced;
            infoMerged = infoMerged || bf.infoMerged || imf.infoMerged || opf.infoMerged;
        }
        bufBase += in.bufferBindCount;
        imgBase += in.imageBindCount;
        opaqueBase += in.imageOpaqueBindCount;
    }
    // Only surviving binds can make a memory sparse for the first time; a bind
    // that was dropped targets a memory an earlier bind already marked.
    markBatchMemories(ds, bindInfoCount, s.infos.data());

    const bool rebuilt = dropped != 0 || coalesced != 0 || infoMerged;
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
    if (coalesced != 0) ds->stats.bindsCoalesced.fetch_add(coalesced, std::memory_order_relaxed);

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
                    if (r.rawBufUnbinds.empty() && r.rawImgUnbinds.empty()) {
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

    // Sort and coalesce all released unbinds globally outside ds->mtx so
    // interleaved tiles merge into minimal 1D/2D/3D driver bind ops.
    coalesceReleaseBuffers(r);
    coalesceReleaseImages(r);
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
