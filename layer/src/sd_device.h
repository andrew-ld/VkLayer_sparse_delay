// sd_device.h -- per-device state and the deferred deallocation policy.
#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <unordered_map>
#include <utility>
#include <vector>
#include <vulkan/vulkan.h>

#include "sd_clock.h"
#include "sd_config.h"
#include "sd_driver.h"
#include "sd_tracker.h"

namespace sdelay {

// Default VkMemoryPriorityAllocateInfoEXT::priority when omitted is 0.5f.
inline constexpr uint32_t kDefaultPriorityBits = 0x3F000000u;

inline uint32_t priorityToBits(float priority) {
    const float canonical = (priority == 0.0f) ? 0.0f : priority;
    uint32_t bits = 0;
    std::memcpy(&bits, &canonical, sizeof(bits));
    return bits;
}

struct MemoryRec {
    VkDeviceMemory handle = VK_NULL_HANDLE;
    VkDeviceSize size = 0;
    uint32_t typeIndex = 0;
    uint32_t allocFlags = 0;
    uint32_t priorityBits = kDefaultPriorityBits;
    uint32_t bdaAlignment = 0;
    bool sparse = false;      // has been referenced by a sparse bind
    bool quarantined = false; // freed by app, still owned by the layer
    bool cacheable = false;   // may be handed back out from the reuse pool
    bool inPool = false;      // currently indexed in ds->pools
    bool dirtyPool = false;   // flipped to !cacheable while quarantined in ds->quarantine
    bool customAlloc = false; // allocated with application VkAllocationCallbacks
    bool hostMapped = false;  // currently host-mapped via vkMapMemory/2
    uint64_t stamp = 0;
    bool hasAlloc = false;
    VkAllocationCallbacks alloc{};
};

struct PoolKey {
    uint32_t typeIndex = 0;
    uint32_t flags = 0;
    uint32_t priorityBits = kDefaultPriorityBits;
    uint32_t bdaAlignment = 0;
    VkDeviceSize size = 0;
    bool operator==(const PoolKey& o) const {
        return typeIndex == o.typeIndex && flags == o.flags && priorityBits == o.priorityBits &&
               bdaAlignment == o.bdaAlignment && size == o.size;
    }
};

struct PoolKeyHash {
    size_t operator()(const PoolKey& k) const {
        uint64_t h = uint64_t(k.size) * 0x9E3779B97F4A7C15ull;
        h ^= uint64_t(k.typeIndex) * 0xC2B2AE3D27D4EB4Full;
        h ^= uint64_t(k.flags) * 0x165667B19E3779F9ull;
        h ^= uint64_t(k.priorityBits) * 0x85EBCA77C2B2AE63ull;
        h ^= uint64_t(k.bdaAlignment) * 0x27D4EB2F165667C5ull;
        return size_t(mix64(h));
    }
};

struct ImageDesc {
    VkImageCreateInfo ci{};
    VkExtent3D gran{0, 0, 0};
    VkDeviceSize tileByteSize = kImageTileEstimate;
    uint32_t aspectMask = 0;
    uint64_t hash = 0;
    bool cacheable = false;
    bool trackable = false;
    bool hasCompressionControl = false;
    uint32_t compressionFlags = 0;
    std::vector<uint32_t> queueFamilies;
    std::vector<VkFormat> viewFormats;
    std::vector<uint32_t> compressionFixedRateFlags;
};

struct BufferDesc {
    VkBufferCreateInfo ci{};
    VkDeviceSize alignment = kBufferPageSize;
    VkDeviceSize memSize = 0;
    uint32_t bdaAlignment = 0;
    uint64_t hash = 0;
    bool cacheable = false;
    std::vector<uint32_t> queueFamilies;
};

struct CachedRes {
    bool isImage = false;
    VkImage image = VK_NULL_HANDLE;
    VkBuffer buffer = VK_NULL_HANDLE;
    uint64_t seq = 0;
    ImageDesc imageDesc;
    BufferDesc bufferDesc;
};

struct RetainedRange {
    uint64_t trackerId = 0;
    BindRecord expected;
    uint32_t firstPage = 0;
    uint32_t pageCount = 0;
    uint64_t stamp = 0;
    int queueSlot = -1;
};

// Keeps memory and resource handles alive until the release vkQueueBindSparse
// fence has signaled (and for memory, every submit <= stamp completed).
struct PendingRelease {
    VkFence fence = VK_NULL_HANDLE;
    int queueSlot = -1;
    uint64_t stamp = 0;
    bool fenceSignaled = false;
    std::vector<uint64_t> memKeys;
    std::vector<uint64_t> bufferKeys;
    std::vector<uint64_t> imageKeys;
    std::vector<uint64_t> trackerIds;
};

struct DeferredResDestroy {
    bool isImage = false;
    VkImage image = VK_NULL_HANDLE;
    VkBuffer buffer = VK_NULL_HANDLE;
    bool hasAlloc = false;
    VkAllocationCallbacks alloc{};
};

// Per-thread stripe for hot-path counters so concurrent threads do not bounce
// one shared cache line on every bind or allocation.
struct alignas(64) HotStatStripe {
    std::atomic<uint64_t> allocations{0};
    std::atomic<uint64_t> frees{0};
    std::atomic<uint64_t> bindCalls{0};
    std::atomic<uint64_t> bindsSubmitted{0};
    std::atomic<uint64_t> bindsSkipped{0};
    std::atomic<uint64_t> bindFastPath{0};
    std::atomic<uint64_t> bindsDropped{0};
    std::atomic<uint64_t> filterCalls{0};
};
static_assert(sizeof(HotStatStripe) == 64, "HotStatStripe must fit in one cache line");

// Atomics: the statistics line is written from the present thread.
struct Stats {
    static constexpr uint32_t kStripes = 16;
    HotStatStripe hot[kStripes];

    static uint32_t stripeIndex() {
        static std::atomic<uint32_t> nextId{0};
        thread_local const uint32_t id =
            nextId.fetch_add(1, std::memory_order_relaxed) & (kStripes - 1);
        return id;
    }
    HotStatStripe& local() { return hot[stripeIndex()]; }

    std::atomic<uint64_t> allocNonCacheable{0};
    std::atomic<uint64_t> memoryReused{0};
    std::atomic<VkDeviceSize> reusedBytes{0};
    std::atomic<uint64_t> memoryQuarantined{0};
    std::atomic<uint64_t> memoryFreedEarly{0};
    std::atomic<VkDeviceSize> freedEarlyBytes{0};
    std::atomic<uint64_t> evictBatches{0};
    std::atomic<uint64_t> evictMultiBatches{0};
    std::atomic<uint64_t> evictMaxBatch{0};
    std::atomic<uint64_t> evictSoftDeferred{0};
    std::atomic<uint64_t> oomRetries{0};
    std::atomic<uint64_t> bindsCoalesced{0};
    std::atomic<uint64_t> unbindsRetained{0};
    std::atomic<uint64_t> releases{0};
    std::atomic<uint64_t> releaseOps{0};
    std::atomic<uint64_t> releaseTiles{0};
    std::atomic<VkDeviceSize> releasedBytes{0};
    std::atomic<uint64_t> releaseSoftDeferred{0};
    std::atomic<uint64_t> releaseWaits{0};
    std::atomic<uint64_t> retainedCompactions{0};
    std::atomic<uint64_t> resourceCreates{0};
    std::atomic<uint64_t> resourceDestroys{0};
    std::atomic<uint64_t> resourcesResurrected{0};
    std::atomic<uint64_t> resourcesDestroyDeferred{0};
    std::atomic<uint64_t> trackerMissing{0};
    std::atomic<uint64_t> trackerInvalidations{0};
    std::atomic<VkDeviceSize> peakQuarantine{0};
    std::atomic<VkDeviceSize> peakRetained{0};
};

struct DeviceState : public MemRefSink {
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    Config cfg;
    DriverFns drv;
    PFN_vkGetDeviceProcAddr nextGDPA = nullptr;
    std::vector<QueueKind> queueFamilyKinds;

    // Read-mostly flags isolated from mutable locks and counters.
    alignas(64) std::atomic<bool> sparseActive{false};
    std::atomic<uint32_t> customAllocCount{0};

    // Fast-path atomic mirrors read lock-free before acquiring ds->mtx.
    alignas(64) std::atomic<VkDeviceSize> quarantineBytes{0};
    std::atomic<VkDeviceSize> retainedBytesAtomic{0};
    std::atomic<uint32_t> pendingReleaseCount{0};
    std::atomic<uint32_t> releaseBusyCount{0};
    std::atomic<uint32_t> deferredDestroyCount{0};
    std::atomic<uint32_t> nonCacheableCount{0};
    std::atomic<uint32_t> dirtyPoolCount{0}; // pooled quarantined memories flipped non-cacheable

    SafetyClock clock;
    alignas(64) std::mutex mtx;
    // Shared-read lock for imageTrackers/bufferTrackers so concurrent binds
    // resolve trackers without taking ds->mtx.  Lock order: mtx -> trackerMtx -> t->mtx -> memMtx.
    alignas(64) std::shared_mutex trackerMtx;
    // Guards `mem` and `memTrackers`, so bind filtering never holds mtx.
    alignas(64) std::mutex memMtx;

    // Freed sparse memory, kept alive until it is provably unused.
    std::unordered_map<uint64_t, MemoryRec> mem;
    // Trackers + in-flight release batches holding at least one ref per memory.
    std::unordered_map<uint64_t, uint32_t> memTrackers;
    std::unordered_map<PoolKey, std::deque<VkDeviceMemory>, PoolKeyHash> pools;
    std::vector<VkDeviceMemory> quarantine;
    // Non-cacheable quarantined memories waiting solely to be freed, kept
    // separate so eviction does not scan cacheable quarantine entries.
    std::vector<VkDeviceMemory> nonCacheableQuarantine;

    // Binding state: one tracker per live sparse resource.
    std::unordered_map<uint64_t, std::unique_ptr<Tracker>> imageTrackers;
    std::unordered_map<uint64_t, std::unique_ptr<Tracker>> bufferTrackers;
    std::unordered_map<uint64_t, Tracker*> trackerById;
    std::unordered_map<uint64_t, ImageDesc> images;
    std::unordered_map<uint64_t, BufferDesc> buffers;
    // Tiles the application unbound but the layer kept mapped.
    std::vector<RetainedRange> retained;
    // In-flight release unbinds whose memories and handles stay pinned until safe.
    std::vector<PendingRelease> pendingReleases;
    std::vector<PendingRelease> freePendingReleases;
    std::vector<VkFence> freeReleaseFences;
    std::unordered_map<uint64_t, uint32_t> releaseBusyBuffers;
    std::unordered_map<uint64_t, uint32_t> releaseBusyImages;
    std::vector<DeferredResDestroy> deferredResDestroys;
    std::condition_variable releaseCv;
    uint32_t activeReleaseSubmits = 0;

    // Destroyed sparse resources, kept for an identical recreate.
    std::vector<CachedRes> cache;
    std::unordered_multimap<uint64_t, size_t> cacheIndex; // create-info hash -> slot
    std::vector<size_t> cacheFree;
    std::deque<std::pair<size_t, uint64_t>> cacheFifo; // (slot, seq) FIFO eviction queue
    uint64_t nextCacheSeq = 0;

    uint64_t nextTrackerId = 0;
    // Tombstones in `quarantine` left by reused handles; drives compaction.
    uint32_t quarantineStale = 0;
    VkDeviceSize retainedBytes = 0;
    // Presents seen, one per frame; drives the periodic statistics line.
    std::atomic<uint64_t> frames{0};
    Stats stats;

    void attachMemory(uint64_t key) override;
    void detachMemory(uint64_t key) override;
    void markUncacheable(uint64_t key) override;
};

void deviceDestroy(DeviceState* ds);

// Runs the layer-side teardown, so no path can drop the state without it.
struct DeviceStateDeleter {
    void operator()(DeviceState* ds) const { deviceDestroy(ds); }
};
using DevicePtr = std::unique_ptr<DeviceState, DeviceStateDeleter>;

DevicePtr deviceCreate(VkInstance instance, VkPhysicalDevice phys, VkDevice device,
                       const VkDeviceCreateInfo* ci, const DriverFns* fns);
void deviceReport(DeviceState* ds);
void deviceWaitIdle(DeviceState* ds);
void deviceQueueWaitIdle(DeviceState* ds, int clockSlot);

VkResult dAllocateMemory(DeviceState* ds, const VkMemoryAllocateInfo* info,
                         const VkAllocationCallbacks* alloc, VkDeviceMemory* out);
void dFreeMemory(DeviceState* ds, VkDeviceMemory memory, const VkAllocationCallbacks* alloc);
VkResult dMapMemory(DeviceState* ds, VkDeviceMemory memory, VkDeviceSize offset, VkDeviceSize size,
                    VkMemoryMapFlags flags, void** ppData);
void dUnmapMemory(DeviceState* ds, VkDeviceMemory memory);
#ifdef VK_KHR_map_memory2
VkResult dMapMemory2(DeviceState* ds, const VkMemoryMapInfoKHR* info, void** ppData,
                     bool preferKHR);
VkResult dUnmapMemory2(DeviceState* ds, const VkMemoryUnmapInfoKHR* info, bool preferKHR);
#endif
#ifdef VK_EXT_pageable_device_local_memory
void dSetDeviceMemoryPriorityEXT(DeviceState* ds, VkDeviceMemory memory, float priority);
#endif
VkResult dCreateImage(DeviceState* ds, const VkImageCreateInfo* ci,
                      const VkAllocationCallbacks* alloc, VkImage* out);
void dDestroyImage(DeviceState* ds, VkImage image, const VkAllocationCallbacks* alloc);
VkResult dCreateBuffer(DeviceState* ds, const VkBufferCreateInfo* ci,
                       const VkAllocationCallbacks* alloc, VkBuffer* out);
void dDestroyBuffer(DeviceState* ds, VkBuffer buffer, const VkAllocationCallbacks* alloc);
VkResult dQueueBindSparse(DeviceState* ds, VkQueue queue, int clockSlot, uint32_t bindInfoCount,
                          const VkBindSparseInfo* pBindInfo, VkFence fence);
// Submits the retained unbinds the budget can no longer hold, on `queue`.
void releaseRetained(DeviceState* ds, VkQueue queue, int clockSlot);

} // namespace sdelay
