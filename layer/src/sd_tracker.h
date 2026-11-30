// sd_tracker.h -- per-resource sparse binding state: which memory and offset
// every page or tile is bound to.  No Vulkan calls, so it tests without a device.
#pragma once

#include <cstdint>
#include <unordered_map>
#include <vector>
#include <vulkan/vulkan.h>

#include "sd_util.h"

namespace sdelay {

constexpr VkDeviceSize kBufferPageSize = 64ull * 1024ull;
constexpr VkDeviceSize kImageTileEstimate = 64ull * 1024ull;
constexpr uint32_t kRecMask = 0x3FFFFFFFu;
constexpr uint32_t kRecUnknown = kRecMask;
constexpr uint32_t kPageFlagNoDefer = 1u << 30;
constexpr uint32_t kPageFlagPendingUnbind = 1u << 31;
constexpr uint64_t kMaxTrackedPages = 1ull << 20; // 1M pages max per resource

struct BindRecord {
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkDeviceSize memoryOffset = 0;
    VkDeviceSize resourceOffset = 0; // buffers
    VkDeviceSize size = 0;           // buffers
    int32_t ox = 0, oy = 0, oz = 0;  // image region offset (texels)
    uint32_t ew = 0, eh = 0, ed = 0; // image region extent (texels)
    uint32_t aspectMask = 0;
    uint32_t mipLevel = 0;
    uint32_t arrayLayer = 0;
    uint32_t flags = 0;
    bool isImageRegion = false;

    bool operator==(const BindRecord& o) const;
};

// Packed 4-byte page entry: bits 0..29 record index (kRecUnknown if unknown),
// bit 30 noDefer (custom allocator), bit 31 pendingUnbind (retained by layer).
struct PageState {
    uint32_t packed = kRecUnknown;

    uint32_t record() const { return packed & kRecMask; }
    bool pendingUnbind() const { return (packed & kPageFlagPendingUnbind) != 0; }
    bool noDefer() const { return (packed & kPageFlagNoDefer) != 0; }
    void setRecord(uint32_t r) { packed = (packed & ~kRecMask) | (r & kRecMask); }
    void setPendingUnbind(bool v) {
        if (v)
            packed |= kPageFlagPendingUnbind;
        else
            packed &= ~kPageFlagPendingUnbind;
    }
    void setNoDefer(bool v) {
        if (v)
            packed |= kPageFlagNoDefer;
        else
            packed &= ~kPageFlagNoDefer;
    }
};
static_assert(sizeof(PageState) == 4, "PageState must fit in 4 bytes");

struct MipLayout {
    uint32_t tilesX = 1, tilesY = 1, tilesZ = 1;
    uint32_t pageBase = 0;
    uint32_t width = 0, height = 0, depth = 0;
};

// Pages whose binding was kept after an unbind.  Stores the expected record by
// value so record-table compaction never invalidates it.
struct RetainEvent {
    uint64_t trackerId = 0;
    BindRecord expected;
    uint32_t firstPage = 0;
    uint32_t pageCount = 0;
};

// Implemented by the device.  Trackers report memory use, so "is this
// allocation still bound?" is one lookup rather than a scan over pages.
struct MemRefSink {
    virtual ~MemRefSink() = default;
    virtual void attachMemory(uint64_t key) = 0;
    virtual void detachMemory(uint64_t key) = 0;
    // Prevents pool reuse of memories touched by untracked, opaque, or partial
    // binds without pinning them until resource destruction.
    virtual void markUncacheable(uint64_t key) = 0;
};

class Tracker {
public:
    // Guards this resource's page table.
    SpinLock mtx;
    uint64_t id = 0;
    bool isImage = false;
    bool trackingEnabled = true;
    bool hasUntrackedBinds = false;
    bool deferUnbind = true;
    VkBuffer buffer = VK_NULL_HANDLE;
    VkImage image = VK_NULL_HANDLE;
    VkDeviceSize bufferSize = 0;
    VkDeviceSize pageSize = kBufferPageSize;
    VkDeviceSize tileByteSize = kImageTileEstimate;
    VkExtent3D gran{1, 1, 1};
    uint32_t aspectMask = 0;
    uint32_t layerCount = 1;
    std::vector<MipLayout> mips;
    uint32_t perLayerTiles = 0;
    std::vector<BindRecord> records;
    std::vector<PageState> pages;
    VkDeviceSize retainedBytes = 0;
    MemRefSink* sink = nullptr;

    void setSink(MemRefSink* s) { sink = s; }
    // Live pages bound to one memory, for tests and assertions.
    uint32_t pagesFor(uint64_t key) const;
    // True while any tracked page, deferred-unbind error pin, or untracked bind
    // may still map memory.
    bool hasLivePages() const {
        return !memPages.empty() || !errorPinnedMems.empty() || hasUntrackedBinds;
    }
    void noteUntrackedBind(VkDeviceMemory memory);
    void noteOpaqueBind(VkDeviceMemory memory) { noteUntrackedBind(memory); }
    // Drop page-level tracking state after a failed driver submit so retries are
    // forwarded and the resource is never resurrected with stale bindings.
    void invalidateAll();
    // Drop every reference this tracker holds; called when it is destroyed.
    void releaseMemRefs();

    void initBuffer(VkBuffer b, VkDeviceSize size, VkDeviceSize alignment = kBufferPageSize);
    void initImage(VkImage img, VkExtent3D extent, uint32_t mipLevels, uint32_t layers,
                   VkExtent3D granularity, uint32_t aspect, bool trackable = true,
                   VkDeviceSize tileBytes = kImageTileEstimate);

    // true: the bind changes nothing and can be dropped; false: forward it.
    bool filterBuffer(const VkSparseMemoryBind& bind, std::vector<RetainEvent>& retainOut,
                      bool noDefer = false);
    bool filterImage(const VkSparseImageMemoryBind& bind, std::vector<RetainEvent>& retainOut,
                     bool noDefer = false);
    // Tracks non-metadata opaque (mip-tail) pages so backing chunks stay poolable.
    bool filterOpaque(const VkSparseMemoryBind& bind);

    bool matches(const BindRecord& expected, uint32_t page) const {
        if (page >= pages.size() || !pages[page].pendingUnbind()) return false;
        const uint32_t r = pages[page].record();
        return r != kRecUnknown && records[r] == expected;
    }

    // Turn a retained page back into an actually unbound page.
    void markReleased(uint32_t page);
    void markReleasedTile(uint32_t page, uint32_t mip, uint32_t layer);

    VkDeviceSize pageByteSize() const { return isImage ? tileByteSize : pageSize; }

    bool decodeTile(uint32_t page, uint32_t* mip, uint32_t* layer, uint32_t* x, uint32_t* y,
                    uint32_t* z) const;
    void tileGeometry(uint32_t mip, uint32_t x, uint32_t y, uint32_t z, VkOffset3D* origin,
                      VkExtent3D* extent) const;
    VkOffset3D tileOrigin(uint32_t page) const;
    VkExtent3D tileExtent(uint32_t page) const;

private:
    struct OpaquePage {
        VkDeviceMemory memory = VK_NULL_HANDLE;
        VkDeviceSize memoryOffset = 0;
        uint32_t flags = 0;
    };

    // Live pages per memory handle; the sink hears only zero crossings.
    std::unordered_map<uint64_t, uint32_t> memPages;
    std::unordered_map<uint64_t, OpaquePage> opaquePages;
    // Populated only on driver bind failure for memories that already had
    // deferred unbinds, so they are never freed while still mapped on the GPU.
    std::vector<uint64_t> errorPinnedMems;

    void setRecord(uint32_t page, uint32_t rec, bool noDefer = false);
    void setPendingUnbind(uint32_t page, bool val);
    void addMemRef(uint64_t key);
    void subMemRef(uint64_t key);

    size_t recordCap() const;
    static uint64_t hashRecord(const BindRecord& r);
    void tableGrow(size_t expected);
    void compactRecords();
    uint32_t intern(const BindRecord& r);
    uint32_t internBindRecord(const VkSparseMemoryBind& bind);
    uint32_t internUnboundBuffer(VkDeviceSize resourceOffset, VkDeviceSize size, uint32_t flags);
    uint32_t internUnboundTile(uint32_t mip, uint32_t layer);
    bool bufferMatches(const BindRecord& rec, const VkSparseMemoryBind& bind, uint32_t page) const;
    bool imageMatches(const BindRecord& rec, const BindRecord& cand, int64_t tx0, int64_t ty0,
                      int64_t tz0, int64_t cTilesX, int64_t cTilesY, int64_t tx, int64_t ty,
                      int64_t tz) const;
    void emitRetains(uint32_t p0, uint32_t p1, std::vector<RetainEvent>& out);

    // Open addressing over `records`: slot + 1, zero empty.
    std::vector<uint32_t> table;
    uint32_t tableMask = 0;
};

} // namespace sdelay
