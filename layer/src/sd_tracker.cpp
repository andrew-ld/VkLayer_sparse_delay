// sd_tracker.cpp -- per-resource sparse binding tracker with record compaction.
#include "sd_tracker.h"

#include <algorithm>

namespace sdelay {

bool BindRecord::operator==(const BindRecord& o) const {
    return memory == o.memory && memoryOffset == o.memoryOffset &&
           resourceOffset == o.resourceOffset && size == o.size && ox == o.ox && oy == o.oy &&
           oz == o.oz && ew == o.ew && eh == o.eh && ed == o.ed && aspectMask == o.aspectMask &&
           mipLevel == o.mipLevel && arrayLayer == o.arrayLayer && flags == o.flags &&
           isImageRegion == o.isImageRegion;
}

static inline uint32_t mipDim(uint32_t base, uint32_t mip) {
    if (mip >= 32) return 1u;
    uint32_t v = base >> mip;
    return v ? v : 1u;
}

void Tracker::initBuffer(VkBuffer b, VkDeviceSize size, VkDeviceSize alignment) {
    releaseMemRefs();
    isImage = false;
    hasUntrackedBinds = false;
    buffer = b;
    image = VK_NULL_HANDLE;
    bufferSize = size;
    pageSize = alignment != 0 ? alignment : kBufferPageSize;
    records.clear();
    table.clear();
    tableMask = 0;
    opaquePages.clear();
    retainedBytes = 0;

    uint64_t numPages = size / pageSize + (size % pageSize != 0 ? 1ull : 0ull);
    // On drivers with small buffer alignment (e.g. 4 KiB), fall back to 64 KiB
    // pages for huge virtual buffers rather than disabling tracking outright.
    if (numPages > kMaxTrackedPages && pageSize < kBufferPageSize) {
        pageSize = kBufferPageSize;
        numPages = size / pageSize + (size % pageSize != 0 ? 1ull : 0ull);
    }
    if (numPages == 0 || numPages > kMaxTrackedPages) {
        trackingEnabled = false;
        pages.clear();
        return;
    }
    trackingEnabled = true;
    pages.assign(size_t(numPages), PageState{});
}

void Tracker::initImage(VkImage img, VkExtent3D extent, uint32_t mipLevels, uint32_t layers,
                        VkExtent3D granularity, uint32_t aspect, bool trackable,
                        VkDeviceSize tileBytes) {
    releaseMemRefs();
    isImage = true;
    hasUntrackedBinds = false;
    image = img;
    buffer = VK_NULL_HANDLE;
    tileByteSize = tileBytes != 0 ? tileBytes : kImageTileEstimate;
    gran = granularity;
    aspectMask = aspect;
    layerCount = layers ? layers : 1;
    records.clear();
    table.clear();
    tableMask = 0;
    mips.clear();
    opaquePages.clear();
    perLayerTiles = 0;
    retainedBytes = 0;

    if (!trackable || mipLevels == 0 || layers == 0 || gran.width == 0 || gran.height == 0 ||
        gran.depth == 0 || extent.width == 0 || extent.height == 0 || extent.depth == 0) {
        trackingEnabled = false;
        pages.clear();
        return;
    }

    mips.reserve(mipLevels);
    uint64_t base = 0;
    for (uint32_t m = 0; m < mipLevels; ++m) {
        MipLayout l;
        l.width = mipDim(extent.width, m);
        l.height = mipDim(extent.height, m);
        l.depth = mipDim(extent.depth, m);
        l.tilesX = uint32_t((uint64_t(l.width) + gran.width - 1) / gran.width);
        l.tilesY = uint32_t((uint64_t(l.height) + gran.height - 1) / gran.height);
        l.tilesZ = uint32_t((uint64_t(l.depth) + gran.depth - 1) / gran.depth);
        const uint64_t mipTiles = uint64_t(l.tilesX) * uint64_t(l.tilesY) * uint64_t(l.tilesZ);
        if (mipTiles == 0 || base + mipTiles > kMaxTrackedPages) {
            trackingEnabled = false;
            mips.clear();
            pages.clear();
            return;
        }
        l.pageBase = uint32_t(base);
        base += mipTiles;
        mips.push_back(l);
    }

    const uint64_t totalTiles = base * uint64_t(layerCount);
    if (totalTiles == 0 || totalTiles > kMaxTrackedPages) {
        trackingEnabled = false;
        mips.clear();
        pages.clear();
        return;
    }
    perLayerTiles = uint32_t(base);
    trackingEnabled = true;
    pages.assign(size_t(totalTiles), PageState{});
}

size_t Tracker::recordCap() const {
    size_t cap = pages.size() * 2 + 256;
    if (cap < 8192) cap = 8192;
    constexpr size_t hardCap = size_t(1) << 18;
    static_assert(hardCap < kRecUnknown, "recordCap hardCap must fit in packed PageState");
    if (cap > hardCap) cap = hardCap;
    return cap;
}

uint64_t Tracker::hashRecord(const BindRecord& r) {
    const uint64_t mem = keyOf(r.memory);
    const uint64_t key[10] = {mem,
                              uint64_t(r.memoryOffset),
                              uint64_t(r.resourceOffset),
                              uint64_t(r.size),
                              (uint64_t(uint32_t(r.ox)) << 32) | uint32_t(r.oy),
                              (uint64_t(uint32_t(r.oz)) << 32) | r.ew,
                              (uint64_t(r.eh) << 32) | r.ed,
                              (uint64_t(r.aspectMask) << 32) | r.mipLevel,
                              (uint64_t(r.arrayLayer) << 32) | r.flags,
                              r.isImageRegion ? 1ull : 0ull};
    return hashBytes(0x9e3779b97f4a7c15ull, key, sizeof(key));
}

void Tracker::tableGrow(size_t expected) {
    size_t cap = 64;
    while (cap < expected * 4)
        cap <<= 1;
    table.assign(cap, 0);
    tableMask = uint32_t(cap - 1);
    for (size_t s = 0; s < records.size(); ++s) {
        uint32_t i = uint32_t(hashRecord(records[s])) & tableMask;
        while (table[i] != 0)
            i = (i + 1) & tableMask;
        table[i] = uint32_t(s) + 1;
    }
}

void Tracker::compactRecords() {
    std::vector<uint32_t> remap(records.size(), kRecUnknown);
    std::vector<BindRecord> live;
    live.reserve(std::min(records.size(), pages.size()));

    for (PageState& ps : pages) {
        const uint32_t old = ps.record();
        if (old == kRecUnknown) continue;
        uint32_t mapped = remap[old];
        if (mapped == kRecUnknown) {
            mapped = uint32_t(live.size());
            remap[old] = mapped;
            live.push_back(records[old]);
        }
        ps.setRecord(mapped);
    }

    records.swap(live);
    tableGrow(records.size() + 1);
}

uint32_t Tracker::intern(const BindRecord& r) {
    const uint64_t h = hashRecord(r);
    if (tableMask != 0) {
        uint32_t i = uint32_t(h) & tableMask;
        for (;;) {
            const uint32_t entry = table[i];
            if (entry == 0) break;
            if (records[entry - 1] == r) return entry - 1;
            i = (i + 1) & tableMask;
        }
    }
    if (records.size() >= recordCap()) {
        compactRecords();
        if (records.size() >= recordCap()) return kRecUnknown;
    }
    // Load factor at most 0.5.
    if (tableMask == 0 || (records.size() + 1) * 2 > table.size()) tableGrow(records.size() + 1);

    const uint32_t slot = uint32_t(records.size());
    records.push_back(r);
    uint32_t i = uint32_t(h) & tableMask;
    while (table[i] != 0)
        i = (i + 1) & tableMask;
    table[i] = slot + 1;
    return slot;
}

uint32_t Tracker::internUnboundBuffer(VkDeviceSize resourceOffset, VkDeviceSize size,
                                      uint32_t flags) {
    BindRecord r{};
    r.resourceOffset = resourceOffset;
    r.size = size;
    r.flags = flags;
    r.memory = VK_NULL_HANDLE;
    r.isImageRegion = false;
    return intern(r);
}

uint32_t Tracker::internUnboundTile(uint32_t mip, uint32_t layer) {
    BindRecord r{};
    r.memory = VK_NULL_HANDLE;
    r.isImageRegion = true;
    r.mipLevel = mip;
    r.arrayLayer = layer;
    r.aspectMask = aspectMask;
    return intern(r);
}

bool Tracker::imageMatches(const BindRecord& rec, const BindRecord& cand, int64_t tx0, int64_t ty0,
                           int64_t tz0, int64_t cTilesX, int64_t cTilesY, int64_t tx, int64_t ty,
                           int64_t tz) const {
    if (!rec.isImageRegion || rec.memory != cand.memory || rec.flags != cand.flags ||
        rec.aspectMask != cand.aspectMask || rec.mipLevel != cand.mipLevel ||
        rec.arrayLayer != cand.arrayLayer) {
        return false;
    }
    if (cand.memory == VK_NULL_HANDLE) return true;
    if (rec.ew == 0 || rec.eh == 0 || rec.ed == 0 || rec.ox < 0 || rec.oy < 0 || rec.oz < 0)
        return false;
    if ((uint32_t(rec.ox) % gran.width) != 0 || (uint32_t(rec.oy) % gran.height) != 0 ||
        (uint32_t(rec.oz) % gran.depth) != 0) {
        return false;
    }
    const int64_t rtx0 = rec.ox / int64_t(gran.width);
    const int64_t rty0 = rec.oy / int64_t(gran.height);
    const int64_t rtz0 = rec.oz / int64_t(gran.depth);
    const int64_t rTilesX = (int64_t(rec.ew) + int64_t(gran.width) - 1) / int64_t(gran.width);
    const int64_t rTilesY = (int64_t(rec.eh) + int64_t(gran.height) - 1) / int64_t(gran.height);
    const int64_t rTilesZ = (int64_t(rec.ed) + int64_t(gran.depth) - 1) / int64_t(gran.depth);
    if (tx < rtx0 || tx >= rtx0 + rTilesX || ty < rty0 || ty >= rty0 + rTilesY || tz < rtz0 ||
        tz >= rtz0 + rTilesZ) {
        return false;
    }
    const uint64_t rIdx = uint64_t(tz - rtz0) * uint64_t(rTilesX) * uint64_t(rTilesY) +
                          uint64_t(ty - rty0) * uint64_t(rTilesX) + uint64_t(tx - rtx0);
    const uint64_t cIdx = uint64_t(tz - tz0) * uint64_t(cTilesX) * uint64_t(cTilesY) +
                          uint64_t(ty - ty0) * uint64_t(cTilesX) + uint64_t(tx - tx0);
    return (rec.memoryOffset + rIdx * tileByteSize) == (cand.memoryOffset + cIdx * tileByteSize);
}

bool Tracker::bufferMatches(const BindRecord& rec, const VkSparseMemoryBind& bind,
                            uint32_t page) const {
    if (rec.memory != bind.memory || rec.flags != bind.flags) return false;
    const VkDeviceSize pageStart = VkDeviceSize(page) * pageSize;
    if (pageStart < rec.resourceOffset) return false;
    if (rec.size < pageSize || pageStart - rec.resourceOffset > rec.size - pageSize) return false;
    if (rec.memory == VK_NULL_HANDLE) return true;
    return (rec.memoryOffset + (pageStart - rec.resourceOffset)) ==
           (bind.memoryOffset + (pageStart - bind.resourceOffset));
}

void Tracker::emitRetains(uint32_t p0, uint32_t p1, std::vector<RetainEvent>& out) {
    uint32_t p = p0;
    while (p < p1) {
        if (pages[p].pendingUnbind() || pages[p].record() == kRecUnknown) {
            p++;
            continue;
        }
        const uint32_t rec = pages[p].record();
        uint32_t q = p + 1;
        while (q < p1 && !pages[q].pendingUnbind() && pages[q].record() == rec)
            q++;
        if (records[rec].memory != VK_NULL_HANDLE) {
            RetainEvent ev;
            ev.trackerId = id;
            ev.expected = records[rec];
            ev.firstPage = p;
            ev.pageCount = q - p;
            out.push_back(ev);
        }
        p = q;
    }
}

bool Tracker::filterBuffer(const VkSparseMemoryBind& bind, std::vector<RetainEvent>& retainOut,
                           bool noDefer) {
    if (bind.size == 0) return false;
    if (!trackingEnabled || pages.empty()) {
        noteUntrackedBind(bind.memory);
        return false;
    }

    const VkDeviceSize start = bind.resourceOffset;
    if (start >= bufferSize) {
        noteUntrackedBind(bind.memory);
        return false;
    }
    const VkDeviceSize clampedSize = std::min(bind.size, bufferSize - start);
    const VkDeviceSize end = start + clampedSize;
    if (end <= start) return false;

    const uint32_t p0 = uint32_t(start / pageSize);
    uint32_t p1 = uint32_t(end / pageSize + (end % pageSize != 0 ? 1ull : 0ull));
    if (p1 > pages.size()) p1 = uint32_t(pages.size());
    if (p0 >= p1) {
        noteUntrackedBind(bind.memory);
        return false;
    }

    const bool pageAligned = (start % pageSize) == 0 && (end % pageSize) == 0;

    bool redundant = pageAligned;
    if (redundant) {
        for (uint32_t p = p0; p < p1; ++p) {
            const uint32_t r = pages[p].record();
            if (r == kRecUnknown || !bufferMatches(records[r], bind, p)) {
                redundant = false;
                break;
            }
        }
    }
    if (redundant) {
        if (retainedBytes != 0 || noDefer) {
            for (uint32_t p = p0; p < p1; ++p) {
                setPendingUnbind(p, false);
                if (noDefer) pages[p].setNoDefer(true);
            }
        }
        return true;
    }

    if (deferUnbind && bind.memory == VK_NULL_HANDLE && pageAligned) {
        bool canRetain = true;
        for (uint32_t p = p0; p < p1; ++p) {
            const uint32_t r = pages[p].record();
            if (r == kRecUnknown || records[r].memory == VK_NULL_HANDLE || pages[p].noDefer()) {
                canRetain = false;
                break;
            }
        }
        if (canRetain) {
            emitRetains(p0, p1, retainOut);
            for (uint32_t p = p0; p < p1; ++p)
                setPendingUnbind(p, true);
            return true;
        }
    }

    const uint32_t rec = internBindRecord(bind);
    if (pageAligned) {
        if (rec == kRecUnknown) noteUntrackedBind(bind.memory);
        for (uint32_t p = p0; p < p1; ++p)
            setRecord(p, rec, noDefer);
    } else {
        bool notedUntracked = false;
        for (uint32_t p = p0; p < p1; ++p) {
            const VkDeviceSize pageStart = VkDeviceSize(p) * pageSize;
            const bool fullyInside = (pageStart >= start) && (pageStart + pageSize <= end);
            const uint32_t targetRec = fullyInside ? rec : kRecUnknown;
            if (targetRec == kRecUnknown && !notedUntracked) {
                noteUntrackedBind(bind.memory);
                notedUntracked = true;
            }
            setRecord(p, targetRec, noDefer);
        }
    }
    return false;
}

uint32_t Tracker::internBindRecord(const VkSparseMemoryBind& bind) {
    BindRecord r{};
    r.memory = bind.memory;
    r.memoryOffset = bind.memory ? bind.memoryOffset : 0;
    r.resourceOffset = bind.resourceOffset;
    r.size = bind.size;
    r.flags = bind.flags;
    r.isImageRegion = false;
    return intern(r);
}

bool Tracker::decodeTile(uint32_t page, uint32_t* mip, uint32_t* layer, uint32_t* x, uint32_t* y,
                         uint32_t* z) const {
    if (perLayerTiles == 0 || page >= pages.size()) return false;
    const uint32_t l = page / perLayerTiles;
    const uint32_t rem = page % perLayerTiles;
    for (uint32_t m = 0; m < mips.size(); ++m) {
        const MipLayout& ml = mips[m];
        const uint32_t count = ml.tilesX * ml.tilesY * ml.tilesZ;
        if (rem < ml.pageBase + count) {
            const uint32_t idx = rem - ml.pageBase;
            *mip = m;
            *layer = l;
            *x = idx % ml.tilesX;
            *y = (idx / ml.tilesX) % ml.tilesY;
            *z = idx / (ml.tilesX * ml.tilesY);
            return true;
        }
    }
    return false;
}

void Tracker::tileGeometry(uint32_t mip, uint32_t x, uint32_t y, uint32_t z, VkOffset3D* origin,
                           VkExtent3D* extent) const {
    const MipLayout& ml = mips[mip];
    const uint32_t ox = x * gran.width;
    const uint32_t oy = y * gran.height;
    const uint32_t oz = z * gran.depth;
    if (origin) {
        origin->x = int32_t(ox);
        origin->y = int32_t(oy);
        origin->z = int32_t(oz);
    }
    if (extent) {
        extent->width = std::max(1u, std::min(gran.width, ml.width - ox));
        extent->height = std::max(1u, std::min(gran.height, ml.height - oy));
        extent->depth = std::max(1u, std::min(gran.depth, ml.depth - oz));
    }
}

VkOffset3D Tracker::tileOrigin(uint32_t page) const {
    uint32_t m, l, x, y, z;
    VkOffset3D o{0, 0, 0};
    if (!decodeTile(page, &m, &l, &x, &y, &z)) return o;
    tileGeometry(m, x, y, z, &o, nullptr);
    return o;
}

VkExtent3D Tracker::tileExtent(uint32_t page) const {
    uint32_t m, l, x, y, z;
    VkExtent3D e{1, 1, 1};
    if (!decodeTile(page, &m, &l, &x, &y, &z)) return e;
    tileGeometry(m, x, y, z, nullptr, &e);
    return e;
}

bool Tracker::filterImage(const VkSparseImageMemoryBind& bind, std::vector<RetainEvent>& retainOut,
                          bool noDefer) {
    if (!isImage || !trackingEnabled || pages.empty()) {
        noteUntrackedBind(bind.memory);
        return false;
    }
    const uint32_t mip = bind.subresource.mipLevel;
    const uint32_t layer = bind.subresource.arrayLayer;
    if (mip >= mips.size() || layer >= layerCount || bind.extent.width == 0 ||
        bind.extent.height == 0 || bind.extent.depth == 0 || bind.offset.x < 0 ||
        bind.offset.y < 0 || bind.offset.z < 0) {
        noteUntrackedBind(bind.memory);
        return false;
    }

    const MipLayout& ml = mips[mip];
    const int64_t x0 = bind.offset.x, y0 = bind.offset.y, z0 = bind.offset.z;
    const int64_t x1 = x0 + int64_t(bind.extent.width);
    const int64_t y1 = y0 + int64_t(bind.extent.height);
    const int64_t z1 = z0 + int64_t(bind.extent.depth);

    const int64_t tx0 = std::max<int64_t>(0, x0 / int64_t(gran.width));
    const int64_t ty0 = std::max<int64_t>(0, y0 / int64_t(gran.height));
    const int64_t tz0 = std::max<int64_t>(0, z0 / int64_t(gran.depth));
    const int64_t tx1 =
        std::min<int64_t>(ml.tilesX, (x1 + int64_t(gran.width) - 1) / int64_t(gran.width));
    const int64_t ty1 =
        std::min<int64_t>(ml.tilesY, (y1 + int64_t(gran.height) - 1) / int64_t(gran.height));
    const int64_t tz1 =
        std::min<int64_t>(ml.tilesZ, (z1 + int64_t(gran.depth) - 1) / int64_t(gran.depth));
    if (tx0 >= tx1 || ty0 >= ty1 || tz0 >= tz1) {
        noteUntrackedBind(bind.memory);
        return false;
    }

    BindRecord cand{};
    cand.memory = bind.memory;
    cand.memoryOffset = bind.memory ? bind.memoryOffset : 0;
    cand.isImageRegion = true;
    cand.aspectMask = bind.subresource.aspectMask ? bind.subresource.aspectMask : aspectMask;
    cand.mipLevel = mip;
    cand.arrayLayer = layer;
    cand.ox = bind.offset.x;
    cand.oy = bind.offset.y;
    cand.oz = bind.offset.z;
    cand.ew = bind.extent.width;
    cand.eh = bind.extent.height;
    cand.ed = bind.extent.depth;
    cand.flags = bind.flags;

    const uint32_t layerBase = layer * perLayerTiles + ml.pageBase;
    const uint32_t plane = ml.tilesX * ml.tilesY;

    // Exact condition for every tile in [tx0,tx1) x [ty0,ty1) x [tz0,tz1) to be
    // completely covered by the bind region (including clamped edge tiles).
    const bool allFull =
        (tx0 * int64_t(gran.width) >= x0) &&
        (std::min<int64_t>(int64_t(ml.width), tx1 * int64_t(gran.width)) <= x1) &&
        (ty0 * int64_t(gran.height) >= y0) &&
        (std::min<int64_t>(int64_t(ml.height), ty1 * int64_t(gran.height)) <= y1) &&
        (tz0 * int64_t(gran.depth) >= z0) &&
        (std::min<int64_t>(int64_t(ml.depth), tz1 * int64_t(gran.depth)) <= z1);

    const int64_t cTilesX = tx1 - tx0;
    const int64_t cTilesY = ty1 - ty0;
    bool redundant = allFull;
    for (int64_t tz = tz0; tz < tz1 && redundant; ++tz)
        for (int64_t ty = ty0; ty < ty1 && redundant; ++ty) {
            const uint32_t row = layerBase + uint32_t(tz * plane + ty * ml.tilesX);
            for (int64_t tx = tx0; tx < tx1; ++tx) {
                const uint32_t r = pages[row + uint32_t(tx)].record();
                if (r == kRecUnknown ||
                    (!(records[r] == cand) && !imageMatches(records[r], cand, tx0, ty0, tz0,
                                                            cTilesX, cTilesY, tx, ty, tz))) {
                    redundant = false;
                    break;
                }
            }
        }
    if (redundant) {
        if (retainedBytes != 0 || noDefer) {
            for (int64_t tz = tz0; tz < tz1; ++tz)
                for (int64_t ty = ty0; ty < ty1; ++ty) {
                    const uint32_t row = layerBase + uint32_t(tz * plane + ty * ml.tilesX);
                    for (int64_t tx = tx0; tx < tx1; ++tx) {
                        const uint32_t idx = row + uint32_t(tx);
                        setPendingUnbind(idx, false);
                        if (noDefer) pages[idx].setNoDefer(true);
                    }
                }
        }
        return true;
    }

    if (deferUnbind && bind.memory == VK_NULL_HANDLE && allFull) {
        bool canRetain = true;
        for (int64_t tz = tz0; tz < tz1 && canRetain; ++tz)
            for (int64_t ty = ty0; ty < ty1 && canRetain; ++ty) {
                const uint32_t row = layerBase + uint32_t(tz * plane + ty * ml.tilesX);
                for (int64_t tx = tx0; tx < tx1; ++tx) {
                    const PageState ps = pages[row + uint32_t(tx)];
                    const uint32_t r = ps.record();
                    if (r == kRecUnknown || records[r].memory == VK_NULL_HANDLE || ps.noDefer()) {
                        canRetain = false;
                        break;
                    }
                }
            }
        if (canRetain) {
            for (int64_t tz = tz0; tz < tz1; ++tz)
                for (int64_t ty = ty0; ty < ty1; ++ty) {
                    const uint32_t rowStart =
                        layerBase + uint32_t(tz * plane + ty * ml.tilesX + tx0);
                    emitRetains(rowStart, rowStart + uint32_t(tx1 - tx0), retainOut);
                }
            for (int64_t tz = tz0; tz < tz1; ++tz)
                for (int64_t ty = ty0; ty < ty1; ++ty) {
                    const uint32_t row = layerBase + uint32_t(tz * plane + ty * ml.tilesX);
                    for (int64_t tx = tx0; tx < tx1; ++tx)
                        setPendingUnbind(row + uint32_t(tx), true);
                }
            return true;
        }
    }

    const uint32_t rec = intern(cand);
    if (allFull) {
        if (rec == kRecUnknown) noteUntrackedBind(bind.memory);
        for (int64_t tz = tz0; tz < tz1; ++tz)
            for (int64_t ty = ty0; ty < ty1; ++ty) {
                const uint32_t row = layerBase + uint32_t(tz * plane + ty * ml.tilesX);
                for (int64_t tx = tx0; tx < tx1; ++tx)
                    setRecord(row + uint32_t(tx), rec, noDefer);
            }
    } else {
        auto fullyCovered = [&](int64_t tx, int64_t ty, int64_t tz) {
            const int64_t px0 = tx * int64_t(gran.width);
            const int64_t px1 = std::min<int64_t>(int64_t(ml.width), px0 + int64_t(gran.width));
            const int64_t py0 = ty * int64_t(gran.height);
            const int64_t py1 = std::min<int64_t>(int64_t(ml.height), py0 + int64_t(gran.height));
            const int64_t pz0 = tz * int64_t(gran.depth);
            const int64_t pz1 = std::min<int64_t>(int64_t(ml.depth), pz0 + int64_t(gran.depth));
            return px0 >= x0 && px1 <= x1 && py0 >= y0 && py1 <= y1 && pz0 >= z0 && pz1 <= z1;
        };
        bool notedUntracked = false;
        for (int64_t tz = tz0; tz < tz1; ++tz)
            for (int64_t ty = ty0; ty < ty1; ++ty) {
                const uint32_t row = layerBase + uint32_t(tz * plane + ty * ml.tilesX);
                for (int64_t tx = tx0; tx < tx1; ++tx) {
                    const uint32_t targetRec = fullyCovered(tx, ty, tz) ? rec : kRecUnknown;
                    if (targetRec == kRecUnknown && !notedUntracked) {
                        noteUntrackedBind(bind.memory);
                        notedUntracked = true;
                    }
                    setRecord(row + uint32_t(tx), targetRec, noDefer);
                }
            }
    }
    return false;
}

bool Tracker::filterOpaque(const VkSparseMemoryBind& bind) {
    if (bind.size == 0) return false;
    constexpr uint64_t kMaxOpaqueBindPages = 4096;
    constexpr size_t kMaxOpaquePages = 65536;
    if (!isImage || !trackingEnabled || tileByteSize == 0 ||
        (bind.flags & VK_SPARSE_MEMORY_BIND_METADATA_BIT) != 0 ||
        (bind.resourceOffset % tileByteSize) != 0 || (bind.size % tileByteSize) != 0) {
        noteUntrackedBind(bind.memory);
        return false;
    }
    const uint64_t pageCount = bind.size / tileByteSize;
    if (pageCount == 0 || pageCount > kMaxOpaqueBindPages ||
        opaquePages.size() + pageCount > kMaxOpaquePages) {
        noteUntrackedBind(bind.memory);
        return false;
    }

    const uint64_t basePage = bind.resourceOffset / tileByteSize;
    const VkDeviceSize memBase = bind.memory ? bind.memoryOffset : 0;
    bool redundant = true;
    for (uint64_t k = 0; k < pageCount; ++k) {
        auto it = opaquePages.find(basePage + k);
        if (it == opaquePages.end() || it->second.memory != bind.memory ||
            it->second.flags != bind.flags ||
            (bind.memory != VK_NULL_HANDLE &&
             it->second.memoryOffset != memBase + k * tileByteSize)) {
            redundant = false;
            break;
        }
    }
    if (redundant) return true;

    for (uint64_t k = 0; k < pageCount; ++k) {
        OpaquePage& op = opaquePages[basePage + k];
        const VkDeviceMemory oldMem = op.memory;
        const VkDeviceMemory newMem = bind.memory;
        if (oldMem != newMem) {
            if (newMem != VK_NULL_HANDLE) addMemRef(keyOf(newMem));
            if (oldMem != VK_NULL_HANDLE) subMemRef(keyOf(oldMem));
        }
        op.memory = newMem;
        op.memoryOffset = newMem ? (memBase + k * tileByteSize) : 0;
        op.flags = bind.flags;
    }
    return false;
}

void Tracker::markReleasedTile(uint32_t page, uint32_t mip, uint32_t layer) {
    if (page >= pages.size()) return;
    const uint32_t rec = internUnboundTile(mip, layer);
    setRecord(page, rec, false);
}

void Tracker::markReleased(uint32_t page) {
    if (page >= pages.size()) return;
    if (isImage) {
        uint32_t m, l, x, y, z;
        if (!decodeTile(page, &m, &l, &x, &y, &z)) return;
        markReleasedTile(page, m, l);
    } else {
        const VkDeviceSize fullSize = std::max(bufferSize, VkDeviceSize(pages.size()) * pageSize);
        const uint32_t rec = internUnboundBuffer(0, fullSize, 0);
        setRecord(page, rec, false);
    }
}

void Tracker::setPendingUnbind(uint32_t page, bool val) {
    if (pages[page].pendingUnbind() == val) return;
    pages[page].setPendingUnbind(val);
    if (val)
        retainedBytes += pageByteSize();
    else
        retainedBytes -= pageByteSize();
}

void Tracker::addMemRef(uint64_t key) {
    uint32_t& count = memPages[key];
    if (count++ == 0 && sink) sink->attachMemory(key);
}

void Tracker::subMemRef(uint64_t key) {
    auto it = memPages.find(key);
    if (it == memPages.end()) return;
    if (--it->second == 0) {
        memPages.erase(it);
        if (sink) sink->detachMemory(key);
    }
}

void Tracker::noteUntrackedBind(VkDeviceMemory memory) {
    hasUntrackedBinds = true;
    if (memory != VK_NULL_HANDLE && sink) sink->markUncacheable(keyOf(memory));
}

void Tracker::invalidateAll() {
    hasUntrackedBinds = true;
    // Pin memories from pages that already had a deferred unbind: the app
    // considers them unbound and may free them before this resource dies.
    if (sink) {
        for (const PageState& ps : pages) {
            const uint32_t r = ps.record();
            if (!ps.pendingUnbind() || r == kRecUnknown) continue;
            const VkDeviceMemory mem = records[r].memory;
            if (mem == VK_NULL_HANDLE) continue;
            const uint64_t key = keyOf(mem);
            if (std::find(errorPinnedMems.begin(), errorPinnedMems.end(), key) ==
                errorPinnedMems.end()) {
                errorPinnedMems.push_back(key);
                sink->attachMemory(key);
            }
        }
        for (const auto& entry : memPages)
            sink->markUncacheable(entry.first);
    }
    for (uint32_t p = 0; p < pages.size(); ++p)
        setRecord(p, kRecUnknown, false);
    for (const auto& entry : opaquePages) {
        if (entry.second.memory != VK_NULL_HANDLE) subMemRef(keyOf(entry.second.memory));
    }
    opaquePages.clear();
}

// Only writer of a page's record, so memory counts and retainedBytes stay exact.
void Tracker::setRecord(uint32_t page, uint32_t rec, bool noDefer) {
    if (page >= pages.size()) return;
    const PageState prev = pages[page];
    const uint32_t old = prev.record();
    const VkDeviceMemory oldMem = old == kRecUnknown ? VK_NULL_HANDLE : records[old].memory;
    const VkDeviceMemory newMem = rec == kRecUnknown ? VK_NULL_HANDLE : records[rec].memory;
    if (oldMem != newMem) {
        if (newMem != VK_NULL_HANDLE) addMemRef(keyOf(newMem));
        if (oldMem != VK_NULL_HANDLE) subMemRef(keyOf(oldMem));
    }
    pages[page].packed = (rec & kRecMask) | (noDefer ? kPageFlagNoDefer : 0u);
    if (prev.pendingUnbind()) retainedBytes -= pageByteSize();
}

void Tracker::releaseMemRefs() {
    if (sink) {
        for (const auto& entry : memPages)
            sink->detachMemory(entry.first);
        for (uint64_t key : errorPinnedMems)
            sink->detachMemory(key);
    }
    memPages.clear();
    errorPinnedMems.clear();
}

uint32_t Tracker::pagesFor(uint64_t key) const {
    auto it = memPages.find(key);
    return it == memPages.end() ? 0 : it->second;
}

} // namespace sdelay
