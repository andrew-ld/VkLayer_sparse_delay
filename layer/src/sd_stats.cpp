// sd_stats.cpp -- the statistics line.
#include "sd_device.h"

#include <atomic>
#include <cstdint>
#include <cstdio>

#include "sd_util.h"

namespace sdelay {

namespace {

template <typename T> inline T rd(const std::atomic<T>& v) {
    return v.load(std::memory_order_relaxed);
}

inline unsigned long long u64(uint64_t v) {
    return static_cast<unsigned long long>(v);
}

void formatStats(const DeviceState* ds, char* out, size_t n) {
    const Stats& st = ds->stats;
    uint64_t allocations = 0, frees = 0, bindCalls = 0, bindsSubmitted = 0;
    uint64_t bindsSkipped = 0, bindFastPath = 0, bindsDropped = 0, filterCalls = 0;
    for (const HotStatStripe& s : st.hot) {
        allocations += rd(s.allocations);
        frees += rd(s.frees);
        bindCalls += rd(s.bindCalls);
        bindsSubmitted += rd(s.bindsSubmitted);
        bindsSkipped += rd(s.bindsSkipped);
        bindFastPath += rd(s.bindFastPath);
        bindsDropped += rd(s.bindsDropped);
        filterCalls += rd(s.filterCalls);
    }
    const uint64_t releaseOps = rd(st.releaseOps);
    const uint64_t releaseTiles = rd(st.releaseTiles);
    const uint64_t releaseCoalesced = subSat(releaseTiles, releaseOps);
    snprintf(
        out, n,
        "allocs=%llu allocNonCacheable=%llu frees=%llu reused=%llu reusedMB=%llu "
        "quarantined=%llu freedEarly=%llu freedEarlyMB=%llu evictBatches=%llu "
        "evictMulti=%llu evictMaxBatch=%llu evictDeferred=%llu oomRetries=%llu "
        "quarantineMB=%llu peakQuarantine=%lluMB bindCalls=%llu binds=%llu bindsSkipped=%llu "
        "bindFastPath=%llu filtered=%llu dropped=%llu bindsCoalesced=%llu retainedUnbinds=%llu "
        "releases=%llu releaseTiles=%llu releaseOps=%llu releaseCoalesced=%llu "
        "releaseDeferred=%llu "
        "releasedMB=%llu releaseWaits=%llu retainedCompactions=%llu retainedMB=%llu "
        "peakRetained=%lluMB pendingReleases=%llu resCreates=%llu resDestroys=%llu "
        "resurrected=%llu destroyDeferred=%llu missing=%llu invalidations=%llu",
        u64(allocations), u64(rd(st.allocNonCacheable)), u64(frees), u64(rd(st.memoryReused)),
        u64(rd(st.reusedBytes) >> 20), u64(rd(st.memoryQuarantined)), u64(rd(st.memoryFreedEarly)),
        u64(rd(st.freedEarlyBytes) >> 20), u64(rd(st.evictBatches)), u64(rd(st.evictMultiBatches)),
        u64(rd(st.evictMaxBatch)), u64(rd(st.evictSoftDeferred)), u64(rd(st.oomRetries)),
        u64(rd(ds->quarantineBytes) >> 20), u64(rd(st.peakQuarantine) >> 20), u64(bindCalls),
        u64(bindsSubmitted), u64(bindsSkipped), u64(bindFastPath), u64(filterCalls),
        u64(bindsDropped), u64(rd(st.bindsCoalesced)), u64(rd(st.unbindsRetained)),
        u64(rd(st.releases)), u64(releaseTiles), u64(releaseOps), u64(releaseCoalesced),
        u64(rd(st.releaseSoftDeferred)), u64(rd(st.releasedBytes) >> 20), u64(rd(st.releaseWaits)),
        u64(rd(st.retainedCompactions)), u64(rd(ds->retainedBytesAtomic) >> 20),
        u64(rd(st.peakRetained) >> 20), u64(rd(ds->pendingReleaseCount)),
        u64(rd(st.resourceCreates)), u64(rd(st.resourceDestroys)), u64(rd(st.resourcesResurrected)),
        u64(rd(st.resourcesDestroyDeferred)), u64(rd(st.trackerMissing)),
        u64(rd(st.trackerInvalidations)));
}

// Appends one line; failures are ignored.  The frame number orders lines, so no
// clock is read.
void appendStatsFile(const DeviceState* ds, uint64_t frame, const char* line) {
    if (!ds->cfg.statsFile || !ds->cfg.statsFilePath[0]) return;
    FILE* f = fopen(ds->cfg.statsFilePath, "a");
    if (!f) return;
    fprintf(f, "pid=%ld vkdevice=%p frame=%llu %s\n", currentPid(),
            static_cast<const void*>(ds->device), u64(frame), line);
    fclose(f);
}

} // namespace

// Called at device exit and every cfg.statsEveryFrames presents.
void deviceReport(DeviceState* ds) {
    if (!ds) return;
    char line[1280];
    formatStats(ds, line, sizeof(line));
    const uint64_t frame = ds->frames.load(std::memory_order_relaxed);
    logMsg(ds->cfg, "stats: frame=%llu %s", u64(frame), line);
    appendStatsFile(ds, frame, line);
}

} // namespace sdelay
