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

void formatStats(const Stats& st, char* out, size_t n) {
    uint64_t allocations = 0, bindsSubmitted = 0, bindsDropped = 0, bindCalls = 0, filterCalls = 0;
    for (const HotStatStripe& s : st.hot) {
        allocations += rd(s.allocations);
        bindsSubmitted += rd(s.bindsSubmitted);
        bindsDropped += rd(s.bindsDropped);
        bindCalls += rd(s.bindCalls);
        filterCalls += rd(s.filterCalls);
    }
    snprintf(out, n,
             "allocs=%llu reused=%llu quarantined=%llu freedEarly=%llu binds=%llu "
             "dropped=%llu retainedUnbinds=%llu resurrected=%llu destroyDeferred=%llu "
             "releases=%llu missing=%llu filtered=%llu peakQuarantine=%lluMB "
             "peakRetained=%lluMB bindCalls=%llu",
             (unsigned long long)allocations, (unsigned long long)rd(st.memoryReused),
             (unsigned long long)rd(st.memoryQuarantined),
             (unsigned long long)rd(st.memoryFreedEarly), (unsigned long long)bindsSubmitted,
             (unsigned long long)bindsDropped, (unsigned long long)rd(st.unbindsRetained),
             (unsigned long long)rd(st.resourcesResurrected),
             (unsigned long long)rd(st.resourcesDestroyDeferred),
             (unsigned long long)rd(st.releases), (unsigned long long)rd(st.trackerMissing),
             (unsigned long long)filterCalls, (unsigned long long)(rd(st.peakQuarantine) >> 20),
             (unsigned long long)(rd(st.peakRetained) >> 20), (unsigned long long)bindCalls);
}

// Appends one line; failures are ignored.  The frame number orders lines, so no
// clock is read.
void appendStatsFile(const DeviceState* ds, uint64_t frame, const char* line) {
    if (!ds->cfg.statsFile || !ds->cfg.statsFilePath[0]) return;
    FILE* f = fopen(ds->cfg.statsFilePath, "a");
    if (!f) return;
    fprintf(f, "pid=%ld vkdevice=%p frame=%llu %s\n", currentPid(),
            static_cast<const void*>(ds->device), static_cast<unsigned long long>(frame), line);
    fclose(f);
}

} // namespace

// Called at device exit and every cfg.statsEveryFrames presents.
void deviceReport(DeviceState* ds) {
    if (!ds) return;
    char line[512];
    formatStats(ds->stats, line, sizeof(line));
    const uint64_t frame = ds->frames.load(std::memory_order_relaxed);
    logMsg(ds->cfg, "stats: frame=%llu %s", (unsigned long long)frame, line);
    appendStatsFile(ds, frame, line);
}

} // namespace sdelay
