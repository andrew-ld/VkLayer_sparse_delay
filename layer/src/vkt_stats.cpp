// vkt_stats.cpp -- the statistics line.
#include "vkt_device.h"

#include <atomic>
#include <cstdint>
#include <cstdio>

#include "vkt_util.h"

namespace vktuning {

namespace {

int formatSparseStats(const DeviceState* ds, char* out, size_t n) {
    const Stats& st = ds->stats;
    uint64_t allocations = 0, frees = 0, bindCalls = 0, bindsSubmitted = 0;
    uint64_t bindsSkipped = 0, bindFastPath = 0, bindsDropped = 0, filterCalls = 0;
    for (const HotStatStripe& s : st.hot) {
        allocations += loadRelaxed(s.allocations);
        frees += loadRelaxed(s.frees);
        bindCalls += loadRelaxed(s.bindCalls);
        bindsSubmitted += loadRelaxed(s.bindsSubmitted);
        bindsSkipped += loadRelaxed(s.bindsSkipped);
        bindFastPath += loadRelaxed(s.bindFastPath);
        bindsDropped += loadRelaxed(s.bindsDropped);
        filterCalls += loadRelaxed(s.filterCalls);
    }
    const uint64_t releaseOps = loadRelaxed(st.releaseOps);
    const uint64_t releaseTiles = loadRelaxed(st.releaseTiles);
    const uint64_t releaseCoalesced = subSat(releaseTiles, releaseOps);
    return snprintf(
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
        asUll(allocations), asUll(loadRelaxed(st.allocNonCacheable)), asUll(frees),
        asUll(loadRelaxed(st.memoryReused)), asUll(loadRelaxed(st.reusedBytes) >> 20),
        asUll(loadRelaxed(st.memoryQuarantined)), asUll(loadRelaxed(st.memoryFreedEarly)),
        asUll(loadRelaxed(st.freedEarlyBytes) >> 20), asUll(loadRelaxed(st.evictBatches)),
        asUll(loadRelaxed(st.evictMultiBatches)), asUll(loadRelaxed(st.evictMaxBatch)),
        asUll(loadRelaxed(st.evictSoftDeferred)), asUll(loadRelaxed(st.oomRetries)),
        asUll(loadRelaxed(ds->quarantineBytes) >> 20), asUll(loadRelaxed(st.peakQuarantine) >> 20),
        asUll(bindCalls), asUll(bindsSubmitted), asUll(bindsSkipped), asUll(bindFastPath),
        asUll(filterCalls), asUll(bindsDropped), asUll(loadRelaxed(st.bindsCoalesced)),
        asUll(loadRelaxed(st.unbindsRetained)), asUll(loadRelaxed(st.releases)),
        asUll(releaseTiles), asUll(releaseOps), asUll(releaseCoalesced),
        asUll(loadRelaxed(st.releaseSoftDeferred)), asUll(loadRelaxed(st.releasedBytes) >> 20),
        asUll(loadRelaxed(st.releaseWaits)), asUll(loadRelaxed(st.retainedCompactions)),
        asUll(loadRelaxed(ds->retainedBytesAtomic) >> 20),
        asUll(loadRelaxed(st.peakRetained) >> 20), asUll(loadRelaxed(ds->pendingReleaseCount)),
        asUll(loadRelaxed(st.resourceCreates)), asUll(loadRelaxed(st.resourceDestroys)),
        asUll(loadRelaxed(st.resourcesResurrected)),
        asUll(loadRelaxed(st.resourcesDestroyDeferred)), asUll(loadRelaxed(st.trackerMissing)),
        asUll(loadRelaxed(st.trackerInvalidations)));
}

void formatPacerStats(const DeviceState* ds, const PacerStatsSnapshot& ps, char* out, size_t n) {
    const int wrote = snprintf(
        out, n,
        " paceFps=%.2f targetFps=%.2f gpuBusy=%.1f%% gpuActive=%.3fms qDelay=%lluus "
        "ftAvg=%.3fms ftP99=%.3fms ftMax=%.3fms ftJitter=%lluus gpuWork=%.3fms "
        "workEnv=%.3fms headroom=%.3fms scanErr=%lldus compBias=%lldus jitDelay=%.3fms "
        "spin=%lluus depth=%u vrr=%d vrrHz=%.0f-%.0f btr=%d missed=%llu reanchors=%llu",
        ps.actualFps, ps.targetFps, ps.gpuBusyPct, double(ps.gpuActiveAvgNs) * 1e-6,
        asUll(ps.gpuQueueDelayNs / 1000), double(ps.ftAvgNs) * 1e-6, double(ps.ftP99Ns) * 1e-6,
        double(ps.ftMaxNs) * 1e-6, asUll(ps.ftJitterNs / 1000), double(ps.gpuWorkAvgNs) * 1e-6,
        double(ps.workEnvelopeNs) * 1e-6, double(ps.compositorHeadroomNs) * 1e-6,
        static_cast<long long>(ps.scanErrAvgNs / 1000),
        static_cast<long long>(ps.compositorBiasNs / 1000), double(ps.jitDelayAvgNs) * 1e-6,
        asUll(ps.spinTailNs / 1000), ps.pipelineDepth, int(ps.vrrActive), ps.minVrrHz, ps.maxVrrHz,
        int(ps.btrActive), asUll(ps.missedTargets), asUll(ps.reanchors));
    const uint64_t tsDropped = ds->pacer.gpuTracker.droppedSubmits();
    if (tsDropped > 0 && wrote > 0 && size_t(wrote) < n)
        snprintf(out + wrote, n - size_t(wrote), " tsDrop=%llu", asUll(tsDropped));
}

// Appends one line; failures are ignored.  The frame number orders lines, so no clock is read.
void appendStatsFile(const DeviceState* ds, uint64_t frame, const char* line) {
    if (!ds->cfg.statsFile || !ds->cfg.statsFilePath[0]) return;
    FILE* f = fopen(ds->cfg.statsFilePath, "a");
    if (!f) return;
    fprintf(f, "pid=%ld vkdevice=%p frame=%llu %s\n", currentPid(),
            static_cast<const void*>(ds->device), asUll(frame), line);
    fclose(f);
}

} // namespace

// Called at device exit and every cfg.statsEveryFrames presents.
void deviceReport(DeviceState* ds) {
    if (!ds) return;
    char line[2048];
    const int pos = formatSparseStats(ds, line, sizeof(line));
    PacerStatsSnapshot ps{};
    if (pos > 0 && size_t(pos) < sizeof(line) && dGetPacerStats(ds, &ps))
        formatPacerStats(ds, ps, line + pos, sizeof(line) - size_t(pos));
    const uint64_t frame = loadRelaxed(ds->frames);
    logMsg(ds->cfg, "stats: frame=%llu %s", asUll(frame), line);
    appendStatsFile(ds, frame, line);
}

} // namespace vktuning
