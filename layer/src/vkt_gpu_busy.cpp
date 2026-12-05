// vkt_gpu_busy.cpp -- GFX+Compute hardware timestamp injection and interval-union GPU busy math.
#include "vkt_gpu_busy.h"

#include <algorithm>
#include <cstring>

#include "vkt_constants.h"
#include "vkt_device.h"
#include "vkt_util.h"

namespace vktuning {

namespace {

size_t knownSubmitPNextSize(VkStructureType st) {
    switch (st) {
    case VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO:
        return sizeof(VkTimelineSemaphoreSubmitInfo);
    case VK_STRUCTURE_TYPE_DEVICE_GROUP_SUBMIT_INFO:
        return sizeof(VkDeviceGroupSubmitInfo);
    case VK_STRUCTURE_TYPE_PROTECTED_SUBMIT_INFO:
        return sizeof(VkProtectedSubmitInfo);
    case VK_STRUCTURE_TYPE_PERFORMANCE_QUERY_SUBMIT_INFO_KHR:
        return sizeof(VkPerformanceQuerySubmitInfoKHR);
    case VK_STRUCTURE_TYPE_FRAME_BOUNDARY_EXT:
        return sizeof(VkFrameBoundaryEXT);
    case VK_STRUCTURE_TYPE_LATENCY_SUBMISSION_PRESENT_ID_NV:
        return sizeof(VkLatencySubmissionPresentIdNV);
    default:
        return 0;
    }
}

bool shouldSkipSubmitV1(const VkSubmitInfo& s) {
    const auto* prot =
        findPNext<VkProtectedSubmitInfo>(s.pNext, VK_STRUCTURE_TYPE_PROTECTED_SUBMIT_INFO);
    if (prot && prot->protectedSubmit == VK_TRUE) return true;
    const auto* dg =
        findPNext<VkDeviceGroupSubmitInfo>(s.pNext, VK_STRUCTURE_TYPE_DEVICE_GROUP_SUBMIT_INFO);
    return dg && dg->commandBufferCount > 0;
}

struct SubmitSpan {
    int32_t firstIdx = -1;
    int32_t lastIdx = -1;
    bool hasExternalWaits = false;
};

template <typename SubmitT, typename SkipFn, typename CbCountFn, typename WaitCountFn>
bool findSubmitSpan(uint32_t submitCount, const SubmitT* submits, SkipFn&& shouldSkip,
                    CbCountFn&& cbCount, WaitCountFn&& waitCount, SubmitSpan* out) {
    SubmitSpan span{};
    for (uint32_t i = 0; i < submitCount; ++i) {
        if (shouldSkip(submits[i])) return false;
        if (cbCount(submits[i]) > 0) {
            if (span.firstIdx < 0) span.firstIdx = static_cast<int32_t>(i);
            span.lastIdx = static_cast<int32_t>(i);
        }
    }
    if (span.firstIdx < 0) return false;
    for (int32_t i = 0; i <= span.firstIdx; ++i) {
        if (waitCount(submits[i]) > 0) {
            span.hasExternalWaits = true;
            break;
        }
    }
    *out = span;
    return true;
}

template <typename ItemT>
void wrapSubmitItems(const ItemT* firstItems, uint32_t firstCount, const ItemT* lastItems,
                     uint32_t lastCount, bool sameSubmit, const ItemT& beginItem,
                     const ItemT& endItem, std::vector<ItemT>* outFirst,
                     std::vector<ItemT>* outLast) {
    if (sameSubmit) {
        outFirst->reserve(firstCount + 2);
        outFirst->push_back(beginItem);
        outFirst->insert(outFirst->end(), firstItems, firstItems + firstCount);
        outFirst->push_back(endItem);
        return;
    }
    outFirst->reserve(firstCount + 1);
    outFirst->push_back(beginItem);
    outFirst->insert(outFirst->end(), firstItems, firstItems + firstCount);

    outLast->reserve(lastCount + 1);
    outLast->insert(outLast->end(), lastItems, lastItems + lastCount);
    outLast->push_back(endItem);
}

bool patchTimelineSignalV1(VkSubmitInfo* lastSub, VkSemaphore timelineSem, uint64_t sigVal,
                           std::vector<VkSemaphore>* sigSems, std::vector<uint64_t>* sigVals,
                           VkTimelineSemaphoreSubmitInfo* patchedTl,
                           std::vector<std::vector<uint8_t>>* pnextCopies) {
    sigSems->reserve(lastSub->signalSemaphoreCount + 1);
    if (lastSub->signalSemaphoreCount > 0 && lastSub->pSignalSemaphores)
        sigSems->insert(sigSems->end(), lastSub->pSignalSemaphores,
                        lastSub->pSignalSemaphores + lastSub->signalSemaphoreCount);
    sigSems->push_back(timelineSem);

    sigVals->assign(sigSems->size(), 0);
    sigVals->back() = sigVal;

    *patchedTl = VkTimelineSemaphoreSubmitInfo{};
    patchedTl->sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO;

    const auto* origTl = findPNext<VkTimelineSemaphoreSubmitInfo>(
        lastSub->pNext, VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO);
    if (origTl) {
        if (origTl->signalSemaphoreValueCount > 0 && origTl->pSignalSemaphoreValues) {
            const uint32_t copyN = std::min<uint32_t>(origTl->signalSemaphoreValueCount,
                                                      lastSub->signalSemaphoreCount);
            for (uint32_t i = 0; i < copyN; ++i)
                (*sigVals)[i] = origTl->pSignalSemaphoreValues[i];
        }
        patchedTl->waitSemaphoreValueCount = origTl->waitSemaphoreValueCount;
        patchedTl->pWaitSemaphoreValues = origTl->pWaitSemaphoreValues;
        patchedTl->signalSemaphoreValueCount = static_cast<uint32_t>(sigVals->size());
        patchedTl->pSignalSemaphoreValues = sigVals->data();
        patchedTl->pNext = origTl->pNext;

        std::vector<const VkBaseInStructure*> prefix;
        for (const auto* p = static_cast<const VkBaseInStructure*>(lastSub->pNext); p;
             p = p->pNext) {
            if (p == reinterpret_cast<const VkBaseInStructure*>(origTl)) break;
            if (knownSubmitPNextSize(p->sType) == 0) return false;
            prefix.push_back(p);
        }
        lastSub->pNext = copyPNextChain(prefix, patchedTl, knownSubmitPNextSize, pnextCopies);
    } else {
        patchedTl->signalSemaphoreValueCount = static_cast<uint32_t>(sigVals->size());
        patchedTl->pSignalSemaphoreValues = sigVals->data();
        patchedTl->pNext = lastSub->pNext;
        lastSub->pNext = patchedTl;
    }

    lastSub->signalSemaphoreCount = static_cast<uint32_t>(sigSems->size());
    lastSub->pSignalSemaphores = sigSems->data();
    return true;
}

bool hasTimestampDriverFns(const DriverFns& drv) {
    return drv.CreateCommandPool && drv.DestroyCommandPool && drv.AllocateCommandBuffers &&
           drv.BeginCommandBuffer && drv.EndCommandBuffer && drv.CmdResetQueryPool &&
           drv.CmdWriteTimestamp && drv.CreateQueryPool && drv.DestroyQueryPool &&
           drv.GetQueryPoolResults && drv.CreateSemaphore && drv.DestroySemaphore &&
           drv.GetSemaphoreCounterValue;
}

bool recordTimestampPair(DeviceState* ds, VkQueryPool qp, VkCommandBuffer beginCb,
                         VkCommandBuffer endCb, uint32_t slot) {
    VkCommandBufferBeginInfo cbbi{};
    cbbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;

    if (ds->drv.BeginCommandBuffer(beginCb, &cbbi) != VK_SUCCESS) return false;
    ds->drv.CmdResetQueryPool(beginCb, qp, slot * 2, 2);
    ds->drv.CmdWriteTimestamp(beginCb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qp, slot * 2);
    if (ds->drv.EndCommandBuffer(beginCb) != VK_SUCCESS) return false;

    if (ds->drv.BeginCommandBuffer(endCb, &cbbi) != VK_SUCCESS) return false;
    ds->drv.CmdWriteTimestamp(endCb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp, slot * 2 + 1);
    return ds->drv.EndCommandBuffer(endCb) == VK_SUCCESS;
}

} // namespace

// ----------------------------------------------------------- GpuBusyAccumulator

void GpuBusyAccumulator::reset() {
    intervals_.clear();
    frameEnds_.clear();
    lastFrameEndNs_ = 0;
    frameActiveSamples_.clear();
    activeEnvelopeNs_ = 0;
    dampedQueueDelayNs_ = 0;
    lastTelemetry_ = GpuBusyTelemetry{};
}

void GpuBusyAccumulator::addSubmitSample(const GpuSubmitSample& s) {
    if (s.beginMonoNs == 0 || s.endMonoNs <= s.beginMonoNs) return;
    if (s.endMonoNs - s.beginMonoNs > kMaxSingleIntervalNs) return;

    uint64_t qDelay = 0;
    bool hasQDelay = false;
    if (!s.hasExternalWaits && s.submitMonoNs > 0) {
        qDelay = std::min(subSat(s.beginMonoNs, s.submitMonoNs), kMaxQueueDelayNs);
        hasQDelay = true;
    }
    intervals_.push(Interval{s.beginMonoNs, s.endMonoNs, s.submitMonoNs, qDelay, hasQDelay});
}

uint64_t GpuBusyAccumulator::unionDurationInWindow(uint64_t winStart, uint64_t winEnd) const {
    if (winEnd <= winStart || intervals_.empty()) return 0;

    clipScratch_.clear();
    for (uint32_t i = 0; i < intervals_.count(); ++i) {
        const Interval& iv = intervals_[i];
        if (iv.endNs <= winStart || iv.beginNs >= winEnd) continue;
        const uint64_t a = std::max(iv.beginNs, winStart);
        const uint64_t b = std::min(iv.endNs, winEnd);
        if (b > a) clipScratch_.push_back(Interval{a, b, iv.submitNs, 0, false});
    }
    if (clipScratch_.empty()) return 0;

    std::sort(clipScratch_.begin(), clipScratch_.end(),
              [](const Interval& x, const Interval& y) { return x.beginNs < y.beginNs; });

    uint64_t total = 0;
    uint64_t curA = clipScratch_[0].beginNs;
    uint64_t curB = clipScratch_[0].endNs;
    for (size_t i = 1; i < clipScratch_.size(); ++i) {
        const Interval& iv = clipScratch_[i];
        // Bridge short GPU-side gaps (CP/IB switches, cross-queue handoffs, compositor/scheduler
        // preemptions) strictly when the next submit was already queued on the CPU before curB
        // finished on the GPU, leaving genuine CPU idle gaps and long waits unbridged.
        const bool queuedGapBridge = iv.beginNs > curB &&
                                     (iv.beginNs - curB) <= kMaxQueuedGpuGapNs && iv.submitNs > 0 &&
                                     iv.submitNs <= curB + kQueuedSubmitSlackNs;
        if (iv.beginNs <= curB || queuedGapBridge) {
            if (iv.endNs > curB) curB = iv.endNs;
        } else {
            total += (curB - curA);
            curA = iv.beginNs;
            curB = iv.endNs;
        }
    }
    total += (curB - curA);
    return total;
}

void GpuBusyAccumulator::updateDampedQueueDelay(uint64_t prevEnd, uint64_t frameEnd) {
    // Damped anti-ping-pong queuing delay strictly for wait-free submits in this frame.
    uint64_t minFrameDelay = UINT64_MAX;
    bool foundFrameDelay = false;
    for (uint32_t i = 0; i < intervals_.count(); ++i) {
        const Interval& iv = intervals_[i];
        if (!iv.hasQueueDelay) continue;
        if (iv.endNs <= frameEnd && (prevEnd == 0 || iv.endNs > prevEnd)) {
            if (iv.queueDelayNs < minFrameDelay) {
                minFrameDelay = iv.queueDelayNs;
                foundFrameDelay = true;
            }
        }
    }
    if (foundFrameDelay) {
        const int64_t nextQ = -(dampedQueueDelayNs_ / 4) + static_cast<int64_t>(minFrameDelay / 2);
        dampedQueueDelayNs_ = std::max<int64_t>(0, nextQ);
    } else if (dampedQueueDelayNs_ > 0) {
        dampedQueueDelayNs_ = (dampedQueueDelayNs_ * 3) / 4;
    }
}

void GpuBusyAccumulator::updateActiveEnvelope(uint64_t frameActive) {
    if (frameActive == 0) return;
    frameActiveSamples_.push(frameActive);
    // P65 over a compact 16-frame window tracks sustained GPU load and reacts quickly to
    // real scene cuts without letting isolated depth>=2 framing/qDelay spikes drag FPS down.
    const uint64_t targetEnv = frameActiveSamples_.percentile(65);
    if (activeEnvelopeNs_ == 0 || targetEnv > activeEnvelopeNs_)
        activeEnvelopeNs_ = targetEnv;
    else
        activeEnvelopeNs_ = decayToward(activeEnvelopeNs_, targetEnv, 3);
}

uint64_t GpuBusyAccumulator::selectBusyWindowStart(uint64_t prevEnd, uint64_t frameEnd) const {
    // Choose a complete-frame window [winStart, frameEnd] spanning ~180 ms
    // (capped at kMaxBusyWindowNs) so active spans and inter-frame idle gaps align cleanly.
    uint64_t winStart = prevEnd;
    for (uint32_t back = 1; back < frameEnds_.count(); ++back) {
        const uint64_t cand = frameEnds_.fromNewest(back);
        if (cand == 0 || cand >= frameEnd) continue;
        const uint64_t span = frameEnd - cand;
        if (span > kMaxBusyWindowNs) break;
        winStart = cand;
        if (span >= kTargetBusyWindowNs) break;
    }
    return winStart;
}

GpuBusyTelemetry GpuBusyAccumulator::onFrameCompleted(uint64_t frameGpuEndMonoNs) {
    if (frameGpuEndMonoNs == 0) return lastTelemetry_;
    if (lastFrameEndNs_ > 0 && frameGpuEndMonoNs <= lastFrameEndNs_) return lastTelemetry_;

    const uint64_t prevEnd = lastFrameEndNs_;
    lastFrameEndNs_ = frameGpuEndMonoNs;
    frameEnds_.push(frameGpuEndMonoNs);

    updateDampedQueueDelay(prevEnd, frameGpuEndMonoNs);
    if (prevEnd == 0 || intervals_.empty()) return lastTelemetry_;

    // Long stall / pause: keep tracking fresh from this boundary.
    if (frameGpuEndMonoNs - prevEnd > kMaxSingleIntervalNs) return lastTelemetry_;

    const uint64_t frameActive = unionDurationInWindow(prevEnd, frameGpuEndMonoNs);
    updateActiveEnvelope(frameActive);

    const uint64_t winStart = selectBusyWindowStart(prevEnd, frameGpuEndMonoNs);
    const uint64_t winSpan = frameGpuEndMonoNs - winStart;
    if (winSpan == 0) return lastTelemetry_;

    const uint64_t unionBusy = unionDurationInWindow(winStart, frameGpuEndMonoNs);
    lastTelemetry_.busyFraction = std::clamp(double(unionBusy) / double(winSpan), 0.0, 1.0);
    lastTelemetry_.frameActiveNs = frameActive;
    lastTelemetry_.activeEnvelopeNs = activeEnvelopeNs_;
    lastTelemetry_.queueDelayNs = static_cast<uint64_t>(std::max<int64_t>(0, dampedQueueDelayNs_));
    lastTelemetry_.valid = (frameActiveSamples_.count() >= 2 && unionBusy > 0);
    return lastTelemetry_;
}

// ---------------------------------------------------------- GpuTimestampTracker

struct PendingTsSlot {
    uint64_t signalVal = 0;
    uint64_t submitMonoNs = 0;
    bool hasExternalWaits = false;
};

struct RawTsSample {
    uint64_t t0 = 0;
    uint64_t t1 = 0;
    uint64_t submitMonoNs = 0;
    bool hasExternalWaits = false;
};

struct QueueTsContext {
    static constexpr uint32_t kSlots = kTsRingSlots;

    std::mutex mtx;
    VkQueue queue = VK_NULL_HANDLE;
    uint32_t queueFamily = 0;
    VkCommandPool cmdPool = VK_NULL_HANDLE;
    VkQueryPool queryPool = VK_NULL_HANDLE;
    VkSemaphore timelineSem = VK_NULL_HANDLE;
    std::vector<VkCommandBuffer> beginCbs;
    std::vector<VkCommandBuffer> endCbs;
    std::vector<PendingTsSlot> slots;
    std::vector<uint64_t> rawTicksScratch;
    std::vector<RawTsSample> stashed;
    uint32_t head = 0;
    uint32_t tail = 0;
    uint64_t nextSignalVal = 0;
    bool ready = false;

    bool init(DeviceState* ds) {
        VkCommandPoolCreateInfo cpci{};
        cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        cpci.queueFamilyIndex = queueFamily;
        if (ds->drv.CreateCommandPool(ds->device, &cpci, nullptr, &cmdPool) != VK_SUCCESS)
            return false;

        VkQueryPoolCreateInfo qpci{};
        qpci.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
        qpci.queryType = VK_QUERY_TYPE_TIMESTAMP;
        qpci.queryCount = kSlots * 2;
        if (ds->drv.CreateQueryPool(ds->device, &qpci, nullptr, &queryPool) != VK_SUCCESS)
            return false;

        VkSemaphoreTypeCreateInfo stci{};
        stci.sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO;
        stci.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
        stci.initialValue = 0;
        VkSemaphoreCreateInfo sci{};
        sci.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
        sci.pNext = &stci;
        if (ds->drv.CreateSemaphore(ds->device, &sci, nullptr, &timelineSem) != VK_SUCCESS)
            return false;

        std::vector<VkCommandBuffer> allCbs(kSlots * 2, VK_NULL_HANDLE);
        VkCommandBufferAllocateInfo cbai{};
        cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        cbai.commandPool = cmdPool;
        cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cbai.commandBufferCount = kSlots * 2;
        if (ds->drv.AllocateCommandBuffers(ds->device, &cbai, allCbs.data()) != VK_SUCCESS)
            return false;

        beginCbs.resize(kSlots, VK_NULL_HANDLE);
        endCbs.resize(kSlots, VK_NULL_HANDLE);
        slots.resize(kSlots);
        rawTicksScratch.resize(kSlots * 2, 0);
        for (uint32_t i = 0; i < kSlots; ++i) {
            beginCbs[i] = allCbs[i * 2];
            endCbs[i] = allCbs[i * 2 + 1];
            if (!recordTimestampPair(ds, queryPool, beginCbs[i], endCbs[i], i)) return false;
        }
        ready = true;
        return true;
    }

    // Drains all GPU-completed slots into `stashed` without losing samples even if the ring fills.
    void drainCompletedToStashLocked(DeviceState* ds) {
        if (!ready || head == tail || !ds->drv.GetSemaphoreCounterValue ||
            !ds->drv.GetQueryPoolResults)
            return;

        uint64_t doneVal = 0;
        if (ds->drv.GetSemaphoreCounterValue(ds->device, timelineSem, &doneVal) != VK_SUCCESS)
            return;

        uint32_t readyCount = 0;
        while (head + readyCount != tail &&
               slots[(head + readyCount) % kSlots].signalVal <= doneVal)
            readyCount++;
        if (readyCount == 0) return;

        // Read contiguous chunks (at most 2 across ring wrap). Timeline semaphore already confirms
        // GPU completion for these slots, so WAIT_BIT prevents spurious VK_NOT_READY drops.
        uint32_t consumed = 0;
        while (consumed < readyCount) {
            const uint32_t startSlot = (head + consumed) % kSlots;
            const uint32_t chunk = std::min(readyCount - consumed, kSlots - startSlot);
            const VkResult r = ds->drv.GetQueryPoolResults(
                ds->device, queryPool, startSlot * 2, chunk * 2, sizeof(uint64_t) * chunk * 2,
                rawTicksScratch.data(), sizeof(uint64_t),
                VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
            if (r != VK_SUCCESS) break;
            for (uint32_t i = 0; i < chunk; ++i) {
                const uint64_t t0 = rawTicksScratch[i * 2];
                const uint64_t t1 = rawTicksScratch[i * 2 + 1];
                if (t0 == 0 || t1 <= t0) continue;
                const PendingTsSlot& sl = slots[(startSlot + i) % kSlots];
                if (stashed.size() < kMaxTsStash)
                    stashed.push_back(RawTsSample{t0, t1, sl.submitMonoNs, sl.hasExternalWaits});
            }
            consumed += chunk;
        }
        head += consumed;
    }

    void harvestLocked(DeviceState* ds, const CalibratedClock& clock,
                       std::vector<GpuSubmitSample>* out) {
        drainCompletedToStashLocked(ds);
        if (stashed.empty() || !out || !clock.valid) return;
        for (const RawTsSample& raw : stashed) {
            const uint64_t beginMono = clock.deviceTickToMono(raw.t0);
            const uint64_t endMono = clock.deviceTickToMono(raw.t1);
            if (beginMono > 0 && endMono > beginMono)
                out->push_back(
                    GpuSubmitSample{beginMono, endMono, raw.submitMonoNs, raw.hasExternalWaits});
        }
        stashed.clear();
    }

    bool ensureSlotLocked(DeviceState* ds) {
        if (tail - head < kSlots) return true;
        drainCompletedToStashLocked(ds);
        return (tail - head) < kSlots;
    }

    void commitSlotLocked(uint32_t slotIdx, uint64_t sigVal, uint64_t submitMono,
                          bool hasExternalWaits) {
        nextSignalVal = sigVal;
        slots[slotIdx] = PendingTsSlot{sigVal, submitMono, hasExternalWaits};
        tail++;
    }

    void destroy(DeviceState* ds) {
        if (!ds) return;
        if (timelineSem != VK_NULL_HANDLE && ds->drv.DestroySemaphore)
            ds->drv.DestroySemaphore(ds->device, timelineSem, nullptr);
        if (queryPool != VK_NULL_HANDLE && ds->drv.DestroyQueryPool)
            ds->drv.DestroyQueryPool(ds->device, queryPool, nullptr);
        if (cmdPool != VK_NULL_HANDLE && ds->drv.DestroyCommandPool)
            ds->drv.DestroyCommandPool(ds->device, cmdPool, nullptr);
        timelineSem = VK_NULL_HANDLE;
        queryPool = VK_NULL_HANDLE;
        cmdPool = VK_NULL_HANDLE;
        ready = false;
    }
};

GpuTimestampTracker::GpuTimestampTracker() = default;
GpuTimestampTracker::~GpuTimestampTracker() = default;

std::shared_ptr<QueueTsContext>
GpuTimestampTracker::getOrCreateQueueCtx(DeviceState* ds, VkQueue queue, uint32_t queueFamily) {
    if (!ds || queue == VK_NULL_HANDLE) return nullptr;
    if (queueFamily >= ds->queueFamilyCanTimestamp.size() ||
        !ds->queueFamilyCanTimestamp[queueFamily])
        return nullptr;

    const uint64_t key = keyOf(queue);
    {
        std::lock_guard<std::mutex> lk(mtx_);
        if (destroyed_) return nullptr;
        auto it = queues_.find(key);
        if (it != queues_.end()) return it->second;
    }

    if (!hasTimestampDriverFns(ds->drv)) return nullptr;

    auto ctx = std::make_shared<QueueTsContext>();
    ctx->queue = queue;
    ctx->queueFamily = queueFamily;
    if (!ctx->init(ds)) {
        ctx->destroy(ds);
        return nullptr;
    }

    std::lock_guard<std::mutex> lk(mtx_);
    if (destroyed_) {
        ctx->destroy(ds);
        return nullptr;
    }
    auto [it, inserted] = queues_.emplace(key, ctx);
    if (!inserted) {
        ctx->destroy(ds);
        return it->second;
    }
    return ctx;
}

VkResult GpuTimestampTracker::submitV1(DeviceState* ds, VkQueue queue, uint32_t queueFamily,
                                       uint32_t submitCount, const VkSubmitInfo* pSubmits,
                                       VkFence fence) {
    if (!isActive() || submitCount == 0 || !pSubmits)
        return ds->drv.QueueSubmit(queue, submitCount, pSubmits, fence);

    SubmitSpan span{};
    if (!findSubmitSpan(
            submitCount, pSubmits, shouldSkipSubmitV1,
            [](const VkSubmitInfo& s) { return s.commandBufferCount; },
            [](const VkSubmitInfo& s) { return s.waitSemaphoreCount; }, &span))
        return ds->drv.QueueSubmit(queue, submitCount, pSubmits, fence);

    std::shared_ptr<QueueTsContext> ctx = getOrCreateQueueCtx(ds, queue, queueFamily);
    if (!ctx) return ds->drv.QueueSubmit(queue, submitCount, pSubmits, fence);

    std::unique_lock<std::mutex> lk(ctx->mtx);
    if (!ctx->ready) {
        lk.unlock();
        return ds->drv.QueueSubmit(queue, submitCount, pSubmits, fence);
    }
    if (!ctx->ensureSlotLocked(ds)) {
        droppedSubmits_.fetch_add(1, std::memory_order_relaxed);
        lk.unlock();
        return ds->drv.QueueSubmit(queue, submitCount, pSubmits, fence);
    }

    const uint32_t slotIdx = ctx->tail % QueueTsContext::kSlots;
    const uint64_t sigVal = ctx->nextSignalVal + 1;

    std::vector<VkSubmitInfo> submits(pSubmits, pSubmits + submitCount);
    std::vector<VkCommandBuffer> firstCbs;
    std::vector<VkCommandBuffer> lastCbs;
    VkSubmitInfo& firstSub = submits[size_t(span.firstIdx)];
    VkSubmitInfo& lastSub = submits[size_t(span.lastIdx)];
    wrapSubmitItems(firstSub.pCommandBuffers, firstSub.commandBufferCount, lastSub.pCommandBuffers,
                    lastSub.commandBufferCount, span.firstIdx == span.lastIdx,
                    ctx->beginCbs[slotIdx], ctx->endCbs[slotIdx], &firstCbs, &lastCbs);
    firstSub.commandBufferCount = static_cast<uint32_t>(firstCbs.size());
    firstSub.pCommandBuffers = firstCbs.data();
    if (span.firstIdx != span.lastIdx) {
        lastSub.commandBufferCount = static_cast<uint32_t>(lastCbs.size());
        lastSub.pCommandBuffers = lastCbs.data();
    }

    std::vector<VkSemaphore> sigSems;
    std::vector<uint64_t> sigVals;
    VkTimelineSemaphoreSubmitInfo patchedTl{};
    std::vector<std::vector<uint8_t>> pnextCopies;
    if (!patchTimelineSignalV1(&lastSub, ctx->timelineSem, sigVal, &sigSems, &sigVals, &patchedTl,
                               &pnextCopies)) {
        droppedSubmits_.fetch_add(1, std::memory_order_relaxed);
        lk.unlock();
        return ds->drv.QueueSubmit(queue, submitCount, pSubmits, fence);
    }

    const uint64_t submitMono = monoNowNs();
    const VkResult r = ds->drv.QueueSubmit(queue, submitCount, submits.data(), fence);
    if (r == VK_SUCCESS) ctx->commitSlotLocked(slotIdx, sigVal, submitMono, span.hasExternalWaits);
    return r;
}

VkResult GpuTimestampTracker::submitV2(DeviceState* ds, VkQueue queue, uint32_t queueFamily,
                                       uint32_t submitCount, const VkSubmitInfo2* pSubmits,
                                       VkFence fence, PFN_vkQueueSubmit2 fn) {
    if (!isActive() || submitCount == 0 || !pSubmits)
        return fn(queue, submitCount, pSubmits, fence);

    SubmitSpan span{};
    if (!findSubmitSpan(
            submitCount, pSubmits,
            [](const VkSubmitInfo2& s) { return (s.flags & VK_SUBMIT_PROTECTED_BIT) != 0; },
            [](const VkSubmitInfo2& s) { return s.commandBufferInfoCount; },
            [](const VkSubmitInfo2& s) { return s.waitSemaphoreInfoCount; }, &span))
        return fn(queue, submitCount, pSubmits, fence);

    std::shared_ptr<QueueTsContext> ctx = getOrCreateQueueCtx(ds, queue, queueFamily);
    if (!ctx) return fn(queue, submitCount, pSubmits, fence);

    std::unique_lock<std::mutex> lk(ctx->mtx);
    if (!ctx->ready) {
        lk.unlock();
        return fn(queue, submitCount, pSubmits, fence);
    }
    if (!ctx->ensureSlotLocked(ds)) {
        droppedSubmits_.fetch_add(1, std::memory_order_relaxed);
        lk.unlock();
        return fn(queue, submitCount, pSubmits, fence);
    }

    const uint32_t slotIdx = ctx->tail % QueueTsContext::kSlots;
    const uint64_t sigVal = ctx->nextSignalVal + 1;

    VkCommandBufferSubmitInfo beginInfo{};
    beginInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO;
    beginInfo.commandBuffer = ctx->beginCbs[slotIdx];
    VkCommandBufferSubmitInfo endInfo{};
    endInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO;
    endInfo.commandBuffer = ctx->endCbs[slotIdx];

    std::vector<VkSubmitInfo2> submits(pSubmits, pSubmits + submitCount);
    std::vector<VkCommandBufferSubmitInfo> firstCbs;
    std::vector<VkCommandBufferSubmitInfo> lastCbs;
    VkSubmitInfo2& firstSub = submits[size_t(span.firstIdx)];
    VkSubmitInfo2& lastSub = submits[size_t(span.lastIdx)];
    wrapSubmitItems(firstSub.pCommandBufferInfos, firstSub.commandBufferInfoCount,
                    lastSub.pCommandBufferInfos, lastSub.commandBufferInfoCount,
                    span.firstIdx == span.lastIdx, beginInfo, endInfo, &firstCbs, &lastCbs);
    firstSub.commandBufferInfoCount = static_cast<uint32_t>(firstCbs.size());
    firstSub.pCommandBufferInfos = firstCbs.data();
    if (span.firstIdx != span.lastIdx) {
        lastSub.commandBufferInfoCount = static_cast<uint32_t>(lastCbs.size());
        lastSub.pCommandBufferInfos = lastCbs.data();
    }

    std::vector<VkSemaphoreSubmitInfo> sigSems;
    sigSems.reserve(lastSub.signalSemaphoreInfoCount + 1);
    if (lastSub.signalSemaphoreInfoCount > 0 && lastSub.pSignalSemaphoreInfos)
        sigSems.insert(sigSems.end(), lastSub.pSignalSemaphoreInfos,
                       lastSub.pSignalSemaphoreInfos + lastSub.signalSemaphoreInfoCount);

    VkSemaphoreSubmitInfo tlSig{};
    tlSig.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO;
    tlSig.semaphore = ctx->timelineSem;
    tlSig.value = sigVal;
    tlSig.stageMask = VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT;
    sigSems.push_back(tlSig);

    lastSub.signalSemaphoreInfoCount = static_cast<uint32_t>(sigSems.size());
    lastSub.pSignalSemaphoreInfos = sigSems.data();

    const uint64_t submitMono = monoNowNs();
    const VkResult r = fn(queue, submitCount, submits.data(), fence);
    if (r == VK_SUCCESS) ctx->commitSlotLocked(slotIdx, sigVal, submitMono, span.hasExternalWaits);
    return r;
}

void GpuTimestampTracker::harvest(DeviceState* ds, const CalibratedClock& clock,
                                  std::vector<GpuSubmitSample>* out) {
    if (!ds || !out) return;
    std::vector<std::shared_ptr<QueueTsContext>> snapshot;
    {
        std::lock_guard<std::mutex> lk(mtx_);
        snapshot.reserve(queues_.size());
        for (const auto& kv : queues_)
            if (kv.second) snapshot.push_back(kv.second);
    }
    for (const auto& ctx : snapshot) {
        std::lock_guard<std::mutex> lk(ctx->mtx);
        ctx->harvestLocked(ds, clock, out);
    }
}

void GpuTimestampTracker::destroy(DeviceState* ds) {
    enabled_.store(false, std::memory_order_release);
    std::vector<std::shared_ptr<QueueTsContext>> toDestroy;
    {
        std::lock_guard<std::mutex> lk(mtx_);
        destroyed_ = true;
        toDestroy.reserve(queues_.size());
        for (auto& kv : queues_)
            if (kv.second) toDestroy.push_back(std::move(kv.second));
        queues_.clear();
    }
    if (toDestroy.empty() || !ds) return;
    if (ds->drv.DeviceWaitIdle) ds->drv.DeviceWaitIdle(ds->device);
    for (auto& ctx : toDestroy) {
        std::lock_guard<std::mutex> lk(ctx->mtx);
        ctx->destroy(ds);
    }
}

} // namespace vktuning
