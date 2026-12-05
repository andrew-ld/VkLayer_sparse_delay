// vkt_pacer.cpp -- closed-loop dynamic VRR hardware frame pacer and auto JIT latency controller.
#include "vkt_pacer.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <ctime>

#include "vkt_constants.h"
#include "vkt_util.h"

namespace vktuning {

namespace {

void fillFrametimeStats(const RollingRing<uint64_t, PacerCore::kStatWindow>& samples,
                        PacerStatsSnapshot* s) {
    const uint32_t n = samples.count();
    if (n == 0) return;

    uint64_t sorted[PacerCore::kStatWindow];
    uint64_t sum = 0;
    for (uint32_t i = 0; i < n; ++i) {
        sorted[i] = samples[i];
        sum += sorted[i];
    }
    std::sort(sorted, sorted + n);
    s->ftAvgNs = sum / n;
    s->actualFps = s->ftAvgNs > 0 ? (1e9 / double(s->ftAvgNs)) : 0.0;
    s->ftP99Ns = sorted[std::min<uint32_t>((n * 99) / 100, n - 1)];
    s->ftMaxNs = sorted[n - 1];

    uint64_t madSum = 0;
    for (uint32_t i = 0; i < n; ++i)
        madSum += absDiff(samples[i], s->ftAvgNs);
    s->ftJitterNs = madSum / n;
}

} // namespace

// ------------------------------------------------------------- CalibratedClock

void CalibratedClock::update(uint64_t devTick, uint64_t monoNs, uint64_t maxDeviationNs,
                             uint64_t nowNs) {
    if (monoNs == 0 || maxDeviationNs > kMaxCalibDeviationNs) return;
    refDevTick = devTick;
    refDevNs = static_cast<uint64_t>(double(devTick) * double(timestampPeriod));
    refMonoNs = monoNs;
    lastCalibNs = nowNs;
    valid = true;
}

uint64_t CalibratedClock::deviceTickToMono(uint64_t devTick) const {
    if (devTick == 0 || !valid) return 0;
    const int64_t tickDelta = static_cast<int64_t>(devTick - refDevTick);
    const double deltaDouble = double(tickDelta) * double(timestampPeriod);
    if (deltaDouble < -kMaxCalibDeltaDoubleNs || deltaDouble > kMaxCalibDeltaDoubleNs) return 0;
    const int64_t mono = static_cast<int64_t>(refMonoNs) + static_cast<int64_t>(deltaDouble);
    return mono > 0 ? static_cast<uint64_t>(mono) : 0;
}

uint64_t CalibratedClock::queueEndToMono(uint64_t rawQueueEndNs, VkTimeDomainKHR domain) const {
    if (rawQueueEndNs == 0) return 0;
    if (domain == VK_TIME_DOMAIN_CLOCK_MONOTONIC_KHR ||
        domain == VK_TIME_DOMAIN_CLOCK_MONOTONIC_RAW_KHR)
        return rawQueueEndNs;
    if (!valid) return 0;
    const int64_t deltaNs = static_cast<int64_t>(rawQueueEndNs - refDevNs);
    if (deltaNs < -kMaxCalibDeltaNs || deltaNs > kMaxCalibDeltaNs) return 0;
    const int64_t mono = static_cast<int64_t>(refMonoNs) + deltaNs;
    return mono > 0 ? static_cast<uint64_t>(mono) : 0;
}

// ------------------------------------------------------------- AdaptiveSleeper

void AdaptiveSleeper::configure(uint64_t spinUs) {
    std::lock_guard<std::mutex> lk(mtx_);
    baseSpinNs_ = spinUs * kUs;
    currentSpinNs_ = baseSpinNs_;
    emaOvershootNs_ =
        baseSpinNs_ > 0 ? std::min<uint64_t>(kSleeperDefaultOvershootNs, baseSpinNs_) : 0;
}

uint64_t AdaptiveSleeper::observedSpinNs() const {
    std::lock_guard<std::mutex> lk(mtx_);
    return currentSpinNs_;
}

void AdaptiveSleeper::recordSleepOvershoot(uint64_t overshootNs) {
    std::lock_guard<std::mutex> lk(mtx_);
    if (baseSpinNs_ == 0) return;
    // Clamp extreme preemption spikes (e.g. debugger/suspend) so one stall does not pin spin high.
    const uint64_t clamped = std::min<uint64_t>(overshootNs, kMaxAdaptiveSpinNs);
    emaOvershootNs_ = emaUpdate(emaOvershootNs_, clamped, 3);
    if (clamped > currentSpinNs_) {
        currentSpinNs_ = std::min<uint64_t>(kMaxAdaptiveSpinNs, clamped + kSleeperSpikePadNs);
    } else {
        const uint64_t floor = std::max(baseSpinNs_, emaOvershootNs_ + kSleeperFloorPadNs);
        currentSpinNs_ = decayToward(currentSpinNs_, floor, 4);
    }
}

void AdaptiveSleeper::sleepUntil(uint64_t targetNs, const std::atomic<bool>* cancel) {
    uint64_t now = monoNowNs();
    if (now >= targetNs) return;

    const uint64_t spinNs = observedSpinNs();
    while (now + spinNs < targetNs) {
        if (cancel && cancel->load(std::memory_order_acquire)) return;
        const uint64_t coarseDeadline = targetNs - spinNs;
        const uint64_t sliceDeadline =
            (coarseDeadline - now > kMaxSleepSliceNs) ? (now + kMaxSleepSliceNs) : coarseDeadline;
        struct timespec ts{};
        ts.tv_sec = static_cast<time_t>(sliceDeadline / kSec);
        ts.tv_nsec = static_cast<long>(sliceDeadline % kSec);
        int rc = 0;
        do {
            if (cancel && cancel->load(std::memory_order_acquire)) return;
            rc = clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &ts, nullptr);
        } while (rc == EINTR);
        now = monoNowNs();
        if (sliceDeadline == coarseDeadline) {
            recordSleepOvershoot(subSat(now, coarseDeadline));
            break;
        }
    }

    if (spinNs == 0) return;
    while (now < targetNs) {
        if (cancel && cancel->load(std::memory_order_acquire)) return;
        cpuPause();
        now = monoNowNs();
    }
}

// ------------------------------------------------------------------- PacerCore

uint64_t PacerCore::baseHeadroomNs() const {
    return cfg_.headroomUs > 0 ? (cfg_.headroomUs * kUs) : kAutoHeadroomFloorNs;
}

uint64_t PacerCore::effectiveHeadroomNs() const {
    if (cfg_.headroomUs > 0) return compositorHeadroomNs_;
    // Keep GPU completion strictly ahead of the compositor's learned early commit margin so its
    // commit thread never wakes before the client acquire fence signals.
    const uint64_t biasFloorNs =
        (compositorBiasNs_ > 0)
            ? (static_cast<uint64_t>(compositorBiasNs_) + kCompositorBiasHeadroomPadNs)
            : 0;
    return std::max(compositorHeadroomNs_, biasFloorNs);
}

uint32_t PacerCore::effectivePipelineDepth() const {
    if (depthSamples_.count() < 8) return 1;
    uint8_t minDepth = 3;
    for (uint32_t i = 0; i < depthSamples_.count(); ++i)
        minDepth = std::min(minDepth, depthSamples_[i]);
    return std::max<uint32_t>(minDepth, 1);
}

uint64_t PacerCore::computeCeilingPeriodNs() const {
    const uint64_t tMin = (refreshDurationNs_ > 0) ? refreshDurationNs_ : vrrInfo_.nominalRefreshNs;
    if (tMin == 0) return 0;
    // Temporal VRR ceiling margin: at least 300 us, expanding gently for scanline quantization
    // plus outlier-free steady scanout error.
    const uint64_t linePad = (vrrInfo_.lineTimeNs > 0) ? (2 * vrrInfo_.lineTimeNs) : (20 * kUs);
    const uint64_t margin = std::clamp<uint64_t>(
        std::max<uint64_t>(kMinVrrCeilingMarginNs, linePad + 2 * steadyAbsErrEmaNs_),
        kMinVrrCeilingMarginNs, kMaxVrrCeilingMarginNs);
    return tMin + margin;
}

void PacerCore::initPeriodFromCeiling() {
    const uint64_t ceilNs = computeCeilingPeriodNs();
    if (ceilNs > 0) {
        currentPeriodNs_ = double(ceilNs);
        periodInitialized_ = true;
    }
}

void PacerCore::configure(const PacerConfig& cfg) {
    cfg_ = cfg;
    observedSpinTailNs_ = cfg_.spinUs * kUs;
    reset();
}

void PacerCore::reset() {
    currentPeriodNs_ = 0.0;
    fracAcc_ = 0.0;
    periodInitialized_ = false;

    lastGpuMetrics_ = DynamicGpuMetrics{};
    gpuActiveEmaNs_ = 0;
    hasGpuActiveEma_ = false;
    recentDt_.clear();
    cleanReleaseStreak_ = 0;
    lateDeliveryStreak_ = 0;
    cpuBoundStreak_ = 0;
    gpuEdgeCleanStreak_ = 0;
    gpuEdgeCooldown_ = 0;
    queueDelayEmaNs_ = 0;
    gpuTargetBusy_ = kGpuTargetBusy;
    cpuBoundActive_ = false;
    inBtrZone_ = false;
    btrEnterStreak_ = 0;
    btrExitStreak_ = 0;
    btrExitFastRamp_ = false;

    anchored_ = false;
    lastTargetNs_ = 0;
    lastScanoutNs_ = 0;
    lastScheduledId_ = 0;
    lastCompletedId_ = 0;
    lastEnqueuedWakeId_ = 0;
    wakeHead_ = 0;
    wakeCount_ = 0;
    std::fill(std::begin(wakeQueue_), std::end(wakeQueue_), WakeEvent{});
    depthSamples_.clear(1);

    steadyAbsErrEmaNs_ = 0;
    vrrActive_ = true;
    biasInitialized_ = false;
    compositorBiasNs_ = 0;
    errHist_[0] = errHist_[1] = errHist_[2] = 0;
    errHistCount_ = 0;

    workSamples_.clear();
    workEnvelopeNs_ = 0;
    compositorHeadroomNs_ = baseHeadroomNs();
    learnedHeadroomFloorNs_ = compositorHeadroomNs_;
    headroomMissStreak_ = 0;
    headroomCleanStreak_ = 0;

    std::fill(std::begin(frames_), std::end(frames_), FrameRecord{});
    ftSamples_.clear();
    scanErrEmaNs_ = 0;
    hasScanErrEma_ = false;
    gpuWorkEmaNs_ = 0;
    hasGpuWorkEma_ = false;
    jitDelayEmaNs_ = 0;

    pacedFrames_ = 0;
    feedbackFrames_ = 0;
    missedTargets_ = 0;
    reanchors_ = 0;

    if (cfg_.minVrrHz > 0.0 && vrrInfo_.minVrrHz <= 0.0) {
        vrrInfo_.minVrrHz = cfg_.minVrrHz;
        vrrInfo_.vrrCapable = true;
    }
    computeVrrBtrBounds(&vrrInfo_, refreshDurationNs_);
    initPeriodFromCeiling();
}

void PacerCore::setDisplayVrrInfo(const DisplayVrrInfo& info) {
    vrrInfo_ = info;
    if (cfg_.minVrrHz > 0.0) {
        vrrInfo_.minVrrHz = cfg_.minVrrHz;
        vrrInfo_.vrrCapable = true;
    }
    computeVrrBtrBounds(&vrrInfo_, refreshDurationNs_);
    if (!periodInitialized_) initPeriodFromCeiling();
}

void PacerCore::setDisplayTiming(uint64_t refreshDurationNs, uint64_t refreshIntervalNs) {
    const bool refreshChanged = (refreshDurationNs > 0 && refreshDurationNs != refreshDurationNs_);
    if (refreshDurationNs > 0) refreshDurationNs_ = refreshDurationNs;

    // wp_presentation v3 explicit VRR/fixed-refresh signaling.
    if (refreshIntervalNs == UINT64_MAX)
        setVrrActive(true);
    else if (refreshIntervalNs > 0 && refreshDurationNs > 0)
        setVrrActive(false);

    if (refreshChanged || (vrrActive_ && !periodInitialized_)) {
        computeVrrBtrBounds(&vrrInfo_, refreshDurationNs_);
        const uint64_t ceilNs = computeCeilingPeriodNs();
        if (ceilNs > 0 && vrrActive_ &&
            (!periodInitialized_ || currentPeriodNs_ < double(ceilNs))) {
            currentPeriodNs_ = double(ceilNs);
            periodInitialized_ = true;
        }
    }
}

void PacerCore::setVrrActive(bool enabled) {
    if (enabled == vrrActive_) return;
    reset();
    vrrActive_ = enabled;
}

uint64_t PacerCore::advanceGridStep() {
    const uint64_t base = static_cast<uint64_t>(currentPeriodNs_);
    uint64_t delta = base;
    fracAcc_ += currentPeriodNs_ - double(base);
    if (fracAcc_ >= 1.0) {
        delta += 1;
        fracAcc_ -= 1.0;
    }
    return delta;
}

void PacerCore::popValidWakeEvent(uint64_t nowNs, uint64_t driverId, uint64_t* outWakeNs,
                                  uint64_t* outSleptNs) {
    // Pair this present 1-to-1 with the oldest unexpired vkWaitForPresent2KHR wake event so
    // pipelined multi-thread engines measure exact wake-to-GPU work and pipeline depth.
    while (wakeCount_ > 0) {
        const WakeEvent ev = wakeQueue_[wakeHead_];
        wakeHead_ = (wakeHead_ + 1) % kWakeQueueSize;
        wakeCount_--;
        if (ev.wakeNs == 0 || nowNs < ev.wakeNs || (nowNs - ev.wakeNs) > kMaxWakeAgeNs) continue;
        if (ev.waitedDriverId > 0 && driverId <= ev.waitedDriverId) continue;
        *outWakeNs = ev.wakeNs;
        *outSleptNs = ev.sleptNs;
        if (ev.waitedDriverId > 0 && driverId > ev.waitedDriverId) {
            const uint8_t frameDepth =
                static_cast<uint8_t>(std::min<uint64_t>(driverId - ev.waitedDriverId, 4));
            depthSamples_.push(std::clamp<uint8_t>(frameDepth, 1, 3));
        }
        return;
    }
}

void PacerCore::scheduleTargetSlot(uint64_t nowNs, uint64_t curPeriod, ScheduleDecision* out,
                                   bool* outReanchoredLate) {
    pacedFrames_++;

    // Frame 1 (before any hardware IMAGE_FIRST_PIXEL_OUT feedback arrives) presents untimed so
    // the compositor immediately yields refreshDuration (T_min) and an authentic scanout anchor.
    if (!anchored_) {
        if (lastScanoutNs_ == 0) return;
        const uint64_t inFlight = (lastScheduledId_ > lastCompletedId_)
                                      ? std::min<uint64_t>(lastScheduledId_ - lastCompletedId_, 3)
                                      : 0;
        uint64_t candidate = lastScanoutNs_;
        for (uint64_t i = 0; i <= inFlight; ++i)
            candidate += advanceGridStep();
        while (candidate < nowNs + kMinPresentLeadNs && candidate - lastScanoutNs_ < 4 * curPeriod)
            candidate += advanceGridStep();
        if (candidate >= nowNs + kMinPresentLeadNs && candidate - nowNs <= 4 * curPeriod) {
            anchored_ = true;
            lastTargetNs_ = candidate;
            out->useTargetTime = true;
            out->logicalTargetNs = candidate;
        } else {
            *outReanchoredLate = true;
        }
    } else {
        uint64_t candidate = lastTargetNs_ + advanceGridStep();
        // If the app stalled so our scheduled slot already passed, let this late frame flip
        // immediately (useTargetTime = false) and re-anchor cleanly on its hardware scanout.
        if (nowNs + kMinPresentLeadNs > candidate) {
            anchored_ = false;
            fracAcc_ = 0.0;
            reanchors_++;
            *outReanchoredLate = true;
            out->useTargetTime = false;
        } else {
            if (candidate > nowNs + 4 * curPeriod) {
                candidate = nowNs + curPeriod;
                fracAcc_ = 0.0;
                reanchors_++;
            }
            lastTargetNs_ = candidate;
            out->useTargetTime = true;
            out->logicalTargetNs = candidate;
        }
    }

    if (out->useTargetTime) {
        // VRR: add closed-loop compositorBiasNs_ to compensate compositor early commit offset.
        const int64_t targetSigned = static_cast<int64_t>(out->logicalTargetNs) + compositorBiasNs_;
        out->targetTimeNs = targetSigned > 0 ? static_cast<uint64_t>(targetSigned) : 1;
        out->biasUsedNs = compositorBiasNs_;
    }
}

ScheduleDecision PacerCore::schedulePresent(uint64_t nowNs, uint64_t driverId, uint64_t appId,
                                            VkPresentStageFlagsEXT appStages,
                                            uint64_t appTargetTime) {
    ScheduleDecision out{};
    if (!vrrActive_) return out;

    uint64_t wakeRef = 0;
    uint64_t wakeSlept = 0;
    popValidWakeEvent(nowNs, driverId, &wakeRef, &wakeSlept);

    bool reanchoredLate = false;
    const uint64_t curPeriod = periodFloorNs();
    if (curPeriod > 0) scheduleTargetSlot(nowNs, curPeriod, &out, &reanchoredLate);

    FrameRecord& rec = frames_[driverId % kFrameRingSize];
    rec = FrameRecord{};
    rec.driverPresentId = driverId;
    rec.appPresentId = appId;
    rec.wakeNs = wakeRef;
    rec.submitNs = nowNs;
    rec.logicalTargetNs = out.logicalTargetNs;
    rec.sentTargetNs = out.targetTimeNs;
    rec.appTargetTime = appTargetTime;
    rec.jitSleptNs = wakeSlept;
    rec.targetPeriodNs = curPeriod;
    rec.biasUsedNs = out.biasUsedNs;
    rec.appRequestedStages = appStages;
    rec.useTargetTime = out.useTargetTime;
    rec.reanchoredLate = reanchoredLate;
    if (driverId > lastScheduledId_) lastScheduledId_ = driverId;

    return out;
}

void PacerCore::cancelPresent(uint64_t driverId) {
    FrameRecord& rec = frames_[driverId % kFrameRingSize];
    if (rec.driverPresentId == driverId) rec = FrameRecord{};
}

const FrameRecord* PacerCore::findFrame(uint64_t driverId) const {
    const FrameRecord& rec = frames_[driverId % kFrameRingSize];
    return rec.driverPresentId == driverId ? &rec : nullptr;
}

PacerCore::DeliveryState PacerCore::assessDeliveryAndCpuBound(const FrameRecord& rec, uint64_t dtNs,
                                                              int64_t scanErrNs,
                                                              uint64_t gpuDoneMonoNs,
                                                              bool frameMissed,
                                                              const DynamicGpuMetrics& gpu) {
    const double cur = currentPeriodNs_;
    // Reject loading-screen / shader-compile hitches from recentDt_ and CPU-bound detection
    // so a single streaming pause never drags targetFps into BTR/LFC when gameplay is light.
    const uint64_t maxValidDtNs = std::min<uint64_t>(
        kMaxValidDtCapNs, std::max<uint64_t>(static_cast<uint64_t>(cur * 2.5), kMinValidDtCapNs));
    const bool isHitchDt = (dtNs > maxValidDtNs);
    if (dtNs > 0 && !isHitchDt) recentDt_.push(dtNs);

    DeliveryState dlv{};
    dlv.anyMiss = frameMissed || rec.reanchoredLate;
    dlv.scanLate = (rec.useTargetTime && scanErrNs > int64_t(300 * kUs));
    dlv.gpuLateForTarget = (rec.useTargetTime && rec.logicalTargetNs > 0 && gpuDoneMonoNs > 0 &&
                            gpuDoneMonoNs + 500 * kUs > rec.logicalTargetNs);

    if (dlv.scanLate || dlv.gpuLateForTarget || dlv.anyMiss)
        lateDeliveryStreak_ = std::min<uint32_t>(lateDeliveryStreak_ + 1, 4);
    else
        lateDeliveryStreak_ = 0;

    const uint64_t effHeadroom = effectiveHeadroomNs();
    const uint64_t cpuBuildNs =
        (rec.wakeNs > 0 && rec.submitNs > rec.wakeNs) ? (rec.submitNs - rec.wakeNs) : 0;
    const bool cpuBuildOverBudget =
        (effectivePipelineDepth() == 1 && !isHitchDt && cpuBuildNs > 0 &&
         cpuBuildNs <= maxValidDtNs && double(cpuBuildNs + 1000 * kUs) > cur);
    const bool dtOverBudgetLowGpu =
        (!isHitchDt && dtNs > 0 && double(dtNs) > cur * 1.08 && gpu.busyFraction < kCpuBoundGpuMax);

    dlv.cpuSubmitLate = (!isHitchDt && rec.reanchoredLate) || cpuBuildOverBudget ||
                        dtOverBudgetLowGpu ||
                        (!isHitchDt && rec.useTargetTime && rec.logicalTargetNs > 0 &&
                         rec.submitNs + effHeadroom > rec.logicalTargetNs) ||
                        (!isHitchDt && frameMissed && gpu.busyFraction < kCpuBoundGpuMax);
    const bool jitHasBigHeadroom = (rec.jitSleptNs >= kJitBigHeadroomNs && !dlv.anyMiss);
    const bool cpuHasHeadroom =
        jitHasBigHeadroom ||
        (!dlv.cpuSubmitLate && !dlv.scanLate && !dlv.gpuLateForTarget &&
         (rec.jitSleptNs > 0 || (rec.useTargetTime && rec.logicalTargetNs > 0 &&
                                 rec.submitNs + effHeadroom + 1000 * kUs < rec.logicalTargetNs)));

    if (dlv.cpuSubmitLate && gpu.busyFraction < kCpuBoundGpuMax) {
        cpuBoundStreak_ = std::min<uint32_t>(cpuBoundStreak_ + 1, 4);
        if (cpuBoundStreak_ >= 3) cpuBoundActive_ = true;
    } else if (cpuHasHeadroom) {
        cpuBoundStreak_ = 0;
        cpuBoundActive_ = false;
    } else if (cpuBoundStreak_ > 0 && !dlv.anyMiss && !dlv.scanLate) {
        cpuBoundStreak_--;
    }
    return dlv;
}

PacerCore::DemandTarget PacerCore::computeDesiredPeriod(const DeliveryState& dlv, int64_t scanErrNs,
                                                        const DynamicGpuMetrics& gpu,
                                                        double ceilNs) {
    const double cur = currentPeriodNs_;
    DemandTarget out{cur, cur, false};

    const double u = std::clamp(gpu.busyFraction, 0.0, 1.0);
    const uint64_t qDelay = gpu.queueDelayNs;
    queueDelayEmaNs_ = emaUpdate(queueDelayEmaNs_, qDelay, 3);
    if (gpuEdgeCooldown_ > 0) gpuEdgeCooldown_--;

    const double deadHigh = std::min(kGpuDeadbandHigh, gpuTargetBusy_ + 0.005);
    const double deadLow = std::max(0.86, gpuTargetBusy_ - kGpuDeadbandLowDelta);
    const double attackAim = std::max(0.88, gpuTargetBusy_ - 0.005);
    const double releaseAim = std::max(0.87, gpuTargetBusy_ - kGpuReleaseAimDelta);
    const double gpuEnvTarget =
        (gpu.activeEnvelopeNs > 0) ? (double(gpu.activeEnvelopeNs) / gpuTargetBusy_) : 0.0;

    // Two-tier qDelay saturation knee: hold upward release on moderate queueing at u >= 88%,
    // attack smoothly on immediate high-u queueing or sustained ring buildup at u >= 89%.
    const bool queueHold =
        (u >= 0.88 && (qDelay > kQueueDelayHoldNs || queueDelayEmaNs_ > kQueueDelayHoldNs));
    const bool queueSaturated = (u >= 0.945 && qDelay > kQueueDelayAttackNs) ||
                                (u >= 0.89 && queueDelayEmaNs_ > kQueueDelayEmaAttackNs);
    const bool gpuEdgeMiss = (dlv.anyMiss && u >= 0.88 && gpuEnvTarget <= cur * 1.01);
    const bool gpuOverloaded = (u > deadHigh) || queueSaturated || gpuEdgeMiss ||
                               (dlv.anyMiss && u >= 0.90) || (gpuEnvTarget > cur * 1.015);
    const bool serialDeliveryLimited = (effectivePipelineDepth() == 1 && lateDeliveryStreak_ >= 3);
    const bool gpuUnderloaded = (u < deadLow) && !queueSaturated && !queueHold;

    if (gpuEdgeMiss) {
        gpuEdgeCleanStreak_ = 0;
        if (u < gpuTargetBusy_ && gpuEdgeCooldown_ == 0) {
            const double targetStep = std::max(kGpuTargetFloor, gpuTargetBusy_ - 0.01);
            const double cliffAim = std::max(kGpuTargetFloor, u + 0.01);
            gpuTargetBusy_ = std::min(targetStep, cliffAim);
            gpuEdgeCooldown_ = kGpuEdgeCooldownFrames;
        }
    } else if (!dlv.anyMiss && !dlv.scanLate && !queueSaturated) {
        gpuEdgeCleanStreak_++;
        if (gpuEdgeCleanStreak_ >= kGpuEdgeRecoveryFrames && gpuTargetBusy_ < kGpuTargetBusy) {
            gpuTargetBusy_ = std::min(kGpuTargetBusy, gpuTargetBusy_ + 0.005);
            gpuEdgeCleanStreak_ = 0;
        }
    }

    if (gpuOverloaded) {
        cleanReleaseStreak_ = 0;
        const double ratioTarget = cur * std::max(1.0, u / attackAim);
        const uint64_t qRef = std::max(qDelay, queueDelayEmaNs_);
        const double qNudge =
            queueSaturated ? std::clamp(double(qRef) * 0.15, 100.0 * kUs, 350.0 * kUs) : 0.0;
        out.desiredNs = std::max({cur, ratioTarget + qNudge, gpuEnvTarget});
        if (gpuEdgeMiss && out.desiredNs <= cur + 50.0 * kUs) {
            const double missBump =
                (scanErrNs > 0) ? std::clamp(double(scanErrNs) * 0.25, 150.0 * kUs, 500.0 * kUs)
                                : (250.0 * kUs);
            out.desiredNs = cur + missBump;
        }
        if (serialDeliveryLimited) {
            const uint64_t p85 = recentDt_.percentile(85);
            if (p85 > 0) out.desiredNs = std::max(out.desiredNs, double(p85 + 150 * kUs));
        }
        out.unconstrainedNs = out.desiredNs;
        out.fastAttack = (out.desiredNs > cur * 1.15);
    } else if (cpuBoundActive_) {
        cleanReleaseStreak_ = 0;
        if (dlv.cpuSubmitLate || dlv.anyMiss || dlv.scanLate) {
            const uint64_t p85 = recentDt_.percentile(85);
            const double cpuTarget = (p85 > 0) ? double(p85 + 200 * kUs) : cur;
            out.desiredNs = std::max(cur, cpuTarget);
            out.fastAttack = (out.desiredNs > cur * 1.15);
        }
        out.unconstrainedNs = out.desiredNs;
    } else if (serialDeliveryLimited) {
        cleanReleaseStreak_ = 0;
        const uint64_t p85 = recentDt_.percentile(85);
        if (p85 > 0) out.desiredNs = std::max(cur, double(p85 + 150 * kUs));
        out.unconstrainedNs = out.desiredNs;
    } else if (gpuUnderloaded) {
        const double ratioTarget = cur * std::max(0.15, u / releaseAim);
        const double releaseCand = std::max({ceilNs, gpuEnvTarget, ratioTarget});
        if (!dlv.anyMiss && !dlv.gpuLateForTarget) out.unconstrainedNs = releaseCand;
        if (dlv.anyMiss || dlv.scanLate || dlv.gpuLateForTarget) {
            cleanReleaseStreak_ = 0;
        } else {
            cleanReleaseStreak_++;
            if ((cleanReleaseStreak_ >= kMinCleanReleaseFrames || btrExitFastRamp_) &&
                releaseCand < cur) {
                out.desiredNs = releaseCand;
            }
        }
    } else {
        // Freeze deadband or qDelay hold-off: hold rock-steady for flat frametimes.
        if (!(u < deadLow && queueHold && queueDelayEmaNs_ <= kQueueDelayHoldNs))
            cleanReleaseStreak_ = 0;
    }

    out.desiredNs = std::clamp(out.desiredNs, ceilNs, double(kMaxTargetPeriodNs));
    out.unconstrainedNs = std::clamp(out.unconstrainedNs, ceilNs, double(kMaxTargetPeriodNs));
    return out;
}

void PacerCore::applyBtrHysteresis(const FrameRecord& rec, const DynamicGpuMetrics& gpu,
                                   DemandTarget* target) {
    if (!vrrInfo_.btrEnabled || vrrInfo_.btrEnterNs <= kBtrAboveGuardNs ||
        vrrInfo_.btrExitNs <= kBtrExitGuardNs)
        return;

    const double safeAboveBtr = double(vrrInfo_.btrEnterNs - kBtrAboveGuardNs);
    const double steadyInBtr = double(vrrInfo_.btrEnterNs + kBtrInsidePadNs);
    const double safeExitBtr = double(vrrInfo_.btrExitNs - kBtrExitGuardNs);

    if (!inBtrZone_) {
        // While ramping down out of BTR, evaluate re-entry against unconstrainedNs so
        // a single held frame during the climb-out does not snap right back into LFC.
        const double btrEnterRef = btrExitFastRamp_ ? target->unconstrainedNs : target->desiredNs;
        if (btrEnterRef > double(vrrInfo_.btrEnterNs)) {
            btrEnterStreak_++;
            if (btrEnterStreak_ >= kBtrEnterConfirmFrames || btrEnterRef >= steadyInBtr) {
                inBtrZone_ = true;
                btrExitStreak_ = 0;
                btrExitFastRamp_ = false;
                target->desiredNs = std::max(target->desiredNs, steadyInBtr);
                target->fastAttack = true;
            } else {
                target->desiredNs = safeAboveBtr;
            }
        } else if (!btrExitFastRamp_ && target->desiredNs > safeAboveBtr) {
            // Hold just above the kernel's single-frame BTR trigger edge.
            btrEnterStreak_ = 0;
            target->desiredNs = safeAboveBtr;
        } else {
            btrEnterStreak_ = 0;
        }
        return;
    }

    if (target->unconstrainedNs >= safeExitBtr) {
        btrExitStreak_ = 0;
        target->desiredNs = std::max(target->desiredNs, steadyInBtr);
        return;
    }

    btrExitStreak_++;
    const bool bigPostLoadHeadroom =
        (target->unconstrainedNs + double(kBtrFastExitHeadroomNs) < safeExitBtr) &&
        (rec.jitSleptNs >= kBtrFastExitJitNs ||
         (gpu.valid && gpu.busyFraction < kBtrFastExitMaxBusy));
    const uint32_t exitTarget =
        bigPostLoadHeadroom ? kBtrFastExitConfirmFrames : kBtrExitConfirmFrames;
    if (btrExitStreak_ >= exitTarget) {
        inBtrZone_ = false;
        btrEnterStreak_ = 0;
        btrExitFastRamp_ = true;
        cleanReleaseStreak_ = kMinCleanReleaseFrames;
        target->desiredNs = std::min(target->desiredNs, target->unconstrainedNs);
    } else {
        target->desiredNs = std::max(target->desiredNs, steadyInBtr);
    }
}

void PacerCore::applyPeriodSlew(uint64_t dtNs, const DemandTarget& target, double ceilNs) {
    const double cur = currentPeriodNs_;
    const double desired = std::clamp(target.desiredNs, ceilNs, double(kMaxTargetPeriodNs));
    const uint64_t stepRefNs = (dtNs > 0 && dtNs < 100 * kMs) ? dtNs : uint64_t(cur);
    const double stepSec = std::clamp(double(stepRefNs) * 1e-9, 0.002, 0.050);

    if (desired > cur) {
        btrExitFastRamp_ = false;
        const double slew = target.fastAttack ? kFastAttackSlewNsPerSec : kAttackSlewNsPerSec;
        currentPeriodNs_ = std::min(desired, cur + slew * stepSec);
    } else if (desired < cur) {
        // Tapered release slew: gentle 0.6 ms/s near equilibrium (zero OLED flicker),
        // smoothly accelerating up to 2.5 ms/s when recovering from large load drops.
        const double gapNs = cur - desired;
        double slew = std::clamp(gapNs * 0.8, kReleaseSlewNsPerSec, kMaxReleaseSlewNsPerSec);
        if (btrExitFastRamp_ && vrrInfo_.btrEnabled && vrrInfo_.btrExitNs > kBtrExitGuardNs) {
            const double safeExitBtr = double(vrrInfo_.btrExitNs - kBtrExitGuardNs);
            if (cur > safeExitBtr)
                slew = kFastAttackSlewNsPerSec;
            else
                btrExitFastRamp_ = false;
        }
        currentPeriodNs_ = std::max(desired, cur - slew * stepSec);
    }
    currentPeriodNs_ = std::clamp(currentPeriodNs_, ceilNs, double(kMaxTargetPeriodNs));
}

void PacerCore::updateDynamicTarget(const FrameRecord& rec, uint64_t dtNs, int64_t scanErrNs,
                                    uint64_t gpuDoneMonoNs, bool frameMissed,
                                    const DynamicGpuMetrics& gpu) {
    if (!vrrActive_ || !periodInitialized_ || currentPeriodNs_ <= 0.0 || !gpu.valid) return;

    if (gpu.frameActiveNs > 0)
        emaInitOrUpdate(gpuActiveEmaNs_, hasGpuActiveEma_, gpu.frameActiveNs, 4);
    lastGpuMetrics_ = gpu;

    const double ceilNs = double(computeCeilingPeriodNs());
    if (ceilNs <= 0.0 || feedbackFrames_ <= kStartupWarmupFrames) return;

    const DeliveryState dlv =
        assessDeliveryAndCpuBound(rec, dtNs, scanErrNs, gpuDoneMonoNs, frameMissed, gpu);
    DemandTarget target = computeDesiredPeriod(dlv, scanErrNs, gpu, ceilNs);
    applyBtrHysteresis(rec, gpu, &target);
    applyPeriodSlew(dtNs, target, ceilNs);
}

void PacerCore::updateCompositorBias(const FrameRecord& rec, uint64_t scanoutNs,
                                     uint64_t scanoutDtNs, uint64_t gpuDoneMonoNs) {
    if (!vrrActive_ || !rec.useTargetTime) return;
    const uint64_t framePeriod = rec.targetPeriodNs > 0 ? rec.targetPeriodNs : periodFloorNs();
    // Never train bias when target is at or faster than physical panel max refresh (T_min).
    if (refreshDurationNs_ > 0 && framePeriod <= refreshDurationNs_) return;

    // Never train bias on frames where client submitted or GPU finished too late for the
    // compositor.
    if (rec.submitNs + 1000 * kUs > rec.logicalTargetNs) return;
    if (gpuDoneMonoNs > 0 && gpuDoneMonoNs + 2000 * kUs > rec.logicalTargetNs) return;

    const int64_t errNs =
        static_cast<int64_t>(scanoutNs) - static_cast<int64_t>(rec.logicalTargetNs);

    // Do not tear down compositorBias on late frames where GPU finished inside our headroom window.
    if (errNs > int64_t(300 * kUs) && gpuDoneMonoNs > 0 &&
        gpuDoneMonoNs + effectiveHeadroomNs() > rec.logicalTargetNs)
        return;

    // Reject large late outliers (e.g. compositor cursor EBUSY 1-vblank stall or OS preemption).
    if (errNs > kBiasOutlierNs) return;

    if (!biasInitialized_) {
        if (errNs < -kBiasOutlierNs) {
            // Early startup frame had a large negative error (e.g. initial window-map phase skew):
            // seed the compositor baseline offset immediately instead of creeping up at 12%/frame.
            compositorBiasNs_ = kCompositorVrrJumpBiasNs;
            biasInitialized_ = true;
            return;
        }
        // Near-max-Hz snap detection (e.g. VRR ceiling): jump straight to the 1.5 ms base offset
        // so fine convergence finishes in 2-3 frames.
        const bool snappedToMaxHz = (refreshDurationNs_ > 0 && scanoutDtNs > 0 && errNs < 0 &&
                                     scanoutDtNs <= refreshDurationNs_ + 150 * kUs);
        int64_t nextBias = rec.biasUsedNs - errNs;
        if (snappedToMaxHz && nextBias < kCompositorVrrJumpBiasNs)
            nextBias = kCompositorVrrJumpBiasNs;
        compositorBiasNs_ = std::clamp<int64_t>(nextBias, 0, kMaxCompositorBiasNs);
        biasInitialized_ = true;
        errHist_[0] = errHist_[1] = errHist_[2] = 0;
        errHistCount_ = 0;
        return;
    }

    if (errNs < -kBiasOutlierNs) return;
    // Ignore T_min-clamped catch-up flips after a miss when target is well below max Hz.
    if (refreshDurationNs_ > 0 && scanoutDtNs > 0 &&
        scanoutDtNs <= refreshDurationNs_ + 150 * kUs &&
        framePeriod > refreshDurationNs_ + 500 * kUs)
        return;

    // Median-of-3 rejects single-frame commit thread jitter and cursor blips.
    errHist_[errHistCount_ % 3] = errNs;
    errHistCount_++;
    const int64_t filteredErr =
        (errHistCount_ >= 3) ? median3(errHist_[0], errHist_[1], errHist_[2]) : errNs;

    // Damped integral controller (12% step per frame, stable and drift-free).
    const int64_t step = (filteredErr * kBiasIntegralGainPct) / 100;
    compositorBiasNs_ = std::clamp<int64_t>(compositorBiasNs_ - step, 0, kMaxCompositorBiasNs);
}

void PacerCore::updateWorkEnvelope(uint64_t workNs) {
    if (workNs == 0 || workNs > kMaxWakeAgeNs) return;

    emaInitOrUpdate(gpuWorkEmaNs_, hasGpuWorkEma_, workNs, 4);
    workSamples_.push(workNs);

    // Auto JIT work envelope: P95 + jitter pad.
    const uint64_t targetEnv = workSamples_.percentile(95) + kWorkEnvelopePadNs;

    // Fast-attack on load spikes (immediate), slow-decay when load drops.
    if (workEnvelopeNs_ == 0 || workNs + kWorkEnvelopePadNs > workEnvelopeNs_)
        workEnvelopeNs_ = std::max(workEnvelopeNs_, workNs + kWorkEnvelopePadNs);
    else if (targetEnv > workEnvelopeNs_)
        workEnvelopeNs_ = targetEnv;
    else
        workEnvelopeNs_ = decayToward(workEnvelopeNs_, targetEnv, 4);
}

void PacerCore::updateHeadroom(const FrameRecord& rec, uint64_t scanoutNs, uint64_t gpuDoneMonoNs) {
    if (cfg_.headroomUs > 0) {
        compositorHeadroomNs_ = cfg_.headroomUs * kUs;
        learnedHeadroomFloorNs_ = compositorHeadroomNs_;
        return;
    }
    const uint64_t floorNs = baseHeadroomNs();
    if (!vrrActive_ || !rec.useTargetTime || gpuDoneMonoNs == 0) {
        if (compositorHeadroomNs_ < floorNs) compositorHeadroomNs_ = floorNs;
        return;
    }

    const int64_t errNs =
        static_cast<int64_t>(scanoutNs) - static_cast<int64_t>(rec.logicalTargetNs);
    const uint64_t framePeriod = rec.targetPeriodNs > 0 ? rec.targetPeriodNs : periodFloorNs();

    // Train headroom when GPU finished near the compositor wakeup deadline and missed the target.
    const uint64_t effHeadroom = effectiveHeadroomNs();
    const bool nearWakeupWindow = gpuDoneMonoNs < rec.logicalTargetNs &&
                                  (rec.logicalTargetNs - gpuDoneMonoNs) <= effHeadroom + 400 * kUs;
    const bool jitCausedMiss = rec.jitSleptNs > 0 && errNs > int64_t(600 * kUs) &&
                               errNs < int64_t(2 * framePeriod) &&
                               gpuDoneMonoNs + effHeadroom + 500 * kUs >= rec.logicalTargetNs;
    const bool edgeMiss =
        errNs > int64_t(600 * kUs) && errNs < int64_t(4000 * kUs) && nearWakeupWindow;
    if (feedbackFrames_ >= 10 && biasInitialized_ && (edgeMiss || jitCausedMiss)) {
        const uint64_t bump =
            std::clamp<uint64_t>(static_cast<uint64_t>(errNs), 600 * kUs, 1200 * kUs);
        compositorHeadroomNs_ =
            std::min<uint64_t>(kMaxAutoHeadroomNs, compositorHeadroomNs_ + bump);
        headroomMissStreak_++;
        headroomCleanStreak_ = 0;
        if (headroomMissStreak_ >= 2) {
            learnedHeadroomFloorNs_ =
                std::min<uint64_t>(kMaxLearnedHeadroomFloorNs,
                                   std::max(learnedHeadroomFloorNs_, compositorHeadroomNs_));
        }
    } else if (errNs <= int64_t(300 * kUs)) {
        headroomMissStreak_ = 0;
        headroomCleanStreak_++;
        compositorHeadroomNs_ = decayToward(compositorHeadroomNs_, learnedHeadroomFloorNs_, 6);
        if (headroomCleanStreak_ >= 240)
            learnedHeadroomFloorNs_ = decayToward(learnedHeadroomFloorNs_, floorNs, 7);
    }
}

void PacerCore::recordScanoutInterval(uint64_t dtNs, int64_t scanErrNs) {
    if (dtNs > 0 && dtNs < kMaxFrametimeSampleNs) ftSamples_.push(dtNs);
    emaInitOrUpdate(scanErrEmaNs_, hasScanErrEma_, scanErrNs, 4);
    const uint64_t absErr = static_cast<uint64_t>(scanErrNs >= 0 ? scanErrNs : -scanErrNs);
    if (absErr < 1000 * kUs) steadyAbsErrEmaNs_ = emaUpdate(steadyAbsErrEmaNs_, absErr, 4);
}

bool PacerCore::evaluateScanoutMiss(uint64_t driverId, const FrameRecord& rec, uint64_t scanoutNs,
                                    int64_t* outScanErrNs) {
    *outScanErrNs = 0;
    if (!rec.useTargetTime || rec.logicalTargetNs == 0) return false;

    const uint64_t framePeriod = rec.targetPeriodNs > 0 ? rec.targetPeriodNs : periodFloorNs();
    const int64_t scanErrNs =
        static_cast<int64_t>(scanoutNs) - static_cast<int64_t>(rec.logicalTargetNs);
    *outScanErrNs = scanErrNs;

    const uint64_t missThresh = std::max<uint64_t>(framePeriod / 4, 1500 * kUs);
    if (scanErrNs <= static_cast<int64_t>(missThresh)) return false;

    missedTargets_++;
    // If actual scanout slipped by more than half a frame period (e.g. GPU spike under
    // pipelined depth>=2), drop the stale grid phase so the next present re-anchors cleanly.
    if (anchored_ && driverId == lastCompletedId_ &&
        scanErrNs > static_cast<int64_t>(framePeriod / 2)) {
        anchored_ = false;
        fracAcc_ = 0.0;
        reanchors_++;
    }
    return true;
}

void PacerCore::recordDeQueuedWork(const FrameRecord& rec, uint64_t scanoutNs,
                                   uint64_t gpuDoneMonoNs, const DynamicGpuMetrics* gpuMetrics) {
    // Measure pipeline work from frame wake to hardware GPU completion (QUEUE_OPERATIONS_END).
    // Cap by (cpuBuild + gpuActive) so pipelined depth>=2 frames waiting behind frame N-1 on
    // the GPU do not inflate workEnvelopeNs_ and lock out Auto JIT latency trimming.
    if (rec.wakeNs == 0 || gpuDoneMonoNs <= rec.wakeNs || gpuDoneMonoNs > scanoutNs + 2 * kMs)
        return;
    uint64_t workDur = gpuDoneMonoNs - rec.wakeNs;
    if (gpuMetrics && gpuMetrics->valid && gpuMetrics->frameActiveNs > 0 &&
        rec.submitNs > rec.wakeNs) {
        const uint64_t deQueuedWork = (rec.submitNs - rec.wakeNs) + gpuMetrics->frameActiveNs;
        if (deQueuedWork < workDur) workDur = deQueuedWork;
    }
    updateWorkEnvelope(workDur);
}

void PacerCore::onPresentationFeedback(uint64_t driverId, uint64_t scanoutNs,
                                       uint64_t gpuDoneMonoNs, uint64_t refreshDurationNs,
                                       uint64_t refreshIntervalNs,
                                       const DynamicGpuMetrics* gpuMetrics) {
    setDisplayTiming(refreshDurationNs, refreshIntervalNs);
    if (!vrrActive_ || scanoutNs == 0) return;

    const uint64_t prevScanout = lastScanoutNs_;
    const uint64_t dtNs =
        (prevScanout > 0 && scanoutNs > prevScanout) ? (scanoutNs - prevScanout) : 0;
    if (scanoutNs > lastScanoutNs_) lastScanoutNs_ = scanoutNs;
    if (driverId > lastCompletedId_) lastCompletedId_ = driverId;
    feedbackFrames_++;

    const FrameRecord& rec = frames_[driverId % kFrameRingSize];
    if (rec.driverPresentId != driverId) {
        if (dtNs > 0) recordScanoutInterval(dtNs, 0);
        return;
    }

    int64_t scanErrNs = 0;
    const bool frameMissed = evaluateScanoutMiss(driverId, rec, scanoutNs, &scanErrNs);
    recordScanoutInterval(dtNs, scanErrNs);
    recordDeQueuedWork(rec, scanoutNs, gpuDoneMonoNs, gpuMetrics);

    updateCompositorBias(rec, scanoutNs, dtNs, gpuDoneMonoNs);
    updateHeadroom(rec, scanoutNs, gpuDoneMonoNs);
    const DynamicGpuMetrics gpu = gpuMetrics ? *gpuMetrics : DynamicGpuMetrics{};
    updateDynamicTarget(rec, dtNs, scanErrNs, gpuDoneMonoNs, frameMissed, gpu);
}

uint64_t PacerCore::computeJitWakeTime(uint64_t waitedDriverId, uint64_t nowNs, uint64_t timeoutNs,
                                       uint64_t callStartNs) const {
    const uint64_t curPeriod = periodFloorNs();
    if (!vrrActive_ || curPeriod == 0 || !anchored_) return 0;
    if (timeoutNs != UINT64_MAX && timeoutNs < 2 * curPeriod) return 0;
    if (workSamples_.count() < 4 || workEnvelopeNs_ == 0) return 0;
    if (refreshDurationNs_ > 0 && curPeriod <= refreshDurationNs_) return 0;

    const FrameRecord* rec = findFrame(waitedDriverId);
    // If the waited frame just suffered a major miss, skip JIT sleep for instant recovery.
    if (rec && rec->useTargetTime && rec->logicalTargetNs > 0 &&
        nowNs > rec->logicalTargetNs + curPeriod / 2)
        return 0;

    const uint32_t depth = effectivePipelineDepth();
    const uint64_t windowNs = uint64_t(depth) * curPeriod;
    const uint64_t neededNs = workEnvelopeNs_ + effectiveHeadroomNs();
    if (neededNs + 150 * kUs >= windowNs) return 0; // GPU/CPU-bound: zero sleep

    // Anchor baseSlotNs strictly <= nowNs so early flips/wakes NEVER add extra sleep beyond
    // (windowNs - neededNs) and cannot trigger miss/bias oscillation.
    uint64_t baseSlotNs = nowNs;
    if (rec && rec->useTargetTime && rec->logicalTargetNs > 0 && rec->logicalTargetNs <= nowNs &&
        (nowNs - rec->logicalTargetNs) < curPeriod) {
        baseSlotNs = rec->logicalTargetNs;
    } else if (lastScanoutNs_ > 0 && lastScanoutNs_ <= nowNs &&
               (nowNs - lastScanoutNs_) < curPeriod) {
        baseSlotNs = lastScanoutNs_;
    }

    const uint64_t targetSlotNs = baseSlotNs + windowNs;
    if (targetSlotNs <= neededNs) return 0;
    uint64_t wakeNs = targetSlotNs - neededNs;
    if (wakeNs <= nowNs + 100 * kUs) return 0;

    // Cap JIT wake strictly before the next frame's scanout so single-threaded wait workers
    // re-enter vkWaitForPresent2KHR before frame (waitedDriverId + 1) flips.
    const uint64_t waitGap = std::min(kMinWaitGapNs, curPeriod / 3);
    const uint64_t maxWakeNs = baseSlotNs + subSat(curPeriod, waitGap);
    if (wakeNs > maxWakeNs) wakeNs = maxWakeNs;

    if (timeoutNs != UINT64_MAX) {
        const uint64_t callerLimit =
            (UINT64_MAX - callStartNs >= timeoutNs) ? (callStartNs + timeoutNs) : UINT64_MAX;
        if (wakeNs > callerLimit) wakeNs = callerLimit;
    }
    return wakeNs > nowNs ? wakeNs : 0;
}

void PacerCore::onFrameWake(uint64_t waitedDriverId, uint64_t nowNs, uint64_t sleptNs) {
    if (!vrrActive_) return;
    if (waitedDriverId > 0 && waitedDriverId <= lastEnqueuedWakeId_) return;
    if (waitedDriverId > 0) lastEnqueuedWakeId_ = waitedDriverId;
    if (wakeCount_ == kWakeQueueSize) {
        wakeHead_ = (wakeHead_ + 1) % kWakeQueueSize;
        wakeCount_--;
    }
    const uint32_t tail = (wakeHead_ + wakeCount_) % kWakeQueueSize;
    wakeQueue_[tail] = WakeEvent{waitedDriverId, nowNs, sleptNs};
    wakeCount_++;
    jitDelayEmaNs_ = emaUpdate(jitDelayEmaNs_, sleptNs, 4);
}

PacerStatsSnapshot PacerCore::snapshot() const {
    PacerStatsSnapshot s{};
    s.pacedFrames = pacedFrames_;
    s.feedbackFrames = feedbackFrames_;
    s.missedTargets = missedTargets_;
    s.reanchors = reanchors_;
    s.targetFps = currentTargetFps();
    s.gpuBusyPct = lastGpuMetrics_.valid ? (lastGpuMetrics_.busyFraction * 100.0) : 0.0;
    s.minVrrHz = vrrInfo_.minVrrHz;
    s.maxVrrHz = (vrrInfo_.maxVrrHz > 0.0)
                     ? vrrInfo_.maxVrrHz
                     : (refreshDurationNs_ > 0 ? (1e9 / double(refreshDurationNs_)) : 0.0);
    s.gpuWorkAvgNs = gpuWorkEmaNs_;
    s.gpuActiveAvgNs = gpuActiveEmaNs_;
    s.gpuQueueDelayNs = lastGpuMetrics_.valid ? lastGpuMetrics_.queueDelayNs : 0;
    s.workEnvelopeNs = workEnvelopeNs_;
    s.compositorHeadroomNs = effectiveHeadroomNs();
    s.scanErrAvgNs = scanErrEmaNs_;
    s.compositorBiasNs = compositorBiasNs_;
    s.jitDelayAvgNs = jitDelayEmaNs_;
    s.spinTailNs = observedSpinTailNs_;
    s.refreshDurationNs = refreshDurationNs_;
    s.pipelineDepth = effectivePipelineDepth();
    s.vrrActive = vrrActive_;
    s.btrActive = inBtrZone_;
    fillFrametimeStats(ftSamples_, &s);
    return s;
}

} // namespace vktuning
