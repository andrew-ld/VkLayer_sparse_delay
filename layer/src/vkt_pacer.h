// vkt_pacer.h -- closed-loop dynamic VRR hardware frame pacer and auto JIT latency controller.
#pragma once

#include <atomic>
#include <cstdint>
#include <mutex>
#include <vulkan/vulkan.h>

#include "vkt_config.h"
#include "vkt_constants.h"
#include "vkt_drm_vrr.h"
#include "vkt_util.h"

namespace vktuning {

struct PacerConfig {
    double minVrrHz = 0.0; // 0 = auto-detected from DRM/EDID
    uint64_t spinUs = kDefaultPaceSpinUs;
    uint64_t headroomUs = 0; // 0 = adaptive

    static PacerConfig fromConfig(const Config& c) {
        PacerConfig p;
        p.minVrrHz = c.paceMinVrrHz;
        p.spinUs = c.paceSpinUs;
        p.headroomUs = c.paceHeadroomUs;
        return p;
    }
};

// Telemetry snapshot produced by GpuBusyAccumulator (defined in vkt_gpu_busy.h) and
// consumed by PacerCore's dynamic VRR period controller.
struct DynamicGpuMetrics {
    double busyFraction = 0.0;     // interval-union GPU busy ratio in [0, 1]
    uint64_t frameActiveNs = 0;    // active GPU union duration in the latest frame
    uint64_t activeEnvelopeNs = 0; // fast-attack / slow-decay P65 active GPU frame time
    uint64_t queueDelayNs = 0;     // damped anti-ping-pong queuing delay (ns)
    bool valid = false;
};

// Converts 64-bit device timestamp ticks and QUEUE_OPERATIONS_END timestamps into
// CLOCK_MONOTONIC nanoseconds using signed deltas (zero unsigned underflow on recalibration).
struct CalibratedClock {
    float timestampPeriod = 1.0f;
    uint64_t refDevTick = 0;
    uint64_t refDevNs = 0;
    uint64_t refMonoNs = 0;
    uint64_t lastCalibNs = 0;
    bool valid = false;

    void init(float period) {
        timestampPeriod = period > 0.0f ? period : 1.0f;
        refDevTick = 0;
        refDevNs = 0;
        refMonoNs = 0;
        valid = false;
        lastCalibNs = 0;
    }

    bool needsRefresh(uint64_t nowNs) const {
        return !valid || nowNs < lastCalibNs || (nowNs - lastCalibNs) >= kCalibRefreshIntervalNs;
    }

    // devTick = raw VK_TIME_DOMAIN_DEVICE_KHR sample; monoNs = CLOCK_MONOTONIC sample.
    void update(uint64_t devTick, uint64_t monoNs, uint64_t maxDeviationNs, uint64_t nowNs);

    // Converts a raw GPU timestamp query tick (VK_TIME_DOMAIN_DEVICE_KHR) to CLOCK_MONOTONIC ns.
    uint64_t deviceTickToMono(uint64_t devTick) const;

    // Converts a VK_PRESENT_STAGE_QUEUE_OPERATIONS_END_BIT_EXT timestamp to CLOCK_MONOTONIC ns.
    uint64_t queueEndToMono(uint64_t rawQueueEndNs, VkTimeDomainKHR domain) const;
};

// Hybrid absolute-time sleeper: clock_nanosleep(TIMER_ABSTIME) for the coarse wait,
// followed by an adaptive busy-wait spin tail with cpuPause() for microsecond precision.
// Thread-safe: state updates are guarded by mtx_ while sleeping/spinning runs lock-free.
class AdaptiveSleeper {
public:
    void configure(uint64_t spinUs);
    void sleepUntil(uint64_t targetNs, const std::atomic<bool>* cancel = nullptr);

    // Pure math helper exposed for deterministic host unit tests.
    void recordSleepOvershoot(uint64_t overshootNs);

    uint64_t observedSpinNs() const;

private:
    mutable std::mutex mtx_;
    uint64_t baseSpinNs_ = kDefaultPaceSpinUs * kUs;
    uint64_t currentSpinNs_ = kDefaultPaceSpinUs * kUs;
    uint64_t emaOvershootNs_ = kSleeperDefaultOvershootNs;
};

struct ScheduleDecision {
    bool useTargetTime = false;
    uint64_t logicalTargetNs = 0; // desired hardware IMAGE_FIRST_PIXEL_OUT timestamp
    uint64_t targetTimeNs = 0;    // VkPresentTimingInfoEXT::targetTime (logicalTarget + bias)
    int64_t biasUsedNs = 0;
};

struct FrameRecord {
    uint64_t driverPresentId = 0;
    uint64_t appPresentId = 0;
    uint64_t wakeNs = 0;
    uint64_t submitNs = 0;
    uint64_t logicalTargetNs = 0;
    uint64_t sentTargetNs = 0;
    uint64_t appTargetTime = 0;
    uint64_t jitSleptNs = 0;
    uint64_t targetPeriodNs = 0;
    int64_t biasUsedNs = 0;
    VkPresentStageFlagsEXT appRequestedStages = 0;
    bool useTargetTime = false;
    bool reanchoredLate = false;
};

struct PacerStatsSnapshot {
    uint64_t pacedFrames = 0;
    uint64_t feedbackFrames = 0;
    uint64_t missedTargets = 0;
    uint64_t reanchors = 0;
    double targetFps = 0.0; // live dynamically calibrated target FPS
    double actualFps = 0.0;
    double gpuBusyPct = 0.0; // interval-union hardware GPU utilization (%)
    double minVrrHz = 0.0;
    double maxVrrHz = 0.0;
    uint64_t ftAvgNs = 0;
    uint64_t ftP99Ns = 0;
    uint64_t ftMaxNs = 0;
    uint64_t ftJitterNs = 0; // mean absolute deviation of scanout intervals
    uint64_t gpuWorkAvgNs = 0;
    uint64_t gpuActiveAvgNs = 0;
    uint64_t gpuQueueDelayNs = 0;
    uint64_t workEnvelopeNs = 0;
    uint64_t compositorHeadroomNs = 0;
    int64_t scanErrAvgNs = 0;
    int64_t compositorBiasNs =
        0; // closed-loop wp_commit_timing_v1 offset for compositor commit thread
    uint64_t jitDelayAvgNs = 0;
    uint64_t spinTailNs = 0;
    uint64_t refreshDurationNs = 0;
    uint32_t pipelineDepth = 1;
    bool vrrActive = false;
    bool btrActive = false;
};

// Deterministic dynamic VRR hardware frame-pacing controller: zero syscalls and zero Vulkan
// calls inside so host tests can drive it at arbitrary synthetic timestamps.
class PacerCore {
public:
    static constexpr uint32_t kFrameRingSize = 128;
    static constexpr uint32_t kWorkWindow = 64;
    static constexpr uint32_t kStatWindow = 128;
    static constexpr uint32_t kDtWindow = 32;
    static constexpr uint32_t kWakeQueueSize = 8;
    static constexpr uint32_t kDepthWindow = 16;

    void configure(const PacerConfig& cfg);
    void reset();

    void setDisplayVrrInfo(const DisplayVrrInfo& info);
    void setDisplayTiming(uint64_t refreshDurationNs, uint64_t refreshIntervalNs);
    void setVrrActive(bool enabled);

    // Schedules a VRR FIFO present using VK_EXT_present_timing (wp_commit_timing_v1).
    ScheduleDecision schedulePresent(uint64_t nowNs, uint64_t driverId, uint64_t appId,
                                     VkPresentStageFlagsEXT appStages, uint64_t appTargetTime);

    // Reverts the latest recorded frame if vkQueuePresentKHR failed.
    void cancelPresent(uint64_t driverId);

    const FrameRecord* findFrame(uint64_t driverId) const;

    // Feeds hardware IMAGE_FIRST_PIXEL_OUT, calibrated QUEUE_OPERATIONS_END, and
    // optional hardware GPU timestamp interval-union telemetry.
    void onPresentationFeedback(uint64_t driverId, uint64_t scanoutNs, uint64_t gpuDoneMonoNs,
                                uint64_t refreshDurationNs, uint64_t refreshIntervalNs,
                                const DynamicGpuMetrics* gpuMetrics = nullptr);

    // Computes optimal auto JIT wake timestamp inside vkWaitForPresent2KHR (0 = do not sleep).
    uint64_t computeJitWakeTime(uint64_t waitedDriverId, uint64_t nowNs, uint64_t timeoutNs,
                                uint64_t callStartNs) const;

    // Records actual sleep duration and frame-start timestamp after JIT wake.
    void onFrameWake(uint64_t waitedDriverId, uint64_t nowNs, uint64_t sleptNs);

    void setSpinTailObservedNs(uint64_t spinNs) { observedSpinTailNs_ = spinNs; }

    PacerStatsSnapshot snapshot() const;

    uint64_t periodFloorNs() const { return static_cast<uint64_t>(currentPeriodNs_); }
    double currentTargetFps() const {
        return currentPeriodNs_ > 0.0 ? (1e9 / currentPeriodNs_) : 0.0;
    }
    uint64_t ceilingPeriodNs() const { return computeCeilingPeriodNs(); }
    bool isVrrActive() const { return vrrActive_; }
    bool isBtrZone() const { return inBtrZone_; }
    int64_t compositorBiasNs() const { return compositorBiasNs_; }
    uint64_t workEnvelopeNs() const { return workEnvelopeNs_; }
    uint64_t compositorHeadroomNs() const { return effectiveHeadroomNs(); }
    uint32_t pipelineDepth() const { return effectivePipelineDepth(); }
    const DisplayVrrInfo& displayVrrInfo() const { return vrrInfo_; }

private:
    struct WakeEvent {
        uint64_t waitedDriverId = 0;
        uint64_t wakeNs = 0;
        uint64_t sleptNs = 0;
    };

    struct DeliveryState {
        bool anyMiss = false;
        bool scanLate = false;
        bool gpuLateForTarget = false;
        bool cpuSubmitLate = false;
    };

    struct DemandTarget {
        double desiredNs = 0.0;
        double unconstrainedNs = 0.0;
        bool fastAttack = false;
    };

    uint64_t computeCeilingPeriodNs() const;
    uint64_t advanceGridStep();
    void initPeriodFromCeiling();
    void popValidWakeEvent(uint64_t nowNs, uint64_t driverId, uint64_t* outWakeNs,
                           uint64_t* outSleptNs);
    void scheduleTargetSlot(uint64_t nowNs, uint64_t curPeriod, ScheduleDecision* out,
                            bool* outReanchoredLate);
    bool evaluateScanoutMiss(uint64_t driverId, const FrameRecord& rec, uint64_t scanoutNs,
                             int64_t* outScanErrNs);
    void recordDeQueuedWork(const FrameRecord& rec, uint64_t scanoutNs, uint64_t gpuDoneMonoNs,
                            const DynamicGpuMetrics* gpuMetrics);
    DeliveryState assessDeliveryAndCpuBound(const FrameRecord& rec, uint64_t dtNs,
                                            int64_t scanErrNs, uint64_t gpuDoneMonoNs,
                                            bool frameMissed, const DynamicGpuMetrics& gpu);
    DemandTarget computeDesiredPeriod(const DeliveryState& dlv, int64_t scanErrNs,
                                      const DynamicGpuMetrics& gpu, double ceilNs);
    void applyBtrHysteresis(const FrameRecord& rec, const DynamicGpuMetrics& gpu,
                            DemandTarget* target);
    void applyPeriodSlew(uint64_t dtNs, const DemandTarget& target, double ceilNs);
    void updateDynamicTarget(const FrameRecord& rec, uint64_t dtNs, int64_t scanErrNs,
                             uint64_t gpuDoneMonoNs, bool frameMissed,
                             const DynamicGpuMetrics& gpu);
    void updateCompositorBias(const FrameRecord& rec, uint64_t scanoutNs, uint64_t scanoutDtNs,
                              uint64_t gpuDoneMonoNs);
    void updateWorkEnvelope(uint64_t workNs);
    void updateHeadroom(const FrameRecord& rec, uint64_t scanoutNs, uint64_t gpuDoneMonoNs);
    void recordScanoutInterval(uint64_t dtNs, int64_t scanErrNs);
    uint32_t effectivePipelineDepth() const;
    uint64_t effectiveHeadroomNs() const;
    uint64_t baseHeadroomNs() const;

    PacerConfig cfg_{};
    DisplayVrrInfo vrrInfo_{};

    // Continuous dynamic target period (ns) + fractional accumulator for drift-free phase.
    double currentPeriodNs_ = 0.0;
    double fracAcc_ = 0.0;
    bool periodInitialized_ = false;

    // Dynamic controller state (97% GPU target + CPU-bound guard + kernel BTR hysteresis).
    DynamicGpuMetrics lastGpuMetrics_{};
    uint64_t gpuActiveEmaNs_ = 0;
    bool hasGpuActiveEma_ = false;
    RollingRing<uint64_t, kDtWindow> recentDt_{};
    uint32_t cleanReleaseStreak_ = 0;
    uint32_t lateDeliveryStreak_ = 0;
    uint32_t cpuBoundStreak_ = 0;
    uint32_t gpuEdgeCleanStreak_ = 0;
    uint32_t gpuEdgeCooldown_ = 0;
    uint64_t queueDelayEmaNs_ = 0;
    double gpuTargetBusy_ = kGpuTargetBusy;
    bool cpuBoundActive_ = false;
    bool inBtrZone_ = false;
    uint32_t btrEnterStreak_ = 0;
    uint32_t btrExitStreak_ = 0;
    bool btrExitFastRamp_ = false;

    // Display properties from VkSwapchainTimingPropertiesEXT / DRM CRTC.
    uint64_t refreshDurationNs_ = 0; // T_min (fastest refresh period)
    uint64_t steadyAbsErrEmaNs_ = 0; // outlier-free scanout error EMA for VRR ceiling margin
    bool vrrActive_ = true;          // cleared on fixed-refresh output (wp_presentation v3 or DRM)

    // Target scanout grid & 1-to-1 wait->present FIFO correlation queue.
    bool anchored_ = false;
    uint64_t lastTargetNs_ = 0;
    uint64_t lastScanoutNs_ = 0;
    uint64_t lastScheduledId_ = 0;
    uint64_t lastCompletedId_ = 0;
    uint64_t lastEnqueuedWakeId_ = 0;
    WakeEvent wakeQueue_[kWakeQueueSize]{};
    uint32_t wakeHead_ = 0;
    uint32_t wakeCount_ = 0;
    RollingRing<uint8_t, kDepthWindow> depthSamples_{};

    // Compositor VRR early-commit bias controller.
    bool biasInitialized_ = false;
    int64_t compositorBiasNs_ = 0;
    int64_t errHist_[3]{0, 0, 0};
    uint32_t errHistCount_ = 0;

    // Auto JIT work envelope & compositor headroom.
    RollingRing<uint64_t, kWorkWindow> workSamples_{};
    uint64_t workEnvelopeNs_ = 0;
    uint64_t compositorHeadroomNs_ = kAutoHeadroomFloorNs;
    uint64_t learnedHeadroomFloorNs_ = kAutoHeadroomFloorNs;
    uint32_t headroomMissStreak_ = 0;
    uint32_t headroomCleanStreak_ = 0;

    // Rolling frametime & feedback statistics.
    FrameRecord frames_[kFrameRingSize]{};
    RollingRing<uint64_t, kStatWindow> ftSamples_{};
    int64_t scanErrEmaNs_ = 0;
    bool hasScanErrEma_ = false;
    uint64_t gpuWorkEmaNs_ = 0;
    bool hasGpuWorkEma_ = false;
    uint64_t jitDelayEmaNs_ = 0;
    uint64_t observedSpinTailNs_ = kDefaultPaceSpinUs * kUs;

    uint64_t pacedFrames_ = 0;
    uint64_t feedbackFrames_ = 0;
    uint64_t missedTargets_ = 0;
    uint64_t reanchors_ = 0;
};

} // namespace vktuning
