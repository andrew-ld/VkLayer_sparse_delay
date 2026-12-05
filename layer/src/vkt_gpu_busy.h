// vkt_gpu_busy.h -- GFX+Compute hardware timestamp interval-union GPU busy & queue-delay tracker.
#pragma once

#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>
#include <vulkan/vulkan.h>

#include "vkt_pacer.h"
#include "vkt_util.h"

namespace vktuning {

struct DeviceState;

struct GpuSubmitSample {
    uint64_t beginMonoNs = 0;
    uint64_t endMonoNs = 0;
    uint64_t submitMonoNs = 0;
    bool hasExternalWaits = false;
};

struct GpuBusyTelemetry {
    double busyFraction = 0.0;     // exact interval-union active GPU ratio in [0, 1]
    uint64_t frameActiveNs = 0;    // active GPU union time in the latest frame
    uint64_t activeEnvelopeNs = 0; // fast-attack / slow-decay P65 active GPU frame time
    uint64_t queueDelayNs = 0;     // damped anti-ping-pong queuing delay (ns)
    bool valid = false;
};

// Pure deterministic interval-union GPU utilization and queuing-delay calculator.
// Zero syscalls and zero Vulkan calls so host unit tests can verify exact math.
class GpuBusyAccumulator {
public:
    static constexpr uint32_t kMaxIntervals = 4096;
    static constexpr uint32_t kFrameWindow = 32;
    static constexpr uint32_t kBusyWindow = 16;

    void reset();

    // Adds a harvested hardware [beginMonoNs, endMonoNs] execution interval.
    void addSubmitSample(const GpuSubmitSample& s);

    // Commits a completed frame boundary at frameGpuEndMonoNs (e.g. QUEUE_OPERATIONS_END).
    // Returns updated telemetry integrating over the completed multi-frame window.
    GpuBusyTelemetry onFrameCompleted(uint64_t frameGpuEndMonoNs);

    const GpuBusyTelemetry& current() const { return lastTelemetry_; }

    // Pure interval-union length of intervals clipped to [winStart, winEnd].
    uint64_t unionDurationInWindow(uint64_t winStart, uint64_t winEnd) const;

private:
    struct Interval {
        uint64_t beginNs = 0;
        uint64_t endNs = 0;
        uint64_t submitNs = 0;
        uint64_t queueDelayNs = 0;
        bool hasQueueDelay = false;
    };

    void updateDampedQueueDelay(uint64_t prevEnd, uint64_t frameEnd);
    void updateActiveEnvelope(uint64_t frameActive);
    uint64_t selectBusyWindowStart(uint64_t prevEnd, uint64_t frameEnd) const;

    RollingRing<Interval, kMaxIntervals> intervals_{};
    mutable std::vector<Interval> clipScratch_;
    RollingRing<uint64_t, kFrameWindow> frameEnds_{};
    uint64_t lastFrameEndNs_ = 0;
    RollingRing<uint64_t, kBusyWindow> frameActiveSamples_{};
    uint64_t activeEnvelopeNs_ = 0;
    int64_t dampedQueueDelayNs_ = 0;
    GpuBusyTelemetry lastTelemetry_{};
};

// Per-device hardware timestamp injector for GFX + Compute queues (VK_TIME_DOMAIN_DEVICE_KHR).
struct QueueTsContext;

class GpuTimestampTracker {
public:
    GpuTimestampTracker();
    ~GpuTimestampTracker();
    GpuTimestampTracker(const GpuTimestampTracker&) = delete;
    GpuTimestampTracker& operator=(const GpuTimestampTracker&) = delete;

    void setEnabled(bool enabled) { enabled_.store(enabled, std::memory_order_release); }
    void onVrrSwapchainActivated() { activeVrrSwapchains_.fetch_add(1, std::memory_order_acq_rel); }
    void onVrrSwapchainDeactivated() {
        activeVrrSwapchains_.fetch_sub(1, std::memory_order_acq_rel);
    }

    bool isActive() const {
        return enabled_.load(std::memory_order_acquire) &&
               activeVrrSwapchains_.load(std::memory_order_acquire) > 0;
    }

    VkResult submitV1(DeviceState* ds, VkQueue queue, uint32_t queueFamily, uint32_t submitCount,
                      const VkSubmitInfo* pSubmits, VkFence fence);

    VkResult submitV2(DeviceState* ds, VkQueue queue, uint32_t queueFamily, uint32_t submitCount,
                      const VkSubmitInfo2* pSubmits, VkFence fence, PFN_vkQueueSubmit2 fn);

    // Non-blocking poll of all tracked queues via vkGetSemaphoreCounterValue + GetQueryPoolResults.
    void harvest(DeviceState* ds, const CalibratedClock& clock, std::vector<GpuSubmitSample>* out);

    // Waits device idle (if any queues were instrumented) and destroys all Vulkan objects.
    void destroy(DeviceState* ds);

    uint64_t droppedSubmits() const { return droppedSubmits_.load(std::memory_order_relaxed); }

private:
    std::shared_ptr<QueueTsContext> getOrCreateQueueCtx(DeviceState* ds, VkQueue queue,
                                                        uint32_t queueFamily);

    std::atomic<bool> enabled_{false};
    std::atomic<uint32_t> activeVrrSwapchains_{0};
    std::atomic<uint64_t> droppedSubmits_{0};

    std::mutex mtx_;
    bool destroyed_ = false;
    std::unordered_map<uint64_t, std::shared_ptr<QueueTsContext>> queues_;
};

} // namespace vktuning
