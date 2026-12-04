// vkt_clock.h -- tracks when submitted GPU work has completed.
//
// Command submits (vkQueueSubmit/2) and sparse binds (vkQueueBindSparse) run on
// independent timelines per queue, so each lane carries its own zero-command
// fence probes.  Each queue probe has its own mutex so multi-queue submits do
// not serialize against one another.
#pragma once

#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <vector>
#include <vulkan/vulkan.h>

#include "vkt_constants.h"

namespace vktuning {

struct DriverFns;

enum class QueueKind : uint8_t {
    Unknown = 0,    // queue family flags unavailable; submit probes still attempted
    Submit = 1,     // supports vkQueueSubmit(q, 0, nullptr, fence)
    SparseOnly = 2, // supports vkQueueBindSparse(q, 0, nullptr, fence) only
};

struct ProbeSlot {
    VkFence fence = VK_NULL_HANDLE;
    uint64_t index = 0;
    bool inFlight = false;
};

struct QueueLane {
    static constexpr uint32_t kMaxSlots = kClockMaxLaneSlots;

    std::vector<ProbeSlot> slots;
    uint32_t next = 0;
    uint32_t inFlightCount = 0;   // slots with inFlight == true
    uint64_t safeIndex = 0;       // tracked submits <= safeIndex completed
    uint64_t lastSubmitIndex = 0; // highest succeeded submit index on this lane
    uint32_t pendingCalls = 0;    // active calls between beginSubmit and endSubmit
    uint64_t pendingIndex = 0;    // lowest index among active pendingCalls
    bool broken = false;
};

struct alignas(64) QueueProbe {
    mutable std::mutex mtx;
    VkQueue queue = VK_NULL_HANDLE;
    QueueKind kind = QueueKind::Unknown;
    QueueLane submit;
    QueueLane sparse;
};

class SafetyClock {
public:
    void init(const DriverFns* drv, VkDevice device);
    void destroy();

    int slot(VkQueue queue, QueueKind kind);
    // Reserve an index before calling into the driver so concurrent release/free
    // paths cannot race ahead of an in-progress submit.  Returns 0 when inactive.
    uint64_t beginSubmit(int qi, bool sparseActive, bool isSparseBind = false);
    void endSubmit(int qi, uint64_t submitIndex, bool succeeded, bool isSparseBind = false);
    void onSubmitted(int qi, bool sparseActive, bool isSparseBind = false);
    void poll();
    // Exclusive bound: work stamped strictly below it has completed.
    uint64_t safeBound();
    void allIdle();
    void queueIdle(int qi);
    uint64_t index() const { return index_.load(std::memory_order_relaxed); }

private:
    static constexpr size_t kFastSlots = kClockFastSlots;

    void clearFastSlots();
    void destroyLaneLocked(QueueLane& lane);
    void pollLaneLocked(QueueLane& lane);
    void idleLaneLocked(QueueLane& lane);
    ProbeSlot* findFreeSlotLocked(QueueLane& lane);
    ProbeSlot* waitOldestSlotLocked(QueueLane& lane);
    ProbeSlot* acquireSlotLocked(QueueLane& lane);
    void issueLocked(QueueProbe& q, bool isSparseBind, uint64_t submitIndex);

    template <typename Fn> bool withProbe(int qi, Fn&& fn);
    template <typename Fn> bool forEachProbe(Fn&& fn);

    const DriverFns* drv_ = nullptr;
    VkDevice device_ = VK_NULL_HANDLE;
    alignas(64) std::atomic<uint64_t> index_{0};
    alignas(64) std::atomic<uint32_t> inFlight_{0};
    alignas(64) std::atomic<uint32_t> queueCount_{0};
    std::atomic<QueueProbe*> fastSlots_[kFastSlots]{};
    mutable std::shared_mutex queuesMtx_;
    std::vector<std::unique_ptr<QueueProbe>> queues_;
};

} // namespace vktuning
