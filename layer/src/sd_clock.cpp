// sd_clock.cpp -- zero-command fence probes for GPU completion tracking.
#include "sd_clock.h"

#include <algorithm>

#include "sd_driver.h"

namespace sdelay {

void SafetyClock::clearFastSlots() {
    for (auto& fs : fastSlots_)
        fs.store(nullptr, std::memory_order_relaxed);
    queueCount_.store(0, std::memory_order_relaxed);
}

void SafetyClock::init(const DriverFns* drv, VkDevice device) {
    std::unique_lock<std::shared_mutex> lk(queuesMtx_);
    drv_ = drv;
    device_ = device;
    queues_.clear();
    clearFastSlots();
    index_.store(0, std::memory_order_relaxed);
    inFlight_.store(0, std::memory_order_relaxed);
}

void SafetyClock::destroyLaneLocked(QueueLane& lane) {
    for (auto& s : lane.slots) {
        if (s.fence != VK_NULL_HANDLE && drv_ && drv_->DestroyFence)
            drv_->DestroyFence(device_, s.fence, nullptr);
        s.fence = VK_NULL_HANDLE;
    }
    lane.slots.clear();
    lane.inFlightCount = 0;
}

void SafetyClock::destroy() {
    std::unique_lock<std::shared_mutex> lk(queuesMtx_);
    if (!drv_) return;
    for (auto& q : queues_) {
        std::lock_guard<std::mutex> qlk(q->mtx);
        destroyLaneLocked(q->submit);
        destroyLaneLocked(q->sparse);
    }
    clearFastSlots();
    queues_.clear();
    inFlight_.store(0, std::memory_order_relaxed);
}

int SafetyClock::slot(VkQueue queue, QueueKind kind) {
    std::unique_lock<std::shared_mutex> lk(queuesMtx_);
    for (size_t i = 0; i < queues_.size(); ++i) {
        if (queues_[i]->queue != queue) continue;
        std::lock_guard<std::mutex> qlk(queues_[i]->mtx);
        if (queues_[i]->kind == QueueKind::Unknown && kind != QueueKind::Unknown)
            queues_[i]->kind = kind;
        return int(i);
    }
    auto q = std::make_unique<QueueProbe>();
    q->queue = queue;
    q->kind = kind;
    QueueProbe* raw = q.get();
    const size_t idx = queues_.size();
    queues_.push_back(std::move(q));
    if (idx < kFastSlots) fastSlots_[idx].store(raw, std::memory_order_release);
    queueCount_.store(uint32_t(queues_.size()), std::memory_order_release);
    return int(idx);
}

void SafetyClock::pollLaneLocked(QueueLane& lane) {
    if (lane.inFlightCount == 0 || lane.broken || !drv_ || !drv_->GetFenceStatus) return;
    for (auto& s : lane.slots) {
        if (!s.inFlight || s.fence == VK_NULL_HANDLE) continue;
        if (drv_->GetFenceStatus(device_, s.fence) == VK_SUCCESS) {
            lane.safeIndex = std::max(lane.safeIndex, s.index);
            s.inFlight = false;
            lane.inFlightCount--;
            inFlight_.fetch_sub(1, std::memory_order_release);
            if (lane.inFlightCount == 0) break;
        }
    }
}

void SafetyClock::idleLaneLocked(QueueLane& lane) {
    lane.safeIndex = std::max(lane.safeIndex, lane.lastSubmitIndex);
    if (lane.inFlightCount == 0) return;
    for (auto& s : lane.slots) {
        if (s.inFlight) {
            s.inFlight = false;
            lane.inFlightCount--;
            inFlight_.fetch_sub(1, std::memory_order_release);
        }
    }
}

ProbeSlot* SafetyClock::acquireSlotLocked(QueueLane& lane) {
    if (!drv_ || !drv_->CreateFence || !drv_->GetFenceStatus || !drv_->ResetFences) {
        lane.broken = true;
        return nullptr;
    }

    auto findFree = [&]() -> ProbeSlot* {
        if (lane.inFlightCount >= lane.slots.size()) return nullptr;
        const uint32_t count = uint32_t(lane.slots.size());
        for (uint32_t i = 0; i < count; ++i) {
            const uint32_t at = (lane.next + i) % count;
            if (lane.slots[at].inFlight) continue;
            lane.next = (at + 1) % count;
            return &lane.slots[at];
        }
        return nullptr;
    };

    if (ProbeSlot* freeSlot = findFree()) return freeSlot;

    // Only poll when every allocated slot is in flight and a small ring exists,
    // avoiding O(inFlight) GetFenceStatus ioctls on every queue submission.
    constexpr uint32_t kMinRingSlots = 8;
    if (lane.slots.size() >= kMinRingSlots) {
        pollLaneLocked(lane);
        if (ProbeSlot* freeSlot = findFree()) return freeSlot;
    }

    if (lane.slots.size() >= QueueLane::kMaxSlots) {
        // All probe slots are in flight: wait on the oldest probe so we never
        // drop a fence and wedge safeBound().
        ProbeSlot* oldest = nullptr;
        for (auto& s : lane.slots) {
            if (s.inFlight && s.fence != VK_NULL_HANDLE && (!oldest || s.index < oldest->index)) {
                oldest = &s;
            }
        }
        if (oldest && drv_->WaitForFences &&
            drv_->WaitForFences(device_, 1, &oldest->fence, VK_TRUE, UINT64_MAX) == VK_SUCCESS) {
            pollLaneLocked(lane);
            if (!oldest->inFlight) return oldest;
        }
        lane.broken = true;
        return nullptr;
    }

    VkFenceCreateInfo fi{};
    fi.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    fi.flags = VK_FENCE_CREATE_SIGNALED_BIT;
    VkFence fence = VK_NULL_HANDLE;
    if (drv_->CreateFence(device_, &fi, nullptr, &fence) != VK_SUCCESS) {
        lane.broken = true;
        return nullptr;
    }
    ProbeSlot s;
    s.fence = fence;
    lane.slots.push_back(s);
    lane.next = 0;
    return &lane.slots.back();
}

void SafetyClock::issueLocked(QueueProbe& q, bool isSparseBind, uint64_t submitIndex) {
    QueueLane& lane = isSparseBind ? q.sparse : q.submit;
    if (lane.broken) return;

    if (isSparseBind) {
        if (!drv_ || !drv_->QueueBindSparse) {
            lane.broken = true;
            return;
        }
    } else if (q.kind == QueueKind::SparseOnly || !drv_ || !drv_->QueueSubmit) {
        lane.broken = true;
        return;
    }

    ProbeSlot* probe = acquireSlotLocked(lane);
    if (!probe) return;

    if (drv_->ResetFences(device_, 1, &probe->fence) != VK_SUCCESS) {
        lane.broken = true;
        return;
    }

    probe->index = submitIndex;
    const VkResult r = isSparseBind ? drv_->QueueBindSparse(q.queue, 0, nullptr, probe->fence)
                                    : drv_->QueueSubmit(q.queue, 0, nullptr, probe->fence);
    if (r != VK_SUCCESS) {
        lane.broken = true;
        return;
    }
    probe->inFlight = true;
    lane.inFlightCount++;
    inFlight_.fetch_add(1, std::memory_order_release);
}

template <typename Fn> bool SafetyClock::withProbe(int qi, Fn&& fn) {
    if (qi < 0) return false;
    if (size_t(qi) < kFastSlots) {
        QueueProbe* q = fastSlots_[size_t(qi)].load(std::memory_order_acquire);
        if (!q) return false;
        std::lock_guard<std::mutex> qlk(q->mtx);
        fn(*q);
        return true;
    }
    std::shared_lock<std::shared_mutex> slk(queuesMtx_);
    if (size_t(qi) >= queues_.size()) return false;
    QueueProbe& q = *queues_[size_t(qi)];
    std::lock_guard<std::mutex> qlk(q.mtx);
    fn(q);
    return true;
}

template <typename Fn> bool SafetyClock::forEachProbe(Fn&& fn) {
    const uint32_t n = queueCount_.load(std::memory_order_acquire);
    if (n <= kFastSlots) {
        for (uint32_t i = 0; i < n; ++i) {
            QueueProbe* q = fastSlots_[i].load(std::memory_order_acquire);
            if (!q) continue;
            std::lock_guard<std::mutex> qlk(q->mtx);
            if (!fn(*q)) return false;
        }
        return true;
    }
    std::shared_lock<std::shared_mutex> slk(queuesMtx_);
    return std::all_of(queues_.begin(), queues_.end(), [&](const auto& q) {
        std::lock_guard<std::mutex> qlk(q->mtx);
        return fn(*q);
    });
}

uint64_t SafetyClock::beginSubmit(int qi, bool sparseActive, bool isSparseBind) {
    if (!sparseActive) return 0;
    uint64_t idx = 0;
    withProbe(qi, [&](QueueProbe& q) {
        QueueLane& lane = isSparseBind ? q.sparse : q.submit;
        idx = index_.fetch_add(1, std::memory_order_acq_rel) + 1;
        if (lane.pendingCalls == 0) {
            // An idle lane had no in-flight work below idx; advance safeIndex so it
            // does not regress safeBound() back to a stale earlier submit.
            if (lane.safeIndex >= lane.lastSubmitIndex) lane.safeIndex = idx - 1;
            lane.pendingIndex = idx;
        }
        lane.pendingCalls++;
    });
    return idx;
}

void SafetyClock::endSubmit(int qi, uint64_t submitIndex, bool succeeded, bool isSparseBind) {
    if (submitIndex == 0) return;
    withProbe(qi, [&](QueueProbe& q) {
        QueueLane& lane = isSparseBind ? q.sparse : q.submit;
        if (lane.pendingCalls > 0 && --lane.pendingCalls == 0) lane.pendingIndex = 0;
        if (succeeded) {
            lane.lastSubmitIndex = std::max(lane.lastSubmitIndex, submitIndex);
            issueLocked(q, isSparseBind, submitIndex);
        }
    });
}

void SafetyClock::onSubmitted(int qi, bool sparseActive, bool isSparseBind) {
    const uint64_t idx = beginSubmit(qi, sparseActive, isSparseBind);
    endSubmit(qi, idx, true, isSparseBind);
}

void SafetyClock::poll() {
    if (inFlight_.load(std::memory_order_acquire) == 0) return;
    if (!drv_ || !drv_->GetFenceStatus) return;
    forEachProbe([&](QueueProbe& q) {
        pollLaneLocked(q.submit);
        pollLaneLocked(q.sparse);
        return true;
    });
}

uint64_t SafetyClock::safeBound() {
    uint64_t bound = UINT64_MAX;
    auto checkLane = [&](const QueueLane& lane) -> bool {
        if (lane.pendingCalls > 0) bound = std::min(bound, lane.pendingIndex);
        if (lane.broken) return lane.safeIndex >= lane.lastSubmitIndex;
        if (lane.safeIndex < lane.lastSubmitIndex) bound = std::min(bound, lane.safeIndex + 1);
        return true;
    };
    const bool ok =
        forEachProbe([&](QueueProbe& q) { return checkLane(q.submit) && checkLane(q.sparse); });
    return ok ? bound : 0;
}

void SafetyClock::allIdle() {
    forEachProbe([&](QueueProbe& q) {
        idleLaneLocked(q.submit);
        idleLaneLocked(q.sparse);
        return true;
    });
}

void SafetyClock::queueIdle(int qi) {
    withProbe(qi, [&](QueueProbe& q) {
        idleLaneLocked(q.submit);
        idleLaneLocked(q.sparse);
    });
}

} // namespace sdelay
