// vkt_queue.cpp -- process-wide wait-free queue registry and submit bracketing.
#include "vkt_queue.h"

#include <atomic>

#include "vkt_util.h"

namespace vktuning {

namespace {

struct QueueMeta {
    std::atomic<DeviceState*> ds{nullptr};
    std::atomic<uint32_t> family{0};
    std::atomic<int> clockSlot{-1};
};

HandleRegistry<QueueMeta, 256>& registry() {
    static HandleRegistry<QueueMeta, 256> reg;
    return reg;
}

} // namespace

bool findQueue(VkQueue queue, QueueInfo* out) {
    if (queue == VK_NULL_HANDLE || !out) return false;
    return registry().find(keyOf(queue), [&](const QueueMeta& m) {
        out->ds = m.ds.load(std::memory_order_relaxed);
        out->family = m.family.load(std::memory_order_relaxed);
        out->clockSlot = m.clockSlot.load(std::memory_order_relaxed);
        return out->ds != nullptr;
    });
}

void registerQueue(VkQueue queue, DeviceState* ds, uint32_t family, QueueKind kind) {
    if (queue == VK_NULL_HANDLE || !ds) return;
    const int clockSlot = ds->clock.slot(queue, kind);
    registry().insert(
        keyOf(queue),
        [ds](const QueueMeta& m) { return m.ds.load(std::memory_order_relaxed) == ds; },
        [&](QueueMeta& m) {
            m.ds.store(ds, std::memory_order_relaxed);
            m.family.store(family, std::memory_order_relaxed);
            m.clockSlot.store(clockSlot, std::memory_order_relaxed);
        });
}

void releaseQueues(const DeviceState* ds) {
    if (!ds) return;
    registry().eraseIf(
        [ds](uint64_t, const QueueMeta& m) { return m.ds.load(std::memory_order_relaxed) == ds; },
        [](QueueMeta& m) {
            m.ds.store(nullptr, std::memory_order_relaxed);
            m.clockSlot.store(-1, std::memory_order_relaxed);
        });
}

uint64_t beginSubmitted(const QueueInfo& qi, bool isSparseBind) {
    DeviceState* ds = qi.ds;
    if (!ds || !ds->cfg.enabled) return 0;
    const bool active = ds->sparseActive.load(std::memory_order_acquire) ||
                        ds->quarantineBytes.load(std::memory_order_relaxed) > 0 ||
                        ds->retainedBytesAtomic.load(std::memory_order_relaxed) > 0;
    return ds->clock.beginSubmit(qi.clockSlot, active, isSparseBind);
}

void endSubmitted(const QueueInfo& qi, uint64_t submitIndex, bool succeeded, bool isSparseBind) {
    if (submitIndex == 0 || !qi.ds) return;
    qi.ds->clock.endSubmit(qi.clockSlot, submitIndex, succeeded, isSparseBind);
}

} // namespace vktuning
