// vkt_queue.h -- queue registry: which device and clock slot a VkQueue belongs to.
#pragma once

#include <cstdint>
#include <vulkan/vulkan.h>

#include "vkt_clock.h"
#include "vkt_device.h"

namespace vktuning {

struct QueueInfo {
    DeviceState* ds = nullptr;
    uint32_t family = ~0u;
    int clockSlot = -1;
};

// Wait-free over an append-only chunk list; runs on every submit and bind.
bool findQueue(VkQueue queue, QueueInfo* out);
void registerQueue(VkQueue queue, DeviceState* ds, uint32_t family, QueueKind kind);
void releaseQueues(const DeviceState* ds);

// Bracket driver queue submits so SafetyClock tracks in-progress work.
uint64_t beginSubmitted(const QueueInfo& qi, bool isSparseBind = false);
void endSubmitted(const QueueInfo& qi, uint64_t submitIndex, bool succeeded,
                  bool isSparseBind = false);

} // namespace vktuning
