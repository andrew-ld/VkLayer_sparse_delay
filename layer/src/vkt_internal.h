// vkt_internal.h -- helpers shared between implementation files.
//
// Lock order: device (mtx) -> trackerMap (trackerMtx) -> resource (tracker mtx) -> memory (memMtx).
// SafetyClock locks (queuesMtx_ -> QueueProbe::mtx) are leaf locks.
#pragma once

#include <cstdint>
#include <vulkan/vulkan.h>

#include "vkt_device.h"
#include "vkt_tracker.h"

namespace vktuning {

// Records that a sparse bind uses this memory.  Caller holds memMtx.
void markSparseLocked(DeviceState* ds, VkDeviceMemory memory);

// True when `memory` was allocated with custom VkAllocationCallbacks.
bool isCustomAllocMemory(DeviceState* ds, VkDeviceMemory memory);

// Binding state of one resource, created on first use.  Caller holds mtx.
Tracker* bufferTracker(DeviceState* ds, VkBuffer buffer);
Tracker* imageTracker(DeviceState* ds, VkImage image);
// Caller holds mtx.  Returns true when the resource still mapped memory.
bool dropTracker(DeviceState* ds, uint64_t handle, bool isImage);

// Pending release fence and deferred resource-destroy management.  Caller holds mtx.
void sweepPendingReleasesLocked(DeviceState* ds);
void releasePendingForQueueLocked(DeviceState* ds, int clockSlot);
void releaseAllPendingLocked(DeviceState* ds);
void collectReadyResDestroysLocked(DeviceState* ds, std::vector<DeferredResDestroy>& out);
void destroyDeferredResources(DeviceState* ds, std::vector<DeferredResDestroy>& ready);

} // namespace vktuning
