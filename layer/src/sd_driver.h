// sd_driver.h -- entry points of the next layer / driver in the chain.
#pragma once

#include <vulkan/vulkan.h>

namespace sdelay {

struct DriverFns {
    PFN_vkAllocateMemory AllocateMemory = nullptr;
    PFN_vkFreeMemory FreeMemory = nullptr;
    PFN_vkMapMemory MapMemory = nullptr;
    PFN_vkUnmapMemory UnmapMemory = nullptr;
#ifdef VK_VERSION_1_4
    PFN_vkMapMemory2 MapMemory2 = nullptr;
    PFN_vkUnmapMemory2 UnmapMemory2 = nullptr;
#endif
#ifdef VK_KHR_map_memory2
    PFN_vkMapMemory2KHR MapMemory2KHR = nullptr;
    PFN_vkUnmapMemory2KHR UnmapMemory2KHR = nullptr;
#endif
#ifdef VK_EXT_pageable_device_local_memory
    PFN_vkSetDeviceMemoryPriorityEXT SetDeviceMemoryPriorityEXT = nullptr;
#endif
    PFN_vkCreateImage CreateImage = nullptr;
    PFN_vkDestroyImage DestroyImage = nullptr;
    PFN_vkCreateBuffer CreateBuffer = nullptr;
    PFN_vkDestroyBuffer DestroyBuffer = nullptr;
    PFN_vkGetBufferMemoryRequirements GetBufferMemoryRequirements = nullptr;
    PFN_vkGetImageMemoryRequirements GetImageMemoryRequirements = nullptr;
    PFN_vkGetImageSparseMemoryRequirements GetImageSparseMemoryRequirements = nullptr;
    PFN_vkQueueBindSparse QueueBindSparse = nullptr;
    PFN_vkQueueSubmit QueueSubmit = nullptr;
    PFN_vkQueueSubmit2 QueueSubmit2 = nullptr;
    PFN_vkQueueSubmit2 QueueSubmit2KHR = nullptr;
    PFN_vkQueuePresentKHR QueuePresentKHR = nullptr;
    PFN_vkCreateFence CreateFence = nullptr;
    PFN_vkDestroyFence DestroyFence = nullptr;
    PFN_vkGetFenceStatus GetFenceStatus = nullptr;
    PFN_vkResetFences ResetFences = nullptr;
    PFN_vkWaitForFences WaitForFences = nullptr;
    PFN_vkDeviceWaitIdle DeviceWaitIdle = nullptr;
    PFN_vkQueueWaitIdle QueueWaitIdle = nullptr;
    PFN_vkDestroyDevice DestroyDevice = nullptr;
    PFN_vkGetDeviceQueue GetDeviceQueue = nullptr;
    PFN_vkGetDeviceQueue2 GetDeviceQueue2 = nullptr;
};

} // namespace sdelay
