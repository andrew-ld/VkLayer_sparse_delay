// sd_instance.h -- per-VkInstance layer state and synchronized handle lookups.
#pragma once

#include <memory>
#include <mutex>
#include <vector>
#include <vulkan/vk_layer.h>
#include <vulkan/vulkan.h>

#include "sd_device.h"

namespace sdelay {

struct LayerInstance {
    VkInstance instance = VK_NULL_HANDLE;
    PFN_vkGetInstanceProcAddr nextGIPA = nullptr;
    PFN_GetPhysicalDeviceProcAddr nextPDPA = nullptr;

    std::mutex mtx; // guards `devices`
    std::vector<DevicePtr> devices;
};

void linkInstance(std::unique_ptr<LayerInstance> li);
std::unique_ptr<LayerInstance> unlinkInstance(VkInstance instance);
LayerInstance* findInstance(VkInstance instance);
// Return downstream proc-addr entry points by value under the registry lock.
PFN_vkGetInstanceProcAddr nextGIPAFor(VkInstance instance);
PFN_GetPhysicalDeviceProcAddr nextPDPAFor(VkInstance instance);

void addDevice(LayerInstance* li, DevicePtr ds);
DevicePtr takeDevice(VkDevice device);
DeviceState* findDevice(VkDevice device);

// Device creation passes no instance handle, so query each instance.
LayerInstance* instanceOfPhysicalDevice(VkPhysicalDevice physicalDevice);

} // namespace sdelay
