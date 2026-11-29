// sd_instance.cpp -- synchronized per-instance registry and wait-free device lookup.
#include "sd_instance.h"

#include <algorithm>
#include <atomic>
#include <mutex>
#include <shared_mutex>
#include <vector>

#include "sd_util.h"

namespace sdelay {

namespace {

std::shared_mutex g_instanceMtx;
std::vector<std::unique_ptr<LayerInstance>> g_instances;

struct DeviceSlot {
    std::atomic<DeviceState*> ds{nullptr};
};

HandleRegistry<DeviceSlot, 64>& devRegistry() {
    static HandleRegistry<DeviceSlot, 64> reg;
    return reg;
}

void registerDevice(VkDevice device, DeviceState* ds) {
    if (device == VK_NULL_HANDLE || !ds) return;
    devRegistry().insert(
        keyOf(device),
        [ds](DeviceSlot& s) {
            s.ds.store(ds, std::memory_order_relaxed);
            return true;
        },
        [ds](DeviceSlot& s) { s.ds.store(ds, std::memory_order_relaxed); });
}

void unregisterDevice(VkDevice device) {
    if (device == VK_NULL_HANDLE) return;
    devRegistry().eraseKey(keyOf(device),
                           [](DeviceSlot& s) { s.ds.store(nullptr, std::memory_order_relaxed); });
}

LayerInstance* findInstanceLocked(VkInstance instance) {
    if (instance == VK_NULL_HANDLE)
        return g_instances.empty() ? nullptr : g_instances.front().get();
    auto it = std::find_if(g_instances.begin(), g_instances.end(),
                           [&](const auto& li) { return li->instance == instance; });
    return it == g_instances.end() ? nullptr : it->get();
}

} // namespace

void linkInstance(std::unique_ptr<LayerInstance> li) {
    std::unique_lock<std::shared_mutex> lk(g_instanceMtx);
    g_instances.push_back(std::move(li));
}

std::unique_ptr<LayerInstance> unlinkInstance(VkInstance instance) {
    std::unique_ptr<LayerInstance> out;
    {
        std::unique_lock<std::shared_mutex> lk(g_instanceMtx);
        auto it = std::find_if(g_instances.begin(), g_instances.end(),
                               [&](const auto& li) { return li->instance == instance; });
        if (it == g_instances.end()) return nullptr;
        out = std::move(*it);
        g_instances.erase(it);
    }
    for (const DevicePtr& d : out->devices)
        unregisterDevice(d->device);
    return out;
}

LayerInstance* findInstance(VkInstance instance) {
    if (instance == VK_NULL_HANDLE) return nullptr;
    std::shared_lock<std::shared_mutex> lk(g_instanceMtx);
    auto it = std::find_if(g_instances.begin(), g_instances.end(),
                           [&](const auto& li) { return li->instance == instance; });
    return it == g_instances.end() ? nullptr : it->get();
}

PFN_vkGetInstanceProcAddr nextGIPAFor(VkInstance instance) {
    std::shared_lock<std::shared_mutex> lk(g_instanceMtx);
    const LayerInstance* li = findInstanceLocked(instance);
    return li ? li->nextGIPA : nullptr;
}

PFN_GetPhysicalDeviceProcAddr nextPDPAFor(VkInstance instance) {
    std::shared_lock<std::shared_mutex> lk(g_instanceMtx);
    const LayerInstance* li = findInstanceLocked(instance);
    return li ? li->nextPDPA : nullptr;
}

void addDevice(LayerInstance* li, DevicePtr ds) {
    if (!li || !ds) return;
    VkDevice handle = ds->device;
    DeviceState* raw = ds.get();
    {
        std::lock_guard<std::mutex> lk(li->mtx);
        li->devices.push_back(std::move(ds));
    }
    registerDevice(handle, raw);
}

DevicePtr takeDevice(VkDevice device) {
    if (device == VK_NULL_HANDLE) return nullptr;
    unregisterDevice(device);
    std::shared_lock<std::shared_mutex> ilk(g_instanceMtx);
    for (const auto& li : g_instances) {
        std::lock_guard<std::mutex> dlk(li->mtx);
        auto it = std::find_if(li->devices.begin(), li->devices.end(),
                               [&](const DevicePtr& owned) { return owned->device == device; });
        if (it == li->devices.end()) continue;
        DevicePtr owned = std::move(*it);
        li->devices.erase(it);
        return owned;
    }
    return nullptr;
}

DeviceState* findDevice(VkDevice device) {
    if (device == VK_NULL_HANDLE) return nullptr;
    DeviceState* out = nullptr;
    devRegistry().find(keyOf(device), [&](const DeviceSlot& s) {
        out = s.ds.load(std::memory_order_relaxed);
        return true;
    });
    return out;
}

LayerInstance* instanceOfPhysicalDevice(VkPhysicalDevice physicalDevice) {
    if (physicalDevice == VK_NULL_HANDLE) return nullptr;
    std::shared_lock<std::shared_mutex> ilk(g_instanceMtx);
    for (const auto& li : g_instances) {
        auto enumerate = reinterpret_cast<PFN_vkEnumeratePhysicalDevices>(
            li->nextGIPA(li->instance, "vkEnumeratePhysicalDevices"));
        if (!enumerate) continue;
        uint32_t count = 0;
        if (enumerate(li->instance, &count, nullptr) != VK_SUCCESS || count == 0) continue;
        std::vector<VkPhysicalDevice> found(count);
        if (enumerate(li->instance, &count, found.data()) != VK_SUCCESS) continue;
        if (std::find(found.begin(), found.end(), physicalDevice) != found.end()) return li.get();
    }
    return nullptr;
}

} // namespace sdelay
