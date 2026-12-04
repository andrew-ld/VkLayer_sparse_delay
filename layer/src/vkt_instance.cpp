// vkt_instance.cpp -- synchronized per-instance registry and wait-free device lookup.
#include "vkt_instance.h"

#include <algorithm>
#include <atomic>
#include <mutex>
#include <shared_mutex>
#include <vector>

#include "vkt_util.h"

namespace vktuning {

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

struct PhysSlot {
    std::atomic<LayerInstance*> li{nullptr};
};

HandleRegistry<PhysSlot, 32>& physRegistry() {
    static HandleRegistry<PhysSlot, 32> reg;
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
    LayerInstance* rawLi = out.get();
    physRegistry().eraseIf(
        [rawLi](uint64_t, const PhysSlot& s) {
            return s.li.load(std::memory_order_relaxed) == rawLi;
        },
        [](PhysSlot& s) { s.li.store(nullptr, std::memory_order_relaxed); });
    return out;
}

LayerInstance* findInstance(VkInstance instance) {
    if (instance == VK_NULL_HANDLE) return nullptr;
    std::shared_lock<std::shared_mutex> lk(g_instanceMtx);
    return findInstanceLocked(instance);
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

void registerPhysicalDevice(VkPhysicalDevice physicalDevice, LayerInstance* li) {
    if (physicalDevice == VK_NULL_HANDLE || !li) return;
    physRegistry().insert(
        keyOf(physicalDevice),
        [li](PhysSlot& s) {
            s.li.store(li, std::memory_order_relaxed);
            return true;
        },
        [li](PhysSlot& s) { s.li.store(li, std::memory_order_relaxed); });
}

LayerInstance* instanceOfPhysicalDevice(VkPhysicalDevice physicalDevice) {
    if (physicalDevice == VK_NULL_HANDLE) return nullptr;
    LayerInstance* cached = nullptr;
    if (physRegistry().find(keyOf(physicalDevice), [&](const PhysSlot& s) {
            cached = s.li.load(std::memory_order_relaxed);
            return cached != nullptr;
        }))
        return cached;

    std::shared_lock<std::shared_mutex> ilk(g_instanceMtx);
    for (const auto& li : g_instances) {
        auto enumerate = reinterpret_cast<PFN_vkEnumeratePhysicalDevices>(
            li->nextGIPA(li->instance, "vkEnumeratePhysicalDevices"));
        std::vector<VkPhysicalDevice> found;
        if (!enumerate ||
            !vkEnumerate(
                [&](uint32_t* n, VkPhysicalDevice* p) { return enumerate(li->instance, n, p); },
                &found))
            continue;
        if (std::find(found.begin(), found.end(), physicalDevice) != found.end()) {
            registerPhysicalDevice(physicalDevice, li.get());
            return li.get();
        }
    }
    return nullptr;
}

} // namespace vktuning
