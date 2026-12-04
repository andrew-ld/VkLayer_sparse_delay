// vkt_swapchain.h -- per-device and per-swapchain Vulkan pacer state and hooks.
#pragma once

#include <atomic>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vulkan/vulkan.h>

#include "vkt_drm_vrr.h"
#include "vkt_gpu_busy.h"
#include "vkt_pacer.h"

namespace vktuning {

struct DeviceState;
struct LayerInstance;

struct PacerDeviceCaps {
    bool supported = false;
    float timestampPeriod = 1.0f;
    uint32_t timestampBits = 64;
};

struct ReplayTimingRecord {
    uint64_t appPresentId = 0;
    uint64_t targetTime = 0;
    VkTimeDomainKHR timeDomain = VK_TIME_DOMAIN_PRESENT_STAGE_LOCAL_EXT;
    uint64_t timeDomainId = 0;
    VkBool32 reportComplete = VK_TRUE;
    uint32_t stageCount = 0;
    VkPresentStageTimeEXT stages[kMaxTimingStages]{};
};

struct IdMapEntry {
    uint64_t appId = 0;
    uint64_t driverId = 0;
};

struct SwapchainState {
    static constexpr uint32_t kIdMapSize = 64;

    VkSwapchainKHR handle = VK_NULL_HANDLE;

    std::mutex mtx;
    std::atomic<bool> shuttingDown{false};

    bool probedVrr = false;
    bool drmVrrAuthoritative = false;
    bool vrrCounted = false;
    uint64_t lastDrmVrrPollNs = 0;

    uint64_t localTimeDomainId = 0;
    uint64_t lastDriverPresentId = 0;
    uint32_t appTimingQueueSize = 0;
    uint32_t driverTimingQueueSize = 0;

    uint64_t lastTimingPropertiesCounter = 0;
    uint64_t cachedTimingPropertiesCounter = 0;
    uint64_t lastTimeDomainsCounter = 0;
    uint64_t cachedRefreshDurationNs = 0;
    uint64_t cachedRefreshIntervalNs = 0;

    DisplayVrrInfo vrrInfo;
    CalibratedClock calibClock;
    GpuBusyAccumulator gpuBusy;
    PacerCore pacer;
    AdaptiveSleeper sleeper;

    IdMapEntry idMap[kIdMapSize]{};
    uint32_t idMapPos = 0;
    std::deque<ReplayTimingRecord> appReplayRing;
};

struct PacerDeviceState {
    PacerDeviceCaps caps;
    GpuTimestampTracker gpuTracker;
    std::mutex mtx;
    std::unordered_map<uint64_t, std::shared_ptr<SwapchainState>> swapchains;
    std::weak_ptr<SwapchainState> activeSwapchain;
    PacerStatsSnapshot lastSnapshot{};
    bool hasLastSnapshot = false;
};

// Strict hardware/surface capability checks for dynamic VRR pacing.
bool pacerPhysSupported(LayerInstance* li, VkPhysicalDevice phys);
bool pacerSurfaceSupported(LayerInstance* li, VkPhysicalDevice phys, VkSurfaceKHR surface);

VkResult dCreateSwapchainKHR(DeviceState* ds, LayerInstance* li,
                             const VkSwapchainCreateInfoKHR* pCreateInfo,
                             const VkAllocationCallbacks* pAllocator, VkSwapchainKHR* pSwapchain);
void dDestroySwapchainKHR(DeviceState* ds, VkSwapchainKHR swapchain,
                          const VkAllocationCallbacks* pAllocator);
VkResult dQueuePresentKHR(DeviceState* ds, VkQueue queue, const VkPresentInfoKHR* pPresentInfo);
VkResult dWaitForPresent2KHR(DeviceState* ds, VkSwapchainKHR swapchain,
                             const VkPresentWait2InfoKHR* pPresentWait2Info);
VkResult dSetSwapchainPresentTimingQueueSizeEXT(DeviceState* ds, VkSwapchainKHR swapchain,
                                                uint32_t size);
VkResult
dGetSwapchainTimingPropertiesEXT(DeviceState* ds, VkSwapchainKHR swapchain,
                                 VkSwapchainTimingPropertiesEXT* pSwapchainTimingProperties,
                                 uint64_t* pSwapchainTimingPropertiesCounter);
VkResult dGetPastPresentationTimingEXT(
    DeviceState* ds, const VkPastPresentationTimingInfoEXT* pPastPresentationTimingInfo,
    VkPastPresentationTimingPropertiesEXT* pPastPresentationTimingProperties);
void dAntiLagUpdateAMD(DeviceState* ds, const VkAntiLagDataAMD* pData);

// Reads the active swapchain's pacer metrics for the periodic statistics line.
bool dGetPacerStats(DeviceState* ds, PacerStatsSnapshot* out);

// Signals shutdown on any live swapchains before device teardown.
void pacerDeviceDestroy(DeviceState* ds);

} // namespace vktuning
