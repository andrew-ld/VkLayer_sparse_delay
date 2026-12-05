// vkt_swapchain.cpp -- VRR hardware swapchain lifecycle, VK_EXT_present_timing
// cooperative buffering, present pNext patching, auto JIT present-wait pacing, and Anti-Lag.
#include "vkt_swapchain.h"

#include <algorithm>
#include <cstring>
#include <vector>

#include "vkt_constants.h"
#include "vkt_device.h"
#include "vkt_instance.h"
#include "vkt_util.h"

namespace vktuning {

namespace {

std::shared_ptr<SwapchainState> findSwapchain(DeviceState* ds, VkSwapchainKHR swapchain) {
    if (!ds || swapchain == VK_NULL_HANDLE) return nullptr;
    std::lock_guard<std::mutex> lk(ds->pacer.mtx);
    auto it = ds->pacer.swapchains.find(keyOf(swapchain));
    return it == ds->pacer.swapchains.end() ? nullptr : it->second;
}

void recordIdMapLocked(SwapchainState* sc, uint64_t appId, uint64_t driverId) {
    if (appId == 0 || appId == driverId) return;
    sc->idMap[sc->idMapPos] = IdMapEntry{appId, driverId};
    sc->idMapPos = (sc->idMapPos + 1) % SwapchainState::kIdMapSize;
}

uint64_t mapAppToDriverIdLocked(const SwapchainState* sc, uint64_t appId) {
    if (appId == 0) return 0;
    for (uint32_t i = 0; i < SwapchainState::kIdMapSize; ++i) {
        const uint32_t idx =
            (sc->idMapPos + SwapchainState::kIdMapSize - 1 - i) % SwapchainState::kIdMapSize;
        if (sc->idMap[idx].appId == appId) return sc->idMap[idx].driverId;
    }
    return appId;
}

void maybeRefreshCalibrationLocked(DeviceState* ds, SwapchainState* sc, uint64_t nowNs) {
    if (!sc->calibClock.needsRefresh(nowNs)) return;

    VkCalibratedTimestampInfoKHR infos[2]{};
    infos[0].sType = VK_STRUCTURE_TYPE_CALIBRATED_TIMESTAMP_INFO_KHR;
    infos[0].timeDomain = VK_TIME_DOMAIN_DEVICE_KHR;
    infos[1].sType = VK_STRUCTURE_TYPE_CALIBRATED_TIMESTAMP_INFO_KHR;
    infos[1].timeDomain = VK_TIME_DOMAIN_CLOCK_MONOTONIC_KHR;

    uint64_t timestamps[2]{0, 0};
    uint64_t maxDev = 0;
    if (ds->drv.GetCalibratedTimestampsKHR(ds->device, 2, infos, timestamps, &maxDev) == VK_SUCCESS)
        sc->calibClock.update(timestamps[0], timestamps[1], maxDev, nowNs);
}

void setSwapchainVrrTrackerLocked(DeviceState* ds, SwapchainState* sc, bool active) {
    if (active == sc->vrrCounted) return;
    if (active)
        ds->pacer.gpuTracker.onVrrSwapchainActivated();
    else
        ds->pacer.gpuTracker.onVrrSwapchainDeactivated();
    sc->vrrCounted = active;
}

bool isDrmVrrAuthoritative(const DisplayVrrInfo& vrrInfo, uint64_t cachedRefreshDurationNs) {
    if (!vrrInfo.fromDrm || !vrrInfo.vrrCapable || vrrInfo.drmVrrPropId == 0) return false;
    if (cachedRefreshDurationNs == 0) return true;
    if (vrrInfo.nominalRefreshNs == 0) return false;
    return absDiff(vrrInfo.nominalRefreshNs, cachedRefreshDurationNs) * 50 <=
           cachedRefreshDurationNs;
}

bool refreshTimingPropertiesLocked(DeviceState* ds, SwapchainState* sc) {
    VkSwapchainTimingPropertiesEXT props{};
    props.sType = VK_STRUCTURE_TYPE_SWAPCHAIN_TIMING_PROPERTIES_EXT;
    uint64_t counter = 0;
    const bool gotProps = (ds->drv.GetSwapchainTimingPropertiesEXT(ds->device, sc->handle, &props,
                                                                   &counter) == VK_SUCCESS);

    bool refreshChanged = false;
    if (gotProps) {
        refreshChanged =
            (props.refreshDuration > 0 && props.refreshDuration != sc->cachedRefreshDurationNs);
        sc->cachedRefreshDurationNs = props.refreshDuration;
        sc->cachedRefreshIntervalNs = props.refreshInterval;
        sc->cachedTimingPropertiesCounter = counter;
        sc->lastTimingPropertiesCounter = std::max(sc->lastTimingPropertiesCounter, counter);
    }

    if (!sc->probedVrr || refreshChanged) {
        sc->vrrInfo = probeDisplayVrrInfo(sc->cachedRefreshDurationNs, ds->cfg.paceMinVrrHz);
        sc->pacer.setDisplayVrrInfo(sc->vrrInfo);
        sc->probedVrr = true;
        sc->drmVrrAuthoritative = isDrmVrrAuthoritative(sc->vrrInfo, sc->cachedRefreshDurationNs);
    }

    if (gotProps) sc->pacer.setDisplayTiming(props.refreshDuration, props.refreshInterval);

    if (sc->cachedRefreshIntervalNs == UINT64_MAX) return true;
    if (sc->cachedRefreshIntervalNs > 0 && sc->cachedRefreshDurationNs > 0) return false;
    return sc->drmVrrAuthoritative && sc->vrrInfo.vrrEnabled;
}

void bufferAppReplayRecordLocked(SwapchainState* sc, const VkPastPresentationTimingEXT& rec,
                                 uint64_t appId, uint64_t appTargetTime,
                                 VkPresentStageFlagsEXT appStages) {
    // Buffer only reports the application itself queried, filtered to the stages it asked for.
    ReplayTimingRecord rep{};
    rep.appPresentId = appId;
    rep.targetTime = appTargetTime;
    rep.timeDomain = rec.timeDomain;
    rep.timeDomainId = rec.timeDomainId;
    rep.reportComplete = rec.reportComplete;
    for (uint32_t s = 0; s < rec.presentStageCount && s < kMaxTimingStages; ++s) {
        if ((rec.pPresentStages[s].stage & appStages) && rep.stageCount < kMaxTimingStages)
            rep.stages[rep.stageCount++] = rec.pPresentStages[s];
    }
    const size_t maxRing = std::max<size_t>(sc->appTimingQueueSize, kMinDriverTimingQueue);
    while (sc->appReplayRing.size() >= maxRing)
        sc->appReplayRing.pop_front();
    sc->appReplayRing.push_back(rep);
}

void processPastTimingRecordLocked(SwapchainState* sc, const VkPastPresentationTimingEXT& rec) {
    uint64_t scanoutNs = 0;
    uint64_t rawQueueEndNs = 0;
    for (uint32_t s = 0; s < rec.presentStageCount && s < kMaxTimingStages; ++s) {
        if (rec.pPresentStages[s].stage == VK_PRESENT_STAGE_IMAGE_FIRST_PIXEL_OUT_BIT_EXT)
            scanoutNs = rec.pPresentStages[s].time;
        else if (rec.pPresentStages[s].stage == VK_PRESENT_STAGE_QUEUE_OPERATIONS_END_BIT_EXT)
            rawQueueEndNs = rec.pPresentStages[s].time;
    }

    const uint64_t gpuDoneMonoNs = sc->calibClock.queueEndToMono(rawQueueEndNs, rec.timeDomain);
    const FrameRecord* fr = sc->pacer.findFrame(rec.presentId);
    const VkPresentStageFlagsEXT appStages = fr ? fr->appRequestedStages : 0;
    const uint64_t appId = fr ? fr->appPresentId : rec.presentId;
    const uint64_t appTargetTime = fr ? fr->appTargetTime : 0;

    DynamicGpuMetrics gm{};
    const DynamicGpuMetrics* gmPtr = nullptr;
    if (gpuDoneMonoNs > 0) {
        const GpuBusyTelemetry tel = sc->gpuBusy.onFrameCompleted(gpuDoneMonoNs);
        if (tel.valid) {
            gm = DynamicGpuMetrics{tel.busyFraction, tel.frameActiveNs, tel.activeEnvelopeNs,
                                   tel.queueDelayNs, true};
            gmPtr = &gm;
        }
    }

    sc->pacer.onPresentationFeedback(rec.presentId, scanoutNs, gpuDoneMonoNs,
                                     sc->cachedRefreshDurationNs, sc->cachedRefreshIntervalNs,
                                     gmPtr);
    if (appStages != 0) bufferAppReplayRecordLocked(sc, rec, appId, appTargetTime, appStages);
}

void drainDriverTimingsLocked(DeviceState* ds, SwapchainState* sc, uint64_t nowNs,
                              bool* outVrrStillActive) {
    if (outVrrStillActive) *outVrrStillActive = sc->pacer.isVrrActive();
    maybeRefreshCalibrationLocked(ds, sc, nowNs);

    std::vector<GpuSubmitSample> gpuSamples;
    ds->pacer.gpuTracker.harvest(ds, sc->calibClock, &gpuSamples);
    for (const GpuSubmitSample& s : gpuSamples)
        sc->gpuBusy.addSubmitSample(s);

    VkPastPresentationTimingEXT recs[kPastTimingBatchSize];
    VkPresentStageTimeEXT stageBuf[kPastTimingBatchSize][kMaxTimingStages];

    for (int iter = 0; iter < 4; ++iter) {
        for (uint32_t i = 0; i < kPastTimingBatchSize; ++i) {
            recs[i] = VkPastPresentationTimingEXT{};
            recs[i].sType = VK_STRUCTURE_TYPE_PAST_PRESENTATION_TIMING_EXT;
            recs[i].presentStageCount = kMaxTimingStages;
            recs[i].pPresentStages = stageBuf[i];
        }

        VkPastPresentationTimingInfoEXT info{};
        info.sType = VK_STRUCTURE_TYPE_PAST_PRESENTATION_TIMING_INFO_EXT;
        info.swapchain = sc->handle;

        VkPastPresentationTimingPropertiesEXT props{};
        props.sType = VK_STRUCTURE_TYPE_PAST_PRESENTATION_TIMING_PROPERTIES_EXT;
        props.presentationTimingCount = kPastTimingBatchSize;
        props.pPresentationTimings = recs;

        const VkResult r = ds->drv.GetPastPresentationTimingEXT(ds->device, &info, &props);
        if (r != VK_SUCCESS && r != VK_INCOMPLETE) break;

        sc->lastTimingPropertiesCounter = props.timingPropertiesCounter;
        sc->lastTimeDomainsCounter = props.timeDomainsCounter;
        if (props.timingPropertiesCounter != sc->cachedTimingPropertiesCounter) {
            const bool vrrNow = refreshTimingPropertiesLocked(ds, sc);
            if (outVrrStillActive) *outVrrStillActive = vrrNow;
        }
        if (props.presentationTimingCount == 0) break;

        for (uint32_t i = 0; i < props.presentationTimingCount; ++i)
            processPastTimingRecordLocked(sc, recs[i]);

        if (r == VK_SUCCESS || props.presentationTimingCount < kPastTimingBatchSize) break;
    }
}

void applyVrrStateLocked(DeviceState* ds, SwapchainState* sc, bool enabled, uint64_t nowNs) {
    if (enabled == sc->pacer.isVrrActive()) {
        setSwapchainVrrTrackerLocked(ds, sc, enabled);
        return;
    }
    if (!enabled) {
        drainDriverTimingsLocked(ds, sc, nowNs, nullptr);
        sc->gpuBusy.reset();
        sc->pacer.setVrrActive(false);
        setSwapchainVrrTrackerLocked(ds, sc, false);
        logMsg(ds->cfg, "pacer: VRR inactive; bypassing pacer");
    } else {
        sc->gpuBusy.reset();
        sc->sleeper.configure(ds->cfg.paceSpinUs);
        sc->pacer.setVrrActive(true);
        setSwapchainVrrTrackerLocked(ds, sc, true);
        refreshTimingPropertiesLocked(ds, sc);
        maybeRefreshCalibrationLocked(ds, sc, nowNs);
        logMsg(ds->cfg, "pacer: VRR active; dynamic pacing started from 0");
    }
}

void pollDrmVrrLocked(DeviceState* ds, SwapchainState* sc, uint64_t nowNs) {
    if (!sc->drmVrrAuthoritative || sc->cachedRefreshIntervalNs != 0) return;
    const uint64_t intervalNs =
        sc->pacer.isVrrActive() ? kDrmVrrPollIntervalNs : kDrmVrrBypassPollIntervalNs;
    if (sc->lastDrmVrrPollNs != 0 && nowNs >= sc->lastDrmVrrPollNs &&
        (nowNs - sc->lastDrmVrrPollNs) < intervalNs)
        return;
    sc->lastDrmVrrPollNs = nowNs;
    bool vrrOn = false;
    if (pollDrmVrrEnabled(sc->vrrInfo, &vrrOn)) {
        sc->vrrInfo.vrrEnabled = vrrOn;
        applyVrrStateLocked(ds, sc, vrrOn, nowNs);
    }
}

bool queryLocalTimeDomainId(DeviceState* ds, VkSwapchainKHR swapchain, uint64_t* outDomainId,
                            uint64_t* outCounter) {
    VkSwapchainTimeDomainPropertiesEXT domProps{};
    domProps.sType = VK_STRUCTURE_TYPE_SWAPCHAIN_TIME_DOMAIN_PROPERTIES_EXT;
    uint64_t domCounter = 0;
    if (ds->drv.GetSwapchainTimeDomainPropertiesEXT(ds->device, swapchain, &domProps,
                                                    &domCounter) != VK_SUCCESS ||
        domProps.timeDomainCount == 0)
        return false;

    std::vector<VkTimeDomainKHR> domains(domProps.timeDomainCount);
    std::vector<uint64_t> ids(domProps.timeDomainCount);
    domProps.pTimeDomains = domains.data();
    domProps.pTimeDomainIds = ids.data();
    if (ds->drv.GetSwapchainTimeDomainPropertiesEXT(ds->device, swapchain, &domProps,
                                                    &domCounter) != VK_SUCCESS)
        return false;

    for (uint32_t i = 0; i < domProps.timeDomainCount; ++i) {
        if (domains[i] == VK_TIME_DOMAIN_PRESENT_STAGE_LOCAL_EXT) {
            *outDomainId = ids[i];
            *outCounter = domCounter;
            return true;
        }
    }
    return false;
}

void cancelScheduledPresents(const std::vector<std::shared_ptr<SwapchainState>>& scs,
                             const std::vector<uint64_t>& ids, uint32_t count) {
    for (uint32_t i = 0; i < count; ++i) {
        if (ids[i] == 0) continue;
        std::lock_guard<std::mutex> lk(scs[i]->mtx);
        scs[i]->pacer.cancelPresent(ids[i]);
    }
}

void copyReplayTimingRecord(const ReplayTimingRecord& src, VkPastPresentationTimingEXT* dst) {
    dst->presentId = src.appPresentId;
    dst->targetTime = src.targetTime;
    dst->timeDomain = src.timeDomain;
    dst->timeDomainId = src.timeDomainId;
    dst->reportComplete = src.reportComplete;
    if (!dst->pPresentStages) {
        dst->presentStageCount = 0;
        return;
    }
    const uint32_t maxStages = dst->presentStageCount > 0 ? dst->presentStageCount : src.stageCount;
    const uint32_t stageWrite = std::min(src.stageCount, maxStages);
    for (uint32_t s = 0; s < stageWrite; ++s)
        dst->pPresentStages[s] = src.stages[s];
    dst->presentStageCount = stageWrite;
}

// Rebuilds only the minimal known prefix of a VkSwapchainCreateInfoKHR pNext chain when
// overriding VkSwapchainPresentModesCreateInfoKHR for forced FIFO mode.
struct SwapchainCreatePNextPatch {
    VkSwapchainPresentModesCreateInfoKHR forcedModes{};
    VkPresentModeKHR fifoMode = VK_PRESENT_MODE_FIFO_KHR;
    std::vector<std::vector<uint8_t>> copies;

    static size_t knownSwapchainNodeSize(VkStructureType st) {
        switch (st) {
        case VK_STRUCTURE_TYPE_SWAPCHAIN_PRESENT_MODES_CREATE_INFO_KHR:
            return sizeof(VkSwapchainPresentModesCreateInfoKHR);
        case VK_STRUCTURE_TYPE_SWAPCHAIN_PRESENT_SCALING_CREATE_INFO_KHR:
            return sizeof(VkSwapchainPresentScalingCreateInfoKHR);
        case VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO:
            return sizeof(VkImageFormatListCreateInfo);
        case VK_STRUCTURE_TYPE_DEVICE_GROUP_SWAPCHAIN_CREATE_INFO_KHR:
            return sizeof(VkDeviceGroupSwapchainCreateInfoKHR);
        case VK_STRUCTURE_TYPE_SWAPCHAIN_COUNTER_CREATE_INFO_EXT:
            return sizeof(VkSwapchainCounterCreateInfoEXT);
        case VK_STRUCTURE_TYPE_IMAGE_COMPRESSION_CONTROL_EXT:
            return sizeof(VkImageCompressionControlEXT);
        default:
            return 0;
        }
    }

    bool tryPatchModesToFifo(VkSwapchainCreateInfoKHR& ci) {
        const auto* origModes = findPNext<VkSwapchainPresentModesCreateInfoKHR>(
            ci.pNext, VK_STRUCTURE_TYPE_SWAPCHAIN_PRESENT_MODES_CREATE_INFO_KHR);
        if (!origModes) return true;
        if (origModes->presentModeCount == 1 && origModes->pPresentModes &&
            origModes->pPresentModes[0] == VK_PRESENT_MODE_FIFO_KHR)
            return true;

        std::vector<const VkBaseInStructure*> prefix;
        for (const auto* p = static_cast<const VkBaseInStructure*>(ci.pNext); p; p = p->pNext) {
            if (p == reinterpret_cast<const VkBaseInStructure*>(origModes)) break;
            if (knownSwapchainNodeSize(p->sType) == 0) return false;
            prefix.push_back(p);
        }

        forcedModes.sType = VK_STRUCTURE_TYPE_SWAPCHAIN_PRESENT_MODES_CREATE_INFO_KHR;
        forcedModes.pNext = origModes->pNext;
        forcedModes.presentModeCount = 1;
        forcedModes.pPresentModes = &fifoMode;

        ci.pNext = copyPNextChain(prefix, &forcedModes, knownSwapchainNodeSize, &copies);
        return true;
    }
};

// Rebuilds a VkPresentInfoKHR pNext chain without mutating caller memory and without
// duplicating presentId2 / presentTimings / presentMode structs.
struct PresentPNextPatcher {
    VkPresentInfoKHR info{};
    VkPresentId2KHR id2{};
    VkPresentTimingsInfoEXT timings{};
    std::vector<VkPresentTimingInfoEXT> timingItems;
    VkSwapchainPresentModeInfoKHR modeInfo{};
    std::vector<VkPresentModeKHR> modes;
    std::vector<uint64_t> presentIds;
    std::vector<std::vector<uint8_t>> prefixCopies;

    static size_t knownPresentNodeSize(VkStructureType st) {
        switch (st) {
        case VK_STRUCTURE_TYPE_PRESENT_ID_2_KHR:
            return sizeof(VkPresentId2KHR);
        case VK_STRUCTURE_TYPE_PRESENT_TIMINGS_INFO_EXT:
            return sizeof(VkPresentTimingsInfoEXT);
        case VK_STRUCTURE_TYPE_SWAPCHAIN_PRESENT_MODE_INFO_KHR:
            return sizeof(VkSwapchainPresentModeInfoKHR);
        case VK_STRUCTURE_TYPE_SWAPCHAIN_PRESENT_FENCE_INFO_KHR:
            return sizeof(VkSwapchainPresentFenceInfoKHR);
        case VK_STRUCTURE_TYPE_PRESENT_REGIONS_KHR:
            return sizeof(VkPresentRegionsKHR);
        case VK_STRUCTURE_TYPE_DISPLAY_PRESENT_INFO_KHR:
            return sizeof(VkDisplayPresentInfoKHR);
        case VK_STRUCTURE_TYPE_DEVICE_GROUP_PRESENT_INFO_KHR:
            return sizeof(VkDeviceGroupPresentInfoKHR);
        case VK_STRUCTURE_TYPE_PRESENT_TIMES_INFO_GOOGLE:
            return sizeof(VkPresentTimesInfoGOOGLE);
        case VK_STRUCTURE_TYPE_FRAME_BOUNDARY_EXT:
            return sizeof(VkFrameBoundaryEXT);
        default:
            return 0;
        }
    }

    bool build(const VkPresentInfoKHR* src, const void* replaceTimingsTarget, bool attachTimings,
               const void* replaceIdTarget, bool attachId2, const void* replaceModeTarget) {
        info = *src;

        const VkBaseInStructure* lastReplaced = nullptr;
        for (const auto* p = static_cast<const VkBaseInStructure*>(src->pNext); p; p = p->pNext) {
            if (p == replaceTimingsTarget || p == replaceIdTarget || p == replaceModeTarget)
                lastReplaced = p;
        }

        const void* tailHead = src->pNext;
        if (lastReplaced) {
            std::vector<const VkBaseInStructure*> keptPrefix;
            for (const auto* p = static_cast<const VkBaseInStructure*>(src->pNext); p;
                 p = p->pNext) {
                if (p != replaceTimingsTarget && p != replaceIdTarget && p != replaceModeTarget) {
                    if (knownPresentNodeSize(p->sType) == 0) return false;
                    keptPrefix.push_back(p);
                }
                if (p == lastReplaced) break;
            }
            tailHead = copyPNextChain(keptPrefix, lastReplaced->pNext, knownPresentNodeSize,
                                      &prefixCopies);
        }

        info.pNext = tailHead;
        if (replaceModeTarget) {
            modeInfo.pNext = info.pNext;
            info.pNext = &modeInfo;
        }
        if (attachId2) {
            id2.pNext = info.pNext;
            info.pNext = &id2;
        }
        if (attachTimings) {
            timings.pNext = info.pNext;
            info.pNext = &timings;
        }
        return true;
    }
};

void buildPresentTimingItem(SwapchainState* sc, uint64_t nowNs, uint64_t driverId, uint64_t appId,
                            VkPresentStageFlagsEXT appStages, uint64_t appTargetTime,
                            VkPresentTimingInfoEXT* outItem) {
    const ScheduleDecision dec =
        sc->pacer.schedulePresent(nowNs, driverId, appId, appStages, appTargetTime);

    *outItem = VkPresentTimingInfoEXT{};
    outItem->sType = VK_STRUCTURE_TYPE_PRESENT_TIMING_INFO_EXT;
    outItem->timeDomainId = sc->localTimeDomainId;
    outItem->presentStageQueries = appStages | kRequiredPresentStages;
    if (dec.useTargetTime && dec.targetTimeNs > 0) {
        outItem->flags = 0;
        outItem->targetTime = dec.targetTimeNs;
        outItem->targetTimeDomainPresentStage = VK_PRESENT_STAGE_IMAGE_FIRST_PIXEL_OUT_BIT_EXT;
    }
}

} // namespace

bool pacerPhysSupported(LayerInstance* li, VkPhysicalDevice phys) {
    if (!li || !li->cfg.paceEnabled || !li->pacerSupported || phys == VK_NULL_HANDLE) return false;

    std::vector<VkExtensionProperties> availExts;
    if (!vkEnumerate(
            [&](uint32_t* n, VkExtensionProperties* p) {
                return li->EnumerateDeviceExtensionProperties(phys, nullptr, n, p);
            },
            &availExts))
        return false;

    static constexpr const char* kRequiredExts[] = {
        VK_KHR_SWAPCHAIN_EXTENSION_NAME,
        VK_KHR_PRESENT_ID_2_EXTENSION_NAME,
        VK_KHR_PRESENT_WAIT_2_EXTENSION_NAME,
        VK_EXT_PRESENT_TIMING_EXTENSION_NAME,
        VK_KHR_CALIBRATED_TIMESTAMPS_EXTENSION_NAME,
    };
    for (const char* ext : kRequiredExts) {
        if (!hasExtProp(availExts, ext)) return false;
    }

    VkPhysicalDevicePresentId2FeaturesKHR qId2{};
    qId2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENT_ID_2_FEATURES_KHR;
    VkPhysicalDevicePresentWait2FeaturesKHR qWait2{};
    qWait2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENT_WAIT_2_FEATURES_KHR;
    VkPhysicalDevicePresentTimingFeaturesEXT qTiming{};
    qTiming.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENT_TIMING_FEATURES_EXT;

    qId2.pNext = &qWait2;
    qWait2.pNext = &qTiming;
    VkPhysicalDeviceFeatures2 qf2{};
    qf2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    qf2.pNext = &qId2;
    li->GetPhysicalDeviceFeatures2(phys, &qf2);

    if (qId2.presentId2 != VK_TRUE || qWait2.presentWait2 != VK_TRUE ||
        qTiming.presentTiming != VK_TRUE || qTiming.presentAtAbsoluteTime != VK_TRUE)
        return false;

    std::vector<VkTimeDomainKHR> doms;
    if (!vkEnumerate(
            [&](uint32_t* n, VkTimeDomainKHR* p) {
                return li->GetPhysicalDeviceCalibrateableTimeDomainsKHR(phys, n, p);
            },
            &doms))
        return false;

    const bool hasDev =
        std::find(doms.begin(), doms.end(), VK_TIME_DOMAIN_DEVICE_KHR) != doms.end();
    const bool hasMono =
        std::find(doms.begin(), doms.end(), VK_TIME_DOMAIN_CLOCK_MONOTONIC_KHR) != doms.end();
    return hasDev && hasMono;
}

bool pacerSurfaceSupported(LayerInstance* li, VkPhysicalDevice phys, VkSurfaceKHR surface) {
    if (!pacerPhysSupported(li, phys) || surface == VK_NULL_HANDLE) return false;

    VkPhysicalDeviceSurfaceInfo2KHR surfInfo{};
    surfInfo.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SURFACE_INFO_2_KHR;
    surfInfo.surface = surface;

    VkSurfaceCapabilitiesPresentId2KHR id2Caps{};
    id2Caps.sType = VK_STRUCTURE_TYPE_SURFACE_CAPABILITIES_PRESENT_ID_2_KHR;
    VkSurfaceCapabilitiesPresentWait2KHR wait2Caps{};
    wait2Caps.sType = VK_STRUCTURE_TYPE_SURFACE_CAPABILITIES_PRESENT_WAIT_2_KHR;
    VkPresentTimingSurfaceCapabilitiesEXT timingCaps{};
    timingCaps.sType = VK_STRUCTURE_TYPE_PRESENT_TIMING_SURFACE_CAPABILITIES_EXT;

    id2Caps.pNext = &wait2Caps;
    wait2Caps.pNext = &timingCaps;

    VkSurfaceCapabilities2KHR caps2{};
    caps2.sType = VK_STRUCTURE_TYPE_SURFACE_CAPABILITIES_2_KHR;
    caps2.pNext = &id2Caps;

    if (li->GetPhysicalDeviceSurfaceCapabilities2KHR(phys, &surfInfo, &caps2) != VK_SUCCESS)
        return false;

    return id2Caps.presentId2Supported == VK_TRUE && wait2Caps.presentWait2Supported == VK_TRUE &&
           timingCaps.presentTimingSupported == VK_TRUE &&
           timingCaps.presentAtAbsoluteTimeSupported == VK_TRUE &&
           (timingCaps.presentStageQueries & kRequiredPresentStages) == kRequiredPresentStages;
}

VkResult dCreateSwapchainKHR(DeviceState* ds, LayerInstance* li,
                             const VkSwapchainCreateInfoKHR* pCreateInfo,
                             const VkAllocationCallbacks* pAllocator, VkSwapchainKHR* pSwapchain) {
    if (!ds || !ds->drv.CreateSwapchainKHR || !pCreateInfo || !pSwapchain)
        return VK_ERROR_INITIALIZATION_FAILED;

    if (!ds->cfg.paceEnabled || !ds->pacer.caps.supported)
        return ds->drv.CreateSwapchainKHR(ds->device, pCreateInfo, pAllocator, pSwapchain);

    if (!pacerSurfaceSupported(li, ds->phys, pCreateInfo->surface)) {
        logMsg(ds->cfg,
               "pacer: skipped on swapchain (surface lacks required VK_EXT_present_timing / "
               "present_id2 / present_wait2 support)");
        return ds->drv.CreateSwapchainKHR(ds->device, pCreateInfo, pAllocator, pSwapchain);
    }

    VkSwapchainCreateInfoKHR ci = *pCreateInfo;
    SwapchainCreatePNextPatch pnextPatch;
    ci.flags |= VK_SWAPCHAIN_CREATE_PRESENT_ID_2_BIT_KHR |
                VK_SWAPCHAIN_CREATE_PRESENT_WAIT_2_BIT_KHR |
                VK_SWAPCHAIN_CREATE_PRESENT_TIMING_BIT_EXT;
    ci.presentMode = VK_PRESENT_MODE_FIFO_KHR;
    pnextPatch.tryPatchModesToFifo(ci);

    const VkResult r = ds->drv.CreateSwapchainKHR(ds->device, &ci, pAllocator, pSwapchain);
    if (r != VK_SUCCESS || *pSwapchain == VK_NULL_HANDLE) return r;

    uint64_t localTimeDomainId = 0;
    uint64_t domCounter = 0;
    if (!queryLocalTimeDomainId(ds, *pSwapchain, &localTimeDomainId, &domCounter) ||
        ds->drv.SetSwapchainPresentTimingQueueSizeEXT(ds->device, *pSwapchain,
                                                      kMinDriverTimingQueue) != VK_SUCCESS) {
        logMsg(ds->cfg,
               "pacer: skipped on swapchain %p (failed to initialize VK_EXT_present_timing queue)",
               reinterpret_cast<void*>(keyOf(*pSwapchain)));
        return r;
    }

    auto sc = std::make_shared<SwapchainState>();
    sc->handle = *pSwapchain;
    sc->localTimeDomainId = localTimeDomainId;
    sc->lastTimeDomainsCounter = domCounter;
    sc->driverTimingQueueSize = kMinDriverTimingQueue;
    sc->calibClock.init(ds->pacer.caps.timestampPeriod);
    sc->sleeper.configure(ds->cfg.paceSpinUs);
    sc->pacer.configure(PacerConfig::fromConfig(ds->cfg));
    sc->pacer.setVrrActive(false);

    bool initialVrrOn = false;
    {
        std::lock_guard<std::mutex> lk(sc->mtx);
        const uint64_t nowNs = monoNowNs();
        initialVrrOn = refreshTimingPropertiesLocked(ds, sc.get());
        if (!sc->drmVrrAuthoritative && sc->cachedRefreshIntervalNs != UINT64_MAX) {
            logMsg(ds->cfg,
                   "pacer: skipped on swapchain %p (no VRR-capable DRM CRTC or wp_presentation v3)",
                   reinterpret_cast<void*>(keyOf(*pSwapchain)));
            return r;
        }
        if (initialVrrOn) {
            sc->pacer.setVrrActive(true);
            setSwapchainVrrTrackerLocked(ds, sc.get(), true);
            maybeRefreshCalibrationLocked(ds, sc.get(), nowNs);
        }
    }

    {
        std::lock_guard<std::mutex> lk(ds->pacer.mtx);
        ds->pacer.swapchains[keyOf(*pSwapchain)] = sc;
        ds->pacer.activeSwapchain = sc;
    }

    logMsg(ds->cfg,
           "pacer: swapchain %p ready (dynamic auto VRR, range %.0f-%.0f Hz, btr=%d, vrr=%d)",
           reinterpret_cast<void*>(keyOf(*pSwapchain)), sc->vrrInfo.minVrrHz, sc->vrrInfo.maxVrrHz,
           int(sc->vrrInfo.btrEnabled), int(initialVrrOn));
    return r;
}

void dDestroySwapchainKHR(DeviceState* ds, VkSwapchainKHR swapchain,
                          const VkAllocationCallbacks* pAllocator) {
    if (!ds || !ds->drv.DestroySwapchainKHR) return;
    if (swapchain != VK_NULL_HANDLE) {
        std::shared_ptr<SwapchainState> sc;
        {
            std::lock_guard<std::mutex> lk(ds->pacer.mtx);
            auto it = ds->pacer.swapchains.find(keyOf(swapchain));
            if (it != ds->pacer.swapchains.end()) {
                sc = std::move(it->second);
                ds->pacer.swapchains.erase(it);
            }
        }
        if (sc) {
            sc->shuttingDown.store(true, std::memory_order_release);
            PacerStatsSnapshot snap{};
            bool saveSnap = false;
            {
                std::lock_guard<std::mutex> scLk(sc->mtx);
                setSwapchainVrrTrackerLocked(ds, sc.get(), false);
                if (sc->pacer.isVrrActive()) {
                    snap = sc->pacer.snapshot();
                    saveSnap = (snap.pacedFrames > 0);
                }
            }
            if (saveSnap) {
                std::lock_guard<std::mutex> lk(ds->pacer.mtx);
                ds->pacer.lastSnapshot = snap;
                ds->pacer.hasLastSnapshot = true;
            }
        }
    }
    ds->drv.DestroySwapchainKHR(ds->device, swapchain, pAllocator);
}

VkResult dQueuePresentKHR(DeviceState* ds, VkQueue queue, const VkPresentInfoKHR* pPresentInfo) {
    if (!ds || !ds->drv.QueuePresentKHR) return VK_ERROR_FEATURE_NOT_PRESENT;
    if (!pPresentInfo || pPresentInfo->swapchainCount == 0 || !ds->cfg.paceEnabled ||
        !ds->pacer.caps.supported)
        return ds->drv.QueuePresentKHR(queue, pPresentInfo);

    // Skip pacing if caller passes VK_KHR_present_id (v1).
    if (findPNext<VkPresentIdKHR>(pPresentInfo->pNext, VK_STRUCTURE_TYPE_PRESENT_ID_KHR))
        return ds->drv.QueuePresentKHR(queue, pPresentInfo);

    const uint32_t count = pPresentInfo->swapchainCount;
    std::vector<std::shared_ptr<SwapchainState>> scs(count);
    for (uint32_t i = 0; i < count; ++i) {
        scs[i] = findSwapchain(ds, pPresentInfo->pSwapchains[i]);
        // VUID-VkPresentTimingsInfoEXT-pSwapchains-12234 requires all swapchains to support timing.
        if (!scs[i]) return ds->drv.QueuePresentKHR(queue, pPresentInfo);
    }

    const auto* origId2 =
        findPNext<VkPresentId2KHR>(pPresentInfo->pNext, VK_STRUCTURE_TYPE_PRESENT_ID_2_KHR);
    const auto* origTimings = findPNext<VkPresentTimingsInfoEXT>(
        pPresentInfo->pNext, VK_STRUCTURE_TYPE_PRESENT_TIMINGS_INFO_EXT);
    const auto* origMode = findPNext<VkSwapchainPresentModeInfoKHR>(
        pPresentInfo->pNext, VK_STRUCTURE_TYPE_SWAPCHAIN_PRESENT_MODE_INFO_KHR);

    const uint64_t nowNs = monoNowNs();
    bool allVrrActive = true;
    for (uint32_t i = 0; i < count; ++i) {
        SwapchainState* sc = scs[i].get();
        std::lock_guard<std::mutex> lk(sc->mtx);
        pollDrmVrrLocked(ds, sc, nowNs);
        if (!sc->pacer.isVrrActive()) {
            if (origId2 && origId2->swapchainCount == count && origId2->pPresentIds)
                sc->lastDriverPresentId =
                    std::max(sc->lastDriverPresentId, origId2->pPresentIds[i]);
            allVrrActive = false;
        }
    }
    if (!allVrrActive) return ds->drv.QueuePresentKHR(queue, pPresentInfo);

    PresentPNextPatcher patcher;
    bool needReplaceMode = false;
    bool needModifyIds = false;
    std::vector<uint64_t> scheduledDriverIds(count, 0);

    patcher.presentIds.assign(count, 0);
    if (origMode && origMode->swapchainCount == count && origMode->pPresentModes)
        patcher.modes.assign(origMode->pPresentModes, origMode->pPresentModes + count);
    patcher.timingItems.resize(count);

    for (uint32_t i = 0; i < count; ++i) {
        SwapchainState* sc = scs[i].get();
        std::unique_lock<std::mutex> lk(sc->mtx);
        bool vrrStillActive = true;
        drainDriverTimingsLocked(ds, sc, nowNs, &vrrStillActive);
        if (!vrrStillActive) {
            applyVrrStateLocked(ds, sc, false, nowNs);
            lk.unlock();
            cancelScheduledPresents(scs, scheduledDriverIds, i);
            return ds->drv.QueuePresentKHR(queue, pPresentInfo);
        }

        if (origMode && i < patcher.modes.size() && patcher.modes[i] != VK_PRESENT_MODE_FIFO_KHR) {
            patcher.modes[i] = VK_PRESENT_MODE_FIFO_KHR;
            needReplaceMode = true;
        }

        const uint64_t appId = (origId2 && origId2->swapchainCount == count && origId2->pPresentIds)
                                   ? origId2->pPresentIds[i]
                                   : 0;
        uint64_t driverId = appId;
        if (driverId == 0 || driverId <= sc->lastDriverPresentId) {
            driverId = sc->lastDriverPresentId + 1;
            needModifyIds = true;
        }
        sc->lastDriverPresentId = driverId;
        recordIdMapLocked(sc, appId, driverId);
        patcher.presentIds[i] = driverId;
        scheduledDriverIds[i] = driverId;

        VkPresentStageFlagsEXT appStages = 0;
        uint64_t appTargetTime = 0;
        if (origTimings && origTimings->swapchainCount == count && origTimings->pTimingInfos) {
            appStages = origTimings->pTimingInfos[i].presentStageQueries;
            appTargetTime = origTimings->pTimingInfos[i].targetTime;
        }
        buildPresentTimingItem(sc, nowNs, driverId, appId, appStages, appTargetTime,
                               &patcher.timingItems[i]);
    }

    const bool needAttachId2 = (origId2 == nullptr) || needModifyIds;
    patcher.id2.sType = VK_STRUCTURE_TYPE_PRESENT_ID_2_KHR;
    patcher.id2.swapchainCount = count;
    patcher.id2.pPresentIds = patcher.presentIds.data();

    patcher.timings.sType = VK_STRUCTURE_TYPE_PRESENT_TIMINGS_INFO_EXT;
    patcher.timings.swapchainCount = count;
    patcher.timings.pTimingInfos = patcher.timingItems.data();

    patcher.modeInfo.sType = VK_STRUCTURE_TYPE_SWAPCHAIN_PRESENT_MODE_INFO_KHR;
    patcher.modeInfo.swapchainCount = count;
    patcher.modeInfo.pPresentModes = patcher.modes.data();

    const VkPresentInfoKHR* submitInfo = pPresentInfo;
    if (patcher.build(pPresentInfo, origTimings, true, needAttachId2 ? origId2 : nullptr,
                      needAttachId2, needReplaceMode ? origMode : nullptr)) {
        submitInfo = &patcher.info;
    }

    const VkResult r = ds->drv.QueuePresentKHR(queue, submitInfo);
    if (r < 0) cancelScheduledPresents(scs, scheduledDriverIds, count);
    return r;
}

VkResult dWaitForPresent2KHR(DeviceState* ds, VkSwapchainKHR swapchain,
                             const VkPresentWait2InfoKHR* pPresentWait2Info) {
    if (!ds || !pPresentWait2Info) return VK_ERROR_INITIALIZATION_FAILED;
    if (!ds->drv.WaitForPresent2KHR) return VK_ERROR_FEATURE_NOT_PRESENT;

    std::shared_ptr<SwapchainState> sc = findSwapchain(ds, swapchain);
    if (!sc) return ds->drv.WaitForPresent2KHR(ds->device, swapchain, pPresentWait2Info);

    bool vrrActive = false;
    uint64_t driverId = pPresentWait2Info->presentId;
    {
        std::lock_guard<std::mutex> lk(sc->mtx);
        vrrActive = sc->pacer.isVrrActive();
        if (vrrActive) driverId = mapAppToDriverIdLocked(sc.get(), pPresentWait2Info->presentId);
    }
    if (!vrrActive) return ds->drv.WaitForPresent2KHR(ds->device, swapchain, pPresentWait2Info);

    const uint64_t callStartNs = monoNowNs();
    VkPresentWait2InfoKHR patched = *pPresentWait2Info;
    patched.presentId = driverId;
    const VkResult r = ds->drv.WaitForPresent2KHR(ds->device, swapchain, &patched);
    if (r != VK_SUCCESS) return r;

    uint64_t wakeDeadlineNs = 0;
    uint64_t nowAfterWait = monoNowNs();
    {
        std::lock_guard<std::mutex> lk(sc->mtx);
        if (!sc->pacer.isVrrActive()) return r;
        bool vrrStillActive = true;
        drainDriverTimingsLocked(ds, sc.get(), nowAfterWait, &vrrStillActive);
        if (!vrrStillActive) {
            applyVrrStateLocked(ds, sc.get(), false, nowAfterWait);
            return r;
        }
        wakeDeadlineNs = sc->pacer.computeJitWakeTime(driverId, nowAfterWait,
                                                      pPresentWait2Info->timeout, callStartNs);
    }

    uint64_t sleptNs = 0;
    if (wakeDeadlineNs > nowAfterWait) {
        sc->sleeper.sleepUntil(wakeDeadlineNs, &sc->shuttingDown);
        const uint64_t afterSleep = monoNowNs();
        sleptNs = subSat(afterSleep, nowAfterWait);
        nowAfterWait = afterSleep;
    }

    {
        std::lock_guard<std::mutex> lk(sc->mtx);
        if (sc->pacer.isVrrActive()) {
            sc->pacer.setSpinTailObservedNs(sc->sleeper.observedSpinNs());
            sc->pacer.onFrameWake(driverId, nowAfterWait, sleptNs);
        }
    }
    return r;
}

VkResult dSetSwapchainPresentTimingQueueSizeEXT(DeviceState* ds, VkSwapchainKHR swapchain,
                                                uint32_t size) {
    if (!ds || !ds->drv.SetSwapchainPresentTimingQueueSizeEXT) return VK_ERROR_FEATURE_NOT_PRESENT;
    std::shared_ptr<SwapchainState> sc = findSwapchain(ds, swapchain);
    if (!sc) return ds->drv.SetSwapchainPresentTimingQueueSizeEXT(ds->device, swapchain, size);

    std::lock_guard<std::mutex> lk(sc->mtx);
    sc->appTimingQueueSize = size;
    const uint32_t targetDriverSize = std::max(size, kMinDriverTimingQueue);
    if (targetDriverSize <= sc->driverTimingQueueSize) return VK_SUCCESS;
    const VkResult r =
        ds->drv.SetSwapchainPresentTimingQueueSizeEXT(ds->device, swapchain, targetDriverSize);
    if (r == VK_SUCCESS) sc->driverTimingQueueSize = targetDriverSize;
    return r;
}

VkResult
dGetSwapchainTimingPropertiesEXT(DeviceState* ds, VkSwapchainKHR swapchain,
                                 VkSwapchainTimingPropertiesEXT* pSwapchainTimingProperties,
                                 uint64_t* pSwapchainTimingPropertiesCounter) {
    if (!ds || !ds->drv.GetSwapchainTimingPropertiesEXT) return VK_ERROR_FEATURE_NOT_PRESENT;
    const VkResult r = ds->drv.GetSwapchainTimingPropertiesEXT(
        ds->device, swapchain, pSwapchainTimingProperties, pSwapchainTimingPropertiesCounter);
    if (r != VK_SUCCESS || !pSwapchainTimingProperties) return r;

    std::shared_ptr<SwapchainState> sc = findSwapchain(ds, swapchain);
    if (!sc) return r;

    std::lock_guard<std::mutex> lk(sc->mtx);
    sc->cachedRefreshDurationNs = pSwapchainTimingProperties->refreshDuration;
    sc->cachedRefreshIntervalNs = pSwapchainTimingProperties->refreshInterval;
    if (pSwapchainTimingPropertiesCounter) {
        sc->cachedTimingPropertiesCounter = *pSwapchainTimingPropertiesCounter;
        sc->lastTimingPropertiesCounter =
            std::max(sc->lastTimingPropertiesCounter, *pSwapchainTimingPropertiesCounter);
    }
    sc->pacer.setDisplayTiming(pSwapchainTimingProperties->refreshDuration,
                               pSwapchainTimingProperties->refreshInterval);
    if (pSwapchainTimingProperties->refreshInterval == UINT64_MAX)
        applyVrrStateLocked(ds, sc.get(), true, monoNowNs());
    else if (pSwapchainTimingProperties->refreshInterval > 0 &&
             pSwapchainTimingProperties->refreshDuration > 0)
        applyVrrStateLocked(ds, sc.get(), false, monoNowNs());
    else
        setSwapchainVrrTrackerLocked(ds, sc.get(), sc->pacer.isVrrActive());
    return r;
}

VkResult dGetPastPresentationTimingEXT(
    DeviceState* ds, const VkPastPresentationTimingInfoEXT* pPastPresentationTimingInfo,
    VkPastPresentationTimingPropertiesEXT* pPastPresentationTimingProperties) {
    if (!ds || !ds->drv.GetPastPresentationTimingEXT || !pPastPresentationTimingInfo ||
        !pPastPresentationTimingProperties)
        return VK_ERROR_FEATURE_NOT_PRESENT;

    std::shared_ptr<SwapchainState> sc = findSwapchain(ds, pPastPresentationTimingInfo->swapchain);
    if (!sc)
        return ds->drv.GetPastPresentationTimingEXT(ds->device, pPastPresentationTimingInfo,
                                                    pPastPresentationTimingProperties);

    std::unique_lock<std::mutex> lk(sc->mtx);
    if (!sc->pacer.isVrrActive() && sc->appReplayRing.empty()) {
        lk.unlock();
        return ds->drv.GetPastPresentationTimingEXT(ds->device, pPastPresentationTimingInfo,
                                                    pPastPresentationTimingProperties);
    }
    if (sc->pacer.isVrrActive()) drainDriverTimingsLocked(ds, sc.get(), monoNowNs(), nullptr);

    pPastPresentationTimingProperties->timingPropertiesCounter = sc->lastTimingPropertiesCounter;
    pPastPresentationTimingProperties->timeDomainsCounter = sc->lastTimeDomainsCounter;

    if (!pPastPresentationTimingProperties->pPresentationTimings) {
        pPastPresentationTimingProperties->presentationTimingCount =
            static_cast<uint32_t>(sc->appReplayRing.size());
        return VK_SUCCESS;
    }

    const uint32_t toCopy =
        std::min<uint32_t>(pPastPresentationTimingProperties->presentationTimingCount,
                           static_cast<uint32_t>(sc->appReplayRing.size()));
    for (uint32_t i = 0; i < toCopy; ++i) {
        copyReplayTimingRecord(sc->appReplayRing.front(),
                               &pPastPresentationTimingProperties->pPresentationTimings[i]);
        sc->appReplayRing.pop_front();
    }
    pPastPresentationTimingProperties->presentationTimingCount = toCopy;
    return sc->appReplayRing.empty() ? VK_SUCCESS : VK_INCOMPLETE;
}

void dAntiLagUpdateAMD(DeviceState* ds, const VkAntiLagDataAMD* pData) {
    if (!ds || !ds->drv.AntiLagUpdateAMD || !pData) return;
    if (!ds->cfg.paceEnabled || !ds->pacer.caps.supported || !ds->pacer.gpuTracker.isActive()) {
        ds->drv.AntiLagUpdateAMD(ds->device, pData);
        return;
    }

    // Disable the driver's competing Anti-Lag sleep loop while our pacer owns VRR frame pacing.
    VkAntiLagDataAMD patched = *pData;
    patched.mode = VK_ANTI_LAG_MODE_OFF_AMD;
    ds->drv.AntiLagUpdateAMD(ds->device, &patched);
}

bool dGetPacerStats(DeviceState* ds, PacerStatsSnapshot* out) {
    if (!ds || !out || !ds->cfg.paceEnabled || !ds->pacer.caps.supported) return false;
    std::shared_ptr<SwapchainState> sc;
    {
        std::lock_guard<std::mutex> lk(ds->pacer.mtx);
        sc = ds->pacer.activeSwapchain.lock();
        if (!sc) {
            if (!ds->pacer.hasLastSnapshot) return false;
            *out = ds->pacer.lastSnapshot;
            return out->pacedFrames > 0;
        }
    }
    std::lock_guard<std::mutex> lk(sc->mtx);
    if (!sc->pacer.isVrrActive()) return false;
    *out = sc->pacer.snapshot();
    return out->pacedFrames > 0;
}

void pacerDeviceDestroy(DeviceState* ds) {
    if (!ds) return;
    {
        std::lock_guard<std::mutex> lk(ds->pacer.mtx);
        for (auto& kv : ds->pacer.swapchains) {
            if (!kv.second) continue;
            kv.second->shuttingDown.store(true, std::memory_order_release);
            std::lock_guard<std::mutex> scLk(kv.second->mtx);
            setSwapchainVrrTrackerLocked(ds, kv.second.get(), false);
        }
        ds->pacer.swapchains.clear();
        ds->pacer.activeSwapchain.reset();
    }
    ds->pacer.gpuTracker.destroy(ds);
}

} // namespace vktuning
