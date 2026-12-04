// vkt_config.h -- environment configuration.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <strings.h>
#include <vulkan/vulkan.h>

#include "vkt_constants.h"
#include "vkt_util.h"

namespace vktuning {

struct Config {
    bool layerDisabled = false; // VK_TUNING_DISABLE=1 disables both sparse cache and pacer
    bool enabled = true;        // sparse bind cache active (cleared if sparseBinding unused)
    bool deferUnbind = true;    // keep unbound tiles mapped
    bool resourceCache = true;  // resurrect identical destroyed resources
    bool log = true;            // configuration and statistics on stderr
    bool statsFile = true;      // append statistics to statsFilePath
    char statsFilePath[256] = "";
    // Presented frames between statistics lines; 0 reports only at device exit.
    uint32_t statsEveryFrames = kDefaultStatsEveryFrames;
    uint32_t resourceCacheMax = kDefaultResourceCacheMax;
    VkDeviceSize quarantineBudget = mbToBytes(kDefaultBudgetMb);
    VkDeviceSize retainedBudget = mbToBytes(kDefaultBudgetMb);

    // Dynamic VRR hardware frame pacer (always dynamic auto).
    bool paceEnabled = true;
    bool paceCapIgnored = false;
    double paceMinVrrHz = 0.0; // 0 = auto-detected from DRM/EDID
    uint64_t paceSpinUs = kDefaultPaceSpinUs;
    uint64_t paceHeadroomUs = 0; // 0 = adaptive auto headroom

    static Config fromEnv() {
        Config c;
        c.layerDisabled = envFlag("VK_TUNING_DISABLE", false);
        c.enabled = !c.layerDisabled;
        c.deferUnbind = envFlag("VK_TUNING_DEFER_UNBIND", true);
        c.resourceCache = envFlag("VK_TUNING_RESOURCE_CACHE", true);
        c.log = envFlag("VK_TUNING_LOG", true);
        c.statsFile = envFlag("VK_TUNING_STATS", true);
        const uint64_t every = envU64("VK_TUNING_STATS_EVERY_FRAMES", kDefaultStatsEveryFrames);
        c.statsEveryFrames = every > UINT32_MAX ? UINT32_MAX : uint32_t(every);
        const uint64_t cacheMax = envU64("VK_TUNING_RESOURCE_CACHE_MAX", kDefaultResourceCacheMax);
        c.resourceCacheMax = cacheMax > UINT32_MAX ? UINT32_MAX : uint32_t(cacheMax);
        c.quarantineBudget = mbToBytes(envU64("VK_TUNING_QUARANTINE_MB", kDefaultBudgetMb));
        c.retainedBudget = mbToBytes(envU64("VK_TUNING_RETAINED_MB", kDefaultBudgetMb));
        snprintf(c.statsFilePath, sizeof(c.statsFilePath), "%s",
                 envStr("VK_TUNING_STATS_FILE", kDefaultStatsFile));

        c.paceEnabled = !c.layerDisabled;
        if (!c.layerDisabled) {
            const char* pacerVal = envStr("VK_TUNING_PACER", "");
            if (pacerVal[0] != '\0') {
                if (!strcasecmp(pacerVal, "0") || !strcasecmp(pacerVal, "off") ||
                    !strcasecmp(pacerVal, "false")) {
                    c.paceEnabled = false;
                } else if (strcasecmp(pacerVal, "auto") != 0 && strcasecmp(pacerVal, "1") != 0 &&
                           strcasecmp(pacerVal, "on") != 0 && strcasecmp(pacerVal, "true") != 0) {
                    // Fixed FPS caps are never honored: stay in dynamic auto mode.
                    c.paceEnabled = true;
                    c.paceCapIgnored = true;
                }
            }
        }
        const double minVrr = envDouble("VK_TUNING_PACE_MIN_VRR_HZ", 0.0);
        if (minVrr > 0.0) c.paceMinVrrHz = std::clamp(minVrr, kMinVrrHzBound, kMaxVrrHzBound);
        c.paceSpinUs = std::min<uint64_t>(envU64("VK_TUNING_PACE_SPIN_US", kDefaultPaceSpinUs),
                                          kMaxPaceSpinUs);
        c.paceHeadroomUs =
            std::min<uint64_t>(envU64("VK_TUNING_PACE_HEADROOM_US", 0), kMaxPaceHeadroomUs);
        return c;
    }
};

} // namespace vktuning
