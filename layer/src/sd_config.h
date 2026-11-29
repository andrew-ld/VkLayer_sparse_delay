// sd_config.h -- environment configuration.
#pragma once

#include <cstdint>
#include <cstdio>
#include <vulkan/vulkan.h>

#include "sd_util.h"

namespace sdelay {

#ifdef _WIN32
inline constexpr const char* kDefaultStatsFile = "sparse_delay_stats.log";
#else
inline constexpr const char* kDefaultStatsFile = "/tmp/sparse_delay_stats.log";
#endif

struct Config {
    bool enabled = true;       // false turns the layer into a pass-through
    bool deferUnbind = true;   // keep unbound tiles mapped
    bool resourceCache = true; // resurrect identical destroyed resources
    bool log = true;           // configuration and statistics on stderr
    bool statsFile = true;     // append statistics to statsFilePath
    char statsFilePath[256] = "";
    // Presented frames between statistics lines; 0 reports only at device exit.
    uint32_t statsEveryFrames = 100;
    uint32_t resourceCacheMax = 512;
    VkDeviceSize quarantineBudget = 2ull << 30;
    VkDeviceSize retainedBudget = 2ull << 30;

    static Config fromEnv() {
        Config c;
        c.enabled = !envFlag("SPARSE_DELAY_DISABLE", false);
        c.deferUnbind = envFlag("SPARSE_DELAY_DEFER_UNBIND", true);
        c.resourceCache = envFlag("SPARSE_DELAY_RESOURCE_CACHE", true);
        c.log = envFlag("SPARSE_DELAY_LOG", true);
        c.statsFile = envFlag("SPARSE_DELAY_STATS", true);
        const uint64_t every = envU64("SPARSE_DELAY_STATS_EVERY_FRAMES", 100);
        c.statsEveryFrames = every > UINT32_MAX ? UINT32_MAX : uint32_t(every);
        const uint64_t cacheMax = envU64("SPARSE_DELAY_RESOURCE_CACHE_MAX", 512);
        c.resourceCacheMax = cacheMax > UINT32_MAX ? UINT32_MAX : uint32_t(cacheMax);
        c.quarantineBudget = mbToBytes(envU64("SPARSE_DELAY_QUARANTINE_MB", 2048));
        c.retainedBudget = mbToBytes(envU64("SPARSE_DELAY_RETAINED_MB", 2048));
        snprintf(c.statsFilePath, sizeof(c.statsFilePath), "%s",
                 envStr("SPARSE_DELAY_STATS_FILE", kDefaultStatsFile));
        return c;
    }
};

} // namespace sdelay
