// vkt_constants.h -- centralized configuration defaults, timing units, sparse & pacer constants.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vulkan/vulkan.h>

namespace vktuning {

// ------------------------------------------------------------------ time units

inline constexpr uint64_t kUs = 1000ull;
inline constexpr uint64_t kMs = 1000000ull;
inline constexpr uint64_t kSec = 1000000000ull;

// --------------------------------------------------------------- hash & memory

inline constexpr uint64_t kFnvHashSeed = 1469598103934665603ull;
inline constexpr uint64_t kGoldenHashSeed = 0x9e3779b97f4a7c15ull;

// Default VkMemoryPriorityAllocateInfoEXT::priority when omitted is 0.5f.
inline constexpr uint32_t kDefaultPriorityBits = 0x3F000000u;

// ------------------------------------------------------------- config defaults

inline constexpr const char* kDefaultStatsFile = "/tmp/vkLayer_tuning_stats.log";
inline constexpr uint32_t kDefaultStatsEveryFrames = 100;
inline constexpr uint32_t kDefaultResourceCacheMax = 512;
inline constexpr uint64_t kDefaultBudgetMb = 2048;
inline constexpr uint64_t kDefaultPaceSpinUs = 350;
inline constexpr uint64_t kMaxPaceSpinUs = 5000;
inline constexpr uint64_t kMaxPaceHeadroomUs = 20000;
inline constexpr double kMinVrrHzBound = 1.0;
inline constexpr double kMaxVrrHzBound = 1000.0;

// ------------------------------------------------------ sparse tracker & cache

inline constexpr VkDeviceSize kBufferPageSize = 64ull * 1024ull;
inline constexpr VkDeviceSize kImageTileEstimate = 64ull * 1024ull;
inline constexpr uint32_t kRecMask = 0x3FFFFFFFu;
inline constexpr uint32_t kRecUnknown = kRecMask;
inline constexpr uint32_t kPageFlagNoDefer = 1u << 30;
inline constexpr uint32_t kPageFlagPendingUnbind = 1u << 31;
inline constexpr uint64_t kMaxTrackedPages = 1ull << 20; // 1M pages max per resource
inline constexpr size_t kTrackerRecordHardCap = size_t(1) << 18;
inline constexpr uint64_t kMaxOpaqueBindPages = 4096;
inline constexpr size_t kMaxOpaquePages = 65536;
inline constexpr size_t kPoolRetainKeys = 64;
inline constexpr size_t kMaxFreePendingReleases = 64;
inline constexpr uint64_t kMaxTilesPerRelease = 65536;
inline constexpr size_t kRetainedCompactMin = 1024;
inline constexpr uint32_t kClockMinRingSlots = 8;
inline constexpr uint32_t kClockMaxLaneSlots = 4096;
inline constexpr size_t kClockFastSlots = 64;

// ------------------------------------------------------------ swapchain / sync

inline constexpr VkPresentStageFlagsEXT kRequiredPresentStages =
    VK_PRESENT_STAGE_IMAGE_FIRST_PIXEL_OUT_BIT_EXT | VK_PRESENT_STAGE_QUEUE_OPERATIONS_END_BIT_EXT;
inline constexpr uint32_t kMinDriverTimingQueue = 64;
inline constexpr uint32_t kPastTimingBatchSize = 32;
inline constexpr uint32_t kMaxTimingStages = 4;
inline constexpr uint32_t kTsRingSlots = 1024;
inline constexpr size_t kMaxTsStash = 4096;
inline constexpr uint64_t kDrmVrrPollIntervalNs = 250 * kMs;
inline constexpr uint64_t kDrmVrrBypassPollIntervalNs = 100 * kMs;
inline constexpr uint64_t kCalibRefreshIntervalNs = 1 * kSec;
inline constexpr uint64_t kMaxCalibDeviationNs = 5 * kMs;
inline constexpr int64_t kMaxCalibDeltaNs = 60 * int64_t(kSec);
inline constexpr double kMaxCalibDeltaDoubleNs = 6e10;

// -------------------------------------------------------- DRM / EDID / VRR BTR

// Kernel VRR BTR maximum margin (2500 us).
inline constexpr uint64_t kBtrMaxMarginNs = 2500 * kUs;
inline constexpr int kMaxDrmCards = 8;
inline constexpr size_t kMaxDrmBlobBytes = 65536;
inline constexpr double kMinVrrSpanHz = 10.0;

inline constexpr size_t kEdidBlockSize = 128;
inline constexpr uint8_t kEdidExtTagCta = 0x02;
inline constexpr uint8_t kEdidExtTagDisplayId = 0x70;
inline constexpr uint8_t kEdidDescTagRangeLimits = 0xFD;
inline constexpr uint8_t kCtaTagVendor = 3;
inline constexpr uint8_t kCtaTagExtended = 7;
inline constexpr uint8_t kCtaExtTagHfScdb = 0x79;
inline constexpr uint32_t kOuiVendorVrr = 0x00001Au;
inline constexpr uint32_t kOuiHdmiForum = 0xC45DD8u;
inline constexpr uint8_t kDisplayIdTagRangeLimits = 0x25;

// ------------------------------------------------------- GPU busy & timestamps

inline constexpr uint64_t kTargetBusyWindowNs = 180 * kMs;
inline constexpr uint64_t kMaxBusyWindowNs = 350 * kMs;
inline constexpr uint64_t kMaxSingleIntervalNs = 500 * kMs;
inline constexpr uint64_t kMaxQueueDelayNs = 250 * kMs;
inline constexpr uint64_t kMaxQueuedGpuGapNs = 850 * kUs;
inline constexpr uint64_t kQueuedSubmitSlackNs = 50 * kUs;

// ----------------------------------------------------- pacer & auto JIT tuning

// Compositor early commit bias bounds (~1.5-2.0 ms typical on VRR).
inline constexpr int64_t kCompositorVrrJumpBiasNs = int64_t(1500 * kUs);
inline constexpr int64_t kMaxCompositorBiasNs = int64_t(4500 * kUs);
inline constexpr int64_t kBiasOutlierNs = int64_t(4 * kMs);
inline constexpr int64_t kBiasIntegralGainPct = 12;
inline constexpr uint64_t kMinPresentLeadNs = 500 * kUs;

// Auto JIT headroom bounds before target scanout.
inline constexpr uint64_t kAutoHeadroomFloorNs = 2500 * kUs;
inline constexpr uint64_t kMaxAutoHeadroomNs = 7000 * kUs;
inline constexpr uint64_t kMaxLearnedHeadroomFloorNs = 4500 * kUs;
inline constexpr uint64_t kMinWaitGapNs = 2000 * kUs;
inline constexpr uint64_t kCompositorBiasHeadroomPadNs = 1000 * kUs;
inline constexpr uint64_t kWorkEnvelopePadNs = 400 * kUs;

// Adaptive sleeper limits.
inline constexpr uint64_t kSleeperDefaultOvershootNs = 80 * kUs;
inline constexpr uint64_t kSleeperSpikePadNs = 150 * kUs;
inline constexpr uint64_t kSleeperFloorPadNs = 100 * kUs;
inline constexpr uint64_t kMaxAdaptiveSpinNs = 1500 * kUs;
inline constexpr uint64_t kMaxSleepSliceNs = 50 * kMs;

// Dynamic VRR ceiling guard band (~300 us floor).
inline constexpr uint64_t kMinVrrCeilingMarginNs = 300 * kUs;
inline constexpr uint64_t kMaxVrrCeilingMarginNs = 650 * kUs;
inline constexpr uint64_t kMaxTargetPeriodNs = 50 * kMs; // 20 FPS safety floor
inline constexpr uint64_t kMaxWakeAgeNs = 500 * kMs;
inline constexpr uint64_t kMaxFrametimeSampleNs = 2000 * kMs;
inline constexpr uint64_t kStartupWarmupFrames = 8;

// 97% GPU-busy deadband controller and two-tier qDelay saturation knee.
inline constexpr double kGpuTargetBusy = 0.97;
inline constexpr double kGpuTargetFloor = 0.91;
inline constexpr double kGpuDeadbandHigh = 0.975;
inline constexpr double kGpuDeadbandLowDelta = 0.018;
inline constexpr double kGpuReleaseAimDelta = 0.010;
inline constexpr double kCpuBoundGpuMax = 0.88;
inline constexpr uint64_t kQueueDelayHoldNs = 400 * kUs;
inline constexpr uint64_t kQueueDelayAttackNs = 600 * kUs;
inline constexpr uint64_t kQueueDelayEmaAttackNs = 1200 * kUs;
inline constexpr uint32_t kGpuEdgeCooldownFrames = 40;
inline constexpr uint32_t kGpuEdgeRecoveryFrames = 150;
inline constexpr uint32_t kMinCleanReleaseFrames = 24;
inline constexpr uint64_t kMinValidDtCapNs = 40 * kMs;
inline constexpr uint64_t kMaxValidDtCapNs = 80 * kMs;
inline constexpr uint64_t kJitBigHeadroomNs = 4 * kMs;

// Asymmetric period-space slew-rate limits (ns/s).
inline constexpr double kAttackSlewNsPerSec = 3.0 * double(kMs);
inline constexpr double kFastAttackSlewNsPerSec = 25.0 * double(kMs);
inline constexpr double kReleaseSlewNsPerSec = 0.6 * double(kMs);
inline constexpr double kMaxReleaseSlewNsPerSec = 2.5 * double(kMs);

// Kernel BTR guard bands around entry (T_max - 1250 us) and exit (T_max - 3750 us).
inline constexpr uint64_t kBtrAboveGuardNs = 500 * kUs;
inline constexpr uint64_t kBtrInsidePadNs = 750 * kUs;
inline constexpr uint64_t kBtrExitGuardNs = 500 * kUs;
inline constexpr uint64_t kBtrFastExitHeadroomNs = 2 * kMs;
inline constexpr uint64_t kBtrFastExitJitNs = 6 * kMs;
inline constexpr double kBtrFastExitMaxBusy = 0.55;
inline constexpr uint32_t kBtrEnterConfirmFrames = 3;
inline constexpr uint32_t kBtrExitConfirmFrames = 30;
inline constexpr uint32_t kBtrFastExitConfirmFrames = 12;

} // namespace vktuning
