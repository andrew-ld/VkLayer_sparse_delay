// vkt_drm_vrr.h -- unprivileged DRM KMS / EDID VRR monitor range and kernel BTR calculator.
#pragma once

#include <cstddef>
#include <cstdint>

namespace vktuning {

struct DisplayVrrInfo {
    double minVrrHz = 0.0;         // EDID or override VRR floor (Hz)
    double maxVrrHz = 0.0;         // EDID/CRTC VRR ceiling (Hz)
    uint64_t nominalRefreshNs = 0; // active CRTC mode period (ns), 0 if unavailable
    uint64_t lineTimeNs = 0;       // active CRTC scanline time (ns), 0 if unavailable
    uint64_t btrMarginNs = 0;      // kernel BTR hysteresis margin (ns)
    uint64_t btrEnterNs = 0;       // kernel single-frame BTR entry period (ns)
    uint64_t btrExitNs = 0;        // kernel BTR exit period (ns)
    bool vrrCapable = false;       // connector vrr_capable property
    bool vrrEnabled = false;       // CRTC VRR_ENABLED property (if probed via DRM)
    bool btrEnabled = false;       // maxVrrHz >= 2 * minVrrHz
    bool fromDrm = false;          // true if populated via /dev/dri/cardN ioctl
    int drmCardIndex = -1;         // /dev/dri/cardN index when fromDrm == true
    uint32_t drmCrtcId = 0;        // active CRTC object ID
    uint32_t drmVrrPropId = 0;     // CRTC VRR_ENABLED property ID
};

// Parses EDID 1.4 / CTA-861 vendor VRR VSDB / DisplayID 2.0 (0x25) /
// HDMI 2.1 HF-VSDB/SCDB using kernel display manager precedence.
bool parseEdidVrrRange(const uint8_t* data, size_t len, double* outMinHz, double* outMaxHz);

// Computes kernel VRR BTR (LFC) entry/exit periods from min/max VRR bounds.
void computeVrrBtrBounds(DisplayVrrInfo* info, uint64_t refreshDurationNs);

// Probes active VRR-capable outputs via unprivileged /dev/dri/cardN KMS ioctls.
// hintRefreshDurationNs (from VK_EXT_present_timing) disambiguates multi-monitor setups when > 0.
DisplayVrrInfo probeDisplayVrrInfo(uint64_t hintRefreshDurationNs, double minVrrOverrideHz);

// Fast unprivileged poll of the matched CRTC's live DRM VRR_ENABLED property.
// Returns true if the property was read successfully into *outEnabled.
bool pollDrmVrrEnabled(const DisplayVrrInfo& info, bool* outEnabled);

} // namespace vktuning
