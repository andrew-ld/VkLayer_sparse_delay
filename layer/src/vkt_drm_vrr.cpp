// vkt_drm_vrr.cpp -- unprivileged DRM KMS / EDID VRR range detection matching kernel display logic.
#include "vkt_drm_vrr.h"

#include <drm/drm.h>
#include <drm/drm_mode.h>
#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

#include "vkt_constants.h"
#include "vkt_util.h"

namespace vktuning {

namespace {

// ------------------------------------------------------------------ EDID types

struct VrrRange {
    uint32_t minHz = 0;
    uint32_t maxHz = 0;

    bool valid() const { return minHz > 0 && maxHz > minHz; }
    bool hasMin() const { return minHz > 0; }
};

struct EdidMinQuirk {
    uint16_t mfgId;
    uint16_t prodCode;
    uint32_t minHz;
};

constexpr uint16_t packEdidMfg(char a, char b, char c) {
    return static_cast<uint16_t>((uint16_t(a - '@') << 10) | (uint16_t(b - '@') << 5) |
                                 uint16_t(c - '@'));
}

bool hasValidEdidHeader(const uint8_t* data, size_t len) {
    static constexpr uint8_t kHeader[8] = {0x00, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x00};
    return data && len >= kEdidBlockSize && std::memcmp(data, kHeader, sizeof(kHeader)) == 0;
}

// Base EDID 1.4 Monitor Range Limits descriptor (0xFD, continuous frequency).
VrrRange parseBaseRangeLimits(const uint8_t* base) {
    const bool edid14Continuous = (base[19] >= 4) && ((base[24] & 0x01u) != 0);
    if (!edid14Continuous) return {};

    for (size_t off = 54; off <= 108; off += 18) {
        const uint8_t* d = base + off;
        if (d[0] == 0x00 && d[1] == 0x00 && d[2] == 0x00 && d[3] == kEdidDescTagRangeLimits &&
            d[10] == 0x01) {
            return {uint32_t(d[5]) + ((d[4] & 0x01u) ? 255u : 0u),
                    uint32_t(d[6]) + ((d[4] & 0x02u) ? 255u : 0u)};
        }
    }
    return {};
}

// CTA-861 vendor VRR VSDB (v1-v3, OUI 0x00001A).
VrrRange parseVendorVrrVsdb(const uint8_t* payload, size_t len) {
    if (len < 8) return {};
    const uint8_t ver = payload[3];
    const size_t minLen = (ver == 1) ? 8 : (ver == 2 ? 13 : 15);
    if (ver == 0 || len < minLen || (payload[4] & 0x01u) == 0) return {};

    const uint32_t minHz = payload[5];
    uint32_t maxHz = payload[6];
    if (ver >= 3) {
        maxHz = uint32_t(payload[13]) | ((uint32_t(payload[14]) & 0x03u) << 8);
        if (len >= 21) maxHz |= (uint32_t(payload[20]) & 0x03u) << 10;
    }
    const VrrRange r{minHz, maxHz};
    return r.valid() ? r : VrrRange{};
}

// HDMI 2.1 Forum VSDB / SCDB gaming VRR fields (vmax == 0 falls back to base maxHz).
VrrRange parseHdmi21Vrr(const uint8_t* db, size_t blen) {
    if (blen < 9) return {};
    const uint32_t vmin = db[9] & 0x3Fu;
    const uint32_t vmax = (blen >= 10) ? (((uint32_t(db[9]) & 0xC0u) << 2) | uint32_t(db[10])) : 0;
    if (vmin == 0 || vmin > 48 || (vmax != 0 && vmax < 100)) return {};
    return {vmin, vmax};
}

void parseCta861Block(const uint8_t* ext, VrrRange* vendorRange, VrrRange* hdmiRange) {
    const size_t dtdOffset = ext[2];
    if (dtdOffset <= 4 || dtdOffset >= kEdidBlockSize) return;

    size_t pos = 4;
    while (pos < dtdOffset) {
        const uint8_t hdr = ext[pos];
        const uint8_t tag = (hdr >> 5) & 0x07u;
        const size_t blen = hdr & 0x1Fu;
        if (pos + 1 + blen > dtdOffset) break;

        const uint8_t* db = ext + pos;
        const uint8_t* payload = db + 1;
        if (tag == kCtaTagVendor && blen >= 3) {
            const uint32_t oui = readLe24(payload);
            if (oui == kOuiVendorVrr) {
                if (const VrrRange r = parseVendorVrrVsdb(payload, blen); r.valid())
                    *vendorRange = r;
            } else if (oui == kOuiHdmiForum) {
                if (const VrrRange r = parseHdmi21Vrr(db, blen); r.hasMin()) *hdmiRange = r;
            }
        } else if (tag == kCtaTagExtended && blen >= 10 && payload[0] == kCtaExtTagHfScdb) {
            if (const VrrRange r = parseHdmi21Vrr(db, blen); r.hasMin()) *hdmiRange = r;
        }
        pos += 1 + blen;
    }
}

// DisplayID 2.0 Dynamic Video Timing Range Limits (tag 0x25).
VrrRange parseDisplayIdRange(const uint8_t* ext) {
    for (size_t j = 0; j + 13 < kEdidBlockSize; ++j) {
        if (ext[j] != kDisplayIdTagRangeLimits || (ext[j + 1] & 0xFEu) != 0 || ext[j + 2] != 9)
            continue;
        const uint32_t dmin = ext[j + 9];
        const uint32_t dmax = (ext[j + 1] & 0x07u)
                                  ? (uint32_t(ext[j + 10]) + ((uint32_t(ext[j + 11]) & 0x03u) << 8))
                                  : uint32_t(ext[j + 10]);
        const VrrRange r{dmin, dmax};
        if (r.valid()) return r;
    }
    return {};
}

// Kernel VRR selection precedence: Vendor VSDB > Base 0xFD > DisplayID 0x25 > HDMI 2.1.
VrrRange selectVrrRange(const VrrRange& vendor, const VrrRange& base, const VrrRange& dispId,
                        const VrrRange& hdmi) {
    if (vendor.valid()) return vendor;
    if (base.valid()) return base;
    if (dispId.valid()) return dispId;
    if (hdmi.hasMin()) return {hdmi.minHz, hdmi.maxHz > 0 ? hdmi.maxHz : base.maxHz};
    return {};
}

uint32_t applyEdidMinHzQuirks(const uint8_t* base, uint32_t minHz) {
    static constexpr EdidMinQuirk kQuirks[] = {
        {packEdidMfg('A', 'C', 'R'), 0x08AFu, 55},
        {packEdidMfg('L', 'E', 'N'), 0x66F1u, 60},
    };
    const uint16_t mfgId = readBe16(base + 8);
    const uint16_t prodCode = readLe16(base + 10);
    for (const EdidMinQuirk& q : kQuirks) {
        if (mfgId == q.mfgId && prodCode == q.prodCode) return q.minHz;
    }
    return minHz;
}

// ----------------------------------------------------------------- DRM helpers

class ScopedFd {
public:
    explicit ScopedFd(int fd) : fd_(fd) {}
    ~ScopedFd() {
        if (fd_ >= 0) close(fd_);
    }
    ScopedFd(const ScopedFd&) = delete;
    ScopedFd& operator=(const ScopedFd&) = delete;

    bool valid() const { return fd_ >= 0; }
    int get() const { return fd_; }

private:
    int fd_ = -1;
};

ScopedFd openDrmCard(int cardIndex) {
    char path[32];
    snprintf(path, sizeof(path), "/dev/dri/card%d", cardIndex);
    return ScopedFd(open(path, O_RDONLY | O_CLOEXEC));
}

struct DrmPropList {
    std::vector<uint32_t> ids;
    std::vector<uint64_t> values;
};

bool fetchObjectProps(int fd, uint32_t objId, uint32_t objType, DrmPropList* out) {
    drm_mode_obj_get_properties req{};
    req.obj_id = objId;
    req.obj_type = objType;
    if (!drmIoctl(fd, DRM_IOCTL_MODE_OBJ_GETPROPERTIES, &req) || req.count_props == 0) return false;

    out->ids.resize(req.count_props);
    out->values.resize(req.count_props);
    req.props_ptr = reinterpret_cast<uint64_t>(out->ids.data());
    req.prop_values_ptr = reinterpret_cast<uint64_t>(out->values.data());
    return drmIoctl(fd, DRM_IOCTL_MODE_OBJ_GETPROPERTIES, &req);
}

struct ObjectPropMap {
    uint64_t vrrCapable = 0;
    bool hasVrrCapable = false;
    uint64_t vrrEnabled = 0;
    uint32_t vrrEnabledPropId = 0;
    bool hasVrrEnabled = false;
    uint64_t edidBlobId = 0;
    bool hasEdidBlob = false;
};

ObjectPropMap readObjectProps(int fd, uint32_t objId, uint32_t objType) {
    ObjectPropMap out{};
    DrmPropList list;
    if (!fetchObjectProps(fd, objId, objType, &list)) return out;

    for (size_t i = 0; i < list.ids.size(); ++i) {
        drm_mode_get_property gp{};
        gp.prop_id = list.ids[i];
        if (!drmIoctl(fd, DRM_IOCTL_MODE_GETPROPERTY, &gp)) continue;
        if (std::strcmp(gp.name, "vrr_capable") == 0) {
            out.vrrCapable = list.values[i];
            out.hasVrrCapable = true;
        } else if (std::strcmp(gp.name, "VRR_ENABLED") == 0) {
            out.vrrEnabled = list.values[i];
            out.vrrEnabledPropId = list.ids[i];
            out.hasVrrEnabled = true;
        } else if (std::strcmp(gp.name, "EDID") == 0) {
            out.edidBlobId = list.values[i];
            out.hasEdidBlob = true;
        }
    }
    return out;
}

bool readBlob(int fd, uint32_t blobId, std::vector<uint8_t>* out) {
    out->clear();
    if (blobId == 0) return false;
    drm_mode_get_blob blob{};
    blob.blob_id = blobId;
    if (!drmIoctl(fd, DRM_IOCTL_MODE_GETPROPBLOB, &blob) || blob.length == 0 ||
        blob.length > kMaxDrmBlobBytes)
        return false;
    out->resize(blob.length);
    blob.data = reinterpret_cast<uint64_t>(out->data());
    if (!drmIoctl(fd, DRM_IOCTL_MODE_GETPROPBLOB, &blob)) {
        out->clear();
        return false;
    }
    return true;
}

bool fetchConnectorIds(int fd, std::vector<uint32_t>* outConns) {
    drm_mode_card_res res{};
    if (!drmIoctl(fd, DRM_IOCTL_MODE_GETRESOURCES, &res) || res.count_connectors == 0) return false;

    std::vector<uint32_t> fbs(res.count_fbs);
    std::vector<uint32_t> crtcs(res.count_crtcs);
    std::vector<uint32_t> encs(res.count_encoders);
    outConns->resize(res.count_connectors);
    res.fb_id_ptr = reinterpret_cast<uint64_t>(fbs.data());
    res.crtc_id_ptr = reinterpret_cast<uint64_t>(crtcs.data());
    res.connector_id_ptr = reinterpret_cast<uint64_t>(outConns->data());
    res.encoder_id_ptr = reinterpret_cast<uint64_t>(encs.data());
    return drmIoctl(fd, DRM_IOCTL_MODE_GETRESOURCES, &res);
}

void applyModeTiming(const drm_mode_modeinfo& mode, DisplayVrrInfo* info) {
    if (mode.clock == 0 || mode.htotal == 0 || mode.vtotal == 0) return;
    const double clockHz = double(mode.clock) * 1000.0;
    const double lineNs = (double(mode.htotal) * 1e9) / clockHz;
    const double frameNs = lineNs * double(mode.vtotal);
    if (lineNs > 0.0) info->lineTimeNs = static_cast<uint64_t>(lineNs + 0.5);
    if (frameNs > 0.0) info->nominalRefreshNs = static_cast<uint64_t>(frameNs + 0.5);
}

bool probeConnector(int fd, int cardIndex, uint32_t connId, DisplayVrrInfo* out) {
    drm_mode_get_connector conn{};
    conn.connector_id = connId;
    // DRM_MODE_CONNECTED == 1; skip disconnected/inactive connectors.
    if (!drmIoctl(fd, DRM_IOCTL_MODE_GETCONNECTOR, &conn) || conn.connection != 1 ||
        conn.encoder_id == 0)
        return false;

    drm_mode_get_encoder enc{};
    enc.encoder_id = conn.encoder_id;
    if (!drmIoctl(fd, DRM_IOCTL_MODE_GETENCODER, &enc) || enc.crtc_id == 0) return false;

    drm_mode_crtc crtc{};
    crtc.crtc_id = enc.crtc_id;
    if (!drmIoctl(fd, DRM_IOCTL_MODE_GETCRTC, &crtc) || !crtc.mode_valid) return false;

    const ObjectPropMap connProps = readObjectProps(fd, connId, DRM_MODE_OBJECT_CONNECTOR);
    const ObjectPropMap crtcProps = readObjectProps(fd, enc.crtc_id, DRM_MODE_OBJECT_CRTC);

    DisplayVrrInfo info{};
    info.fromDrm = true;
    info.drmCardIndex = cardIndex;
    info.drmCrtcId = enc.crtc_id;
    info.drmVrrPropId = crtcProps.vrrEnabledPropId;
    info.vrrCapable = connProps.hasVrrCapable && connProps.vrrCapable != 0;
    info.vrrEnabled = crtcProps.hasVrrEnabled && crtcProps.vrrEnabled != 0;
    applyModeTiming(crtc.mode, &info);

    if (connProps.hasEdidBlob && connProps.edidBlobId != 0) {
        std::vector<uint8_t> edid;
        if (readBlob(fd, static_cast<uint32_t>(connProps.edidBlobId), &edid))
            parseEdidVrrRange(edid.data(), edid.size(), &info.minVrrHz, &info.maxVrrHz);
    }

    // Clamp maxVrrHz to the active mode's nominal field rate (matches kernel VRR params).
    if (info.nominalRefreshNs > 0) {
        const double modeHz = 1e9 / double(info.nominalRefreshNs);
        if (info.maxVrrHz <= 0.0 || info.maxVrrHz > modeHz) info.maxVrrHz = modeHz;
    }

    *out = info;
    return true;
}

uint64_t resolveMinFrameNs(const DisplayVrrInfo& info, uint64_t refreshDurationNs) {
    if (refreshDurationNs > 0) return refreshDurationNs;
    if (info.nominalRefreshNs > 0) return info.nominalRefreshNs;
    if (info.maxVrrHz > 0.0) return static_cast<uint64_t>(1e9 / info.maxVrrHz);
    return 0;
}

struct CandidateOutput {
    DisplayVrrInfo info;
    double score = 1e18;
};

double scoreCandidate(const DisplayVrrInfo& info, uint64_t hintRefreshNs) {
    double score = 0.0;
    if (!info.vrrEnabled) score += 1e6;
    if (!info.vrrCapable) score += 1e7;
    if (hintRefreshNs > 0) {
        const uint64_t candNs = resolveMinFrameNs(info, 0);
        score += (candNs > 0) ? std::abs(double(candNs) - double(hintRefreshNs)) : 5e5;
    }
    return score;
}

void probeDrmCard(int cardIndex, uint64_t hintRefreshNs, std::vector<CandidateOutput>* out) {
    const ScopedFd fd = openDrmCard(cardIndex);
    if (!fd.valid()) return;

    std::vector<uint32_t> conns;
    if (!fetchConnectorIds(fd.get(), &conns)) return;

    for (uint32_t connId : conns) {
        DisplayVrrInfo info{};
        if (probeConnector(fd.get(), cardIndex, connId, &info))
            out->push_back(CandidateOutput{info, scoreCandidate(info, hintRefreshNs)});
    }
}

} // namespace

// ------------------------------------------------------------------ public API

bool parseEdidVrrRange(const uint8_t* data, size_t len, double* outMinHz, double* outMaxHz) {
    if (!outMinHz || !outMaxHz || !hasValidEdidHeader(data, len)) return false;

    const size_t totalBlocks = std::min(len / kEdidBlockSize, 1 + size_t(data[126]));
    const VrrRange base = parseBaseRangeLimits(data);
    VrrRange vendor{};
    VrrRange hdmi{};
    VrrRange dispId{};

    for (size_t b = 1; b < totalBlocks; ++b) {
        const uint8_t* ext = data + b * kEdidBlockSize;
        if (ext[0] == kEdidExtTagCta)
            parseCta861Block(ext, &vendor, &hdmi);
        else if (ext[0] == kEdidExtTagDisplayId && !dispId.valid())
            dispId = parseDisplayIdRange(ext);
    }

    VrrRange chosen = selectVrrRange(vendor, base, dispId, hdmi);
    if (!chosen.hasMin()) return false;

    chosen.minHz = applyEdidMinHzQuirks(data, chosen.minHz);
    if (chosen.maxHz > 0 && double(chosen.maxHz) <= double(chosen.minHz) + kMinVrrSpanHz)
        return false;

    *outMinHz = double(chosen.minHz);
    *outMaxHz = double(chosen.maxHz);
    return true;
}

void computeVrrBtrBounds(DisplayVrrInfo* info, uint64_t refreshDurationNs) {
    if (!info) return;
    info->btrEnabled = false;
    info->btrMarginNs = 0;
    info->btrEnterNs = 0;
    info->btrExitNs = 0;

    if (info->minVrrHz <= 0.0) return;

    const uint64_t tMinNs = resolveMinFrameNs(*info, refreshDurationNs);
    if (tMinNs == 0) return;

    const double effectiveMaxHz = 1e9 / double(tMinNs);
    if (info->maxVrrHz <= 0.0 || info->maxVrrHz > effectiveMaxHz) info->maxVrrHz = effectiveMaxHz;
    if (info->maxVrrHz <= info->minVrrHz + kMinVrrSpanHz) return;

    const uint64_t tMaxNs = static_cast<uint64_t>(1e9 / info->minVrrHz);
    // Kernel BTR eligibility check: max_refresh >= 2 * min_refresh.
    if (info->maxVrrHz + 0.05 >= 2.0 * info->minVrrHz && tMaxNs > 2 * tMinNs) {
        const uint64_t marginNs = std::min(tMaxNs - 2 * tMinNs, kBtrMaxMarginNs);
        const uint64_t halfMarginCeil = (marginNs + 1) / 2;
        const uint64_t halfMarginFloor = marginNs / 2;
        info->btrEnabled = true;
        info->btrMarginNs = marginNs;
        info->btrEnterNs = std::max(tMinNs, subSat(tMaxNs, halfMarginCeil));
        info->btrExitNs = std::max(tMinNs, subSat(tMaxNs, marginNs + halfMarginFloor));
    }
}

DisplayVrrInfo probeDisplayVrrInfo(uint64_t hintRefreshDurationNs, double minVrrOverrideHz) {
    std::vector<CandidateOutput> candidates;
    for (int card = 0; card < kMaxDrmCards; ++card)
        probeDrmCard(card, hintRefreshDurationNs, &candidates);

    DisplayVrrInfo best{};
    if (!candidates.empty()) {
        auto it = std::min_element(
            candidates.begin(), candidates.end(),
            [](const CandidateOutput& a, const CandidateOutput& b) { return a.score < b.score; });
        best = it->info;
    }

    if (minVrrOverrideHz > 0.0) {
        best.minVrrHz = minVrrOverrideHz;
        best.vrrCapable = true;
    }
    computeVrrBtrBounds(&best, hintRefreshDurationNs);
    return best;
}

bool pollDrmVrrEnabled(const DisplayVrrInfo& info, bool* outEnabled) {
    if (!outEnabled || !info.fromDrm || info.drmCardIndex < 0 || info.drmCrtcId == 0 ||
        info.drmVrrPropId == 0)
        return false;

    const ScopedFd fd = openDrmCard(info.drmCardIndex);
    if (!fd.valid()) return false;

    DrmPropList props;
    if (!fetchObjectProps(fd.get(), info.drmCrtcId, DRM_MODE_OBJECT_CRTC, &props)) return false;

    for (size_t i = 0; i < props.ids.size(); ++i) {
        if (props.ids[i] == info.drmVrrPropId) {
            *outEnabled = (props.values[i] != 0);
            return true;
        }
    }
    return false;
}

} // namespace vktuning
