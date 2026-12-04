// vkt_util.cpp -- logging, OS/clock/ioctl/environment helpers, and small Vulkan helpers.
#include "vkt_util.h"

#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <sys/ioctl.h>
#include <unistd.h>

#include "vkt_config.h"
#include "vkt_constants.h"

namespace vktuning {

void logMsg(const Config& cfg, const char* fmt, ...) {
    if (!cfg.log) return;
    char buf[2304];
    int pos = snprintf(buf, sizeof(buf), "[vkLayer_tuning] ");
    if (pos < 0) return;
    if (size_t(pos) < sizeof(buf)) {
        va_list ap;
        va_start(ap, fmt);
        int wrote = vsnprintf(buf + pos, sizeof(buf) - size_t(pos), fmt, ap);
        va_end(ap);
        if (wrote > 0) pos += wrote;
    }
    if (size_t(pos) >= sizeof(buf) - 1) pos = int(sizeof(buf) - 2);
    buf[pos++] = '\n';
    buf[pos] = '\0';
    fputs(buf, stderr);
}

long currentPid() {
    return static_cast<long>(getpid());
}

uint64_t monoNowNs() {
    struct timespec ts{};
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return uint64_t(ts.tv_sec) * kSec + uint64_t(ts.tv_nsec);
}

bool drmIoctl(int fd, unsigned long req, void* arg) {
    int rc = 0;
    do {
        rc = ioctl(fd, req, arg);
    } while (rc == -1 && (errno == EINTR || errno == EAGAIN));
    return rc == 0;
}

bool envFlag(const char* name, bool def) {
    const char* v = getenv(name);
    if (!v || !*v) return def;
    if (!strcmp(v, "0") || !strcmp(v, "false") || !strcmp(v, "off")) return false;
    return true;
}

uint64_t envU64(const char* name, uint64_t def) {
    const char* v = getenv(name);
    if (!v || !*v) return def;
    while (*v && std::isspace(static_cast<unsigned char>(*v)))
        ++v;
    if (*v == '-' || *v == '\0') return def;
    errno = 0;
    char* end = nullptr;
    unsigned long long r = strtoull(v, &end, 0);
    if (end == v || errno == ERANGE) return def;
    return uint64_t(r);
}

double envDouble(const char* name, double def) {
    const char* v = getenv(name);
    if (!v || !*v) return def;
    while (*v && std::isspace(static_cast<unsigned char>(*v)))
        ++v;
    if (*v == '\0') return def;
    errno = 0;
    char* end = nullptr;
    double r = strtod(v, &end);
    if (end == v || errno == ERANGE || std::isnan(r)) return def;
    return r;
}

const char* envStr(const char* name, const char* def) {
    const char* v = getenv(name);
    return (v && *v) ? v : def;
}

bool copyAlloc(const VkAllocationCallbacks* src, VkAllocationCallbacks* dst) {
    if (!src) return false;
    *dst = *src;
    return true;
}

} // namespace vktuning
