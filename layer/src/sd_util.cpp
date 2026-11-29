// sd_util.cpp -- logging, OS/environment helpers, and small Vulkan helpers.
#include "sd_util.h"

#include <cctype>
#include <cerrno>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#ifdef _WIN32
#include <process.h>
#else
#include <unistd.h>
#endif

#include "sd_config.h"

namespace sdelay {

void logMsg(const Config& cfg, const char* fmt, ...) {
    if (!cfg.log) return;
    char buf[1536];
    int pos = snprintf(buf, sizeof(buf), "[sparse-delay] ");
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
#ifdef _WIN32
    return static_cast<long>(_getpid());
#else
    return static_cast<long>(getpid());
#endif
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

const char* envStr(const char* name, const char* def) {
    const char* v = getenv(name);
    return (v && *v) ? v : def;
}

bool copyAlloc(const VkAllocationCallbacks* src, VkAllocationCallbacks* dst) {
    if (!src) return false;
    *dst = *src;
    return true;
}

} // namespace sdelay
