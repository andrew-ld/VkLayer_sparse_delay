// vkt_util.h -- logging, OS/clock/file/env helpers, math, hashing, Vulkan helpers, and containers.
#pragma once

// XXH3 is compiled in rather than linked: the record hash runs once per bind
// and has to inline.
#define XXH_INLINE_ALL
#include <xxhash.h>

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <new>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>
#include <vulkan/vk_layer.h>
#include <vulkan/vulkan.h>

namespace vktuning {

struct Config;

// ------------------------------------------------------------------ logging/os

// Gated by VK_TUNING_LOG; only create and destroy paths log.
void logMsg(const Config& cfg, const char* fmt, ...);
long currentPid();

// Monotonic host clock in nanoseconds (CLOCK_MONOTONIC).
uint64_t monoNowNs();

// Retrying kernel ioctl wrapper (retries on EINTR / EAGAIN).
bool drmIoctl(int fd, unsigned long req, void* arg);

// Environment variable parsing helpers.
bool envFlag(const char* name, bool def);
uint64_t envU64(const char* name, uint64_t def);
double envDouble(const char* name, double def);
const char* envStr(const char* name, const char* def);

inline VkDeviceSize mbToBytes(uint64_t mb) {
    constexpr uint64_t kMaxMb = UINT64_MAX >> 20;
    if (mb > kMaxMb) mb = kMaxMb;
    return VkDeviceSize(mb) << 20;
}

// Low-watermark drain target when a budget is exceeded (12.5% band, capped at
// 256 MB) so pressure drains a contiguous batch instead of drip-evicting.
inline VkDeviceSize pressureDrainTarget(VkDeviceSize budget) {
    constexpr VkDeviceSize kMaxHysteresis = 256ull << 20;
    VkDeviceSize band = budget / 8;
    if (band > kMaxHysteresis) band = kMaxHysteresis;
    return budget - band;
}

// Minimum safe bytes worth draining in one batch while under soft pressure
// (between budget and budget + hysteresis band).
inline VkDeviceSize pressureMinBatch(VkDeviceSize budget) {
    constexpr VkDeviceSize kMaxMinBatch = 32ull << 20;
    VkDeviceSize batch = budget / 32;
    if (batch > kMaxMinBatch) batch = kMaxMinBatch;
    return batch;
}

// Hard pressure ceiling above which safe entries drain regardless of minBatch.
inline VkDeviceSize pressureHardCeiling(VkDeviceSize budget) {
    const VkDeviceSize band = budget - pressureDrainTarget(budget);
    return (UINT64_MAX - budget >= band) ? (budget + band) : UINT64_MAX;
}

// --------------------------------------------------------------- hash and math

// XXH3 over n bytes; h seeds it, so calls chain into one key.
inline uint64_t hashBytes(uint64_t h, const void* p, size_t n) {
    return uint64_t(XXH3_64bits_withSeed(p, n, XXH64_hash_t(h)));
}

// SplitMix64 avalanche for 64-bit integers and handle keys.
inline uint64_t mix64(uint64_t x) {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ull;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebull;
    return x ^ (x >> 31);
}

inline uint16_t readBe16(const uint8_t* p) {
    return static_cast<uint16_t>((uint16_t(p[0]) << 8) | uint16_t(p[1]));
}

inline uint16_t readLe16(const uint8_t* p) {
    return static_cast<uint16_t>(uint16_t(p[0]) | (uint16_t(p[1]) << 8));
}

inline uint32_t readLe24(const uint8_t* p) {
    return uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16);
}

inline uint32_t priorityToBits(float priority) {
    const float canonical = (priority == 0.0f) ? 0.0f : priority;
    uint32_t bits = 0;
    std::memcpy(&bits, &canonical, sizeof(bits));
    return bits;
}

template <typename T> inline T subSat(T a, T b) {
    return a >= b ? (a - b) : T{0};
}

template <typename T> inline T absDiff(T a, T b) {
    return a >= b ? (a - b) : (b - a);
}

inline uint64_t divCeilU64(uint64_t a, uint64_t b) {
    return b ? (a / b + (a % b != 0 ? 1ull : 0ull)) : 0;
}

template <typename T> inline T emaUpdate(T prev, T sample, uint32_t shift) {
    const T weight = T(1) << shift;
    return (prev * (weight - 1) + sample) / weight;
}

template <typename T>
inline void emaInitOrUpdate(T& ema, bool& initialized, T sample, uint32_t shift) {
    if (!initialized) {
        ema = sample;
        initialized = true;
    } else {
        ema = emaUpdate(ema, sample, shift);
    }
}

inline uint64_t decayToward(uint64_t cur, uint64_t target, uint32_t shift) {
    if (cur <= target) return target;
    const uint64_t diff = cur - target;
    return cur - std::max<uint64_t>(diff >> shift, 1);
}

template <typename T> inline T loadRelaxed(const std::atomic<T>& v) {
    return v.load(std::memory_order_relaxed);
}

template <typename T> inline void updateAtomicMax(std::atomic<T>& target, T value) {
    if (value > target.load(std::memory_order_relaxed))
        target.store(value, std::memory_order_relaxed);
}

inline unsigned long long asUll(uint64_t v) {
    return static_cast<unsigned long long>(v);
}

template <typename T> inline T median3(T a, T b, T c) {
    if (a > b) std::swap(a, b);
    if (b > c) std::swap(b, c);
    if (a > b) std::swap(a, b);
    return b;
}

template <size_t kCap>
inline uint64_t percentileOf(const uint64_t* samples, uint32_t count, uint32_t pct) {
    if (!samples || count == 0) return 0;
    const uint32_t n = std::min<uint32_t>(count, static_cast<uint32_t>(kCap));
    uint64_t sorted[kCap];
    std::copy(samples, samples + n, sorted);
    std::sort(sorted, sorted + n);
    const uint32_t idx = std::min<uint32_t>((n * pct) / 100, n - 1);
    return sorted[idx];
}

// In-place order-preserving compaction of a std::vector.
template <typename T, typename Pred> inline void compactVector(std::vector<T>& v, Pred&& keep) {
    size_t kept = 0;
    for (size_t i = 0; i < v.size(); ++i) {
        if (!keep(v[i])) continue;
        if (kept != i) v[kept] = std::move(v[i]);
        ++kept;
    }
    v.resize(kept);
}

// In-place adjacent merge over v[start..end), returning the number of merged items.
template <typename T, typename MergeFn>
inline uint64_t compactAdjacent(std::vector<T>& v, size_t start, MergeFn&& tryMerge) {
    const size_t before = v.size();
    if (before <= start + 1) return 0;
    size_t out = start;
    for (size_t i = start; i < v.size(); ++i) {
        if (out > start && tryMerge(v[out - 1], v[i])) continue;
        if (out != i) v[out] = std::move(v[i]);
        ++out;
    }
    v.resize(out);
    return uint64_t(before - out);
}

// -------------------------------------------------------------- vulkan helpers

template <typename T> inline uint64_t keyOf(T handle) {
    if constexpr (std::is_pointer<T>::value)
        return static_cast<uint64_t>(reinterpret_cast<uintptr_t>(handle));
    else
        return static_cast<uint64_t>(handle);
}

// Copies the callbacks; false when the application passed none.
bool copyAlloc(const VkAllocationCallbacks* src, VkAllocationCallbacks* dst);

template <typename T = VkBaseInStructure>
inline const T* findPNext(const void* pNext, VkStructureType sType) {
    for (const auto* p = static_cast<const VkBaseInStructure*>(pNext); p; p = p->pNext) {
        if (p->sType == sType) return reinterpret_cast<const T*>(p);
    }
    return nullptr;
}

template <typename ChainT, VkStructureType kSType>
inline ChainT* findLayerLinkInfo(const void* pNext) {
    auto* chain = const_cast<ChainT*>(reinterpret_cast<const ChainT*>(pNext));
    while (chain && !(chain->sType == kSType && chain->function == VK_LAYER_LINK_INFO))
        chain = const_cast<ChainT*>(reinterpret_cast<const ChainT*>(chain->pNext));
    return chain;
}

template <typename T, typename CallFn> inline bool vkEnumerate(CallFn&& call, std::vector<T>* out) {
    out->clear();
    uint32_t count = 0;
    if (call(&count, nullptr) != VK_SUCCESS || count == 0) return false;
    out->resize(count);
    if (call(&count, out->data()) != VK_SUCCESS) {
        out->clear();
        return false;
    }
    out->resize(count);
    return !out->empty();
}

template <typename T>
inline void loadDeviceFn(PFN_vkGetDeviceProcAddr gdpa, VkDevice device, const char* name, T& out) {
    out = reinterpret_cast<T>(gdpa(device, name));
}

template <typename T>
inline void loadInstanceFn(PFN_vkGetInstanceProcAddr gipa, VkInstance instance, const char* name,
                           T& out) {
    out = reinterpret_cast<T>(gipa(instance, name));
}

template <typename Fn> inline Fn pickCoreOrExt(Fn coreFn, Fn extFn, bool preferExt) {
    return preferExt ? (extFn ? extFn : coreFn) : (coreFn ? coreFn : extFn);
}

inline bool hasExtName(const char* const* exts, uint32_t count, const char* target) {
    if (!exts || !target) return false;
    for (uint32_t i = 0; i < count; ++i) {
        if (exts[i] && std::strcmp(exts[i], target) == 0) return true;
    }
    return false;
}

inline bool hasExtProp(const std::vector<VkExtensionProperties>& props, const char* target) {
    return std::any_of(props.begin(), props.end(), [target](const VkExtensionProperties& p) {
        return std::strcmp(p.extensionName, target) == 0;
    });
}

// Deep-copies a vector of pNext nodes into owned byte buffers and links them onto tail.
// Returns the new chain head, or tail when nodes is empty.
template <typename SizeFn>
inline const void* copyPNextChain(const std::vector<const VkBaseInStructure*>& nodes,
                                  const void* tail, SizeFn&& sizeFn,
                                  std::vector<std::vector<uint8_t>>* storage) {
    storage->clear();
    if (nodes.empty()) return tail;
    storage->reserve(nodes.size());
    for (const VkBaseInStructure* node : nodes) {
        const size_t sz = sizeFn(node->sType);
        storage->emplace_back(sz);
        std::memcpy(storage->back().data(), node, sz);
    }
    for (size_t i = 0; i < storage->size(); ++i) {
        auto* cur = reinterpret_cast<VkBaseOutStructure*>((*storage)[i].data());
        cur->pNext = (i + 1 < storage->size())
                         ? reinterpret_cast<VkBaseOutStructure*>((*storage)[i + 1].data())
                         : const_cast<VkBaseOutStructure*>(
                               reinterpret_cast<const VkBaseOutStructure*>(tail));
    }
    return storage->front().data();
}

// ----------------------------------------------------------------- concurrency

inline void cpuPause() {
    __builtin_ia32_pause();
}

// Test-and-test-and-set spinlock with pause backoff for short critical sections.
class SpinLock {
public:
    void lock() {
        if (!locked_.exchange(1, std::memory_order_acquire)) return;
        uint32_t spins = 0;
        for (;;) {
            while (locked_.load(std::memory_order_relaxed)) {
                cpuPause();
                if (++spins >= 64) {
                    std::this_thread::yield();
                    spins = 0;
                }
            }
            if (!locked_.exchange(1, std::memory_order_acquire)) return;
        }
    }
    void unlock() { locked_.store(0, std::memory_order_release); }

private:
    std::atomic<uint8_t> locked_{0};
};

// ------------------------------------------------------------------ containers

// Fixed-capacity rolling ring buffer for sliding windows and telemetry samples.
template <typename T, uint32_t kCap> class RollingRing {
public:
    void clear(const T& fillVal = T{}) {
        std::fill(std::begin(buf_), std::end(buf_), fillVal);
        pos_ = 0;
        count_ = 0;
    }

    void push(const T& v) {
        buf_[pos_] = v;
        pos_ = (pos_ + 1) % kCap;
        if (count_ < kCap) count_++;
    }

    uint32_t count() const { return count_; }
    bool empty() const { return count_ == 0; }
    const T* data() const { return buf_; }
    const T& operator[](uint32_t i) const { return buf_[i]; }

    // 0 = most recently pushed element, 1 = previous, etc.
    const T& fromNewest(uint32_t back) const { return buf_[(pos_ + kCap - 1 - back) % kCap]; }

    uint64_t percentile(uint32_t pct) const { return percentileOf<kCap>(buf_, count_, pct); }

private:
    T buf_[kCap]{};
    uint32_t pos_ = 0;
    uint32_t count_ = 0;
};

// Reusable open-addressed uint64_t set (keeps storage warm across calls).
struct SmallIdSet {
    std::vector<uint64_t> slots;
    uint32_t count = 0;
    bool hasZero = false;

    void clear() {
        if (slots.size() > 1024 && size_t(count) * 8 < slots.size()) {
            slots.assign(64, 0);
        } else if (count != 0) {
            std::fill(slots.begin(), slots.end(), uint64_t{0});
        }
        count = 0;
        hasZero = false;
    }

    bool insert(uint64_t key) {
        if (key == 0) {
            if (hasZero) return false;
            hasZero = true;
            return true;
        }
        if (slots.empty() || (size_t(count) + 1) * 2 > slots.size()) grow();
        const size_t mask = slots.size() - 1;
        size_t i = size_t(mix64(key)) & mask;
        for (;;) {
            const uint64_t cur = slots[i];
            if (cur == 0) {
                slots[i] = key;
                count++;
                return true;
            }
            if (cur == key) return false;
            i = (i + 1) & mask;
        }
    }

private:
    void grow() {
        const size_t newCap = slots.empty() ? 32 : slots.size() * 2;
        std::vector<uint64_t> next(newCap, 0);
        const size_t mask = newCap - 1;
        for (uint64_t k : slots) {
            if (k == 0) continue;
            size_t i = size_t(mix64(k)) & mask;
            while (next[i] != 0)
                i = (i + 1) & mask;
            next[i] = k;
        }
        slots.swap(next);
    }
};

// Immortal append-only SoA chunk table for wait-free uint64_t handle lookups.
// Keys are published last (release/acquire); highWater bounds reader scans.
template <typename Val, uint32_t kSlots> class HandleRegistry {
public:
    HandleRegistry() = default;
    HandleRegistry(const HandleRegistry&) = delete;
    HandleRegistry& operator=(const HandleRegistry&) = delete;

    ~HandleRegistry() {
        for (Chunk* c = head_.load(std::memory_order_relaxed); c;) {
            Chunk* next = c->next.load(std::memory_order_relaxed);
            delete c;
            c = next;
        }
    }

    template <typename Fn> bool find(uint64_t key, Fn&& readVal) const {
        for (Chunk* c = head_.load(std::memory_order_acquire); c;
             c = c->next.load(std::memory_order_acquire)) {
            const uint32_t hw = c->highWater.load(std::memory_order_acquire);
            for (uint32_t i = 0; i < hw; ++i) {
                if (c->keys[i].load(std::memory_order_acquire) != key) continue;
                return readVal(c->vals[i]);
            }
        }
        return false;
    }

    template <typename ExistingFn, typename WriteFn>
    void insert(uint64_t key, ExistingFn&& onExisting, WriteFn&& writeVal) {
        std::lock_guard<std::mutex> lk(mtx_);
        Chunk* targetChunk = nullptr;
        uint32_t targetSlot = 0;
        for (Chunk* c = head_.load(std::memory_order_relaxed); c;
             c = c->next.load(std::memory_order_relaxed)) {
            const uint32_t hw = c->highWater.load(std::memory_order_relaxed);
            for (uint32_t i = 0; i < hw; ++i) {
                const uint64_t existing = c->keys[i].load(std::memory_order_relaxed);
                if (existing == key && onExisting(c->vals[i])) {
                    c->keys[i].store(key, std::memory_order_release);
                    return;
                }
                if (existing == 0 && !targetChunk) {
                    targetChunk = c;
                    targetSlot = i;
                }
            }
            if (!targetChunk && hw < kSlots) {
                targetChunk = c;
                targetSlot = hw;
            }
        }

        if (!targetChunk) {
            if (!addChunkLocked()) return;
            targetChunk = tail_;
            targetSlot = 0;
        }

        writeVal(targetChunk->vals[targetSlot]);
        targetChunk->keys[targetSlot].store(key, std::memory_order_release);
        const uint32_t hw = targetChunk->highWater.load(std::memory_order_relaxed);
        if (targetSlot >= hw)
            targetChunk->highWater.store(targetSlot + 1, std::memory_order_release);
    }

    template <typename ClearFn> void eraseKey(uint64_t key, ClearFn&& clearVal) {
        std::lock_guard<std::mutex> lk(mtx_);
        for (Chunk* c = head_.load(std::memory_order_relaxed); c;
             c = c->next.load(std::memory_order_relaxed)) {
            const uint32_t hw = c->highWater.load(std::memory_order_relaxed);
            for (uint32_t i = 0; i < hw; ++i) {
                if (c->keys[i].load(std::memory_order_relaxed) != key) continue;
                c->keys[i].store(0, std::memory_order_release);
                clearVal(c->vals[i]);
                return;
            }
        }
    }

    template <typename Pred, typename ClearFn> void eraseIf(Pred&& pred, ClearFn&& clearVal) {
        std::lock_guard<std::mutex> lk(mtx_);
        for (Chunk* c = head_.load(std::memory_order_relaxed); c;
             c = c->next.load(std::memory_order_relaxed)) {
            const uint32_t hw = c->highWater.load(std::memory_order_relaxed);
            for (uint32_t i = 0; i < hw; ++i) {
                const uint64_t k = c->keys[i].load(std::memory_order_relaxed);
                if (k == 0 || !pred(k, c->vals[i])) continue;
                c->keys[i].store(0, std::memory_order_release);
                clearVal(c->vals[i]);
            }
        }
    }

private:
    struct Chunk {
        std::atomic<Chunk*> next{nullptr};
        std::atomic<uint32_t> highWater{0};
        std::atomic<uint64_t> keys[kSlots]{};
        Val vals[kSlots]{};
    };

    bool addChunkLocked() {
        Chunk* chunk = new (std::nothrow) Chunk();
        if (!chunk) return false;
        if (tail_)
            tail_->next.store(chunk, std::memory_order_release);
        else
            head_.store(chunk, std::memory_order_release);
        tail_ = chunk;
        return true;
    }

    std::atomic<Chunk*> head_{nullptr};
    std::mutex mtx_;
    Chunk* tail_ = nullptr;
};

} // namespace vktuning
