// sd_util.h -- logging, env/OS helpers, hashing, Vulkan helpers, spinlock, and containers.
#pragma once

// XXH3 is compiled in rather than linked: the record hash runs once per bind
// and has to inline.
#define XXH_INLINE_ALL
#include <xxhash.h>

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <new>
#include <thread>
#include <type_traits>
#include <vector>
#include <vulkan/vulkan.h>

#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
#include <immintrin.h>
#endif

namespace sdelay {

struct Config;

// ------------------------------------------------------------------ logging/os

// Gated by SPARSE_DELAY_LOG; only create and destroy paths log.
void logMsg(const Config& cfg, const char* fmt, ...);
long currentPid();

// Environment variable parsing helpers.
bool envFlag(const char* name, bool def);
uint64_t envU64(const char* name, uint64_t def);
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

template <typename T> inline T subSat(T a, T b) {
    return a >= b ? (a - b) : T{0};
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

template <typename Fn> inline Fn pickCoreOrExt(Fn coreFn, Fn extFn, bool preferExt) {
    return preferExt ? (extFn ? extFn : coreFn) : (coreFn ? coreFn : extFn);
}

// ----------------------------------------------------------------- concurrency

inline void cpuPause() {
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
    _mm_pause();
#elif defined(__x86_64__) || defined(__i386__)
    __builtin_ia32_pause();
#elif defined(__aarch64__) || defined(__arm__)
    asm volatile("yield" ::: "memory");
#endif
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

} // namespace sdelay
