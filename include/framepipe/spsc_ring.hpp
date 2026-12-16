#pragma once

#include <atomic>
#include <cstddef>
#include <optional>
#include <vector>

namespace framepipe {

// Apple Silicon M-series L2 coherency granulity is 128 bytes (vs 64 bytes on x86_64).
// Separating producer head and consumer tail onto distinct 128-byte lines eliminates false sharing.
inline constexpr std::size_t kAppleSiliconCacheLine = 128;

template <typename T>
class LockFreeSpscRing {
public:
    explicit LockFreeSpscRing(std::size_t capacity_pow2)
        : capacity_(round_up_pow2(capacity_pow2 < 2 ? 2 : capacity_pow2)),
          mask_(capacity_ - 1),
          slots_(capacity_) {}

    static constexpr bool is_atomic_lock_free() noexcept {
        return std::atomic<std::size_t>::is_always_lock_free;
    }

    bool try_push(const T& item) noexcept {
        const std::size_t head = head_.load(std::memory_order_relaxed);
        const std::size_t next = head + 1;
        if (next - tail_cache_ > capacity_) {
            tail_cache_ = tail_.load(std::memory_order_acquire);
            if (next - tail_cache_ > capacity_) {
                return false;
            }
        }
        slots_[head & mask_] = item;
        head_.store(next, std::memory_order_release);
        return true;
    }

    std::optional<T> try_pop() noexcept {
        const std::size_t tail = tail_.load(std::memory_order_relaxed);
        if (tail == head_cache_) {
            head_cache_ = head_.load(std::memory_order_acquire);
            if (tail == head_cache_) {
                return std::nullopt;
            }
        }
        T item = slots_[tail & mask_];
        tail_.store(tail + 1, std::memory_order_release);
        return item;
    }

    std::size_t capacity() const noexcept { return capacity_; }

private:
    static std::size_t round_up_pow2(std::size_t v) noexcept {
        std::size_t p = 1;
        while (p < v) p <<= 1;
        return p;
    }

    const std::size_t capacity_;
    const std::size_t mask_;
    std::vector<T> slots_;

    alignas(kAppleSiliconCacheLine) std::atomic<std::size_t> head_{0};
    std::size_t tail_cache_{0};

    alignas(kAppleSiliconCacheLine) std::atomic<std::size_t> tail_{0};
    std::size_t head_cache_{0};
};

}  // namespace framepipe
