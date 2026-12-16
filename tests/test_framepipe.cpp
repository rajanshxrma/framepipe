#include "framepipe/pipeline.hpp"
#include "framepipe/spsc_ring.hpp"

#include <cassert>
#include <cmath>
#include <cstring>
#include <iostream>
#include <thread>
#include <vector>

namespace {

void test_lock_free_spsc_ring_50k_frames() {
    static_assert(framepipe::LockFreeSpscRing<int>::is_atomic_lock_free(),
                  "std::atomic<size_t> must be lock-free");

    framepipe::LockFreeSpscRing<std::uint64_t> ring(64);
    constexpr std::uint64_t kTotalItems = 50000;

    std::thread producer([&]() {
        for (std::uint64_t i = 0; i < kTotalItems; ++i) {
            while (!ring.try_push(i)) {
                std::this_thread::yield();
            }
        }
    });

    std::uint64_t expected = 0;
    std::thread consumer([&]() {
        while (expected < kTotalItems) {
            if (auto item = ring.try_pop()) {
                assert(*item == expected && "SPSC ring order violation");
                ++expected;
            } else {
                std::this_thread::yield();
            }
        }
    });

    producer.join();
    consumer.join();
    assert(expected == kTotalItems);
}

void test_cpu_neon_vs_single_thread_and_metal_parity() {
    const int width = 320;
    const int height = 180;
    const int batch = 4;
    const std::size_t pixels = static_cast<std::size_t>(width) * height;
    const std::size_t nv12_bytes = static_cast<std::size_t>(batch) * (pixels + pixels / 2);
    const std::size_t out_elems = static_cast<std::size_t>(batch) * 3 * pixels;

    auto* nv12 = static_cast<std::uint8_t*>(framepipe::alloc_page_aligned(nv12_bytes));
    auto* cpu_1t = static_cast<float*>(framepipe::alloc_page_aligned(out_elems * sizeof(float)));
    auto* cpu_4t = static_cast<float*>(framepipe::alloc_page_aligned(out_elems * sizeof(float)));
    auto* metal_f32 = static_cast<float*>(framepipe::alloc_page_aligned(out_elems * sizeof(float)));
    auto* metal_f16 = static_cast<std::uint16_t*>(framepipe::alloc_page_aligned(out_elems * sizeof(std::uint16_t)));

    for (std::size_t i = 0; i < nv12_bytes; ++i) {
        nv12[i] = static_cast<std::uint8_t>((i * 37 + 19) & 0xFF);
    }

    framepipe::NormalizeParams norm{};
    framepipe::nv12_batch_to_nchw_fused_cpu(nv12, cpu_1t, batch, width, height, norm, 1);
    framepipe::nv12_batch_to_nchw_fused_cpu(nv12, cpu_4t, batch, width, height, norm, 4);

    for (std::size_t i = 0; i < out_elems; ++i) {
        assert(std::fabs(cpu_1t[i] - cpu_4t[i]) < 1e-6f);
    }

    framepipe::MetalVideoPipeline metal;
    if (metal.is_available()) {
        const bool ok32 = metal.process_nv12_to_nchw_fp32(
            nv12, nv12_bytes, metal_f32, out_elems * sizeof(float), batch, width, height, norm);
        assert(ok32);
        for (std::size_t i = 0; i < out_elems; ++i) {
            assert(std::fabs(metal_f32[i] - cpu_1t[i]) < 1e-4f);
        }

        const bool ok16 = metal.process_nv12_to_nchw_fp16(
            nv12, nv12_bytes, metal_f16, out_elems * sizeof(std::uint16_t), batch, width, height, norm);
        assert(ok16);
#if defined(__ARM_NEON) || defined(__FLT16_MAX__)
        for (std::size_t i = 0; i < out_elems; i += 7) {
            _Float16 h;
            std::memcpy(&h, &metal_f16[i], sizeof(h));
            assert(std::fabs(static_cast<float>(h) - cpu_1t[i]) < 3e-3f);
        }
#endif
    }

    framepipe::free_page_aligned(nv12);
    framepipe::free_page_aligned(cpu_1t);
    framepipe::free_page_aligned(cpu_4t);
    framepipe::free_page_aligned(metal_f32);
    framepipe::free_page_aligned(metal_f16);
}

}  // namespace

int main() {
    test_lock_free_spsc_ring_50k_frames();
    test_cpu_neon_vs_single_thread_and_metal_parity();
    std::cout << "All framepipe C++20 / NEON / Metal tests passed.\n";
    return 0;
}
