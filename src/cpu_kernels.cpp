#include "framepipe/pipeline.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <thread>
#include <vector>

#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif

namespace framepipe {

namespace {

constexpr std::size_t kAppleVmPageSize = 16384;

inline void bt709_pixel(
    std::uint8_t y_val,
    std::uint8_t u_val,
    std::uint8_t v_val,
    const NormalizeParams& norm,
    float& r_norm,
    float& g_norm,
    float& b_norm) noexcept {
    const float y = static_cast<float>(y_val) * (1.0f / 255.0f);
    const float u = (static_cast<float>(u_val) - 128.0f) * (1.0f / 255.0f);
    const float v = (static_cast<float>(v_val) - 128.0f) * (1.0f / 255.0f);

    const float r = std::clamp(y + 1.5748f * v, 0.0f, 1.0f);
    const float g = std::clamp(y - 0.1873f * u - 0.4681f * v, 0.0f, 1.0f);
    const float b = std::clamp(y + 1.8556f * u, 0.0f, 1.0f);

    r_norm = (r - norm.mean[0]) * norm.inv_std[0];
    g_norm = (g - norm.mean[1]) * norm.inv_std[1];
    b_norm = (b - norm.mean[2]) * norm.inv_std[2];
}

}  // namespace

void* alloc_page_aligned(std::size_t byte_length) {
    const std::size_t rounded = ((byte_length + kAppleVmPageSize - 1) / kAppleVmPageSize) * kAppleVmPageSize;
    void* ptr = nullptr;
    if (posix_memalign(&ptr, kAppleVmPageSize, rounded == 0 ? kAppleVmPageSize : rounded) != 0) {
        return nullptr;
    }
    return ptr;
}

void free_page_aligned(void* ptr) {
    std::free(ptr);
}

void nv12_batch_to_nchw_unfused_cpu(
    const std::uint8_t* nv12_batch,
    float* out_nchw,
    int batch_size,
    int width,
    int height,
    const NormalizeParams& norm) {
    const std::size_t pixels = static_cast<std::size_t>(width) * static_cast<std::size_t>(height);
    const std::size_t frame_nv12_bytes = pixels + (pixels / 2);

    // Stage 1: NV12 -> interleaved uint8 RGB HWC buffer
    std::vector<std::uint8_t> rgb8(static_cast<std::size_t>(batch_size) * pixels * 3);
    for (int b = 0; b < batch_size; ++b) {
        const std::uint8_t* y_plane = nv12_batch + static_cast<std::size_t>(b) * frame_nv12_bytes;
        const std::uint8_t* uv_plane = y_plane + pixels;
        std::uint8_t* dst = rgb8.data() + static_cast<std::size_t>(b) * pixels * 3;

        for (int row = 0; row < height; ++row) {
            const std::uint8_t* y_row = y_plane + static_cast<std::size_t>(row) * width;
            const std::uint8_t* uv_row = uv_plane + static_cast<std::size_t>(row / 2) * width;
            for (int col = 0; col < width; ++col) {
                const float y = static_cast<float>(y_row[col]) * (1.0f / 255.0f);
                const float u = (static_cast<float>(uv_row[(col & ~1)]) - 128.0f) * (1.0f / 255.0f);
                const float v = (static_cast<float>(uv_row[(col & ~1) + 1]) - 128.0f) * (1.0f / 255.0f);

                const float rf = std::clamp(y + 1.5748f * v, 0.0f, 1.0f);
                const float gf = std::clamp(y - 0.1873f * u - 0.4681f * v, 0.0f, 1.0f);
                const float bf = std::clamp(y + 1.8556f * u, 0.0f, 1.0f);

                const std::size_t idx = (static_cast<std::size_t>(row) * width + col) * 3;
                dst[idx + 0] = static_cast<std::uint8_t>( std::lrint(rf * 255.0f) );
                dst[idx + 1] = static_cast<std::uint8_t>( std::lrint(gf * 255.0f) );
                dst[idx + 2] = static_cast<std::uint8_t>( std::lrint(bf * 255.0f) );
            }
        }
    }

    // Stage 2: RGB8 -> normalized float32 HWC buffer
    std::vector<float> hwc_f32(rgb8.size());
    for (std::size_t i = 0; i < rgb8.size(); i += 3) {
        hwc_f32[i + 0] = (static_cast<float>(rgb8[i + 0]) * (1.0f / 255.0f) - norm.mean[0]) * norm.inv_std[0];
        hwc_f32[i + 1] = (static_cast<float>(rgb8[i + 1]) * (1.0f / 255.0f) - norm.mean[1]) * norm.inv_std[1];
        hwc_f32[i + 2] = (static_cast<float>(rgb8[i + 2]) * (1.0f / 255.0f) - norm.mean[2]) * norm.inv_std[2];
    }

    // Stage 3: HWC -> planar NCHW transpose
    for (int b = 0; b < batch_size; ++b) {
        const float* src = hwc_f32.data() + static_cast<std::size_t>(b) * pixels * 3;
        float* r_plane = out_nchw + (static_cast<std::size_t>(b) * 3 + 0) * pixels;
        float* g_plane = out_nchw + (static_cast<std::size_t>(b) * 3 + 1) * pixels;
        float* b_plane = out_nchw + (static_cast<std::size_t>(b) * 3 + 2) * pixels;
        for (std::size_t p = 0; p < pixels; ++p) {
            r_plane[p] = src[p * 3 + 0];
            g_plane[p] = src[p * 3 + 1];
            b_plane[p] = src[p * 3 + 2];
        }
    }
}

void nv12_batch_to_nchw_fused_cpu(
    const std::uint8_t* nv12_batch,
    float* out_nchw,
    int batch_size,
    int width,
    int height,
    const NormalizeParams& norm,
    int num_threads) {
    const std::size_t pixels = static_cast<std::size_t>(width) * static_cast<std::size_t>(height);
    const std::size_t frame_nv12_bytes = pixels + (pixels / 2);
    const int total_rows = batch_size * height;
    const int workers = std::max(1, std::min(num_threads, total_rows));

    auto worker_fn = [&](int tid) {
        const int rows_per_worker = (total_rows + workers - 1) / workers;
        const int r_begin = tid * rows_per_worker;
        const int r_end = std::min(total_rows, r_begin + rows_per_worker);

#if defined(__ARM_NEON)
        const float32x4_t inv255 = vdupq_n_f32(1.0f / 255.0f);
        const float32x4_t zero_f = vdupq_n_f32(0.0f);
        const float32x4_t one_f = vdupq_n_f32(1.0f);
        const float32x4_t c128 = vdupq_n_f32(128.0f);
        const float32x4_t k_rv = vdupq_n_f32(1.5748f);
        const float32x4_t k_gu = vdupq_n_f32(0.1873f);
        const float32x4_t k_gv = vdupq_n_f32(0.4681f);
        const float32x4_t k_bu = vdupq_n_f32(1.8556f);
        const float32x4_t mean_r = vdupq_n_f32(norm.mean[0]);
        const float32x4_t mean_g = vdupq_n_f32(norm.mean[1]);
        const float32x4_t mean_b = vdupq_n_f32(norm.mean[2]);
        const float32x4_t istd_r = vdupq_n_f32(norm.inv_std[0]);
        const float32x4_t istd_g = vdupq_n_f32(norm.inv_std[1]);
        const float32x4_t istd_b = vdupq_n_f32(norm.inv_std[2]);
#endif

        for (int global_row = r_begin; global_row < r_end; ++global_row) {
            const int b = global_row / height;
            const int row = global_row % height;

            const std::uint8_t* y_plane = nv12_batch + static_cast<std::size_t>(b) * frame_nv12_bytes;
            const std::uint8_t* uv_plane = y_plane + pixels;
            const std::uint8_t* y_row = y_plane + static_cast<std::size_t>(row) * width;
            const std::uint8_t* uv_row = uv_plane + static_cast<std::size_t>(row / 2) * width;

            const std::size_t row_offset = static_cast<std::size_t>(row) * width;
            float* r_out = out_nchw + (static_cast<std::size_t>(b) * 3 + 0) * pixels + row_offset;
            float* g_out = out_nchw + (static_cast<std::size_t>(b) * 3 + 1) * pixels + row_offset;
            float* b_out = out_nchw + (static_cast<std::size_t>(b) * 3 + 2) * pixels + row_offset;

            int col = 0;
#if defined(__ARM_NEON)
            for (; col + 4 <= width; col += 4) {
                const float y_arr[4] = {
                    static_cast<float>(y_row[col + 0]),
                    static_cast<float>(y_row[col + 1]),
                    static_cast<float>(y_row[col + 2]),
                    static_cast<float>(y_row[col + 3])
                };
                const float u_arr[4] = {
                    static_cast<float>(uv_row[col + 0]),
                    static_cast<float>(uv_row[col + 0]),
                    static_cast<float>(uv_row[col + 2]),
                    static_cast<float>(uv_row[col + 2])
                };
                const float v_arr[4] = {
                    static_cast<float>(uv_row[col + 1]),
                    static_cast<float>(uv_row[col + 1]),
                    static_cast<float>(uv_row[col + 3]),
                    static_cast<float>(uv_row[col + 3])
                };

                const float32x4_t yv = vmulq_f32(vld1q_f32(y_arr), inv255);
                const float32x4_t uv = vmulq_f32(vsubq_f32(vld1q_f32(u_arr), c128), inv255);
                const float32x4_t vv = vmulq_f32(vsubq_f32(vld1q_f32(v_arr), c128), inv255);

                float32x4_t r = vminq_f32(one_f, vmaxq_f32(zero_f, vmlaq_f32(yv, k_rv, vv)));
                float32x4_t g = vminq_f32(one_f, vmaxq_f32(zero_f, vmlsq_f32(vmlsq_f32(yv, k_gu, uv), k_gv, vv)));
                float32x4_t bl = vminq_f32(one_f, vmaxq_f32(zero_f, vmlaq_f32(yv, k_bu, uv)));

                r = vmulq_f32(vsubq_f32(r, mean_r), istd_r);
                g = vmulq_f32(vsubq_f32(g, mean_g), istd_g);
                bl = vmulq_f32(vsubq_f32(bl, mean_b), istd_b);

                vst1q_f32(r_out + col, r);
                vst1q_f32(g_out + col, g);
                vst1q_f32(b_out + col, bl);
            }
#endif
            for (; col < width; ++col) {
                const std::uint8_t u_val = uv_row[col & ~1];
                const std::uint8_t v_val = uv_row[(col & ~1) + 1];
                bt709_pixel(y_row[col], u_val, v_val, norm, r_out[col], g_out[col], b_out[col]);
            }
        }
    };

    if (workers == 1) {
        worker_fn(0);
    } else {
        std::vector<std::thread> pool;
        pool.reserve(static_cast<std::size_t>(workers));
        for (int t = 0; t < workers; ++t) {
            pool.emplace_back(worker_fn, t);
        }
        for (auto& th : pool) {
            th.join();
        }
    }
}

}  // namespace framepipe

extern "C" int framepipe_fused_cpu_nchw(
    const std::uint8_t* nv12_batch,
    float* out_nchw,
    int batch_size,
    int width,
    int height,
    int num_threads) {
    if (!nv12_batch || !out_nchw || batch_size <= 0 || width <= 0 || height <= 0 || (width % 2 != 0) || (height % 2 != 0)) {
        return -1;
    }
    framepipe::NormalizeParams norm{};
    framepipe::nv12_batch_to_nchw_fused_cpu(nv12_batch, out_nchw, batch_size, width, height, norm, num_threads);
    return 0;
}
