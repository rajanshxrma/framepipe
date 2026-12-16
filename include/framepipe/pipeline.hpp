#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace framepipe {

struct NormalizeParams {
    float mean[3] = {0.485f, 0.456f, 0.406f};
    float inv_std[3] = {1.0f / 0.229f, 1.0f / 0.224f, 1.0f / 0.225f};
};

struct BenchmarkMetrics {
    std::string backend_name;
    double p50_ms = 0.0;
    double p95_ms = 0.0;
    double frames_per_sec = 0.0;
    double effective_gbps = 0.0;
    float max_abs_diff_vs_ref = 0.0f;
};

// Allocate 16 KB page-aligned unified memory so Metal newBufferWithBytesNoCopy maps zero-copy.
void* alloc_page_aligned(std::size_t byte_length);
void free_page_aligned(void* ptr);

// Unfused 3-allocation baseline mimicking standard Python/OpenCV NV12 -> RGB8 -> Float HWC -> NCHW dataloader transforms.
void nv12_batch_to_nchw_unfused_cpu(
    const std::uint8_t* nv12_batch,
    float* out_nchw,
    int batch_size,
    int width,
    int height,
    const NormalizeParams& norm);

// Single-pass fused C++20 + ARM64 NEON multi-threaded kernel (0 intermediate heap allocations).
void nv12_batch_to_nchw_fused_cpu(
    const std::uint8_t* nv12_batch,
    float* out_nchw,
    int batch_size,
    int width,
    int height,
    const NormalizeParams& norm,
    int num_threads = 4);

class MetalVideoPipeline {
public:
    MetalVideoPipeline();
    ~MetalVideoPipeline();

    MetalVideoPipeline(const MetalVideoPipeline&) = delete;
    MetalVideoPipeline& operator=(const MetalVideoPipeline&) = delete;

    bool is_available() const noexcept;
    std::string device_name() const;

    // Fused zero-copy NV12 -> normalized NCHW FP32 kernel over MTLStorageModeShared unified memory.
    bool process_nv12_to_nchw_fp32(
        const std::uint8_t* page_aligned_nv12,
        std::size_t nv12_bytes,
        float* page_aligned_out,
        std::size_t out_bytes,
        int batch_size,
        int width,
        int height,
        const NormalizeParams& norm);

    // Fused zero-copy NV12 -> normalized NCHW FP16 (__fp16 / uint16_t) kernel halving tensor write bandwidth.
    bool process_nv12_to_nchw_fp16(
        const std::uint8_t* page_aligned_nv12,
        std::size_t nv12_bytes,
        std::uint16_t* page_aligned_out_fp16,
        std::size_t out_bytes,
        int batch_size,
        int width,
        int height,
        const NormalizeParams& norm);

private:
    struct Impl;
    Impl* impl_;
};

}  // namespace framepipe

extern "C" {
int framepipe_fused_cpu_nchw(
    const std::uint8_t* nv12_batch,
    float* out_nchw,
    int batch_size,
    int width,
    int height,
    int num_threads);

int framepipe_metal_nchw_fp32(
    const std::uint8_t* nv12_batch,
    float* out_nchw,
    int batch_size,
    int width,
    int height);
}
