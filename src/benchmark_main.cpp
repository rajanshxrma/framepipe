#include "framepipe/pipeline.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <vector>

namespace {

double percentile(std::vector<double> v, double q) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const std::size_t idx = std::min(v.size() - 1, static_cast<std::size_t>(q * static_cast<double>(v.size() - 1)));
    return v[idx];
}

float fp16_bits_to_float(std::uint16_t h) {
#if defined(__ARM_NEON) || defined(__FLT16_MAX__)
    _Float16 f16;
    std::memcpy(&f16, &h, sizeof(h));
    return static_cast<float>(f16);
#else
    (void)h;
    return 0.0f;
#endif
}

}  // namespace

int main(int argc, char** argv) {
    int width = 1920;
    int height = 1080;
    int batch_size = 8;
    int iters = 60;
    int warmup = 8;
    std::string json_out;

    for (int i = 1; i + 1 < argc; ++i) {
        std::string flag = argv[i];
        if (flag == "--json-out") json_out = argv[++i];
        else if (flag == "--iters") iters = std::stoi(argv[++i]);
        else if (flag == "--batch") batch_size = std::stoi(argv[++i]);
    }

    const std::size_t pixels = static_cast<std::size_t>(width) * static_cast<std::size_t>(height);
    const std::size_t nv12_bytes = static_cast<std::size_t>(batch_size) * (pixels + pixels / 2);
    const std::size_t out_fp32_elems = static_cast<std::size_t>(batch_size) * 3 * pixels;
    const std::size_t out_fp32_bytes = out_fp32_elems * sizeof(float);
    const std::size_t out_fp16_bytes = out_fp32_elems * sizeof(std::uint16_t);

    auto* nv12_in = static_cast<std::uint8_t*>(framepipe::alloc_page_aligned(nv12_bytes));
    auto* ref_out = static_cast<float*>(framepipe::alloc_page_aligned(out_fp32_bytes));
    auto* neon_out = static_cast<float*>(framepipe::alloc_page_aligned(out_fp32_bytes));
    auto* metal32_out = static_cast<float*>(framepipe::alloc_page_aligned(out_fp32_bytes));
    auto* metal16_out = static_cast<std::uint16_t*>(framepipe::alloc_page_aligned(out_fp16_bytes));

    std::mt19937 rng(42);
    for (std::size_t i = 0; i < nv12_bytes; ++i) {
        nv12_in[i] = static_cast<std::uint8_t>((i * 131 + rng()) & 0xFF);
    }

    framepipe::NormalizeParams norm{};
    std::vector<framepipe::BenchmarkMetrics> results;

    // 1. Unfused 3-pass CPU baseline
    {
        for (int w = 0; w < 2; ++w) {
            framepipe::nv12_batch_to_nchw_unfused_cpu(nv12_in, ref_out, batch_size, width, height, norm);
        }
        std::vector<double> times_ms;
        const int baseline_iters = std::max(10, iters / 4);
        for (int it = 0; it < baseline_iters; ++it) {
            auto t0 = std::chrono::steady_clock::now();
            framepipe::nv12_batch_to_nchw_unfused_cpu(nv12_in, ref_out, batch_size, width, height, norm);
            auto t1 = std::chrono::steady_clock::now();
            times_ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
        }
        const double p50 = percentile(times_ms, 0.50);
        const double total_bytes = static_cast<double>(nv12_bytes + out_fp32_bytes);
        results.push_back({
            "unfused_cpu_3pass",
            p50,
            percentile(times_ms, 0.95),
            (batch_size * 1000.0) / p50,
            (total_bytes / 1e9) / (p50 / 1000.0),
            0.0f
        });
    }

    // 2. Fused C++20 + ARM64 NEON multi-threaded CPU (8 threads)
    {
        for (int w = 0; w < warmup; ++w) {
            framepipe::nv12_batch_to_nchw_fused_cpu(nv12_in, neon_out, batch_size, width, height, norm, 8);
        }
        std::vector<double> times_ms;
        for (int it = 0; it < iters; ++it) {
            auto t0 = std::chrono::steady_clock::now();
            framepipe::nv12_batch_to_nchw_fused_cpu(nv12_in, neon_out, batch_size, width, height, norm, 8);
            auto t1 = std::chrono::steady_clock::now();
            times_ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
        }
        // Note: unfused quantizes intermediate RGB to uint8 (up to ~0.5/255 * inv_std ~= 0.01 rounding diff)
        float max_diff = 0.0f;
        for (std::size_t i = 0; i < out_fp32_elems; i += 97) {
            max_diff = std::max(max_diff, std::fabs(neon_out[i] - ref_out[i]));
        }
        const double p50 = percentile(times_ms, 0.50);
        const double total_bytes = static_cast<double>(nv12_bytes + out_fp32_bytes);
        results.push_back({
            "fused_neon_cpu_8t",
            p50,
            percentile(times_ms, 0.95),
            (batch_size * 1000.0) / p50,
            (total_bytes / 1e9) / (p50 / 1000.0),
            max_diff
        });
    }

    // 3. Fused Zero-Copy Metal Compute Kernel (FP32 + FP16)
    framepipe::MetalVideoPipeline metal;
    const std::string gpu_name = metal.device_name();
    if (metal.is_available()) {
        for (int w = 0; w < warmup; ++w) {
            metal.process_nv12_to_nchw_fp32(nv12_in, nv12_bytes, metal32_out, out_fp32_bytes, batch_size, width, height, norm);
        }
        std::vector<double> times32_ms;
        for (int it = 0; it < iters; ++it) {
            auto t0 = std::chrono::steady_clock::now();
            metal.process_nv12_to_nchw_fp32(nv12_in, nv12_bytes, metal32_out, out_fp32_bytes, batch_size, width, height, norm);
            auto t1 = std::chrono::steady_clock::now();
            times32_ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
        }
        float max_diff32 = 0.0f;
        for (std::size_t i = 0; i < out_fp32_elems; i += 31) {
            max_diff32 = std::max(max_diff32, std::fabs(metal32_out[i] - neon_out[i]));
        }
        const double p50_32 = percentile(times32_ms, 0.50);
        const double bytes32 = static_cast<double>(nv12_bytes + out_fp32_bytes);
        results.push_back({
            "metal_zerocopy_fp32",
            p50_32,
            percentile(times32_ms, 0.95),
            (batch_size * 1000.0) / p50_32,
            (bytes32 / 1e9) / (p50_32 / 1000.0),
            max_diff32
        });

        for (int w = 0; w < warmup; ++w) {
            metal.process_nv12_to_nchw_fp16(nv12_in, nv12_bytes, metal16_out, out_fp16_bytes, batch_size, width, height, norm);
        }
        std::vector<double> times16_ms;
        for (int it = 0; it < iters; ++it) {
            auto t0 = std::chrono::steady_clock::now();
            metal.process_nv12_to_nchw_fp16(nv12_in, nv12_bytes, metal16_out, out_fp16_bytes, batch_size, width, height, norm);
            auto t1 = std::chrono::steady_clock::now();
            times16_ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
        }
        float max_diff16 = 0.0f;
        for (std::size_t i = 0; i < out_fp32_elems; i += 31) {
            max_diff16 = std::max(max_diff16, std::fabs(fp16_bits_to_float(metal16_out[i]) - neon_out[i]));
        }
        const double p50_16 = percentile(times16_ms, 0.50);
        const double bytes16 = static_cast<double>(nv12_bytes + out_fp16_bytes);
        results.push_back({
            "metal_zerocopy_fp16",
            p50_16,
            percentile(times16_ms, 0.95),
            (batch_size * 1000.0) / p50_16,
            (bytes16 / 1e9) / (p50_16 / 1000.0),
            max_diff16
        });
    }

    std::cout << "Device: " << gpu_name << " | Resolution: " << width << "x" << height << " | Batch: " << batch_size << "\n";
    for (const auto& r : results) {
        std::cout << std::left << std::setw(22) << r.backend_name
                  << " p50=" << std::fixed << std::setprecision(2) << r.p50_ms << " ms"
                  << " p95=" << r.p95_ms << " ms"
                  << " fps=" << std::setprecision(1) << r.frames_per_sec
                  << " bw=" << std::setprecision(2) << r.effective_gbps << " GB/s"
                  << " max_diff=" << std::scientific << std::setprecision(2) << r.max_abs_diff_vs_ref << "\n";
    }

    if (!json_out.empty()) {
        std::ofstream ofs(json_out);
        ofs << "{\n"
            << "  \"device\": \"" << gpu_name << "\",\n"
            << "  \"resolution\": \"" << width << "x" << height << "\",\n"
            << "  \"batch_size\": " << batch_size << ",\n"
            << "  \"iterations\": " << iters << ",\n"
            << "  \"results\": [\n";
        for (std::size_t i = 0; i < results.size(); ++i) {
            const auto& r = results[i];
            ofs << "    {\n"
                << "      \"backend\": \"" << r.backend_name << "\",\n"
                << std::fixed << std::setprecision(3)
                << "      \"p50_ms\": " << r.p50_ms << ",\n"
                << "      \"p95_ms\": " << r.p95_ms << ",\n"
                << "      \"frames_per_sec\": " << r.frames_per_sec << ",\n"
                << "      \"effective_gbps\": " << r.effective_gbps << ",\n"
                << std::scientific << std::setprecision(4)
                << "      \"max_abs_diff\": " << r.max_abs_diff_vs_ref << "\n"
                << "    }" << (i + 1 < results.size() ? "," : "") << "\n";
        }
        ofs << "  ]\n}\n";
    }

    framepipe::free_page_aligned(nv12_in);
    framepipe::free_page_aligned(ref_out);
    framepipe::free_page_aligned(neon_out);
    framepipe::free_page_aligned(metal32_out);
    framepipe::free_page_aligned(metal16_out);
    return 0;
}
