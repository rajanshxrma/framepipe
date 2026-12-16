#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "framepipe/pipeline.hpp"

#include <cstdint>
#include <string>

namespace framepipe {

namespace {

constexpr std::size_t kAppleVmPageSize = 16384;

struct KernelParams {
    std::uint32_t width;
    std::uint32_t height;
    std::uint32_t batch_size;
    float mean_r;
    float mean_g;
    float mean_b;
    float inv_std_r;
    float inv_std_g;
    float inv_std_b;
};

static NSString* const kMetalKernelSource = @R"MSL(
#include <metal_stdlib>
using namespace metal;

struct KernelParams {
    uint width;
    uint height;
    uint batch_size;
    float mean_r;
    float mean_g;
    float mean_b;
    float inv_std_r;
    float inv_std_g;
    float inv_std_b;
};

kernel void nv12_to_nchw_fp32(
    device const uchar* nv12 [[buffer(0)]],
    device float* out_nchw [[buffer(1)]],
    constant KernelParams& p [[buffer(2)]],
    uint3 gid [[thread_position_in_grid]]
) {
    if (gid.x >= p.width || gid.y >= p.height || gid.z >= p.batch_size) {
        return;
    }
    const ulong pixels = ulong(p.width) * ulong(p.height);
    const ulong frame_bytes = pixels + (pixels >> 1);
    device const uchar* y_plane = nv12 + ulong(gid.z) * frame_bytes;
    device const uchar* uv_plane = y_plane + pixels;

    const float y = float(y_plane[ulong(gid.y) * p.width + gid.x]) * (1.0f / 255.0f);
    const ulong uv_offset = ulong(gid.y >> 1) * p.width + (gid.x & ~1u);
    const float u = (float(uv_plane[uv_offset]) - 128.0f) * (1.0f / 255.0f);
    const float v = (float(uv_plane[uv_offset + 1]) - 128.0f) * (1.0f / 255.0f);

    const float r = clamp(y + 1.5748f * v, 0.0f, 1.0f);
    const float g = clamp(y - 0.1873f * u - 0.4681f * v, 0.0f, 1.0f);
    const float b = clamp(y + 1.8556f * u, 0.0f, 1.0f);

    const ulong pix_idx = ulong(gid.y) * p.width + gid.x;
    const ulong base_c = ulong(gid.z) * 3ul;
    out_nchw[(base_c + 0ul) * pixels + pix_idx] = (r - p.mean_r) * p.inv_std_r;
    out_nchw[(base_c + 1ul) * pixels + pix_idx] = (g - p.mean_g) * p.inv_std_g;
    out_nchw[(base_c + 2ul) * pixels + pix_idx] = (b - p.mean_b) * p.inv_std_b;
}

kernel void nv12_to_nchw_fp16(
    device const uchar* nv12 [[buffer(0)]],
    device half* out_nchw [[buffer(1)]],
    constant KernelParams& p [[buffer(2)]],
    uint3 gid [[thread_position_in_grid]]
) {
    if (gid.x >= p.width || gid.y >= p.height || gid.z >= p.batch_size) {
        return;
    }
    const ulong pixels = ulong(p.width) * ulong(p.height);
    const ulong frame_bytes = pixels + (pixels >> 1);
    device const uchar* y_plane = nv12 + ulong(gid.z) * frame_bytes;
    device const uchar* uv_plane = y_plane + pixels;

    const float y = float(y_plane[ulong(gid.y) * p.width + gid.x]) * (1.0f / 255.0f);
    const ulong uv_offset = ulong(gid.y >> 1) * p.width + (gid.x & ~1u);
    const float u = (float(uv_plane[uv_offset]) - 128.0f) * (1.0f / 255.0f);
    const float v = (float(uv_plane[uv_offset + 1]) - 128.0f) * (1.0f / 255.0f);

    const float r = clamp(y + 1.5748f * v, 0.0f, 1.0f);
    const float g = clamp(y - 0.1873f * u - 0.4681f * v, 0.0f, 1.0f);
    const float b = clamp(y + 1.8556f * u, 0.0f, 1.0f);

    const ulong pix_idx = ulong(gid.y) * p.width + gid.x;
    const ulong base_c = ulong(gid.z) * 3ul;
    out_nchw[(base_c + 0ul) * pixels + pix_idx] = half((r - p.mean_r) * p.inv_std_r);
    out_nchw[(base_c + 1ul) * pixels + pix_idx] = half((g - p.mean_g) * p.inv_std_g);
    out_nchw[(base_c + 2ul) * pixels + pix_idx] = half((b - p.mean_b) * p.inv_std_b);
}
)MSL";

inline std::size_t page_round(std::size_t n) noexcept {
    return ((n + kAppleVmPageSize - 1) / kAppleVmPageSize) * kAppleVmPageSize;
}

inline bool is_page_aligned(const void* ptr) noexcept {
    return (reinterpret_cast<std::uintptr_t>(ptr) % kAppleVmPageSize) == 0;
}

}  // namespace

struct MetalVideoPipeline::Impl {
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLComputePipelineState> fp32_pso = nil;
    id<MTLComputePipelineState> fp16_pso = nil;
};

MetalVideoPipeline::MetalVideoPipeline() : impl_(new Impl()) {
    @autoreleasepool {
        impl_->device = MTLCreateSystemDefaultDevice();
        if (!impl_->device) return;
        impl_->queue = [impl_->device newCommandQueue];

        NSError* err = nil;
        MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
        id<MTLLibrary> lib = [impl_->device newLibraryWithSource:kMetalKernelSource options:opts error:&err];
        if (!lib) return;

        id<MTLFunction> fn32 = [lib newFunctionWithName:@"nv12_to_nchw_fp32"];
        id<MTLFunction> fn16 = [lib newFunctionWithName:@"nv12_to_nchw_fp16"];
        if (fn32) {
            impl_->fp32_pso = [impl_->device newComputePipelineStateWithFunction:fn32 error:&err];
        }
        if (fn16) {
            impl_->fp16_pso = [impl_->device newComputePipelineStateWithFunction:fn16 error:&err];
        }
    }
}

MetalVideoPipeline::~MetalVideoPipeline() {
    delete impl_;
}

bool MetalVideoPipeline::is_available() const noexcept {
    return impl_ && impl_->device != nil && impl_->queue != nil && impl_->fp32_pso != nil && impl_->fp16_pso != nil;
}

std::string MetalVideoPipeline::device_name() const {
    if (!is_available()) return "unavailable";
    return std::string([[impl_->device name] UTF8String]);
}

bool MetalVideoPipeline::process_nv12_to_nchw_fp32(
    const std::uint8_t* page_aligned_nv12,
    std::size_t nv12_bytes,
    float* page_aligned_out,
    std::size_t out_bytes,
    int batch_size,
    int width,
    int height,
    const NormalizeParams& norm) {
    if (!is_available() || !page_aligned_nv12 || !page_aligned_out) return false;

    @autoreleasepool {
        id<MTLBuffer> in_buf = nil;
        if (is_page_aligned(page_aligned_nv12)) {
            in_buf = [impl_->device newBufferWithBytesNoCopy:const_cast<std::uint8_t*>(page_aligned_nv12)
                                                      length:page_round(nv12_bytes)
                                                     options:MTLResourceStorageModeShared
                                                 deallocator:nil];
        }
        if (!in_buf) {
            in_buf = [impl_->device newBufferWithBytes:page_aligned_nv12
                                                length:nv12_bytes
                                               options:MTLResourceStorageModeShared];
        }

        const bool zero_copy_out = is_page_aligned(page_aligned_out);
        id<MTLBuffer> out_buf = nil;
        if (zero_copy_out) {
            out_buf = [impl_->device newBufferWithBytesNoCopy:page_aligned_out
                                                       length:page_round(out_bytes)
                                                      options:MTLResourceStorageModeShared
                                                  deallocator:nil];
        }
        if (!out_buf) {
            out_buf = [impl_->device newBufferWithLength:out_bytes options:MTLResourceStorageModeShared];
        }

        KernelParams kp{
            static_cast<std::uint32_t>(width),
            static_cast<std::uint32_t>(height),
            static_cast<std::uint32_t>(batch_size),
            norm.mean[0], norm.mean[1], norm.mean[2],
            norm.inv_std[0], norm.inv_std[1], norm.inv_std[2]
        };

        id<MTLCommandBuffer> cmd = [impl_->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:impl_->fp32_pso];
        [enc setBuffer:in_buf offset:0 atIndex:0];
        [enc setBuffer:out_buf offset:0 atIndex:1];
        [enc setBytes:&kp length:sizeof(KernelParams) atIndex:2];

        MTLSize grid = MTLSizeMake(static_cast<NSUInteger>(width),
                                   static_cast<NSUInteger>(height),
                                   static_cast<NSUInteger>(batch_size));
        MTLSize tg = MTLSizeMake(16, 16, 1);
        [enc dispatchThreads:grid threadsPerThreadgroup:tg];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];

        if ([cmd status] != MTLCommandBufferStatusCompleted) return false;
        if (!zero_copy_out || [out_buf contents] != page_aligned_out) {
            std::memcpy(page_aligned_out, [out_buf contents], out_bytes);
        }
        return true;
    }
}

bool MetalVideoPipeline::process_nv12_to_nchw_fp16(
    const std::uint8_t* page_aligned_nv12,
    std::size_t nv12_bytes,
    std::uint16_t* page_aligned_out_fp16,
    std::size_t out_bytes,
    int batch_size,
    int width,
    int height,
    const NormalizeParams& norm) {
    if (!is_available() || !page_aligned_nv12 || !page_aligned_out_fp16) return false;

    @autoreleasepool {
        id<MTLBuffer> in_buf = nil;
        if (is_page_aligned(page_aligned_nv12)) {
            in_buf = [impl_->device newBufferWithBytesNoCopy:const_cast<std::uint8_t*>(page_aligned_nv12)
                                                      length:page_round(nv12_bytes)
                                                     options:MTLResourceStorageModeShared
                                                 deallocator:nil];
        }
        if (!in_buf) {
            in_buf = [impl_->device newBufferWithBytes:page_aligned_nv12
                                                length:nv12_bytes
                                               options:MTLResourceStorageModeShared];
        }

        const bool zero_copy_out = is_page_aligned(page_aligned_out_fp16);
        id<MTLBuffer> out_buf = nil;
        if (zero_copy_out) {
            out_buf = [impl_->device newBufferWithBytesNoCopy:page_aligned_out_fp16
                                                       length:page_round(out_bytes)
                                                      options:MTLResourceStorageModeShared
                                                  deallocator:nil];
        }
        if (!out_buf) {
            out_buf = [impl_->device newBufferWithLength:out_bytes options:MTLResourceStorageModeShared];
        }

        KernelParams kp{
            static_cast<std::uint32_t>(width),
            static_cast<std::uint32_t>(height),
            static_cast<std::uint32_t>(batch_size),
            norm.mean[0], norm.mean[1], norm.mean[2],
            norm.inv_std[0], norm.inv_std[1], norm.inv_std[2]
        };

        id<MTLCommandBuffer> cmd = [impl_->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:impl_->fp16_pso];
        [enc setBuffer:in_buf offset:0 atIndex:0];
        [enc setBuffer:out_buf offset:0 atIndex:1];
        [enc setBytes:&kp length:sizeof(KernelParams) atIndex:2];

        MTLSize grid = MTLSizeMake(static_cast<NSUInteger>(width),
                                   static_cast<NSUInteger>(height),
                                   static_cast<NSUInteger>(batch_size));
        MTLSize tg = MTLSizeMake(16, 16, 1);
        [enc dispatchThreads:grid threadsPerThreadgroup:tg];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];

        if ([cmd status] != MTLCommandBufferStatusCompleted) return false;
        if (!zero_copy_out || [out_buf contents] != page_aligned_out_fp16) {
            std::memcpy(page_aligned_out_fp16, [out_buf contents], out_bytes);
        }
        return true;
    }
}

}  // namespace framepipe

extern "C" int framepipe_metal_nchw_fp32(
    const std::uint8_t* nv12_batch,
    float* out_nchw,
    int batch_size,
    int width,
    int height) {
    if (!nv12_batch || !out_nchw || batch_size <= 0 || width <= 0 || height <= 0) return -1;
    static framepipe::MetalVideoPipeline singleton;
    if (!singleton.is_available()) return -2;

    const std::size_t pixels = static_cast<std::size_t>(width) * static_cast<std::size_t>(height);
    const std::size_t nv12_bytes = static_cast<std::size_t>(batch_size) * (pixels + pixels / 2);
    const std::size_t out_bytes = static_cast<std::size_t>(batch_size) * 3 * pixels * sizeof(float);
    framepipe::NormalizeParams norm{};
    return singleton.process_nv12_to_nchw_fp32(nv12_batch, nv12_bytes, out_nchw, out_bytes, batch_size, width, height, norm) ? 0 : -3;
}
