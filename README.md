# framepipe

Zero-copy `NV12` video frame ingestion and preprocessing engine for Apple Silicon unified memory, written in C++20, ARM64 NEON, and Objective-C++ / Metal Shading Language with a `ctypes` Python / PyTorch batch loader.

Hardware video decoders (`VideoToolbox`, `NVDEC`) output bi-planar `NV12` (`Y` luma at `H x W` plus interleaved `UV` chroma at `(H/2) x W`), while vision and video models expect normalized planar `NCHW` (`FP32` or `FP16`) tensors. Standard Python/OpenCV dataloaders materialize three intermediate buffers (`NV12 -> uint8 RGB HWC -> float32 HWC -> NCHW transpose`), saturating memory bandwidth before frames ever reach the model. `framepipe` fuses `BT.709` color conversion, ImageNet normalization, and `HWC -> NCHW` planar layout into a single zero-allocation pass.

## Apple M1 Benchmark (`1920x1080`, `batch_size = 8`, 60 timed runs)

Raw output committed in [`results/apple_silicon_1080p.json`](results/apple_silicon_1080p.json):

| Backend | p50 batch latency | p95 batch latency | Throughput | Effective memory BW | Max abs diff vs NEON FP32 |
|---|---|---|---|---|---|
| `unfused_cpu_3pass` (3 intermediate buffers) | `61.74 ms` | `66.41 ms` | `129.6 FPS` | `3.63 GB/s` | `8.75e-03` (uint8 rounding) |
| `fused_neon_cpu_8t` (C++20 + ARM64 NEON, 8 threads) | `9.82 ms` | `16.22 ms` | `814.7 FPS` (`6.29x`) | `22.81 GB/s` | reference (`0.0`) |
| `metal_zerocopy_fp32` (`MTLResourceStorageModeShared`) | `10.93 ms` | `15.33 ms` | `732.2 FPS` (`5.65x`) | `20.50 GB/s` | `7.15e-07` |
| `metal_zerocopy_fp16` (`half` output, zero-copy) | `8.03 ms` | `12.28 ms` | `996.7 FPS` (`7.69x`) | `15.50 GB/s` | `9.77e-04` |

### Why Metal FP32 slightly trails 8-thread NEON on M1 (and why FP16 wins)

`NV12 -> NCHW` has low arithmetic intensity (`< 1 FLOP/byte`): an 8-frame 1080p `FP32` batch reads `24.9 MB` of `NV12` and writes `199.1 MB` of `FP32` planes (`224 MB` total) over M1's shared LPDDR4X unified memory bus. At `FP32`, 8 NEON threads and the M1 GPU hit the same memory-write ceiling (`~21-23 GB/s` effective), and Metal pays command-buffer submission overhead. Writing `FP16` (`half`) directly from the Metal compute kernel cuts tensor write traffic in half (`199.1 MB -> 99.5 MB`) and leaves the normalized batch in GPU-addressable shared pages, reaching `996.7 FPS` (`7.69x` over the single-threaded 3-pass baseline).

## Architecture

- **128-byte cache-line-aligned SPSC ring (`include/framepipe/spsc_ring.hpp`)**: Lock-free single-producer/single-consumer queue (`std::atomic<size_t>::is_always_lock_free`) using `alignas(128)` to match Apple Silicon's 128-byte L2 coherency line and avoid producer/consumer false sharing.
- **16 KB VM page-aligned zero-copy buffers (`src/metal_backend.mm`)**: Allocates buffers via `posix_memalign(..., 16384, ...)` so `newBufferWithBytesNoCopy:length:options:MTLResourceStorageModeShared` maps pages directly onto the Metal compute encoder with zero host-to-device `memcpy`.
- **ARM64 NEON fused fallback (`src/cpu_kernels.cpp`)**: Vectorized `float32x4_t` `BT.709` conversion + normalization writing straight to planar `R`, `G`, `B` offsets when running on headless CPU workers.
- **Python / PyTorch loader (`python/framepipe/dataloader.py`)**: `ctypes` wrapper around `libframepipe` exposing `convert_nv12_batch` and `VideoFramePipeLoader` (yields `torch.Tensor` via `torch.from_numpy` when PyTorch is installed, or `np.ndarray` otherwise).

## Build & Test

```bash
cmake -S . -B build
cmake --build build -j4

# C++20 SPSC 50k-item concurrency test + NEON vs Metal FP32/FP16 numerical parity
ctest --test-dir build --output-on-failure

# Python ctypes bridge & batch loader tests
python3 -m unittest discover -s python/tests -v

# Reproduce 1080p benchmark
./build/framepipe_bench --json-out results/apple_silicon_1080p.json
```

Found this useful? A star helps other people find the project.
