"""Zero-copy ctypes bridge from C++20/Metal libframepipe into NumPy and PyTorch dataloaders."""

from __future__ import annotations

import ctypes
import os
from pathlib import Path
from typing import Iterator, Optional, Sequence

import numpy as np

try:
    import torch  # type: ignore
except ImportError:  # pragma: no cover - optional runtime dependency
    torch = None


def _locate_shared_library() -> Path:
    env_override = os.environ.get("FRAMEPIPE_LIB_PATH")
    if env_override and Path(env_override).exists():
        return Path(env_override)

    repo_root = Path(__file__).resolve().parents[2]
    candidates = [
        repo_root / "build" / "libframepipe.dylib",
        repo_root / "build" / "libframepipe.so",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        "libframepipe shared library not found. Build first with `cmake -B build && cmake --build build`."
    )


_LIB: Optional[ctypes.CDLL] = None


def _get_lib() -> ctypes.CDLL:
    global _LIB
    if _LIB is None:
        lib = ctypes.CDLL(str(_locate_shared_library()))
        lib.framepipe_fused_cpu_nchw.argtypes = [
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
        ]
        lib.framepipe_fused_cpu_nchw.restype = ctypes.c_int

        lib.framepipe_metal_nchw_fp32.argtypes = [
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
        ]
        lib.framepipe_metal_nchw_fp32.restype = ctypes.c_int
        _LIB = lib
    return _LIB


def convert_nv12_batch(
    nv12_batch: np.ndarray,
    width: int,
    height: int,
    backend: str = "metal",
    num_threads: int = 4,
) -> np.ndarray:
    """Converts a contiguous (B, H * 3 // 2, W) uint8 NV12 batch into normalized (B, 3, H, W) float32 NCHW."""
    expected_rows = (height * 3) // 2
    if nv12_batch.dtype != np.uint8 or nv12_batch.ndim != 3 or nv12_batch.shape[1:] != (expected_rows, width):
        raise ValueError(f"Expected uint8 NV12 array of shape (B, {expected_rows}, {width})")

    contiguous_in = np.ascontiguousarray(nv12_batch)
    batch_size = int(contiguous_in.shape[0])
    out = np.empty((batch_size, 3, height, width), dtype=np.float32)

    lib = _get_lib()
    in_ptr = contiguous_in.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
    out_ptr = out.ctypes.data_as(ctypes.POINTER(ctypes.c_float))

    if backend == "metal":
        rc = lib.framepipe_metal_nchw_fp32(in_ptr, out_ptr, batch_size, width, height)
        if rc == 0:
            return out
        if rc != -2:
            raise RuntimeError(f"Metal NV12 kernel failed with status {rc}")

    rc = lib.framepipe_fused_cpu_nchw(in_ptr, out_ptr, batch_size, width, height, num_threads)
    if rc != 0:
        raise RuntimeError(f"CPU fused NV12 kernel failed with status {rc}")
    return out


class VideoFramePipeLoader:
    """PyTorch-compatible batch iterator converting raw NV12 decoder frames into normalized NCHW tensors."""

    def __init__(
        self,
        nv12_frames: Sequence[np.ndarray],
        width: int,
        height: int,
        batch_size: int = 8,
        backend: str = "metal",
        as_torch: bool = True,
    ) -> None:
        self.frames = nv12_frames
        self.width = width
        self.height = height
        self.batch_size = max(1, batch_size)
        self.backend = backend
        self.as_torch = as_torch and (torch is not None)

    def __len__(self) -> int:
        return (len(self.frames) + self.batch_size - 1) // self.batch_size

    def __iter__(self) -> Iterator[object]:
        for start in range(0, len(self.frames), self.batch_size):
            chunk = np.stack(self.frames[start : start + self.batch_size], axis=0)
            nchw = convert_nv12_batch(chunk, self.width, self.height, backend=self.backend)
            if self.as_torch and torch is not None:
                yield torch.from_numpy(nchw)
            else:
                yield nchw
