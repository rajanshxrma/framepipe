import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from framepipe import VideoFramePipeLoader, convert_nv12_batch


class FramePipeBridgeTests(unittest.TestCase):
    def test_metal_and_cpu_backends_match_to_1e4(self) -> None:
        rng = np.random.default_rng(7)
        width, height, batch = 128, 72, 4
        nv12 = rng.integers(0, 256, size=(batch, (height * 3) // 2, width), dtype=np.uint8)

        cpu_out = convert_nv12_batch(nv12, width=width, height=height, backend="cpu", num_threads=2)
        metal_out = convert_nv12_batch(nv12, width=width, height=height, backend="metal")

        self.assertEqual(cpu_out.shape, (batch, 3, height, width))
        self.assertEqual(metal_out.shape, (batch, 3, height, width))
        np.testing.assert_allclose(metal_out, cpu_out, rtol=1e-4, atol=1e-4)

    def test_dataloader_batches_tail_frames(self) -> None:
        rng = np.random.default_rng(11)
        width, height = 64, 36
        frames = [rng.integers(0, 256, size=((height * 3) // 2, width), dtype=np.uint8) for _ in range(10)]
        loader = VideoFramePipeLoader(frames, width=width, height=height, batch_size=4, backend="metal", as_torch=False)

        batches = list(loader)
        self.assertEqual(len(batches), 3)
        self.assertEqual(batches[0].shape, (4, 3, height, width))
        self.assertEqual(batches[2].shape, (2, 3, height, width))


if __name__ == "__main__":
    unittest.main()
