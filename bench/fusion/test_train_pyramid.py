"""Unit tests for bench/fusion/train_pyramid.py (`emit()`, 10-bit target rounding, and failed-fit output safety)."""

from __future__ import annotations

import sys, unittest
from pathlib import Path
import numpy as np

FUSION_DIR = Path(__file__).resolve().parent
sys.path[:0] = [str(FUSION_DIR), str(FUSION_DIR.parent)]
from _test_support import TempDirCase, run_script  # noqa: E402
import train_pyramid  # noqa: E402


def _dummy_params(width: int) -> tuple[np.ndarray, ...]:
    mean = np.arange(width, dtype=np.float32) * np.float32(0.5)
    gain = np.ones(width, dtype=np.float32)
    w = np.full((width, 16), np.float32(1e-5), dtype=np.float32)
    b = np.zeros(16, dtype=np.float32)
    p = np.linspace(-0.25, 0.25, 16, dtype=np.float32)[:, None]
    c = np.array([2.0], dtype=np.float32)
    return mean, gain, w, b, p, c


class TrainPyramidTests(TempDirCase):
    prefix = "folo-train-pyramid-"

    def test_emit_formats_score_and_edge_readouts(self) -> None:
        text = train_pyramid.emit(_dummy_params(50), _dummy_params(31))
        self.assertIn("pub(super) static SCORE: Readout<50> = Readout {", text)
        self.assertIn("pub(super) static EDGE: Readout<31> = Readout {", text)
        self.assertIn("intercept: 2.0,", text)
        self.assertIn("1e-05,", text)
        self.assertTrue(text.endswith("};\n"))

    def test_targets_float32_accumulation_matches_all_10bit_masks(self) -> None:
        masks = np.arange(1024, dtype=np.int32)
        rows = np.zeros((1024, 4), dtype=np.float32)
        rows[:, 1] = masks.astype(np.float32)
        rows[:, 2] = np.float32(0.75)

        got = train_pyramid.targets(rows)
        expected = np.zeros(1024, dtype=np.float32)
        for k in range(10):
            expected += ((masks >> k) & 1) * 0.1
        np.testing.assert_array_equal(got[:, 0].view(np.uint32), expected.view(np.uint32))
        np.testing.assert_array_equal(got[:, 1], (masks & 1).astype(np.float32))
        np.testing.assert_array_equal(got[:, 2], ((masks >> 5) & 1).astype(np.float32))
        np.testing.assert_array_equal(got[:, 3], rows[:, 2])

    def test_failed_fit_does_not_leave_empty_output_file(self) -> None:
        out = self.root / "weights.rs"
        proc = run_script(FUSION_DIR / "train_pyramid.py", "fit", str(self.root / "missing_dir"), str(out))
        self.assertNotEqual(proc.returncode, 0)
        self.assertFalse(out.exists())


if __name__ == "__main__":
    unittest.main()
