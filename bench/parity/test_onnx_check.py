"""Tests for onnx_check.py's end-to-end row comparison."""

from __future__ import annotations

import sys, unittest
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import onnx_check as oc  # noqa: E402

TOL = 1e-4
A, B = [0.0, 0.0, 10.0, 10.0, 0.9, 0.0], [20.0, 20.0, 40.0, 40.0, 0.5, 1.0]
C, D = [50.0, 0.0, 60.0, 10.0, 0.5, 2.0], [70.0, 0.0, 80.0, 10.0, 0.3, 3.0]
rows = lambda *r: np.array([r], dtype=np.float64).reshape(1, -1, 6)


class CompareRows(unittest.TestCase):
    def ok(self, got, want, pool=None): return oc.compare_rows(got, want, TOL, pool)["ok"]

    def test_identical_and_reordered_ties(self):
        want = rows(A, B, C)
        self.assertTrue(self.ok(want, want) and self.ok(rows(A, C, B), want))

    def test_corrupted_boxes_or_classes_fail(self):
        want = rows(A, B)
        for bad, ref in ((rows(A, [v + 1000.0 for v in B[:4]] + B[4:]), want), (rows(A, B[:5] + [99.0]), want),
                         (rows(*[[x + 1000.0 for x in r[:4]] + [0.5, 99.0] for r in (B, C)]), rows(B, C))):
            self.assertFalse(self.ok(bad, ref))

    def test_cutoff_swap_needs_the_pool(self):
        want, pool = rows(A, B), rows(A, B, C, D)
        self.assertTrue(self.ok(rows(A, C), want, pool))
        for got, p in ((rows(A, C), None), (rows(A, [90.0, 90.0, 99.0, 99.0, 0.5, 4.0]), pool), (rows(C, B), pool)):
            self.assertFalse(self.ok(got, want, p))

    def test_oriented_rows_compare_the_angle(self):
        turned = lambda *r: np.array([[b[:4] + [a] + b[4:] for b, a in r]])
        want = turned((A, 0.3), (B, 1.2))
        self.assertTrue(self.ok(want, want))
        self.assertFalse(self.ok(turned((A, 0.3), (B, 1.1)), want) or self.ok(want, rows(A, B)))

    def test_oriented_centres_are_measured_against_the_box_size(self):
        row = lambda cx, w: np.array([[[cx, 148.0, w, 700.0, 0.5, 0.4, 1.0]]])
        self.assertTrue(self.ok(row(0.590, 363.0), row(0.588, 363.0)))
        self.assertFalse(self.ok(row(0.790, 363.0), row(0.588, 363.0)) or self.ok(row(0.588, 363.2), row(0.588, 363.0)))

    def test_scores_must_agree(self):
        self.assertFalse(self.ok(rows(A[:4] + [0.8, 0.0], B), rows(A, B)))


if __name__ == "__main__":
    unittest.main()
