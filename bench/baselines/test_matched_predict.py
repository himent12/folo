"""Bookkeeping tests for the matched GPU benchmark. No GPU or ML packages required."""

import json
from collections import Counter
from itertools import pairwise, permutations
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from matched_predict import CASES, schedule, summarize  # noqa: E402
from render_tables import check_matched_runs, matched_table  # noqa: E402


class MatchedPredictTest(unittest.TestCase):
    def test_every_case_runs_in_every_position_and_after_every_other_case(self):
        rounds = schedule()
        for row in [*rounds, *zip(*rounds)]:
            self.assertCountEqual(row, CASES)
        self.assertEqual(Counter(pair for row in rounds for pair in pairwise(row)),
                         Counter(permutations(CASES, 2)))

    def test_pool_individual_calls_instead_of_averaging_round_medians(self):
        blocks = [{"ns": [1_000_000, 1_000_000, 10_000_000], "boxes": 4} for _ in CASES]
        blocks[-1]["ns"] = [2_000_000] * 3
        summary = summarize(blocks, 3)
        self.assertEqual(summary["calls"], 24)
        self.assertEqual(summary["median_ms"], 1)
        self.assertEqual(summary["p90_ms"], 10)
        self.assertEqual(summary["round_medians_ms"], [1] * 7 + [2])
        self.assertEqual(summary["round_boxes"], [4] * 8)

    def test_published_timings_and_documented_table(self):
        root = Path(__file__).resolve().parent
        doc = (root.parents[1] / "docs/BENCHMARKS.md").read_text(encoding="utf-8")
        ids = json.loads((root / "results-colab.json").read_text(encoding="utf-8"))["inputs"]["inference_val2017"]
        self.assertEqual(len(set(ids)), 64)
        for precision in ("fp16", "fp32"):
            run = json.loads((root / f"results-matched-{precision}.json").read_text(encoding="utf-8"))
            self.assertEqual(run["precision"], precision.upper())
            self.assertEqual(run["val2017"], ids)
            self.assertEqual(run["round_order"], schedule())
            self.assertCountEqual(run["measurements"], CASES)
            for name, digest in run["sha256"].items():
                self.assertTrue(any(name in line and digest in line for line in doc.splitlines()), name)
            for case, row in run["measurements"].items():
                blocks = [{"ns": ns, "boxes": count} for ns, count in
                          zip(row["round_ns"], row["round_boxes"], strict=True)]
                self.assertEqual(row, summarize(blocks, len(ids)), case)
                self.assertGreater(min(row["round_boxes"]), 0, case)
        published = doc.split("<!-- matched-predict:begin -->")[1].split("<!-- matched-predict:end -->")[0]
        self.assertEqual(matched_table(), published.strip())

    def test_reject_missing_or_invalid_calls(self):
        blocks = [{"ns": [3, 4], "boxes": 1} for _ in CASES]
        with self.assertRaises(ValueError):
            summarize(blocks[:-1], 2)
        with self.assertRaises(ValueError):
            summarize(blocks, 3)
        blocks[0]["ns"][0] = 0
        with self.assertRaises(ValueError):
            summarize(blocks, 2)

    def test_refuse_mismatched_runtime_or_precision_before_rendering(self):
        root = Path(__file__).resolve().parent
        half, full = [json.loads((root / f"results-matched-{p}.json").read_text(encoding="utf-8"))
                      for p in ("fp16", "fp32")]
        with self.assertRaisesRegex(ValueError, "FP16"):
            check_matched_runs(full, half)
        for key in ("worker_sha256", "torch", "warmup_calls", "val2017"):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                check_matched_runs(half, {**full, key: None})
        with self.assertRaisesRegex(ValueError, "adapter"):
            check_matched_runs(half, {**full, "gpu": {**full["gpu"], "adapter": "different GPU"}})
