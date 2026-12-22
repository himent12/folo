"""Bookkeeping and publication checks. No PyTorch, Ultralytics, GPU or datasets required."""

import io
import json
import subprocess
import sys
import unittest
from unittest import mock
from collections import Counter
from itertools import pairwise, permutations
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from matched_predict import CASES, read_rgb, record_json, schedule, shutdown, summarize  # noqa: E402
from render_tables import check_matched_runs, matched_table  # noqa: E402

ROOT = Path(__file__).resolve().parent


def published(threads):
    return json.loads((ROOT / f"results-matched-cpu{threads}.json").read_text(encoding="utf-8"))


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
        doc = (ROOT.parents[1] / "docs/BENCHMARKS.md").read_text(encoding="utf-8")
        ids = json.loads((ROOT / "results-colab.json").read_text(encoding="utf-8"))["inputs"]["inference_val2017"]
        self.assertEqual(len(ids), 64)
        self.assertEqual(len(set(ids)), 64)
        for threads in (1, 8):
            run = published(threads)
            self.assertEqual(run["val2017"], ids)
            self.assertEqual(run["round_order"], schedule())
            self.assertCountEqual(run["measurements"], CASES)
            for name, digest in run["sha256"].items():
                self.assertTrue(any(name in line and digest in line for line in doc.splitlines()), name)
            for case, row in run["measurements"].items():
                blocks = [{"ns": ns, "boxes": count} for ns, count in
                          zip(row["round_ns"], row["round_boxes"], strict=True)]
                self.assertEqual(row, summarize(blocks, len(ids)), case)
                self.assertEqual(len(set(row["round_boxes"])), 1, case)
                self.assertGreater(min(row["round_boxes"]), 0, case)
        body = doc.split("<!-- matched-predict:begin -->")[1].split("<!-- matched-predict:end -->")[0]
        self.assertEqual(matched_table(), body.strip())

    def test_blackwell_accuracy_and_wall_times_use_the_published_files(self):
        doc = (ROOT.parents[1] / "docs/BENCHMARKS.md").read_text(encoding="utf-8")
        packed = json.loads((ROOT / "results-blackwell.json").read_text(encoding="utf-8"))
        digests = published(8)["sha256"]
        metrics = ("AP", "AP50", "AP75", "AP_s", "AP_m", "AP_l", "AR100")
        for model, key in (("folo-n", "folo_n_lean"), ("folo-s", "folo2_s_default")):
            record = packed[key]
            self.assertEqual(record["sha256"], digests[model + ".folo"])
            evals = record["evals"]
            modes = ("raw_nms_iou70", "sebf_dflrank_iou78", "sebf_dflrank_edges_iou78")
            times = " | ".join(f"{evals[mode]['wall_s']:.2f} s" for mode in modes)
            self.assertIn(f"| `{model}` | {times} |", doc)
            for mode, suffix in zip(modes[1:], ("", ", `+edges`"), strict=True):
                scores = " | ".join(f"{evals[mode][m] * 100:.2f}" for m in metrics)
                start = f"| `{model}` (`models-v2`{suffix}) | {record['bytes']:,} |"
                self.assertTrue(any(s.startswith(start) and s.endswith(f"| {scores} |") for s in doc.splitlines()))

    def test_reject_missing_or_invalid_calls(self):
        blocks = [{"ns": [3, 4], "boxes": 1} for _ in CASES]
        with self.assertRaises(ValueError):
            summarize(blocks[:-1], 2)
        with self.assertRaises(ValueError):
            summarize(blocks, 3)
        for bad in ({"ns": [0, 4]}, {"boxes": -1}, {"boxes": True}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                summarize([{**blocks[0], **bad}, *blocks[1:]], 2)

    def test_refuse_mismatched_runtime_or_thread_count_before_rendering(self):
        single, eight = published(1), published(8)
        with self.assertRaisesRegex(ValueError, "threads"):
            check_matched_runs(eight, single)
        for key in ("worker_sha256", "torch", "cpu", "warmup_calls", "val2017", "precision", "torch_threads"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                check_matched_runs(single, {**eight, key: None})
        with self.assertRaisesRegex(ValueError, "logical CPU"):
            check_matched_runs(single, {**eight, "cpu_affinity": [0] * 8})
        with self.assertRaisesRegex(ValueError, "cpu_affinity"):
            check_matched_runs({**single, "cpu_affinity": [14]}, eight)
        with self.assertRaisesRegex(ValueError, "busy"):
            check_matched_runs(single, {**eight, "cpu_load_pct_at_start": 90})
        with self.assertRaisesRegex(ValueError, "telemetry"):
            check_matched_runs(single, {**eight, "telemetry": []})

    def test_matching_records_must_still_describe_the_published_protocol(self):
        single, eight = published(1), published(8)
        invalid = [
            {"conf": 0.5}, {"rect": True}, {"imgsz": 320}, {"yolo_nms_iou": 0.9},
            {"folo": {**eight["folo"], "fusion": "none"}}, {"sha256": {}},
            {"sha256": {**eight["sha256"], "folo-n.folo": "incomplete"}},
        ]
        for changes in invalid:
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                check_matched_runs({**single, **changes}, {**eight, **changes})

    def test_reject_stale_summary_and_invalid_telemetry(self):
        single, eight = published(1), published(8)
        case = CASES[0]
        eight["measurements"][case]["median_ms"] += 1
        with self.assertRaisesRegex(ValueError, "incorrect summary"):
            check_matched_runs(single, eight)
        eight = published(8)
        eight["telemetry"][0]["cpu_cores_busy"][case]["others"] = float("nan")
        with self.assertRaisesRegex(ValueError, "invalid CPU load"):
            check_matched_runs(single, eight)

    def test_worker_rgb_framing(self):
        data = io.BytesIO(b"abcdef\n")
        self.assertEqual(read_rgb(data, 1, 2, 3), b"abcdef")
        with self.assertRaisesRegex(RuntimeError, "closed"):
            read_rgb(data, 1, 2, 3)
        for shape in ((1, 2, 4), (True, 2, 3), (1, 2.0, 3)):
            with self.assertRaisesRegex(ValueError, "RGB"):
                read_rgb(data, *shape)
        stream = mock.Mock()
        stream.read.side_effect = [b"a", b"bc", b"def"]
        self.assertEqual(read_rgb(stream, 1, 2, 3), b"abcdef")

    def test_broken_pipes_still_reap_an_unresponsive_worker(self):
        worker = mock.Mock()
        worker.stdin.close.side_effect = BrokenPipeError()
        worker.stdout.close.side_effect = OSError()
        worker.wait.side_effect = [subprocess.TimeoutExpired("worker", 10), -1]
        shutdown(worker)
        worker.kill.assert_called_once()
        worker.stdout.close.assert_called_once()
        self.assertEqual(worker.wait.call_args_list, [mock.call(timeout=10), mock.call()])

    def test_record_round_trip_and_nonfinite_rejection(self):
        doc = {"rounds": [[1, 2], [3, 4]], "empty": {}, "samples": [{"cpu": 4.5}]}
        self.assertEqual(json.loads(record_json(doc)), doc)
        with self.assertRaises(ValueError):
            record_json({"rounds": [[float("nan")]]})
