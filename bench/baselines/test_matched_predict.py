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
from render_tables import check_matched_run, matched_table  # noqa: E402

ROOT = Path(__file__).resolve().parent


def published():
    return json.loads((ROOT / "results-matched-cpu1.json").read_text(encoding="utf-8"))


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
        run = published()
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

    def test_reported_load_and_round_variation(self):
        run = published()
        doc = (ROOT.parents[1] / "docs/BENCHMARKS.md").read_text(encoding="utf-8")
        usage = [entry for row in run["telemetry"] for entry in row["cpu_cores_busy"].values()]
        self.assertEqual(len(usage), 64)
        self.assertIn(f'the two logical processors was at {run["cpu_load_pct_at_start"]:.1f}%', doc)
        for key, sep in (("monitored_others", " to "), ("others", "–")):
            loads = [u[key] for u in usage]
            self.assertIn(f"{min(loads):.2f}{sep}{max(loads):.2f} logical CPUs", doc)
        medians = (row["round_medians_ms"] for row in run["measurements"].values())
        spread = max(max(t) / min(t) for t in medians)
        self.assertIn(f"slowest round median was {100 * (spread - 1):.1f}%", doc)

    def test_blackwell_accuracy_and_wall_times_use_the_published_files(self):
        doc = (ROOT.parents[1] / "docs/BENCHMARKS.md").read_text(encoding="utf-8")
        packed = json.loads((ROOT / "results-blackwell.json").read_text(encoding="utf-8"))
        digests = published()["sha256"]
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

    def test_require_a_single_pinned_thread_and_full_telemetry(self):
        run = published()
        for key in ("worker_sha256", "warmup_calls", "val2017", "precision", "torch_threads", "rayon_threads",
                    "opencv_threads"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                check_matched_run({**run, key: None})
        for affinity in (None, [0, 1], [-1], [True], [run["logical_cpus"]]):
            with self.subTest(affinity=affinity), self.assertRaisesRegex(ValueError, "logical CPU"):
                check_matched_run({**run, "cpu_affinity": affinity})
        with self.assertRaisesRegex(ValueError, "siblings"):
            check_matched_run({**run, "monitored_cpus": [14]})
        with self.assertRaisesRegex(ValueError, "busy"):
            check_matched_run({**run, "cpu_load_pct_at_start": 5})
        with self.assertRaisesRegex(ValueError, "telemetry"):
            check_matched_run({**run, "telemetry": []})

    def test_require_the_published_protocol(self):
        run = published()
        invalid = [
            {"git_dirty": True}, {"revision": ""}, {"batch": True}, {"rect": 0}, {"cpu_load_pct_at_start": False},
            {"conf": 0.5}, {"rect": True}, {"imgsz": 320}, {"yolo_nms_iou": 0.9},
            {"folo": {**run["folo"], "fusion": "none"}}, {"sha256": {}},
            {"sha256": {**run["sha256"], "folo-n.folo": "incomplete"}},
        ]
        for changes in invalid:
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                check_matched_run({**run, **changes})

    def test_reject_substituted_checkpoints_and_unphysical_cpu_time(self):
        for filename in published()["sha256"]:
            run = published()
            run["sha256"][filename] = "0" * 64
            with self.subTest(filename=filename), self.assertRaisesRegex(ValueError, "checkpoints"):
                check_matched_run(run)
        for invalid in (0, 1.5, 50):
            run = published()
            run["telemetry"][0]["cpu_cores_busy"][CASES[0]]["ours"] = invalid
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, "predictor CPU time"):
                check_matched_run(run)

    def test_reject_stale_summary_and_invalid_telemetry(self):
        run = published()
        case = CASES[0]
        run["measurements"][case]["median_ms"] += 1
        with self.assertRaisesRegex(ValueError, "incorrect summary"):
            check_matched_run(run)
        run = published()
        run["telemetry"][0]["cpu_cores_busy"][case]["others"] = float("nan")
        with self.assertRaisesRegex(ValueError, "invalid CPU load"):
            check_matched_run(run)

    def test_reject_a_contended_block_and_large_changes_in_round_medians(self):
        run = published()
        case = CASES[0]
        run["telemetry"][0]["cpu_cores_busy"][case]["monitored_others"] = 0.41
        with self.assertRaisesRegex(ValueError, "background CPU"):
            check_matched_run(run)
        run = published()
        record = run["measurements"][case]
        record["round_ns"][0] = [v * 2 for v in record["round_ns"][0]]
        blocks = [{"ns": t, "boxes": b} for t, b in zip(record["round_ns"], record["round_boxes"], strict=True)]
        run["measurements"][case] = summarize(blocks, 64)
        with self.assertRaisesRegex(ValueError, "round medians"):
            check_matched_run(run)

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
