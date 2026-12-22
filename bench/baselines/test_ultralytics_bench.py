"""CPU-only tests for ultralytics_bench.py bookkeeping."""

from __future__ import annotations

import os
import subprocess
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ultralytics_bench as ub  # noqa: E402


class StatsTest(unittest.TestCase):
    def test_percentile_and_summarize(self):
        ms = [float(i) for i in range(1, 11)]
        self.assertEqual((ub.percentile(ms, 0.9), ub.percentile(ms, 0.0), ub.percentile(ms, 1.0)), (9.0, 1.0, 10.0))
        r = ub.summarize(list(reversed(ms)), batch=4)
        self.assertEqual((r["median_ms"], r["p90_ms"], r["min_ms"], r["iters"]), (5.5, 9.0, 1.0, 10))
        self.assertAlmostEqual(r["images_per_s_at_median"], 4 * 1000 / 5.5, places=2)

    def test_quiet_pinned_run_checks_the_busiest_sibling(self):
        cpu = mock.Mock(cpu_percent=mock.Mock(return_value=[70.0, 1.0, 6.0, 0.0]))
        with mock.patch.dict(sys.modules, {"psutil": cpu}):
            self.assertEqual(ub.wait_for_quiet_cpu(0, below_pct=5, cpus=[1, 2]), 6.0)
            cpu.cpu_percent.assert_called_once_with(interval=1.0, percpu=True)

    def test_matched_measurement_requires_both_process_counters(self):
        class MissingCounter(Exception):
            pass

        for failed in (0, 1):
            processes = [mock.Mock(), mock.Mock()]
            for process in processes:
                process.cpu_times.return_value = mock.Mock(user=1.0, system=0.0)
            processes[failed].cpu_times.side_effect = MissingCounter
            psutil = mock.Mock(Error=MissingCounter, Process=mock.Mock(side_effect=processes))
            with self.subTest(failed=failed), mock.patch.dict(sys.modules, {"psutil": psutil}):
                with self.assertRaises(MissingCounter):
                    ub.cpu_snapshot(worker_pid=123, cpus=[14, 15])

    def test_cpu_cores_busy(self):
        a, b = (0.0, 100.0, 10.0), (2.0, 120.0, 14.0)
        self.assertEqual(ub.cpu_cores_busy(a, b), {"ours": 2.0, "others": 8.0})
        monitored = ub.cpu_cores_busy((*a, 31.0), (*b, 35.25))
        self.assertEqual(monitored, {"ours": 2.0, "others": 8.0, "monitored_others": 0.12})
        self.assertEqual(ub.cpu_cores_busy(a, (2.0, 101.0, 14.0))["others"], 0.0)


class TrainingSummaryTest(unittest.TestCase):
    def _epochs(self, sizes_per_epoch, dt=0.1):
        stamps, counts, wall, cpu, t = {}, {}, {}, {}, 0.0
        for e, sizes in enumerate(sizes_per_epoch):
            end = t + dt * len(sizes)
            stamps[e] = [t] + [t + dt * (i + 1) for i in range(len(sizes))]
            counts[e], wall[e], cpu[e] = list(sizes), [t, end], [(t, 0.0, 0.0), (end, 0.0, 0.0)]
            t = end
        return stamps, counts, wall, cpu

    def test_partial_last_batch_counts_real_images(self):
        sizes = [16] * 8 + [1]
        out = ub.summarize_training(*self._epochs([sizes, sizes]))
        last = out["epochs"][-1]
        self.assertEqual(last["images"], 129)
        self.assertAlmostEqual(last["images_per_s"], 129 / 0.9, places=1)
        self.assertEqual(out["steady_batches"], 9 - 5 + 9)

    def test_mismatched_counts_raise(self):
        stamps, counts, wall, cpu = self._epochs([[16] * 4])
        counts[0].pop()
        with self.assertRaises(ValueError):
            ub.summarize_training(stamps, counts, wall, cpu)


class ContentionTest(unittest.TestCase):
    def _run(self, returncode=0, stdout="", exc=None):
        def fake_run(*a, **k):
            if exc:
                raise exc
            return subprocess.CompletedProcess(a, returncode, stdout=stdout, stderr="")

        with (
            mock.patch.object(ub.sys, "platform", "win32"),
            mock.patch.object(ub.subprocess, "run", fake_run),
            mock.patch.object(ub, "proc_label", lambda pid: f"pid {pid}"),
        ):
            return ub.foreign_gpu_load()

    def test_query_failure_is_unknown_not_quiet(self):
        self.assertIsNone(self._run(returncode=1))
        self.assertIsNone(self._run(exc=subprocess.TimeoutExpired("powershell", 30)))
        self.assertIsNone(self._run(exc=FileNotFoundError("powershell")))
        self.assertEqual(self._run(stdout=""), {})

    def test_parse_sums_engines_and_excludes_ours(self):
        out = "\n".join([
            "pid_1234_luid_0x0_0x1_phys_0_eng_0_engtype_3d 4.0",
            "pid_1234_luid_0x0_0x1_phys_0_eng_1_engtype_compute_0 3,5",
            f"pid_{os.getpid()}_luid_0x0_0x1_phys_0_eng_0_engtype_3d 90.0",
            "pid_4_luid_0x0_0x1_phys_0_eng_10_engtype_copy 30.0",
            "pid_77_luid_0x0_0x1_phys_0_eng_0_engtype_3d 1.0",
        ])
        self.assertEqual(self._run(stdout=out), {"pid 1234": 7.5})

    def test_tag_counts_only_successful_samples(self):
        w, now = ub.ContentionWatch(), ub.time.perf_counter()
        w.window_start = now - 10
        w.samples = [(now - 9, now - 8, {}), (now - 7, now - 6, None), (now - 5, now - 4, {"pid 9": 50.0})]
        row = w.tag({})
        self.assertEqual((row["contention_samples"], row["contention_errors"], row["other_gpu_load_pct"]), (2, 1, {"pid 9": 50.0}))
        self.assertEqual(w.tag({})["contention_samples"], 0)

    def test_cpu_check_counts_sample_time_against_wait_budget(self):
        elapsed = 0.0

        def advance(interval):
            nonlocal elapsed
            elapsed += interval
            return 60.0

        with (
            mock.patch.dict(sys.modules, {"psutil": mock.Mock(cpu_percent=advance)}),
            mock.patch.object(ub.time, "perf_counter", lambda: elapsed),
            mock.patch.object(ub.time, "sleep", advance),
        ):
            self.assertEqual(ub.wait_for_quiet_cpu(3.5), 60)
            self.assertEqual(elapsed, 3.5)

    def test_cpu_check_does_not_replace_busy_load_with_a_sub_tick_sample(self):
        elapsed = 0.0

        def advance(seconds):
            nonlocal elapsed
            elapsed += seconds

        def sample(interval):
            advance(interval)
            return 60.0 if interval >= 0.5 else 0.0

        with (
            mock.patch.dict(sys.modules, {"psutil": mock.Mock(cpu_percent=sample)}),
            mock.patch.object(ub.time, "perf_counter", lambda: elapsed),
            mock.patch.object(ub.time, "sleep", advance),
        ):
            self.assertEqual(ub.wait_for_quiet_cpu(3.001), 60.0)
            self.assertEqual(elapsed, 3)
            with self.assertRaises(ValueError):
                ub.wait_for_quiet_cpu(0.001)

    def test_quiet_check_respects_a_short_wait_budget(self):
        elapsed = 0.0

        def advance(seconds):
            nonlocal elapsed
            elapsed += seconds

        def busy(budget):
            self.assertEqual(budget, 2)
            advance(0.5)
            return {"pid 9": 10.0}

        with (
            mock.patch.object(ub.time, "perf_counter", lambda: elapsed),
            mock.patch.object(ub.time, "sleep", advance),
            mock.patch.object(ub, "foreign_gpu_load", side_effect=busy) as query,
        ):
            self.assertEqual(ub.wait_for_quiet_gpu(2), {"pid 9": 10.0})
            query.assert_called_once()
            self.assertEqual(elapsed, 2)

    def test_timeout_reaches_the_gpu_query(self):
        with mock.patch.object(ub.subprocess, "run", side_effect=subprocess.TimeoutExpired("query", 0.25)) as query:
            self.assertIsNone(ub.foreign_gpu_load(0.25))
            self.assertEqual(query.call_args.kwargs["timeout"], 0.25)

    def test_wait_gives_up_on_repeated_query_failure(self):
        with mock.patch.object(ub, "foreign_gpu_load", lambda budget: None), mock.patch.object(ub.time, "sleep", lambda s: None):
            self.assertIsNone(ub.wait_for_quiet_gpu(max_wait_s=60))
        with mock.patch.object(ub, "foreign_gpu_load", lambda budget: {}):
            self.assertEqual(ub.wait_for_quiet_gpu(max_wait_s=60), {})


if __name__ == "__main__":
    unittest.main()
