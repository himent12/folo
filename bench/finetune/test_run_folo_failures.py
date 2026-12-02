"""Partial-failure tests for run_folo.py: late commits, shutdown in flight, failed listing, work-dir lock."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import sys
import threading
import time
import unittest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE)] if str(HERE) not in sys.path else []

import common  # noqa: E402
from fake_folo import KEY, OTHER, Case, identity  # noqa: E402
import run_folo  # noqa: E402
import run_state  # noqa: E402


def until(cond, timeout_s=5.0):
    deadline = time.monotonic() + timeout_s
    while not cond():
        if time.monotonic() > deadline:
            raise AssertionError("timed out waiting")
        time.sleep(0.01)


class LateCommits(Case):
    def test_a_retry_that_succeeds_after_a_late_commit_is_reconciled_at_once(self):
        m = self.matrix()
        self.server.late = 1
        name, fp, spec = identity(m)
        run = m.launch(KEY, name, fp, spec)
        late = next(r for r in self.server.runs if r["id"] != run["id"])
        self.assertEqual((self.server.posts, [r["id"] for r in self.server.live(name)], self.server.stops, m.discarded, m.active),
                         (2, [run["id"]], [late["id"]], {late["id"]: KEY.stem}, {run["id"]: KEY.stem}))

    def test_a_post_that_commits_after_every_lookup_is_stopped_by_the_next_reconciliation_and_charged(self):
        m = self.matrix(budget_usd=1.0)
        self.server.late, self.server.late_commits_on_post = 1, False
        name, fp, spec = identity(m)
        run = m.launch(KEY, name, fp, spec)
        self.assertEqual(self.server.stops, [])
        (late,) = self.server.commit_late(cost=0.04)
        self.assertEqual((m.reconcile(), [r["id"] for r in self.server.live(name)], self.server.stops),
                         ([late["id"]], [run["id"]], [late["id"]]))
        self.assertAlmostEqual(m.spent_usd(), 0.04)
        self.assertEqual(m.reconcile(), [])
        m.close()
        self.assertEqual(m.clean_up(), [])
        self.assertIn(f"ci_{late['id']}", self.server.deleted)

    def test_reconciliation_leaves_creations_in_flight_and_runs_it_does_not_track_yet_alone(self):
        m = self.matrix()
        name, _, _ = identity(m)
        resumable = self.server.add_run(identity(m, OTHER)[0])
        self.server.add_run(name)
        self.server.add_run(name)
        m.inflight[name] = KEY.stem
        self.assertEqual((m.reconcile(), self.server.stops), ([], []))
        del m.inflight[name]
        self.assertEqual((len(m.reconcile()), self.server.run(resumable["id"])["status"]), (1, "running"))

    def test_a_late_repeat_of_a_run_that_already_ended_is_stopped(self):
        m = self.matrix()
        name, fp, spec = identity(m)
        run = m.launch(KEY, name, fp, spec)
        self.server.run(run["id"])["status"] = "completed"
        self.server.run(run["id"])["cloud"]["phase"] = "released"
        late = self.server.add_run(name)
        m.close()
        self.assertEqual((m.clean_up(), self.server.stops), ([], [late["id"]]))

    def test_a_late_repeat_that_ended_before_it_was_found_is_charged_without_a_stop(self):
        for last_pass in ("reconcile", "clean_up"):
            with self.subTest(last_pass):
                m = self.matrix(last_pass, server=type(self.server)(), budget_usd=1.0)
                server = m.api
                name, fp, spec = identity(m)
                run = m.launch(KEY, name, fp, spec)
                late = server.add_run(name, status="failed", cost=0.04)
                if last_pass == "reconcile":
                    self.assertEqual(m.reconcile(), [])
                else:
                    server.run(run["id"])["status"] = "completed"
                    server.run(run["id"])["cloud"]["phase"] = "released"
                    m.close()
                    self.assertEqual(m.clean_up(), [])
                self.assertEqual(server.stops, [])
                self.assertAlmostEqual(m.spent[late["id"]], 0.04)
                self.assertNotIn(run["id"], m.discarded)


class Shutdown(Case):
    def setUp(self):
        super().setUp()
        self.gate = threading.Event()
        self.server.create_gate = self.gate
        self.pool = ThreadPoolExecutor(max_workers=2)
        self.addCleanup(self.pool.shutdown, wait=True)
        self.addCleanup(self.gate.set)

    def test_clean_up_waits_for_a_launch_in_flight_and_then_stops_it(self):
        m = self.matrix()
        fut = self.pool.submit(m.launch, KEY, *identity(m))
        until(lambda: m.inflight)
        m.close()
        threading.Timer(0.3, self.gate.set).start()
        m.settle([fut], timeout_s=5)
        self.assertEqual(m.clean_up(), [])
        (run,) = self.server.runs
        self.assertEqual((self.server.stops, self.server.deleted), ([run["id"]], [f"ci_{run['id']}"]))

    def test_a_launch_that_never_returns_is_reported_as_an_unresolved_creation(self):
        m = self.matrix()
        name, fp, spec = identity(m)
        fut = self.pool.submit(m.launch, KEY, name, fp, spec)
        until(lambda: m.inflight)
        m.close()
        self.assertFalse(m.settle([fut], timeout_s=0.2))
        problems = m.clean_up()
        m.release()
        with self.assertRaises(SystemExit):
            self.matrix()
        self.gate.set()
        fut.result(timeout=10)
        m.unsettled = False
        self.assertTrue(any(name in p and "unresolved" in p for p in problems), problems)
        self.assertEqual(run_folo.finish(m, [], {}, problems), 1)
        self.assertIn(name, "\n".join(m.logged))

    def test_settling_does_not_wait_for_futures_the_pool_cancelled(self):
        m, pool, release = self.matrix(), ThreadPoolExecutor(max_workers=1), threading.Event()
        busy, queued = pool.submit(release.wait), pool.submit(lambda: None)
        pool.shutdown(wait=False, cancel_futures=True)
        release.set()
        t0 = time.monotonic()
        self.assertTrue(m.settle([busy, queued], timeout_s=30))
        self.assertLess(time.monotonic() - t0, 10)
        self.assertTrue(queued.cancelled())
        self.assertFalse(m.unsettled)

    def test_nothing_is_submitted_after_close(self):
        m = self.matrix()
        m.close()
        with self.assertRaises(KeyboardInterrupt):
            m.launch(KEY, *identity(m))
        self.assertEqual((self.server.posts, m.reserved, m.inflight), (0, {}, {}))


class Discovery(Case):
    def test_a_failed_listing_leaves_creation_intents_unconfirmed(self):
        m = self.matrix()
        name, fp, spec = identity(m)
        m.state.set_intent(KEY.stem, name, fp, spec)
        self.server.add_run(name)
        self.server.list_fails = True
        m.close()
        problems = m.clean_up()
        self.assertTrue(any("could not list the server's runs" in p for p in problems), problems)
        self.assertTrue(any(name in p and "unconfirmed" in p for p in problems), problems)
        self.assertEqual(run_folo.finish(m, [], {}, problems), 1)
        text = "\n".join(m.logged)
        self.assertIn("folo cloud instances --data-dir", text)
        self.assertIn(name, text)

    def test_persisted_run_ids_are_stopped_one_by_one_when_the_listing_fails(self):
        m = self.matrix()
        name, fp, spec = identity(m)
        m.state.set_intent(KEY.stem, name, fp, spec)
        run = self.server.add_run(name)
        m.state.set_run(KEY.stem, run["id"])
        m.release()
        m = self.matrix()
        self.server.list_fails = True
        m.close()
        problems = m.clean_up()
        self.assertEqual(self.server.stops, [run["id"]])
        self.assertIn(f"ci_{run['id']}", self.server.deleted)
        self.assertTrue(any("could not list the server's runs" in p for p in problems), problems)

    def test_an_intent_the_listing_does_not_show_is_confirmed_absent(self):
        m = self.matrix()
        m.state.set_intent(KEY.stem, *identity(m))
        m.close()
        self.assertEqual(m.clean_up(), [])


LOCKER = (
    'import sys; from pathlib import Path; sys.path.insert(0, sys.argv[1]); import run_state\n'
    'handle = run_state.lock_work_dir(Path(sys.argv[2])); print("locked", flush=True); sys.stdin.read()\n'
)


class WorkDirLock(Case):
    def test_a_second_runner_on_the_same_work_dir_is_refused(self):
        a = self.matrix("a")
        with self.assertRaises(SystemExit) as e:
            self.matrix("a")
        self.assertIn(run_state.LOCK_NAME, str(e.exception))
        a.release()
        self.matrix("a")

    def test_a_runner_in_another_process_holds_the_work_dir_until_it_ends(self):
        work = self.root / "a"
        work.mkdir()
        for end in ("exit", "kill"):
            child = subprocess.Popen([sys.executable, "-c", LOCKER, str(HERE), str(work)],
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
            self.assertEqual(child.stdout.readline().strip(), "locked")
            with self.assertRaises(SystemExit):
                run_state.lock_work_dir(work)
            child.stdin.close() if end == "exit" else child.kill()
            child.wait(10)
            child.stdout.close()
            if child.stdin and not child.stdin.closed:
                child.stdin.close()
            deadline = time.monotonic() + 5
            while True:
                try:
                    run_state.lock_work_dir(work).close()
                    break
                except SystemExit:
                    if time.monotonic() > deadline:
                        raise
                    time.sleep(0.05)

    def test_json_files_are_written_through_unique_temporary_files(self):
        path, seen, real = self.root / "state.json", [], common.os.replace
        common.os.replace = lambda s, d: (seen.append(Path(s).name), real(s, d))
        try:
            common.write_json_atomic(path, {"a": 1})
            common.write_json_atomic(path, {"a": 2})
        finally:
            common.os.replace = real
        self.assertEqual((len(set(seen)), sorted(p.name for p in self.root.iterdir()), path.read_text()),
                         (2, ["state.json"], '{\n  "a": 2\n}\n'))
        self.assertNotIn("state.json.tmp", seen)


if __name__ == "__main__":
    unittest.main()
