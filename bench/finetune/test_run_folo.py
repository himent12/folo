"""run_folo.py tests against fake_folo.FakeServer: ownership, creation, budget, clean-up, finish."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock

sys.path[:0] = [p for p in (str(Path(__file__).resolve().parent),) if p not in sys.path]

import common  # noqa: E402
from fake_folo import KEY, OTHER, Case, identity  # noqa: E402
import folo_api  # noqa: E402
from folo_api import ApiError, TransportError  # noqa: E402
import run_folo  # noqa: E402
import run_state  # noqa: E402


class Owners(Case):
    def test_replacing_published_weights_prevents_reuse_of_stale_scores(self):
        m = self.matrix("a")
        m.api = MagicMock(base="http://server")
        m.api.get.return_value = {"models": [{"id": model_id, "name": "folo-n", "arch": "folo-n"}
                                             for model_id in ("m_another", "folo-n")]}
        m.api.s.get.return_value.__enter__.return_value.iter_content.return_value = [b"curr", b"ent"]
        key = common.RunKey("folo", "folo-n", "bccd", "pretrained", 0)
        weights = {"name": "folo-n", "sha256": hashlib.sha256(b"current").hexdigest()}
        self.assertEqual(m.base_model()["sha256"], weights["sha256"])
        m.api.s.get.assert_called_once_with("http://server/api/models/folo-n/weights", stream=True, timeout=600)
        versions = {"run_fingerprint": run_state.fingerprint(m.run_spec(key))}
        for prior in (None, {**weights, "name": "retired"}, {**weights, "sha256": "ab" * 32}):
            common.write_json_atomic(key.result_path(m.results), common.result_record(key, metrics={"ap": 0.5}, weights=prior, versions=versions))
            with self.assertRaisesRegex(SystemExit, "fresh --results"):
                run_folo.run_matrix(m, [key])
        common.write_json_atomic(key.result_path(m.results), common.result_record(key, metrics={"ap": 0.5}, weights=weights, versions=versions))
        run_folo.check_results(m, [key])

    def test_scratch_results_require_the_same_run_fingerprint(self):
        m = self.matrix("a")
        rec = common.result_record(KEY, metrics={"ap": 0.5}, epochs_planned=100)
        common.write_json_atomic(KEY.result_path(m.results), rec)
        with self.assertRaisesRegex(SystemExit, "fresh --results"):
            run_folo.check_results(m, [KEY])
        rec["versions"] = {"run_fingerprint": run_state.fingerprint(m.run_spec(KEY))}
        common.write_json_atomic(KEY.result_path(m.results), rec)
        run_folo.check_results(m, [KEY])
        m.args.epochs = 2
        with self.assertRaisesRegex(SystemExit, "fresh --results"):
            run_folo.check_results(m, [KEY])

    def test_small_public_name_and_architecture_are_distinct(self):
        m = self.matrix("a", weights="folo-s", arch="folo-s", compute=None, device="cpu")
        m.api = MagicMock(base="http://server")
        m.api.get.return_value = {"models": [{"id": "folo-s", "name": "folo-s", "arch": "folo-s", "arch_name": "folo2-s"}]}
        with self.assertRaisesRegex(SystemExit, "--arch folo2-s"):
            m.base_model()
        m.args.arch = None
        arch = m.base_model()["arch_name"]
        for variant in ("scratch", "pretrained"):
            key = common.RunKey("folo", arch, "bccd", variant, 0)
            self.assertEqual(run_folo.train_config(key, "ds_1", m.args, None, "ft-a")["arch"], "folo2-s")
            self.assertTrue(key.stem.startswith("folo2-s-"))

    def test_the_owner_id_is_on_disk_before_anything_is_submitted(self):
        m = self.matrix("a")
        state = json.loads((self.root / "a" / "state.json").read_text())
        self.assertEqual((state["version"], state["owner"], self.server.posts), (2, m.state.owner, 0))
        name, fp, _ = identity(m)
        m.release()
        self.assertEqual(self.matrix("a").state.owner, m.state.owner)
        self.assertTrue(name.startswith(f"ft-{KEY.stem}-{m.state.owner}-{fp[:12]}"))
        self.assertTrue(run_state.owned(name, m.state.owner))
        self.assertFalse(run_state.owned(name, "0123456789"))

    def test_two_matrices_with_the_same_datasets_and_seeds_do_not_adopt_each_others_runs(self):
        a, b = self.matrix("a"), self.matrix("b")
        name_a, fp_a, spec_a = identity(a)
        run_a = a.launch(KEY, name_a, fp_a, spec_a)
        name_b, fp_b, spec_b = identity(b)
        self.assertEqual(fp_a, fp_b)
        self.assertNotEqual(name_a, name_b)
        self.assertIsNone(b.resume(KEY, name_b, fp_b, spec_b))
        run_b = b.launch(KEY, name_b, fp_b, spec_b)
        self.assertNotEqual(run_a["id"], run_b["id"])
        a.release()
        self.assertEqual(self.matrix("a").resume(KEY, name_a, fp_a, spec_a)["id"], run_a["id"])
        b.close()
        self.assertEqual((b.clean_up(), self.server.stops, self.server.deleted, self.server.run(run_a["id"])["status"]),
                         ([], [run_b["id"]], [f"ci_{run_b['id']}"], "running"))

    def test_a_run_of_another_configuration_is_refused_not_adopted(self):
        m = self.matrix("a")
        name, fp, spec = identity(m)
        run = m.launch(KEY, name, fp, spec)
        m.release()
        m2 = self.matrix("a", epochs=50)
        name2, fp2, spec2 = identity(m2)
        self.assertNotEqual(fp2, fp)
        with self.assertRaises(RuntimeError) as e:
            m2.resume(KEY, name2, fp2, spec2)
        for part in (run["id"], name, name2, "'epochs': [100, 50]"):
            self.assertIn(part, str(e.exception))
        m2.release()
        m3 = self.matrix("a")
        m3.base = {"id": "m_9", "sha256": "cd" * 32}
        pre = common.RunKey("folo", "folo-n", "bccd", "pretrained", 0)
        m3.launch(pre, *identity(m3, pre))
        m3.release()
        m4 = self.matrix("a")
        m4.base = {"id": "m_10", "sha256": "ef" * 32}
        with self.assertRaises(RuntimeError):
            m4.resume(pre, *identity(m4, pre))
        m4.api.post(f"/api/runs/{run['id']}/stop")
        self.assertIsNone(m4.resume(KEY, name2, fp2, spec2))

    def test_a_state_file_of_the_older_runner_is_not_adopted(self):
        (self.root / "a").mkdir()
        (self.root / "a" / "state.json").write_text(json.dumps({KEY.stem: "run_old"}))
        m = self.matrix("a")
        self.assertEqual(json.loads((self.root / "a" / "state.json").read_text())["legacy"], {KEY.stem: "run_old"})
        with self.assertRaises(RuntimeError) as e:
            m.resume(KEY, *identity(m))
        self.assertIn("run_old", str(e.exception))
        self.assertIsNone(m.resume(OTHER, *identity(m, OTHER)))


class Creation(Case):
    def setUp(self):
        super().setUp()
        self.m = self.matrix("a")

    def test_a_lost_answer_is_looked_up_by_name_not_posted_again(self):
        self.server.lose = 1
        run = self.m.launch(KEY, *identity(self.m))
        self.assertEqual((self.server.posts, [r["id"] for r in self.server.runs], self.m.state.run_id(KEY.stem), self.m.active),
                         (1, [run["id"]], run["id"], {run["id"]: KEY.stem}))

    def test_the_intent_is_in_state_before_the_post(self):
        name, fp, spec = identity(self.m)
        seen, real = [], self.server.call

        def spy(method, path, body=None, **kw):
            if path == "/api/runs" and method == "POST":
                seen.append(json.loads((self.root / "a" / "state.json").read_text())["runs"][KEY.stem])
            return real(method, path, body, **kw)

        self.server.call = spy
        self.m.launch(KEY, name, fp, spec)
        self.assertEqual(seen, [{"name": name, "fingerprint": fp, "config": spec, "run_id": None}])

    def test_a_5xx_that_created_nothing_is_sent_again_once(self):
        self.server.fail_create_5xx = 1
        run = self.m.launch(KEY, *identity(self.m))
        self.assertEqual((self.server.posts, [r["id"] for r in self.server.runs]), (2, [run["id"]]))

    def test_a_refusal_is_not_retried(self):
        real = self.server.call
        self.server.call = lambda m, p, b=None, **kw: (_ for _ in ()).throw(ApiError(400, '{"error":{"code":"invalid_config"}}')) if (m, p) == ("POST", "/api/runs") else real(m, p, b, **kw)
        with self.assertRaises(ApiError):
            self.m.launch(KEY, *identity(self.m))
        self.assertEqual((self.m.reserved, self.m.inflight), ({}, {}))

    def test_repeats_of_one_name_keep_one_and_stop_the_others(self):
        name, fp, spec = identity(self.m)
        first, second = self.server.add_run(name), self.server.add_run(name)
        self.server.add_run(name, status="failed")
        self.m.state.set_intent(KEY.stem, name, fp, spec)
        kept = self.m.resume(KEY, name, fp, spec)
        self.assertEqual((kept["id"], self.server.stops, self.m.discarded), (first["id"], [second["id"]], {second["id"]: KEY.stem}))
        self.m.close()
        self.assertEqual(self.m.clean_up(), [])
        self.assertIn(f"ci_{second['id']}", self.server.deleted)

    def test_the_api_sends_a_creation_once(self):
        class Session:
            def __init__(self, answers):
                self.answers, self.n = list(answers), 0
            def request(self, *a, **kw):
                self.n += 1
                x = self.answers.pop(0)
                if isinstance(x, Exception):
                    raise x
                return x

        ans = lambda st: SimpleNamespace(status_code=st, content=b"{}", text="{}", json=lambda: {})
        api = folo_api.Api.__new__(folo_api.Api)
        api.base, api.timeout_s, api.sleep = "http://x", 1, lambda s: None
        api.s = Session([OSError("reset")] * 5)
        with self.assertRaises(TransportError):
            api.call("POST", "/api/runs", {}, retries=1)
        self.assertEqual(api.s.n, 1)
        api.s = Session([ans(503)] * 3)
        with self.assertRaises(ApiError) as e:
            api.call("GET", "/api/runs", retries=3)
        self.assertEqual((api.s.n, e.exception.status, folo_api.ambiguous(e.exception)), (3, 503, True))
        api.s = Session([OSError("reset"), ans(200)])
        self.assertEqual((api.call("GET", "/api/runs"), folo_api.ambiguous(ApiError(409, ""))), ({}, False))


class Budget(Case):
    def test_a_reservation_holds_its_share_until_it_is_a_run_or_released(self):
        m = self.matrix("a", budget_usd=0.15, run_cost_usd=0.15)
        self.assertTrue(m.reserve(KEY.stem))
        self.assertFalse(m.reserve(OTHER.stem))
        m.register("run_x", KEY.stem, "ft-x")
        self.assertEqual(m.reserved, {})
        self.assertFalse(m.reserve(OTHER.stem))
        m.active.clear()
        self.assertTrue(m.reserve(OTHER.stem))
        m.release_reservation(OTHER.stem)
        self.assertEqual(m.reserved, {})

    def test_two_launches_side_by_side_cannot_both_pass_a_budget_for_one(self):
        m = self.matrix("a", budget_usd=0.15, run_cost_usd=0.15)
        self.server.create_delay_s, out, go = 0.2, {}, threading.Barrier(2)
        threads = [threading.Thread(target=lambda k=k: (go.wait(), out.__setitem__(k.stem, m.launch(k, *identity(m, k))))) for k in (KEY, OTHER)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual((self.server.posts, sorted(v is None for v in out.values())), (1, [False, True]))


class Cleanup(Case):
    def setUp(self):
        super().setUp()
        self.m = self.matrix("a")

    def two_runs(self):
        return self.m.launch(KEY, *identity(self.m))["id"], self.m.launch(OTHER, *identity(self.m, OTHER))["id"]

    def test_no_answer_on_the_first_stop_still_stops_the_others_and_reaps(self):
        r1, r2 = self.two_runs()
        self.server.fail_stop[r1] = 1
        self.m.close()
        self.assertEqual((self.m.clean_up(), sorted(self.server.stops), sorted(self.server.deleted)),
                         ([], sorted([r1, r2]), sorted([f"ci_{r1}", f"ci_{r2}"])))

    def test_what_cannot_be_confirmed_is_listed_and_exits_non_zero(self):
        r1, r2 = self.two_runs()
        self.server.fail_stop[r1] = -1
        self.server.fail_get.add(r1)
        self.m.close()
        problems = self.m.clean_up(wait_s=0.2, poll_s=0.05)
        self.assertEqual((self.server.stops, len(problems)), ([r2], 1))
        self.assertIn(f"ci_{r2}", self.server.deleted)
        self.assertIn(f"ci_{r1}", self.server.deleted)
        self.assertIn(r1, problems[0])
        self.assertIn("no answer", problems[0])
        self.assertEqual(run_folo.finish(self.m, [], {}, problems), 1)
        text = "\n".join(self.m.logged)
        for s in ("NOT CONFIRMED STOPPED", "folo cloud instances --data-dir D:/fake-data", "folo cloud terminate <instance id>"):
            self.assertIn(s, text)

    def test_runs_of_this_owner_on_the_server_are_stopped_even_if_this_process_lost_them(self):
        name, fp, spec = identity(self.m)
        self.m.state.set_intent(KEY.stem, name, fp, spec)
        lost = self.server.add_run(name)
        self.m.release()
        mine = self.matrix("a")
        mine.close()
        self.assertEqual((mine.clean_up(), self.server.stops), ([], [lost["id"]]))

    def test_an_unreachable_instance_list_is_a_problem(self):
        self.two_runs()
        real = self.server.call
        self.server.call = lambda m, p, b=None, **kw: (_ for _ in ()).throw(TransportError("no answer")) if p == "/api/cloud/instances" else real(m, p, b, **kw)
        self.m.close()
        problems = self.m.clean_up()
        self.assertEqual(len(problems), 1)
        self.assertIn("could not list the cloud instances", problems[0])


class Finish(Case):
    def test_a_run_without_a_result_file_is_a_failure(self):
        m = self.matrix("a")
        outcome = {KEY.stem: "error: No module named 'numpy'", OTHER.stem: "completed"}
        common.write_json_atomic(OTHER.result_path(m.results), {"version": 1})
        self.assertEqual(run_folo.finish(m, [KEY, OTHER], outcome, []), 1)
        line = next(x for x in m.logged if x.startswith("FAILED"))
        self.assertIn("1 of 2 runs have no result", line)
        self.assertIn(f"{KEY.stem}: error: No module named 'numpy'", line)
        common.write_json_atomic(KEY.result_path(m.results), {"version": 1})
        self.assertEqual(run_folo.finish(m, [KEY, OTHER], outcome, []), 0)


if __name__ == "__main__":
    unittest.main()
