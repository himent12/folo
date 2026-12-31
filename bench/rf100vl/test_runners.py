"""runners.py against a stand-in folo (fake_folo.py): no GPU, network or pycocotools."""

from __future__ import annotations

import ast, contextlib, gzip, io, json, re, shutil, sys, unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

_HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(p) for p in (_HERE, _HERE.parent) if str(p) not in sys.path]

from _common import read_json, sha256_file, write_json  # noqa: E402
from _test_support import TempDirCase  # noqa: E402
import fake_folo, runners, suite as suites, variants as variant_file  # noqa: E402

VARIANTS = {
    "format": 1,
    "base": {"epochs": 4, "imgsz": 640, "batch": 16, "seed": 0, "max_det": 500, "train": ["--amp"], "val": []},
    "variants": {
        "s": {"weights": "folo-s"},
        "s-slow": {"weights": "folo-s", "train": ["--lr0", "0.001"]},
        "s-fast": {"from": "s", "val": ["--preset", "fast"]},
        "s-lora": {"weights": "folo-s", "train": ["--lora-rank", "16"]},
        "own": {"weights": "own.folo"},
    },
}


def toy_truth(images: int = 3, boxes: int = 2) -> dict:
    """A COCO file with `boxes` separate 40 px squares in each image, of classes cat and dog in turn."""
    return {
        "images": [{"id": i, "file_name": f"{i}.jpg", "width": 640, "height": 640} for i in range(images)],
        "annotations": [{"id": i * boxes + b + 1, "image_id": i, "category_id": b % 2, "bbox": [10 + 60 * (b % 10), 10 + 60 * (b // 10), 40, 40], "area": 1600, "iscrowd": 0} for i in range(images) for b in range(boxes)],
        "categories": [{"id": 0, "name": "cat"}, {"id": 1, "name": "dog"}],
    }


def toy_suite(root: Path, names: dict[str, str]) -> suites.Suite:
    """Datasets on disk as RF100-VL lays them out, and a manifest that describes them. `names` maps name to domain."""
    datasets = {}
    for name, domain in names.items():
        for split in suites.SPLITS:
            write_json(root / name / split / suites.TRUTH, toy_truth())
            for i in range(3):
                (root / name / split / f"{i}.jpg").write_bytes(b"")
        datasets[name] = suites.Dataset(name=name, domain=domain, version=1, classes=2, bytes=1, sha256=name * 4, images=(3, 3, 3), boxes=(6, 6, 6),
                                        truth_sha256=sha256_file(root / name / "test" / suites.TRUTH), small=0.0, max_per_class=1, twins=0.0)
    return suites.Suite("https://example.invalid", "rev", datasets, tuple(names))


def toy_score(gt: dict, boxes: list[dict], *, imgsz: int = 640) -> dict:
    ap = len(boxes) / len(gt["annotations"])
    return {"metrics": {"ap": ap, "ap50": ap}, "coco100": {"ap": ap}}


class RunnerCase(TempDirCase):
    def setUp(self) -> None:
        super().setUp()
        self.data, self.out = self.root / "data", self.root / "out"
        self.suite = toy_suite(self.data, {"alpha": "Aerial", "beta": "Sport"})
        write_json(self.root / "variants.json", VARIANTS)
        fake_folo.FAKE.clear()
        fake_folo.FAKE.update(home=str(self.root), ap=lambda gt, boxes: toy_score(gt, boxes)["coco100"]["ap"])
        for target, value in ((runners.suites, {"load_suite": lambda: self.suite}), (runners, {"run_logged": fake_folo.run_logged}), (runners.Folo, {"_run": fake_folo.ask}),
                              (runners.scoring, {"score": toy_score, "require": lambda: None}), (runners.signal, {"signal": lambda *_: None})):
            patch = mock.patch.multiple(target, **value)
            patch.start(); self.addCleanup(patch.stop)

    def run_main(self, *args: str, variants: str = "s", datasets: str = "alpha", sweep: bool = True) -> tuple[int, str]:
        """The exit code and output of one call. The list of folo calls starts anew."""
        fake_folo.FAKE["calls"] = []
        said = io.StringIO()
        with contextlib.redirect_stdout(said), contextlib.redirect_stderr(said):
            code = runners.main(["--data", str(self.data), "--out", str(self.out), "--variants-file", str(self.root / "variants.json"), f"--variants={variants}", f"--datasets={datasets}", *(["--sweep"] if sweep else []), *args])
        return code, said.getvalue()

    def calls(self, command: str) -> list[list[str]]:
        return [c for c in fake_folo.FAKE["calls"] if c[0] == command]

    def result(self, variant: str = "s", dataset: str = "alpha") -> dict:
        return read_json(self.out / variant / dataset / "result.json")


class Runs(RunnerCase):
    def test_a_job_trains_once_tests_the_held_out_split_once_and_is_then_skipped(self) -> None:
        self.assertEqual(self.run_main()[0], 0)
        (train,), (val,) = self.calls("train"), self.calls("val")
        self.assertIn("--amp", train)
        self.assertEqual({k: fake_folo.parse(train)[k] for k in ("epochs", "batch", "seed", "format")}, {"epochs": "4", "batch": "16", "seed": "0", "format": "coco"})
        self.assertEqual({k: fake_folo.parse(val)[k] for k in ("split", "conf", "max-det", "imgsz")}, {"split": "test", "conf": "0.001", "max-det": "500", "imgsz": "640"})
        result, home = self.result(), self.out / "s" / "alpha"
        self.assertEqual((result["metrics"]["ap"], result["training"]["best"]["epoch"], result["domain"]), (1.0, 4, "Aerial"))
        self.assertEqual(result["test"]["diagnostics"]["summary"]["tp"], 6)
        with gzip.open(home / "predictions.json.gz", "rt") as f:
            self.assertEqual(len(json.load(f)), 6)
        self.assertEqual([p.name for p in home.glob("train/run/weights/*")], ["best.folo"])
        self.assertEqual((self.run_main()[0], self.calls("train"), self.calls("val")), (0, [], []))

    def test_a_crash_continues_from_the_last_epoch(self) -> None:
        fake_folo.FAKE["crash"] = 3
        code, said = self.run_main()
        self.assertEqual(code, 1, said)
        self.assertFalse((self.out / "s" / "alpha" / "result.json").exists())
        del fake_folo.FAKE["crash"]
        fake_folo.FAKE["version"] = "folo 0.0.1 (newer)"
        self.assertEqual(self.run_main()[0], 0)
        (train,) = self.calls("train")
        self.assertIn("--resume", train)
        self.assertFalse({"--weights", "--epochs", "--amp"} & set(train), "a resumed run keeps its stored settings")
        epochs = [r["epoch"] for r in runners.json_lines(self.out / "s" / "alpha" / "train.jsonl") if r["event"] == "epoch"]
        self.assertEqual((epochs, self.result()["training"]["seconds"]), ([1, 2, 3, 4], 6.0))
        self.assertEqual(self.result()["folo"]["train"], ["folo 0.0.0 (fake)", "folo 0.0.1 (newer)"])

    def test_a_crash_after_the_last_epoch_needs_no_new_training(self) -> None:
        fake_folo.FAKE["crash"] = 4
        self.assertEqual(self.run_main()[0], 1)
        del fake_folo.FAKE["crash"]
        code, said = self.run_main()
        self.assertEqual(code, 0, said)
        self.assertEqual(self.result()["training"]["best"], {"epoch": 4, "map50_95": 0.04})
        self.assertEqual((self.run_main()[0], self.calls("train")), (0, []))

    def test_a_lost_summary_is_rebuilt_without_validation_scores(self) -> None:
        fake_folo.FAKE.update(crash=4, blind=True)
        self.assertEqual(self.run_main()[0], 1)
        del fake_folo.FAKE["crash"]
        code, said = self.run_main()
        self.assertEqual((code, self.result()["training"]["best"], self.result()["training"]["epochs_completed"]), (0, None, 4), said)

    def test_an_old_stop_does_not_hide_a_new_crash(self) -> None:
        fake_folo.FAKE["stop"] = 1
        self.assertEqual(self.run_main(datasets="alpha,beta")[0], 130)
        del fake_folo.FAKE["stop"]
        fake_folo.FAKE["die"] = ["alpha"]
        code, said = self.run_main(datasets="alpha,beta")
        self.assertEqual((code, self.result(dataset="beta")["metrics"]["ap"]), (1, 1.0), said)
        self.assertIn("s/alpha: FAILED: folo train ended with exit code 137", said)

    def test_an_unexpected_error_fails_one_job_only(self) -> None:
        def score(gt, boxes, **_):
            if not self.seen:
                self.seen.append(1)
                raise RuntimeError("numbers do not agree")
            return toy_score(gt, boxes)
        self.seen: list[int] = []
        with mock.patch.object(runners.scoring, "score", score):
            code, said = self.run_main(datasets="alpha,beta")
        self.assertEqual((code, self.result(dataset="beta")["metrics"]["ap"]), (1, 1.0))
        self.assertIn("s/alpha: FAILED: RuntimeError: numbers do not agree", said)

    def test_a_full_disk_while_fetching_fails_one_job_only(self) -> None:
        def fetch(suite, dataset, root):
            if dataset.name == "alpha":
                raise OSError(28, "No space left on device")
        with mock.patch.object(runners.suites, "fetch", fetch):
            code, said = self.run_main("--fetch", "--evict", datasets="alpha,beta")
        self.assertEqual((code, self.result(dataset="beta")["metrics"]["ap"]), (1, 1.0))
        self.assertIn("s/alpha: FAILED: OSError: [Errno 28] No space left on device", said)
        self.assertIn("beta: the dataset stays on disk", said)

    def test_a_stopped_run_ends_the_sweep_and_continues_later(self) -> None:
        fake_folo.FAKE["stop"] = 1
        code, said = self.run_main(datasets="alpha,beta")
        self.assertEqual((code, len(self.calls("train"))), (130, 1), said)
        del fake_folo.FAKE["stop"]
        self.assertEqual(self.run_main(datasets="alpha,beta")[0], 0)
        self.assertEqual(["--resume" in c for c in self.calls("train")], [True, False])

    def test_a_runner_killed_after_training_does_not_train_again(self) -> None:
        with mock.patch.object(runners.Job, "test", side_effect=KeyboardInterrupt):
            self.assertEqual(self.run_main()[0], 130)
        self.assertEqual(self.run_main()[0], 0)
        self.assertEqual((self.calls("train"), len(self.calls("val"))), ([], 1))

    def test_one_failure_does_not_stop_the_others(self) -> None:
        fake_folo.FAKE["fail"] = ["alpha"]
        code, said = self.run_main(datasets="alpha,beta")
        self.assertEqual(code, 1)
        self.assertIn("not enough GPU memory", said)
        self.assertEqual(self.result(dataset="beta")["metrics"]["ap"], 1.0)
        self.assertEqual(read_json(self.out / "s" / "alpha" / "job.json")["status"], "failed")
        fake_folo.FAKE["fail"] = []
        self.assertEqual(self.run_main(datasets="alpha,beta")[0], 0)
        self.assertEqual(len(self.calls("train")), 1)

    def test_other_settings_are_refused_until_redo(self) -> None:
        self.run_main()
        changed = json.loads(json.dumps(VARIANTS))
        changed["base"]["epochs"] = 2
        write_json(self.root / "variants.json", changed)
        code, said = self.run_main()
        self.assertEqual((code, self.calls("train")), (1, []))
        self.assertIn("other settings", said)
        self.assertEqual(self.run_main("--redo")[0], 0)
        self.assertEqual((len(self.calls("train")), self.result()["training"]["epochs_completed"]), (1, 2))

    def test_a_test_only_variant_uses_the_checkpoint_of_its_source(self) -> None:
        self.assertEqual(self.run_main(variants="s-fast")[0], 0)
        self.assertEqual((len(self.calls("train")), len(self.calls("val"))), (1, 2))
        fast = fake_folo.parse(self.calls("val")[1])
        self.assertEqual((fast["preset"], Path(fast["model"]).parts[-5]), ("fast", "alpha"))
        self.assertEqual(self.result("s-fast")["training"]["best_sha256"], self.result("s")["training"]["best_sha256"])
        self.assertNotEqual(self.result("s-fast")["fingerprint"], self.result("s")["fingerprint"])

    def change_variants(self, **base) -> None:
        write_json(self.root / "variants.json", {**VARIANTS, "base": {**VARIANTS["base"], **base}})

    def test_a_failed_retest_leaves_no_old_numbers(self) -> None:
        self.run_main()
        self.change_variants(max_det=1)
        fake_folo.FAKE["ap"], right = lambda gt, boxes: 0.9, fake_folo.FAKE["ap"]
        self.assertEqual(self.run_main("--redo")[0], 1)
        home = self.out / "s" / "alpha"
        self.assertEqual([p.name for p in home.iterdir() if p.name in ("result.json", "predictions.json.gz")], [])
        fake_folo.FAKE["ap"] = right
        self.assertEqual(self.run_main()[0], 0)
        self.assertEqual((self.calls("train"), self.result()["metrics"]["ap"]), ([], 0.5))

    def test_new_weights_of_the_source_are_tested_again(self) -> None:
        self.run_main(variants="s-fast")
        shutil.rmtree(self.out / "s")
        fake_folo.FAKE["salt"] = 2
        self.assertEqual(self.run_main()[0], 0)
        self.assertNotEqual(self.result("s-fast")["training"]["best_sha256"], self.result()["training"]["best_sha256"])
        self.assertEqual(self.run_main(variants="s-fast")[0], 0)
        self.assertEqual((self.calls("train"), len(self.calls("val"))), ([], 1))
        self.assertEqual(self.result("s-fast")["training"]["best_sha256"], self.result()["training"]["best_sha256"])

    def test_a_source_that_failed_to_train_again_voids_what_was_made_from_it(self) -> None:
        self.run_main(variants="s-fast")
        self.change_variants(epochs=2)
        fake_folo.FAKE["fail"] = ["alpha"]
        self.assertEqual(self.run_main("--redo", variants="s-fast")[0], 1)
        self.assertEqual(list(self.out.glob("*/*/result.json")), [])

    def test_a_replaced_checkpoint_is_not_tested(self) -> None:
        self.run_main()
        best = self.out / "s" / "alpha" / "train" / "run" / "weights" / "best.folo"
        mine = best.read_bytes()
        best.write_bytes(b"other")
        code, said = self.run_main(variants="s-fast")
        self.assertEqual((code, self.calls("val")), (1, []))
        self.assertIn("another best.folo than the one", said)
        code, said = self.run_main("--redo", variants="s-fast")
        self.assertEqual((code, len(self.calls("train")), len(self.calls("val"))), (0, 1, 2), said)
        self.assertEqual(best.read_bytes(), mine)
        shutil.rmtree(self.out / "s-fast")

        def replaced_meanwhile(command, out, err):
            best.write_bytes(b"other")
            return fake_folo.run_logged(command, out, err)
        with mock.patch.object(runners, "run_logged", replaced_meanwhile):
            self.assertIn("changed while it was tested", self.run_main(variants="s-fast")[1])
        self.assertFalse((self.out / "s-fast" / "alpha" / "result.json").exists())
        best.unlink()
        self.assertIn("delete its result.json to train it again", self.run_main("--redo", variants="s-fast")[1])
        self.assertEqual(self.calls("train"), [], "a finished job is not trained again just because its checkpoint was deleted")
        (self.out / "s" / "alpha" / "result.json").unlink()
        self.assertEqual((self.run_main(variants="s-fast")[0], len(self.calls("train"))), (0, 1))

    def test_a_deleted_checkpoint_is_trained_again_despite_a_kept_last(self) -> None:
        self.run_main("--keep-last")
        home = self.out / "s" / "alpha"
        weights = home / "train" / "run" / "weights"
        self.assertEqual(sorted(p.name for p in weights.iterdir()), ["best.folo", "last.folo"])
        (weights / "best.folo").unlink()
        self.assertIn("delete its result.json to train it again", self.run_main("--keep-last", variants="s-fast")[1])
        (home / "result.json").unlink()
        fake_folo.FAKE["crash"] = 2
        self.assertEqual(self.run_main("--keep-last", variants="s-fast")[0], 1)
        self.assertEqual(["--resume" in c for c in self.calls("train")], [False])
        del fake_folo.FAKE["crash"]
        code, said = self.run_main("--keep-last", variants="s-fast")
        self.assertEqual((code, ["--resume" in c for c in self.calls("train")]), (0, [True]), said)
        epochs = [r["epoch"] for r in runners.json_lines(home / "train.jsonl") if r["event"] == "epoch"]
        self.assertEqual(epochs, [1, 2, 3, 4])

    def test_a_training_without_a_best_checkpoint_is_not_repeated_by_itself(self) -> None:
        train = self.out / "s" / "alpha" / "train"

        def no_best(command, out, err):
            code = fake_folo.run_logged(command, out, err)
            (train / "run" / "weights" / "best.folo").unlink()
            return code
        with mock.patch.object(runners, "run_logged", no_best):
            first = self.run_main()
        for code, said in (first, self.run_main(), self.run_main("--redo")):
            self.assertEqual(code, 1)
            self.assertIn(f"has no best.folo; delete {train} to train it again", said)
        self.assertEqual(["--resume" in c for c in self.calls("train")], [True])
        shutil.rmtree(train)
        self.assertEqual((self.run_main()[0], ["--resume" in c for c in self.calls("train")]), (0, [False]))

    def test_changed_training_labels_are_refused(self) -> None:
        path = self.data / "alpha" / "train" / suites.TRUTH
        original = read_json(path)
        changed = json.loads(json.dumps(original))
        changed["annotations"][0]["category_id"] = 1
        fake_folo.FAKE["crash"] = 2
        self.run_main()
        del fake_folo.FAKE["crash"]
        write_json(path, changed)
        code, said = self.run_main()
        self.assertEqual((code, self.calls("train")), (1, []))
        self.assertIn("was trained on other labels", said)
        self.assertEqual(self.run_main("--redo")[0], 0)
        self.assertNotIn("--resume", self.calls("train")[0])
        write_json(path, original)
        self.assertIn("was made with other labels", self.run_main()[1])
        shutil.rmtree(self.data / "alpha")
        self.assertEqual(self.run_main()[0], 0, "a finished job does not need its dataset")

    def test_a_sweep_must_be_asked_for(self) -> None:
        with self.assertRaisesRegex(SystemExit, "--sweep"):
            self.run_main(datasets="alpha,beta", sweep=False)
        self.assertEqual(self.calls("train"), [])
        self.assertEqual(self.run_main(sweep=False)[0], 0)

    def test_an_option_the_build_lacks_is_found_before_training(self) -> None:
        with self.assertRaisesRegex(SystemExit, "has no --lora-rank"):
            self.run_main(variants="s,s-lora")
        self.assertEqual(self.calls("train"), [])

    def test_weights_come_from_the_folder_and_their_hash_decides(self) -> None:
        with self.assertRaisesRegex(SystemExit, "--weights-dir"):
            self.run_main(variants="own")
        (self.root / "own.folo").write_text("one", encoding="utf-8")
        self.assertEqual(self.run_main("--weights-dir", str(self.root), variants="own")[0], 0)
        (self.root / "own.folo").write_text("two", encoding="utf-8")
        self.assertIn("other settings", self.run_main("--weights-dir", str(self.root), variants="own")[1])

    def test_a_score_that_disagrees_with_folo_is_an_error(self) -> None:
        fake_folo.FAKE["ap"] = lambda gt, boxes: 0.5
        code, said = self.run_main()
        self.assertEqual(code, 1)
        self.assertIn("pycocotools gives AP 1.000000", said)

    def test_settings_that_differ_from_the_variant_are_an_error(self) -> None:
        home = self.out / "s-fast" / "alpha"
        self.run_main()
        for reported, why in (
            ({"imgsz": 960}, "imgsz 960, not 640"),
            ({"preset": "balanced"}, "preset balanced, not fast"),
            ({"rect": True}, "rect True, not False"),
            ({"multi_label": False}, "multi_label False, not True"),
            ({"max_det": 300}, "max_det 300, not 500"),
            ({"conf": 0.25}, "conf 0.25, not 0.001"),
            ({"rect": None, "preset": None}, "preset None, not fast; rect None, not False"),
            ({"conf": None}, "conf None, not 0.001"),
            ({"conf": 0.0010004}, "conf 0.0010004, not 0.001"),
            ({"conf": 0.0010000009}, "conf 0.0010000009, not 0.001"),
            ({"conf": 1e300}, "conf 1e+300, not 0.001"),
        ):
            with self.subTest(reported):
                fake_folo.FAKE["effective"] = reported
                code, said = self.run_main(variants="s-fast")
                self.assertEqual((code, self.calls("train"), len(self.calls("val"))), (1, [], 1), said)
                self.assertIn(f"s-fast/alpha: FAILED: folo val reports {why}. This build does not test as the variant asks: use another one with --folo. ", said)
                self.assertTrue((home / "val" / "val.jsonl").is_file(), "the report stays for a look")
                self.assertFalse((home / "result.json").exists())
        fake_folo.FAKE["effective"] = {"conf": 0.0010000000474974513}  # 0.001 as a 32-bit number
        code, said = self.run_main(variants="s-fast")
        self.assertEqual((code, self.calls("train"), len(self.calls("val"))), (0, [], 1), said)

    def test_a_wrong_split_is_not_blamed_on_the_build(self) -> None:
        self.suite.datasets["alpha"] = replace(self.suite.datasets["alpha"], images=(3, 3, 4))
        with mock.patch.object(runners.suites, "problems", lambda *_: []):
            code, said = self.run_main()
        self.assertEqual(code, 1)
        self.assertIn("folo val reports images 3, not 4", said)
        self.assertNotIn("--folo", said)

    def test_test_options_of_a_variant_are_expected(self) -> None:
        for args, preset, rect in (
            ([], "balanced", False),
            (["--preset", "balanced"], "balanced", False),
            (["--preset", "accurate", "--tta-hflip"], "accurate", False),
            (["--preset=fast", "--rect"], "fast", True),
            (["--fit-area"], "balanced", True),
            (["--paired-imgsz", "1280"], "balanced", False),
            (["--edge-table", "table=--rect"], "balanced", False),
            (["--edge-table", "table=--preset", "--preset", "fast"], "fast", False),
        ):
            with self.subTest(args):
                write_json(self.root / "variants.json", {**VARIANTS, "variants": {**VARIANTS["variants"], "s-own": {"from": "s", "imgsz": 800, "max_det": 100, "val": args}}})
                code, said = self.run_main("--redo", variants="s-own")
                self.assertEqual(code, 0, said)
                self.assertEqual(self.result("s-own")["test"]["effective"], {"imgsz": 800, "preset": preset, "rect": rect, "multi_label": True, "max_det": 100, "conf": 0.001})

    def test_a_finished_result_with_fewer_settings_stays_valid(self) -> None:
        self.run_main()
        old = self.result()
        old["test"]["effective"] = {"max_det": 500, "conf": 0.001}
        write_json(self.out / "s" / "alpha" / "result.json", old)
        self.assertEqual((self.run_main()[0], self.calls("train"), self.calls("val")), (0, [], []))
        self.assertEqual((self.run_main("--rescore")[0], self.result()), (0, old))

    def test_a_changed_dataset_is_refused(self) -> None:
        (self.data / "alpha" / "test" / "1.jpg").unlink()
        code, said = self.run_main()
        self.assertEqual((code, self.calls("train")), (1, []))
        self.assertIn("misses 1 image files, e.g. 1.jpg", said)

    def test_rescore_uses_the_saved_boxes_only(self) -> None:
        self.run_main()
        with mock.patch.object(runners.scoring, "score", lambda *a, **k: {**toy_score(*a), "new": 1}):
            self.assertEqual(self.run_main("--rescore")[0], 0)
        self.assertEqual((self.calls("train"), self.calls("val"), self.result()["new"]), ([], [], 1))
        path = self.data / "alpha" / "test" / suites.TRUTH
        truth = read_json(path)
        truth["images"][0]["width"] = 2560
        write_json(path, truth)
        with self.assertRaisesRegex(SystemExit, "the manifest has"):
            self.run_main("--rescore")

    def test_dry_run_changes_nothing(self) -> None:
        code, said = self.run_main("--dry-run")
        self.assertEqual((code, self.calls("train"), self.out.exists()), (0, [], False))
        self.assertIn("folo train --weights", said)

    def test_a_second_runner_leaves_a_busy_job_alone(self) -> None:
        home = self.out / "s" / "alpha"
        home.mkdir(parents=True)
        with (home / ".lock").open("a+b") as lock:
            runners.acquire_file_lock(lock)
            self.assertIn("another runner", self.run_main()[1])
            runners.release_file_lock(lock)


class Shipped(RunnerCase):
    """The variants of variants.json, as far as a stand-in can tell."""

    def setUp(self) -> None:
        super().setUp()
        shutil.copy(variant_file.VARIANTS, self.root / "variants.json")

    def test_every_option_is_one_that_folo_has(self) -> None:
        folo = runners.Folo("folo")
        for name, variant in variant_file.load_variants().items():
            with self.subTest(name):
                self.assertEqual(folo.check(variant), [])

    def test_the_stand_in_takes_the_recipes_of_folo(self) -> None:
        # CI compares this list of the Python package with the real program.
        tree = ast.parse((_HERE.parents[1] / "python" / "folo" / "_training.py").read_text(encoding="utf-8"))
        known = next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "_CHOICES")
        for option in ("recipe", "optimizer"):
            self.assertEqual(sorted(fake_folo.OPTIONS["train"][f"--{option}"]), sorted(known[option]), option)

    def test_every_set_key_is_a_training_key(self) -> None:
        keys = set(re.findall(r"^    pub (\w+):", (_HERE.parents[1] / "crates/folo-vision/src/train/config/mod.rs").read_text(encoding="utf-8"), re.M))
        for name, variant in variant_file.load_variants().items():
            for flag, value in zip(variant.train, variant.train[1:]):
                if flag == "--set":
                    self.assertIn(value.partition("=")[0], keys, name)

    def test_an_older_build_is_found_before_training(self) -> None:
        for name in ("vit", "convnext"):
            (self.root / f"folo2-s-{name}.folo").write_text(name, encoding="utf-8")
        for name, why in (("s-convnext", "takes standard, frontier, vit, not convnext"), ("s-vit", "--set v2_sta_rich` needs a newer build"), ("s-vit-rich", "--set v2_sta_rich` needs a newer build"), ("s-lora16", "--set lora_rank` needs a newer build")):
            with self.subTest(name), mock.patch.dict(fake_folo.OPTIONS["train"], {"--recipe": ("standard", "frontier", "vit")}):
                with self.assertRaisesRegex(SystemExit, f"{name}: .*{why}"):
                    self.run_main("--weights-dir", str(self.root), variants=f"s,{name}")
                self.assertEqual(self.calls("train"), [])

    def test_the_variants_differ_only_in_what_they_compare(self) -> None:
        table = variant_file.load_variants()
        for name, weights, *train in (
            ("s-lora16", "folo-s", "--set", "lora_rank=16"),
            ("s-frontier", "folo2-s-frontier.folo", "--recipe", "frontier"),
            ("s-vit", "folo2-s-vit.folo", "--recipe", "vit", "--set", "v2_sta_rich=false"),
            ("s-vit-rich", "folo2-s-vit.folo", "--recipe", "vit", "--set", "v2_sta_rich=true"),
            ("s-convnext", "folo2-s-convnext.folo", "--recipe", "convnext"),
        ):
            with self.subTest(name):
                self.assertEqual(table[name], replace(table["s"], name=name, about=table[name].about, weights=weights, train=("--amp", *train)))

    def test_the_backbone_variants_train_with_their_recipe_and_weights(self) -> None:
        table, names = variant_file.load_variants(), ("s-frontier", "s-vit", "s-vit-rich", "s-convnext")
        for name in names:
            (self.root / table[name].weights).write_text(table[name].weights, encoding="utf-8")
        self.assertEqual(self.run_main("--weights-dir", str(self.root), variants=",".join(names))[0], 0)
        # Not with fake_folo.parse, which keeps only the first --set.
        got = [(Path(c[c.index("--weights") + 1]).name, tuple(c[c.index("--seed") + 2:c.index("--project")])) for c in self.calls("train")]
        self.assertEqual(got, [(table[name].weights, table[name].train) for name in names])
        self.assertEqual([self.result(name)["metrics"]["ap"] for name in names], [1.0] * 4)


class Parts(unittest.TestCase):
    def test_shards_cover_every_dataset_once_and_are_balanced(self) -> None:
        everything = suites.load_suite().select("full100")
        parts = [runners.shard(everything, i, 7) for i in range(7)]
        self.assertEqual(sorted(d.name for p in parts for d in p), sorted(d.name for d in everything))
        loads = [sum(map(runners.cost, p)) for p in parts]
        self.assertLess(max(loads) / min(loads), 1.05)
        for bad in ("4/4", "-1/4", "x", "1/0"):
            with self.subTest(bad), self.assertRaises(SystemExit):
                runners.shard(everything, *runners.parse_shard(bad))


class Processes(TempDirCase):
    def test_output_goes_to_files_and_the_exit_code_comes_back(self) -> None:
        out, err = self.root / "out", self.root / "err"
        code = "import sys; print('hello'); print('oops', file=sys.stderr); sys.exit(3)"
        self.assertEqual(runners.run_logged([sys.executable, "-S", "-c", code], out, err), 3)
        self.assertEqual((out.read_text().strip(), err.read_text().strip()), ("hello", "oops"))


if __name__ == "__main__":
    unittest.main()
