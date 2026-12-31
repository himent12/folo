"""Datasets, variants, scoring, reports and cloud scripts. No GPU and no network; scoring needs pycocotools."""

from __future__ import annotations

import contextlib, csv, hashlib, io, re, shutil, subprocess, sys, tarfile, unittest
from pathlib import Path
from types import SimpleNamespace

_HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(p) for p in (_HERE, _HERE.parent) if str(p) not in sys.path]

from _common import read_json, write_json  # noqa: E402
from _test_support import TempDirCase  # noqa: E402
import cloud_run, report, scoring, suite as suites, variants as variant_file  # noqa: E402
from test_runners import toy_suite, toy_truth  # noqa: E402

SUITE = suites.load_suite()


class Datasets(unittest.TestCase):
    def test_the_manifest_is_the_whole_suite(self) -> None:
        rows = list(SUITE.datasets.values())
        self.assertEqual((len(rows), len(SUITE.domains), sum(d.classes for d in rows)), (100, 7, 564))
        self.assertEqual([sum(d.images[i] for d in rows) for i in range(3)], [115777, 33137, 14237])
        for d in rows:
            for digest in (d.sha256, d.truth_sha256):
                self.assertRegex(digest, r"^[0-9a-f]{64}$")

    def test_probe12_covers_every_domain_without_leaked_datasets(self) -> None:
        probe = SUITE.select("probe12")
        self.assertEqual((len(probe), {d.domain for d in probe}), (12, set(SUITE.domains)))
        self.assertEqual([d.name for d in probe if d.twins or not d.trait], [])
        self.assertGreater(max(d.max_per_class for d in probe), 100, "a dataset where 500 boxes matter")

    def test_selection(self) -> None:
        names = lambda spec: [d.name for d in SUITE.select(spec)]  # noqa: E731
        self.assertEqual(len(names("full100")), 100)
        self.assertEqual(len(names("domain:sport")), 6)
        self.assertEqual(names("pill, -grccs,pill"), ["-grccs", "pill"])
        self.assertEqual(len(names("probe12,!gwhd2021")), 11)
        self.assertEqual((len(names("!pill")), len(names("full100,!probe12"))), (99, 88))
        for bad in ("nope", "domain:Space", "", "pill,!pill", "!nope", "probe12,!full100"):
            with self.subTest(bad), self.assertRaises(SystemExit):
                SUITE.select(bad)


class Reply(io.BytesIO):
    def __init__(self, body: bytes, status: int):
        super().__init__(body)
        self.status = status


class Fetching(TempDirCase):
    def setUp(self) -> None:
        super().setUp()
        self.there, self.here = self.root / "there", self.root / "here"
        made = toy_suite(self.there, {"alpha": "Aerial"})
        self.archive = self.pack(lambda tar: tar.add(self.there / "alpha", "alpha"))
        self.suite, self.dataset = made, self.describe(made.datasets["alpha"], self.archive)
        self.asked: list[str | None] = []

    @staticmethod
    def pack(fill) -> bytes:
        body = io.BytesIO()
        with tarfile.open(fileobj=body, mode="w") as tar:
            fill(tar)
        return body.getvalue()

    @staticmethod
    def describe(dataset: suites.Dataset, archive: bytes) -> suites.Dataset:
        return suites.Dataset(**{**vars(dataset), "bytes": len(archive), "sha256": hashlib.sha256(archive).hexdigest()})

    def opener(self, *bodies: bytes, ranged: bool = True):
        """Answers each request with the next body, or with the rest of the archive."""
        queue = list(bodies)

        def open_url(request, timeout):
            self.asked.append(request.headers.get("Range"))
            if queue:
                return Reply(queue.pop(0), 200)
            start = int(self.asked[-1][6:-1]) if ranged and self.asked[-1] else 0
            return Reply(self.archive[start:], 206 if start else 200)
        return open_url

    def fetch(self, opener) -> str:
        with contextlib.redirect_stderr(io.StringIO()):
            return suites.fetch(self.suite, self.dataset, self.here, opener=opener, pause=0)

    def test_a_cut_download_continues_and_the_copy_is_checked_once(self) -> None:
        self.assertEqual(self.fetch(self.opener(self.archive[:1000])), "fetched")
        self.assertEqual(self.asked, [None, "bytes=1000-"])
        self.assertEqual(suites.problems(self.dataset, self.here), [])
        self.assertEqual(list((self.here / ".downloads").iterdir()), [])
        self.assertEqual(self.fetch(None), "present")

    def test_a_server_without_ranges_starts_over(self) -> None:
        self.assertEqual(self.fetch(self.opener(self.archive[:1000], ranged=False)), "fetched")

    def test_a_wrong_archive_is_removed(self) -> None:
        with self.assertRaisesRegex(SystemExit, "the download was removed"):
            self.fetch(self.opener(bytes(len(self.archive))))
        self.assertEqual((list((self.here / ".downloads").iterdir()), (self.here / "alpha").exists()), ([], False))

    def test_an_archive_cannot_write_outside_its_folder(self) -> None:
        info = tarfile.TarInfo("../evil.txt")
        self.archive = self.pack(lambda tar: tar.addfile(info, io.BytesIO()))
        self.dataset = self.describe(self.dataset, self.archive)
        with self.assertRaisesRegex(SystemExit, "OutsideDestinationError"):
            self.fetch(self.opener())
        self.assertFalse(list(self.root.rglob("evil.txt")))

    def test_only_a_fetched_copy_is_ever_deleted(self) -> None:
        shutil.copytree(self.there / "alpha", self.here / "alpha")
        self.assertEqual(self.fetch(None), "present")
        self.assertFalse(suites.evict(self.suite, self.dataset, self.here))
        self.assertTrue((self.here / "alpha").is_dir())
        shutil.rmtree(self.here / "alpha")
        self.fetch(self.opener())
        self.assertTrue(suites.evict(self.suite, self.dataset, self.here))
        self.assertFalse((self.here / "alpha").exists())


class Variants(TempDirCase):
    def load(self, rows: dict, **base) -> dict:
        write_json(self.root / "v.json", {"format": 1, "base": {"epochs": 9, "imgsz": 640, "batch": 16, "seed": 0, "max_det": 500, "train": [], "val": [], **base}, "variants": rows})
        return variant_file.load_variants(self.root / "v.json")

    def test_the_shipped_file_loads(self) -> None:
        table = variant_file.load_variants()
        self.assertTrue(all(v.about for v in table.values()))
        self.assertEqual([v.name for v in variant_file.choose(table, "s-fast,s-max100,s")], ["s", "s-fast", "s-max100"])
        self.assertEqual((table["s-max100"].max_det, table["s-max100"].epochs), (100, table["s"].epochs))

    def test_mistakes_are_named(self) -> None:
        for want, rows in {
            "exactly one of": {"a": {"weights": "w", "model": "m"}}, "unknown keys": {"a": {"weights": "w", "epoch": 3}}, "sets --epochs itself": {"a": {"weights": "w", "train": ["--epochs", "3"]}},
            "sets --max-det itself": {"a": {"weights": "w", "val": ["--max-det=9"]}}, "not a variant that trains": {"a": {"from": "b"}}, "cannot set epochs": {"a": {"weights": "w"}, "b": {"from": "a", "epochs": 1}},
            "whole number": {"a": {"weights": "w", "batch": 0}}, "at most 500": {"a": {"weights": "w", "max_det": 501}}, "usable variant name": {"../a": {"weights": "w"}},
        }.items():
            with self.subTest(want), self.assertRaisesRegex(SystemExit, want):
                self.load(rows)


def box(image: int, category: int, x: float, score: float, w: float = 40, y: float = 10) -> dict:
    return {"image_id": image, "category_id": category, "bbox": [x, y, w, 40], "score": score}


@unittest.skipIf(scoring.missing(), f"pycocotools is needed: {scoring.missing()}")
class Scoring(unittest.TestCase):
    """The toy truth has a cat at x = 10 and a dog at x = 70 in each of three images."""

    def setUp(self) -> None:
        self.gt = toy_truth()
        self.right = [box(i, c, 10 + 60 * c, 0.9 - 0.1 * i) for i in range(3) for c in range(2)]

    def gains(self, dets: list[dict]) -> dict:
        return {k: round(v, 3) for k, v in scoring.score(self.gt, dets)["errors"]["ap50_gain"].items() if abs(v) > 1e-9}

    def test_perfect_and_empty(self) -> None:
        perfect = scoring.score(self.gt, self.right)
        self.assertAlmostEqual(perfect["metrics"]["ap"], 1.0)
        self.assertEqual((perfect["metrics"]["ap_small"], perfect["covered50"], self.gains(self.right)), (None, 1.0, {}))
        empty = scoring.score(self.gt, [])
        self.assertEqual((empty["metrics"]["ap"], empty["coco100"]["ap"], empty["errors"]["count"]["missed"]), (0.0, 0.0, 6))
        self.assertEqual(self.gains([]), {"missed": 1.0})

    def test_the_three_caps_on_a_crowded_image(self) -> None:
        # 150 equal boxes in one image: a cap of 100 finds two thirds, which is 67 of COCO's 101 recall points.
        gt = toy_truth(1, 150)
        for a in gt["annotations"]:
            a["category_id"] = 0
        dets = [{"image_id": 0, "category_id": 0, "bbox": a["bbox"], "score": 0.9 - a["id"] / 1000} for a in gt["annotations"]]
        r = scoring.score(gt, dets)
        self.assertAlmostEqual(r["metrics"]["ap"], 1.0)
        self.assertAlmostEqual(r["coco100"]["ap"], 67 / 101)
        # Two classes of 75 fit COCO's limit per class, but not 100 boxes per image.
        for a, d in zip(gt["annotations"], dets):
            a["category_id"] = d["category_id"] = a["id"] % 2
        r = scoring.score(gt, dets)
        self.assertAlmostEqual(r["coco100"]["ap"], 1.0)
        self.assertAlmostEqual(r["image100"]["ap"], 67 / 101)

    def test_each_mistake_is_named(self) -> None:
        for kind, wrong in {
            "class": box(0, 1, 10, 0.9),        # the cat, called a dog
            "loose": box(0, 0, 32, 0.9),        # the cat, IoU 0.29
            "background": box(0, 0, 400, 0.9),
        }.items():
            with self.subTest(kind):
                dets = [wrong, *self.right[1:]]
                r = scoring.score(self.gt, dets)
                self.assertEqual(r["errors"]["count"] | {"missed": 0}, {**dict.fromkeys(("class", "loose", "both", "duplicate", "background", "missed"), 0), kind: 1})
                self.assertEqual(r["errors"]["count"]["missed"], int(kind == "background"))
                self.assertGreater(r["errors"]["ap50_gain"][kind], 0)
        both = scoring.score(self.gt, [box(0, 1, 32, 0.95), *self.right])
        self.assertEqual({k: v for k, v in both["errors"]["count"].items() if v}, {"both": 1})  # a "dog" with IoU 0.29 on the cat
        twice = scoring.score(self.gt, [*self.right, box(0, 0, 12, 0.85)])
        self.assertEqual({k: v for k, v in twice["errors"]["count"].items() if v}, {"duplicate": 1})

    def test_fixing_the_only_error_restores_the_ap(self) -> None:
        dets = [box(0, 1, 10, 0.9), *self.right[1:]]
        r = scoring.score(self.gt, dets)
        self.assertAlmostEqual(r["metrics"]["ap50"] + r["errors"]["ap50_gain"]["class"], 1.0)
        self.assertEqual(r["confusions"], [{"truth": "cat", "predicted": "dog", "count": 1}])
        self.assertAlmostEqual(r["covered50"], 1.0)
        self.assertAlmostEqual(r["metrics"]["recall50"], 5 / 6)

    def test_sizes_are_measured_at_the_network_input(self) -> None:
        for im in self.gt["images"]:
            im["width"] = 2560  # a 40 px object is 10 px wide at 640
        sizes = {s["side"]: s["boxes"] for s in scoring.score(self.gt, self.right)["input_sizes"]}
        self.assertEqual(sizes, {"under 16 px": 6, "16-32 px": 0, "32-96 px": 0, "96 px and up": 0})

    def test_ids_from_zero_and_missing_fields(self) -> None:
        for i, a in enumerate(self.gt["annotations"]):
            a["id"] = i
            del a["iscrowd"], a["area"]
        self.assertAlmostEqual(scoring.score(self.gt, self.right)["metrics"]["ap"], 1.0)

    def test_bad_boxes_are_refused(self) -> None:
        for want, dets in {"not finite": [box(0, 0, float("nan"), 0.5)], "allows 500": [box(0, 0, 10, 0.5)] * 501, "not in the ground truth": [box(7, 0, 10, 0.5)]}.items():
            with self.subTest(want), self.assertRaisesRegex(ValueError, want):
                scoring.score(self.gt, dets)


def row(variant: str, dataset: suites.Dataset, ap: float, **changes) -> dict:
    """A result file with every number the report reads."""
    metrics = dict.fromkeys(("ap", "ap50", "ap75", "ar", "recall50", "ap_medium", "ap_large"), ap) | {"ap_small": None}
    return {"format": 1, "variant": variant, "about": "", "dataset": dataset.name, "domain": dataset.domain, "fingerprint": "f" * 16, "images": 3, "boxes": 60,
            "identity": {"train": {"dataset": dataset.name, "sha256": "", "epochs": 1}, "test": {"max_det": 500}}, "folo": {"train": ["folo 1"], "test": "folo 1"},
            "training": {"best": {"epoch": 1}, "seconds": 1.0, "best_sha256": "b"}, "test": {"diagnostics": {"summary": {"tp": 5}}},
            "metrics": metrics, "coco100": {"ap": ap}, "image100": {"ap": ap}, "covered50": ap, "ap_by_iou": [ap] * 10, "errors": {"ap50_gain": dict.fromkeys(report.KINDS, 0.0) | {"loose": 0.04}, "count": {}},
            "confusions": [{"truth": "a|b", "predicted": "c", "count": 2}], "input_sizes": [{"side": "under 16 px", "boxes": 40, "found50": 20, "found75": 10, "covered50": 30}], **changes}


class Reports(TempDirCase):
    names = ("pill", "actions", "ball")  # Misc, Sport, Sport

    def write(self, variant: str, scores: dict[str, float], **changes) -> None:
        for name, ap in scores.items():
            write_json(self.root / variant / name / "result.json", row(variant, SUITE.datasets[name], ap, **changes))

    def call(self, *args: str) -> tuple[int, str]:
        said = io.StringIO()
        with contextlib.redirect_stdout(said), contextlib.redirect_stderr(said):
            code = report.main(["--results", str(self.root), "--baseline", "s", *args])
        return code, said.getvalue()

    def test_the_numbers(self) -> None:
        self.write("s", {"pill": 0.5, "actions": 0.4, "ball": 0.6})
        self.write("n", {"pill": 0.4, "actions": 0.4, "ball": 0.64})
        out = self.root / "report"
        self.assertEqual(self.call("--out", str(out))[0], 0)
        data = read_json(out / "report.json")
        small, change = data["variants"]["n"], data["paired"]["n"]
        self.assertAlmostEqual(small["AP"], 48.0)
        self.assertAlmostEqual(small["domain mean"], (40 + 52) / 2)
        self.assertIsNone(small["AP small"])
        self.assertAlmostEqual(change["mean"], -2.0)
        self.assertEqual((change["better"], change["worse"]), (1, 1))
        self.assertLessEqual(change["low"], change["mean"])
        self.assertLessEqual(change["mean"], change["high"])
        self.assertEqual(small["input_sizes"]["under 16 px"], {"datasets": 3, "found50": 50.0, "found75": 25.0, "covered50": 75.0})
        text = (out / "report.md").read_text(encoding="utf-8")
        for line in ("| Sport | 2 | 52.0 (+2.0) | 50.0 |", "a/b as c (2)", "loose (4.0)"):
            self.assertIn(line, text)
        for table in (block for block in text.split("\n\n") if block.startswith("|")):
            self.assertEqual(len({line.count("|") for line in table.splitlines()}), 1, table)
        with (out / "report.csv").open(encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual((len(rows), rows[0]["ap"], rows[0]["ap_small"], rows[0]["diag_tp"]), (6, "0.400000", "", "5"))
        self.assertEqual(self.call()[1], text + "\n")

    def test_means_only_use_datasets_that_every_variant_finished(self) -> None:
        self.write("s", {"pill": 0.5, "actions": 0.1})
        self.write("n", {"pill": 0.6})
        code, text = self.call()
        self.assertEqual(code, 0)
        self.assertIn("on 1 datasets", text)
        self.assertIn("n has 1 of 2 datasets; missing: actions", text)

    def test_the_gate(self) -> None:
        self.write("s", {"pill": 0.5, "actions": 0.5, "ball": 0.5})
        self.write("n", {"pill": 0.46, "actions": 0.51, "ball": 0.51})
        everything = ("--datasets", "pill,actions,ball")
        self.assertEqual(self.call(*everything, "--fail-on-regression", "1")[0], 0)
        code, said = self.call(*everything, "--fail-on-regression", "0.5")
        self.assertEqual(code, 1)
        self.assertIn("n is 0.67 AP below s", said)
        code, said = self.call(*everything, "--fail-on-regression", "1", "--fail-on-domain-regression", "3")
        self.assertEqual(code, 1)
        self.assertIn("4.00 AP below s on Misc", said)
        code, said = self.call("--datasets", "pill,actions,ball,buoy-onboarding", "--fail-on-regression", "50")
        self.assertEqual(code, 1, "an unfinished sweep is not a pass")
        self.assertIn("n is not finished: 1 of 4", said)
        code, said = self.call("--variants", "s", "--fail-on-regression", "1")
        self.assertEqual(code, 1, "a baseline alone is not a pass")

    def test_mixed_runs_are_pointed_out(self) -> None:
        self.write("s", {"pill": 0.5, "actions": 0.5})
        self.write("s", {"ball": 0.5}, folo={"train": ["folo 1", "folo 2"], "test": "folo 2"}, identity={"train": {"epochs": 2}, "test": {"max_det": 500}})
        text = self.call()[1]
        self.assertIn("s mixes folo builds: folo 1, folo 2", text)
        self.assertIn("s mixes 2 different training settings", text)

    def test_unusable_input(self) -> None:
        with self.assertRaisesRegex(SystemExit, "no results"):
            self.call()
        self.write("s", {"pill": 0.5})
        with self.assertRaisesRegex(SystemExit, "no results of x"):
            self.call("--variants", "x")
        shutil.move(self.root / "s", self.root / "other")
        with self.assertRaisesRegex(SystemExit, "wrong folder"):
            self.call()


class Cloud(TempDirCase):
    options = {"variants": "s,n", "datasets": "probe12", "index": 1, "count": 3, "work": "/workspace/x", "data": "/tmp/d", "version": "latest", "ref": "main"}

    def test_the_script_is_complete_and_quoted(self) -> None:
        text = cloud_run.script(**self.options | {"datasets": "domain:Lab Imaging,!pill"}, max_hours=1.5, on_exit="echo 'bye' \"$HOME\"")
        self.assertNotRegex(text, r"@[A-Z_]+@")
        self.assertIn("'--datasets=domain:Lab Imaging,!pill' --shard=1/3", text)
        self.assertIn("timeout --signal=TERM --kill-after=300 5400 python3", text)
        for key, bad in {"version": "x; rm -rf /", "ref": "$(id)", "work": '/a"$(id)', "data": "relative"}.items():
            with self.subTest(key), self.assertRaises(SystemExit):
                cloud_run.script(**self.options | {key: bad})
        if bash := shutil.which("bash") if sys.platform != "win32" else None:
            self.assertEqual(subprocess.run([bash, "-n"], input=text, text=True, capture_output=True).stderr, "")

    def test_the_plan_counts_every_dataset_once(self) -> None:
        chosen = [SimpleNamespace(source=None, epochs=100), SimpleNamespace(source="s", epochs=100)]
        text = cloud_run.plan(SUITE, chosen, SUITE.select("full100"), 4, 500.0)
        rows = [[c.strip() for c in line.split("|")[1:-1]] for line in text.splitlines()[2:6]]
        self.assertEqual((sum(int(r[1]) for r in rows), sum(int(r[2]) for r in rows)), (100, 100))
        self.assertTrue(re.search(r"[0-9.]+ GPU hours at 500 images/s", text))

    def test_merging(self) -> None:
        def add(root: str, variant: str, name: str, **changes) -> Path:
            write_json(self.root / root / variant / name / "result.json", row(variant, SUITE.datasets[name], 0.5, **changes))
            (self.root / root / variant / name / "predictions.json.gz").write_bytes(b"boxes")
            return self.root / root

        one, two, into = add("one", "s", "pill"), add("two", "s", "ball"), self.root / "into"
        with tarfile.open(self.root / "two.tgz", "w:gz") as tar:
            tar.add(two, ".")
            tar.addfile(tarfile.TarInfo("../../evil/result.json"), io.BytesIO())
        self.assertEqual(cloud_run.merge(SUITE, [one, self.root / "two.tgz"], into), {"added": 2, "already there": 0})
        self.assertEqual((into / "s" / "ball" / "predictions.json.gz").read_bytes(), b"boxes")
        self.assertEqual(cloud_run.merge(SUITE, [one], into), {"added": 0, "already there": 1})
        with self.assertRaisesRegex(SystemExit, "other settings"):
            cloud_run.merge(SUITE, [add("three", "s", "pill", fingerprint="0")], into)
        with self.assertRaisesRegex(SystemExit, "another training run"):
            cloud_run.merge(SUITE, [add("four", "s", "pill", training={"best": None, "seconds": 1, "best_sha256": "c"})], into)
        with self.assertRaisesRegex(SystemExit, "has no results"):
            cloud_run.merge(SUITE, [self.root / "into" / "s"], into)


if __name__ == "__main__":
    unittest.main()
