"""Bookkeeping tests of the fine-tuning harness: labels, ground truth, id mapping, results, tables."""

from __future__ import annotations

import dataclasses, importlib.util, json, os, shutil, subprocess, sys, unittest, zipfile
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(p) for p in (HERE, HERE.parent) if str(p) not in sys.path]

from _test_support import make_temp_dir  # noqa: E402
import common, datasets, render_table, run_folo, run_ultralytics, scorer  # noqa: E402
from fake_folo import make_toy_src, toy_spec  # noqa: E402

HAS_PIL, COCO_MISSING = importlib.util.find_spec("PIL") is not None, scorer.missing()


class Labels(unittest.TestCase):
    def test_parse_drops_and_counts_problems(self):
        text = "\n".join(["0 0.5 0.5 0.2 0.2", "0 0.5 0.5 0.2 0.2", "3 0.5 0.5 0.2 0.2", "1 0.5 0.5 0.2",
                          "0.5 0.5 0.5 0.2 0.2", "1 0.95 0.5 0.2 0.2", "1 1.2 0.5 0.1 0.1", ""])
        rows, fixes = datasets.parse_yolo_label(text, nc=2)
        self.assertEqual((fixes, rows[0]), ({"bad_rows": 3, "clipped": 1, "empty": 1, "duplicates": 1}, (0, 0.5, 0.5, 0.2, 0.2)))
        c, cx, cy, w, h = rows[1]
        self.assertEqual(c, 1); self.assertAlmostEqual(cx - w / 2, 0.85, places=6); self.assertAlmostEqual(cx + w / 2, 1.0, places=6)

    def test_six_decimal_edge_box_is_not_clipped(self):
        rows, fixes = datasets.parse_yolo_label("0 0.060937 0.379167 0.121875 0.237500\n", nc=1)
        self.assertEqual((fixes["clipped"], rows), (0, [(0, 0.060937, 0.379167, 0.121875, 0.2375)]))

    def test_format_then_parse_round_trips(self):
        rows = [(0, 0.1, 0.2, 0.05, 0.1), (2, 0.223457, 0.5, 0.3, 0.25)]
        back, fixes = datasets.parse_yolo_label(datasets.format_label(rows), nc=3)
        self.assertEqual((back, any(fixes.values())), (rows, False))

    def test_voc_conversion_matches_ultralytics_voc(self):
        for got, want in zip(datasets.voc_to_yolo(11, 21, 111, 71, 200, 100), (60 / 200, 45 / 100, 100 / 200, 50 / 100)):
            self.assertAlmostEqual(got, want)
        self.assertIsNone(datasets.voc_to_yolo(50, 10, 40, 20, 100, 100))

    def test_ground_truth_is_in_pixels_with_ids_from_one(self):
        gt = datasets.coco_ground_truth([("a.jpg", 200, 100, [(1, 0.5, 0.5, 0.5, 0.2)]), ("b.jpg", 10, 10, [])], ["x", "y"])
        self.assertEqual(([im["id"] for im in gt["images"]], gt["categories"]), ([1, 2], [{"id": 1, "name": "x"}, {"id": 2, "name": "y"}]))
        (a,) = gt["annotations"]
        self.assertEqual((a["image_id"], a["category_id"], a["iscrowd"]), (1, 2, 0))
        for got, want in zip(a["bbox"], [50.0, 40.0, 100.0, 20.0]): self.assertAlmostEqual(got, want)
        self.assertAlmostEqual(a["area"], 2000.0)

    def test_data_yaml_has_no_path_key(self):
        y = datasets.data_yaml(["a b", 'q"x'], ["train", "val"])
        self.assertNotIn("path:", y)
        for part in ("train: images/train", 'names: ["a b", "q\\"x"]', "nc: 2"): self.assertIn(part, y)

    def test_specs_are_complete(self):
        for s in datasets.SPECS.values():
            self.assertEqual((len(s.sha256), len(s.layout_sha256)), (64, 64), s.name)
            self.assertIn(s.eval_split, ("val", "test")); self.assertTrue(s.url.startswith("https://"))
        with self.assertRaises(SystemExit): datasets.pick("bccd,nope")
        self.assertEqual([s.name for s in datasets.pick("signature, bccd")], ["signature", "bccd"])


@unittest.skipUnless(HAS_PIL, "needs Pillow")
class Layout(unittest.TestCase):
    def test_lay_out_writes_the_canonical_layout_deterministically(self):
        spec = toy_spec()
        with make_temp_dir("folo-ft-") as t:
            src, a, b = Path(t) / "src", Path(t) / "a", Path(t) / "b"; make_toy_src(src)
            meta, meta_b = datasets.lay_out(spec, src, a), datasets.lay_out(spec, src, b)
            self.assertEqual((meta["layout_sha256"], meta["splits"]["train"]["images"], meta["splits"]["train"]["boxes"],
                              meta["splits"]["train"]["background_images"], meta["fixes"]), (meta_b["layout_sha256"], 2, 1, 1, {"duplicates": 2}))
            gt = json.loads((a / "annotations" / "instances_val.json").read_text())
            self.assertEqual([im["file_name"] for im in gt["images"]], ["0000.jpg"])
            for got, want in zip(gt["annotations"][0]["bbox"], [10.0, 5.0, 20.0, 10.0]): self.assertAlmostEqual(got, want)
            self.assertEqual((a / "labels" / "train" / "0001.txt").read_text(), "")
            (a / "labels" / "train" / "0001.txt").write_text("0 0.5 0.5 0.1 0.1\n")
            self.assertNotEqual(datasets.layout_digest(a), meta["layout_sha256"])
            (b / "labels" / "train.cache").write_bytes(b"derived")
            self.assertEqual(datasets.layout_digest(b), meta["layout_sha256"])

    def test_a_tampered_cached_dataset_is_laid_out_again_and_refused_by_the_runners(self):
        with make_temp_dir("folo-ft-") as t:
            src, root = Path(t) / "src", Path(t) / "root"; make_toy_src(src)
            archive = root / "_downloads" / "toy.zip"; archive.parent.mkdir(parents=True)
            with zipfile.ZipFile(archive, "w") as z:
                for f in sorted(src.rglob("*")):
                    if f.is_file(): z.write(f, f.relative_to(src).as_posix())
            spec = toy_spec(sha256=datasets.sha256_file(archive))
            spec = dataclasses.replace(spec, layout_sha256=datasets.fetch(spec, root)["layout_sha256"])
            dest = root / "toy"; self.assertEqual(datasets.verify_layout(spec, dest), spec.layout_sha256)
            label = dest / "labels" / "train" / "0000.txt"; good = label.read_text()
            label.write_text("0 0.1 0.1 0.1 0.1\n")
            with self.assertRaises(SystemExit) as e: datasets.verify_layout(spec, dest)
            self.assertIn("changed", str(e.exception))
            meta = datasets.fetch(spec, root)
            self.assertEqual((label.read_text(), meta["layout_sha256"], datasets.verify_layout(spec, dest)), (good, spec.layout_sha256, spec.layout_sha256))
            (dest / "images" / "val" / "0000.jpg").unlink()
            with self.assertRaises(SystemExit): datasets.verify_layout(spec, dest)
            datasets.fetch(spec, root); self.assertTrue((dest / "images" / "val" / "0000.jpg").is_file())


FAKE_ULTRALYTICS = '''
import os; from pathlib import Path; from types import SimpleNamespace
__version__ = "0-fake"
class YOLO:
    def __init__(self, path): self.path = path
    def train(self, data, project, name, **kw):
        if os.environ.get("FAKE_TAMPER") == "1": (Path(data).parent / "labels" / "train" / "0000.txt").write_text("0 0.2 0.2 0.1 0.1\\n")
        save = Path(project) / name; (save / "weights").mkdir(parents=True, exist_ok=True); (save / "weights" / "best.pt").write_bytes(b"fake")
        self.trainer = SimpleNamespace(save_dir=str(save), amp=False)
    def add_callback(self, *a): pass
    def val(self, **kw): raise SystemExit("fake ultralytics: validation reached")
'''
FAKE_TORCH = '__version__ = "0-fake"\nclass cuda: is_available = staticmethod(lambda: False)\nclass version: cuda = None\n'
ULTRALYTICS_DRIVER = '''
import sys; from argparse import Namespace
here, fake, root, work, results, weights, digest = sys.argv[1:]; sys.path[:0] = [fake, here]
import datasets, fake_folo, run_ultralytics
datasets.SPECS["toy"] = fake_folo.toy_spec(layout_sha256=digest)
run_ultralytics.run_one(Namespace(weights=weights, dataset="toy", seed=0, data_root=root, work_dir=work, results=results, epochs=1, imgsz=64, batch=1, device="cpu", workers=None, compute_label=None, jobs=1))
'''


@unittest.skipUnless(HAS_PIL, "needs Pillow")
class UltralyticsRunner(unittest.TestCase):
    def run_one(self, tamper: bool):
        with make_temp_dir("folo-ft-") as t:
            t = Path(t); fake = t / "fake"; (fake / "ultralytics" / "utils").mkdir(parents=True)
            (fake / "ultralytics" / "__init__.py").write_text(FAKE_ULTRALYTICS)
            (fake / "ultralytics" / "utils" / "__init__.py").write_text("SETTINGS = {}\n")
            (fake / "torch.py").write_text(FAKE_TORCH)
            make_toy_src(t / "src"); digest = datasets.lay_out(toy_spec(), t / "src", t / "data" / "toy")["layout_sha256"]
            (t / "yolo26s.pt").write_bytes(b"weights"); driver = t / "driver.py"; driver.write_text(ULTRALYTICS_DRIVER)
            argv = [str(HERE), str(fake), str(t / "data"), str(t / "work"), str(t / "results"), str(t / "yolo26s.pt"), digest]
            env = {**os.environ, "FAKE_TAMPER": "1" if tamper else "0"}; env.pop("PYTHONPATH", None)
            p = subprocess.run([sys.executable, str(driver), *argv], capture_output=True, text=True, env=env, timeout=60)
            return p, sorted((t / "results").glob("*.json")) if (t / "results").is_dir() else []

    def test_a_dataset_changed_during_training_is_refused_before_validation(self):
        p, results = self.run_one(tamper=True)
        self.assertNotEqual(p.returncode, 0); self.assertIn("changed since they were laid out", p.stderr)
        self.assertNotIn("validation reached", p.stderr); self.assertEqual(results, [])
        self.assertIn("validation reached", self.run_one(tamper=False)[0].stderr)


class Scorer(unittest.TestCase):
    GT = {
        "images": [{"id": 1, "file_name": "0001.jpg", "width": 100, "height": 100}, {"id": 2, "file_name": "cat.png", "width": 100, "height": 100}],
        "annotations": [{"id": 1, "image_id": 1, "category_id": 1, "bbox": [10, 10, 20, 20], "area": 400, "iscrowd": 0},
                        {"id": 2, "image_id": 2, "category_id": 2, "bbox": [50, 50, 30, 30], "area": 900, "iscrowd": 0}],
        "categories": [{"id": 1, "name": "a"}, {"id": 2, "name": "b"}],
    }

    def test_ultralytics_records_map_by_file_name_not_stem(self):
        recs = [{"image_id": 1, "file_name": "0001.jpg", "category_id": 1, "bbox": [10, 10, 20, 20], "score": 0.9},
                {"image_id": "cat", "file_name": "cat.png", "category_id": 2, "bbox": [50, 50, 30, 30], "score": 0.8}]
        self.assertEqual([(d["image_id"], d["category_id"]) for d in scorer.ultralytics_to_gt(recs, self.GT, [1, 2])], [(1, 1), (2, 2)])

    def test_coco91_class_map_goes_through_the_class_index(self):
        gt = {**self.GT, "categories": [{"id": 7, "name": "a"}, {"id": 9, "name": "b"}]}
        self.assertEqual(scorer.ultralytics_to_gt([{"image_id": 1, "file_name": "0001.jpg", "category_id": 3, "bbox": [0, 0, 1, 1], "score": 0.5}], gt, class_map=[1, 3])[0]["category_id"], 9)

    def test_mapping_errors_are_loud(self):
        for recs in ([{"image_id": 5, "file_name": "nope.jpg", "category_id": 1, "bbox": [0, 0, 1, 1], "score": 0.5}],
                     [{"image_id": 1, "file_name": "0001.jpg", "category_id": 80, "bbox": [0, 0, 1, 1], "score": 0.5}]):
            with self.assertRaises(ValueError): scorer.ultralytics_to_gt(recs, self.GT, [1, 2])
        for dets in ([{"image_id": 3, "category_id": 1, "bbox": [0, 0, 1, 1], "score": 1}], [{"image_id": 1, "category_id": 0, "bbox": [0, 0, 1, 1], "score": 1}]):
            with self.assertRaises(ValueError): scorer.check_detections(self.GT, dets)

    def test_inverted_boxes_become_empty_false_positives(self):
        dets = [{"image_id": 1, "category_id": 1, "bbox": [10, 10, -5, 20], "score": 0.9}, {"image_id": 1, "category_id": 1, "bbox": [10, 10, 20, 20], "score": 0.5}]
        out, n = scorer.degenerate_to_empty(dets)
        self.assertEqual((n, out[0]["bbox"], out[0]["score"], out[1], dets[0]["bbox"]), (1, [10, 10, 0.0, 20], 0.9, dets[1], [10, 10, -5, 20]))

    @unittest.skipIf(COCO_MISSING, f"needs numpy and pycocotools ({COCO_MISSING})")
    def test_inverted_box_counts_as_a_false_positive(self):
        s = scorer.score(self.GT, [{"image_id": 1, "category_id": 1, "bbox": [10, 10, -20, 20], "score": 0.9},
                                   {"image_id": 1, "category_id": 1, "bbox": [10, 10, 20, 20], "score": 0.5},
                                   {"image_id": 2, "category_id": 2, "bbox": [50, 50, 30, 30], "score": 0.8}])
        self.assertEqual(s["inverted_boxes"], 1); self.assertLess(s["ap"], 1.0); self.assertGreater(s["ap"], 0.5)

    @unittest.skipIf(COCO_MISSING, f"needs numpy and pycocotools ({COCO_MISSING})")
    def test_score_perfect_half_and_empty(self):
        perfect = [{"image_id": 1, "category_id": 1, "bbox": [10, 10, 20, 20], "score": 0.9}, {"image_id": 2, "category_id": 2, "bbox": [50, 50, 30, 30], "score": 0.8}]
        s, half, empty = scorer.score(self.GT, perfect), scorer.score(self.GT, perfect[:1]), scorer.score(self.GT, [])
        self.assertAlmostEqual(s["ap"], 1.0); self.assertAlmostEqual(s["ap50"], 1.0); self.assertEqual(s["images_without_detections"], 0)
        self.assertAlmostEqual(half["ap"], 0.5); self.assertEqual((half["images_without_detections"], empty["ap"], empty["detections"]), (1, 0.0, 0))


def result(tool, dataset, variant, seed, ap, epochs=100, wall=60.0, model=None):
    key = common.RunKey(tool, model or {"folo": "folo-n", "ultralytics": "yolo26n"}[tool], dataset, variant, seed)
    return common.result_record(key, epochs_planned=epochs, metrics={"ap": ap, "ap50": ap + 0.2, "ap75": ap}, train_wall_s=wall, gpu="RTX 4090")


class Results(unittest.TestCase):
    def test_run_key(self):
        k = common.RunKey("folo", "folo-n", "bccd", "pretrained", 2)
        self.assertEqual((k.stem, k.result_path(Path("r")), common.RunKey("ultralytics", "yolo26s", "bccd", "pretrained", 0).stem),
                         ("folo-n-bccd-pretrained-s2", Path("r") / "folo-n-bccd-pretrained-s2.json", "yolo26s-bccd-pretrained-s0"))
        for bad in (("yolo", "yolo26n", "bccd", "pretrained", 0), ("folo", "folo-n", "bccd", "finetuned", 0),
                    ("folo", "yolo26n", "bccd", "pretrained", 0), ("ultralytics", "folo-s", "bccd", "pretrained", 0)):
            with self.assertRaises(ValueError): common.RunKey(*bad)
        self.assertEqual([common.size_of(m) for m in ("folo-n", "yolo26n", "folo-s", "yolo26s", "rtdetr")], ["n", "n", "s", "s", "rtdetr"])
        with self.assertRaises(ValueError): common.result_record(k, colour="red")

    def test_parse_seeds(self):
        self.assertEqual((common.parse_seeds("0,1,2"), common.parse_seeds("0-2,5,1")), ([0, 1, 2], [0, 1, 2, 5]))
        with self.assertRaises(ValueError): common.parse_seeds("")

    def test_summarize_groups_and_marks_partial(self):
        rs = [result("folo", "bccd", "pretrained", 0, 0.5), result("folo", "bccd", "pretrained", 1, 0.6),
              result("ultralytics", "bccd", "pretrained", 0, 0.4), result("ultralytics", "bccd", "pretrained", 1, 0.5),
              result("ultralytics", "bccd", "pretrained", 2, 0.6), result("folo", "bccd", "scratch", 0, 0.1)]
        g = {(x["tool"], x["variant"]): x for x in common.summarize(rs, expected_seeds=3)["groups"]}
        u = g[("ultralytics", "pretrained")]["ap"]
        self.assertAlmostEqual(u["mean"], 0.5)
        self.assertEqual((g[("folo", "pretrained")]["complete"], g[("ultralytics", "pretrained")]["complete"], g[("folo", "scratch")]["complete"],
                          u["min"], u["max"], u["n"], g[("folo", "pretrained")]["seeds"]), (False, True, True, 0.4, 0.6, 3, [0, 1]))

    def test_shared_gpu_times_are_kept_apart(self):
        rs = [{**result("ultralytics", "bccd", "pretrained", s, 0.5, wall=w), "compute": {"concurrent_jobs": c}} for s, w, c in ((0, 100.0, 1), (1, 180.0, 2), (2, 190.0, 2))]
        (g,) = common.summarize(rs)["groups"]
        self.assertEqual((g["train_wall_s"]["mean"], g["train_wall_s"]["n"], g["train_wall_shared_s"]["mean"], g["train_wall_shared_s"]["n"], g["ap"]["n"]), (100.0, 1, 185.0, 2, 3))

    def test_load_results_skips_other_json(self):
        with make_temp_dir("folo-ft-") as t:
            t, r = Path(t), result("folo", "bccd", "pretrained", 0, 0.5)
            common.write_json_atomic(t / "folo-bccd-pretrained-s0.json", r)
            for name, body in (("summary.json", '{"version": 1, "groups": []}'), ("crosscheck-coco.json", '{"folo": {}}'), ("broken.json", "{")):
                (t / name).write_text(body)
            self.assertEqual(common.load_results(t), [r])


class Render(unittest.TestCase):
    META = [{"name": "bccd", "title": "BCCD", "source": "https://x", "domain": "microscopy", "licence": "MIT", "classes": ["a", "b", "c"],
             "eval_split": "test", "splits": {"train": {"images": 205, "boxes": 2804}, "test": {"images": 72, "boxes": 945}}}]

    def test_no_results_renders_an_empty_table_without_numbers(self):
        text, summary = render_table.render([], self.META, epochs=100, seeds=3)
        self.assertIn("folo-n against yolo26n: no 100-epoch run has been measured yet", text); self.assertNotIn("folo-s", text)
        self.assertIn("| bccd | not run | not run | not run |", text); self.assertEqual(summary["runs"], 0)

    def test_partial_results_and_other_epochs(self):
        rs = [result("folo", "bccd", "pretrained", 0, 0.5), result("folo", "bccd", "pretrained", 1, 0.7),
              result("ultralytics", "bccd", "pretrained", 0, 0.4), result("folo", "bccd", "pretrained", 2, 0.9, epochs=3)]
        text, summary = render_table.render(rs, self.META, epochs=100, seeds=3)
        for s in ("**folo-n against yolo26n, partial**: 3 of the 7 runs", "1 result files of runs with another epoch count",
                  "0.600 (0.500–0.700), 2 of 3 seeds", "0.400, 1 of 3 seeds", "+0.200"): self.assertIn(s, text)
        self.assertEqual(summary["ignored_other_epochs"], 1)

    FULL = [("folo", "pretrained", s, 0.5) for s in range(3)] + [("ultralytics", "pretrained", s, 0.6) for s in range(3)] + [("folo", "scratch", 0, 0.1)]

    def full(self, **other):
        """A complete matrix; `other` replaces fields of the Ultralytics runs."""
        same = {"epochs_run": 100, "imgsz": 640, "batch": 16, "eval_split": "test", "versions": {"dataset_layout_sha256": "a" * 64}}
        return [{**result(t, "bccd", v, s, ap), **same, **(other if t == "ultralytics" else {})} for t, v, s, ap in self.FULL]

    def test_two_files_for_one_run_are_refused(self):
        rs = self.full()
        with self.assertRaises(SystemExit) as e: render_table.render(rs[1:] + [rs[2]], self.META, epochs=100, seeds=3)
        self.assertIn("folo-n-bccd-pretrained-s2", str(e.exception))
        smoke = {**rs[0], "epochs_planned": 3}
        self.assertIn("all 7 runs", render_table.render(rs + [smoke, smoke], self.META, epochs=100, seeds=3)[0])

    def test_only_scored_runs_of_the_table_are_counted(self):
        rs = self.full()[1:]
        for extra in ([], [result("folo", "other", "pretrained", 0, 0.9)], [result("ultralytics", "bccd", "pretrained", 3, 0.6)],
                      [result("ultralytics", "bccd", "scratch", 0, 0.1)], [{**self.full()[0], "metrics": None}]):
            self.assertIn("partial**: 6 of the 7 runs", render_table.render(rs + extra, self.META, epochs=100, seeds=3)[0])

    def test_another_seed_does_not_stand_in_for_a_missing_one(self):
        for at, seed in ((1, 3), (4, 9), (6, 7)):
            rs = self.full(); rs[at] = {**rs[at], "seed": seed, "metrics": {**rs[at]["metrics"], "ap": 0.9}}
            text, summary = render_table.render(rs, self.META, epochs=100, seeds=3)
            self.assertIn("partial**: 6 of the 7 runs", text); self.assertIn(f"the seed is not planned: {render_table.run_name(rs[at])}.)", text)
            self.assertNotIn("0.9", text, "nor in the mean"); self.assertEqual(summary["ignored_other_seeds"], [render_table.run_name(rs[at])])

    def test_unequal_settings_are_named(self):
        text = lambda **other: render_table.render(self.full(**other), self.META, epochs=100, seeds=3)[0]
        plain = text()
        self.assertNotIn("Not an equal comparison", plain)
        self.assertEqual(text(imgsz=None, batch=None, eval_split=None, epochs_run=None, versions={"dataset_layout_sha256": None}), plain)
        for other, want in (({"imgsz": 320}, "bccd: image size folo-n 640, yolo26n 320"), ({"batch": 8}, "batch folo-n 16, yolo26n 8"),
                            ({"eval_split": "val"}, "split folo-n test, yolo26n val"), ({"epochs_run": 40}, "epochs run folo-n 100, yolo26n 40"),
                            ({"versions": {"dataset_layout_sha256": "b" * 64}}, "dataset files folo-n aaaaaaaa, yolo26n bbbbbbbb")):
            self.assertIn(want, text(**other))
        self.assertIn("batch folo-n 16, yolo26n auto", text(batch="auto"))
        self.assertIn("dataset files", text(versions={"dataset_layout_sha256": "a" * 63 + "b"}), "all of it is compared")
        unseen = {**self.full()[3], "variant": "scratch", "seed": 0, "batch": 8}
        self.assertEqual(render_table.render(self.full() + [unseen], self.META, epochs=100, seeds=3)[0], plain, "the table has no such run")
        rs = self.full(); rs[0] = {**rs[0], "metrics": None, "train_wall_s": None, "batch": 3}
        self.assertNotIn("Not an equal comparison", render_table.render(rs, self.META, epochs=100, seeds=3)[0], "a run without a score")

    def test_the_published_tables_come_from_the_committed_results(self):
        doc = (HERE.parent.parent / "docs" / "BENCHMARKS.md").read_text(encoding="utf-8")
        text, _ = render_table.render(common.load_results(HERE / "results"), json.loads((HERE / "datasets.json").read_text()), epochs=100, seeds=3)
        self.assertEqual(doc.split(render_table.BEGIN)[1].split(render_table.END)[0].strip("\n"), text.strip("\n"))

    def test_each_size_gets_its_own_table(self):
        rs = [result("folo", "bccd", "pretrained", 0, 0.5), result("folo", "bccd", "pretrained", 0, 0.6, model="folo-s"),
              result("ultralytics", "bccd", "pretrained", 0, 0.7, model="yolo26s")]
        text, summary = render_table.render(rs, self.META, epochs=100, seeds=3)
        for s in ("**folo-n against yolo26n, partial**: 1 of the 7 runs", "**folo-s against yolo26s, partial**: 2 of the 7 runs",
                  "| folo-s fine-tuned AP | AP50 | yolo26s fine-tuned AP |", "-0.100"): self.assertIn(s, text)
        self.assertLess(text.index("folo-n against"), text.index("folo-s against")); self.assertEqual(len(summary["groups"]), 3)
        rs.append(result("folo", "bccd", "pretrained", 0, 0.8, model="folo2-s"))
        text, _ = render_table.render(rs, self.META, epochs=100, seeds=3)
        self.assertIn("folo-s against yolo26s", text); self.assertIn("folo2-s against yolo26s", text)

    def test_update_replaces_between_markers_only(self):
        with make_temp_dir("folo-ft-") as t:
            doc = Path(t) / "B.md"; doc.write_text(f"head\n{render_table.BEGIN}\nold\n{render_table.END}\ntail\n")
            render_table.update(doc, "new\n")
            self.assertEqual(doc.read_text(), f"head\n{render_table.BEGIN}\nnew\n{render_table.END}\ntail\n")
            doc.write_text("no markers")
            with self.assertRaises(SystemExit): render_table.update(doc, "x")


class Runners(unittest.TestCase):
    def test_dangling_destination_does_not_hide_a_missing_source(self):
        with make_temp_dir("folo-ft-") as t, patch.object(Path, "is_symlink", return_value=True):
            src = Path(t) / "missing.jpg"
            with self.assertRaises(FileNotFoundError) as ctx: common.link_or_copy(src, Path(t) / "dangling.jpg")
            self.assertEqual(Path(ctx.exception.filename), src)

    def test_parse_compute_keeps_colons_in_the_offer(self):
        self.assertEqual(run_folo.parse_compute("cc_1f2e:NVIDIA GeForce RTX 4090@community", 0.5, None),
                         {"connection_id": "cc_1f2e", "offer_id": "NVIDIA GeForce RTX 4090@community", "max_hours": 0.5})
        self.assertEqual((run_folo.parse_compute("cc:a:b", 1, 20)["offer_id"], run_folo.parse_compute(None, 0.5, None)), ("a:b", None))
        with self.assertRaises(SystemExit): run_folo.parse_compute("cc_only", 0.5, None)

    def test_train_config(self):
        class A: epochs, batch, imgsz, weights, device = 100, 16, 640, "folo-n", "cpu"
        key = common.RunKey("folo", "folo-n", "bccd", "pretrained", 1)
        pre = run_folo.train_config(key, "ds_1", A, None, "ft-x")
        self.assertEqual((pre["weights"], pre["seed"], pre["epochs"], pre["batch"], pre["imgsz"], pre["arch"], pre["device"], pre["name"],
                          run_folo.train_config(key, "ds_1", A, None, "ft-x", "m_ef99259f")["weights"]),
                         ("folo-n", 1, 100, 16, 640, "folo-n", "cpu", "ft-x", "m_ef99259f"))
        self.assertNotIn("compute", pre); self.assertNotIn("optimizer", pre)
        scr = run_folo.train_config(common.RunKey("folo", "folo-s", "bccd", "scratch", 0), "ds_1", A, {"connection_id": "c"}, "ft-y")
        self.assertNotIn("weights", scr); self.assertEqual((scr["compute"], scr["arch"], scr["device"]), ({"connection_id": "c"}, "folo-s", "auto"))

    def test_reap_touches_only_its_own_runs(self):
        class FakeApi:
            deleted = []
            get = lambda self, path: {"instances": [{"id": "ci_mine", "name": "a", "run_id": "run_mine", "status": "running"},
                                                    {"id": "ci_other", "name": "b", "run_id": "run_other", "status": "running"},
                                                    {"id": "ci_old", "name": "c", "run_id": "run_mine", "status": "terminated"}]}
            def call(self, method, path): self.deleted.append(path); return {"status": "terminated"}
        m = run_folo.Matrix.__new__(run_folo.Matrix); m.api, m.log = FakeApi(), lambda msg: None
        self.assertEqual((m.reap(set()), m.api.deleted), ([], []))
        self.assertEqual((m.reap({"run_mine"}), m.api.deleted), ([], ["/api/cloud/instances/ci_mine"]))

    def test_scorer_imports_are_checked_up_front(self):
        old, scorer.NEEDS = scorer.NEEDS, ("folo_no_such_module",)
        try:
            self.assertIn("folo_no_such_module", scorer.missing())
            with self.assertRaises(SystemExit) as e: scorer.require()
            self.assertIn(sys.executable, str(e.exception)); self.assertIn("Nothing was started", str(e.exception))
        finally:
            scorer.NEEDS = old

    def test_wall_seconds(self):
        self.assertAlmostEqual(run_folo.wall_seconds({"started": "2026-11-10T10:00:00Z", "finished": "2026-11-10T10:02:30.5Z"}), 150.5)
        self.assertIsNone(run_folo.wall_seconds({"started": None, "finished": None}))

    def test_ultralytics_weights(self):
        self.assertEqual(run_ultralytics.model_name(Path("w/yolo26s.pt")), "yolo26s")
        with make_temp_dir("folo-ft-") as t:
            fake, other = Path(t) / "yolo26n.pt", Path(t) / "yolo26s.pt"
            fake.write_bytes(b"not the published file"); other.write_bytes(b"x")
            with self.assertRaises(SystemExit): run_ultralytics.ensure_weights(fake, False)
            self.assertEqual(run_ultralytics.ensure_weights(other, False), datasets.sha256_file(other))
            with self.assertRaises(SystemExit): run_ultralytics.ensure_weights(Path(t) / "missing.pt", True)

    def test_run_order(self):
        names = ["brain-tumor", "bccd"]
        self.assertEqual(run_ultralytics.run_order([0, 1], names, "seed"), [(0, "brain-tumor"), (0, "bccd"), (1, "brain-tumor"), (1, "bccd")])
        self.assertEqual(run_ultralytics.run_order([0, 1], names, "dataset"), [(0, "brain-tumor"), (1, "brain-tumor"), (0, "bccd"), (1, "bccd")])

    def test_epochs_in_results_csv(self):
        with make_temp_dir("folo-ft-") as t:
            p = Path(t) / "results.csv"; self.assertIsNone(run_ultralytics.epochs_in(p))
            p.write_text("epoch,loss\n1,2\n2,1\n\n"); self.assertEqual(run_ultralytics.epochs_in(p), 2)

    def test_ultralytics_pod_scripts_are_standalone_without_bench_common(self):
        with make_temp_dir("folo-ft-pod-") as t:
            pod_dir = Path(t) / "pod"; pod_dir.mkdir()
            for name in ("datasets.py", "common.py", "scorer.py", "run_ultralytics.py"): shutil.copyfile(HERE / name, pod_dir / name)
            env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
            code = ("import sys, pathlib; sys.path.insert(0, '.'); import common, datasets, scorer, run_ultralytics; "
                    "p = pathlib.Path('probe.json'); common.write_json_atomic(p, {'ok': True}); assert len(datasets.sha256_file(p)) == 64")
            p = subprocess.run([sys.executable, "-I", "-c", code], cwd=pod_dir, capture_output=True, text=True, env=env, timeout=30)
            self.assertEqual(p.returncode, 0, p.stderr)
            for script in ("datasets.py", "run_ultralytics.py"):
                hp = subprocess.run([sys.executable, "-I", str(pod_dir / script), "--help"], cwd=pod_dir, capture_output=True, text=True, env=env, timeout=30)
                self.assertEqual(hp.returncode, 0, hp.stderr)


if __name__ == "__main__":
    unittest.main()
