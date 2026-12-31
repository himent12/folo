"""box_fit.py on small made-up scenes. No GPU and no network; one test compares with pycocotools."""

from __future__ import annotations

import contextlib, gzip, io, json, sys, unittest
from pathlib import Path
from unittest import mock

try:
    import numpy as np
except ImportError as e:
    raise unittest.SkipTest("numpy is needed") from e

_HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(p) for p in (_HERE, _HERE.parent) if str(p) not in sys.path]

from _common import read_json, write_json  # noqa: E402
from _test_support import TempDirCase  # noqa: E402
import box_fit, scoring  # noqa: E402
from box_fit import Scene, averaged, gain, losses, shared  # noqa: E402
from test_runners import toy_suite, toy_truth  # noqa: E402


def dets(gt: dict, change=lambda i, box: box, score=lambda i: 0.9) -> list[dict]:
    """One detection per object, with a changed box."""
    return [{"image_id": a["image_id"], "category_id": a["category_id"], "bbox": [float(v) for v in change(i, a["bbox"])], "score": score(i)} for i, a in enumerate(gt["annotations"])]


def noisy(gt: dict, *noise: np.ndarray) -> list[dict]:
    """Detections whose left, top, right and bottom edges are off by the sum of `noise`, in pixels."""
    off = sum(noise)
    return dets(gt, lambda i, b: [b[0] + off[i, 0], b[1] + off[i, 1], b[2] + off[i, 2] - off[i, 0], b[3] + off[i, 3] - off[i, 1]])


class Losses(unittest.TestCase):
    def setUp(self) -> None:
        self.gt = toy_truth(images=20, boxes=10)  # 200 squares of 40 px

    def test_perfect_boxes_lose_nothing(self) -> None:
        got = losses(Scene(self.gt, dets(self.gt)))
        for part in ("missed", "confidence", "fit", "centre", "size", "order"):
            self.assertAlmostEqual(got[part], 0, msg=part)
        self.assertAlmostEqual(got["ap"], 1)

    def test_a_shift_is_a_centre_error_and_a_growth_a_size_error(self) -> None:
        for change, part, other, opposite in ((lambda i, b: [b[0] + 6, b[1], b[2], b[3]], "centre", "size", -1), (lambda i, b: [b[0] - 4, b[1] - 4, b[2] + 8, b[3] + 8], "size", "centre", 1)):
            with self.subTest(part):
                got = losses(Scene(self.gt, dets(self.gt, change)))
                self.assertGreater(got["fit"], 0.3)
                self.assertAlmostEqual(got[part], got["fit"])
                self.assertAlmostEqual(got[other], 0)
                self.assertAlmostEqual(got["opposite"], opposite)

    def test_the_losses_add_up(self) -> None:
        rng = np.random.default_rng(1)
        found = noisy(self.gt, rng.normal(0, 4, (200, 4)))
        for d in found:
            d["score"] = float(rng.random())
        found += [{"image_id": i, "category_id": 0, "bbox": [500, 500, 30, 30], "score": 0.8} for i in range(10)]
        got = losses(Scene(self.gt, found[20:]))
        self.assertAlmostEqual(got["ap"] + got["missed"] + got["confidence"] + got["fit"], 1)
        self.assertAlmostEqual(got["centre"] + got["size"], got["fit"])
        for part in ("missed", "confidence", "fit", "centre", "size", "order"):
            self.assertGreater(got[part], 0.01, part)
        self.assertLess(abs(got["opposite"]), 0.2, "independent edges")
        self.assertAlmostEqual(got["centre"], got["size"], delta=0.04)

    def test_boxes_that_are_all_too_large_do_not_pass_for_independent_edges(self) -> None:
        got = losses(Scene(self.gt, noisy(self.gt, np.random.default_rng(1).normal(0, 1, (200, 4)), np.tile([-4.0, -4, 4, 4], (200, 1)))))
        self.assertGreater(got["opposite"], 0.8)
        self.assertGreater(got["size"], 3 * got["centre"])

    def test_order_counts_loose_boxes_that_outrank_tight_ones(self) -> None:
        def loose(i, b):
            return [b[0], b[1], b[2] * (0.7 if i % 4 < 2 else 1), b[3]]
        wrong = losses(Scene(self.gt, dets(self.gt, loose, lambda i: 0.9 if i % 4 < 2 else 0.5)))
        right = losses(Scene(self.gt, dets(self.gt, loose, lambda i: 0.5 if i % 4 < 2 else 0.9)))
        self.assertAlmostEqual(right["order"], 0)
        self.assertAlmostEqual(wrong["ap"] + wrong["order"], right["ap"])
        self.assertGreater(wrong["order"], 0.05)
        self.assertAlmostEqual(wrong["ap50"], right["ap50"])

    def test_sizes_are_those_at_the_network_input(self) -> None:
        for im in self.gt["images"]:
            im["width"] = 2560
        rows = losses(Scene(self.gt, dets(self.gt, lambda i, b: [b[0] - 4, b[1], b[2] + 4, b[3]])))["input_sizes"]
        self.assertEqual([r["boxes"] for r in rows], [200, 0, 0, 0])
        self.assertEqual((rows[0]["found50"], rows[0]["found75"]), (200, 200))
        # Three edges of each box are right and one is 4 px off in the photo, which is 1 px at 640.
        self.assertEqual(rows[0]["edge_px"], 0)
        rows = losses(Scene(self.gt, dets(self.gt, lambda i, b: [b[0] - 4, b[1] - 4, b[2] + 8, b[3] + 8])))["input_sizes"]
        self.assertAlmostEqual(rows[0]["edge_px"], 1)

    def test_no_detections(self) -> None:
        got = losses(Scene(self.gt, []))
        self.assertEqual((got["ap"], got["missed"], got["confidence"], got["fit"], got["opposite"]), (0, 1, 0, 0, None))

    def test_crowds_are_refused(self) -> None:
        self.gt["annotations"][0]["iscrowd"] = 1
        with self.assertRaisesRegex(ValueError, "crowd"):
            Scene(self.gt, [])

    @staticmethod
    def between_two() -> tuple[dict, list[dict]]:
        """The first box overlaps both objects equally; the second box fits only the first object."""
        gt = {"images": [{"id": 0, "file_name": "0.jpg", "width": 640, "height": 640}], "categories": [{"id": 1, "name": "a"}],
              "annotations": [{"id": i, "image_id": 0, "category_id": 1, "bbox": [x, 50, 40, 40], "area": 1600, "iscrowd": 0} for i, x in enumerate((100, 108))]}
        return gt, [{"image_id": 0, "category_id": 1, "bbox": [x, 50, 40, 40], "score": s} for x, s in ((104, 0.9), (88, 0.8))]

    def test_of_two_equal_overlaps_the_later_object_is_taken_as_in_coco(self) -> None:
        self.assertEqual(Scene(*self.between_two()).match[0].tolist(), [1, 0])

    @staticmethod
    def row(objects: list[list[float]], found: list[list[float]]) -> tuple[dict, list[dict]]:
        """One image with one class. All boxes have the same score."""
        return ({"images": [{"id": 0, "file_name": "0.jpg", "width": 640, "height": 640}], "categories": [{"id": 1, "name": "a"}],
                 "annotations": [{"id": i, "image_id": 0, "category_id": 1, "bbox": b, "area": b[2] * b[3], "iscrowd": 0} for i, b in enumerate(objects)]},
                [{"image_id": 0, "category_id": 1, "bbox": b, "score": 0.9} for b in found])

    def test_an_overlap_just_below_the_threshold_is_no_hit(self) -> None:
        # 0.1 + 4 - 0.1 is a little less than 4, so this overlap is a little less than 0.5.
        self.assertEqual(Scene(*self.row([[0.1, 0, 4, 1]], [[0, 0, 8, 1]])).ap[0], 0)
        self.assertAlmostEqual(Scene(*self.row([[0, 0, 4, 1]], [[0, 0, 8, 1]])).ap[0], 1)
        # The same for 0.8, where the box is a hit at the lower thresholds.
        self.assertEqual(np.flatnonzero(Scene(*self.row([[0.1, 0, 4, 1]], [[0, 0, 5, 1]])).ap).tolist(), [0, 1, 2, 3, 4, 5])
        self.assertEqual(np.flatnonzero(Scene(*self.row([[0, 0, 4, 1]], [[0, 0, 5, 1]])).ap).tolist(), [0, 1, 2, 3, 4, 5, 6])

    def test_a_perfect_ranking_loses_nothing_to_confidence(self) -> None:
        objects = [[50 * i, 0, 10, 10] for i in range(3)]
        for found in range(4):
            with self.subTest(found=found):
                got = losses(Scene(*self.row(objects, objects[:found])))
                self.assertAlmostEqual(got["confidence"], 0, places=12)
                self.assertAlmostEqual(got["missed"], 1 - (0, 34, 67, 101)[found] / 101)

    def test_order_changes_nothing_if_all_scores_are_equal(self) -> None:
        gt, found = self.row([[0, 0, 10, 10], [20, 0, 10, 10]], [[0, 0, 8, 10], [20, 0, 10, 10]])
        self.assertAlmostEqual(losses(Scene(gt, found))["order"], 0)
        found[0]["score"] = 0.95
        self.assertGreater(losses(Scene(gt, found))["order"], 0.05)

    def test_order_can_split_a_tie_if_the_scores_are_mixed(self) -> None:
        gt, found = self.row([[x, 0, 10, 10] for x in (0, 20, 40)], [[0, 0, 8, 10], [20, 0, 10, 10], [40, 0, 10, 10]])
        for d, score in zip(found, (0.9, 0.8, 0.8)):
            d["score"] = score
        scene = Scene(gt, found)
        self.assertEqual(scene.reordered().tolist(), [0.8, 0.9, 0.8])  # of the two tight boxes, the first in the file goes first
        self.assertEqual(scene.score.tolist(), [0.9, 0.8, 0.8])
        # At IoU 0.85 to 0.95 only the tight boxes count. Precision at the 67 recall points they reach rises from 2/3 to 1 for 34
        # of them. For the other 33 it stays 2/3: the loose box now ties with the second tight one and comes before it.
        self.assertAlmostEqual(losses(scene)["order"], 0.03366337, places=8)
        for d in found:
            d["score"] = 0.8
        self.assertAlmostEqual(losses(Scene(gt, found))["order"], 0)

    @unittest.skipIf(scoring.missing(), f"pycocotools is needed: {scoring.missing()}")
    def test_matching_agrees_with_pycocotools_in_crowded_scenes_with_ties(self) -> None:
        self.assertEqual(scoring.score(*self.between_two())["ap_by_iou"], Scene(*self.between_two()).ap.tolist())
        for x, width, whole in ((0.1, 4, 8), (0, 4, 8), (0.1, 4, 5), (0, 4, 5)):
            edge = self.row([[x, 0, width, 1]], [[0, 0, whole, 1]])
            self.assertEqual(scoring.score(*edge)["ap_by_iou"], Scene(*edge).ap.tolist())
        rng = np.random.default_rng(7)
        for trial in range(5):
            gt = {"images": [{"id": int(i), "file_name": f"{i}.jpg", "width": 640, "height": 480} for i in rng.permutation(12)], "categories": [{"id": c, "name": str(c)} for c in (5, 2, 9)], "annotations": []}
            found = []
            for n in range(150):
                box = [*rng.integers(0, 120, 2).tolist(), *rng.integers(20, 60, 2).tolist()]
                gt["annotations"].append({"id": n, "image_id": int(rng.integers(12)), "category_id": int(rng.choice([5, 2])), "bbox": box, "area": box[2] * box[3], "iscrowd": 0})
                for _ in range(rng.integers(0, 4)):
                    near = gt["annotations"][int(rng.integers(len(gt["annotations"])))]
                    found.append({"image_id": near["image_id"], "category_id": int(rng.choice([near["category_id"], 9])), "bbox": [float(v) for v in np.maximum(np.array(near["bbox"]) + rng.integers(-4, 5, 4), 0)], "score": float(rng.integers(1, 9)) / 10})
            with self.subTest(trial=trial):
                want, scene = scoring.score(gt, found), Scene(gt, found)
                np.testing.assert_allclose(scene.ap, want["ap_by_iou"], atol=1e-12)
                self.assertAlmostEqual(len(scene.hit) / 150, sum(r["found50"] for r in want["input_sizes"]) / 150)


class Pairs(unittest.TestCase):
    def setUp(self) -> None:
        self.gt, rng = toy_truth(images=40, boxes=10), np.random.default_rng(3)
        self.noise = [rng.normal(0, 2, (400, 4)) for _ in range(3)]

    def test_errors_of_the_labels_are_shared_and_those_of_the_models_are_not(self) -> None:
        label, one, two = self.noise
        a, b = Scene(self.gt, noisy(self.gt, one)), Scene(self.gt, noisy(self.gt, two))
        self.assertAlmostEqual(shared(a, a)["shared"], 1)
        self.assertAlmostEqual(shared(a, b)["shared"], 0, delta=0.08)
        half = shared(Scene(self.gt, noisy(self.gt, label, one)), Scene(self.gt, noisy(self.gt, label, two)))
        self.assertEqual(half["objects"], 400)
        self.assertAlmostEqual(half["shared"], 0.5, delta=0.08)
        self.assertAlmostEqual(half["shuffled"], 0, delta=0.08)

    def test_the_control_never_pairs_an_object_with_itself(self) -> None:
        for images in (20, 21, 40):
            gt = toy_truth(images=images, boxes=1)
            for wrong in range(images):
                scene = Scene(gt, dets(gt, lambda i, b, at=wrong: [b[0] + 2 * (i == at), *b[1:]]))
                self.assertEqual((shared(scene, scene)["shared"], shared(scene, scene)["shuffled"]), (1, 0), (images, wrong))

    def test_an_offset_common_to_all_objects_shows_in_the_control(self) -> None:
        scene = Scene(self.gt, dets(self.gt, lambda i, b: [b[0] + 2, *b[1:]]))
        self.assertAlmostEqual(shared(scene, scene)["shuffled"], 1)

    def test_the_size_of_the_errors_is_told_apart_from_their_direction(self) -> None:
        got = shared(Scene(self.gt, noisy(self.gt, self.noise[0])), Scene(self.gt, noisy(self.gt, self.noise[0] / 2)))
        self.assertAlmostEqual(got["shared"], 1)
        self.assertAlmostEqual(got["ratio"], 0.5)
        self.assertEqual(got["same_direction"], 1)

    def test_a_few_loose_boxes_do_not_decide_the_direction(self) -> None:
        _, one, two = (n / 4 for n in self.noise)
        common = np.zeros((400, 4))
        common[:20] = 6
        got = shared(Scene(self.gt, noisy(self.gt, common, one)), Scene(self.gt, noisy(self.gt, common, two)))
        self.assertGreater(got["shared"], 0.7)
        self.assertAlmostEqual(got["same_direction"], 0.5, delta=0.06)

    def test_a_better_partner_is_no_gain_by_itself(self) -> None:
        worse, better = Scene(self.gt, noisy(self.gt, self.noise[0])), Scene(self.gt, noisy(self.gt, self.noise[0] / 2))
        self.assertGreater(averaged(worse, better)["boxes"], 0.05)
        self.assertAlmostEqual(gain(worse, better)["boxes"], 0, delta=0.02)
        a, b = Scene(self.gt, noisy(self.gt, self.noise[1])), Scene(self.gt, noisy(self.gt, self.noise[2]))
        got = gain(a, b)
        self.assertGreater(got["boxes"], 0.03)
        self.assertEqual(got["each"], [averaged(a, b)["both"], averaged(b, a)["both"]])

    def test_averaging_helps_only_against_errors_that_are_not_shared(self) -> None:
        label, one, two = self.noise
        a, b, same = Scene(self.gt, noisy(self.gt, one)), Scene(self.gt, noisy(self.gt, two)), Scene(self.gt, noisy(self.gt, label))
        self.assertGreater(averaged(a, b)["boxes"], 0.03)
        for gain in averaged(same, same).values():
            self.assertAlmostEqual(gain, 0)

    def test_averaged_confidence_sinks_false_alarms_that_only_one_model_has(self) -> None:
        alarm = [{"image_id": i, "category_id": 0, "bbox": [500, 500, 30, 30], "score": 0.95} for i in range(40)]
        gain = averaged(Scene(self.gt, dets(self.gt) + alarm), Scene(self.gt, dets(self.gt)))
        self.assertGreater(gain["confidence"], 0.05)
        self.assertAlmostEqual(gain["boxes"], 0)
        self.assertAlmostEqual(gain["both"], gain["confidence"])

    def test_a_box_is_averaged_with_one_partner_only(self) -> None:
        gt = toy_truth(images=1, boxes=1)
        a = Scene(gt, dets(gt) + [{"image_id": 0, "category_id": 0, "bbox": [12, 10, 40, 40], "score": 0.6}])
        b = Scene(gt, dets(gt, score=lambda i: 0.7))
        with mock.patch.object(a, "matched", wraps=a.matched) as asked:
            averaged(a, b)
        np.testing.assert_allclose(asked.call_args.args[1], [0.8, 0.3])

    def test_few_common_objects_say_nothing(self) -> None:
        gt = toy_truth(images=2, boxes=2)
        self.assertEqual(shared(Scene(gt, dets(gt)), Scene(gt, dets(gt))), {"objects": 4, "shared": None, "same_direction": None, "ratio": None, "shuffled": None})


class Program(TempDirCase):
    def setUp(self) -> None:
        super().setUp()
        self.data, self.out = self.root / "data", self.root / "out"
        self.suite, self.gt = toy_suite(self.data, {"alpha": "Aerial", "beta": "Sport"}), toy_truth()
        patch = mock.patch.object(box_fit, "load_suite", lambda: self.suite)
        patch.start(); self.addCleanup(patch.stop)
        for variant, shift in (("n", 4), ("s", 2)):
            for dataset in ("alpha", "beta"):
                self.save(variant, dataset, dets(self.gt, lambda i, b, by=shift: [b[0] + by, *b[1:]]))

    def save(self, variant: str, dataset: str, found: list[dict]) -> None:
        folder, ap = self.out / variant / dataset, Scene(self.gt, found).ap
        write_json(folder / "result.json", {"variant": variant, "dataset": dataset, "metrics": {"ap": float(ap.mean())}, "ap_by_iou": ap.tolist(), "identity": {"test": {"imgsz": 640}}})
        with gzip.open(folder / "predictions.json.gz", "wt", encoding="utf-8") as f:
            json.dump(found, f)

    def run_main(self, *args: str) -> str:
        with contextlib.redirect_stdout(io.StringIO()) as said:
            self.assertEqual(box_fit.main(["--data", str(self.data), "--results", str(self.out), *args]), 0)
        return said.getvalue()

    def refused(self, *args: str) -> str:
        with self.assertRaises(SystemExit) as stop:
            self.run_main(*args)
        return str(stop.exception)

    def test_it_explains_finished_runs_and_changes_nothing(self) -> None:
        before = {p: p.read_bytes() for p in self.root.rglob("*") if p.is_file()}
        text = self.run_main("--variants", "n,s")
        for part in ("2 datasets", "| Aerial | n | 1 | 6 |", "| n | s | 12 |", "## By object size"):
            self.assertIn(part, text)
        self.assertEqual({p: p.read_bytes() for p in self.root.rglob("*") if p.is_file()}, before)
        self.run_main("--variants", "n", "--datasets", "beta", "--json", str(self.root / "new" / "fit.json"))
        saved = read_json(self.root / "new" / "fit.json")
        self.assertEqual((saved["datasets"], saved["pairs"]), (["beta"], []))
        row = saved["losses"]["n"]["beta"]
        self.assertAlmostEqual(row["ap"] + row["missed"] + row["confidence"] + row["fit"], 1)
        self.assertNotIn("Two variants", self.run_main("--variants", "n"))

    def test_boxes_that_do_not_belong_to_the_result_are_refused(self) -> None:
        path = self.out / "n" / "alpha" / "predictions.json.gz"
        with gzip.open(path, "wt", encoding="utf-8") as f:
            json.dump(dets(self.gt), f)
        self.assertIn("were changed", self.refused("--variants", "n"))
        path.unlink()
        self.assertIn("is missing", self.refused("--variants", "n"))

    def test_what_is_not_there_is_named(self) -> None:
        (self.out / "s" / "beta" / "result.json").unlink()
        self.assertIn("1 dataset.", self.run_main("--variants", "n,s"))
        self.assertIn("beta", self.refused("--variants", "n,s", "--datasets", "alpha,beta"))
        self.assertIn("no results of x", self.refused("--variants", "n,x"))
        self.assertIn("selects nothing", self.refused("--variants", " , "))


if __name__ == "__main__":
    unittest.main()
