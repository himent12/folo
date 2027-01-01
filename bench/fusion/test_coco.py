"""Weighted match records against COCOeval on sets whose drawn images are really copied."""

import contextlib
import io
import itertools
import pickle
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np

FUSION_DIR = Path(__file__).resolve().parent
sys.path[:0] = [str(FUSION_DIR), str(FUSION_DIR.parent)]
from _common import load_coco_quiet, run_cocoeval_quiet  # noqa: E402
from _test_support import TempDirCase  # noqa: E402
import bootstrap  # noqa: E402
import coco  # noqa: E402

HIT, NEAR, AWAY = 10, 13, 200  # x of a 20 px box: on the first object, IoU 0.74 with it, on nothing


def truth(image, x=HIT, category=1, crowd=0):
    return {"image_id": image, "category_id": category, "bbox": [x, 10, 20, 20], "area": 400, "iscrowd": crowd}


def detection(image, x, score, category=1):
    return [image, x, 10, 20, 20, score, category]


def evaluate(images, truths, detections):
    """COCOeval on one copy of every entry of `images`, in that order. An image may appear several times."""
    copies = list(enumerate(images, 1))
    annotations = [{**t, "image_id": new} for new, old in copies for t in truths if t["image_id"] == old]
    gt = load_coco_quiet({"info": {}, "images": [{"id": new} for new, _ in copies], "categories": [{"id": 1}, {"id": 2}],
                          "annotations": [{**t, "id": k} for k, t in enumerate(annotations, 1)]})
    return run_cocoeval_quiet(gt, np.array([[new, *d[1:]] for new, old in copies for d in detections if d[0] == old], dtype=float))


def weighted(records, weights):
    return coco.ap_from_records(records, np.array(weights), bootstrap.REC_THRS)


class MatchRecordTests(TempDirCase):
    def test_tied_hit_and_false_alarm_repeat_with_their_image(self):
        for boxes, expected in [
            # Precision is 1, 2/3 and 3/5 at the recalls that end after 51 and 101, or 34, 67 and 101 thresholds.
            ((HIT, AWAY), (1, (51 + 50 * 2 / 3) / 101, (34 + 33 * 2 / 3 + 34 * 3 / 5) / 101)),
            ((AWAY, HIT), (1 / 2, 1 / 2, 1 / 2)),
        ]:
            scene = [truth(1)], [detection(1, x, 0.5) for x in boxes]
            records, _ = coco.match_records(evaluate([1], *scene))
            for copies, ap in enumerate(expected, 1):
                with self.subTest(boxes=boxes, copies=copies):
                    self.assertAlmostEqual(weighted(records, [copies]), ap, delta=1e-12)
                    self.assertAlmostEqual(evaluate([1] * copies, *scene).stats[0], ap, delta=1e-12)

    def test_every_resample_of_four_images_equals_real_copies(self):
        images = [1, 2, 3, 4]
        truths = [truth(1), truth(1, 60), truth(2), truth(2, 100, crowd=1), truth(3), truth(1, category=2)]
        detections = [
            # Image 1: a tie of hit, false alarm and hit, one box that only hits below IoU 0.75, and a lower score.
            detection(1, HIT, 0.5), detection(1, AWAY, 0.5), detection(1, 60, 0.5), detection(1, AWAY, 0.25),
            detection(1, NEAR, 0.75), detection(1, AWAY, 0.75),
            # Image 2: the same score as image 1, where the crowd box is ignored. Image 3: a false alarm first, then the hit.
            detection(2, AWAY, 0.5), detection(2, 100, 0.5), detection(2, HIT, 0.5),
            detection(3, AWAY, 0.5), detection(3, HIT, 0.5),
            # Image 4 has no object. Category 2 is missing from most draws.
            detection(4, AWAY, 0.5), detection(4, AWAY, 0.5), detection(1, AWAY, 0.5, 2), detection(1, HIT, 0.5, 2),
        ]
        records, positions = coco.match_records(evaluate(images, truths, detections))
        self.assertEqual(positions, {1: 0, 2: 1, 3: 2, 4: 3})
        draws = list(itertools.combinations_with_replacement(images, 4))
        self.assertEqual(len(draws), 35)
        unmarked = [{**r, "blocks": None} for r in records]
        changed = 0
        for draw in draws:
            weights = np.bincount(draw, minlength=5)[1:]
            expected = evaluate(draw, truths, detections).stats[0]
            with self.subTest(draw=draw):
                self.assertAlmostEqual(weighted(records, weights), expected, delta=1e-12)
            changed += abs(weighted(unmarked, weights) - expected) > 1e-3
        self.assertGreater(changed, 0)  # the fixture does depend on the order inside a tie
        self.assertEqual(weighted(records, [1] * 4), weighted(unmarked, [1] * 4))

    def test_marks_only_ties_that_can_change_ap(self):
        truths = [truth(1), truth(1, 60), truth(2), truth(1, 100, crowd=1)]
        for name, detections, blocks in [
            ("different scores", [detection(1, HIT, 0.5), detection(1, AWAY, 0.25)], None),
            ("equal scores in two images", [detection(1, HIT, 0.5), detection(2, AWAY, 0.5)], None),
            ("two hits", [detection(1, HIT, 0.5), detection(1, 60, 0.5)], None),
            ("two false alarms", [detection(1, AWAY, 0.5), detection(1, AWAY, 0.5)], None),
            ("a hit and an ignored box", [detection(1, HIT, 0.5), detection(1, 100, 0.5)], None),
            ("a hit and a false alarm", [detection(2, HIT, 0.75), detection(1, HIT, 0.5), detection(1, AWAY, 0.5),
                                         detection(1, AWAY, 0.25), detection(1, AWAY, 0.25)], [0, 1, 3, 4]),
        ]:
            with self.subTest(name):
                marked = coco.match_records(evaluate([1, 2], truths, detections))[0][0]["blocks"]
                self.assertEqual(marked if marked is None else marked.tolist(), blocks)

    def test_empty_detections(self):
        ev = evaluate([1, 2], [truth(1)], [detection(2, AWAY, 0.5, 2)])  # category 1 has an object and no detection
        records, _ = coco.match_records(ev)
        self.assertEqual([weighted(records, w) for w in ([1, 1], [2, 0], [0, 2])], [0, 0, -1])

    def test_bootstrap_warns_about_records_without_marked_ties(self):
        new = coco.match_records(evaluate([1, 2], [truth(1), truth(2)], [detection(1, HIT, 0.5), detection(1, AWAY, 0.5)]))
        old = [r and {k: v for k, v in r.items() if k != "blocks"} for r in new[0]], new[1]
        for name, records in (("new", new), ("old", old)):
            (self.root / f"{name}.pkl").write_bytes(pickle.dumps(records))
        for names, warned in ((["new", "new"], ""), (["new", "old"], "warning: old: ")):
            out, err = io.StringIO(), io.StringIO()
            with patch.object(sys, "argv", ["bootstrap.py", str(self.root), *names, "--n", "4", "--workers", "1"]), \
                    patch.object(bootstrap, "ProcessPoolExecutor", InProcess), \
                    contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                bootstrap.main()
            self.assertTrue(err.getvalue().startswith(warned) and bool(err.getvalue()) == bool(warned), err.getvalue())
            self.assertIn("(4 paired image resamples)", out.getvalue())


class InProcess:
    """Runs the bootstrap workers in the test process."""

    def __init__(self, _workers, initializer, initargs):
        initializer(*initargs)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False

    def map(self, function, items, chunksize):
        return map(function, items)
