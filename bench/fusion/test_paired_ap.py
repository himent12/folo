"""Tiny COCO result files for the paired whole-image bootstrap."""

import json
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np

FUSION_DIR = Path(__file__).resolve().parent
sys.path[:0] = [str(FUSION_DIR), str(FUSION_DIR.parent)]
from _test_support import TempDirCase, run_script  # noqa: E402
import paired_ap  # noqa: E402


def detection(image):
    return {"image_id": image, "category_id": 7, "bbox": [1, 2, 3, 4], "score": 0.9}


class PairedAPTests(TempDirCase):
    def setUp(self):
        super().setUp()
        self.gt = {
            "images": [{"id": i} for i in (17, 2, 9)],
            "categories": [{"id": 7}],
            "annotations": [
                {"id": i, "image_id": i, "category_id": 7, "bbox": [1, 2, 3, 4], "area": 12, "iscrowd": 0}
                for i in (2, 9, 17)
            ],
        }
        self.instances = self.write("instances.json", self.gt)
        self.original = self.write("original.json", [detection(2)])
        self.candidate = self.write("candidate.json", [detection(2), detection(9)])

    def write(self, name, data):
        path = self.root / name
        path.write_text(json.dumps(data), encoding="utf-8")
        return path

    def test_cli_pairs_sorted_images_including_misses(self):
        result = run_script(FUSION_DIR / "paired_ap.py", self.instances, self.original, self.candidate, "--draws", "5")
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout)
        self.assertEqual((report["images"], report["seed"], report["draws"], report["valid_draws"]), (3, 2316, 5, 5))
        # Perfect precision up to 1/3 and 2/3 recall covers 34 and 67 of COCO's 101 thresholds.
        self.assertAlmostEqual(report["original"]["ap_points"], 3400 / 101)
        self.assertAlmostEqual(report["candidate"]["ap_points"], 6700 / 101)
        self.assertAlmostEqual(report["delta_ap_points"], 3300 / 101)
        # Counts for ids [2, 9, 17] are (0,1,2), (1,2,0), (3,0,0), (0,2,1), (1,1,1).
        expected = np.percentile(np.array([34, 67, 0, 67, 33]) * 100 / 101, [2.5, 97.5])
        np.testing.assert_allclose(report["delta_ci95_ap_points"], expected, atol=1e-12)

    def test_tied_detections_of_a_repeated_image_repeat_together(self):
        tied = self.write("tied.json", [detection(2), dict(detection(2), bbox=[50, 2, 3, 4])])
        report = paired_ap.compare(self.instances, self.write("empty.json", []), tied, draws=5)
        self.assertAlmostEqual(report["delta_ap_points"], 3400 / 101)
        # Image 2 is drawn 0, 1, 3, 0 and 1 times. Three copies give hit, false alarm, hit, false alarm, hit, false alarm:
        # precision 1, 2/3 and 3/5 over 34, 33 and 34 recall thresholds.
        expected = np.percentile(np.array([0, 34, 34 + 33 * 2 / 3 + 34 * 3 / 5, 0, 34]) * 100 / 101, [2.5, 97.5])
        np.testing.assert_allclose(report["delta_ci95_ap_points"], expected, atol=1e-12)

    def test_identical_arms_have_zero_interval(self):
        report = paired_ap.compare(self.instances, self.original, self.original)
        self.assertEqual(report["valid_draws"], 300)
        self.assertEqual(report["delta_ap_points"], 0)
        self.assertEqual(report["delta_ci95_ap_points"], [0, 0])

    def test_empty_results_crowd_and_no_eligible_truth_draws(self):
        self.gt["annotations"].pop()
        self.gt["annotations"][1]["iscrowd"] = 1
        gt = self.write("sparse.json", self.gt)
        empty = self.write("empty.json", [])
        report = paired_ap.compare(gt, empty, self.candidate, draws=5)
        self.assertEqual(report["valid_draws"], 3)
        self.assertEqual(report["original"]["ap_points"], 0)
        np.testing.assert_allclose(report["delta_ci95_ap_points"], [100, 100])
        with self.assertRaisesRegex(ValueError, "no bootstrap draws"):
            paired_ap.compare(gt, empty, empty, draws=1)
        self.gt["annotations"][0]["iscrowd"] = 1
        with self.assertRaisesRegex(ValueError, "undefined COCO AP"):
            paired_ap.compare(self.write("crowd.json", self.gt), empty, empty)

    def test_clipped_detection_counts_as_false_positive(self):
        clipped = dict(detection(2), bbox=[1, 2, 0, 4])
        results = self.write("clipped.json", [clipped, detection(2)])
        report = paired_ap.compare(self.instances, results, self.original, draws=1)
        self.assertAlmostEqual(report["original"]["ap_points"], 1700 / 101)

    def test_rejects_invalid_results(self):
        for row, error in [
            (None, "object"), ({"bbox": [1, 2]}, "bbox"), ({"bbox": [1, 2, -1, 3]}, "bbox"),
            ({"bbox": [1, False, 1, 3]}, "bbox"), ({"bbox": [1, 2, 3, float("inf")]}, "finite"),
            ({"image_id": 42}, "unknown image_id"), ({"category_id": 42}, "unknown category_id"),
            ({"image_id": True}, "image_id"), ({"image_id": 2.0}, "image_id"), ({"category_id": "7"}, "category_id"),
            ({"score": float("nan")}, "finite"), ({"score": None}, "score"), ({"score": 2}, "score"),
        ]:
            with self.subTest(row=row), self.assertRaisesRegex(ValueError, f"bad.json.*{error}"):
                bad = self.write("bad.json", [None if row is None else dict(detection(2), **row)])
                paired_ap.compare(self.instances, bad, self.candidate, draws=1)

    def test_rejects_ambiguous_or_overflowing_json(self):
        for text, error in [('{"image_id":42,"image_id":2}', "duplicate"), ('[{"score":1e999}]', "finite")]:
            self.original.write_text(text, encoding="utf-8")
            with self.assertRaisesRegex(ValueError, error):
                paired_ap.compare(self.instances, self.original, self.candidate)

    def test_cli_rejects_malformed_candidate_without_report(self):
        self.candidate.write_text("[", encoding="utf-8")
        result = run_script(FUSION_DIR / "paired_ap.py", self.instances, self.original, self.candidate)
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(result.stdout, "")
        self.assertIn("candidate.json", result.stderr)
        self.assertNotIn("Traceback", result.stderr)

    def test_rejects_invalid_ground_truth(self):
        ann = self.gt["annotations"][0]
        for changes, error in [
            ({"images": [{"id": 2}, {"id": 2}]}, "duplicates"),
            ({"categories": []}, "categories"),
            ({"annotations": [dict(ann, id=0)]}, "positive"),
            ({"annotations": [dict(ann, image_id=42)]}, "unknown image_id"),
            ({"annotations": [dict(ann, area=float("nan"))]}, "finite"),
            ({"annotations": [dict(ann, iscrowd=2)]}, "iscrowd"),
        ]:
            with self.subTest(changes=changes), self.assertRaisesRegex(ValueError, error):
                paired_ap.compare(self.write("bad.json", dict(self.gt, **changes)), self.original, self.candidate)

    def test_rejects_record_mismatch_and_invalid_options(self):
        with patch.object(paired_ap.coco, "ap_from_records", return_value=0), self.assertRaisesRegex(ValueError, "COCOeval"):
            paired_ap.compare(self.instances, self.original, self.candidate)
        for options in ({"draws": 0}, {"seed": -1}):
            with self.assertRaises(ValueError):
                paired_ap.compare(self.instances, self.original, self.candidate, **options)
