"""Unit and integration tests for multi-model Weighted Boxes Fusion (`wbf_ensemble.py`)."""

from __future__ import annotations

import contextlib
import io
import json
import os
from pathlib import Path
import random
import sys
import tempfile
import unittest

DISTILL_DIR = Path(__file__).resolve().parent
if str(DISTILL_DIR) not in sys.path:
    sys.path.insert(0, str(DISTILL_DIR))

import make_pseudo_dataset as mpd  # noqa: E402
import wbf_ensemble as wbf  # noqa: E402


def _write_json(path: Path, obj: object) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj), encoding="utf-8")
    return path


def _write_dummy_jpg(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"\xff\xd8\xff\xd9")
    return path


class TestWbfEnsemble(unittest.TestCase):
    def setUp(self) -> None:
        tmp_base = os.environ.get("FOLO_TEST_TMP") or None
        if tmp_base:
            Path(tmp_base).mkdir(parents=True, exist_ok=True)
        self._tmp = tempfile.TemporaryDirectory(dir=tmp_base, prefix="folo-wbf-")
        self.root = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _backends(self) -> list[bool]:
        return [False, True] if wbf._np is not None else [False]

    def test_two_model_weighted_coordinate_fusion_exact_analytical(self) -> None:
        # Model 0 (w=1.5): [10, 20, 100, 100] -> xyxy [10, 20, 110, 120], s=0.8 -> ws=1.2
        # Model 1 (w=1.0): [20, 30, 100, 100] -> xyxy [20, 30, 120, 130], s=0.6 -> ws=0.6
        # IoU = 90*90 / (10000 + 10000 - 8100) = 8100/11900 ~= 0.68067 >= 0.55
        m0 = [{"image_id": 100, "category_id": 1, "bbox": [10.0, 20.0, 100.0, 100.0], "score": 0.8}]
        m1 = [{"image_id": 100, "category_id": 1, "bbox": [20.0, 30.0, 100.0, 100.0], "score": 0.6}]
        weights = [1.5, 1.0]

        ws0, ws1 = 1.5 * 0.8, 1.0 * 0.6
        ws_sum = ws0 + ws1  # 1.8
        exp_x1 = (ws0 * 10.0 + ws1 * 20.0) / ws_sum
        exp_y1 = (ws0 * 20.0 + ws1 * 30.0) / ws_sum
        exp_x2 = (ws0 * 110.0 + ws1 * 120.0) / ws_sum
        exp_y2 = (ws0 * 120.0 + ws1 * 130.0) / ws_sum
        exp_bbox = [exp_x1, exp_y1, exp_x2 - exp_x1, exp_y2 - exp_y1]

        expected_scores = {
            "avg": ws_sum / sum(weights),  # 1.8 / 2.5 = 0.72
            "max": ws0 / max(weights),  # 1.2 / 1.5 = 0.8
            "box_and_model_avg": (ws_sum / (1.5 + 1.0)) * ((1.5 + 1.0) / 2.5),  # 0.72
        }

        for use_numpy in self._backends():
            for conf_type, exp_score in expected_scores.items():
                fused, summary = wbf.fuse_detections(
                    [m0, m1],
                    weights=weights,
                    iou_thr=0.55,
                    skip_box_thr=0.05,
                    conf_type=conf_type,
                    min_models=1,
                    use_numpy=use_numpy,
                )
                self.assertEqual(len(fused), 1)
                det = fused[0]
                self.assertEqual(det["image_id"], 100)
                self.assertEqual(det["category_id"], 1)
                for got, exp in zip(det["bbox"], exp_bbox):
                    self.assertAlmostEqual(got, exp, places=12)
                self.assertAlmostEqual(det["score"], exp_score, places=12)
                self.assertEqual(summary["input_boxes_per_model"], [1, 1])
                self.assertEqual(summary["fused_boxes"], 1)
                self.assertEqual(summary["consensus_boxes"], 1)
                self.assertEqual(summary["full_consensus_boxes"], 1)
                self.assertAlmostEqual(summary["consensus_rate"], 1.0, places=6)

    def test_three_model_weighted_fusion_conf_types_and_duplicate_same_model(self) -> None:
        # Three models with weights [2.0, 1.5, 1.0] (total = 4.5).
        # Object A (all 3 models agree):
        #   M0: [0, 0, 100, 100], s=0.9 -> ws=1.8
        #   M1: [10, 0, 100, 100], s=0.8 -> ws=1.2
        #   M2: [0, 10, 100, 100], s=0.6 -> ws=0.6
        # Object B (2 of 3 models agree, and M0 emits a duplicate overlapping box):
        #   M0: [300, 300, 100, 100], s=0.95 -> ws=1.9
        #   M0: [302, 302, 100, 100], s=0.85 -> ws=1.7
        #   M1: [305, 300, 100, 100], s=0.80 -> ws=1.2
        #   sum_ws = 4.8 > total_weight (4.5) => tests `avg` clamping to 1.0 vs `box_and_model_avg`!
        m0 = [
            {"image_id": 7, "category_id": 1, "bbox": [0.0, 0.0, 100.0, 100.0], "score": 0.9},
            {"image_id": 7, "category_id": 1, "bbox": [300.0, 300.0, 100.0, 100.0], "score": 0.95},
            {"image_id": 7, "category_id": 1, "bbox": [302.0, 302.0, 100.0, 100.0], "score": 0.85},
        ]
        m1 = [
            {"image_id": 7, "category_id": 1, "bbox": [10.0, 0.0, 100.0, 100.0], "score": 0.8},
            {"image_id": 7, "category_id": 1, "bbox": [305.0, 300.0, 100.0, 100.0], "score": 0.80},
        ]
        m2 = [
            {"image_id": 7, "category_id": 1, "bbox": [0.0, 10.0, 100.0, 100.0], "score": 0.6},
            # Low-score box dropped by skip_box_thr=0.05:
            {"image_id": 7, "category_id": 1, "bbox": [500.0, 500.0, 50.0, 50.0], "score": 0.04},
        ]
        weights = [2.0, 1.5, 1.0]
        total_w = 4.5

        # Analytical expectations for Object A:
        a_ws = 1.8 + 1.2 + 0.6  # 3.6
        a_x1 = (1.8 * 0.0 + 1.2 * 10.0 + 0.6 * 0.0) / a_ws
        a_y1 = (1.8 * 0.0 + 1.2 * 0.0 + 0.6 * 10.0) / a_ws
        a_x2 = (1.8 * 100.0 + 1.2 * 110.0 + 0.6 * 100.0) / a_ws
        a_y2 = (1.8 * 100.0 + 1.2 * 100.0 + 0.6 * 110.0) / a_ws

        # Analytical expectations for Object B:
        b_ws = 1.9 + 1.7 + 1.2  # 4.8
        b_sum_w = 2.0 + 2.0 + 1.5  # 5.5
        b_distinct_w = 2.0 + 1.5  # 3.5
        b_x1 = (1.9 * 300.0 + 1.7 * 302.0 + 1.2 * 305.0) / b_ws
        b_y1 = (1.9 * 300.0 + 1.7 * 302.0 + 1.2 * 300.0) / b_ws
        b_x2 = (1.9 * 400.0 + 1.7 * 402.0 + 1.2 * 405.0) / b_ws
        b_y2 = (1.9 * 400.0 + 1.7 * 402.0 + 1.2 * 400.0) / b_ws

        expected_a_scores = {
            "avg": a_ws / total_w,  # 0.8
            "max": 1.8 / 2.0,  # 0.9
            "box_and_model_avg": (a_ws / total_w) * (total_w / total_w),  # 0.8
        }
        expected_b_scores = {
            "avg": 1.0,  # clamped from (4.8 / 3) * min(3, 3) / 4.5 = 1.0666...
            "max": 1.9 / 2.0,  # 0.95
            "box_and_model_avg": (b_ws / b_sum_w) * (b_distinct_w / total_w),
        }

        for use_numpy in self._backends():
            for conf_type in wbf.CONF_TYPES:
                fused, summary = wbf.fuse_detections(
                    [m0, m1, m2],
                    weights=weights,
                    iou_thr=0.55,
                    skip_box_thr=0.05,
                    conf_type=conf_type,
                    min_models=1,
                    use_numpy=use_numpy,
                )
                self.assertEqual(len(fused), 2)
                self.assertEqual(summary["skipped_low_score_boxes"], 1)
                self.assertEqual(summary["input_boxes_per_model"], [3, 2, 2])
                self.assertEqual(summary["kept_boxes_per_model"], [3, 2, 1])

                by_region = {("A" if d["bbox"][0] < 100.0 else "B"): d for d in fused}
                det_a = by_region["A"]
                det_b = by_region["B"]
                for got, exp in zip(det_a["bbox"], [a_x1, a_y1, a_x2 - a_x1, a_y2 - a_y1]):
                    self.assertAlmostEqual(got, exp, places=12)
                for got, exp in zip(det_b["bbox"], [b_x1, b_y1, b_x2 - b_x1, b_y2 - b_y1]):
                    self.assertAlmostEqual(got, exp, places=12)
                self.assertAlmostEqual(det_a["score"], expected_a_scores[conf_type], places=12)
                self.assertAlmostEqual(det_b["score"], expected_b_scores[conf_type], places=12)

    def test_avg_box_count_correction_and_weighted_max_conf(self) -> None:
        # 1) Single model emitting two overlapping 0.3 boxes: num_boxes (2) > num_models (1)
        #    `avg` MUST normalize to (0.6 / 2) * min(1, 2) / 1.0 = 0.3 (not 0.6).
        single_dup = [
            {"image_id": 1, "category_id": 1, "bbox": [10.0, 10.0, 50.0, 50.0], "score": 0.3},
            {"image_id": 1, "category_id": 1, "bbox": [11.0, 11.0, 50.0, 50.0], "score": 0.3},
        ]
        # 2) Three uniform models emitting 4 overlapping 0.3 boxes: num_boxes (4) > num_models (3)
        #    `avg` MUST normalize to (1.2 / 4) * min(3, 4) / 3.0 = 0.3 (not 0.4).
        three_m0 = [
            {"image_id": 2, "category_id": 1, "bbox": [10.0, 10.0, 50.0, 50.0], "score": 0.3},
            {"image_id": 2, "category_id": 1, "bbox": [11.0, 10.0, 50.0, 50.0], "score": 0.3},
        ]
        three_m1 = [{"image_id": 2, "category_id": 1, "bbox": [10.0, 11.0, 50.0, 50.0], "score": 0.3}]
        three_m2 = [{"image_id": 2, "category_id": 1, "bbox": [11.0, 11.0, 50.0, 50.0], "score": 0.3}]

        # 3) `max` with non-uniform weights=[2.0, 1.0]:
        #    - Model 1 lone 0.8 -> max_ws / max_weight = (1.0 * 0.8) / 2.0 = 0.4.
        #    - Model 0 (0.6, ws=1.2) + Model 1 (0.9, ws=0.9) -> max_ws / max_weight = 1.2 / 2.0 = 0.6.
        wm0 = [
            {"image_id": 3, "category_id": 1, "bbox": [100.0, 100.0, 50.0, 50.0], "score": 0.6},
        ]
        wm1 = [
            {"image_id": 3, "category_id": 1, "bbox": [10.0, 10.0, 50.0, 50.0], "score": 0.8},
            {"image_id": 3, "category_id": 1, "bbox": [102.0, 102.0, 50.0, 50.0], "score": 0.9},
        ]

        for use_numpy in self._backends():
            out_single, _ = wbf.fuse_detections([single_dup], conf_type="avg", use_numpy=use_numpy)
            self.assertEqual(len(out_single), 1)
            self.assertAlmostEqual(out_single[0]["score"], 0.3, places=12)

            out_three, _ = wbf.fuse_detections(
                [three_m0, three_m1, three_m2], conf_type="avg", use_numpy=use_numpy
            )
            self.assertEqual(len(out_three), 1)
            self.assertAlmostEqual(out_three[0]["score"], 0.3, places=12)

            out_wmax, _ = wbf.fuse_detections(
                [wm0, wm1], weights=[2.0, 1.0], conf_type="max", use_numpy=use_numpy
            )
            self.assertEqual(len(out_wmax), 2)
            by_x = {("lone" if d["bbox"][0] < 50.0 else "pair"): d for d in out_wmax}
            self.assertAlmostEqual(by_x["lone"]["score"], 0.4, places=12)
            self.assertAlmostEqual(by_x["pair"]["score"], 0.6, places=12)

    def test_min_models_filters_single_model_hallucinations(self) -> None:
        # 3 models:
        #   Object 1 (x=10): detected by all 3 models
        #   Object 2 (x=200): detected by models 0 and 2
        #   Hallucination H1 (x=400): detected ONLY by model 0 (even with 2 self-overlapping boxes!)
        #   Hallucination H2 (x=600): detected ONLY by model 1
        m0 = [
            {"image_id": 1, "category_id": 1, "bbox": [10, 10, 50, 50], "score": 0.9},
            {"image_id": 1, "category_id": 1, "bbox": [200, 10, 50, 50], "score": 0.8},
            {"image_id": 1, "category_id": 1, "bbox": [400, 10, 50, 50], "score": 0.99},
            {"image_id": 1, "category_id": 1, "bbox": [402, 10, 50, 50], "score": 0.98},
        ]
        m1 = [
            {"image_id": 1, "category_id": 1, "bbox": [12, 12, 50, 50], "score": 0.85},
            {"image_id": 1, "category_id": 1, "bbox": [600, 10, 50, 50], "score": 0.95},
        ]
        m2 = [
            {"image_id": 1, "category_id": 1, "bbox": [11, 11, 50, 50], "score": 0.80},
            {"image_id": 1, "category_id": 1, "bbox": [202, 12, 50, 50], "score": 0.75},
        ]

        # min_models=1 keeps all 4 clusters; 2 of 4 are multi-model consensus (0.5).
        fused1, sum1 = wbf.fuse_detections([m0, m1, m2], min_models=1)
        self.assertEqual(len(fused1), 4)
        self.assertEqual(sum1["dropped_min_models"], 0)
        self.assertAlmostEqual(sum1["consensus_rate"], 0.5, places=6)

        # min_models=2 drops BOTH single-model hallucinations (including M0's 2-box self-cluster!).
        fused2, sum2 = wbf.fuse_detections([m0, m1, m2], min_models=2)
        self.assertEqual(len(fused2), 2)
        self.assertEqual(sum2["dropped_min_models"], 2)
        self.assertEqual(sum2["consensus_boxes"], 2)
        self.assertEqual(sum2["full_consensus_boxes"], 1)
        self.assertAlmostEqual(sum2["consensus_rate"], 0.5, places=6)
        self.assertAlmostEqual(sum2["fused_consensus_rate"], 1.0, places=6)
        xs = sorted(d["bbox"][0] for d in fused2)
        self.assertLess(xs[0], 20.0)
        self.assertGreater(xs[1], 190.0)
        self.assertLess(xs[1], 210.0)

        # min_models=3 keeps only the 3-model consensus object.
        fused3, sum3 = wbf.fuse_detections([m0, m1, m2], min_models=3)
        self.assertEqual(len(fused3), 1)
        self.assertEqual(sum3["dropped_min_models"], 3)
        self.assertLess(fused3[0]["bbox"][0], 20.0)

    def test_class_isolation_image_isolation_and_deterministic_tie_breaking(self) -> None:
        # Overlapping identical boxes of DIFFERENT categories must NEVER fuse.
        m0 = [
            {"image_id": 1, "category_id": 1, "bbox": [10, 10, 80, 80], "score": 0.9},
            {"image_id": 2, "category_id": 1, "bbox": [10, 10, 80, 80], "score": 0.9},
        ]
        m1 = [
            {"image_id": 1, "category_id": 3, "bbox": [10, 10, 80, 80], "score": 0.85},
        ]
        fused, _ = wbf.fuse_detections([m0, m1], conf_type="avg")
        self.assertEqual(len(fused), 3)
        keys = {(d["image_id"], d["category_id"]) for d in fused}
        self.assertEqual(keys, {(1, 1), (1, 3), (2, 1)})
        for d in fused:
            self.assertEqual(d["bbox"], [10.0, 10.0, 80.0, 80.0])

        # Exact IoU tie between Cluster 0 ([0,0,100,100], s=0.9) and Cluster 1 ([100,0,200,100], s=0.8).
        # Candidate [50,0,150,100] has IoU = 1/3 with BOTH clusters; with iou_thr=0.30,
        # tie MUST break deterministically toward Cluster 0 across both backends and input orders.
        tie_m0 = [
            {"image_id": 5, "category_id": 1, "bbox": [0.0, 0.0, 100.0, 100.0], "score": 0.9},
            {"image_id": 5, "category_id": 1, "bbox": [100.0, 0.0, 100.0, 100.0], "score": 0.8},
        ]
        tie_m1 = [
            {"image_id": 5, "category_id": 1, "bbox": [50.0, 0.0, 100.0, 100.0], "score": 0.7},
        ]
        results = []
        for use_numpy in self._backends():
            for order in (tie_m0, list(reversed(tie_m0))):
                out, _ = wbf.fuse_detections(
                    [order, tie_m1],
                    iou_thr=0.30,
                    conf_type="avg",
                    use_numpy=use_numpy,
                )
                results.append(out)
        for out in results:
            self.assertEqual(len(out), 2)
            self.assertEqual(out, results[0])
            # Cluster 0 fused [0..100] (s=0.9) with [50..150] (s=0.7) -> score = (0.9+0.7)/2 = 0.8
            self.assertAlmostEqual(out[0]["score"], 0.8, places=12)
            self.assertAlmostEqual(out[0]["bbox"][0], (0.9 * 0.0 + 0.7 * 50.0) / 1.6, places=12)
            # Cluster 1 stayed untouched -> score = 0.8 / 2 = 0.4
            self.assertAlmostEqual(out[1]["score"], 0.4, places=12)
            self.assertEqual(out[1]["bbox"], [100.0, 0.0, 100.0, 100.0])

    def test_numpy_and_python_parity_on_crowded_scene_and_zero_score(self) -> None:
        rng = random.Random(42)
        models: list[list[dict[str, object]]] = [[], [], []]
        centers = [(rng.uniform(50, 550), rng.uniform(50, 550)) for _ in range(18)]
        for cx, cy in centers:
            w_base = rng.uniform(30, 90)
            h_base = rng.uniform(30, 90)
            for m_idx in range(3):
                if rng.random() < 0.85:
                    dx = rng.uniform(-6, 6)
                    dy = rng.uniform(-6, 6)
                    models[m_idx].append(
                        {
                            "image_id": 42,
                            "category_id": 1,
                            "bbox": [cx + dx, cy + dy, w_base + rng.uniform(-4, 4), h_base + rng.uniform(-4, 4)],
                            "score": round(rng.uniform(0.02, 0.99), 4),
                        }
                    )

        py_out, py_sum = wbf.fuse_detections(
            models, weights=[1.5, 1.2, 1.0], conf_type="box_and_model_avg", min_models=2, use_numpy=False
        )
        self.assertEqual(py_sum["backend"], "python")
        self.assertGreater(len(py_out), 0)

        if wbf._np is not None:
            np_out, np_sum = wbf.fuse_detections(
                models, weights=[1.5, 1.2, 1.0], conf_type="box_and_model_avg", min_models=2, use_numpy=True
            )
            auto_out, auto_sum = wbf.fuse_detections(
                models, weights=[1.5, 1.2, 1.0], conf_type="box_and_model_avg", min_models=2, use_numpy=None
            )
            self.assertEqual(np_sum["backend"], "numpy")
            self.assertEqual(auto_sum["backend"], "numpy")
            self.assertEqual(len(py_out), len(np_out))
            self.assertEqual(len(py_out), len(auto_out))
            for a, b, c in zip(py_out, np_out, auto_out):
                self.assertEqual(a["image_id"], b["image_id"])
                self.assertEqual(a["category_id"], b["category_id"])
                self.assertAlmostEqual(a["score"], b["score"], places=12)
                self.assertAlmostEqual(a["score"], c["score"], places=12)
                for va, vb, vc in zip(a["bbox"], b["bbox"], c["bbox"]):
                    self.assertAlmostEqual(va, vb, places=12)
                    self.assertAlmostEqual(va, vc, places=12)

        # Edge case: score == 0.0 with skip_box_thr == 0.0 must not divide by zero.
        z0 = [{"image_id": 1, "category_id": 1, "bbox": [10.0, 10.0, 40.0, 40.0], "score": 0.0}]
        z1 = [{"image_id": 1, "category_id": 1, "bbox": [12.0, 12.0, 40.0, 40.0], "score": 0.0}]
        for use_numpy in self._backends():
            z_out, _ = wbf.fuse_detections(
                [z0, z1], weights=[3.0, 1.0], skip_box_thr=0.0, use_numpy=use_numpy
            )
            self.assertEqual(len(z_out), 1)
            self.assertEqual(z_out[0]["score"], 0.0)
            self.assertAlmostEqual(z_out[0]["bbox"][0], 10.5, places=12)

    def test_rejects_non_finite_non_positive_dims_out_of_range_scores_and_bad_args(self) -> None:
        bad_detections = [
            # Non-finite coordinates
            {"image_id": 1, "category_id": 1, "bbox": [float("nan"), 10, 20, 20], "score": 0.8},
            {"image_id": 1, "category_id": 1, "bbox": [10, float("inf"), 20, 20], "score": 0.8},
            {"image_id": 1, "category_id": 1, "bbox": [10, 10, float("-inf"), 20], "score": 0.8},
            {"image_id": 1, "category_id": 1, "bbox": [10, 10, 20, float("nan")], "score": 0.8},
            # Non-finite scores
            {"image_id": 1, "category_id": 1, "bbox": [10, 10, 20, 20], "score": float("nan")},
            {"image_id": 1, "category_id": 1, "bbox": [10, 10, 20, 20], "score": float("inf")},
            # Zero and negative width/height (including below skip_box_thr!)
            {"image_id": 1, "category_id": 1, "bbox": [10, 10, 0.0, 20], "score": 0.8},
            {"image_id": 1, "category_id": 1, "bbox": [10, 10, -5.0, 20], "score": 0.01},
            {"image_id": 1, "category_id": 1, "bbox": [10, 10, 20, 0.0], "score": 0.8},
            {"image_id": 1, "category_id": 1, "bbox": [10, 10, 20, -1.0], "score": 0.8},
            # Area overflow & float64 precision absorption (x + bw == x)
            {"image_id": 1, "category_id": 1, "bbox": [0.0, 0.0, 1e200, 1e200], "score": 0.8},
            {"image_id": 1, "category_id": 1, "bbox": [1e16, 0.0, 1.0, 10.0], "score": 0.8},
            {"image_id": 1, "category_id": 1, "bbox": [0.0, 1e16, 10.0, 1.0], "score": 0.8},
            # Out-of-range scores
            {"image_id": 1, "category_id": 1, "bbox": [10, 10, 20, 20], "score": -0.01},
            {"image_id": 1, "category_id": 1, "bbox": [10, 10, 20, 20], "score": 1.0001},
            # Malformed structure / bool types
            {"image_id": True, "category_id": 1, "bbox": [10, 10, 20, 20], "score": 0.8},
            {"image_id": 1, "category_id": 1, "bbox": [10, 10, 20], "score": 0.8},
            {"image_id": 1, "category_id": 1, "bbox": [10, 10, 20, 20], "score": True},
            {"image_id": 1, "category_id": 1, "bbox": [10, 10, 20, 20]},
        ]
        for bad in bad_detections:
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    wbf.fuse_detections([[bad]])

        # Parameter validation
        valid = [[{"image_id": 1, "category_id": 1, "bbox": [10, 10, 20, 20], "score": 0.8}]]
        with self.assertRaises(ValueError):
            wbf.fuse_detections([])
        for bad_w in ([0.0], [-1.0], [float("nan")], [float("inf")], [1.0, 2.0]):
            with self.assertRaises(ValueError):
                wbf.fuse_detections(valid, weights=bad_w)
        for bad_iou in (0.0, -0.1, 1.1, float("nan")):
            with self.assertRaises(ValueError):
                wbf.fuse_detections(valid, iou_thr=bad_iou)
        for bad_skip in (-0.1, 1.1, float("nan")):
            with self.assertRaises(ValueError):
                wbf.fuse_detections(valid, skip_box_thr=bad_skip)
        with self.assertRaises(ValueError):
            wbf.fuse_detections(valid, conf_type="median")
        for bad_mm in (0, 2, True):
            with self.assertRaises(ValueError):
                wbf.fuse_detections(valid, min_models=bad_mm)  # type: ignore[arg-type]

    def test_val2017_leakage_guard_fail_closed_and_exclude_val(self) -> None:
        val_ann = _write_json(
            self.root / "instances_val2017.json",
            {
                "images": [{"id": 999, "file_name": "000000000999.jpg", "width": 200, "height": 200}],
                "annotations": [],
                "categories": [{"id": 1, "name": "person"}],
            },
        )
        val_dir = self.root / "val2017"
        _write_dummy_jpg(val_dir / "000000000888.jpg")
        empty_val = _write_json(self.root / "empty_val.json", {"images": [], "annotations": []})

        m0_path = _write_json(
            self.root / "m0.json",
            [
                {"image_id": 999, "category_id": 1, "bbox": [10, 10, 40, 40], "score": 0.9},
                {"image_id": 500, "category_id": 1, "bbox": [10, 10, 40, 40], "score": 0.8},
            ],
        )
        m1_path = _write_json(
            self.root / "m1.json",
            [
                {"image_id": 888, "category_id": 1, "bbox": [10, 10, 40, 40], "score": 0.02},
                {"image_id": 500, "category_id": 1, "bbox": [12, 12, 40, 40], "score": 0.85},
            ],
        )
        out_fail = self.root / "should_not_exist.json"

        # Fail closed on val_annotations match and leave no output file.
        with self.assertRaisesRegex(ValueError, "val2017 leakage detected"):
            wbf.fuse_files([m0_path, m1_path], out_fail, val_annotations=val_ann)
        self.assertFalse(out_fail.exists())

        # Fail closed on val_images_dir match (even when leaked box score < skip_box_thr!).
        with self.assertRaisesRegex(ValueError, "val2017 leakage detected"):
            wbf.fuse_files([m0_path, m1_path], out_fail, val_images_dir=val_dir)
        self.assertFalse(out_fail.exists())

        # Fail closed on missing guard paths.
        with self.assertRaises(FileNotFoundError):
            wbf.fuse_files([m0_path, m1_path], out_fail, val_annotations=self.root / "missing_val.json")
        with self.assertRaises(FileNotFoundError):
            wbf.fuse_files([m0_path, m1_path], out_fail, val_images_dir=self.root / "missing_val_dir")
        with self.assertRaises(FileNotFoundError):
            wbf.fuse_files([m0_path, m1_path], out_fail, forbidden_ids_path=self.root / "missing_forb.txt")

        # Fail closed on empty guard references or --exclude-val without guard.
        empty_dir = self.root / "empty_val_dir"
        empty_dir.mkdir(parents=True, exist_ok=True)
        empty_forb = self.root / "empty_forb.txt"
        empty_forb.write_text("# comment only\n\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Validation leakage guard is empty"):
            wbf.fuse_files([m0_path, m1_path], out_fail, val_annotations=empty_val)
        with self.assertRaisesRegex(ValueError, "Validation leakage guard is empty"):
            wbf.fuse_files([m0_path, m1_path], out_fail, val_images_dir=empty_dir)
        with self.assertRaisesRegex(ValueError, "Validation leakage guard is empty"):
            wbf.fuse_files([m0_path, m1_path], out_fail, forbidden_ids_path=empty_forb)
        with self.assertRaisesRegex(ValueError, "--exclude-val requires"):
            wbf.fuse_files([m0_path, m1_path], out_fail, exclude_val=True)

        # Opt-in --exclude-val strips both val2017 images cleanly (and overwrites existing output atomically).
        out_clean = self.root / "clean.json"
        out_clean.write_text('[{"stale": true}]\n', encoding="utf-8")
        summary = wbf.fuse_files(
            [m0_path, m1_path],
            out_clean,
            val_annotations=val_ann,
            val_images_dir=val_dir,
            exclude_val=True,
        )
        self.assertEqual(summary["val_overlap_images"], 2)
        self.assertEqual(summary["val_overlap_boxes"], 2)
        self.assertEqual(summary["fused_boxes"], 1)
        loaded = json.loads(out_clean.read_text(encoding="utf-8"))
        self.assertEqual([d["image_id"] for d in loaded], [500])
        leftovers = [p.name for p in out_clean.parent.iterdir() if p.name.startswith(".clean.json.")]
        self.assertEqual(leftovers, [])

    def test_cli_and_integration_roundtrip_to_make_pseudo_dataset(self) -> None:
        cats = [
            {"id": 1, "name": "person", "supercategory": "person"},
            {"id": 3, "name": "car", "supercategory": "vehicle"},
        ]
        train_dir = self.root / "train2017"
        _write_dummy_jpg(train_dir / "000000000001.jpg")
        train_ann = _write_json(
            self.root / "instances_train2017.json",
            {
                "categories": cats,
                "images": [{"id": 1, "file_name": "000000000001.jpg", "width": 320, "height": 240}],
                "annotations": [
                    {
                        "id": 1,
                        "image_id": 1,
                        "category_id": 1,
                        "bbox": [20.0, 20.0, 60.0, 80.0],
                        "area": 4800.0,
                        "iscrowd": 0,
                    }
                ],
            },
        )
        val_ann = _write_json(
            self.root / "instances_val2017.json",
            {
                "categories": cats,
                "images": [{"id": 999, "file_name": "000000000999.jpg", "width": 320, "height": 240}],
                "annotations": [],
            },
        )
        unlab_dir = self.root / "unlabeled2017"
        _write_dummy_jpg(unlab_dir / "000000000500.jpg")
        _write_dummy_jpg(unlab_dir / "000000000501.jpg")
        unlab_info = _write_json(
            self.root / "image_info_unlabeled2017.json",
            {
                "images": [
                    {"id": 500, "file_name": "000000000500.jpg", "width": 320, "height": 240},
                    {"id": 501, "file_name": "000000000501.jpg", "width": 320, "height": 240},
                ]
            },
        )

        # 3 teacher models (e.g. folo2-x, folo2-l, folo2-s):
        # Image 500: consensus person (3 models) + consensus car (2 models) + 1 hallucination (1 model)
        # Image 501: single-model hallucination only (dropped by --min-models 2)
        m_x = _write_json(
            self.root / "folo2_x.json",
            [
                {"image_id": 500, "category_id": 1, "bbox": [40.0, 20.0, 80.0, 120.0], "score": 0.92},
                {"image_id": 500, "category_id": 3, "bbox": [180.0, 100.0, 90.0, 60.0], "score": 0.85},
                {"image_id": 501, "category_id": 1, "bbox": [10.0, 10.0, 50.0, 50.0], "score": 0.88},
            ],
        )
        m_l = _write_json(
            self.root / "folo2_l.json",
            [
                {"image_id": 500, "category_id": 1, "bbox": [44.0, 22.0, 80.0, 120.0], "score": 0.88},
                {"image_id": 500, "category_id": 3, "bbox": [184.0, 98.0, 90.0, 60.0], "score": 0.78},
            ],
        )
        m_s = _write_json(
            self.root / "folo2_s.json",
            [
                {"image_id": 500, "category_id": 1, "bbox": [42.0, 24.0, 80.0, 120.0], "score": 0.80},
                {"image_id": 500, "category_id": 1, "bbox": [250.0, 10.0, 40.0, 40.0], "score": 0.70},
            ],
        )

        fused_dir = self.root / "fused_out"
        fused_json = fused_dir / "unlabeled2017_wbf.json"
        stdout_buf = io.StringIO()
        with contextlib.redirect_stdout(stdout_buf):
            rc = wbf.main(
                [
                    "--inputs",
                    str(m_x),
                    str(m_l),
                    str(m_s),
                    "--weights",
                    "1.5,1.2,1.0",
                    "--iou-thr",
                    "0.55",
                    "--skip-box-thr",
                    "0.05",
                    "--conf-type",
                    "avg",
                    "--min-models",
                    "2",
                    "--val-annotations",
                    str(val_ann),
                    "--output",
                    str(fused_json),
                ]
            )
        self.assertEqual(rc, 0)
        wbf_summary = json.loads(stdout_buf.getvalue())
        self.assertEqual(wbf_summary["fused_boxes"], 2)
        self.assertEqual(wbf_summary["dropped_min_models"], 2)
        self.assertEqual(wbf_summary["val_overlap_images"], 0)
        # Verify atomic write left no temporary files behind in fused_dir.
        self.assertEqual([p.name for p in fused_dir.iterdir()], ["unlabeled2017_wbf.json"])

        # Round-trip into make_pseudo_dataset.py (COCO format).
        coco_out = self.root / "pseudo_coco"
        coco_summary = mpd.build_dataset(
            predictions=[fused_json],
            output_dir=coco_out,
            fmt="coco",
            min_conf=0.50,
            soft_scores=True,
            unlabeled_info=unlab_info,
            unlabeled_dir=unlab_dir,
            train_annotations=train_ann,
            train_images_dir=train_dir,
            val_annotations=val_ann,
            link_mode="copy",
        )
        self.assertEqual(coco_summary["real_images"], 1)
        self.assertEqual(coco_summary["pseudo_images"], 1)
        self.assertEqual(coco_summary["pseudo_boxes"], 2)
        self.assertEqual(coco_summary["val_overlap_found"], 0)
        coco_doc = json.loads((coco_out / "annotations/instances_train.json").read_text(encoding="utf-8"))
        self.assertEqual({im["id"] for im in coco_doc["images"]}, {1, 500})
        self.assertNotIn(999, {im["id"] for im in coco_doc["images"]})
        self.assertEqual(len(coco_doc["annotations"]), 3)  # 1 real + 2 pseudo

        # Round-trip into make_pseudo_dataset.py (YOLO format).
        yolo_out = self.root / "pseudo_yolo"
        yolo_summary = mpd.build_dataset(
            predictions=[fused_json],
            output_dir=yolo_out,
            fmt="yolo",
            min_conf=0.50,
            soft_scores=True,
            unlabeled_info=unlab_info,
            unlabeled_dir=unlab_dir,
            train_annotations=train_ann,
            train_images_dir=train_dir,
            val_annotations=val_ann,
            link_mode="copy",
        )
        self.assertEqual(yolo_summary["real_images"], 1)
        self.assertEqual(yolo_summary["pseudo_images"], 1)
        self.assertEqual(yolo_summary["pseudo_boxes"], 2)
        self.assertEqual(yolo_summary["val_overlap_found"], 0)
        self.assertTrue((yolo_out / "data.yaml").is_file())
        yolo_lines = (yolo_out / "labels/train/000000000500.txt").read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(yolo_lines), 2)
        for line in yolo_lines:
            self.assertEqual(len(line.split()), 5)
        self.assertFalse((yolo_out / "labels/train/000000000501.txt").exists())


if __name__ == "__main__":
    unittest.main()
