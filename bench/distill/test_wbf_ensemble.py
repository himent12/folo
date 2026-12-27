"""Unit and integration tests for multi-model Weighted Boxes Fusion (`wbf_ensemble.py`)."""

from __future__ import annotations

import json, random, sys, unittest
from pathlib import Path

DISTILL_DIR = Path(__file__).resolve().parent
if str(DISTILL_DIR) not in sys.path:
    sys.path.insert(0, str(DISTILL_DIR))

import wbf_ensemble as wbf  # noqa: E402
from pseudo_fixtures import WbfCase, _write_dummy_jpg, _write_json, coco_det, teacher_detections  # noqa: E402


class TestWbfEnsemble(WbfCase):
    prefix = "folo-wbf-"

    def _backends(self) -> list[bool]:
        return [False, True] if wbf._np is not None else [False]

    def test_invalid_weights_report_the_first_bad_token(self) -> None:
        for raw, expected in (("0,oops", "0.0"), ("NaN,1", "nan"), ("-3,1", "-3.0")):
            with self.assertRaisesRegex(ValueError, f"Weight at index 0 must be finite and > 0, got {expected}"):
                wbf.parse_weights(raw, 2)

    def test_two_model_weighted_coordinate_fusion_exact_analytical(self) -> None:
        m0, m1, weights = [coco_det(100, 1, [10.0, 20.0, 100.0, 100.0], 0.8)], [coco_det(100, 1, [20.0, 30.0, 100.0, 100.0], 0.6)], [1.5, 1.0]
        ws0, ws1 = 1.2, 0.6
        ws_sum = ws0 + ws1
        exp_x1, exp_y1 = (ws0 * 10.0 + ws1 * 20.0) / ws_sum, (ws0 * 20.0 + ws1 * 30.0) / ws_sum
        exp_x2, exp_y2 = (ws0 * 110.0 + ws1 * 120.0) / ws_sum, (ws0 * 120.0 + ws1 * 130.0) / ws_sum
        exp_bbox = [exp_x1, exp_y1, exp_x2 - exp_x1, exp_y2 - exp_y1]
        expected_scores = {"avg": ws_sum / 2.5, "max": ws0 / 1.5, "box_and_model_avg": ws_sum / 2.5}

        for use_numpy in self._backends():
            for conf_type, exp_score in expected_scores.items():
                fused, summary = wbf.fuse_detections([m0, m1], weights=weights, iou_thr=0.55, skip_box_thr=0.05, conf_type=conf_type, min_models=1, use_numpy=use_numpy)
                self.assertEqual((len(fused), fused[0]["image_id"], fused[0]["category_id"]), (1, 100, 1))
                self._assert_box_close(fused[0]["bbox"], exp_bbox)
                self.assertAlmostEqual(fused[0]["score"], exp_score, places=12)
                self.assertEqual((summary["input_boxes_per_model"], summary["fused_boxes"], summary["consensus_boxes"], summary["full_consensus_boxes"]), ([1, 1], 1, 1, 1))
                self.assertAlmostEqual(summary["consensus_rate"], 1.0, places=6)

    def test_three_model_weighted_fusion_conf_types_and_duplicate_same_model(self) -> None:
        m0 = [coco_det(7, 1, [0.0, 0.0, 100.0, 100.0], 0.9), coco_det(7, 1, [300.0, 300.0, 100.0, 100.0], 0.95), coco_det(7, 1, [302.0, 302.0, 100.0, 100.0], 0.85)]
        m1 = [coco_det(7, 1, [10.0, 0.0, 100.0, 100.0], 0.8), coco_det(7, 1, [305.0, 300.0, 100.0, 100.0], 0.80)]
        m2 = [coco_det(7, 1, [0.0, 10.0, 100.0, 100.0], 0.6), coco_det(7, 1, [500.0, 500.0, 50.0, 50.0], 0.04)]
        weights, total_w = [2.0, 1.5, 1.0], 4.5
        a_ws, b_ws = 3.6, 4.8
        a_box = [1.2 * 10.0 / a_ws, 0.6 * 10.0 / a_ws, 100.0, 100.0]
        b_x1, b_y1 = (1.9 * 300.0 + 1.7 * 302.0 + 1.2 * 305.0) / b_ws, (1.9 * 300.0 + 1.7 * 302.0 + 1.2 * 300.0) / b_ws
        b_box = [b_x1, b_y1, 100.0, 100.0]
        exp_a = {"avg": a_ws / total_w, "max": 1.8 / 2.0, "box_and_model_avg": a_ws / total_w}
        exp_b = {"avg": 1.0, "max": 1.9 / 2.0, "box_and_model_avg": (b_ws / 5.5) * (3.5 / total_w)}

        for use_numpy in self._backends():
            for conf_type in wbf.CONF_TYPES:
                fused, summary = wbf.fuse_detections([m0, m1, m2], weights=weights, iou_thr=0.55, skip_box_thr=0.05, conf_type=conf_type, min_models=1, use_numpy=use_numpy)
                self.assertEqual((len(fused), summary["skipped_low_score_boxes"], summary["input_boxes_per_model"], summary["kept_boxes_per_model"]), (2, 1, [3, 2, 2], [3, 2, 1]))
                by_region = {("A" if d["bbox"][0] < 100.0 else "B"): d for d in fused}
                self._assert_box_close(by_region["A"]["bbox"], a_box)
                self._assert_box_close(by_region["B"]["bbox"], b_box)
                self.assertAlmostEqual(by_region["A"]["score"], exp_a[conf_type], places=12)
                self.assertAlmostEqual(by_region["B"]["score"], exp_b[conf_type], places=12)

    def test_avg_box_count_correction_and_weighted_max_conf(self) -> None:
        single_dup = [coco_det(1, 1, [10.0, 10.0, 50.0, 50.0], 0.3), coco_det(1, 1, [11.0, 11.0, 50.0, 50.0], 0.3)]
        three_m0 = [coco_det(2, 1, [10.0, 10.0, 50.0, 50.0], 0.3), coco_det(2, 1, [11.0, 10.0, 50.0, 50.0], 0.3)]
        three_m1, three_m2 = [coco_det(2, 1, [10.0, 11.0, 50.0, 50.0], 0.3)], [coco_det(2, 1, [11.0, 11.0, 50.0, 50.0], 0.3)]
        wm0 = [coco_det(3, 1, [100.0, 100.0, 50.0, 50.0], 0.6)]
        wm1 = [coco_det(3, 1, [10.0, 10.0, 50.0, 50.0], 0.8), coco_det(3, 1, [102.0, 102.0, 50.0, 50.0], 0.9)]
        for use_numpy in self._backends():
            for inp in ([single_dup], [three_m0, three_m1, three_m2]):
                out, _ = wbf.fuse_detections(inp, conf_type="avg", use_numpy=use_numpy)
                self.assertEqual(len(out), 1)
                self.assertAlmostEqual(out[0]["score"], 0.3, places=12)
            out_wmax, _ = wbf.fuse_detections([wm0, wm1], weights=[2.0, 1.0], conf_type="max", use_numpy=use_numpy)
            by_x = {("lone" if d["bbox"][0] < 50.0 else "pair"): d for d in out_wmax}
            self.assertEqual(len(out_wmax), 2)
            self.assertAlmostEqual(by_x["lone"]["score"], 0.4, places=12)
            self.assertAlmostEqual(by_x["pair"]["score"], 0.6, places=12)

    def test_min_models_filters_single_model_hallucinations(self) -> None:
        m0 = [coco_det(1, 1, [10, 10, 50, 50], 0.9), coco_det(1, 1, [200, 10, 50, 50], 0.8), coco_det(1, 1, [400, 10, 50, 50], 0.99), coco_det(1, 1, [402, 10, 50, 50], 0.98)]
        m1 = [coco_det(1, 1, [12, 12, 50, 50], 0.85), coco_det(1, 1, [600, 10, 50, 50], 0.95)]
        m2 = [coco_det(1, 1, [11, 11, 50, 50], 0.80), coco_det(1, 1, [202, 12, 50, 50], 0.75)]
        fused1, sum1 = wbf.fuse_detections([m0, m1, m2], min_models=1)
        self.assertEqual((len(fused1), sum1["dropped_min_models"]), (4, 0))
        self.assertAlmostEqual(sum1["consensus_rate"], 0.5, places=6)

        fused2, sum2 = wbf.fuse_detections([m0, m1, m2], min_models=2)
        self.assertEqual((len(fused2), sum2["dropped_min_models"], sum2["consensus_boxes"], sum2["full_consensus_boxes"]), (2, 2, 2, 1))
        self.assertAlmostEqual(sum2["consensus_rate"], 0.5, places=6)
        self.assertAlmostEqual(sum2["fused_consensus_rate"], 1.0, places=6)
        xs = sorted(d["bbox"][0] for d in fused2)
        self.assertTrue(xs[0] < 20.0 and 190.0 < xs[1] < 210.0)

        fused3, sum3 = wbf.fuse_detections([m0, m1, m2], min_models=3)
        self.assertEqual((len(fused3), sum3["dropped_min_models"]), (1, 3))
        self.assertLess(fused3[0]["bbox"][0], 20.0)

    def test_class_isolation_image_isolation_and_deterministic_tie_breaking(self) -> None:
        m0 = [coco_det(1, 1, [10, 10, 80, 80], 0.9), coco_det(2, 1, [10, 10, 80, 80], 0.9)]
        m1 = [coco_det(1, 3, [10, 10, 80, 80], 0.85)]
        fused, _ = wbf.fuse_detections([m0, m1], conf_type="avg")
        self.assertEqual((len(fused), {(d["image_id"], d["category_id"]) for d in fused}), (3, {(1, 1), (1, 3), (2, 1)}))
        self.assertTrue(all(d["bbox"] == [10.0, 10.0, 80.0, 80.0] for d in fused))

        tie_m0 = [coco_det(5, 1, [0.0, 0.0, 100.0, 100.0], 0.9), coco_det(5, 1, [100.0, 0.0, 100.0, 100.0], 0.8)]
        tie_m1 = [coco_det(5, 1, [50.0, 0.0, 100.0, 100.0], 0.7)]
        results = [wbf.fuse_detections([order, tie_m1], iou_thr=0.30, conf_type="avg", use_numpy=un)[0]
                   for un in self._backends() for order in (tie_m0, list(reversed(tie_m0)))]
        for out in results:
            self.assertEqual((len(out), out), (2, results[0]))
            self.assertAlmostEqual(out[0]["score"], 0.8, places=12)
            self.assertAlmostEqual(out[0]["bbox"][0], (0.7 * 50.0) / 1.6, places=12)
            self.assertAlmostEqual(out[1]["score"], 0.4, places=12)
            self.assertEqual(out[1]["bbox"], [100.0, 0.0, 100.0, 100.0])

    def test_numpy_and_python_parity_on_crowded_scene_and_zero_score(self) -> None:
        rng, models = random.Random(42), [[], [], []]
        for cx, cy in [(rng.uniform(50, 550), rng.uniform(50, 550)) for _ in range(18)]:
            wb, hb = rng.uniform(30, 90), rng.uniform(30, 90)
            for m in range(3):
                if rng.random() < 0.85:
                    models[m].append(coco_det(42, 1, [cx + rng.uniform(-6, 6), cy + rng.uniform(-6, 6), wb + rng.uniform(-4, 4), hb + rng.uniform(-4, 4)], round(rng.uniform(0.02, 0.99), 4)))

        opts = dict(weights=[1.5, 1.2, 1.0], conf_type="box_and_model_avg", min_models=2)
        py_out, py_sum = wbf.fuse_detections(models, use_numpy=False, **opts)
        self.assertEqual(py_sum["backend"], "python")
        self.assertGreater(len(py_out), 0)
        if wbf._np is not None:
            np_out, np_sum = wbf.fuse_detections(models, use_numpy=True, **opts)
            auto_out, auto_sum = wbf.fuse_detections(models, use_numpy=None, **opts)
            self.assertEqual((np_sum["backend"], auto_sum["backend"], len(py_out), len(py_out)), ("numpy", "numpy", len(np_out), len(auto_out)))
            for a, b, c in zip(py_out, np_out, auto_out):
                self.assertEqual((a["image_id"], a["category_id"]), (b["image_id"], b["category_id"]))
                self._assert_box_close([*a["bbox"], a["score"]], [*b["bbox"], b["score"]])
                self._assert_box_close([*a["bbox"], a["score"]], [*c["bbox"], c["score"]])

        z0, z1 = [coco_det(1, 1, [10.0, 10.0, 40.0, 40.0], 0.0)], [coco_det(1, 1, [12.0, 12.0, 40.0, 40.0], 0.0)]
        for un in self._backends():
            z_out, _ = wbf.fuse_detections([z0, z1], weights=[3.0, 1.0], skip_box_thr=0.0, use_numpy=un)
            self.assertEqual((len(z_out), z_out[0]["score"]), (1, 0.0))
            self.assertAlmostEqual(z_out[0]["bbox"][0], 10.5, places=12)

    def test_rejects_non_finite_non_positive_dims_out_of_range_scores_and_bad_args(self) -> None:
        bad_detections = [
            coco_det(1, 1, [float("nan"), 10, 20, 20], 0.8), coco_det(1, 1, [10, float("inf"), 20, 20], 0.8),
            coco_det(1, 1, [10, 10, float("-inf"), 20], 0.8), coco_det(1, 1, [10, 10, 20, float("nan")], 0.8),
            coco_det(1, 1, [10, 10, 20, 20], float("nan")), coco_det(1, 1, [10, 10, 20, 20], float("inf")),
            coco_det(1, 1, [10, 10, 0.0, 20], 0.8), coco_det(1, 1, [10, 10, -5.0, 20], 0.01),
            coco_det(1, 1, [10, 10, 20, 0.0], 0.8), coco_det(1, 1, [10, 10, 20, -1.0], 0.8),
            coco_det(1, 1, [0.0, 0.0, 1e200, 1e200], 0.8), coco_det(1, 1, [1e16, 0.0, 1.0, 10.0], 0.8),
            coco_det(1, 1, [0.0, 1e16, 10.0, 1.0], 0.8), coco_det(1, 1, [10, 10, 20, 20], -0.01),
            coco_det(1, 1, [10, 10, 20, 20], 1.0001), coco_det(True, 1, [10, 10, 20, 20], 0.8),
            coco_det(1, 1, [10, 10, 20], 0.8), coco_det(1, 1, [10, 10, 20, 20], True),
            {"image_id": 1, "category_id": 1, "bbox": [10, 10, 20, 20]},
        ]
        for bad in bad_detections:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                wbf.fuse_detections([[bad]])

        valid = [[coco_det(1, 1, [10, 10, 20, 20], 0.8)]]
        with self.assertRaises(ValueError):
            wbf.fuse_detections([])
        for kw in (
            *({"weights": w} for w in ([0.0], [-1.0], [float("nan")], [float("inf")], [1.0, 2.0])),
            *({"iou_thr": v} for v in (0.0, -0.1, 1.1, float("nan"))),
            *({"skip_box_thr": v} for v in (-0.1, 1.1, float("nan"))),
            {"conf_type": "median"},
            *({"min_models": m} for m in (0, 2, True)),
        ):
            with self.assertRaises(ValueError):
                wbf.fuse_detections(valid, **kw)  # type: ignore[arg-type]

    def test_val2017_leakage_guard_fail_closed_and_exclude_val(self) -> None:
        val_ann = _write_json(self.root / "instances_val2017.json", {"images": [{"id": 999, "file_name": "000000000999.jpg", "width": 200, "height": 200}], "annotations": [], "categories": [{"id": 1, "name": "person"}]})
        val_dir = self.root / "val2017"
        _write_dummy_jpg(val_dir / "000000000888.jpg")
        empty_val = _write_json(self.root / "empty_val.json", {"images": [], "annotations": []})
        m0_path = _write_json(self.root / "m0.json", [coco_det(999, 1, [10, 10, 40, 40], 0.9), coco_det(500, 1, [10, 10, 40, 40], 0.8)])
        m1_path = _write_json(self.root / "m1.json", [coco_det(888, 1, [10, 10, 40, 40], 0.02), coco_det(500, 1, [12, 12, 40, 40], 0.85)])
        out_fail = self.root / "should_not_exist.json"

        self._check_leakage([m0_path, m1_path], out_fail, val_annotations=val_ann, val_images_dir=val_dir)
        for kw in ({"val_annotations": self.root / "missing_val.json"}, {"val_images_dir": self.root / "missing_val_dir"}, {"forbidden_ids_path": self.root / "missing_forb.txt"}):
            with self.assertRaises(FileNotFoundError):
                wbf.fuse_files([m0_path, m1_path], out_fail, **kw)

        empty_dir, empty_forb = self.root / "empty_val_dir", self.root / "empty_forb.txt"
        empty_dir.mkdir(parents=True, exist_ok=True); empty_forb.write_text("# comment only\n\n", encoding="utf-8")
        for kw in ({"val_annotations": empty_val}, {"val_images_dir": empty_dir}, {"forbidden_ids_path": empty_forb}):
            with self.assertRaisesRegex(ValueError, "Validation leakage guard is empty"):
                wbf.fuse_files([m0_path, m1_path], out_fail, **kw)

        out_clean = self.root / "clean.json"
        out_clean.write_text('[{"stale": true}]\n', encoding="utf-8")
        summary = wbf.fuse_files([m0_path, m1_path], out_clean, val_annotations=val_ann, val_images_dir=val_dir, exclude_val=True)
        self.assertEqual((summary["val_overlap_images"], summary["val_overlap_boxes"], summary["fused_boxes"]), (2, 2, 1))
        self.assertEqual([d["image_id"] for d in json.loads(out_clean.read_text(encoding="utf-8"))], [500])
        self.assertEqual([p.name for p in out_clean.parent.iterdir() if p.name.startswith(".clean.json.")], [])

    def test_forbidden_unicode_decimal_stem_matches_coco_id(self) -> None:
        forbidden = self.root / "forbidden.txt"
        forbidden.write_text("１２３.jpg\n", encoding="utf-8")
        detections = [[coco_det(i, 1, [10, 10, 40, 40], 0.9) for i in (123, 456)]]
        with self.assertRaisesRegex(ValueError, "val2017 leakage detected"):
            wbf.fuse_detections(detections, forbidden_ids_path=forbidden)
        fused, stats = wbf.fuse_detections(detections, forbidden_ids_path=forbidden, exclude_val=True)
        self.assertEqual([d["image_id"] for d in fused], [456])
        self.assertEqual((stats["val_overlap_images"], stats["val_overlap_boxes"]), (1, 1))

    def test_failed_serialization_preserves_previous_fusion_output(self) -> None:
        records = [{"score": 0.5}, {"score": float("nan")}]
        for writer in (wbf.write_json_atomic, wbf.write_jsonl_atomic):
            with self.subTest(writer=writer.__name__):
                output = self.root / "predictions"
                output.write_bytes(b"previous")
                with self.assertRaises(ValueError):
                    writer(output, records)
                self.assertEqual((output.read_bytes(), list(self.root.iterdir())), (b"previous", [output]))

    def test_cli_and_integration_roundtrip_to_make_pseudo_dataset(self) -> None:
        inputs = [_write_json(self.root / f"{name}.json", dets) for name, dets in teacher_detections().items()]
        self._check_round_trip(inputs, self.root / "fused_out" / "unlabeled2017_wbf.json")


if __name__ == "__main__":
    unittest.main()
