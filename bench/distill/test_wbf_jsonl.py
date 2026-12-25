"""Unit and integration tests for JSONL WBF (`wbf_jsonl.py`, `wbf_ensemble.py`)
and `pseudo_label.py` `--rank-table` / `--edge-max-area-frac` forwarding.
"""

from __future__ import annotations

import contextlib
import io
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unittest

DISTILL_DIR = Path(__file__).resolve().parent
if str(DISTILL_DIR) not in sys.path:
    sys.path.insert(0, str(DISTILL_DIR))

import make_pseudo_dataset as mpd  # noqa: E402
import pseudo_label as pl  # noqa: E402
import wbf_ensemble as wbf  # noqa: E402
import wbf_jsonl  # noqa: E402


def _write_json(path: Path, obj: object) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj), encoding="utf-8")
    return path


def _write_jsonl(path: Path, records: list[dict[str, object]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "\n".join(json.dumps(r) for r in records) + ("\n" if records else "")
    path.write_text(text, encoding="utf-8")
    return path


def _write_dummy_jpg(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"\xff\xd8\xff\xd9")
    return path


def _pred_rec(
    file_path: str,
    boxes: list[dict[str, object]],
    *,
    width: int = 640,
    height: int = 480,
) -> dict[str, object]:
    return {
        "event": "prediction",
        "file": file_path,
        "image": {"width": width, "height": height},
        "boxes": boxes,
    }


class TestPseudoLabelFlags(unittest.TestCase):
    def test_backward_compatible_dry_run_and_new_flag_forwarding(self) -> None:
        base_argv = [
            "--model", "folo2-l.folo",
            "--source", "unlabeled2017",
            "--out-jsonl", "preds.jsonl",
            "--dry-run",
        ]
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = pl.main(base_argv)
        self.assertEqual(rc, 0)
        doc = json.loads(buf.getvalue())
        self.assertEqual(set(doc.keys()), {"command"})
        self.assertNotIn("--rank-table", doc["command"])
        self.assertNotIn("--edge-max-area-frac", doc["command"])

        # Forward --rank-table with default --score dfl-rank
        args_rt = pl.parse_args(
            [
                "--model", "folo2-l.folo",
                "--source", "unlabeled2017",
                "--out-jsonl", "preds.jsonl",
                "--rank-table", "tables/rank_27.json",
            ]
        )
        cmd_rt = pl.build_predict_command(args_rt)
        idx_rt = cmd_rt.index("--rank-table")
        self.assertEqual(cmd_rt[idx_rt + 1], str(Path("tables/rank_27.json")))

        # Forward --edge-max-area-frac with single-scale --refine-edges (including 1.0 boundary)
        for frac_str in ("0.25", "1.0"):
            args_edge = pl.parse_args(
                [
                    "--model", "folo2-l.folo",
                    "--source", "unlabeled2017",
                    "--out-jsonl", "preds.jsonl",
                    "--refine-edges",
                    "--edge-max-area-frac", frac_str,
                    "--rank-table", "rank.json",
                ]
            )
            cmd_edge = pl.build_predict_command(args_edge)
            self.assertIn("--refine-edges", cmd_edge)
            idx_em = cmd_edge.index("--edge-max-area-frac")
            self.assertEqual(cmd_edge[idx_em + 1], str(float(frac_str)))
            self.assertIn("--rank-table", cmd_edge)

    def test_rank_table_and_edge_max_area_frac_validation_errors(self) -> None:
        # --rank-table requires --score dfl-rank
        for bad_score in ("none", "elc", "dfl-cgr", "dfl-loop"):
            args = pl.parse_args(
                [
                    "--model", "m.folo",
                    "--source", "imgs",
                    "--out-jsonl", "o.jsonl",
                    "--score", bad_score,
                    "--rank-table", "rank.json",
                ]
            )
            with self.assertRaisesRegex(ValueError, "--rank-table requires --score dfl-rank"):
                pl.build_predict_command(args)

        # CLI subprocess exits cleanly with non-zero code on validation mismatch
        proc = subprocess.run(
            [
                sys.executable,
                str(DISTILL_DIR / "pseudo_label.py"),
                "--model", "m.folo",
                "--source", "imgs",
                "--out-jsonl", "o.jsonl",
                "--score", "none",
                "--rank-table", "rank.json",
                "--dry-run",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("--rank-table requires --score dfl-rank", proc.stderr)

        # Empty --rank-table rejected
        with self.assertRaises(SystemExit):
            with contextlib.redirect_stderr(io.StringIO()):
                pl.parse_args(["--model", "m.folo", "--source", "imgs", "--out-jsonl", "o.jsonl", "--rank-table", ""])

        # --edge-max-area-frac requires --refine-edges
        args_no_edges = pl.parse_args(
            [
                "--model", "m.folo",
                "--source", "imgs",
                "--out-jsonl", "o.jsonl",
                "--edge-max-area-frac", "0.25",
            ]
        )
        with self.assertRaisesRegex(ValueError, "--edge-max-area-frac requires --refine-edges"):
            pl.build_predict_command(args_no_edges)

        # --edge-max-area-frac conflicts with --pyramid-sizes
        args_pyr = pl.parse_args(
            [
                "--model", "m.folo",
                "--source", "imgs",
                "--out-jsonl", "o.jsonl",
                "--refine-edges",
                "--pyramid-sizes", "576,640,832,1152",
                "--edge-max-area-frac", "0.25",
            ]
        )
        with self.assertRaisesRegex(ValueError, "conflicts with --pyramid-sizes"):
            pl.build_predict_command(args_pyr)

        # Out-of-range / non-finite --edge-max-area-frac values
        for bad_frac in (0.0, -0.1, 1.0001, float("nan"), float("inf"), float("-inf"), True):
            args_bad = pl.parse_args(
                ["--model", "m.folo", "--source", "imgs", "--out-jsonl", "o.jsonl", "--refine-edges"]
            )
            args_bad.edge_max_area_frac = bad_frac
            with self.subTest(bad_frac=bad_frac):
                with self.assertRaisesRegex(ValueError, "--edge-max-area-frac must be finite"):
                    pl.build_predict_command(args_bad)


class TestWbfJsonl(unittest.TestCase):
    def setUp(self) -> None:
        tmp_base = os.environ.get("FOLO_TEST_TMP") or None
        if tmp_base:
            Path(tmp_base).mkdir(parents=True, exist_ok=True)
        self._tmp = tempfile.TemporaryDirectory(dir=tmp_base, prefix="folo-wbf-jsonl-")
        self.root = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _backends(self) -> list[bool]:
        return [False, True] if wbf._np is not None else [False]

    def test_format_auto_detection_explicit_modes_and_mixed_rejection(self) -> None:
        coco_p = _write_json(
            self.root / "m0.json",
            [{"image_id": 1, "category_id": 1, "bbox": [10.0, 20.0, 40.0, 40.0], "score": 0.9}],
        )
        jsonl_p = _write_jsonl(
            self.root / "m1.jsonl",
            [
                {"event": "profile", "profile": {}},
                _pred_rec(
                    "/data/000000000001.jpg",
                    [{"class": 0, "name": "person", "x1": 10.0, "y1": 20.0, "x2": 50.0, "y2": 60.0, "score": 0.9}],
                ),
                {"event": "done", "images": 1},
            ],
        )
        # JSONL content with a `.json` suffix must still auto-detect as jsonl
        jsonl_dot_json = _write_jsonl(
            self.root / "m2.json",
            [
                _pred_rec(
                    "/data/000000000001.jpg",
                    [{"class": 0, "name": "person", "x1": 12.0, "y1": 22.0, "x2": 52.0, "y2": 62.0, "score": 0.8}],
                )
            ],
        )
        empty_jsonl = self.root / "empty.jsonl"
        empty_jsonl.write_text("", encoding="utf-8")
        empty_json = self.root / "empty.json"
        empty_json.write_text("", encoding="utf-8")
        bad_dict = _write_json(self.root / "annotations.json", {"images": [], "annotations": []})

        self.assertEqual(wbf.detect_input_format(coco_p), "coco")
        self.assertEqual(wbf.detect_input_format(jsonl_p), "jsonl")
        self.assertEqual(wbf.detect_input_format(jsonl_dot_json), "jsonl")
        self.assertEqual(wbf.detect_input_format(empty_jsonl), "jsonl")
        self.assertEqual(wbf.resolve_input_format([jsonl_p, jsonl_dot_json], "auto"), "jsonl")
        self.assertEqual(wbf.resolve_input_format([coco_p], "auto"), "coco")

        # Mixed COCO + JSONL must fail closed
        with self.assertRaisesRegex(ValueError, "Mixed input formats"):
            wbf.fuse_files([coco_p, jsonl_p], self.root / "mixed.out")

        # Unrecognized dict & empty `.json` rejected in auto mode
        with self.assertRaisesRegex(ValueError, "Unrecognized prediction file format"):
            wbf.detect_input_format(bad_dict)
        with self.assertRaisesRegex(ValueError, "Cannot auto-detect format of empty file"):
            wbf.detect_input_format(empty_json)

        # Explicit format mismatches rejected
        with self.assertRaises(ValueError):
            wbf.fuse_files([jsonl_p], self.root / "bad_coco.json", input_format="coco")
        with self.assertRaises(ValueError):
            wbf.fuse_files([coco_p], self.root / "bad_jsonl.jsonl", input_format="jsonl")
        with self.assertRaisesRegex(ValueError, "--input-format"):
            wbf.fuse_files([coco_p], self.root / "bad_fmt.json", input_format="xml")

        # Auto COCO emits "format": "coco"; Auto JSONL emits "format": "jsonl"
        coco_sum = wbf.fuse_files([coco_p], self.root / "out_coco.json")
        self.assertEqual(coco_sum["format"], "coco")
        jsonl_sum = wbf.fuse_files([jsonl_p, jsonl_dot_json], self.root / "out_jsonl.jsonl")
        self.assertEqual(jsonl_sum["format"], "jsonl")
        self.assertEqual(jsonl_sum["fused_boxes"], 1)

        # Explicit --input-format jsonl works on empty `.jsonl`
        empty_sum = wbf.fuse_files([empty_jsonl], self.root / "out_empty.jsonl", input_format="jsonl")
        self.assertEqual(empty_sum["format"], "jsonl")
        self.assertEqual(empty_sum["images"], 0)
        self.assertEqual((self.root / "out_empty.jsonl").read_text(encoding="utf-8"), "")

    def test_exact_numerical_parity_between_coco_and_jsonl_across_backends_and_conf_types(self) -> None:
        rng = random.Random(2026)
        coco_models: list[list[dict[str, object]]] = [[], [], []]
        jsonl_boxes: list[dict[int, list[dict[str, object]]]] = [{}, {}, {}]
        class_names = {0: "person", 1: "car", 2: "dog"}

        for img_id in (10, 25):
            for m_idx in range(3):
                jsonl_boxes[m_idx][img_id] = []
            # Dense crowded cluster group (>= 24 candidates for class 0) to trigger NumPy auto fast path
            n_objs = 14 if img_id == 10 else 5
            for obj_i in range(n_objs):
                cls_id = 0 if img_id == 10 and obj_i < 12 else (obj_i % 3)
                x = round(rng.uniform(20.0, 480.0), 3)
                y = round(rng.uniform(20.0, 340.0), 3)
                bw = round(rng.uniform(25.0, 90.0), 3)
                bh = round(rng.uniform(25.0, 90.0), 3)
                for m_idx in range(3):
                    if rng.random() < 0.85:
                        dx, dy = round(rng.uniform(-5.0, 5.0), 3), round(rng.uniform(-5.0, 5.0), 3)
                        dw, dh = round(rng.uniform(-3.0, 3.0), 3), round(rng.uniform(-3.0, 3.0), 3)
                        x1 = x + dx
                        y1 = y + dy
                        w = max(5.0, bw + dw)
                        h = max(5.0, bh + dh)
                        x2 = x1 + w
                        y2 = y1 + h
                        score = round(rng.uniform(0.01, 0.99), 4)
                        coco_models[m_idx].append(
                            {"image_id": img_id, "category_id": cls_id, "bbox": [x1, y1, w, h], "score": score}
                        )
                        box: dict[str, object] = {
                            "class": cls_id, "x1": x1, "y1": y1, "x2": x2, "y2": y2, "score": score,
                        }
                        if m_idx == 0:
                            box["name"] = class_names[cls_id]
                        jsonl_boxes[m_idx][img_id].append(box)

        jsonl_models = [
            [
                _pred_rec(f"/mnt/t{m_idx}/{img_id:012d}.jpg", jsonl_boxes[m_idx][img_id], width=640, height=480)
                for img_id in (10, 25)
            ]
            for m_idx in range(3)
        ]

        weights = [1.5, 1.2, 1.0]
        backends: list[bool | None] = [False, None] + ([True] if wbf._np is not None else [])
        for use_numpy in backends:
            for conf_type in wbf.CONF_TYPES:
                for min_models in (1, 2):
                    coco_fused, coco_sum = wbf.fuse_detections(
                        coco_models,
                        weights=weights,
                        iou_thr=0.55,
                        skip_box_thr=0.05,
                        conf_type=conf_type,
                        min_models=min_models,
                        use_numpy=use_numpy,
                    )
                    jsonl_fused, jsonl_sum = wbf.fuse_jsonl_records(
                        jsonl_models,
                        weights=weights,
                        iou_thr=0.55,
                        skip_box_thr=0.05,
                        conf_type=conf_type,
                        min_models=min_models,
                        use_numpy=use_numpy,
                    )
                    self.assertEqual(coco_sum["format"], "coco")
                    self.assertEqual(jsonl_sum["format"], "jsonl")
                    self.assertEqual(coco_sum["backend"], jsonl_sum["backend"])
                    for key in (
                        "input_boxes_per_model",
                        "kept_boxes_per_model",
                        "skipped_low_score_boxes",
                        "total_clusters",
                        "multi_model_clusters",
                        "dropped_min_models",
                        "fused_boxes",
                        "consensus_boxes",
                        "full_consensus_boxes",
                        "consensus_rate",
                        "fused_consensus_rate",
                        "mean_models_per_box",
                    ):
                        self.assertEqual(coco_sum[key], jsonl_sum[key], f"mismatch on {key}")

                    # Flatten JSONL boxes into COCO coordinates and compare box-by-box
                    flat_jsonl: list[tuple[int, int, float, float, float, float, float]] = []
                    for rec in jsonl_fused:
                        img_id = int(Path(rec["file"]).stem)
                        for b in rec["boxes"]:
                            self.assertEqual(b["name"], class_names[b["class"]])
                            flat_jsonl.append(
                                (
                                    img_id,
                                    b["class"],
                                    b["x1"],
                                    b["y1"],
                                    b["x2"] - b["x1"],
                                    b["y2"] - b["y1"],
                                    b["score"],
                                )
                            )
                    self.assertEqual(len(flat_jsonl), len(coco_fused))
                    for c_det, j_tup in zip(coco_fused, flat_jsonl):
                        self.assertEqual(c_det["image_id"], j_tup[0])
                        self.assertEqual(c_det["category_id"], j_tup[1])
                        self.assertAlmostEqual(c_det["bbox"][0], j_tup[2], places=12)
                        self.assertAlmostEqual(c_det["bbox"][1], j_tup[3], places=12)
                        self.assertAlmostEqual(c_det["bbox"][2], j_tup[4], places=12)
                        self.assertAlmostEqual(c_det["bbox"][3], j_tup[5], places=12)
                        self.assertAlmostEqual(c_det["score"], j_tup[6], places=12)

    def test_mount_prefix_reconciliation_class_names_empty_images_and_conflict_rejection(self) -> None:
        # Different mount prefixes (POSIX + Windows) fuse by unique basename; identical path preserved;
        # class name omitted when absent everywhere, preserved when present on at least one teacher;
        # empty-box image preserved in deterministic sorted order.
        t0 = [
            _pred_rec(
                "/mnt/colab/unlabeled2017/000000000200.jpg",
                [
                    {"class": 0, "name": "person", "x1": 10, "y1": 10, "x2": 110, "y2": 110, "score": 0.9},
                    {"class": 5, "x1": 200, "y1": 10, "x2": 260, "y2": 70, "score": 0.8},
                ],
                width=640,
                height=480,
            ),
            _pred_rec(
                "/shared/000000000100.jpg",
                [{"class": 0, "x1": 10, "y1": 10, "x2": 50, "y2": 50, "score": 0.85}],
                width=320,
                height=240,
            ),
        ]
        t1 = [
            _pred_rec(
                r"D:\datasets\unlabeled2017\000000000200.jpg",
                [
                    {"class": 0, "x1": 14, "y1": 12, "x2": 114, "y2": 112, "score": 0.7},
                    {"class": 5, "x1": 202, "y1": 12, "x2": 262, "y2": 72, "score": 0.6},
                ],
                width=640,
                height=480,
            ),
            _pred_rec("/shared/000000000100.jpg", [], width=320, height=240),
        ]

        fused, summary = wbf_jsonl.fuse_jsonl_records([t0, t1], min_models=2, conf_type="avg")
        self.assertEqual([r["file"] for r in fused], ["/shared/000000000100.jpg", "000000000200.jpg"])
        self.assertEqual(summary["images"], 2)
        self.assertEqual(summary["images_with_boxes"], 1)
        self.assertEqual(summary["empty_images"], 1)
        self.assertEqual(fused[0]["boxes"], [])
        self.assertEqual(len(fused[1]["boxes"]), 2)
        by_cls = {b["class"]: b for b in fused[1]["boxes"]}
        self.assertEqual(by_cls[0]["name"], "person")
        self.assertNotIn("name", by_cls[5])

        # Duplicate / conflicting basename within one teacher file rejected
        dup_t0 = [
            _pred_rec("/a/000000000500.jpg", []),
            _pred_rec("/b/000000000500.jpg", []),
        ]
        with self.assertRaisesRegex(ValueError, "conflicting/duplicate image basename"):
            wbf.fuse_jsonl_records([dup_t0])

        # Case-colliding basename within one teacher rejected
        dup_case = [
            _pred_rec("/a/Scene01.JPG", []),
            _pred_rec("/b/scene01.jpg", []),
        ]
        with self.assertRaisesRegex(ValueError, "conflicting/duplicate image basename"):
            wbf.fuse_jsonl_records([dup_case])

        # Mismatched (width, height) across teachers rejected (even with 0 boxes)
        dim_t0 = [_pred_rec("/a/000000000500.jpg", [], width=640, height=480)]
        dim_t1 = [_pred_rec("/b/000000000500.jpg", [], width=800, height=600)]
        with self.assertRaisesRegex(ValueError, "Mismatched image dimensions"):
            wbf.fuse_jsonl_records([dim_t0, dim_t1])

        # Conflicting class name for same class ID rejected
        cname_t0 = [
            _pred_rec("/a/1.jpg", [{"class": 0, "name": "person", "x1": 0, "y1": 0, "x2": 10, "y2": 10, "score": 0.9}])
        ]
        cname_t1 = [
            _pred_rec("/a/1.jpg", [{"class": 0, "name": "car", "x1": 0, "y1": 0, "x2": 10, "y2": 10, "score": 0.9}])
        ]
        with self.assertRaisesRegex(ValueError, "Conflicting class name"):
            wbf.fuse_jsonl_records([cname_t0, cname_t1])

    def test_strict_validation_rejects_malformed_records_and_boxes(self) -> None:
        bad_boxes = [
            {"class": -1, "x1": 0, "y1": 0, "x2": 10, "y2": 10, "score": 0.9},
            {"class": True, "x1": 0, "y1": 0, "x2": 10, "y2": 10, "score": 0.9},
            {"class": 0.0, "x1": 0, "y1": 0, "x2": 10, "y2": 10, "score": 0.9},
            {"class": 0, "x1": 180.0, "y1": 0.0, "x2": 100.0, "y2": 10.0, "score": 0.9},
            {"class": 0, "x1": 180.0, "y1": 0.0, "x2": 100.0, "y2": 0.0, "score": 0.9},
            {"class": 0, "x1": 20, "y1": 0, "x2": 10, "y2": 10, "score": 0.9},
            {"class": 0, "x1": 0, "y1": 10, "x2": 10, "y2": 5, "score": 0.01},  # below skip_box_thr!
            {"class": 0, "x1": float("nan"), "y1": 0, "x2": 10, "y2": 10, "score": 0.9},
            {"class": 0, "x1": 0, "y1": 0, "x2": float("inf"), "y2": 10, "score": 0.9},
            {"class": 0, "x1": 0, "y1": 0, "x2": 1e200, "y2": 1e200, "score": 0.9},
            {"class": 0, "x1": 100.0, "y1": 0.0, "x2": 180.0, "y2": 0.0, "score": 1.5},  # zero-area + bad score
            {"class": -1, "x1": 100.0, "y1": 0.0, "x2": 180.0, "y2": 0.0, "score": 0.5},  # zero-area + bad class
            {"class": 0, "x1": 0, "y1": 0, "x2": 10, "y2": 10, "score": -0.01},
            {"class": 0, "x1": 0, "y1": 0, "x2": 10, "y2": 10, "score": 1.01},
            {"class": 0, "x1": 0, "y1": 0, "x2": 10, "y2": 10, "score": float("nan")},
            {"class": 0, "x1": 0, "y1": 0, "x2": 10, "y2": 10, "score": True},
            {"class": 0, "name": "", "x1": 0, "y1": 0, "x2": 10, "y2": 10, "score": 0.9},
            {"class": 0, "x1": 0, "y1": 0, "x2": 10, "y2": 10},  # missing score
        ]
        for box in bad_boxes:
            with self.subTest(box=box):
                with self.assertRaises(ValueError):
                    wbf.fuse_jsonl_records([[_pred_rec("/a/1.jpg", [box])]])

        bad_records: list[object] = [
            {"event": "unknown", "file": "/a/1.jpg", "image": {"width": 100, "height": 100}, "boxes": []},
            {"event": ["prediction"], "file": "/a/1.jpg", "image": {"width": 100, "height": 100}, "boxes": []},
            {"event": {"k": "v"}, "file": "/a/1.jpg", "image": {"width": 100, "height": 100}, "boxes": []},
            {"event": "prediction", "file": "", "image": {"width": 100, "height": 100}, "boxes": []},
            {"event": "prediction", "file": "/a/dir/", "image": {"width": 100, "height": 100}, "boxes": []},
            {"event": "prediction", "file": "/data/   ", "image": {"width": 100, "height": 100}, "boxes": []},
            {"event": "prediction", "file": "/a/1.jpg", "image": {"width": 0, "height": 100}, "boxes": []},
            {"event": "prediction", "file": "/a/1.jpg", "image": {"width": 100, "height": -5}, "boxes": []},
            {"event": "prediction", "file": "/a/1.jpg", "image": {"width": True, "height": 100}, "boxes": []},
            {"event": "prediction", "file": "/a/1.jpg", "image": {"width": 100, "height": 100}, "boxes": "bad"},
            {"event": "prediction", "file": "/a/1.jpg", "boxes": []},
        ]
        for rec in bad_records:
            with self.subTest(rec=rec):
                with self.assertRaises(ValueError):
                    wbf.fuse_jsonl_records([[rec]])  # type: ignore[list-item]

        # Unhashable event in JSONL file fails with ValueError (not TypeError) in detect & load
        bad_ev_file = _write_jsonl(self.root / "bad_ev.jsonl", [{"event": ["prediction"], "file": "/a/1.jpg"}])
        with self.assertRaises(ValueError):
            wbf.detect_input_format(bad_ev_file)
        with self.assertRaises(ValueError):
            wbf.load_jsonl_predictions(bad_ev_file)

    def test_zero_area_clipped_boxes_bom_and_unicode_digit_stems(self) -> None:
        # 1) Finite zero-area letterbox-clipped boxes (x1==x2 or y1==y2, above or below skip_box_thr)
        #    are dropped cleanly while valid boxes fuse normally and image records stay preserved.
        t0 = [
            _pred_rec(
                "/data/000000000010.jpg",
                [
                    {"class": 0, "name": "person", "x1": 100.0, "y1": 0.0, "x2": 180.0, "y2": 0.0, "score": 0.85},
                    {"class": 0, "name": "person", "x1": 10.0, "y1": 20.0, "x2": 110.0, "y2": 120.0, "score": 0.8},
                ],
            ),
            _pred_rec(
                "/data/000000000011.jpg",
                [{"class": 0, "name": "person", "x1": 0.0, "y1": 10.0, "x2": 0.0, "y2": 50.0, "score": 0.01}],
            ),
        ]
        t1 = [
            _pred_rec(
                "/data/000000000010.jpg",
                [{"class": 0, "name": "person", "x1": 20.0, "y1": 30.0, "x2": 120.0, "y2": 130.0, "score": 0.6}],
            ),
            _pred_rec("/data/000000000011.jpg", []),
        ]
        fused, summary = wbf.fuse_jsonl_records([t0, t1], conf_type="avg")
        self.assertEqual(summary["skipped_zero_area_boxes"], 2)
        self.assertEqual(summary["skipped_low_score_boxes"], 0)
        self.assertEqual(summary["images"], 2)
        self.assertEqual(summary["images_with_boxes"], 1)
        self.assertEqual(summary["empty_images"], 1)
        self.assertEqual(summary["fused_boxes"], 1)
        self.assertEqual(len(fused[0]["boxes"]), 1)
        self.assertEqual(fused[1]["boxes"], [])

        # Zero-area box on a leaked val2017 image still fails closed under the val guard
        val_ann = _write_json(
            self.root / "val_zero.json",
            {"images": [{"id": 999, "file_name": "000000000999.jpg", "width": 640, "height": 480}], "annotations": []},
        )
        leaked_zero = [
            _pred_rec(
                "/data/000000000999.jpg",
                [{"class": 0, "x1": 100.0, "y1": 0.0, "x2": 180.0, "y2": 0.0, "score": 0.5}],
            )
        ]
        with self.assertRaisesRegex(ValueError, "val2017 leakage detected"):
            wbf.fuse_jsonl_records([leaked_zero], val_annotations=val_ann)

        # 2) Non-ASCII digit stems (e.g. Unicode superscript `².jpg`) never crash int() under val guard
        uni_rec = [
            _pred_rec(
                "/data/\u00b2.jpg",
                [{"class": 0, "x1": 10.0, "y1": 10.0, "x2": 50.0, "y2": 50.0, "score": 0.9}],
            )
        ]
        uni_fused, uni_sum = wbf.fuse_jsonl_records([uni_rec], val_annotations=val_ann)
        self.assertEqual(uni_sum["val_overlap_images"], 0)
        self.assertEqual(len(uni_fused), 1)
        self.assertEqual(uni_fused[0]["file"], "/data/\u00b2.jpg")

        # 3) UTF-8 BOM + leading whitespace in both JSONL and COCO JSON files
        bom_jsonl = self.root / "bom.jsonl"
        bom_jsonl.write_bytes(
            ("\ufeff   " + json.dumps(_pred_rec("/data/1.jpg", [{"class": 0, "x1": 10, "y1": 10, "x2": 50, "y2": 50, "score": 0.9}])) + "\n").encode("utf-8")
        )
        bom_coco = self.root / "bom.json"
        bom_coco.write_bytes(
            ('\ufeff   [{"image_id": 1, "category_id": 1, "bbox": [10, 10, 40, 40], "score": 0.9}]\n').encode("utf-8")
        )
        self.assertEqual(wbf.detect_input_format(bom_jsonl), "jsonl")
        self.assertEqual(wbf.detect_input_format(bom_coco), "coco")
        bom_j_sum = wbf.fuse_files([bom_jsonl], self.root / "bom_out.jsonl")
        bom_c_sum = wbf.fuse_files([bom_coco], self.root / "bom_out.json")
        self.assertEqual(bom_j_sum["format"], "jsonl")
        self.assertEqual(bom_j_sum["fused_boxes"], 1)
        self.assertEqual(bom_c_sum["format"], "coco")
        self.assertEqual(bom_c_sum["fused_boxes"], 1)

    def test_val2017_leakage_guard_fail_closed_and_exclude_val(self) -> None:
        val_ann = _write_json(
            self.root / "instances_val2017.json",
            {
                "images": [
                    {"id": 999, "file_name": "000000000999.jpg", "width": 200, "height": 200},
                    {"id": 42, "file_name": "custom_val_scene.jpg", "width": 200, "height": 200},
                ],
                "annotations": [],
                "categories": [{"id": 1, "name": "person"}],
            },
        )
        val_dir = self.root / "val2017"
        _write_dummy_jpg(val_dir / "000000000888.jpg")
        forb_txt = self.root / "forbidden.txt"
        forb_txt.write_text("777\nblocked_frame.png\n", encoding="utf-8")

        box_ok = {"class": 0, "name": "person", "x1": 10, "y1": 10, "x2": 50, "y2": 50, "score": 0.9}
        box_low = {"class": 0, "name": "person", "x1": 10, "y1": 10, "x2": 50, "y2": 50, "score": 0.01}

        m0_path = _write_jsonl(
            self.root / "m0.jsonl",
            [
                _pred_rec("/data/999.jpg", [box_ok]),  # unpadded numeric COCO ID match!
                _pred_rec("/data/custom_val_scene.jpg", []),  # empty-box val filename match!
                _pred_rec("/data/000000000500.jpg", [box_ok]),
            ],
        )
        m1_path = _write_jsonl(
            self.root / "m1.jsonl",
            [
                _pred_rec("/data/000000000888.jpg", [box_low]),  # val_dir match even below skip_box_thr!
                _pred_rec("/data/000000000777.jpg", [box_ok]),  # forbidden_ids numeric match!
                _pred_rec("/data/blocked_frame.jpg", [box_ok]),  # forbidden_ids stem match!
                _pred_rec("/data/000000000500.jpg", [box_ok]),
            ],
        )
        out_fail = self.root / "should_not_exist.jsonl"

        # Fail closed on each validation reference without creating output
        with self.assertRaisesRegex(ValueError, "val2017 leakage detected"):
            wbf.fuse_files([m0_path, m1_path], out_fail, val_annotations=val_ann)
        self.assertFalse(out_fail.exists())

        with self.assertRaisesRegex(ValueError, "val2017 leakage detected"):
            wbf.fuse_files([m0_path, m1_path], out_fail, val_images_dir=val_dir)
        self.assertFalse(out_fail.exists())

        with self.assertRaisesRegex(ValueError, "val2017 leakage detected"):
            wbf.fuse_files([m0_path, m1_path], out_fail, forbidden_ids_path=forb_txt)
        self.assertFalse(out_fail.exists())

        # Path containing val2017 component caught across teachers even when only teacher 1 has it
        vp0 = _write_jsonl(self.root / "vp0.jsonl", [_pred_rec("/unlabeled/000000000333.jpg", [box_ok])])
        vp1 = _write_jsonl(self.root / "vp1.jsonl", [_pred_rec("/coco/val2017/000000000333.jpg", [box_ok])])
        with self.assertRaisesRegex(ValueError, "val2017 leakage detected"):
            wbf.fuse_files([vp0, vp1], out_fail, val_annotations=val_ann)

        # --exclude-val without guard fails closed
        with self.assertRaisesRegex(ValueError, "--exclude-val requires"):
            wbf.fuse_files([m0_path, m1_path], out_fail, exclude_val=True)

        # Opt-in --exclude-val drops all 5 leaked images and atomically replaces existing output
        out_clean = self.root / "clean.jsonl"
        out_clean.write_text('{"stale":true}\n', encoding="utf-8")
        summary = wbf.fuse_files(
            [m0_path, m1_path],
            out_clean,
            val_annotations=val_ann,
            val_images_dir=val_dir,
            forbidden_ids_path=forb_txt,
            exclude_val=True,
        )
        self.assertEqual(summary["format"], "jsonl")
        self.assertEqual(summary["val_overlap_images"], 5)
        self.assertEqual(summary["val_overlap_boxes"], 4)
        self.assertEqual(summary["images"], 1)
        self.assertEqual(summary["fused_boxes"], 1)
        loaded = wbf.load_jsonl_predictions(out_clean)
        self.assertEqual([r["file"] for r in loaded], ["/data/000000000500.jpg"])
        leftovers = [p.name for p in out_clean.parent.iterdir() if p.name.startswith(".clean.jsonl.")]
        self.assertEqual(leftovers, [])

    def test_end_to_end_cli_jsonl_wbf_to_make_pseudo_dataset_soft_scores(self) -> None:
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
                        "id": 1, "image_id": 1, "category_id": 1,
                        "bbox": [20.0, 20.0, 60.0, 80.0], "area": 4800.0, "iscrowd": 0,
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

        # 3 teachers running on different mount prefixes of unlabeled2017:
        # - 500.jpg: 3-teacher consensus person + 2-teacher consensus car + 1-teacher hallucination
        # - 501.jpg: 1-teacher hallucination only -> dropped by --min-models 2 -> preserved as empty record
        t_x = _write_jsonl(
            self.root / "folo2_x.jsonl",
            [
                _pred_rec(
                    "/mnt/node0/unlabeled2017/000000000500.jpg",
                    [
                        {"class": 0, "name": "person", "x1": 40.0, "y1": 20.0, "x2": 120.0, "y2": 140.0, "score": 0.92},
                        {"class": 1, "name": "car", "x1": 180.0, "y1": 100.0, "x2": 270.0, "y2": 160.0, "score": 0.85},
                    ],
                    width=320,
                    height=240,
                ),
                _pred_rec(
                    "/mnt/node0/unlabeled2017/000000000501.jpg",
                    [{"class": 0, "name": "person", "x1": 10.0, "y1": 10.0, "x2": 60.0, "y2": 60.0, "score": 0.88}],
                    width=320,
                    height=240,
                ),
                {"event": "error", "file": "/mnt/node0/unlabeled2017/corrupt.jpg", "error": {"code": "image_decode_failed"}},
                {"event": "done", "images": 2, "failed": 1, "boxes": 3},
            ],
        )
        t_l = _write_jsonl(
            self.root / "folo2_l.jsonl",
            [
                _pred_rec(
                    "/mnt/node1/unlabeled2017/000000000500.jpg",
                    [
                        {"class": 0, "name": "person", "x1": 44.0, "y1": 22.0, "x2": 124.0, "y2": 142.0, "score": 0.88},
                        {"class": 1, "name": "car", "x1": 184.0, "y1": 98.0, "x2": 274.0, "y2": 158.0, "score": 0.78},
                    ],
                    width=320,
                    height=240,
                ),
                _pred_rec("/mnt/node1/unlabeled2017/000000000501.jpg", [], width=320, height=240),
                {"event": "done", "images": 2, "failed": 0, "boxes": 2},
            ],
        )
        t_s = _write_jsonl(
            self.root / "folo2_s.jsonl",
            [
                _pred_rec(
                    "/mnt/node2/unlabeled2017/000000000500.jpg",
                    [
                        {"class": 0, "name": "person", "x1": 42.0, "y1": 24.0, "x2": 122.0, "y2": 144.0, "score": 0.80},
                        {"class": 0, "name": "person", "x1": 250.0, "y1": 10.0, "x2": 290.0, "y2": 50.0, "score": 0.70},
                    ],
                    width=320,
                    height=240,
                ),
                _pred_rec("/mnt/node2/unlabeled2017/000000000501.jpg", [], width=320, height=240),
                {"event": "done", "images": 2, "failed": 0, "boxes": 2},
            ],
        )

        fused_dir = self.root / "fused_jsonl"
        fused_jsonl = fused_dir / "unlabeled2017_wbf.jsonl"
        stdout_buf = io.StringIO()
        with contextlib.redirect_stdout(stdout_buf):
            rc = wbf.main(
                [
                    "--inputs", str(t_x), str(t_l), str(t_s),
                    "--weights", "1.5,1.2,1.0",
                    "--iou-thr", "0.55",
                    "--skip-box-thr", "0.05",
                    "--conf-type", "avg",
                    "--min-models", "2",
                    "--val-annotations", str(val_ann),
                    "--output", str(fused_jsonl),
                ]
            )
        self.assertEqual(rc, 0)
        wbf_summary = json.loads(stdout_buf.getvalue())
        self.assertEqual(wbf_summary["format"], "jsonl")
        self.assertEqual(wbf_summary["fused_boxes"], 2)
        self.assertEqual(wbf_summary["dropped_min_models"], 2)
        self.assertEqual(wbf_summary["images"], 2)
        self.assertEqual(wbf_summary["images_with_boxes"], 1)
        self.assertEqual(wbf_summary["empty_images"], 1)
        self.assertEqual([p.name for p in fused_dir.iterdir()], ["unlabeled2017_wbf.jsonl"])

        # Feed directly into make_pseudo_dataset.build_dataset(..., soft_scores=True) — YOLO format!
        yolo_out = self.root / "pseudo_yolo"
        yolo_summary = mpd.build_dataset(
            predictions=[fused_jsonl],
            output_dir=yolo_out,
            fmt="yolo",
            min_conf=0.50,
            soft_scores=True,
            unlabeled_dir=unlab_dir,
            train_annotations=train_ann,
            train_images_dir=train_dir,
            val_annotations=val_ann,
            link_mode="copy",
        )
        self.assertEqual(yolo_summary["real_images"], 1)
        self.assertEqual(yolo_summary["pseudo_images"], 1)
        self.assertEqual(yolo_summary["pseudo_boxes"], 2)
        self.assertEqual(yolo_summary["dropped_empty"], 1)
        self.assertEqual(yolo_summary["val_overlap_found"], 0)
        self.assertTrue((yolo_out / "data.yaml").is_file())
        yolo_lines = (yolo_out / "labels/train/000000000500.txt").read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(yolo_lines), 2)
        for line in yolo_lines:
            self.assertEqual(len(line.split()), 5)
        self.assertFalse((yolo_out / "labels/train/000000000501.txt").exists())

        sidecar_rows = [
            json.loads(line)
            for line in (yolo_out / "soft_scores.jsonl").read_text(encoding="utf-8").splitlines()
        ]
        self.assertEqual(len(sidecar_rows), 2)
        self.assertEqual(sidecar_rows[1]["file"], "000000000500.jpg")
        self.assertEqual(len(sidecar_rows[1]["scores"]), 2)
        self.assertTrue(all(0.50 <= s <= 1.0 for s in sidecar_rows[1]["scores"]))

        # Also verify COCO format export with soft_scores=True
        coco_out = self.root / "pseudo_coco"
        coco_summary = mpd.build_dataset(
            predictions=[fused_jsonl],
            output_dir=coco_out,
            fmt="coco",
            min_conf=0.50,
            soft_scores=True,
            unlabeled_dir=unlab_dir,
            train_annotations=train_ann,
            train_images_dir=train_dir,
            val_annotations=val_ann,
            link_mode="copy",
        )
        self.assertEqual(coco_summary["real_images"], 1)
        self.assertEqual(coco_summary["pseudo_images"], 1)
        self.assertEqual(coco_summary["pseudo_boxes"], 2)
        self.assertEqual(coco_summary["dropped_empty"], 1)
        coco_doc = json.loads((coco_out / "annotations/instances_train.json").read_text(encoding="utf-8"))
        self.assertEqual({im["id"] for im in coco_doc["images"]}, {1, 500})
        pseudo_anns = [a for a in coco_doc["annotations"] if a["is_pseudo"]]
        self.assertEqual(len(pseudo_anns), 2)
        self.assertTrue(all("score" in a and 0.50 <= a["score"] <= 1.0 for a in pseudo_anns))

    def test_subprocess_cli_jsonl_direct_api_zero_score_and_done_only(self) -> None:
        # 1) Direct subprocess invocation of wbf_ensemble.py (__main__ import safety)
        j0 = _write_jsonl(
            self.root / "sub0.jsonl",
            [_pred_rec("/a/000000000001.jpg", [{"class": 0, "x1": 10.0, "y1": 10.0, "x2": 50.0, "y2": 50.0, "score": 0.0}])],
        )
        j1 = _write_jsonl(
            self.root / "sub1.jsonl",
            [_pred_rec("/b/000000000001.jpg", [{"class": 0, "x1": 12.0, "y1": 12.0, "x2": 52.0, "y2": 52.0, "score": 0.0}])],
        )
        sub_out = self.root / "sub_fused.jsonl"
        proc = subprocess.run(
            [
                sys.executable,
                str(DISTILL_DIR / "wbf_ensemble.py"),
                "--inputs", str(j0), str(j1),
                "--weights", "3.0,1.0",
                "--skip-box-thr", "0.0",
                "--output", str(sub_out),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        sub_sum = json.loads(proc.stdout)
        self.assertEqual(sub_sum["format"], "jsonl")
        self.assertEqual(sub_sum["fused_boxes"], 1)
        recs = wbf.load_jsonl_predictions(sub_out)
        self.assertEqual(recs[0]["file"], "000000000001.jpg")
        self.assertEqual(recs[0]["boxes"][0]["score"], 0.0)
        self.assertAlmostEqual(recs[0]["boxes"][0]["x1"], 10.5, places=12)

        # 2) Direct wbf_jsonl.fuse_jsonl_files on done-only JSONL
        done_only = _write_jsonl(self.root / "done_only.jsonl", [{"event": "done", "images": 0}])
        done_out = self.root / "done_fused.jsonl"
        done_sum = wbf_jsonl.fuse_jsonl_files([done_only], done_out)
        self.assertEqual(done_sum["format"], "jsonl")
        self.assertEqual(done_sum["images"], 0)
        self.assertEqual(done_sum["fused_boxes"], 0)
        self.assertEqual(done_out.read_text(encoding="utf-8"), "")

        # 3) Mixed COCO + JSONL fails non-zero in CLI subprocess
        coco_p = _write_json(self.root / "sub_coco.json", [])
        bad_proc = subprocess.run(
            [
                sys.executable,
                str(DISTILL_DIR / "wbf_ensemble.py"),
                "--inputs", str(j0), str(coco_p),
                "--output", str(self.root / "should_fail.jsonl"),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertNotEqual(bad_proc.returncode, 0)
        self.assertIn("Mixed input formats", bad_proc.stderr)


if __name__ == "__main__":
    unittest.main()
