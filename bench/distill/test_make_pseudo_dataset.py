"""Unit tests for pseudo-label dataset export (`make_pseudo_dataset.py`, `pseudo_label.py`)
and fusion refitters (`train_rank.py`, `train_edges.py`).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

DISTILL_DIR = Path(__file__).resolve().parent
FUSION_DIR = DISTILL_DIR.parent / "fusion"
for p in (DISTILL_DIR, FUSION_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import make_pseudo_dataset as mpd  # noqa: E402
import pseudo_label as pl  # noqa: E402
import train_edges  # noqa: E402
import train_rank  # noqa: E402


def _write_json(path: Path, obj: object) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj), encoding="utf-8")
    return path


def _write_dummy_jpg(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"\xff\xd8\xff\xd9")
    return path


class TestMakePseudoDataset(unittest.TestCase):
    def setUp(self) -> None:
        tmp_base = os.environ.get("FOLO_TEST_TMP") or None
        if tmp_base:
            Path(tmp_base).mkdir(parents=True, exist_ok=True)
        self._tmp = tempfile.TemporaryDirectory(dir=tmp_base, prefix="folo-pseudo-")
        self.root = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _make_coco_train_and_val(self) -> tuple[Path, Path, Path]:
        cats = [
            {"id": 1, "name": "person", "supercategory": "person"},
            {"id": 3, "name": "car", "supercategory": "vehicle"},
        ]
        train_imgs = self.root / "train2017"
        _write_dummy_jpg(train_imgs / "000000000001.jpg")
        train_ann = _write_json(
            self.root / "instances_train2017.json",
            {
                "categories": cats,
                "images": [{"id": 1, "file_name": "000000000001.jpg", "width": 200, "height": 100}],
                "annotations": [
                    {
                        "id": 10,
                        "image_id": 1,
                        "category_id": 1,
                        "bbox": [20.0, 10.0, 40.0, 50.0],
                        "area": 2000.0,
                        "iscrowd": 0,
                    }
                ],
            },
        )
        val_ann = _write_json(
            self.root / "instances_val2017.json",
            {
                "categories": cats,
                "images": [{"id": 999, "file_name": "000000000999.jpg", "width": 200, "height": 100}],
                "annotations": [],
            },
        )
        return train_ann, train_imgs, val_ann

    def test_jsonl_to_yolo_keeps_5col_txt_and_writes_soft_score_sidecar(self) -> None:
        train_ann, train_imgs, val_ann = self._make_coco_train_and_val()
        unlab_dir = self.root / "unlabeled2017"
        im100 = _write_dummy_jpg(unlab_dir / "000000000100.jpg")
        im101 = _write_dummy_jpg(unlab_dir / "000000000101.jpg")

        pred_jsonl = self.root / "preds.jsonl"
        lines = [
            json.dumps(
                {
                    "event": "prediction",
                    "file": str(im100),
                    "image": {"width": 100, "height": 200},
                    "boxes": [
                        {"class": 0, "name": "person", "x1": 10, "y1": 20, "x2": 50, "y2": 100, "score": 0.90},
                        {"class": 0, "name": "person", "x1": 20, "y1": 30, "x2": 60, "y2": 110, "score": 0.70},
                        {"class": 0, "name": "person", "x1": 5, "y1": 5, "x2": 15, "y2": 25, "score": 0.55},
                        {"class": 1, "name": "car", "x1": 0, "y1": 0, "x2": 40, "y2": 40, "score": 0.48},
                        # Below min_conf (0.45):
                        {"class": 1, "name": "car", "x1": 0, "y1": 0, "x2": 40, "y2": 40, "score": 0.30},
                        # Tiny degenerate box (< 2px):
                        {"class": 1, "name": "car", "x1": 10, "y1": 10, "x2": 11, "y2": 11, "score": 0.99},
                        # Non-finite and out-of-range scores/coords must be dropped safely:
                        {"class": 0, "name": "person", "x1": 10, "y1": 20, "x2": 50, "y2": 100, "score": float("nan")},
                        {"class": 0, "name": "person", "x1": float("inf"), "y1": 20, "x2": 50, "y2": 100, "score": 0.95},
                        {"class": 0, "name": "person", "x1": 10, "y1": 20, "x2": 50, "y2": 100, "score": 1.5},
                    ],
                }
            ),
            json.dumps(
                {
                    "event": "prediction",
                    "file": str(im101),
                    "image": {"width": 100, "height": 200},
                    "boxes": [{"class": 0, "name": "person", "x1": 10, "y1": 20, "x2": 50, "y2": 100, "score": 0.20}],
                }
            ),
            json.dumps({"event": "done", "images": 2}),
        ]
        pred_jsonl.write_text("\n".join(lines) + "\n", encoding="utf-8")

        out_dir = self.root / "yolo_out"
        summary = mpd.build_dataset(
            predictions=[pred_jsonl],
            output_dir=out_dir,
            fmt="yolo",
            min_conf=0.45,
            class_topk=2,
            soft_scores=True,
            unlabeled_dir=unlab_dir,
            train_annotations=train_ann,
            train_images_dir=train_imgs,
            val_annotations=val_ann,
            link_mode="copy",
        )
        self.assertEqual(summary["real_images"], 1)
        self.assertEqual(summary["real_boxes"], 1)
        self.assertEqual(summary["pseudo_images"], 1)
        self.assertEqual(summary["pseudo_boxes"], 3)  # 2 top-k persons + 1 car
        self.assertEqual(summary["dropped_empty"], 1)
        self.assertEqual(summary["val_overlap_found"], 0)
        self.assertIsNotNone(summary["soft_scores_sidecar"])

        # YOLO .txt MUST stay strictly 5 columns for `folo-data` compatibility.
        lbl_lines = (out_dir / "labels/train/000000000100.txt").read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(lbl_lines), 3)
        parts0 = lbl_lines[0].split()
        self.assertEqual(len(parts0), 5)
        self.assertEqual(parts0[0], "0")
        self.assertAlmostEqual(float(parts0[1]), 0.30, places=5)
        self.assertAlmostEqual(float(parts0[2]), 0.30, places=5)
        self.assertAlmostEqual(float(parts0[3]), 0.40, places=5)
        self.assertAlmostEqual(float(parts0[4]), 0.40, places=5)

        # Soft scores are written to soft_scores.jsonl sidecar matching label line order.
        sidecar_rows = [
            json.loads(line)
            for line in (out_dir / "soft_scores.jsonl").read_text(encoding="utf-8").splitlines()
        ]
        self.assertEqual(len(sidecar_rows), 2)
        self.assertEqual(sidecar_rows[1]["file"], "000000000100.jpg")
        self.assertEqual(sidecar_rows[1]["scores"], [0.9, 0.7, 0.48])

        # Reusing non-empty output_dir fails closed unless overwrite=True.
        with self.assertRaisesRegex(ValueError, "not empty"):
            mpd.build_dataset(
                predictions=[pred_jsonl],
                output_dir=out_dir,
                fmt="yolo",
                min_conf=0.45,
                unlabeled_dir=unlab_dir,
                val_annotations=val_ann,
                link_mode="copy",
            )
        summary_ow = mpd.build_dataset(
            predictions=[pred_jsonl],
            output_dir=out_dir,
            fmt="yolo",
            min_conf=0.45,
            unlabeled_dir=unlab_dir,
            val_annotations=val_ann,
            overwrite=True,
            link_mode="copy",
        )
        self.assertEqual(summary_ow["real_images"], 0)
        self.assertFalse((out_dir / "images/train/000000000001.jpg").exists())

    def test_val2017_leakage_guard_fail_closed_empty_guard_and_dict_forbidden_ids(self) -> None:
        train_ann, train_imgs, val_ann = self._make_coco_train_and_val()
        unlab_dir = self.root / "unlabeled2017"
        im_leak = _write_dummy_jpg(unlab_dir / "000000000999.jpg")
        im_clean = _write_dummy_jpg(unlab_dir / "000000000200.jpg")
        pred_jsonl = self.root / "leak.jsonl"
        pred_jsonl.write_text(
            "\n".join(
                [
                    json.dumps(
                        {
                            "event": "prediction",
                            "file": str(im_leak),
                            "image": {"width": 100, "height": 100},
                            "boxes": [{"class": 0, "x1": 10, "y1": 10, "x2": 50, "y2": 50, "score": 0.9}],
                        }
                    ),
                    json.dumps(
                        {
                            "event": "prediction",
                            "file": str(im_clean),
                            "image": {"width": 100, "height": 100},
                            "boxes": [{"class": 0, "x1": 10, "y1": 10, "x2": 50, "y2": 50, "score": 0.8}],
                        }
                    ),
                ]
            )
            + "\n",
            encoding="utf-8",
        )

        # Missing validation guard fails closed unless allow_no_val_guard=True.
        with self.assertRaisesRegex(ValueError, "Validation leakage guard is empty"):
            mpd.build_dataset(predictions=[pred_jsonl], output_dir=self.root / "no_guard", link_mode="none")

        # Non-existent val_images_dir fails closed.
        with self.assertRaises(FileNotFoundError):
            mpd.build_dataset(
                predictions=[pred_jsonl],
                output_dir=self.root / "bad_val_dir",
                val_images_dir=self.root / "does_not_exist",
                link_mode="none",
            )

        # Dict entry with file_name extracts numeric stem ID into forbidden_ids.
        forb = _write_json(self.root / "forb.json", [{"file_name": "000000000999.jpg"}])
        f_ids, f_stems = mpd.load_forbidden_set(forbidden_ids_path=forb)
        self.assertIn(999, f_ids)
        self.assertIn("000000000999", f_stems)

        # Fail closed on val overlap by default:
        with self.assertRaisesRegex(ValueError, "val2017 leakage detected"):
            mpd.build_dataset(
                predictions=[pred_jsonl],
                output_dir=self.root / "should_fail",
                val_annotations=val_ann,
                train_annotations=train_ann,
                train_images_dir=train_imgs,
            )

        # Path containing val2017 component is also caught by leakage guard:
        val_path_img = _write_dummy_jpg(self.root / "val2017" / "000000000777.jpg")
        val_path_jsonl = self.root / "val_path.jsonl"
        val_path_jsonl.write_text(
            json.dumps(
                {
                    "event": "prediction",
                    "file": str(val_path_img),
                    "image": {"width": 100, "height": 100},
                    "boxes": [{"class": 0, "x1": 10, "y1": 10, "x2": 50, "y2": 50, "score": 0.9}],
                }
            )
            + "\n",
            encoding="utf-8",
        )
        with self.assertRaisesRegex(ValueError, "val2017 leakage detected"):
            mpd.build_dataset(
                predictions=[val_path_jsonl],
                output_dir=self.root / "val_path_fail",
                val_annotations=val_ann,
                link_mode="none",
            )

        # Opt-in --exclude-val strips overlapping val image cleanly:
        out_dir = self.root / "coco_clean"
        summary = mpd.build_dataset(
            predictions=[pred_jsonl],
            output_dir=out_dir,
            fmt="coco",
            val_annotations=val_ann,
            train_annotations=train_ann,
            train_images_dir=train_imgs,
            exclude_val=True,
            link_mode="none",
        )
        self.assertEqual(summary["val_overlap_found"], 1)
        self.assertEqual(summary["pseudo_images"], 1)
        coco = json.loads((out_dir / "annotations/instances_train.json").read_text(encoding="utf-8"))
        self.assertEqual({im["id"] for im in coco["images"]}, {1, 200})

    def test_coco_multi_shards_categories_required_collisions_and_missing_images(self) -> None:
        train_ann, train_imgs, val_ann = self._make_coco_train_and_val()
        unlab_info = _write_json(
            self.root / "image_info_unlabeled2017.json",
            {
                "images": [
                    {"id": 500, "file_name": "000000000500.jpg", "width": 320, "height": 240},
                    {"id": 501, "file_name": "000000000501.jpg", "width": 320, "height": 240},
                ]
            },
        )
        shard1 = _write_json(
            self.root / "shard1.json",
            [{"image_id": 500, "category_id": 1, "bbox": [10, 20, 60, 80], "score": 0.75}],
        )
        shard2 = _write_json(
            self.root / "shard2.json",
            [{"image_id": 501, "category_id": 3, "bbox": [100, 40, 50, 50], "score": 0.65}],
        )

        # COCO input without --train-annotations or --categories MUST fail closed.
        with self.assertRaisesRegex(ValueError, "requires --train-annotations or --categories"):
            mpd.build_dataset(
                predictions=[shard1],
                output_dir=self.root / "no_cats",
                unlabeled_info=unlab_info,
                val_annotations=val_ann,
                link_mode="none",
            )

        # Multi-shard COCO predictions merge across shards without overwriting shard 1.
        out_dir = self.root / "coco_merged"
        summary = mpd.build_dataset(
            predictions=[shard1, shard2],
            output_dir=out_dir,
            fmt="coco",
            min_conf=0.50,
            unlabeled_info=unlab_info,
            train_annotations=train_ann,
            train_images_dir=train_imgs,
            val_annotations=val_ann,
            link_mode="none",
        )
        self.assertEqual(summary["pseudo_images"], 2)
        self.assertEqual(summary["pseudo_boxes"], 2)

        # Missing source image with link_mode != "none" fails closed with FileNotFoundError.
        with self.assertRaises(FileNotFoundError):
            mpd.build_dataset(
                predictions=[shard1],
                output_dir=self.root / "missing_img",
                fmt="yolo",
                min_conf=0.50,
                unlabeled_info=unlab_info,
                unlabeled_dir=self.root / "unlabeled2017",
                train_annotations=train_ann,
                train_images_dir=train_imgs,
                val_annotations=val_ann,
                link_mode="copy",
            )

        # JSONL basename collision across subdirectories is rejected.
        dup_jsonl = self.root / "dup.jsonl"
        dup_jsonl.write_text(
            "\n".join(
                [
                    json.dumps(
                        {
                            "event": "prediction",
                            "file": str(self.root / "a/000000000300.jpg"),
                            "image": {"width": 100, "height": 100},
                            "boxes": [{"class": 0, "x1": 10, "y1": 10, "x2": 40, "y2": 40, "score": 0.9}],
                        }
                    ),
                    json.dumps(
                        {
                            "event": "prediction",
                            "file": str(self.root / "b/000000000300.jpg"),
                            "image": {"width": 100, "height": 100},
                            "boxes": [{"class": 0, "x1": 10, "y1": 10, "x2": 40, "y2": 40, "score": 0.9}],
                        }
                    ),
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        with self.assertRaisesRegex(ValueError, "Duplicate prediction basename"):
            mpd.build_dataset(
                predictions=[dup_jsonl],
                output_dir=self.root / "dup_out",
                val_annotations=val_ann,
                link_mode="none",
            )

        # Invalid min_box_px (<= 0 or NaN) is rejected.
        for bad_px in (0.0, -1.0, float("nan")):
            with self.assertRaises(ValueError):
                mpd.build_dataset(
                    predictions=[shard1],
                    output_dir=self.root / "bad_px",
                    min_box_px=bad_px,
                    unlabeled_info=unlab_info,
                    train_annotations=train_ann,
                    val_annotations=val_ann,
                    link_mode="none",
                )

    def test_pseudo_label_builds_high_ap_command(self) -> None:
        args = pl.parse_args(
            [
                "--model",
                "folo2-l.folo",
                "--source",
                "unlabeled2017",
                "--out-jsonl",
                "preds.jsonl",
                "--batch",
                "16",
                "--pyramid-sizes",
                "576,640,832,1152",
                "--refine-pyramid",
                "--tta-hflip",
                "--iou-alpha",
                "0.0",
                "--iou-rank-blend",
                "0.25",
                "--half",
            ]
        )
        cmd = pl.build_predict_command(args)
        for token in (
            "--batch",
            "16",
            "--pyramid-sizes",
            "--refine-pyramid",
            "--tta-hflip",
            "--iou-alpha",
            "0.0",
            "--iou-rank-blend",
            "0.25",
            "--half",
        ):
            self.assertIn(token, cmd)
        args_no_flip = pl.parse_args(["--model", "m.folo", "--source", "s", "--out-jsonl", "o.jsonl"])
        self.assertNotIn("--tta-hflip", pl.build_predict_command(args_no_flip))


class TestFusionRefitters(unittest.TestCase):
    def test_train_rank_25_constants_27_rank_table_and_json(self) -> None:
        rng = np.random.default_rng(7)
        # 25-feature mode preserves legacy weights.rs format.
        c25, g25 = train_rank.feature_stats(False)
        rows25 = np.zeros((64, 28), dtype="<f4")
        rows25[:, :3] = rng.uniform(0.0, 1.0, size=(64, 3)).astype("<f4")
        rows25[:, 3:] = rng.normal(0.0, 0.5, size=(64, 25)).astype("<f4")
        a25, b25 = train_rank.train(rows25, steps=4, batch=16, seed=11, center=c25, gain=g25)
        code25 = train_rank.compress(a25, b25, center=c25, gain=g25)
        self.assertIn("const INPUT: [[f32; 12]; 25]", code25)
        self.assertIn("const CENTER: [f32; 25]", code25)

        # 27-feature --with-iou emits a valid `RankTable<27>` module (or JSON).
        c27, g27 = train_rank.feature_stats(True)
        rows27 = np.zeros((64, 30), dtype="<f4")
        rows27[:, :3] = rng.uniform(0.0, 1.0, size=(64, 3)).astype("<f4")
        rows27[:, 3:] = rng.normal(0.0, 0.5, size=(64, 27)).astype("<f4")
        a27, b27 = train_rank.train(rows27, steps=4, batch=16, seed=11, center=c27, gain=g27)
        code27 = train_rank.compress(a27, b27, center=c27, gain=g27, as_table=True)
        self.assertIn("pub(super) const TABLE: super::RankTable<27>", code27)
        doc27 = json.loads(train_rank.compress_json(a27, b27, center=c27, gain=g27))
        self.assertEqual(doc27["num_features"], 27)
        self.assertEqual(len(doc27["input"]), 27)

    def test_train_edges_box_size_guard_and_arg_validation(self) -> None:
        d = np.zeros((12, 8 + train_edges.width), dtype="<f4")
        dims = [(64.0, 64.0), (400.0, 400.0), (200.0, 500.0)]
        for idx, (bw, bh) in enumerate(dims):
            for side in range(4):
                row = idx * 4 + side
                d[row, 4] = float(side)
                d[row, 5] = 0.7
                w, span = (bw, bh) if side % 2 == 0 else (bh, bw)
                d[row, 8 + 4] = np.log(w)
                d[row, 8 + 5] = np.log(span)

        self.assertEqual(train_edges.filter_boxes(d, max_area_frac=0.30, imgsz=640.0).shape[0], 8)
        self.assertEqual(
            train_edges.filter_boxes(d, max_area_frac=0.30, max_box_side=300.0, imgsz=640.0).shape[0], 4
        )
        with self.assertRaises(ValueError):
            train_edges.filter_boxes(d, max_area_frac=0.001, imgsz=640.0)
        with self.assertRaises(ValueError):
            train_edges.fit(Path("unused"), Path("unused"), 10, 0, 6, 48, 24, 0.0025)
        with self.assertRaises(ValueError):
            train_edges.fit(Path("unused"), Path("unused"), 0, 0, 16, 48, 24, 0.0025)
        with self.assertRaises(ValueError):
            train_edges.fit(Path("unused"), Path("unused"), 10, 0, 16, 48, 24, 0.0025, stop_step=0)


if __name__ == "__main__":
    unittest.main()
