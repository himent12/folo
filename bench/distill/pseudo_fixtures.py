"""Small COCO splits and prediction streams for the pseudo-label and WBF tests."""

from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import sys
import unittest

BENCH = str(Path(__file__).resolve().parents[1])
if BENCH not in sys.path:
    sys.path.insert(0, BENCH)

from _common import write_json  # noqa: E402
from _test_support import make_temp_dir  # noqa: E402
import make_pseudo_dataset as mpd  # noqa: E402
import wbf_ensemble as wbf  # noqa: E402


def _write_json(path: Path, obj: object) -> Path:
    write_json(path, obj)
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


def unlabeled_info(root: Path) -> Path:
    """Describe the two unlabeled images used in the COCO shard and fusion tests."""
    return _write_json(
        root / "image_info_unlabeled2017.json",
        {
            "images": [
                {"id": 500, "file_name": "000000000500.jpg", "width": 320, "height": 240},
                {"id": 501, "file_name": "000000000501.jpg", "width": 320, "height": 240},
            ]
        },
    )


def teacher_detections():
    """Three teachers agree on a person, two on a car. Each image also has one lone detection."""
    return {
        "folo2_x": [
            {"image_id": 500, "category_id": 1, "bbox": [40.0, 20.0, 80.0, 120.0], "score": 0.92},
            {"image_id": 500, "category_id": 3, "bbox": [180.0, 100.0, 90.0, 60.0], "score": 0.85},
            {"image_id": 501, "category_id": 1, "bbox": [10.0, 10.0, 50.0, 50.0], "score": 0.88},
        ],
        "folo2_l": [
            {"image_id": 500, "category_id": 1, "bbox": [44.0, 22.0, 80.0, 120.0], "score": 0.88},
            {"image_id": 500, "category_id": 3, "bbox": [184.0, 98.0, 90.0, 60.0], "score": 0.78},
        ],
        "folo2_s": [
            {"image_id": 500, "category_id": 1, "bbox": [42.0, 24.0, 80.0, 120.0], "score": 0.80},
            {"image_id": 500, "category_id": 1, "bbox": [250.0, 10.0, 40.0, 40.0], "score": 0.70},
        ],
    }


class DatasetCase(unittest.TestCase):
    """Provide an isolated scratch folder and a two-class COCO training split."""

    prefix = "folo-pseudo-"

    def setUp(self) -> None:
        tmp = make_temp_dir(self.prefix)
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def _make_coco_train_and_val(
        self, *, width=200, height=100, ann_id=10, bbox=(20.0, 10.0, 40.0, 50.0),
    ) -> tuple[Path, Path, Path]:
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
                "images": [{"id": 1, "file_name": "000000000001.jpg", "width": width, "height": height}],
                "annotations": [
                    {
                        "id": ann_id,
                        "image_id": 1,
                        "category_id": 1,
                        "bbox": list(bbox),
                        "area": bbox[2] * bbox[3],
                        "iscrowd": 0,
                    }
                ],
            },
        )
        val_ann = _write_json(
            self.root / "instances_val2017.json",
            {
                "categories": cats,
                "images": [{"id": 999, "file_name": "000000000999.jpg", "width": width, "height": height}],
                "annotations": [],
            },
        )
        return train_ann, train_imgs, val_ann


class WbfCase(DatasetCase):
    """Exercise the same leakage guard and CLI round trip for both prediction formats."""

    def _check_leakage(self, inputs, output, **references):
        for name, path in references.items():
            with self.subTest(reference=name):
                with self.assertRaisesRegex(ValueError, "val2017 leakage detected"):
                    wbf.fuse_files(inputs, output, **{name: path})
                self.assertFalse(output.exists())
        with self.assertRaisesRegex(ValueError, "--exclude-val requires"):
            wbf.fuse_files(inputs, output, exclude_val=True)

    def _check_round_trip(self, inputs, output):
        train_ann, train_dir, val_ann = self._make_coco_train_and_val(
            width=320, height=240, ann_id=1, bbox=(20.0, 20.0, 60.0, 80.0),
        )
        unlab_dir = self.root / "unlabeled2017"
        _write_dummy_jpg(unlab_dir / "000000000500.jpg")
        _write_dummy_jpg(unlab_dir / "000000000501.jpg")
        jsonl = output.suffix == ".jsonl"
        info = None if jsonl else unlabeled_info(self.root)

        stdout_buf = io.StringIO()
        with contextlib.redirect_stdout(stdout_buf):
            rc = wbf.main(
                [
                    "--inputs", *map(str, inputs),
                    "--weights", "1.5,1.2,1.0",
                    "--iou-thr", "0.55",
                    "--skip-box-thr", "0.05",
                    "--conf-type", "avg",
                    "--min-models", "2",
                    "--val-annotations", str(val_ann),
                    "--output", str(output),
                ]
            )
        self.assertEqual(rc, 0)
        summary = json.loads(stdout_buf.getvalue())
        self.assertEqual(summary["fused_boxes"], 2)
        self.assertEqual(summary["dropped_min_models"], 2)
        self.assertEqual(summary["val_overlap_images"], 0)
        self.assertEqual(list(output.parent.iterdir()), [output])

        for fmt in ("coco", "yolo"):
            out = self.root / f"pseudo_{fmt}"
            result = mpd.build_dataset(
                predictions=[output],
                output_dir=out,
                fmt=fmt,
                min_conf=0.50,
                soft_scores=True,
                unlabeled_info=info,
                unlabeled_dir=unlab_dir,
                train_annotations=train_ann,
                train_images_dir=train_dir,
                val_annotations=val_ann,
                link_mode="copy",
            )
            self.assertEqual(result["real_images"], 1)
            self.assertEqual(result["pseudo_images"], 1)
            self.assertEqual(result["pseudo_boxes"], 2)
            self.assertEqual(result["val_overlap_found"], 0)
            if jsonl:
                self.assertEqual(result["dropped_empty"], 1)

        coco_out = self.root / "pseudo_coco"
        coco_doc = json.loads((coco_out / "annotations/instances_train.json").read_text(encoding="utf-8"))
        self.assertEqual({im["id"] for im in coco_doc["images"]}, {1, 500})
        self.assertNotIn(999, {im["id"] for im in coco_doc["images"]})
        self.assertEqual(len(coco_doc["annotations"]), 3)  # 1 real + 2 pseudo

        yolo_out = self.root / "pseudo_yolo"
        self.assertTrue((yolo_out / "data.yaml").is_file())
        yolo_lines = (yolo_out / "labels/train/000000000500.txt").read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(yolo_lines), 2)
        for line in yolo_lines:
            self.assertEqual(len(line.split()), 5)
        self.assertFalse((yolo_out / "labels/train/000000000501.txt").exists())
        return summary, coco_doc, yolo_out
