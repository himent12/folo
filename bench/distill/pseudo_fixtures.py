"""Small COCO splits, box builders, and prediction streams for pseudo-label and WBF tests."""

from __future__ import annotations

import contextlib, io, json, sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(p) for p in (_HERE, _HERE.parent) if str(p) not in sys.path]

from _common import write_json  # noqa: E402
from _test_support import TempDirCase  # noqa: E402
import make_pseudo_dataset as mpd  # noqa: E402
import wbf_ensemble as wbf  # noqa: E402


def _write_json(path: Path, obj: object) -> Path:
    write_json(path, obj); return path


def _write_jsonl(path: Path, records: list[dict[str, object]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(r) for r in records) + ("\n" if records else ""), encoding="utf-8")
    return path


def _write_dummy_jpg(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True); path.write_bytes(b"\xff\xd8\xff\xd9"); return path


def _with_jpeg_exif(raw_bytes: bytes, orientation: int | None) -> bytes:
    """Return JPEG bytes with APP1 EXIF stripped (None) or replaced by the given orientation tag without re-encoding."""
    if raw_bytes[:2] != b"\xff\xd8":
        raise ValueError("expected JPEG bytes starting with SOI")
    out = bytearray(raw_bytes[:2])
    if orientation is not None:
        from PIL import Image
        exif = Image.Exif()
        exif[274] = orientation
        payload = exif.tobytes()
        out.extend(b"\xff\xe1" + (len(payload) + 2).to_bytes(2, "big") + payload)
    i = 2
    while i + 4 <= len(raw_bytes) and raw_bytes[i] == 0xFF and raw_bytes[i + 1] != 0xDA:
        marker = raw_bytes[i + 1]
        length = int.from_bytes(raw_bytes[i + 2 : i + 4], "big")
        if marker != 0xE1:
            out.extend(raw_bytes[i : i + 2 + length])
        i += 2 + length
    out.extend(raw_bytes[i:])
    return bytes(out)


def _pred_rec(file_path: str, boxes: list[dict[str, object]], *, width: int = 640, height: int = 480) -> dict[str, object]:
    return {"event": "prediction", "file": file_path, "image": {"width": width, "height": height}, "boxes": boxes}


def coco_det(image_id: int, category_id: int, bbox: list[float], score: float) -> dict[str, object]:
    return {"image_id": image_id, "category_id": category_id, "bbox": list(bbox), "score": score}


def jbox(cls_id: int, x1: float, y1: float, x2: float, y2: float, score: float, name: str | None = None) -> dict[str, object]:
    return {"class": cls_id, "x1": x1, "y1": y1, "x2": x2, "y2": y2, "score": score, **({"name": name} if name is not None else {})}


def unlabeled_info(root: Path) -> Path:
    return _write_json(root / "image_info_unlabeled2017.json", {"images": [
        {"id": 500, "file_name": "000000000500.jpg", "width": 320, "height": 240},
        {"id": 501, "file_name": "000000000501.jpg", "width": 320, "height": 240},
    ]})


def teacher_detections() -> dict[str, list[dict[str, object]]]:
    return {
        "folo2_x": [coco_det(500, 1, [40.0, 20.0, 80.0, 120.0], 0.92), coco_det(500, 3, [180.0, 100.0, 90.0, 60.0], 0.85), coco_det(501, 1, [10.0, 10.0, 50.0, 50.0], 0.88)],
        "folo2_l": [coco_det(500, 1, [44.0, 22.0, 80.0, 120.0], 0.88), coco_det(500, 3, [184.0, 98.0, 90.0, 60.0], 0.78)],
        "folo2_s": [coco_det(500, 1, [42.0, 24.0, 80.0, 120.0], 0.80), coco_det(500, 1, [250.0, 10.0, 40.0, 40.0], 0.70)],
    }


class TeacherCase(TempDirCase):
    """Synthetic source and miniature inventories, without network or model dependencies."""

    def setUp(self):
        super().setUp()
        from unittest.mock import patch
        import teacher_data
        self.assertEqual((teacher_data.VAL_COUNT, teacher_data.DEV_COUNT), (5000, 1024))
        sizes = patch.multiple(teacher_data, VAL_COUNT=3, DEV_COUNT=2)
        sizes.start()
        self.addCleanup(sizes.stop)
        self.val, self.dev = self.root / "val.json", self.root / "dev.json"
        for path, start, count in [(self.val, 10000, 3), (self.dev, 20000, 2)]:
            _write_json(path, {"images": [{"id": i, "file_name": f"hold{i}.jpg"}
                                          for i in range(start, start + count)]})
        self.im = dict(id=42, file_name="patch1/obj42.jpg", width=100, height=60)
        self.source = _write_dummy_jpg(self.root / self.im["file_name"])
        self.ann = _write_json(self.root / "source.json", {
            "images": [self.im], "categories": [{"id": 38, "name": "Moniter/TV"}],
            "annotations": [{"image_id": 42, "category_id": 38, "bbox": [1, 2, 20, 15]}]})
        self.out = self.root / "out.json"
        self.argv = ["--val-ann", str(self.val), "--dev-ann", str(self.dev), "--output", str(self.out),
                     "--annotations", str(self.ann), "--images-root", str(self.root)]

    def invoke(self, module, *extra):
        with contextlib.redirect_stdout(io.StringIO()) as output:
            module.main([*self.argv, *map(str, extra)])
        self.summary = json.loads(output.getvalue())
        return json.loads(self.out.read_text(encoding="utf-8"))


class DatasetCase(TempDirCase):
    prefix = "folo-pseudo-"

    def _write_files(self, pairs) -> None:
        for p, data in pairs: _write_dummy_jpg(p).write_bytes(data)

    def _assert_fail(self, fn, pat: str, exc=ValueError) -> None:
        with self.assertRaisesRegex(exc, pat): fn()

    def _make_coco_train_and_val(self, *, width=200, height=100, ann_id=10, bbox=(20.0, 10.0, 40.0, 50.0)) -> tuple[Path, Path, Path]:
        cats = [{"id": 1, "name": "person", "supercategory": "person"}, {"id": 3, "name": "car", "supercategory": "vehicle"}]
        train_imgs = self.root / "train2017"
        _write_dummy_jpg(train_imgs / "000000000001.jpg")
        train_ann = _write_json(self.root / "instances_train2017.json", {
            "categories": cats, "images": [{"id": 1, "file_name": "000000000001.jpg", "width": width, "height": height}],
            "annotations": [{"id": ann_id, "image_id": 1, "category_id": 1, "bbox": list(bbox), "area": bbox[2] * bbox[3], "iscrowd": 0}],
        })
        val_ann = _write_json(self.root / "instances_val2017.json", {
            "categories": cats, "images": [{"id": 999, "file_name": "000000000999.jpg", "width": width, "height": height}], "annotations": [],
        })
        return train_ann, train_imgs, val_ann


class WbfCase(DatasetCase):
    def _assert_box_close(self, got: list[float], exp: list[float], places: int = 12) -> None:
        for g, e in zip(got, exp): self.assertAlmostEqual(g, e, places=places)

    def _check_leakage(self, inputs, output, **references):
        for name, path in references.items():
            with self.subTest(reference=name):
                with self.assertRaisesRegex(ValueError, "val2017 leakage detected"): wbf.fuse_files(inputs, output, **{name: path})
                self.assertFalse(output.exists())
        with self.assertRaisesRegex(ValueError, "--exclude-val requires"): wbf.fuse_files(inputs, output, exclude_val=True)

    def _check_round_trip(self, inputs, output):
        train_ann, train_dir, val_ann = self._make_coco_train_and_val(width=320, height=240, ann_id=1, bbox=(20.0, 20.0, 60.0, 80.0))
        unlab_dir = self.root / "unlabeled2017"
        for name in ("000000000500.jpg", "000000000501.jpg"): _write_dummy_jpg(unlab_dir / name)
        jsonl, info = output.suffix == ".jsonl", None if output.suffix == ".jsonl" else unlabeled_info(self.root)
        stdout_buf = io.StringIO()
        with contextlib.redirect_stdout(stdout_buf):
            rc = wbf.main(["--inputs", *map(str, inputs), "--weights", "1.5,1.2,1.0", "--iou-thr", "0.55",
                           "--skip-box-thr", "0.05", "--conf-type", "avg", "--min-models", "2",
                           "--val-annotations", str(val_ann), "--output", str(output)])
        self.assertEqual(rc, 0)
        summary = json.loads(stdout_buf.getvalue())
        self.assertEqual((summary["fused_boxes"], summary["dropped_min_models"], summary["val_overlap_images"], list(output.parent.iterdir())), (2, 2, 0, [output]))

        for fmt in ("coco", "yolo"):
            res = mpd.build_dataset(predictions=[output], output_dir=self.root / f"pseudo_{fmt}", fmt=fmt, min_conf=0.50,
                                    soft_scores=True, unlabeled_info=info, unlabeled_dir=unlab_dir, train_annotations=train_ann,
                                    train_images_dir=train_dir, val_annotations=val_ann, link_mode="copy")
            self.assertEqual((res["real_images"], res["pseudo_images"], res["pseudo_boxes"], res["val_overlap_found"]), (1, 1, 2, 0))
            if jsonl: self.assertEqual(res["dropped_empty"], 1)

        coco_doc = json.loads((self.root / "pseudo_coco/annotations/instances_train.json").read_text("utf-8"))
        self.assertEqual(({im["id"] for im in coco_doc["images"]}, len(coco_doc["annotations"])), ({1, 500}, 3))
        yolo_out = self.root / "pseudo_yolo"
        yolo_lines = (yolo_out / "labels/train/000000000500.txt").read_text("utf-8").splitlines()
        self.assertTrue((yolo_out / "data.yaml").is_file() and len(yolo_lines) == 2 and all(len(ln.split()) == 5 for ln in yolo_lines))
        self.assertFalse((yolo_out / "labels/train/000000000501.txt").exists())
        return summary, coco_doc, yolo_out
