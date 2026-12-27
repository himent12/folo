"""COCO label and prediction checks without Ultralytics, PyTorch or a dataset."""

import importlib.metadata, json, sys, unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

_HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(p) for p in (_HERE, _HERE.parent) if str(p) not in sys.path]

from _common import link_or_copy, load_coco_truths  # noqa: E402
from _test_support import TempDirCase  # noqa: E402
from yolo26_coco import opencv_version, square, write_predictions  # noqa: E402


class CocoTest(TempDirCase):
    prefix = "folo-coco-"

    def test_sparse_classes_and_original_image_coordinates(self):
        image = "000000000007.jpg"
        (self.root / "val2017").mkdir()
        (self.root / "val2017" / image).write_bytes(b"original jpeg")
        annotations = self.root / "instances.json"
        obj = dict(image_id=7, category_id=13, bbox=[20, 20, 80, 10], iscrowd=0)
        annotations.write_text(json.dumps({
            "images": [dict(id=7, width=200, height=100)],
            "categories": [dict(id=13, name="stop sign"), dict(id=1, name="person")],
            "annotations": [obj, dict(obj, iscrowd=1), dict(obj, bbox=[0, 0, 0, 1])],
        }), encoding="utf-8")
        folder = self.root / "検証"
        config, ids, names = square(self.root, annotations, folder)
        self.assertEqual((ids, names, json.loads(config.read_bytes())["path"]), ([1, 13], ["person", "stop sign"], str(folder)))
        self.assertEqual((folder / "images/val" / image).read_bytes(), b"original jpeg")
        self.assertEqual((folder / "labels/val/000000000007.txt").read_text(encoding="utf-8"), "1 0.3 0.25 0.4 0.1")

        box = dict(image_id=7, bbox=[20.12345678, 20, 80, 10], score=0.987654321)
        path = self.root / "predictions.json"
        write_predictions([dict(box, category_id=i) for i in (2, 1)], ids, path)
        self.assertEqual(json.loads(path.read_bytes()), [dict(box, category_id=i) for i in (13, 1)])

    def test_string_category_ids_keep_their_original_sort_order(self):
        image = "000000000007.jpg"
        (self.root / "val2017").mkdir()
        (self.root / "val2017" / image).touch()
        annotations = self.root / "instances.json"
        annotations.write_text(json.dumps({
            "images": [dict(id=7, file_name=image, width=20, height=10)],
            "categories": [dict(id="2", name="dog"), dict(id="10", name="cat")],
            "annotations": [dict(image_id=7, category_id="2", bbox=[1, 1, 2, 2], iscrowd=0)],
        }), encoding="utf-8")
        self.assertEqual(load_coco_truths(annotations)[2][7], [(1, 1, 3, 3, 1)])
        _, ids, names = square(self.root, annotations, self.root / "square")
        self.assertEqual((ids, names), (["10", "2"], ["cat", "dog"]))

    def test_missing_proxy_image_keeps_copy_error(self):
        source = self.root / "missing.jpg"
        with self.assertRaises(FileNotFoundError) as ctx:
            link_or_copy(source, self.root / "images" / "val.jpg")
        self.assertEqual(Path(ctx.exception.filename), source)

    def test_empty_predictions_are_valid_json(self):
        path = self.root / "empty.json"
        write_predictions([], [1, 13], path)
        self.assertEqual(json.loads(path.read_bytes()), [])

    def test_reject_out_of_range_class_instead_of_using_negative_index(self):
        for category in (0, 3):
            with self.subTest(category=category), self.assertRaisesRegex(ValueError, "COCO class index"):
                write_predictions([dict(category_id=category)], [1, 13], self.root / f"{category}.json")

    def test_headless_opencv_can_report_its_runtime_version(self):
        with patch("importlib.metadata.version", side_effect=importlib.metadata.PackageNotFoundError):
            self.assertEqual(opencv_version(SimpleNamespace(__version__="5.1.0")), "5.1.0")


if __name__ == "__main__":
    unittest.main()
