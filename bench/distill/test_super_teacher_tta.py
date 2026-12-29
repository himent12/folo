"""Synthetic, offline teacher tests. No weights, inference libraries or Hub access required."""

import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import super_teacher_tta as runner
import teacher_data as data
from pseudo_fixtures import TeacherCase, _write_json
from wbf_ensemble import fuse_jsonl_records

try:
    from PIL import Image
except ImportError:
    Image = None


class TestTeacher(TeacherCase):
    def test_flip_original_pixels_and_clip(self):
        detections = [([-5, 10, 30, 70], .7, 5), ([10, 2, 10, 4], .2, 5)]
        box, = runner.view_boxes(detections, {5: 0}, 100, 60, True)
        self.assertEqual(box, {"class": 0, "name": "person", "score": .7,
                               "x1": 70., "y1": 10., "x2": 100, "y2": 60})
        for score, label in [(float("nan"), 5), (.5, 1), (-1., 5)]:
            with self.assertRaises(ValueError):
                list(runner.view_boxes([([1, 2, 3, 4], score, label)], {5: 0}, 100, 60, False))

    def test_both_hub_vocabularies_and_sparse_mapping(self):
        names = {v: k for k, v in runner.ALIASES.items()}
        hf = {str(i): names.get(name, name) for i, name in enumerate(data.COCO_NAMES)}
        self.assertEqual(runner.coco_label_map(hf), {i: i for i in range(80)})
        sparse = {**dict(zip(data.COCO_IDS, data.COCO_NAMES)), 0: "N/A"}
        self.assertEqual(runner.coco_label_map(sparse)[72], 62)
        for bad in ("LABEL_1", "car", "N/A"):
            with self.assertRaises(ValueError):
                runner.coco_label_map({**hf, "0": bad})

    def test_refuse_unverified_license_before_weight_download(self):
        for card in (None, {}, {"license": "other"}):
            hub = Mock(model_info=Mock(return_value=SimpleNamespace(sha="commit", card_data=card)))
            with patch.dict(sys.modules, huggingface_hub=hub), self.assertRaisesRegex(ValueError, "Apache"):
                runner.load_predictor(runner.DFINE, None, "cpu")

    def test_hub_revision_resize_and_original_target_order(self):
        info = SimpleNamespace(sha="pinned", card_data={"license": "apache-2.0"})
        hub = Mock(model_info=Mock(return_value=info))
        tr = Mock()
        proc = tr.AutoImageProcessor.from_pretrained.return_value
        detector = tr.AutoModelForObjectDetection.from_pretrained.return_value
        detector.config.id2label = dict(enumerate(data.COCO_NAMES))
        tensors = Mock()
        inputs = {"pixel_values": SimpleNamespace(shape=(1, 3, 800, 800))}
        tensors.to.return_value = inputs
        proc.return_value = type("Inputs", (dict,), {"to": tensors.to})(inputs)
        proc.post_process_object_detection.return_value = [
            {key: Mock(tolist=Mock(return_value=value)) for key, value in
             {"labels": [1], "scores": [.5], "boxes": [[1., 2., 5., 6.]]}.items()}]
        torch = SimpleNamespace(inference_mode=lambda: (lambda fn: fn))
        with patch.dict(sys.modules, huggingface_hub=hub, transformers=tr, torch=torch):
            predict, _, rev = runner.load_predictor(runner.DFINE, "main", "cpu")
            image = SimpleNamespace(width=100, height=60)
            self.assertEqual(list(predict(image, 800, .1)), [([1., 2., 5., 6.], .5, 1)])
        self.assertEqual(rev, "pinned")
        for factory in [tr.AutoImageProcessor, tr.AutoModelForObjectDetection]:
            self.assertEqual(factory.from_pretrained.call_args.kwargs["revision"], rev)
        self.assertTrue(tr.AutoModelForObjectDetection.from_pretrained.call_args.kwargs["use_safetensors"])
        proc.assert_called_once_with(images=image, size={"height": 800, "width": 800}, return_tensors="pt")
        proc.post_process_object_detection.assert_called_once_with(
            detector.return_value, threshold=.1, target_sizes=[(60, 100)])

    @unittest.skipUnless(Image, "requires Pillow")
    def test_two_scales_flip_and_wbf_jsonl(self):
        image = Image.new("RGB", (100, 60))
        image.putpixel((0, 0), (255, 255, 255))
        image.save(self.source, format="PNG")
        calls = []

        def predict(view, size, threshold):
            flipped = view.getpixel((99, 0))[0] == 255
            calls.append((size, flipped, threshold))
            return [([70, 10, 90, 40] if flipped else [10, 10, 30, 40], .8, 72)]

        with patch.object(runner, "load_predictor", return_value=(predict, {72: 62}, "abc")):
            record = self.invoke(runner, "--model", runner.RTDETR)
        self.assertEqual(calls, [(s, f, .05) for s in (640, 800) for f in (False, True)])
        self.assertEqual(record["image_id"], 42)
        fused, _ = fuse_jsonl_records([[record], [record]], min_models=2)
        box, = fused[0]["boxes"]
        self.assertEqual(box["name"], "tv")
        self.assertAlmostEqual(box["x1"], 10.)
        self.assertAlmostEqual(box["x2"], 30.)
        self.assertAlmostEqual(box["score"], .8)
        with patch.object(runner, "load_predictor", return_value=(lambda *_: [], {}, "abc")):
            self.assertEqual(self.invoke(runner, "--no-hflip", "--sizes", 800)["boxes"], [])

    @unittest.skipUnless(Image, "requires Pillow")
    def test_duplicate_queries_in_one_of_four_views_get_one_vote(self):
        detection = ([10., 10., 30., 40.], .8, 72)
        predict = Mock(side_effect=[[detection, detection], [], [], []])
        rec = runner.predict_image(Image.new("RGB", (100, 60)), self.im, predict, {72: 62},
                                   [640, 800], True, .05, .55)
        box, = rec["boxes"]
        self.assertAlmostEqual(box["score"], .8 / 4)

    @unittest.skipUnless(Image, "requires Pillow")
    def test_preflight_rejects_late_holdout_and_unknown_missing_before_loading(self):
        source = json.loads(self.ann.read_text())
        with patch.object(runner, "load_predictor") as load, patch.object(runner, "write_jsonl_atomic") as write:
            for iid, error in [(20000, ValueError), (43, FileNotFoundError)]:
                late = dict(self.im, id=iid, file_name="patch1/later.jpg")
                _write_json(self.ann, dict(source, images=[self.im, late]))
                with self.assertRaises(error):
                    self.invoke(runner)
            load.assert_not_called()
            write.assert_not_called()

    @unittest.skipUnless(Image, "requires Pillow")
    def test_teacher_skips_only_absent_known_file(self):
        source = json.loads(self.ann.read_text())
        known = dict(self.im, id=43, file_name="patch6/objects365_v1_00320532.jpg")
        _write_json(self.ann, dict(source, images=[known, self.im]))
        Image.new("RGB", (100, 60)).save(self.source)
        with patch.object(runner, "load_predictor", return_value=(lambda *_: [], {}, "abc")):
            self.assertEqual(self.invoke(runner)["image_id"], self.im["id"])
            self.assertEqual(self.summary["skipped_known_missing"], 1)
            path = self.root / known["file_name"]
            path.parent.mkdir()
            self.source.rename(path)
            _write_json(self.ann, dict(source, images=[known]))
            self.assertEqual(self.invoke(runner)["image_id"], known["id"])
            self.assertEqual(self.summary["skipped_known_missing"], 0)

    @unittest.skipUnless(Image, "requires Pillow")
    def test_reject_holdouts_before_inference_even_on_empty_predictions(self):
        source = json.loads(self.ann.read_text())
        with patch.object(runner, "load_predictor") as load:
            for change in (dict(id=10000), dict(id=20001), dict(file_name="sub/HOLD10002.PNG"),
                           dict(file_name="dev1024/a.jpg"), dict(file_name="000000020001.jpeg")):
                _write_json(self.ann, dict(source, images=[dict(self.im, **change)]))
                with self.assertRaisesRegex(ValueError, "holdout leakage"):
                    self.invoke(runner)
                self.assertFalse(self.out.exists())
            load.assert_not_called()

    @unittest.skipUnless(Image, "requires Pillow")
    def test_reencoded_dhash_match(self):
        img = Image.linear_gradient("L").rotate(90)
        img.save(self.source, format="PNG")
        for manifest in [self.val, self.dev]:
            for im in json.loads(manifest.read_text())["images"]:
                img.save(self.root / im["file_name"], format="JPEG")
        with patch.object(runner, "load_predictor") as load, self.assertRaisesRegex(ValueError, "holdout"):
            self.invoke(runner, "--dedup", "dhash", "--val-root", self.root, "--dev-root", self.root)
        load.assert_not_called()


if __name__ == "__main__":
    unittest.main()
