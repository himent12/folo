"""Synthetic, offline teacher tests. No weights, inference libraries or Hub access required."""

from contextlib import redirect_stderr, redirect_stdout
import io
import json
import sys
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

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
        inputs = {"pixel_values": SimpleNamespace(shape=(2, 3, 800, 800))}
        tensors.to.return_value = inputs
        proc.return_value = type("Inputs", (dict,), {"to": tensors.to})(inputs)
        proc.post_process_object_detection.return_value = [
            {key: Mock(tolist=Mock(return_value=value)) for key, value in
             {"labels": [1], "scores": [.5], "boxes": [[1., 2., 5., 6.]]}.items()}] * 2
        torch = MagicMock()
        torch.inference_mode.return_value = lambda fn: fn
        images = [SimpleNamespace(width=100, height=60), SimpleNamespace(width=40, height=80)]
        with patch.dict(sys.modules, huggingface_hub=hub, transformers=tr, torch=torch):
            predict, _, rev = runner.load_predictor(runner.DFINE, "main", "cpu")
            self.assertEqual(list(map(list, predict(images, 800, .1))), [[([1., 2., 5., 6.], .5, 1)]] * 2)
        torch.autocast.assert_not_called()
        self.assertEqual(rev, "pinned")
        for factory in [tr.AutoImageProcessor, tr.AutoModelForObjectDetection]:
            self.assertEqual(factory.from_pretrained.call_args.kwargs["revision"], rev)
        self.assertTrue(tr.AutoModelForObjectDetection.from_pretrained.call_args.kwargs["use_safetensors"])
        proc.assert_called_once_with(images=images, size={"height": 800, "width": 800}, return_tensors="pt")
        proc.post_process_object_detection.assert_called_once_with(
            detector.return_value, threshold=.1, target_sizes=[(60, 100), (80, 40)])
        for dtype, precision in [("fp16", torch.float16), ("bf16", torch.bfloat16)]:
            torch.autocast.reset_mock()
            outputs = detector.return_value = Mock()
            logits, boxes = outputs.logits, outputs.pred_boxes
            with patch.dict(sys.modules, huggingface_hub=hub, transformers=tr, torch=torch):
                predict, _, _ = runner.load_predictor(runner.DFINE, None, "cuda:1", dtype)
                predict(images, 800, .1)
            torch.autocast.assert_called_once_with(device_type="cuda", dtype=precision)
            self.assertIs(outputs.logits, logits.float.return_value)
            self.assertIs(outputs.pred_boxes, boxes.float.return_value)
        proc.post_process_object_detection.return_value = proc.post_process_object_detection.return_value[:1]
        self.assertEqual(list(predict(images[0], 800, .1)), [([1., 2., 5., 6.], .5, 1)])

    @unittest.skipUnless(Image, "requires Pillow")
    def test_two_scales_flip_and_wbf_jsonl(self):
        image = Image.new("RGB", (100, 60))
        image.putpixel((0, 0), (255, 255, 255))
        image.save(self.source, format="PNG")
        calls = []

        def predict(views, size, threshold):
            view, = views
            flipped = view.getpixel((99, 0))[0] == 255
            calls.append((size, flipped, threshold))
            return [[([70, 10, 90, 40] if flipped else [10, 10, 30, 40], .8, 72)]]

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
        with patch.object(runner, "load_predictor", return_value=(lambda *_: [[]], {}, "abc")):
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
        with patch.object(runner, "load_predictor", return_value=(lambda *_: [[]], {}, "abc")):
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

    def test_cli_limits(self):
        with patch.object(runner, "load_predictor") as load, redirect_stderr(io.StringIO()):
            for option in ("--batch-size 0", "--workers -1", "--num-shards 0", "--shard-index -1",
                           "--num-shards 3 --shard-index 3", "--progress-every -1", "--checkpoint-every 0"):
                with self.subTest(option=option), self.assertRaises(ValueError):
                    self.invoke(runner, *option.split())
            with self.assertRaises(SystemExit):
                self.invoke(runner, "--dtype", "fp64")
            load.assert_not_called()
        for dtype in ("fp16", "bf16"):
            with self.assertRaisesRegex(ValueError, "requires CUDA"):
                self.invoke(runner, "--dtype", dtype, "--device", "cpu")
        self.assertFalse(self.out.exists())


@unittest.skipUnless(Image, "requires Pillow")
class TestBatches(TeacherCase):
    def setUp(self):
        super().setUp()
        self.images = []
        for i in range(7):
            im = dict(id=42 + i, file_name=f"patch1/obj{42 + i}.jpg", width=100 + i, height=60 + i)
            image = Image.new("L", (im["width"], im["height"]))
            image.putpixel((0, 0), 255)
            image.save(self.root / im["file_name"], format="PNG")
            self.images.append(im)
        _write_json(self.ann, {"images": self.images})
        self.calls = []
        self.part = self.out.with_name(self.out.name + ".part")
        load = patch.object(runner, "load_predictor", return_value=(self.predict, {72: 62}, "abc"))
        self.load = load.start()
        self.addCleanup(load.stop)

    def predict(self, views, side, threshold):
        self.assertTrue(all(im.mode == "RGB" for im in views))
        flipped = views[0].getpixel((0, 0))[0] == 0
        self.calls.append((side, flipped, [im.width for im in views]))
        result = []
        for im in views:
            x = im.width - 90
            coords = [im.width - x - 20, 10, im.width - x, 40] if flipped else [x, 10, x + 20, 40]
            result.append([(coords, .8, 72)])
        return result

    def run_cli(self, *options):
        self.calls.clear()
        with redirect_stdout(io.StringIO()) as output, redirect_stderr(io.StringIO()) as err:
            runner.main([*self.argv, *map(str, options)])
        self.summary = json.loads(output.getvalue())
        self.progress = err.getvalue()
        return [json.loads(line) for line in self.out.read_text().splitlines()]

    def test_batch_equivalence_and_ordered_prefetch(self):
        baseline = self.run_cli()
        self.assertEqual(len(self.calls), 28)
        self.assertEqual(self.progress, "")
        decoded_second = threading.Event()
        decode = runner._decode

        def reorder(rows):
            images = decode(rows)
            if images[0][0].width == 100:
                self.assertTrue(decoded_second.wait(timeout=2))
            elif images[0][0].width == 103:
                decoded_second.set()
            return images

        with patch.object(runner, "_decode", reorder):
            records = self.run_cli("--batch-size", 3, "--workers", 2, "--progress-every", 3)
        self.assertEqual(records, baseline)
        self.assertEqual(self.calls, [(s, f, widths) for widths in ([100, 101, 102], [103, 104, 105], [106])
                                      for s in (640, 800) for f in (False, True)])
        for i, rec in enumerate(records):
            self.assertEqual(rec["image_id"], 42 + i)
            box, = rec["boxes"]
            self.assertAlmostEqual(box["x1"], 10 + i)
            self.assertAlmostEqual(box["x2"], 30 + i)
            self.assertAlmostEqual(box["score"], .8)
        self.assertEqual([line.split()[0] for line in self.progress.splitlines()], ["3/7", "6/7", "7/7"])
        self.assertIn("img/s", self.progress)
        self.assertIn("eta", self.progress)

    def test_shards_follow_exclusions_and_all_validate_whole_split(self):
        holdout = dict(self.im, id=20000, file_name="blocked.jpg")
        _write_json(self.ann, {"images": [self.images[0], holdout, *self.images[1:]]})
        expected = self.run_cli("--exclude-holdouts")
        for shard in range(3):
            flags = ("--num-shards", 3, "--shard-index", shard)
            self.assertEqual(self.run_cli("--exclude-holdouts", *flags), expected[shard::3])
            self.assertEqual(self.summary["excluded"], 1)
            self.load.reset_mock()
            before = self.out.read_bytes()
            with self.assertRaisesRegex(ValueError, "holdout leakage"):
                self.run_cli("--resume", *flags)
            self.load.assert_not_called()
            self.assertFalse(self.part.exists())
            self.assertEqual(self.out.read_bytes(), before)
        self.assertEqual(self.run_cli("--exclude-holdouts", "--num-shards", 8, "--shard-index", 7), [])
        self.load.assert_not_called()

    def test_resume_nonprefix_and_complete_output(self):
        expected = self.run_cli()
        expected[2]["boxes"] = []
        self.out.write_text(json.dumps(expected[2]) + "\n" + json.dumps(expected[0]))
        self.assertEqual(self.run_cli("--resume", "--batch-size", 3), expected)
        self.assertEqual([widths for _, _, widths in self.calls[::4]], [[101, 103, 104], [105, 106]])
        self.assertEqual((self.summary["images"], self.summary["boxes"]), (7, 6))
        self.load.reset_mock()
        self.assertEqual(self.run_cli("--resume"), expected)
        self.load.assert_not_called()
        self.assertFalse(self.part.exists())

    def test_resume_rejects_corruption_leakage_and_wrong_shard(self):
        rec = self.run_cli()[0]
        line = json.dumps(rec)
        self.load.reset_mock()
        for bad in [line + "\n" + line, line + "\n{", "null", "{}", " ", json.dumps(dict(rec, image_id=True)),
                    '{"image_id":20001,' + line[1:],
                    json.dumps(dict(rec, image_id=20001)), json.dumps(dict(rec, file="dev1024/file.jpg")),
                    json.dumps(dict(rec, file="other.jpg")), json.dumps(dict(rec, image_id=888)),
                    json.dumps(dict(rec, image={"width": 1, "height": 2})),
                    json.dumps(dict(rec, boxes=[dict(rec["boxes"][0], score=float("nan"))]))]:
            self.out.write_text(bad)
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.run_cli("--resume", "--exclude-holdouts")
            self.assertEqual(self.out.read_text(), bad)
        self.out.write_text(line)
        with self.assertRaisesRegex(ValueError, "approved shard"):
            self.run_cli("--resume", "--num-shards", 2, "--shard-index", 1)
        self.load.assert_not_called()
        self.assertFalse(self.part.exists())

    def test_resume_after_publication_before_checkpoint_removal(self):
        unlink = Path.unlink

        def interrupt(path, **kwargs):
            if path == self.part:
                raise OSError("interrupted")
            return unlink(path, **kwargs)

        with patch.object(Path, "unlink", interrupt), self.assertRaisesRegex(OSError, "interrupted"):
            self.run_cli("--resume", "--batch-size", 4)
        self.load.reset_mock()
        expected = self.out.read_bytes()
        self.run_cli("--resume")
        self.assertEqual(self.out.read_bytes(), expected)
        self.assertEqual((self.summary["images"], self.summary["boxes"]), (7, 7))
        self.load.assert_not_called()
        self.assertFalse(self.part.exists())

    def test_checkpoint_recovers_only_committed_batches(self):
        expected = self.run_cli()
        prior = json.dumps(expected[0])
        self.out.write_text(prior)

        def interrupt(views, side, threshold):
            if views[0].width == 104:
                raise RuntimeError("interrupted")
            return self.predict(views, side, threshold)

        self.load.return_value = interrupt, {72: 62}, "abc"
        for flags in [(), ("--resume", "--checkpoint-every", 2)]:
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                self.run_cli(*flags)
            self.assertEqual(self.out.read_text(), prior)
            self.assertEqual(self.part.exists(), bool(flags))
        with self.assertRaisesRegex(ValueError, "settings"):
            self.run_cli("--resume", "--model", runner.RTDETR)
        self.load.return_value = self.predict, {72: 62}, "abc"
        self.assertEqual(self.run_cli("--resume", "--batch-size", 4), expected)
        self.assertEqual(self.load.call_args.args[1], "abc")
        self.assertEqual(self.calls[0][2], [103, 104, 105, 106])
        self.assertFalse(self.part.exists())

    def test_final_checkpoint_survives_failed_publication(self):
        with patch("_common.os.replace", side_effect=OSError("disk full")), self.assertRaises(OSError):
            self.run_cli("--resume", "--batch-size", 4)
        self.assertFalse(self.out.exists())
        self.assertTrue(self.part.exists())
        self.load.reset_mock()
        records = self.run_cli("--resume")
        self.assertEqual([r["image_id"] for r in records], list(range(42, 49)))
        self.load.assert_not_called()
        self.assertFalse(self.part.exists())


if __name__ == "__main__":
    unittest.main()
