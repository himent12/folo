"""Synthetic, offline teacher tests. No weights, inference libraries or Hub access required."""

from contextlib import closing, redirect_stderr, redirect_stdout
import io
import json
import math
import sqlite3
import sys
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import super_teacher_tta as runner
import teacher_data as data
from pseudo_fixtures import TeacherCase, _with_jpeg_exif, _write_json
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
            self.assertIs(outputs.logits, logits.float.return_value.cpu.return_value)
            self.assertIs(outputs.pred_boxes, boxes.float.return_value.cpu.return_value)
        proc.post_process_object_detection.return_value = proc.post_process_object_detection.return_value[:1]
        self.assertEqual(list(predict(images[0], 800, .1)), [([1., 2., 5., 6.], .5, 1)])

    def test_nonfinite_outputs_fail_before_thresholding(self):
        info = SimpleNamespace(sha="pinned", card_data={"license": "apache-2.0"})
        hub = Mock(model_info=Mock(return_value=info))
        tr, torch = Mock(), MagicMock()
        torch.inference_mode.return_value = lambda fn: fn
        torch.isfinite.side_effect = lambda x: SimpleNamespace(all=lambda: math.isfinite(x))
        detector = tr.AutoModelForObjectDetection.from_pretrained.return_value
        detector.config.id2label = dict(enumerate(data.COCO_NAMES))
        proc = tr.AutoImageProcessor.from_pretrained.return_value
        inputs = {"pixel_values": SimpleNamespace(shape=(1, 3, 640, 640))}
        proc.return_value = type("Inputs", (dict,), {"to": lambda *_: inputs})(inputs)
        with patch.dict(sys.modules, huggingface_hub=hub, transformers=tr, torch=torch):
            predict, _, _ = runner.load_predictor(runner.DFINE, None, "cpu")
            for field in ("logits", "pred_boxes"):
                for bad in (float("nan"), float("inf")):
                    outputs = detector.return_value = Mock()
                    outputs.logits.float.return_value.cpu.return_value = .5
                    outputs.pred_boxes.float.return_value.cpu.return_value = .3
                    getattr(outputs, field).float.return_value.cpu.return_value = bad
                    with self.assertRaisesRegex(ValueError, field):
                        predict([SimpleNamespace(height=60, width=100)], 640, .1)
        proc.post_process_object_detection.assert_not_called()

    def test_cuda_preflight_precedes_inventory(self):
        torch = MagicMock()
        with patch.dict(sys.modules, torch=torch), patch.object(runner, "Holdouts") as guard:
            torch.cuda.is_available.return_value = False
            with self.assertRaisesRegex(ValueError, "CUDA is unavailable"):
                self.invoke(runner, "--device", "cuda", "--resume")
            torch.cuda.is_available.return_value = True
            torch.cuda.is_bf16_supported.return_value = False
            with self.assertRaisesRegex(ValueError, "bf16.*fp16"):
                self.invoke(runner, "--device", "cuda:1", "--dtype", "bf16", "--resume")
            torch.cuda.device.assert_called_once_with("cuda:1")
            guard.assert_not_called()

    @unittest.skipUnless(Image, "requires Pillow")
    def test_dimension_mismatch_in_later_image_prevents_entire_forward(self):
        predict = Mock()
        batch = [(Image.new("RGB", size), self.im) for size in [(100, 60), (60, 100)]]
        with self.assertRaisesRegex(ValueError, "dimensions disagree"):
            runner.predict_batch(batch, predict, {}, [640], True, .05, .55)
        predict.assert_not_called()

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

    @unittest.skipUnless(Image, "requires Pillow")
    def test_rgb_dedup_excludes_reencoded_before_loading_and_enforces_guards(self):
        from PIL import ImageOps
        val_root, dev_root = self.root / "val_imgs", self.root / "dev_imgs"
        val_root.mkdir()
        dev_root.mkdir()
        val_names = [im["file_name"] for im in json.loads(self.val.read_text())["images"]]
        dev_names = [im["file_name"] for im in json.loads(self.dev.read_text())["images"]]

        # Val holdout 0: 10x16 black (swapped-dimension negative target for 16x10 black source).
        Image.new("RGB", (10, 16), (0, 0, 0)).save(val_root / val_names[0], format="PNG")
        # Val holdout 1: lossless 16x10 asymmetric PNG for non-JPEG EXIF negative test.
        upright_png_img = Image.new("RGB", (16, 10), (30, 60, 90))
        upright_png_img.putpixel((0, 0), (255, 0, 0))
        upright_png_img.putpixel((15, 0), (0, 255, 0))
        upright_png_img.save(val_root / val_names[1], format="PNG")
        # Val holdout 2: untagged 16x10 JPEG for Direction A (untagged holdout -> EXIF-retagged source).
        val_untagged = val_root / val_names[2]
        retag_base = Image.new("RGB", (16, 10), (50, 70, 90))
        retag_base.putpixel((0, 0), (250, 200, 10))
        retag_base.putpixel((15, 9), (10, 200, 250))
        retag_base.save(val_untagged, format="JPEG", quality=95)

        # Clean negative cases: 16x10 black (swapped dims) and non-JPEG PNG with EXIF=6.
        Image.new("RGB", (16, 10), (0, 0, 0)).save(self.source, format="PNG")
        exif6 = Image.Exif()
        exif6[274] = 6
        non_jpeg_exif = self.root / "patch1/non_jpeg_exif.png"
        upright_png_img.transpose(Image.Transpose.ROTATE_90).save(non_jpeg_exif, format="PNG", exif=exif6)

        # Pair 1: JPEG source vs PNG dev holdout with different bytes and identical decoded RGB pixels.
        pattern = Image.new("RGB", (16, 10), (12, 34, 56))
        pattern.putpixel((2, 3), (255, 255, 0))
        reenc_src = self.root / "patch1/reenc.jpg"
        pattern.save(reenc_src, format="JPEG", quality=95)
        with Image.open(reenc_src) as decoded:
            decoded.convert("RGB").save(dev_root / dev_names[0], format="PNG")
        self.assertNotEqual(reenc_src.read_bytes(), (dev_root / dev_names[0]).read_bytes())

        # Dev holdout 1: EXIF Orientation=6 JPEG (stored 10x16 -> oriented 16x10) for Direction B & upright equivalence.
        upright = Image.new("RGB", (16, 10), (80, 20, 40))
        upright.putpixel((0, 0), (10, 200, 255))
        dev_exif = dev_root / dev_names[1]
        upright.transpose(Image.Transpose.ROTATE_90).save(dev_exif, format="JPEG", quality=95, exif=exif6)

        # Direction A: untagged JPEG holdout re-tagged with EXIF=6 (raw 16x10 pixels match val_untagged).
        retag_src = self.root / "patch1/retag_exif6.jpg"
        retag_src.write_bytes(_with_jpeg_exif(val_untagged.read_bytes(), 6))
        # Direction B: EXIF=6 JPEG holdout with EXIF stripped (raw 10x16 pixels match dev_exif).
        stripped_src = self.root / "patch1/stripped_exif.jpg"
        stripped_src.write_bytes(_with_jpeg_exif(dev_exif.read_bytes(), None))
        # Upright equivalence: upright PNG matching EXIF-oriented view of dev_exif.
        upright_src = self.root / "patch1/upright_from_exif.png"
        with Image.open(dev_exif) as opened:
            ImageOps.exif_transpose(opened).convert("RGB").save(upright_src, format="PNG")

        images = [
            dict(self.im, id=42, file_name="patch1/obj42.jpg", width=16, height=10),
            dict(self.im, id=43, file_name="patch1/non_jpeg_exif.png", width=10, height=16),
            dict(self.im, id=44, file_name="patch1/reenc.jpg", width=16, height=10),
            dict(self.im, id=45, file_name="patch1/retag_exif6.jpg", width=16, height=10),
            dict(self.im, id=46, file_name="patch1/stripped_exif.jpg", width=10, height=16),
            dict(self.im, id=47, file_name="patch1/upright_from_exif.png", width=16, height=10),
        ]
        _write_json(self.ann, {"images": images})

        rgb_flags = ("--dedup", "rgb", "--val-root", val_root, "--dev-root", dev_root)
        # Abort before loading weights when --exclude-holdouts is omitted.
        with patch.object(runner, "load_predictor") as load:
            with self.assertRaisesRegex(ValueError, "holdout leakage"):
                self.invoke(runner, *rgb_flags)
            self.assertFalse(self.out.exists())
            with patch.dict(sys.modules, {"PIL": None}), self.assertRaisesRegex(ValueError, "requires Pillow"):
                self.invoke(runner, *rgb_flags)
            load.assert_not_called()

        # Backward compatibility: sha256 allows all different-bytes copies through (and _decode reads raw JPEG pixels).
        with patch.object(runner, "load_predictor", return_value=(lambda views, *_: [[] for _ in views], {}, "abc")):
            with redirect_stdout(io.StringIO()):
                runner.main([*self.argv, "--dedup", "sha256", "--val-root", str(val_root), "--dev-root", str(dev_root)])
        sha_ids = [json.loads(line)["image_id"] for line in self.out.read_text().splitlines()]
        self.assertEqual(sha_ids, [42, 43, 44, 45, 46, 47])

        # Resuming an earlier sha256 output with --dedup rgb --exclude-holdouts rejects newly excluded records.
        with patch.object(runner, "load_predictor") as load:
            with self.assertRaisesRegex(ValueError, "approved shard"):
                self.invoke(runner, *rgb_flags, "--exclude-holdouts", "--resume")
            load.assert_not_called()

        # Fresh --dedup rgb --exclude-holdouts runs inference only on the two clean negative-case images.
        with patch.object(runner, "load_predictor", return_value=(lambda views, *_: [[] for _ in views], {}, "abc")):
            with redirect_stdout(io.StringIO()) as out_buf:
                runner.main([*self.argv, *map(str, rgb_flags), "--exclude-holdouts"])
        rgb_summary = json.loads(out_buf.getvalue())
        kept_ids = [json.loads(line)["image_id"] for line in self.out.read_text().splitlines()]
        self.assertEqual(kept_ids, [42, 43])
        self.assertEqual(rgb_summary["excluded"], 4)

        # Unreadable/corrupt holdout fails closed before model load.
        (dev_root / dev_names[0]).write_bytes(b"\xff\xd8\xff\xd9")
        with patch.object(runner, "load_predictor") as load:
            with self.assertRaises(OSError):
                self.invoke(runner, *rgb_flags, "--exclude-holdouts")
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

    def test_resume_requires_original_source_paths(self):
        with patch.object(runner, "write_jsonl_atomic", side_effect=OSError("interrupted")), self.assertRaises(OSError):
            self.run_cli("--resume", "--batch-size", 7)
        self.load.reset_mock()
        other = self.root / "other"
        (other / "patch1").mkdir(parents=True)
        for im in self.images:
            (other / im["file_name"]).write_bytes((self.root / im["file_name"]).read_bytes())
        ann = _write_json(other / "source.json", {"images": self.images})
        for option, path in [("--images-root", other), ("--annotations", ann)]:
            with self.assertRaisesRegex(ValueError, "settings differ"):
                self.run_cli("--resume", option, path)
        self.load.assert_not_called()

    def test_fresh_export_removes_stale_checkpoint_only_on_success(self):
        self.part.write_bytes(b"stale checkpoint")
        with patch("_common.os.replace", side_effect=OSError("disk full")), self.assertRaises(OSError):
            self.run_cli("--batch-size", 7)
        self.assertEqual(self.part.read_bytes(), b"stale checkpoint")
        expected = self.run_cli("--batch-size", 7)
        self.assertFalse(self.part.exists())
        self.assertEqual(self.run_cli("--resume"), expected)

    def test_fresh_export_cannot_remove_manifest_as_stale_checkpoint(self):
        self.part.write_bytes(self.dev.read_bytes())
        with self.assertRaisesRegex(ValueError, "unsafe checkpoint"):
            self.run_cli("--dev-ann", self.part)
        self.assertEqual(self.part.read_bytes(), self.dev.read_bytes())
        self.load.assert_not_called()

    def test_load_failure_does_not_create_checkpoint_or_open_writer(self):
        self.load.side_effect = RuntimeError("unavailable")
        with patch.object(runner, "write_jsonl_atomic") as writer, self.assertRaises(RuntimeError):
            self.run_cli("--resume")
        writer.assert_not_called()
        self.assertFalse(self.part.exists())
        self.load.side_effect = None
        self.assertEqual(len(self.run_cli("--resume", "--model", runner.RTDETR, "--batch-size", 7)), 7)

    def test_corrupt_checkpoint_and_invalid_run_count(self):
        self.part.write_bytes(b"not a SQLite database")
        with self.assertRaisesRegex(ValueError, "invalid checkpoint .*out.json.part"):
            self.run_cli("--resume")
        self.part.unlink()
        with closing(sqlite3.connect(self.part)) as db:
            db.execute("CREATE TABLE run (settings TEXT, revision TEXT)")
            for count in (0, 2):
                db.executemany("INSERT INTO run VALUES ('settings','abc')", [()] * count)
                db.commit()
                with self.assertRaisesRegex(ValueError, "out.json.part.*exactly one run"):
                    self.run_cli("--resume")
        self.load.assert_not_called()

    def test_oversized_id_in_output_and_source(self):
        rec = dict(image_id=2**64, event="prediction", boxes=[], file=self.im["file_name"],
                   image={"width": 100, "height": 60})
        self.out.write_text(json.dumps(rec))
        with self.assertRaisesRegex(ValueError, "image_id.*64-bit"):
            self.run_cli("--resume")
        _write_json(self.ann, {"images": [dict(self.im, id=2**64)]})
        with self.assertRaisesRegex(ValueError, "image_id.*64-bit"):
            self.run_cli()
        self.load.assert_not_called()

    def test_checkpoint_recovers_only_committed_batches(self):
        expected = self.run_cli()
        prior = json.dumps(expected[0])
        self.out.write_text(prior)

        def interrupt(views, side, threshold):
            if views[0].width == 104:
                if flags:
                    self.assertFalse(list(self.out.parent.glob(f".{self.out.name}.*.tmp")))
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
