"""Offline Objects365, WBF and holdout regression tests."""

import json, sys, unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_pseudo_dataset as mpd
import map_obj365_coco as mapper
import teacher_data as data
from pseudo_fixtures import TeacherCase, _pred_rec, _write_json, _write_jsonl, jbox

try:
    from PIL import Image, ImageFile, ImageOps
except ImportError:
    Image = ImageFile = ImageOps = None


class TestMapping(TeacherCase):
    def test_v2_spellings_and_sparse_ids(self):
        expected = {
            "Person": 1, "Moniter/TV": 72, "Dinning Table": 67, "Handbag/Satchel": 31,
            "Wild Bird": 16, "Potted Plant": 64, "Bowl/Basin": 51, "Orange/Tangerine": 55,
            "Hair Dryer": 89, "Pickup Truck": 8, "Tennis Racket": 43, "Tennis": 37,
            "Teddy Bear": 88, "Bear": 23, "Toothbrush": 90, " Baseball ": 37,
            "Traffic Sign": None, "Stuffed Toy": None, "Desk": None, "Gloves": None,
            "Coffee Table": None, "Telephone": None, "Wallet/Purse": None, "Other Balls": None,
            "Luggage": None, "Suitcase": 33,
        }
        cats = [dict(id=365 - i, name=n) for i, n in enumerate(expected)]
        mapped = mapper.category_map(reversed(cats))
        self.assertEqual(([mapped[c["id"]] for c in cats], len(set(data.COCO_NAMES)), mapper.category_map([dict(id=121, name="Luggage")])),
                         (list(expected.values()), 80, {121: 33}))
        with self.assertRaises(ValueError): mapper.category_map(cats + cats)

    def record(self, *boxes):
        return _pred_rec(r"other\obj42.jpg", list(boxes), width=100, height=60)

    def test_human_priority_soft_scores_and_ignore_only(self):
        rec = self.record(jbox(62, 70, 10, 90, 40, 1.), jbox(0, -1, 0, 100, 70, .8),
                          jbox(14, 1, 2, 6, 7, .15), jbox(16, 1, 1, 2, 2, .1499))
        result = self.invoke(mapper, "--predictions", _write_jsonl(self.root / "pred.jsonl", [rec]))
        self.assertEqual((result["images"], result["categories"]), ([self.im], data.COCO_CATEGORIES))
        self.assertEqual([(a["category_id"], a["score"], a["is_pseudo"], a["bbox"]) for a in result["annotations"]],
                         [(72, 1., False, [1, 2, 20, 15]), (1, .8, True, [0, 0, 100, 60]), (16, .15, True, [1, 2, 5, 5])])
        self.assertEqual((mapper.merged_boxes(self.im, [], rec["boxes"][2:], .15, .3, Counter()), len(self.invoke(mapper)["annotations"])), ([], 1))

    def test_multi_teacher_consensus(self):
        a = _write_jsonl(self.root / "a.jsonl", [self.record(jbox(0, 0, 0, 20, 20, .9), jbox(1, 0, 0, 20, 20, .9))])
        b = _write_jsonl(self.root / "b.jsonl", [self.record(jbox(0, 1, 0, 21, 20, .7))])
        rows = self.invoke(mapper, "--predictions", a, b, "--min-models", 2)["annotations"]
        self.assertEqual([r["category_id"] for r in rows], [72, 1])
        self.assertAlmostEqual(rows[1]["score"], .8); self.assertAlmostEqual(rows[1]["bbox"][0], .7 / 1.6)

    def test_casefold_equivalent_paths_share_one_teacher_vote_per_model(self):
        source, name = json.loads(self.ann.read_text()), "patch1/straße.jpg"
        self.source.rename(self.root / name)
        _write_json(self.ann, dict(source, images=[dict(self.im, file_name=name)]))
        rec = self.record(jbox(0, 0, 0, 20, 20, .8))
        a, b = _write_jsonl(self.root / "a.jsonl", [dict(rec, file="STRASSE.jpg")]), _write_jsonl(self.root / "b.jsonl", [dict(rec, file=name)])
        result = self.invoke(mapper, "--predictions", a, b, "--min-models", 2)
        self.assertEqual(([r["category_id"] for r in result["annotations"]], result["images"][0]["file_name"]), ([72, 1], name))

    def test_skip_only_missing_official_patch_files_and_their_annotations(self):
        source = json.loads(self.ann.read_text())
        for iid, name in enumerate(("images/v2/patch16/objects365_v2_00908726.jpg", "patch6/objects365_v1_00320532.jpg", r"patch6\objects365_v1_00320534.jpg"), start=43):
            source["images"].append(dict(self.im, id=iid, file_name=name))
            source["annotations"].append(dict(source["annotations"][0], image_id=iid))
        _write_json(self.ann, source)
        result = self.invoke(mapper)
        self.assertEqual((result["images"], len(result["annotations"]), self.summary["skipped_known_missing"], self.summary["excluded"]), ([self.im], 1, 3, 0))
        source["images"][-1]["file_name"] = "patch5/objects365_v1_00320534.jpg"; _write_json(self.ann, source)
        with self.assertRaises(FileNotFoundError): self.invoke(mapper, "--exclude-holdouts")

    def test_skip_degenerate_boxes_before_human_class_priority(self):
        source = json.loads(self.ann.read_text()); source["annotations"][0]["bbox"] = [101, 3, 2, 5]; _write_json(self.ann, source)
        preds = _write_jsonl(self.root / "pred.jsonl", [self.record(jbox(1, 1, 2, 1, 5, .8), jbox(2, 0, -8, 10, -1, .8), jbox(62, 1, 2, 5, 6, .7))])
        row, = self.invoke(mapper, "--predictions", preds)["annotations"]
        self.assertEqual((row["category_id"], row["score"], self.summary["dropped_degenerate"]), (72, .7, 3))
        for value in (float("nan"), float("inf")):
            with self.assertRaises(ValueError): mapper.clipped_box([value, 0, 0, 0], 100, 60)

    def test_rejects_wrong_or_incomplete_teacher_without_replacing_output(self):
        self.out.write_text("prior")
        for records in ([], [self.record(), self.record()], [dict(self.record(), image_id=10000)],
                        [dict(self.record(), file="dev1024/obj42.jpg")], [dict(self.record(), image={"width": 101, "height": 60})],
                        [self.record(jbox(81, 0, 0, 2, 2, .9))], [self.record(jbox(0, 0, 0, 2, 2, 1.1))],
                        [self.record(jbox(1, 0, 0, 2, 2, .5, "person"))]):
            with self.assertRaises(ValueError): self.invoke(mapper, "--predictions", _write_jsonl(self.root / "bad.jsonl", records))
            self.assertEqual(self.out.read_text(), "prior")

    def test_leaks_by_id_stem_numeric_or_component_and_explicit_exclusion(self):
        source = json.loads(self.ann.read_text())
        for change in (dict(id=10002), dict(id=20001), dict(file_name="sub/HOLD10000.PNG"), dict(file_name=r"sub\HOLD20000.jpg"),
                       dict(file_name="000000010000.png"), dict(file_name="val2017/safe.png"), dict(file_name="DEV1024/a.jpg")):
            source["images"] = [self.im, dict(self.im, **({"id": 43, "file_name": "other.jpg"} | change))]
            _write_json(self.ann, source)
            with self.assertRaisesRegex(ValueError, "holdout leakage"): self.invoke(mapper)
            self.assertEqual(self.invoke(mapper, "--exclude-holdouts")["images"], [self.im])

    def test_invalid_holdout_manifest(self):
        original = json.loads(self.dev.read_text())["images"]
        for bad in (original[:-1], original[:-1] + [original[0]], original[:-1] + [dict(original[-1], id=True)], original[:-1] + [dict(original[-1], file_name="")]):
            _write_json(self.dev, dict(images=bad))
            with self.assertRaises(ValueError): self.invoke(mapper)
        with self.assertRaisesRegex(ValueError, "both"): self.invoke(mapper, "--dedup", "sha256", "--val-root", self.root)

    def test_renamed_content_blocked_and_incomplete_roots_fail_closed(self):
        with self.assertRaises(FileNotFoundError): self.invoke(mapper, "--dedup", "sha256", "--val-root", self.root, "--dev-root", self.root)
        for manifest in (self.val, self.dev):
            for im in json.loads(manifest.read_text())["images"]: (self.root / im["file_name"]).write_bytes(self.source.read_bytes())
        for ctx in (patch.dict(sys.modules, {}), patch.dict(sys.modules, {"PIL": None})):
            with ctx, self.assertRaisesRegex(ValueError, "holdout leakage"):
                self.invoke(mapper, "--dedup", "sha256", "--val-root", self.root, "--dev-root", self.root)

    @unittest.skipUnless(Image, "requires Pillow")
    def test_rgb_dedup_excludes_reencoded_and_exif_oriented_with_negatives_and_guards(self):
        fx = self.make_rgb_dedup_fixture()
        dev0 = fx.dev_root / fx.dev_names[0]
        self.assertNotEqual(fx.reenc_src.read_bytes(), dev0.read_bytes())
        self.assertEqual(data.rgb_keys(fx.reenc_src), (mpd._rgb_key(dev0),))
        # make_pseudo_dataset._rgb_key stays oriented-only, while teacher rgb_keys matches raw too.
        self.assertNotEqual(mpd._rgb_key(fx.retag_src), mpd._rgb_key(fx.val_untagged))
        self.assertEqual(len(data.rgb_keys(fx.retag_src)), 2)
        self.assertNotEqual(mpd._rgb_key(fx.stripped_src), mpd._rgb_key(fx.dev_exif))
        self.assertIn(mpd._rgb_key(fx.upright_src), data.rgb_keys(fx.dev_exif))

        # Upright equivalence (EXIF=6 JPEG source -> upright PNG holdout dev0) + different-bytes PNG copy.
        exif_to_upright_src = self.root / "patch1/exif_to_upright.jpg"
        with Image.open(dev0) as opened: opened.transpose(Image.Transpose.ROTATE_90).save(exif_to_upright_src, format="JPEG", quality=95, exif=fx.exif6)
        with Image.open(exif_to_upright_src) as opened: ImageOps.exif_transpose(opened).convert("RGB").save(dev0, format="PNG")
        fx.reenc_src.unlink()
        reenc_png = self.root / "patch1/reencoded.png"
        with Image.open(dev0) as opened: opened.save(reenc_png, format="PNG", compress_level=0)
        self.assertNotEqual(reenc_png.read_bytes(), dev0.read_bytes())
        self.assertEqual(data.rgb_keys(reenc_png), (mpd._rgb_key(dev0),))

        # Single-decode & dedup checks: symmetric EXIF=6 JPEG deduplicates to 1 key; asymmetric decodes once.
        sym_jpg = self.root / "patch1/sym_exif.jpg"
        Image.new("RGB", (10, 10), (12, 34, 56)).save(sym_jpg, format="JPEG", quality=95, exif=fx.exif6)
        orig_load, decodes = ImageFile.ImageFile.load, []
        def spy_load(img):
            if img.tile: decodes.append(img.filename)
            return orig_load(img)
        with patch.object(ImageFile.ImageFile, "load", spy_load):
            self.assertEqual((len(data.rgb_keys(sym_jpg)), len(data.rgb_keys(fx.dev_exif))), (1, 2))
        self.assertEqual((decodes.count(str(sym_jpg)), decodes.count(str(fx.dev_exif))), (1, 1))

        # Additional negatives: 1-px diff & untagged stored PNG matching non-JPEG EXIF PNG.
        one_px = fx.upright_png_img.copy(); one_px.putpixel((0, 0), (249, 10, 20)); one_px.save(self.root / "patch1/one_px_diff.png", format="PNG")
        stored_untagged = self.root / "patch1/stored_untagged.png"
        fx.upright_png_img.transpose(Image.Transpose.ROTATE_90).save(stored_untagged, format="PNG")
        self.assertEqual(data.rgb_keys(fx.non_jpeg_exif), (mpd._rgb_key(stored_untagged),))
        self.assertNotIn(mpd._rgb_key(fx.val_upright_png), data.rgb_keys(fx.non_jpeg_exif))

        images = [
            dict(self.im, id=42, file_name="patch1/obj42.jpg", width=16, height=10),
            dict(self.im, id=43, file_name="patch1/one_px_diff.png", width=16, height=10),
            dict(self.im, id=44, file_name="patch1/non_jpeg_exif.png", width=10, height=16),
            dict(self.im, id=45, file_name="patch1/reencoded.png", width=16, height=10),
            dict(self.im, id=46, file_name="patch1/retag_exif6.jpg", width=16, height=10),
            dict(self.im, id=47, file_name="patch1/stripped_exif.jpg", width=10, height=16),
            dict(self.im, id=48, file_name="patch1/upright_from_exif.png", width=16, height=10),
            dict(self.im, id=49, file_name="patch1/exif_to_upright.jpg", width=10, height=16),
        ]
        _write_json(self.ann, {"images": images, "categories": [{"id": 38, "name": "Moniter/TV"}],
                               "annotations": [{"image_id": im["id"], "category_id": 38, "bbox": [1, 2, 5, 4]} for im in images]})

        sha_result = self.invoke(mapper, "--dedup", "sha256", "--val-root", fx.val_root, "--dev-root", fx.dev_root)
        self.assertEqual([im["id"] for im in sha_result["images"]], [42, 43, 44, 45, 46, 47, 48, 49])

        self.out.write_text("prior", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "holdout leakage"): self.invoke(mapper, *fx.rgb_flags)
        self.assertEqual(self.out.read_text(encoding="utf-8"), "prior")

        clean_preds = _write_jsonl(self.root / "clean.jsonl", [
            _pred_rec("patch1/obj42.jpg", [jbox(0, 1, 1, 5, 5, 0.8)], width=16, height=10),
            _pred_rec("patch1/one_px_diff.png", [jbox(0, 1, 1, 5, 5, 0.8)], width=16, height=10),
            _pred_rec("patch1/non_jpeg_exif.png", [jbox(0, 1, 1, 5, 5, 0.8)], width=10, height=16),
        ])
        rgb_result = self.invoke(mapper, *fx.rgb_flags, "--exclude-holdouts", "--predictions", clean_preds)
        self.assertEqual(([im["id"] for im in rgb_result["images"]], self.summary["excluded"]), ([42, 43, 44], 5))

        prior_text = self.out.read_text(encoding="utf-8")
        stale_preds = _write_jsonl(self.root / "stale.jsonl", [
            _pred_rec("patch1/obj42.jpg", [], width=16, height=10), _pred_rec("patch1/one_px_diff.png", [], width=16, height=10),
            _pred_rec("patch1/non_jpeg_exif.png", [], width=10, height=16), _pred_rec("patch1/retag_exif6.jpg", [], width=16, height=10),
        ])
        with self.assertRaisesRegex(ValueError, "unknown or excluded prediction"):
            self.invoke(mapper, *fx.rgb_flags, "--exclude-holdouts", "--predictions", stale_preds)
        self.assertEqual(self.out.read_text(encoding="utf-8"), prior_text)

        for pat, extra in (("both", ("--dedup", "rgb", "--val-root", fx.val_root)), ("require --dedup", ("--val-root", fx.val_root, "--dev-root", fx.dev_root))):
            with self.assertRaisesRegex(ValueError, pat): self.invoke(mapper, *extra)
        with patch.dict(sys.modules, {"PIL": None}), self.assertRaisesRegex(ValueError, "requires Pillow"):
            self.invoke(mapper, *fx.rgb_flags)
        raw_jpg = fx.dev_exif.read_bytes()
        for payload in (b"\xff\xd8\xff\xd9", raw_jpg[: len(raw_jpg) // 2]):
            fx.dev_exif.write_bytes(payload)
            with self.assertRaises(OSError): self.invoke(mapper, *fx.rgb_flags, "--exclude-holdouts")
        fx.dev_exif.unlink()
        with self.assertRaises(FileNotFoundError): self.invoke(mapper, *fx.rgb_flags, "--exclude-holdouts")


if __name__ == "__main__":
    unittest.main()
