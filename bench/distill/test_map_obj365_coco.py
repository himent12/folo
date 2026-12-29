"""Offline Objects365, WBF and holdout regression tests."""

import json
import sys
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_pseudo_dataset as mpd
import map_obj365_coco as mapper
import teacher_data as data
from pseudo_fixtures import TeacherCase, _pred_rec, _with_jpeg_exif, _write_json, _write_jsonl, jbox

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
        cats = [dict(id=365-i, name=n) for i, n in enumerate(expected)]
        mapped = mapper.category_map(reversed(cats))
        self.assertEqual([mapped[c["id"]] for c in cats], list(expected.values()))
        self.assertEqual(len(set(data.COCO_NAMES)), 80)
        self.assertEqual(mapper.category_map([dict(id=121, name="Luggage")]), {121: 33})
        with self.assertRaises(ValueError):
            mapper.category_map(cats + cats)

    def record(self, *boxes):
        return _pred_rec(r"other\obj42.jpg", list(boxes), width=100, height=60)

    def test_human_priority_soft_scores_and_ignore_only(self):
        rec = self.record(jbox(62, 70, 10, 90, 40, 1.), jbox(0, -1, 0, 100, 70, .8),
                          jbox(14, 1, 2, 6, 7, .15), jbox(16, 1, 1, 2, 2, .1499))
        preds = _write_jsonl(self.root / "pred.jsonl", [rec])
        result = self.invoke(mapper, "--predictions", preds)
        self.assertEqual(result["images"], [self.im])
        self.assertEqual(result["categories"], data.COCO_CATEGORIES)
        self.assertEqual([(a["category_id"], a["score"], a["is_pseudo"], a["bbox"])
                          for a in result["annotations"]],
                         [(72, 1., False, [1, 2, 20, 15]), (1, .8, True, [0, 0, 100, 60]),
                          (16, .15, True, [1, 2, 5, 5])])
        self.assertEqual(mapper.merged_boxes(self.im, [], rec["boxes"][2:], .15, .3, Counter()), [])
        self.assertEqual(len(self.invoke(mapper)["annotations"]), 1)

    def test_multi_teacher_consensus(self):
        a = _write_jsonl(self.root / "a.jsonl", [self.record(
            jbox(0, 0, 0, 20, 20, .9), jbox(1, 0, 0, 20, 20, .9))])
        b = _write_jsonl(self.root / "b.jsonl", [self.record(jbox(0, 1, 0, 21, 20, .7))])
        rows = self.invoke(mapper, "--predictions", a, b, "--min-models", 2)["annotations"]
        self.assertEqual([r["category_id"] for r in rows], [72, 1])
        self.assertAlmostEqual(rows[1]["score"], .8)
        self.assertAlmostEqual(rows[1]["bbox"][0], .7 / 1.6)

    def test_casefold_equivalent_paths_share_one_teacher_vote_per_model(self):
        source = json.loads(self.ann.read_text())
        name = "patch1/straße.jpg"
        self.source.rename(self.root / name)
        _write_json(self.ann, dict(source, images=[dict(self.im, file_name=name)]))
        rec = self.record(jbox(0, 0, 0, 20, 20, .8))
        a = _write_jsonl(self.root / "a.jsonl", [dict(rec, file="STRASSE.jpg")])
        b = _write_jsonl(self.root / "b.jsonl", [dict(rec, file=name)])
        result = self.invoke(mapper, "--predictions", a, b, "--min-models", 2)
        self.assertEqual([r["category_id"] for r in result["annotations"]], [72, 1])
        self.assertEqual(result["images"][0]["file_name"], name)

    def test_skip_only_missing_official_patch_files_and_their_annotations(self):
        source = json.loads(self.ann.read_text())
        for iid, name in enumerate(("images/v2/patch16/objects365_v2_00908726.jpg",
                                    "patch6/objects365_v1_00320532.jpg",
                                    r"patch6\objects365_v1_00320534.jpg"), start=43):
            source["images"].append(dict(self.im, id=iid, file_name=name))
            source["annotations"].append(dict(source["annotations"][0], image_id=iid))
        _write_json(self.ann, source)
        result = self.invoke(mapper)
        self.assertEqual(result["images"], [self.im])
        self.assertEqual(len(result["annotations"]), 1)
        self.assertEqual(self.summary["skipped_known_missing"], 3)
        self.assertEqual(self.summary["excluded"], 0)
        source["images"][-1]["file_name"] = "patch5/objects365_v1_00320534.jpg"
        _write_json(self.ann, source)
        with self.assertRaises(FileNotFoundError):
            self.invoke(mapper, "--exclude-holdouts")

    def test_skip_degenerate_boxes_before_human_class_priority(self):
        source = json.loads(self.ann.read_text())
        source["annotations"][0]["bbox"] = [101, 3, 2, 5]
        _write_json(self.ann, source)
        preds = _write_jsonl(self.root / "pred.jsonl", [self.record(
            jbox(1, 1, 2, 1, 5, .8), jbox(2, 0, -8, 10, -1, .8), jbox(62, 1, 2, 5, 6, .7))])
        row, = self.invoke(mapper, "--predictions", preds)["annotations"]
        self.assertEqual((row["category_id"], row["score"]), (72, .7))
        self.assertEqual(self.summary["dropped_degenerate"], 3)
        for value in (float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                mapper.clipped_box([value, 0, 0, 0], 100, 60)

    def test_rejects_wrong_or_incomplete_teacher_without_replacing_output(self):
        self.out.write_text("prior")
        for records in ([], [self.record(), self.record()], [dict(self.record(), image_id=10000)],
                        [dict(self.record(), file="dev1024/obj42.jpg")],
                        [dict(self.record(), image={"width": 101, "height": 60})],
                        [self.record(jbox(81, 0, 0, 2, 2, .9))], [self.record(jbox(0, 0, 0, 2, 2, 1.1))],
                        [self.record(jbox(1, 0, 0, 2, 2, .5, "person"))]):
            path = _write_jsonl(self.root / "bad.jsonl", records)
            with self.assertRaises(ValueError):
                self.invoke(mapper, "--predictions", path)
            self.assertEqual(self.out.read_text(), "prior")

    def test_leaks_by_id_stem_numeric_or_component_and_explicit_exclusion(self):
        source = json.loads(self.ann.read_text())
        for change in (dict(id=10002), dict(id=20001), dict(file_name="sub/HOLD10000.PNG"),
                       dict(file_name=r"sub\HOLD20000.jpg"), dict(file_name="000000010000.png"),
                       dict(file_name="val2017/safe.png"), dict(file_name="DEV1024/a.jpg")):
            source["images"] = [self.im, dict(self.im, **({"id": 43, "file_name": "other.jpg"} | change))]
            _write_json(self.ann, source)
            with self.assertRaisesRegex(ValueError, "holdout leakage"):
                self.invoke(mapper)
            self.assertEqual(self.invoke(mapper, "--exclude-holdouts")["images"], [self.im])

    def test_invalid_holdout_manifest(self):
        original = json.loads(self.dev.read_text())["images"]
        for bad in (original[:-1], original[:-1] + [original[0]],
                    original[:-1] + [dict(original[-1], id=True)],
                    original[:-1] + [dict(original[-1], file_name="")]):
            _write_json(self.dev, dict(images=bad))
            with self.assertRaises(ValueError):
                self.invoke(mapper)
        with self.assertRaisesRegex(ValueError, "both"):
            self.invoke(mapper, "--dedup", "sha256", "--val-root", self.root)

    def test_renamed_content_blocked_and_incomplete_roots_fail_closed(self):
        with self.assertRaises(FileNotFoundError):
            self.invoke(mapper, "--dedup", "sha256", "--val-root", self.root, "--dev-root", self.root)
        for manifest in [self.val, self.dev]:
            for im in json.loads(manifest.read_text())["images"]:
                (self.root / im["file_name"]).write_bytes(self.source.read_bytes())
        with self.assertRaisesRegex(ValueError, "holdout leakage"):
            self.invoke(mapper, "--dedup", "sha256", "--val-root", self.root, "--dev-root", self.root)
        with patch.dict(sys.modules, {"PIL": None}):
            with self.assertRaisesRegex(ValueError, "holdout leakage"):
                self.invoke(mapper, "--dedup", "sha256", "--val-root", self.root, "--dev-root", self.root)

    @unittest.skipUnless(Image, "requires Pillow")
    def test_rgb_dedup_excludes_reencoded_and_exif_oriented_with_negatives_and_guards(self):
        val_root, dev_root = self.root / "val_imgs", self.root / "dev_imgs"
        val_root.mkdir()
        dev_root.mkdir()
        val_names = [im["file_name"] for im in json.loads(self.val.read_text())["images"]]
        dev_names = [im["file_name"] for im in json.loads(self.dev.read_text())["images"]]

        # Val holdout 0: 10x16 black (swapped-dimension negative target for 16x10 black source).
        Image.new("RGB", (10, 16), (0, 0, 0)).save(val_root / val_names[0], format="PNG")

        # Val holdout 1: lossless 16x10 asymmetric PNG for 1-px-diff negative & non-vacuous non-JPEG EXIF test.
        upright_png_img = Image.new("RGB", (16, 10), (40, 80, 120))
        upright_png_img.putpixel((0, 0), (250, 10, 20))
        upright_png_img.putpixel((15, 0), (10, 240, 30))
        val_upright_png = val_root / val_names[1]
        upright_png_img.save(val_upright_png, format="PNG")

        # Val holdout 2: untagged 16x10 JPEG for Direction A (untagged holdout -> EXIF-retagged JPEG source).
        retag_base_img = Image.new("RGB", (16, 10), (20, 40, 60))
        retag_base_img.putpixel((0, 0), (255, 0, 0))
        retag_base_img.putpixel((15, 9), (0, 255, 0))
        val_untagged_jpg = val_root / val_names[2]
        retag_base_img.save(val_untagged_jpg, format="JPEG", quality=95)

        # Dev holdout 0: PNG decoded from reencoded JPEG source (different bytes, identical decoded pixels).
        reenc_src = self.root / "patch1/reencoded.jpg"
        retag_base_img.copy().save(reenc_src, format="JPEG", quality=90)
        with Image.open(reenc_src) as decoded:
            decoded.convert("RGB").save(dev_root / dev_names[0], format="PNG")
        self.assertNotEqual(reenc_src.read_bytes(), (dev_root / dev_names[0]).read_bytes())
        self.assertEqual(data.rgb_keys(reenc_src), (mpd._rgb_key(dev_root / dev_names[0]),))

        # Dev holdout 1: EXIF Orientation=6 JPEG (stored 10x16 -> oriented 16x10) for Direction B & upright equivalence.
        exif_hold_img = Image.new("RGB", (16, 10), (70, 90, 110))
        exif_hold_img.putpixel((0, 0), (250, 10, 20))
        exif_hold_img.putpixel((15, 0), (10, 240, 30))
        exif6 = Image.Exif()
        exif6[274] = 6
        dev_exif_jpg = dev_root / dev_names[1]
        exif_hold_img.transpose(Image.Transpose.ROTATE_90).save(dev_exif_jpg, format="JPEG", quality=95, exif=exif6)

        # Direction A source: same JPEG bytes as val_untagged_jpg, re-tagged with EXIF Orientation=6.
        retag_src = self.root / "patch1/retagged_exif6.jpg"
        retag_src.write_bytes(_with_jpeg_exif(val_untagged_jpg.read_bytes(), 6))
        # make_pseudo_dataset._rgb_key remains oriented-only (would not match untagged holdout), while teacher rgb_keys matches raw.
        self.assertNotEqual(mpd._rgb_key(retag_src), mpd._rgb_key(val_untagged_jpg))
        self.assertEqual(len(data.rgb_keys(retag_src)), 2)

        # Direction B source: EXIF stripped from dev_exif_jpg (raw 10x16 pixels match raw side of EXIF holdout).
        stripped_src = self.root / "patch1/stripped_exif.jpg"
        stripped_src.write_bytes(_with_jpeg_exif(dev_exif_jpg.read_bytes(), None))
        self.assertNotEqual(mpd._rgb_key(stripped_src), mpd._rgb_key(dev_exif_jpg))

        # Upright equivalence (holdout EXIF JPEG -> upright PNG source of its oriented 16x10 pixels).
        upright_from_exif_src = self.root / "patch1/upright_from_exif.png"
        with Image.open(dev_exif_jpg) as opened:
            ImageOps.exif_transpose(opened).convert("RGB").save(upright_from_exif_src, format="PNG")
        self.assertIn(mpd._rgb_key(upright_from_exif_src), data.rgb_keys(dev_exif_jpg))

        # Upright equivalence (EXIF=6 JPEG source -> upright PNG holdout dev_names[0]) plus
        # different-bytes / identical-decoded-RGB copy (uncompressed PNG vs default PNG).
        exif_to_upright_src = self.root / "patch1/exif_to_upright.jpg"
        with Image.open(dev_root / dev_names[0]) as opened:
            opened.transpose(Image.Transpose.ROTATE_90).save(exif_to_upright_src, format="JPEG", quality=95, exif=exif6)
        with Image.open(exif_to_upright_src) as opened:
            ImageOps.exif_transpose(opened).convert("RGB").save(dev_root / dev_names[0], format="PNG")
        reenc_src.unlink()
        reenc_src = self.root / "patch1/reencoded.png"
        with Image.open(dev_root / dev_names[0]) as opened:
            opened.save(reenc_src, format="PNG", compress_level=0)
        self.assertNotEqual(reenc_src.read_bytes(), (dev_root / dev_names[0]).read_bytes())
        self.assertEqual(data.rgb_keys(reenc_src), (mpd._rgb_key(dev_root / dev_names[0]),))

        # Single-decode & dedup checks: symmetric EXIF=6 JPEG deduplicates to 1 key; asymmetric decodes only once.
        sym_jpg = self.root / "patch1/sym_exif.jpg"
        Image.new("RGB", (10, 10), (12, 34, 56)).save(sym_jpg, format="JPEG", quality=95, exif=exif6)
        orig_load = ImageFile.ImageFile.load
        decodes = []

        def spy_load(img):
            if img._im is None:
                decodes.append(img.filename)
            return orig_load(img)

        with patch.object(ImageFile.ImageFile, "load", spy_load):
            self.assertEqual(len(data.rgb_keys(sym_jpg)), 1)
            self.assertEqual(len(data.rgb_keys(dev_exif_jpg)), 2)
        self.assertEqual(decodes.count(str(sym_jpg)), 1)
        self.assertEqual(decodes.count(str(dev_exif_jpg)), 1)

        # Negative cases:
        # 1) Swapped dimensions with identical flat pixel bytes (16x10 black vs 10x16 black holdout).
        Image.new("RGB", (16, 10), (0, 0, 0)).save(self.source, format="PNG")
        # 2) Same 16x10 dimensions differing by a single pixel from val_upright_png.
        one_px_diff = upright_png_img.copy()
        one_px_diff.putpixel((0, 0), (249, 10, 20))
        diff_src = self.root / "patch1/one_px_diff.png"
        one_px_diff.save(diff_src, format="PNG")
        # 3) Non-JPEG PNG with EXIF=6 (lossless stored pixels = upright_png_img rotated 90 deg CCW):
        #    must NOT be EXIF-transposed, so it matches untagged stored PNG and does NOT match val_upright_png.
        stored_lossless = upright_png_img.transpose(Image.Transpose.ROTATE_90)
        stored_untagged_png = self.root / "patch1/stored_untagged.png"
        stored_lossless.save(stored_untagged_png, format="PNG")
        non_jpeg_exif_png = self.root / "patch1/non_jpeg_exif.png"
        stored_lossless.save(non_jpeg_exif_png, format="PNG", exif=exif6)
        self.assertEqual(data.rgb_keys(non_jpeg_exif_png), (mpd._rgb_key(stored_untagged_png),))
        self.assertNotIn(mpd._rgb_key(val_upright_png), data.rgb_keys(non_jpeg_exif_png))

        images = [
            dict(self.im, id=42, file_name="patch1/obj42.jpg", width=16, height=10),
            dict(self.im, id=43, file_name="patch1/one_px_diff.png", width=16, height=10),
            dict(self.im, id=44, file_name="patch1/non_jpeg_exif.png", width=10, height=16),
            dict(self.im, id=45, file_name="patch1/reencoded.png", width=16, height=10),
            dict(self.im, id=46, file_name="patch1/retagged_exif6.jpg", width=16, height=10),
            dict(self.im, id=47, file_name="patch1/stripped_exif.jpg", width=10, height=16),
            dict(self.im, id=48, file_name="patch1/upright_from_exif.png", width=16, height=10),
            dict(self.im, id=49, file_name="patch1/exif_to_upright.jpg", width=10, height=16),
        ]
        anns = [{"image_id": im["id"], "category_id": 38, "bbox": [1, 2, 5, 4]} for im in images]
        _write_json(self.ann, {"images": images, "categories": [{"id": 38, "name": "Moniter/TV"}], "annotations": anns})

        # Backward compatibility: sha256 only compares file bytes, so all different-bytes copies pass under sha256.
        sha_result = self.invoke(mapper, "--dedup", "sha256", "--val-root", val_root, "--dev-root", dev_root)
        self.assertEqual([im["id"] for im in sha_result["images"]], [42, 43, 44, 45, 46, 47, 48, 49])

        # Exact RGB mode aborts by default without replacing existing output.
        self.out.write_text("prior", encoding="utf-8")
        rgb_flags = ("--dedup", "rgb", "--val-root", val_root, "--dev-root", dev_root)
        with self.assertRaisesRegex(ValueError, "holdout leakage"):
            self.invoke(mapper, *rgb_flags)
        self.assertEqual(self.out.read_text(encoding="utf-8"), "prior")

        # With --exclude-holdouts, all 5 RGB matches (re-encoded, both EXIF retag directions, both upright equivalences)
        # are dropped while all 3 negative cases (swapped dims, 1-px diff, non-JPEG EXIF PNG) remain.
        clean_preds = _write_jsonl(self.root / "clean.jsonl", [
            _pred_rec("patch1/obj42.jpg", [jbox(0, 1, 1, 5, 5, 0.8)], width=16, height=10),
            _pred_rec("patch1/one_px_diff.png", [jbox(0, 1, 1, 5, 5, 0.8)], width=16, height=10),
            _pred_rec("patch1/non_jpeg_exif.png", [jbox(0, 1, 1, 5, 5, 0.8)], width=10, height=16),
        ])
        rgb_result = self.invoke(mapper, *rgb_flags, "--exclude-holdouts", "--predictions", clean_preds)
        self.assertEqual([im["id"] for im in rgb_result["images"]], [42, 43, 44])
        self.assertEqual(self.summary["excluded"], 5)

        # Predictions still referencing an RGB-excluded image fail closed without replacing output.
        prior_text = self.out.read_text(encoding="utf-8")
        stale_preds = _write_jsonl(self.root / "stale.jsonl", [
            _pred_rec("patch1/obj42.jpg", [], width=16, height=10),
            _pred_rec("patch1/one_px_diff.png", [], width=16, height=10),
            _pred_rec("patch1/non_jpeg_exif.png", [], width=10, height=16),
            _pred_rec("patch1/retagged_exif6.jpg", [], width=16, height=10),
        ])
        with self.assertRaisesRegex(ValueError, "unknown or excluded prediction"):
            self.invoke(mapper, *rgb_flags, "--exclude-holdouts", "--predictions", stale_preds)
        self.assertEqual(self.out.read_text(encoding="utf-8"), prior_text)

        # Guards: missing root, root without --dedup, missing Pillow, corrupt/truncated/missing holdouts.
        with self.assertRaisesRegex(ValueError, "both"):
            self.invoke(mapper, "--dedup", "rgb", "--val-root", val_root)
        with self.assertRaisesRegex(ValueError, "require --dedup"):
            self.invoke(mapper, "--val-root", val_root, "--dev-root", dev_root)
        with patch.dict(sys.modules, {"PIL": None}), self.assertRaisesRegex(ValueError, "requires Pillow"):
            self.invoke(mapper, *rgb_flags)
        corrupt = dev_root / dev_names[1]
        raw_jpg = corrupt.read_bytes()
        corrupt.write_bytes(b"\xff\xd8\xff\xd9")
        with self.assertRaises(OSError):
            self.invoke(mapper, *rgb_flags, "--exclude-holdouts")
        corrupt.write_bytes(raw_jpg[: len(raw_jpg) // 2])
        with self.assertRaises(OSError):
            self.invoke(mapper, *rgb_flags, "--exclude-holdouts")
        corrupt.unlink()
        with self.assertRaises(FileNotFoundError):
            self.invoke(mapper, *rgb_flags, "--exclude-holdouts")


if __name__ == "__main__":
    unittest.main()
