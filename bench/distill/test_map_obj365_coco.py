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
from pseudo_fixtures import TeacherCase, _pred_rec, _write_json, _write_jsonl, jbox

try:
    from PIL import Image
except ImportError:
    Image = None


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

        # Seed val holdouts with valid distinct images, including a 10x16 black negative-case target.
        Image.new("RGB", (10, 16), (0, 0, 0)).save(val_root / val_names[0], format="PNG")
        near_img = Image.new("RGB", (16, 10), (40, 80, 120))
        near_img.save(val_root / val_names[1], format="PNG")
        Image.new("RGB", (16, 10), (15, 25, 35)).save(val_root / val_names[2], format="PNG")

        # Pair 1: JPEG source vs PNG dev holdout with different file bytes and identical decoded RGB pixels.
        pattern = Image.new("RGB", (16, 10), (20, 40, 60))
        pattern.putpixel((0, 0), (255, 0, 0))
        pattern.putpixel((15, 9), (0, 255, 0))
        reenc_src = self.root / "patch1/reencoded.jpg"
        pattern.save(reenc_src, format="JPEG", quality=95)
        with Image.open(reenc_src) as decoded:
            decoded.convert("RGB").save(dev_root / dev_names[0], format="PNG")
        self.assertNotEqual(reenc_src.read_bytes(), (dev_root / dev_names[0]).read_bytes())
        self.assertEqual(data.rgb_key(reenc_src), mpd._rgb_key(dev_root / dev_names[0]))

        # Pair 2: EXIF Orientation=6 JPEG source matching upright PNG dev holdout (make_pseudo_dataset convention).
        upright = Image.new("RGB", (16, 10), (70, 90, 110))
        upright.putpixel((0, 0), (250, 10, 20))
        upright.putpixel((15, 0), (10, 240, 30))
        stored = upright.transpose(Image.Transpose.ROTATE_90)
        exif = Image.Exif()
        exif[274] = 6
        exif_src = self.root / "patch1/exif_rot.jpg"
        stored.save(exif_src, format="JPEG", quality=100, subsampling=0, exif=exif)
        with Image.open(exif_src) as opened:
            from PIL import ImageOps
            ImageOps.exif_transpose(opened).convert("RGB").save(dev_root / dev_names[1], format="PNG")
        self.assertNotEqual(exif_src.read_bytes(), (dev_root / dev_names[1]).read_bytes())
        self.assertEqual(data.rgb_key(exif_src), mpd._rgb_key(dev_root / dev_names[1]))
        # Non-JPEG with EXIF orientation tag is not transposed (matching make_pseudo_dataset.py).
        png_exif = self.root / "patch1/non_jpeg_exif.png"
        stored.save(png_exif, format="PNG", exif=exif)
        self.assertEqual(data.rgb_key(png_exif), mpd._rgb_key(png_exif))
        self.assertNotEqual(data.rgb_key(png_exif), data.rgb_key(dev_root / dev_names[1]))

        # Negative cases: swapped dimensions with identical flat pixel bytes (16x10 vs 10x16 black),
        # plus one-pixel difference from val holdout.
        Image.new("RGB", (16, 10), (0, 0, 0)).save(self.source, format="PNG")
        one_px_diff = near_img.copy()
        one_px_diff.putpixel((0, 0), (41, 80, 120))
        diff_src = self.root / "patch1/one_px_diff.jpg"
        one_px_diff.save(diff_src, format="PNG")

        images = [
            dict(self.im, id=42, file_name="patch1/obj42.jpg", width=16, height=10),
            dict(self.im, id=43, file_name="patch1/one_px_diff.jpg", width=16, height=10),
            dict(self.im, id=44, file_name="patch1/reencoded.jpg", width=16, height=10),
            dict(self.im, id=45, file_name="patch1/exif_rot.jpg", width=16, height=10),
        ]
        anns = [{"image_id": im["id"], "category_id": 38, "bbox": [1, 2, 5, 4]} for im in images]
        _write_json(self.ann, {"images": images, "categories": [{"id": 38, "name": "Moniter/TV"}], "annotations": anns})

        # Backward compatibility: sha256 only compares file bytes, so re-encoded RGB copies pass under sha256.
        sha_result = self.invoke(mapper, "--dedup", "sha256", "--val-root", val_root, "--dev-root", dev_root)
        self.assertEqual([im["id"] for im in sha_result["images"]], [42, 43, 44, 45])

        # Exact RGB mode aborts by default without replacing existing output.
        self.out.write_text("prior", encoding="utf-8")
        rgb_flags = ("--dedup", "rgb", "--val-root", val_root, "--dev-root", dev_root)
        with self.assertRaisesRegex(ValueError, "holdout leakage"):
            self.invoke(mapper, *rgb_flags)
        self.assertEqual(self.out.read_text(encoding="utf-8"), "prior")

        # With --exclude-holdouts, both RGB matches are dropped while both negative cases remain.
        clean_preds = _write_jsonl(self.root / "clean.jsonl", [
            _pred_rec("patch1/obj42.jpg", [jbox(0, 1, 1, 5, 5, 0.8)], width=16, height=10),
            _pred_rec("patch1/one_px_diff.jpg", [jbox(0, 1, 1, 5, 5, 0.8)], width=16, height=10),
        ])
        rgb_result = self.invoke(mapper, *rgb_flags, "--exclude-holdouts", "--predictions", clean_preds)
        self.assertEqual([im["id"] for im in rgb_result["images"]], [42, 43])
        self.assertEqual(self.summary["excluded"], 2)

        # Predictions still referencing an RGB-excluded image fail closed without replacing output.
        prior_text = self.out.read_text(encoding="utf-8")
        stale_preds = _write_jsonl(self.root / "stale.jsonl", [
            _pred_rec("patch1/obj42.jpg", [], width=16, height=10),
            _pred_rec("patch1/one_px_diff.jpg", [], width=16, height=10),
            _pred_rec("patch1/reencoded.jpg", [], width=16, height=10),
        ])
        with self.assertRaisesRegex(ValueError, "unknown or excluded prediction"):
            self.invoke(mapper, *rgb_flags, "--exclude-holdouts", "--predictions", stale_preds)
        self.assertEqual(self.out.read_text(encoding="utf-8"), prior_text)

        # Guards: missing root, root without --dedup, missing Pillow, missing holdout, corrupt holdout.
        with self.assertRaisesRegex(ValueError, "both"):
            self.invoke(mapper, "--dedup", "rgb", "--val-root", val_root)
        with self.assertRaisesRegex(ValueError, "require --dedup"):
            self.invoke(mapper, "--val-root", val_root, "--dev-root", dev_root)
        with patch.dict(sys.modules, {"PIL": None}), self.assertRaisesRegex(ValueError, "requires Pillow"):
            self.invoke(mapper, *rgb_flags)
        corrupt = dev_root / dev_names[1]
        corrupt.write_bytes(b"\xff\xd8\xff\xd9")
        with self.assertRaises(OSError):
            self.invoke(mapper, *rgb_flags, "--exclude-holdouts")
        corrupt.write_bytes(reenc_src.read_bytes()[: len(reenc_src.read_bytes()) // 2])
        with self.assertRaises(OSError):
            self.invoke(mapper, *rgb_flags, "--exclude-holdouts")
        corrupt.unlink()
        with self.assertRaises(FileNotFoundError):
            self.invoke(mapper, *rgb_flags, "--exclude-holdouts")


if __name__ == "__main__":
    unittest.main()
