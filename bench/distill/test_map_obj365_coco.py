"""Offline Objects365, WBF and holdout regression tests."""

import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import map_obj365_coco as mapper
import teacher_data as data
from pseudo_fixtures import TeacherCase, _pred_rec, _write_json, _write_jsonl, jbox


class TestMapping(TeacherCase):
    def test_v2_spellings_and_sparse_ids(self):
        expected = {
            "Person": 1, "Moniter/TV": 72, "Dinning Table": 67, "Handbag/Satchel": 31,
            "Wild Bird": 16, "Potted Plant": 64, "Bowl/Basin": 51, "Orange/Tangerine": 55,
            "Hair Dryer": 89, "Pickup Truck": 8, "Tennis Racket": 43, "Tennis": 37,
            "Teddy Bear": 88, "Bear": 23, "Toothbrush": 90, " Baseball ": 37,
            "Traffic Sign": None, "Stuffed Toy": None, "Desk": None, "Gloves": None,
            "Coffee Table": None, "Telephone": None, "Wallet/Purse": None,
        }
        cats = [dict(id=365-i, name=n) for i, n in enumerate(expected)]
        mapped = mapper.category_map(reversed(cats))
        self.assertEqual([mapped[c["id"]] for c in cats], list(expected.values()))
        self.assertEqual(len(set(data.COCO_NAMES)), 80)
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
        self.assertEqual(mapper.merged_boxes(self.im, [], rec["boxes"][2:], .15, .3), [])
        self.assertEqual(len(self.invoke(mapper)["annotations"]), 1)

    def test_multi_teacher_consensus(self):
        a = _write_jsonl(self.root / "a.jsonl", [self.record(
            jbox(0, 0, 0, 20, 20, .9), jbox(1, 0, 0, 20, 20, .9))])
        b = _write_jsonl(self.root / "b.jsonl", [self.record(jbox(0, 1, 0, 21, 20, .7))])
        rows = self.invoke(mapper, "--predictions", a, b, "--min-models", 2)["annotations"]
        self.assertEqual([r["category_id"] for r in rows], [72, 1])
        self.assertAlmostEqual(rows[1]["score"], .8)
        self.assertAlmostEqual(rows[1]["bbox"][0], .7 / 1.6)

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


if __name__ == "__main__":
    unittest.main()
