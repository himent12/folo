"""Unit tests for pseudo-label dataset export (`make_pseudo_dataset.py`, `pseudo_label.py`) and fusion refitters."""

from __future__ import annotations

import json, os, sys, unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np

DISTILL_DIR = Path(__file__).resolve().parent
FUSION_DIR = DISTILL_DIR.parent / "fusion"
sys.path[:0] = [str(p) for p in (DISTILL_DIR, FUSION_DIR) if str(p) not in sys.path]

import make_pseudo_dataset as mpd  # noqa: E402
import pseudo_label as pl  # noqa: E402
import train_edges  # noqa: E402
import train_rank  # noqa: E402
from pseudo_fixtures import DatasetCase, _pred_rec, _write_dummy_jpg, _write_json, _write_jsonl, coco_det, jbox, unlabeled_info  # noqa: E402


class TestMakePseudoDataset(DatasetCase):
    def test_jsonl_to_yolo_keeps_5col_txt_and_writes_soft_score_sidecar(self) -> None:
        train_ann, train_imgs, val_ann = self._make_coco_train_and_val()
        unlab_dir = self.root / "unlabeled2017"
        im100, im101 = _write_dummy_jpg(unlab_dir / "000000000100.jpg"), _write_dummy_jpg(unlab_dir / "000000000101.jpg")
        boxes = [
            jbox(0, 10, 20, 50, 100, 0.90, "person"), jbox(0, 20, 30, 60, 110, 0.70, "person"),
            jbox(0, 5, 5, 15, 25, 0.55, "person"), jbox(1, 0, 0, 40, 40, 0.48, "car"),
            jbox(1, 0, 0, 40, 40, 0.30, "car"), jbox(1, 10, 10, 11, 11, 0.99, "car"),
            jbox(0, 10, 20, 50, 100, float("nan"), "person"), jbox(0, float("inf"), 20, 50, 100, 0.95, "person"),
            jbox(0, 10, 20, 50, 100, 1.5, "person"),
        ]
        pred_jsonl = _write_jsonl(self.root / "preds.jsonl", [
            _pred_rec(str(im100), boxes, width=100, height=200),
            _pred_rec(str(im101), [jbox(0, 10, 20, 50, 100, 0.20, "person")], width=100, height=200),
            {"event": "done", "images": 2},
        ])
        out_dir = self.root / "yolo_out"
        export = dict(predictions=[pred_jsonl], output_dir=out_dir, fmt="yolo", min_conf=0.45, unlabeled_dir=unlab_dir, val_annotations=val_ann, link_mode="copy")
        summary = mpd.build_dataset(**export, class_topk=2, soft_scores=True, train_annotations=train_ann, train_images_dir=train_imgs)
        self.assertEqual((summary["real_images"], summary["real_boxes"], summary["pseudo_images"], summary["pseudo_boxes"], summary["dropped_empty"], summary["val_overlap_found"]), (1, 1, 1, 3, 1, 0))
        self.assertIsNotNone(summary["soft_scores_sidecar"])

        lbl_lines = (out_dir / "labels/train/000000000100.txt").read_text("utf-8").splitlines()
        parts0 = lbl_lines[0].split()
        self.assertEqual((len(lbl_lines), len(parts0), parts0[0]), (3, 5, "0"))
        for got, exp in zip(parts0[1:], (0.30, 0.30, 0.40, 0.40)): self.assertAlmostEqual(float(got), exp, places=5)
        sidecar = [json.loads(ln) for ln in (out_dir / "soft_scores.jsonl").read_text("utf-8").splitlines()]
        self.assertEqual((len(sidecar), sidecar[1]["file"], sidecar[1]["scores"]), (2, "000000000100.jpg", [0.9, 0.7, 0.48]))

        with self.assertRaisesRegex(ValueError, "not empty"): mpd.build_dataset(**export)
        self.assertEqual(mpd.build_dataset(**export, overwrite=True)["real_images"], 0)
        self.assertFalse((out_dir / "images/train/000000000001.jpg").exists())

    def test_val2017_leakage_guard_fail_closed_empty_guard_and_dict_forbidden_ids(self) -> None:
        train_ann, train_imgs, val_ann = self._make_coco_train_and_val()
        unlab_dir, box = self.root / "unlabeled2017", jbox(0, 10, 10, 50, 50, 0.9)
        im_leak, im_clean = _write_dummy_jpg(unlab_dir / "000000000999.jpg"), _write_dummy_jpg(unlab_dir / "000000000200.jpg")
        pred_jsonl = _write_jsonl(self.root / "leak.jsonl", [_pred_rec(str(im_leak), [box], width=100, height=100), _pred_rec(str(im_clean), [dict(box, score=0.8)], width=100, height=100)])
        with self.assertRaisesRegex(ValueError, "Validation leakage guard is empty"): mpd.build_dataset(predictions=[pred_jsonl], output_dir=self.root / "no_guard", link_mode="none")
        with self.assertRaises(FileNotFoundError): mpd.build_dataset(predictions=[pred_jsonl], output_dir=self.root / "bad_val_dir", val_images_dir=self.root / "does_not_exist", link_mode="none")
        f_ids, f_stems = mpd.load_forbidden_set(forbidden_ids_path=_write_json(self.root / "forb.json", [{"file_name": "000000000999.jpg"}]))
        self.assertTrue(999 in f_ids and "000000000999" in f_stems)

        for preds, kw in (
            ([pred_jsonl], dict(output_dir=self.root / "should_fail", val_annotations=val_ann, train_annotations=train_ann, train_images_dir=train_imgs)),
            ([_write_jsonl(self.root / "val_path.jsonl", [_pred_rec(str(_write_dummy_jpg(self.root / "val2017/000000000777.jpg")), [box], width=100, height=100)])],
             dict(output_dir=self.root / "val_path_fail", val_annotations=val_ann, link_mode="none")),
        ):
            with self.assertRaisesRegex(ValueError, "val2017 leakage detected"): mpd.build_dataset(predictions=preds, **kw)

        out_dir = self.root / "coco_clean"
        summary = mpd.build_dataset(predictions=[pred_jsonl], output_dir=out_dir, fmt="coco", val_annotations=val_ann, train_annotations=train_ann, train_images_dir=train_imgs, exclude_val=True, link_mode="none")
        self.assertEqual((summary["val_overlap_found"], summary["pseudo_images"]), (1, 1))
        self.assertEqual({im["id"] for im in json.loads((out_dir / "annotations/instances_train.json").read_text("utf-8"))["images"]}, {1, 200})

    def test_content_matches_are_excluded_once_before_export(self) -> None:
        _, _, val_ann = self._make_coco_train_and_val()
        val, dev, src = (self.root / n for n in ("val2017", "dev", "unlabeled"))
        _write_dummy_jpg(val / "521259.jpg"); _write_dummy_jpg(dev / "nested/copy.JPG"); (dev / "second.png").write_bytes(b"abcd")
        names = ["999.jpg", "303819.jpg", "another.jpg", "clean.jpg"]
        for name, data in zip(names, [b"abcd", (val / "521259.jpg").read_bytes(), b"abcd", b"abce"]):
            _write_dummy_jpg(src / name).write_bytes(data)
        preds = _write_jsonl(self.root / "preds.jsonl", [_pred_rec(n, [jbox(0, 1, 2, 10, 20, 0.8, "person")]) for n in names])
        out = self.root / "out"
        options = dict(predictions=[preds], output_dir=out, unlabeled_dir=src, val_annotations=val_ann, exclude_val=True, soft_scores=True, link_mode="copy", overwrite=True)
        self.assertEqual(mpd.build_dataset(**options)["pseudo_images"], 3)
        args = pl.parse_args(["--model", "m", "--source", str(src), "--out-jsonl", str(preds), "--dataset-out", str(out), "--forbidden-content-dir", str(val), "--forbidden-content-dir", str(dev)])
        options.update(forbidden_content_dirs=mpd.dataset_options(args)["forbidden_content_dirs"], exclude_val=False)
        with self.assertRaisesRegex(ValueError, "303819.jpg matches .*521259.jpg"): mpd.build_dataset(**options)
        self.assertTrue((out / "images/train/303819.jpg").exists())
        summary = mpd.build_dataset(**{**options, "exclude_val": True})
        self.assertEqual((summary["val_overlap_found"], summary["val_content_overlap_found"], summary["pseudo_images"], summary["pseudo_boxes"]), (3, 2, 1, 1))
        self.assertEqual(([p.name for p in (out / "images/train").iterdir()], json.loads((out / "soft_scores.jsonl").read_text())["file"]), (["clean.jpg"], "clean.jpg"))

    def test_content_checks_require_readable_sources_even_without_links(self) -> None:
        train_ann, train_imgs, val_ann = self._make_coco_train_and_val()
        dev, empty, out = self.root / "dev", self.root / "empty", self.root / "out"
        empty.mkdir(); _write_dummy_jpg(dev / "renamed.jpg")
        preds = _write_jsonl(self.root / "preds.jsonl", [_pred_rec("missing.jpg", [])])
        options = dict(predictions=[preds], output_dir=out, link_mode="none", exclude_val=True, val_annotations=val_ann, allow_no_val_guard=True)
        for exc, pat, kw in (
            (ValueError, "requires --forbidden-content-dir", dict(forbidden_content_mode="rgb")),
            (ValueError, "no supported images", dict(forbidden_content_dirs=[dev, empty])),
            (FileNotFoundError, "", dict(forbidden_content_dirs=[dev, self.root / "absent"])),
        ):
            with self.assertRaisesRegex(exc, pat): mpd.build_dataset(**options, **kw)
        options.update(forbidden_content_dirs=[dev])
        with patch.dict(sys.modules, {"PIL": None}), self.assertRaisesRegex(ValueError, "requires Pillow"): mpd.build_dataset(**options, forbidden_content_mode="rgb")
        with self.assertRaisesRegex(FileNotFoundError, "missing.jpg"): mpd.build_dataset(**options, unlabeled_dir=empty)
        _write_jsonl(preds, [_pred_rec("999.jpg", [])])
        with self.assertRaisesRegex(FileNotFoundError, "999.jpg"): mpd.build_dataset(**options, unlabeled_dir=empty)
        _write_jsonl(preds, [])
        with self.assertRaisesRegex(ValueError, "requires --train-images-dir"): mpd.build_dataset(**options, train_annotations=train_ann)
        with self.assertRaisesRegex(ValueError, "real training data.*renamed.jpg"): mpd.build_dataset(**options, train_annotations=train_ann, train_images_dir=train_imgs)
        self.assertFalse(out.exists())

    def test_guarded_export_preserves_paths_under_relocated_roots(self) -> None:
        train_ann, train, _ = self._make_coco_train_and_val()
        data = json.loads(train_ann.read_text()); data["images"][0]["file_name"] = "train2017/000000000001.jpg"; _write_json(train_ann, data)
        dev, src, out = self.root / "dev", self.root / "coco/unlabeled2017", self.root / "out"
        for p, b in ((dev / "held.jpg", b"held"), (src / "a.jpg", b"held"), (src / "nested/a.jpg", b"nested"), (src / "b.jpg", b"held"), (src / "c.jpg", b"clean")):
            _write_dummy_jpg(p).write_bytes(b)
        preds = _write_jsonl(self.root / "preds.jsonl", [_pred_rec(n, []) for n in ("datasets/coco/unlabeled2017/nested/a.jpg", "unlabeled2017/b.jpg", "val2017/unlabeled2017/c.jpg")])
        opts = dict(predictions=[preds], output_dir=out, train_annotations=train_ann, train_images_dir=train, unlabeled_dir=src, forbidden_content_dirs=[dev], exclude_val=True, keep_empty=True, link_mode="copy")
        summary = mpd.build_dataset(**opts)
        self.assertEqual((summary["val_overlap_found"], summary["val_content_overlap_found"]), (2, 1))
        exported = out / "images/train"
        self.assertEqual(({p.name for p in exported.iterdir()}, (exported / "a.jpg").read_bytes()), ({"000000000001.jpg", "a.jpg"}, b"nested"))
        (src / "nested/a.jpg").unlink()
        with self.assertRaisesRegex(FileNotFoundError, "Missing unlabeled"): mpd.build_dataset(**opts, overwrite=True)
        data["images"][0]["file_name"] = "other/000000000001.jpg"; _write_json(train_ann, data); _write_jsonl(preds, [])
        with self.assertRaisesRegex(FileNotFoundError, "Missing real train"): mpd.build_dataset(**opts, overwrite=True)

    def test_guarded_export_recognizes_source_directory_aliases(self) -> None:
        src, dev, alias = self.root / "real", self.root / "dev", self.root / "alias"
        for p, b in ((src / "a.jpg", b"actual"), (src / "real/a.jpg", b"wrong"), (dev / "held.jpg", b"wrong")): _write_dummy_jpg(p).write_bytes(b)
        preds = _write_jsonl(self.root / "preds.jsonl", [_pred_rec("real/a.jpg", [])])
        self.addCleanup(os.chdir, Path.cwd()); os.chdir(self.root)
        roots = [dev / ".." / "real"]
        if os.name != "nt": alias.symlink_to(src, target_is_directory=True); roots.append(alias)
        for root in roots:
            with self.subTest(root=root):
                out = self.root / "out"
                mpd.build_dataset(predictions=[preds], output_dir=out, unlabeled_dir=root, keep_empty=True, forbidden_content_dirs=[dev], link_mode="copy", overwrite=True)
                self.assertEqual((out / "images/train/a.jpg").read_bytes(), b"actual")

    def test_guarded_paths_inside_image_root_use_the_declared_root(self) -> None:
        train_ann, train, _ = self._make_coco_train_and_val()
        dev = self.root / "dev"
        for p, b in ((dev / "held.jpg", b"held"), (train / "nested/a.jpg", b"held"), (train / "nested/nested/a.jpg", b"clean")): _write_dummy_jpg(p).write_bytes(b)
        preds = _write_jsonl(self.root / "preds.jsonl", [_pred_rec("nested/a.jpg", [])])
        opts = dict(predictions=[preds], output_dir=self.root / "out", forbidden_content_dirs=[dev], keep_empty=True, link_mode="none", exclude_val=True)
        self.addCleanup(os.chdir, Path.cwd()); os.chdir(train / "nested")
        result = mpd.build_dataset(**opts, unlabeled_dir=train)
        self.assertEqual((result["val_content_overlap_found"], result["pseudo_images"]), (1, 0))
        data = json.loads(train_ann.read_text()); data["images"][0]["file_name"] = "nested/a.jpg"; _write_json(train_ann, data)
        with self.assertRaisesRegex(ValueError, "real training data"): mpd.build_dataset(**opts, train_annotations=train_ann, train_images_dir=train, overwrite=True)
        os.chdir(train); data["images"][0]["file_name"] = "train2017/000000000001.jpg"; _write_json(train_ann, data)
        _write_jsonl(preds, [_pred_rec("old/coco/train2017/nested/a.jpg", [])])
        result = mpd.build_dataset(**opts, train_annotations=train_ann, train_images_dir=Path("."), unlabeled_dir=Path("."), overwrite=True)
        self.assertEqual((result["real_images"], result["val_content_overlap_found"]), (1, 1))

    def test_predictions_from_parent_source_do_not_double_the_parent_prefix(self) -> None:
        src, dev, out = self.root / "images", self.root / "dev", self.root / "out"
        for p, b in ((dev / "held.jpg", b"held"), (src / "a.jpg", b"held"), (self.root / "a.jpg", b"wrong sibling"), (src / "day/b.jpg", b"keep"), (self.root / "day/b.jpg", b"wrong subtree")):
            _write_dummy_jpg(p).write_bytes(b)
        preds = _write_jsonl(self.root / "preds.jsonl", [_pred_rec("../a.jpg", []), _pred_rec("../day/b.jpg", [])])
        self.addCleanup(os.chdir, Path.cwd()); os.chdir(src / "day")
        result = mpd.build_dataset(predictions=[preds], output_dir=out, unlabeled_dir=Path(".."), forbidden_content_dirs=[dev], keep_empty=True, exclude_val=True, link_mode="copy")
        self.assertEqual((result["val_content_overlap_found"], result["pseudo_images"], (out / "images/train/a.jpg").exists(), (out / "images/train/b.jpg").read_bytes()), (1, 1, False, b"keep"))

    def test_parent_component_cannot_relocate_a_missing_image(self) -> None:
        src, dev = self.root / "src", self.root / "dev"
        _write_dummy_jpg(src / "a.jpg"); _write_dummy_jpg(dev / "held.jpg").write_bytes(b"held"); (src / "sub").mkdir()
        preds = _write_jsonl(self.root / "preds.jsonl", [_pred_rec("missing/../a.jpg", [])])
        with self.assertRaisesRegex(FileNotFoundError, "Missing unlabeled"):
            mpd.build_dataset(predictions=[preds], output_dir=self.root / "out", forbidden_content_dirs=[dev], unlabeled_dir=src / "sub/..", link_mode="none")

    def test_teacher_rejects_invalid_content_options_before_prediction(self) -> None:
        dev, empty = self.root / "dev", self.root / "empty"
        _write_dummy_jpg(dev / "held.jpg"); empty.mkdir()
        base = ["--model", "m", "--source", str(empty), "--out-jsonl", "p.jsonl", "--dataset-out", "out"]
        train_ann, _, _ = self._make_coco_train_and_val()
        with patch.object(pl, "stream_predict") as predict, patch.dict(sys.modules, {"PIL": None}):
            for extra in ([], ["--dry-run"]):
                guarded = base + extra + ["--forbidden-content-dir", str(dev), "--link-mode", "none"]
                train = guarded + ["--train-annotations", str(train_ann)]
                for exc, pat, argv in (
                    (ValueError, "requires --forbidden-content-dir", base + extra + ["--forbidden-content-mode", "rgb"]),
                    (ValueError, "requires Pillow", base + extra + ["--forbidden-content-dir", str(dev), "--forbidden-content-mode", "rgb"]),
                    (ValueError, "no supported images", base + extra + ["--forbidden-content-dir", str(dev), str(empty)]),
                    (FileNotFoundError, "", base + extra + ["--forbidden-content-dir", str(self.root / "missing")]),
                    (ValueError, "requires --train-images-dir", train),
                ):
                    with self.assertRaisesRegex(exc, pat): pl.main(argv)
                for invalid in (self.root / "absent", train_ann):
                    with self.assertRaisesRegex(FileNotFoundError, "--train-images-dir"): pl.main(train + ["--train-images-dir", str(invalid)])
                    with self.assertRaisesRegex(FileNotFoundError, "--source"): pl.main(guarded + ["--source", str(invalid)])
            predict.assert_not_called()

    def test_rgb_compares_decoded_shape_and_pixels_across_encodings(self) -> None:
        try: from PIL import Image
        except ImportError: self.skipTest("RGB checks require Pillow")
        dev, src = self.root / "dev", self.root / "src"
        dev.mkdir(); src.mkdir()
        Image.new("RGB", (320, 240), "red").save(src / "000000000500.jpg")
        with Image.open(src / "000000000500.jpg") as dec: dec.save(dev / "351991.png")
        self.assertNotEqual((dev / "351991.png").stat().st_size, (src / "000000000500.jpg").stat().st_size)
        Image.new("RGB", (320, 240), "black").save(src / "000000000501.jpg")
        Image.new("RGB", (240, 320), "black").save(dev / "other.png")
        preds = _write_json(self.root / "preds.json", [coco_det(i, 1, [2, 3, 10, 10], 0.8) for i in (500, 501)])
        options = dict(predictions=[preds], output_dir=self.root / "out", fmt="coco", link_mode="none",
                       categories_path=_write_json(self.root / "cats.json", [{"id": 1, "name": "person"}]),
                       unlabeled_info=unlabeled_info(self.root), forbidden_content_dirs=[dev])
        with self.assertRaisesRegex(ValueError, "--unlabeled-dir"): mpd.build_dataset(**options)
        options.update(unlabeled_dir=src)
        self.assertEqual(mpd.build_dataset(**options)["pseudo_images"], 2)
        options.update(forbidden_content_mode="rgb", overwrite=True)
        with self.assertRaisesRegex(ValueError, "500.jpg matches .*351991.png"): mpd.build_dataset(**options)
        summary = mpd.build_dataset(**options, exclude_val=True)
        self.assertEqual((summary["val_content_overlap_found"], summary["pseudo_boxes"], summary["val_content_overlaps"]),
                         (1, 1, [{"file": "000000000500.jpg", "matched": str(dev / "351991.png")}]))
        self.assertEqual([im["id"] for im in json.loads((self.root / "out/annotations/instances_train.json").read_text())["images"]], [501])

    def test_coco_multi_shards_categories_required_collisions_and_missing_images(self) -> None:
        train_ann, train_imgs, val_ann = self._make_coco_train_and_val()
        unlab_info = unlabeled_info(self.root)
        shard1 = _write_json(self.root / "shard1.json", [coco_det(500, 1, [10, 20, 60, 80], 0.75)])
        shard2 = _write_json(self.root / "shard2.json", [coco_det(501, 3, [100, 40, 50, 50], 0.65)])
        with self.assertRaisesRegex(ValueError, "requires --train-annotations or --categories"):
            mpd.build_dataset(predictions=[shard1], output_dir=self.root / "no_cats", unlabeled_info=unlab_info, val_annotations=val_ann, link_mode="none")
        summary = mpd.build_dataset(predictions=[shard1, shard2], output_dir=self.root / "coco_merged", fmt="coco", min_conf=0.50,
                                    unlabeled_info=unlab_info, train_annotations=train_ann, train_images_dir=train_imgs, val_annotations=val_ann, link_mode="none")
        self.assertEqual((summary["pseudo_images"], summary["pseudo_boxes"]), (2, 2))
        with self.assertRaises(FileNotFoundError):
            mpd.build_dataset(predictions=[shard1], output_dir=self.root / "missing_img", fmt="yolo", min_conf=0.50,
                              unlabeled_info=unlab_info, unlabeled_dir=self.root / "unlabeled2017", train_annotations=train_ann, train_images_dir=train_imgs, val_annotations=val_ann, link_mode="copy")
        dup_jsonl = _write_jsonl(self.root / "dup.jsonl", [_pred_rec(str(self.root / f / "000000000300.jpg"), [jbox(0, 10, 10, 40, 40, 0.9)], width=100, height=100) for f in ("a", "b")])
        with self.assertRaisesRegex(ValueError, "Duplicate prediction basename"):
            mpd.build_dataset(predictions=[dup_jsonl], output_dir=self.root / "dup_out", val_annotations=val_ann, link_mode="none")
        for bad_px in (0.0, -1.0, float("nan")):
            with self.assertRaises(ValueError):
                mpd.build_dataset(predictions=[shard1], output_dir=self.root / "bad_px", min_box_px=bad_px, unlabeled_info=unlab_info, train_annotations=train_ann, val_annotations=val_ann, link_mode="none")

    def test_pseudo_label_builds_high_ap_command(self) -> None:
        cmd = pl.build_predict_command(pl.parse_args([
            "--model", "folo2-l.folo", "--source", "unlabeled2017", "--out-jsonl", "preds.jsonl", "--batch", "16",
            "--pyramid-sizes", "576,640,832,1152", "--refine-pyramid", "--tta-hflip", "--iou-alpha", "0.0", "--iou-rank-blend", "0.25", "--half",
        ]))
        for tok in ("--batch", "16", "--pyramid-sizes", "--refine-pyramid", "--tta-hflip", "--iou-alpha", "0.0", "--iou-rank-blend", "0.25", "--half"):
            self.assertIn(tok, cmd)
        self.assertNotIn("--tta-hflip", pl.build_predict_command(pl.parse_args(["--model", "m.folo", "--source", "s", "--out-jsonl", "o.jsonl"])))

    def test_min_active_conf_dual_threshold_yolo_coco_rounding_and_validation(self) -> None:
        train_ann, train_imgs, val_ann = self._make_coco_train_and_val()
        unlab = self.root / "unlabeled"
        im_mix = _write_dummy_jpg(unlab / "000000000100.jpg")
        im_ign_only = _write_dummy_jpg(unlab / "000000000101.jpg")
        im_empty = _write_dummy_jpg(unlab / "000000000102.jpg")
        im_round = _write_dummy_jpg(unlab / "000000000103.jpg")
        preds = _write_jsonl(self.root / "dual.jsonl", [
            _pred_rec(str(im_mix), [jbox(0, 10, 10, 50, 50, 0.80, "person"), jbox(1, 20, 20, 60, 60, 0.22, "car"), jbox(0, 5, 5, 25, 25, 0.05, "person")], width=100, height=100),
            _pred_rec(str(im_ign_only), [jbox(0, 10, 10, 40, 40, 0.25, "person"), jbox(1, 20, 20, 50, 50, 0.12, "car")], width=100, height=100),
            _pred_rec(str(im_empty), [jbox(0, 10, 10, 40, 40, 0.05, "person")], width=100, height=100),
            _pred_rec(str(im_round), [jbox(0, 10, 10, 40, 40, 0.2999999, "person")], width=100, height=100),
        ])
        base = dict(predictions=[preds], unlabeled_dir=unlab, val_annotations=val_ann,
                    train_annotations=train_ann, train_images_dir=train_imgs, link_mode="none")

        # Without min_active_conf, legacy summary keys stay unchanged.
        legacy = mpd.build_dataset(**base, output_dir=self.root / "legacy", min_conf=0.10, soft_scores=True)
        for key in ("min_active_conf", "pseudo_active_boxes", "pseudo_ignore_boxes", "dropped_no_active"):
            self.assertNotIn(key, legacy)

        # Dual-threshold YOLO: im_mix (1 active + 1 ignore) & im_round (0.2999999 -> 0.3 active) kept;
        # im_ign_only dropped as dropped_no_active; im_empty dropped as dropped_empty.
        yolo_out = self.root / "dual_yolo"
        ys = mpd.build_dataset(**base, output_dir=yolo_out, fmt="yolo", min_conf=0.10, min_active_conf=0.30, soft_scores=True)
        self.assertEqual((ys["pseudo_images"], ys["pseudo_boxes"], ys["pseudo_active_boxes"],
                          ys["pseudo_ignore_boxes"], ys["dropped_no_active"], ys["dropped_empty"], ys["min_active_conf"]),
                         (2, 3, 2, 1, 1, 1, 0.30))
        sidecar = {r["file"]: r["scores"] for r in (json.loads(ln) for ln in (yolo_out / "soft_scores.jsonl").read_text(encoding="utf-8").splitlines())}
        self.assertEqual(sidecar["000000000100.jpg"], [0.8, 0.22])
        self.assertEqual(sidecar["000000000103.jpg"], [0.3])
        self.assertNotIn("000000000101.jpg", sidecar)

        # Dual-threshold COCO matches exact active/ignore/drop counts and preserves ignore-band scores.
        coco_out = self.root / "dual_coco"
        cs = mpd.build_dataset(**base, output_dir=coco_out, fmt="coco", min_conf=0.10, min_active_conf=0.30, soft_scores=True)
        self.assertEqual((cs["pseudo_images"], cs["pseudo_boxes"], cs["pseudo_active_boxes"],
                          cs["pseudo_ignore_boxes"], cs["dropped_no_active"], cs["dropped_empty"]), (2, 3, 2, 1, 1, 1))
        coco_doc = json.loads((coco_out / "annotations/instances_train.json").read_text(encoding="utf-8"))
        pseudo_scores = sorted(a["score"] for a in coco_doc["annotations"] if a["is_pseudo"])
        self.assertEqual(pseudo_scores, [0.22, 0.3, 0.8])

        # --keep-empty retains both empty and ignore-only images while counting active/ignore boxes accurately.
        ks = mpd.build_dataset(**base, output_dir=self.root / "dual_keep_empty", min_conf=0.10,
                               min_active_conf=0.30, soft_scores=True, keep_empty=True)
        self.assertEqual((ks["pseudo_images"], ks["pseudo_boxes"], ks["pseudo_active_boxes"],
                          ks["pseudo_ignore_boxes"], ks["dropped_no_active"], ks["dropped_empty"]), (4, 5, 2, 3, 0, 0))

        # Validation failures in build_dataset and pseudo_label.main preflight (before stream_predict).
        for bad_kw, regex in (
            (dict(min_conf=0.10, min_active_conf=0.30, soft_scores=False), "requires --soft-scores"),
            (dict(min_conf=0.45, min_active_conf=0.30, soft_scores=True), "must be >= --min-conf"),
            (dict(min_conf=0.10, min_active_conf=1.2, soft_scores=True), "finite in \\[0, 1\\]"),
            (dict(min_conf=0.10, min_active_conf=float("nan"), soft_scores=True), "finite in \\[0, 1\\]"),
            (dict(min_conf=0.10, min_active_conf=True, soft_scores=True), "finite in \\[0, 1\\]"),
        ):
            with self.assertRaisesRegex(ValueError, regex):
                mpd.build_dataset(**base, output_dir=self.root / "bad", **bad_kw)

        pl_base = ["--model", "m", "--source", str(unlab), "--out-jsonl", str(self.root / "p.jsonl")]
        with patch.object(pl, "stream_predict") as predict:
            for extra in ([], ["--dry-run"]):
                with self.assertRaisesRegex(ValueError, "requires --dataset-out"):
                    pl.main(pl_base + extra + ["--min-active-conf", "0.30", "--min-conf", "0.10", "--soft-scores"])
                with self.assertRaisesRegex(ValueError, "requires --soft-scores"):
                    pl.main(pl_base + extra + ["--dataset-out", str(self.root / "d"), "--min-conf", "0.10", "--min-active-conf", "0.30"])
                with self.assertRaisesRegex(ValueError, "must be >= --min-conf"):
                    pl.main(pl_base + extra + ["--dataset-out", str(self.root / "d"), "--min-conf", "0.45", "--min-active-conf", "0.30", "--soft-scores"])
                with self.assertRaisesRegex(ValueError, "--predict-conf .* must be <= --min-conf"):
                    pl.main(pl_base + extra + ["--dataset-out", str(self.root / "d"), "--min-conf", "0.10", "--min-active-conf", "0.30", "--soft-scores"])
            predict.assert_not_called()
            # Valid dual-threshold CLI parsing and forwarding (with --predict-conf <= --min-conf).
            parsed = pl.parse_args(pl_base + ["--dataset-out", str(self.root / "d"), "--predict-conf", "0.10", "--min-conf", "0.10", "--min-active-conf", "0.30", "--soft-scores", "--dry-run"])
            self.assertEqual(mpd.dataset_options(parsed)["min_active_conf"], 0.30)
            self.assertEqual(pl.main(pl_base + ["--dataset-out", str(self.root / "d"), "--predict-conf", "0.10", "--min-conf", "0.10", "--min-active-conf", "0.30", "--soft-scores", "--dry-run"]), 0)
            self.assertEqual(mpd.dataset_options(mpd.parse_args(["--predictions", str(preds), "--output", str(self.root / "d"), "--min-conf", "0.10", "--min-active-conf", "0.30", "--soft-scores"]))["min_active_conf"], 0.30)


class TestFusionRefitters(unittest.TestCase):
    def test_train_rank_25_constants_27_rank_table_and_json(self) -> None:
        rng = np.random.default_rng(7)
        def fit(features):
            center, gain = train_rank.feature_stats(features == 27)
            rows = np.zeros((64, 3 + features), dtype="<f4")
            rows[:, :3], rows[:, 3:] = rng.uniform(0.0, 1.0, (64, 3)).astype("<f4"), rng.normal(0.0, 0.5, (64, features)).astype("<f4")
            return (*train_rank.train(rows, steps=4, batch=16, seed=11, center=center, gain=gain), center, gain)
        code25 = train_rank.compress(*fit(25))
        self.assertTrue("const INPUT: [[f32; 12]; 25]" in code25 and "const CENTER: [f32; 25]" in code25)
        fitted = fit(27)
        self.assertIn("pub(super) const TABLE: super::RankTable<27>", train_rank.compress(*fitted, as_table=True))
        doc27 = json.loads(train_rank.compress_json(*fitted))
        self.assertEqual((doc27["num_features"], len(doc27["input"])), (27, 27))

    def test_train_edges_box_size_guard_and_arg_validation(self) -> None:
        d = np.zeros((12, 8 + train_edges.width), dtype="<f4")
        for idx, (bw, bh) in enumerate([(64.0, 64.0), (400.0, 400.0), (200.0, 500.0)]):
            for side in range(4):
                w, span = (bw, bh) if side % 2 == 0 else (bh, bw)
                d[idx * 4 + side, [4, 5, 12, 13]] = [float(side), 0.7, np.log(w), np.log(span)]
        self.assertEqual(train_edges.filter_boxes(d, max_area_frac=0.30, imgsz=640.0).shape[0], 8)
        self.assertEqual(train_edges.filter_boxes(d, max_area_frac=0.30, max_box_side=300.0, imgsz=640.0).shape[0], 4)
        with self.assertRaises(ValueError): train_edges.filter_boxes(d, max_area_frac=0.001, imgsz=640.0)
        for args, kw in (((10, 0, 6), {}), ((0, 0, 16), {}), ((10, 0, 16), {"stop_step": 0})):
            with self.assertRaises(ValueError): train_edges.fit(Path("unused"), Path("unused"), *args, 48, 24, 0.0025, **kw)


if __name__ == "__main__":
    unittest.main()
