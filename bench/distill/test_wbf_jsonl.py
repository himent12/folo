"""Unit and integration tests for JSONL WBF (`wbf_jsonl.py`, `wbf_ensemble.py`) and `pseudo_label.py` flags."""

from __future__ import annotations

import contextlib, io, json, random, sys, unittest
from pathlib import Path

DISTILL_DIR = Path(__file__).resolve().parent
sys.path[:0] = [str(DISTILL_DIR), str(DISTILL_DIR.parent)]
from _test_support import run_script  # noqa: E402
import pseudo_label as pl  # noqa: E402
import wbf_ensemble as wbf  # noqa: E402
import wbf_jsonl  # noqa: E402
from pseudo_fixtures import (  # noqa: E402
    WbfCase, _pred_rec, _write_dummy_jpg, _write_json, _write_jsonl, coco_det, jbox, teacher_detections,
)


class TestPseudoLabelFlags(unittest.TestCase):
    BASE = ["--model", "folo2-l.folo", "--source", "unlabeled2017", "--out-jsonl", "preds.jsonl"]

    def test_backward_compatible_dry_run_and_new_flag_forwarding(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            self.assertEqual(pl.main([*self.BASE, "--dry-run"]), 0)
        doc = json.loads(buf.getvalue())
        self.assertEqual(set(doc), {"command"})
        self.assertNotIn("--rank-table", doc["command"])
        self.assertNotIn("--edge-max-area-frac", doc["command"])

        cmd_rt = pl.build_predict_command(pl.parse_args([*self.BASE, "--rank-table", "tables/rank_27.json"]))
        self.assertEqual(cmd_rt[cmd_rt.index("--rank-table") + 1], str(Path("tables/rank_27.json")))

        for frac_str in ("0.25", "1.0"):
            cmd = pl.build_predict_command(pl.parse_args([*self.BASE, "--refine-edges", "--edge-max-area-frac", frac_str, "--rank-table", "rank.json"]))
            self.assertIn("--refine-edges", cmd)
            self.assertIn("--rank-table", cmd)
            self.assertEqual(cmd[cmd.index("--edge-max-area-frac") + 1], str(float(frac_str)))

    def test_rank_table_and_edge_max_area_frac_validation_errors(self) -> None:
        base = ["--model", "m.folo", "--source", "imgs", "--out-jsonl", "o.jsonl"]
        for bad_score in ("none", "elc", "dfl-cgr", "dfl-loop"):
            with self.assertRaisesRegex(ValueError, "--rank-table requires --score dfl-rank"):
                pl.build_predict_command(pl.parse_args([*base, "--score", bad_score, "--rank-table", "rank.json"]))

        proc = run_script(DISTILL_DIR / "pseudo_label.py", *base, "--score", "none", "--rank-table", "rank.json", "--dry-run")
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("--rank-table requires --score dfl-rank", proc.stderr)

        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            pl.parse_args([*base, "--rank-table", ""])

        for extra, pat in (
            (["--edge-max-area-frac", "0.25"], "--edge-max-area-frac requires --refine-edges"),
            (["--refine-edges", "--pyramid-sizes", "576,640,832,1152", "--edge-max-area-frac", "0.25"], "conflicts with --pyramid-sizes"),
        ):
            with self.assertRaisesRegex(ValueError, pat):
                pl.build_predict_command(pl.parse_args([*base, *extra]))

        for bad_frac in (0.0, -0.1, 1.0001, float("nan"), float("inf"), float("-inf"), True):
            args_bad = pl.parse_args([*base, "--refine-edges"])
            args_bad.edge_max_area_frac = bad_frac
            with self.subTest(bad_frac=bad_frac), self.assertRaisesRegex(ValueError, "--edge-max-area-frac must be finite"):
                pl.build_predict_command(args_bad)


class TestWbfJsonl(WbfCase):
    prefix = "folo-wbf-jsonl-"

    def test_format_auto_detection_explicit_modes_and_mixed_rejection(self) -> None:
        coco_p = _write_json(self.root / "m0.json", [coco_det(1, 1, [10.0, 20.0, 40.0, 40.0], 0.9)])
        jsonl_p = _write_jsonl(self.root / "m1.jsonl", [
            {"event": "profile", "profile": {}},
            _pred_rec("/data/000000000001.jpg", [jbox(0, 10.0, 20.0, 50.0, 60.0, 0.9, "person")]),
            {"event": "done", "images": 1},
        ])
        jsonl_dot_json = _write_jsonl(self.root / "m2.json", [_pred_rec("/data/000000000001.jpg", [jbox(0, 12.0, 22.0, 52.0, 62.0, 0.8, "person")])])
        empty_jsonl, empty_json = self.root / "empty.jsonl", self.root / "empty.json"
        empty_jsonl.write_text("", encoding="utf-8"); empty_json.write_text("", encoding="utf-8")
        bad_dict = _write_json(self.root / "annotations.json", {"images": [], "annotations": []})

        self.assertEqual((wbf.detect_input_format(coco_p), wbf.detect_input_format(jsonl_p),
                          wbf.detect_input_format(jsonl_dot_json), wbf.detect_input_format(empty_jsonl)),
                         ("coco", "jsonl", "jsonl", "jsonl"))
        self.assertEqual(wbf.resolve_input_format([jsonl_p, jsonl_dot_json], "auto"), "jsonl")
        self.assertEqual(wbf.resolve_input_format([coco_p], "auto"), "coco")

        with self.assertRaisesRegex(ValueError, "Mixed input formats"):
            wbf.fuse_files([coco_p, jsonl_p], self.root / "mixed.out")
        with self.assertRaisesRegex(ValueError, "Unrecognized prediction file format"):
            wbf.detect_input_format(bad_dict)
        with self.assertRaisesRegex(ValueError, "Cannot auto-detect format of empty file"):
            wbf.detect_input_format(empty_json)
        for inp, fmt, out_n in (([jsonl_p], "coco", "bad_coco.json"), ([coco_p], "jsonl", "bad_jsonl.jsonl")):
            with self.assertRaises(ValueError):
                wbf.fuse_files(inp, self.root / out_n, input_format=fmt)
        with self.assertRaisesRegex(ValueError, "--input-format"):
            wbf.fuse_files([coco_p], self.root / "bad_fmt.json", input_format="xml")

        self.assertEqual(wbf.fuse_files([coco_p], self.root / "out_coco.json")["format"], "coco")
        jsum = wbf.fuse_files([jsonl_p, jsonl_dot_json], self.root / "out_jsonl.jsonl")
        self.assertEqual((jsum["format"], jsum["fused_boxes"]), ("jsonl", 1))
        esum = wbf.fuse_files([empty_jsonl], self.root / "out_empty.jsonl", input_format="jsonl")
        self.assertEqual((esum["format"], esum["images"], (self.root / "out_empty.jsonl").read_text(encoding="utf-8")), ("jsonl", 0, ""))

    def test_exact_numerical_parity_between_coco_and_jsonl_across_backends_and_conf_types(self) -> None:
        rng = random.Random(2026)
        coco_models: list[list[dict[str, object]]] = [[], [], []]
        jsonl_boxes: list[dict[int, list[dict[str, object]]]] = [{}, {}, {}]
        class_names = {0: "person", 1: "car", 2: "dog"}
        for img_id in (10, 25):
            for m in range(3):
                jsonl_boxes[m][img_id] = []
            for obj_i in range(14 if img_id == 10 else 5):
                cls_id = 0 if img_id == 10 and obj_i < 12 else (obj_i % 3)
                x, y, bw, bh = round(rng.uniform(20, 480), 3), round(rng.uniform(20, 340), 3), round(rng.uniform(25, 90), 3), round(rng.uniform(25, 90), 3)
                for m in range(3):
                    if rng.random() < 0.85:
                        x1, y1 = x + round(rng.uniform(-5, 5), 3), y + round(rng.uniform(-5, 5), 3)
                        w, h = max(5.0, bw + round(rng.uniform(-3, 3), 3)), max(5.0, bh + round(rng.uniform(-3, 3), 3))
                        score = round(rng.uniform(0.01, 0.99), 4)
                        coco_models[m].append(coco_det(img_id, cls_id, [x1, y1, w, h], score))
                        jsonl_boxes[m][img_id].append(jbox(cls_id, x1, y1, x1 + w, y1 + h, score, class_names[cls_id] if m == 0 else None))
        jsonl_models = [[_pred_rec(f"/mnt/t{m}/{i:012d}.jpg", jsonl_boxes[m][i]) for i in (10, 25)] for m in range(3)]

        keys = ("input_boxes_per_model", "kept_boxes_per_model", "skipped_low_score_boxes", "total_clusters",
                "multi_model_clusters", "dropped_min_models", "fused_boxes", "consensus_boxes",
                "full_consensus_boxes", "consensus_rate", "fused_consensus_rate", "mean_models_per_box")
        for use_numpy in ([False, None] + ([True] if wbf._np is not None else [])):
            for conf_type in wbf.CONF_TYPES:
                for min_models in (1, 2):
                    opts = dict(weights=[1.5, 1.2, 1.0], iou_thr=0.55, skip_box_thr=0.05, conf_type=conf_type, min_models=min_models, use_numpy=use_numpy)
                    cf, cs = wbf.fuse_detections(coco_models, **opts)
                    jf, js = wbf.fuse_jsonl_records(jsonl_models, **opts)
                    self.assertEqual((cs["format"], js["format"], cs["backend"]), ("coco", "jsonl", js["backend"]))
                    for k in keys:
                        self.assertEqual(cs[k], js[k], f"mismatch on {k}")
                    flat = [(int(Path(r["file"]).stem), b["class"], b["x1"], b["y1"], b["x2"] - b["x1"], b["y2"] - b["y1"], b["score"])
                            for r in jf for b in r["boxes"]]
                    for r in jf:
                        for b in r["boxes"]:
                            self.assertEqual(b["name"], class_names[b["class"]])
                    self.assertEqual(len(flat), len(cf))
                    for c_det, jt in zip(cf, flat):
                        self.assertEqual((c_det["image_id"], c_det["category_id"]), jt[:2])
                        self._assert_box_close([*c_det["bbox"], c_det["score"]], list(jt[2:]))

    def test_mount_prefix_reconciliation_class_names_empty_images_and_conflict_rejection(self) -> None:
        t0 = [_pred_rec("/mnt/colab/unlabeled2017/000000000200.jpg", [jbox(0, 10, 10, 110, 110, 0.9, "person"), jbox(5, 200, 10, 260, 70, 0.8)]),
              _pred_rec("/shared/000000000100.jpg", [jbox(0, 10, 10, 50, 50, 0.85)], width=320, height=240)]
        t1 = [_pred_rec(r"D:\datasets\unlabeled2017\000000000200.jpg", [jbox(0, 14, 12, 114, 112, 0.7), jbox(5, 202, 12, 262, 72, 0.6)]),
              _pred_rec("/shared/000000000100.jpg", [], width=320, height=240)]
        fused, summary = wbf_jsonl.fuse_jsonl_records([t0, t1], min_models=2, conf_type="avg")
        self.assertEqual([r["file"] for r in fused], ["/shared/000000000100.jpg", "000000000200.jpg"])
        self.assertEqual((summary["images"], summary["images_with_boxes"], summary["empty_images"], fused[0]["boxes"]), (2, 1, 1, []))
        by_cls = {b["class"]: b for b in fused[1]["boxes"]}
        self.assertEqual((len(by_cls), by_cls[0]["name"]), (2, "person"))
        self.assertNotIn("name", by_cls[5])

        for recs, pat in (
            ([[_pred_rec("/a/000000000500.jpg", []), _pred_rec("/b/000000000500.jpg", [])]], "conflicting/duplicate image basename"),
            ([[_pred_rec("/a/Scene01.JPG", []), _pred_rec("/b/scene01.jpg", [])]], "conflicting/duplicate image basename"),
            ([[_pred_rec("/a/000000000500.jpg", [], width=640, height=480)], [_pred_rec("/b/000000000500.jpg", [], width=800, height=600)]], "Mismatched image dimensions"),
            ([[_pred_rec("/a/1.jpg", [jbox(0, 0, 0, 10, 10, 0.9, "person")])], [_pred_rec("/a/1.jpg", [jbox(0, 0, 0, 10, 10, 0.9, "car")])]], "Conflicting class name"),
        ):
            with self.assertRaisesRegex(ValueError, pat):
                wbf.fuse_jsonl_records(recs)

    def test_strict_validation_rejects_malformed_records_and_boxes(self) -> None:
        bad_boxes = [
            jbox(-1, 0, 0, 10, 10, 0.9), jbox(True, 0, 0, 10, 10, 0.9), jbox(0.0, 0, 0, 10, 10, 0.9),
            jbox(0, 180.0, 0.0, 100.0, 10.0, 0.9), jbox(0, 180.0, 0.0, 100.0, 0.0, 0.9), jbox(0, 20, 0, 10, 10, 0.9),
            jbox(0, 0, 10, 10, 5, 0.01), jbox(0, float("nan"), 0, 10, 10, 0.9), jbox(0, 0, 0, float("inf"), 10, 0.9),
            jbox(0, 0, 0, 1e200, 1e200, 0.9), jbox(0, 100.0, 0.0, 180.0, 0.0, 1.5), jbox(-1, 100.0, 0.0, 180.0, 0.0, 0.5),
            jbox(0, 0, 0, 10, 10, -0.01), jbox(0, 0, 0, 10, 10, 1.01), jbox(0, 0, 0, 10, 10, float("nan")),
            jbox(0, 0, 0, 10, 10, True), jbox(0, 0, 0, 10, 10, 0.9, ""), {"class": 0, "x1": 0, "y1": 0, "x2": 10, "y2": 10},
        ]
        for box in bad_boxes:
            with self.subTest(box=box), self.assertRaises(ValueError):
                wbf.fuse_jsonl_records([[_pred_rec("/a/1.jpg", [box])]])

        im100 = {"width": 100, "height": 100}
        bad_records: list[object] = [
            {"event": ev, "file": "/a/1.jpg", "image": im100, "boxes": []} for ev in ("unknown", ["prediction"], {"k": "v"})
        ] + [
            {"event": "prediction", "file": fn, "image": im100, "boxes": []} for fn in ("", "/a/dir/", "/data/   ")
        ] + [
            {"event": "prediction", "file": "/a/1.jpg", "image": im, "boxes": []}
            for im in ({"width": 0, "height": 100}, {"width": 100, "height": -5}, {"width": True, "height": 100})
        ] + [
            {"event": "prediction", "file": "/a/1.jpg", "image": im100, "boxes": "bad"},
            {"event": "prediction", "file": "/a/1.jpg", "boxes": []},
        ]
        for rec in bad_records:
            with self.subTest(rec=rec), self.assertRaises(ValueError):
                wbf.fuse_jsonl_records([[rec]])  # type: ignore[list-item]

        bad_ev_file = _write_jsonl(self.root / "bad_ev.jsonl", [{"event": ["prediction"], "file": "/a/1.jpg"}])
        with self.assertRaises(ValueError):
            wbf.detect_input_format(bad_ev_file)
        with self.assertRaises(ValueError):
            wbf.load_jsonl_predictions(bad_ev_file)

    def test_zero_area_clipped_boxes_bom_and_unicode_digit_stems(self) -> None:
        t0 = [_pred_rec("/data/000000000010.jpg", [jbox(0, 100.0, 0.0, 180.0, 0.0, 0.85, "person"), jbox(0, 10.0, 20.0, 110.0, 120.0, 0.8, "person")]),
              _pred_rec("/data/000000000011.jpg", [jbox(0, 0.0, 10.0, 0.0, 50.0, 0.01, "person")])]
        t1 = [_pred_rec("/data/000000000010.jpg", [jbox(0, 20.0, 30.0, 120.0, 130.0, 0.6, "person")]),
              _pred_rec("/data/000000000011.jpg", [])]
        fused, summary = wbf.fuse_jsonl_records([t0, t1], conf_type="avg")
        self.assertEqual((summary["skipped_zero_area_boxes"], summary["skipped_low_score_boxes"], summary["images"],
                          summary["images_with_boxes"], summary["empty_images"], summary["fused_boxes"],
                          len(fused[0]["boxes"]), fused[1]["boxes"]), (2, 0, 2, 1, 1, 1, 1, []))

        val_ann = _write_json(self.root / "val_zero.json", {"images": [{"id": 999, "file_name": "000000000999.jpg", "width": 640, "height": 480}], "annotations": []})
        with self.assertRaisesRegex(ValueError, "val2017 leakage detected"):
            wbf.fuse_jsonl_records([[_pred_rec("/data/000000000999.jpg", [jbox(0, 100.0, 0.0, 180.0, 0.0, 0.5)])]], val_annotations=val_ann)

        records = [[_pred_rec("/data/\u00b2.jpg", [jbox(0, 10.0, 10.0, 50.0, 50.0, 0.9)])]]
        uni_fused, uni_sum = wbf.fuse_jsonl_records(records, val_annotations=val_ann)
        self.assertEqual((uni_sum["val_overlap_images"], len(uni_fused), uni_fused[0]["file"]), (0, 1, "/data/\u00b2.jpg"))
        blocklist = self.root / "forbidden.txt"
        blocklist.write_text("\u00b2.jpg\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "val2017 leakage detected"):
            wbf.fuse_jsonl_records(records, forbidden_ids_path=blocklist)
        filtered, summary = wbf.fuse_jsonl_records(records, forbidden_ids_path=blocklist, exclude_val=True)
        self.assertEqual((filtered, summary["val_overlap_images"]), ([], 1))

        bom_jsonl, bom_coco = self.root / "bom.jsonl", self.root / "bom.json"
        bom_jsonl.write_bytes(("\ufeff   " + json.dumps(_pred_rec("/data/1.jpg", [jbox(0, 10, 10, 50, 50, 0.9)])) + "\n").encode("utf-8"))
        bom_coco.write_bytes('\ufeff   [{"image_id": 1, "category_id": 1, "bbox": [10, 10, 40, 40], "score": 0.9}]\n'.encode("utf-8"))
        self.assertEqual((wbf.detect_input_format(bom_jsonl), wbf.detect_input_format(bom_coco)), ("jsonl", "coco"))
        bj, bc = wbf.fuse_files([bom_jsonl], self.root / "bom_out.jsonl"), wbf.fuse_files([bom_coco], self.root / "bom_out.json")
        self.assertEqual((bj["format"], bj["fused_boxes"], bc["format"], bc["fused_boxes"]), ("jsonl", 1, "coco", 1))

    def test_val2017_leakage_guard_fail_closed_and_exclude_val(self) -> None:
        val_ann = _write_json(self.root / "instances_val2017.json", {
            "images": [{"id": 999, "file_name": "000000000999.jpg", "width": 200, "height": 200},
                       {"id": 42, "file_name": "custom_val_scene.jpg", "width": 200, "height": 200}],
            "annotations": [], "categories": [{"id": 1, "name": "person"}],
        })
        val_dir = self.root / "val2017"
        _write_dummy_jpg(val_dir / "000000000888.jpg")
        forb_txt = self.root / "forbidden.txt"
        forb_txt.write_text("777\nblocked_frame.png\n", encoding="utf-8")

        box_ok, box_low = jbox(0, 10, 10, 50, 50, 0.9, "person"), jbox(0, 10, 10, 50, 50, 0.01, "person")
        m0_path = _write_jsonl(self.root / "m0.jsonl", [_pred_rec("/data/999.jpg", [box_ok]), _pred_rec("/data/custom_val_scene.jpg", []), _pred_rec("/data/000000000500.jpg", [box_ok])])
        m1_path = _write_jsonl(self.root / "m1.jsonl", [_pred_rec("/data/000000000888.jpg", [box_low]), _pred_rec("/data/000000000777.jpg", [box_ok]), _pred_rec("/data/blocked_frame.jpg", [box_ok]), _pred_rec("/data/000000000500.jpg", [box_ok])])
        out_fail = self.root / "should_not_exist.jsonl"

        self._check_leakage([m0_path, m1_path], out_fail, val_annotations=val_ann, val_images_dir=val_dir, forbidden_ids_path=forb_txt)

        vp0 = _write_jsonl(self.root / "vp0.jsonl", [_pred_rec("/unlabeled/000000000333.jpg", [box_ok])])
        vp1 = _write_jsonl(self.root / "vp1.jsonl", [_pred_rec("/coco/val2017/000000000333.jpg", [box_ok])])
        with self.assertRaisesRegex(ValueError, "val2017 leakage detected"):
            wbf.fuse_files([vp0, vp1], out_fail, val_annotations=val_ann)

        out_clean = self.root / "clean.jsonl"
        out_clean.write_text('{"stale":true}\n', encoding="utf-8")
        summary = wbf.fuse_files([m0_path, m1_path], out_clean, val_annotations=val_ann, val_images_dir=val_dir, forbidden_ids_path=forb_txt, exclude_val=True)
        self.assertEqual((summary["format"], summary["val_overlap_images"], summary["val_overlap_boxes"], summary["images"], summary["fused_boxes"]), ("jsonl", 5, 4, 1, 1))
        self.assertEqual([r["file"] for r in wbf.load_jsonl_predictions(out_clean)], ["/data/000000000500.jpg"])
        self.assertEqual([p.name for p in out_clean.parent.iterdir() if p.name.startswith(".clean.jsonl.")], [])

    def test_end_to_end_cli_jsonl_wbf_to_make_pseudo_dataset_soft_scores(self) -> None:
        inputs, classes = [], {1: (0, "person"), 3: (1, "car")}
        for node, (name, dets) in enumerate(teacher_detections().items()):
            mount, boxes = f"/mnt/node{node}/unlabeled2017", {500: [], 501: []}
            for d in dets:
                cls, label = classes[d["category_id"]]
                x, y, w, h = d["bbox"]
                boxes[d["image_id"]].append(jbox(cls, x, y, x + w, y + h, d["score"], label))
            recs = [_pred_rec(f"{mount}/{img:012d}.jpg", preds, width=320, height=240) for img, preds in boxes.items()]
            if node == 0:
                recs.append({"event": "error", "file": f"{mount}/corrupt.jpg", "error": {"code": "image_decode_failed"}})
            recs.append({"event": "done", "images": 2, "failed": int(node == 0), "boxes": len(dets)})
            inputs.append(_write_jsonl(self.root / f"{name}.jsonl", recs))

        summary, coco_doc, yolo_out = self._check_round_trip(inputs, self.root / "fused_jsonl" / "unlabeled2017_wbf.jsonl")
        self.assertEqual((summary["format"], summary["images"], summary["images_with_boxes"], summary["empty_images"]), ("jsonl", 2, 1, 1))
        sidecar_rows = [json.loads(ln) for ln in (yolo_out / "soft_scores.jsonl").read_text(encoding="utf-8").splitlines()]
        self.assertEqual((len(sidecar_rows), sidecar_rows[1]["file"], len(sidecar_rows[1]["scores"])), (2, "000000000500.jpg", 2))
        self.assertTrue(all(0.50 <= s <= 1.0 for s in sidecar_rows[1]["scores"]))
        pseudo_anns = [a for a in coco_doc["annotations"] if a["is_pseudo"]]
        self.assertEqual(len(pseudo_anns), 2)
        self.assertTrue(all("score" in a and 0.50 <= a["score"] <= 1.0 for a in pseudo_anns))

    def test_subprocess_cli_jsonl_direct_api_zero_score_and_done_only(self) -> None:
        j0 = _write_jsonl(self.root / "sub0.jsonl", [_pred_rec("/a/000000000001.jpg", [jbox(0, 10.0, 10.0, 50.0, 50.0, 0.0)])])
        j1 = _write_jsonl(self.root / "sub1.jsonl", [_pred_rec("/b/000000000001.jpg", [jbox(0, 12.0, 12.0, 52.0, 52.0, 0.0)])])
        sub_out = self.root / "sub_fused.jsonl"
        proc = run_script(DISTILL_DIR / "wbf_ensemble.py", "--inputs", str(j0), str(j1), "--weights", "3.0,1.0", "--skip-box-thr", "0.0", "--output", str(sub_out))
        self.assertEqual(proc.returncode, 0, proc.stderr)
        sub_sum = json.loads(proc.stdout)
        self.assertEqual((sub_sum["format"], sub_sum["fused_boxes"]), ("jsonl", 1))
        recs = wbf.load_jsonl_predictions(sub_out)
        self.assertEqual((recs[0]["file"], recs[0]["boxes"][0]["score"]), ("000000000001.jpg", 0.0))
        self.assertAlmostEqual(recs[0]["boxes"][0]["x1"], 10.5, places=12)

        done_only, done_out = _write_jsonl(self.root / "done_only.jsonl", [{"event": "done", "images": 0}]), self.root / "done_fused.jsonl"
        done_sum = wbf_jsonl.fuse_jsonl_files([done_only], done_out)
        self.assertEqual((done_sum["format"], done_sum["images"], done_sum["fused_boxes"], done_out.read_text(encoding="utf-8")), ("jsonl", 0, 0, ""))

        coco_p = _write_json(self.root / "sub_coco.json", [])
        bad_proc = run_script(DISTILL_DIR / "wbf_ensemble.py", "--inputs", str(j0), str(coco_p), "--output", str(self.root / "should_fail.jsonl"))
        self.assertNotEqual(bad_proc.returncode, 0)
        self.assertIn("Mixed input formats", bad_proc.stderr)


if __name__ == "__main__":
    unittest.main()
