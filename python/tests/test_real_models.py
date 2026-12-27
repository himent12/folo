"""Real published ``models-v2`` (``folo-n.folo``, ``folo-s.folo``) parity, tracking, export & soak tests.

Gated strictly on ``FOLO_REAL_CHECKPOINTS_DIR`` so CI runners without published checkpoints skip cleanly.
"""

from __future__ import annotations

import unittest
from pathlib import Path

import _helpers
import folo

_PRESETS = (("fast", "fast"), ("balanced", "default"), ("accurate", "accurate"))


class TestRealPublishedModels(unittest.TestCase):
    def _require_assets(self) -> Path:
        if (d := _helpers.real_checkpoints_dir()) is None:
            self.skipTest("set FOLO_REAL_CHECKPOINTS_DIR to a directory with folo-n.folo, folo-s.folo, and coco_139_rgb.png")
        return d

    def test_exact_box_parity_against_cli_and_golden_on_cpu_and_gpu(self) -> None:
        assets = self._require_assets()
        img_path, cli = assets / "coco_139_rgb.png", _helpers.find_folo_cli()
        has_gpu = any(d.kind == "gpu" for d in folo.devices().devices)

        for model_name, expected_family in (("folo-n", "folo"), ("folo-s", "folo2")):
            weights = assets / f"{model_name}.folo"
            with folo.Detector(weights, device="cpu", precision="f32") as det:
                self.assertEqual((det.info.family, det.info.coco_fit, det.info.checkpoint_profile, len(det.classes)),
                                 (expected_family, True, "coco_o2m", 80))
                for preset, golden_tag in _PRESETS:
                    res = det.predict(img_path, preset=preset)
                    self.assertGreater(len(res), 0, f"{model_name} {preset} found zero boxes")
                    self.assertEqual((res.effective.preset, res.effective.refine_edges), (preset, preset == "accurate"))
                    if (gp := assets / f"{model_name}-{golden_tag}-expect.json").is_file():
                        _helpers.assert_boxes_match_json(self, res.boxes, _helpers.prediction_boxes(gp.read_text("utf-8")), label=f"{model_name}/{preset}/golden")
                    if cli is not None:
                        _helpers.assert_boxes_match_json(self, res.boxes, _helpers.cli_boxes(cli, weights, img_path, preset), label=f"{model_name}/{preset}/cli")
                    if preset == "balanced" and (PilImage := _helpers.optional_import("PIL.Image")) is not None:
                        pil_img = PilImage.open(img_path).convert("RGB")
                        self.assertEqual(det.predict(pil_img, preset="balanced").boxes, res.boxes)
                        if (np := _helpers.optional_import("numpy")) is not None:
                            arr = np.asarray(pil_img, dtype=np.uint8)
                            self.assertEqual(det.predict(arr, preset="balanced").boxes, res.boxes)
                            self.assertEqual(det.predict(np.ascontiguousarray(arr[:, :, ::-1]), preset="balanced", bgr=True).boxes, res.boxes)

                bal = det.predict(img_path, preset="balanced")
                with folo.Tracker() as trk:
                    t1, t2 = trk.update(bal), trk.update(bal)
                    self.assertTrue(len(t1) == len(t2) > 0 and [b.track_id for b in t1] == [b.track_id for b in t2] and all(b.hits == 2 for b in t2))

            if has_gpu:
                with folo.Detector(weights, device="gpu:0", precision="f32") as gdet:
                    self.assertEqual(gdet.info.device, "gpu:0")
                    self.assertIsNotNone(gdet.info.adapter)
                    for preset, golden_tag in _PRESETS:
                        gres = gdet.predict(img_path, preset=preset)
                        self.assertGreaterEqual(len(gres), 10)
                        if (gp := assets / f"{model_name}-{golden_tag}-expect.json").is_file():
                            golden = _helpers.prediction_boxes(gp.read_text("utf-8"))
                            self.assertEqual((len(gres), gres[0].class_id), (len(golden), int(golden[0]["class"])))
                            self.assertAlmostEqual(gres[0].conf, float(golden[0]["score"]), delta=1e-2)
                            self.assertAlmostEqual(gres[0].x1, float(golden[0]["x1"]), delta=2.0)
                    prof = gdet.profile(img_path, budget_ms=50.0, warmup=1, repeats=3)
                    self.assertEqual((prof.device, prof.checkpoint_profile, prof.probe_width, prof.probe_height, len(prof.presets)),
                                     ("gpu:0", "coco_o2m", 640, 426, 3))
                    self.assertIn(prof.recommended, ("fast", "balanced", "accurate"))
                    self.assertTrue(all(e.fps > 0.0 and e.mean_detections > 0.0 for e in prof.presets))

    def test_real_export_preserves_coco_fit_and_200_call_soak(self) -> None:
        assets = self._require_assets()
        img_path, tmp = assets / "coco_139_rgb.png", _helpers.make_temp_dir("real-export-soak")
        self.addCleanup(_helpers.remove_temp_dir, tmp)
        for model_name in ("folo-n", "folo-s"):
            dst = tmp / f"{model_name}-f16.folo"
            self.assertTrue(folo.export(assets / f"{model_name}.folo", "folo-f16", dst).coco_fit)
            with folo.Detector(dst, device="cpu", precision="f32") as reloaded:
                self.assertEqual((reloaded.info.coco_fit, reloaded.info.checkpoint_profile), (True, "coco_o2m"))
        dev, imgsz = ("gpu:0", 640) if any(d.kind == "gpu" for d in folo.devices().devices) else ("cpu", 320)
        with folo.Detector(assets / "folo-n.folo", device=dev, precision="f32") as det, folo.Tracker() as trk:
            raw_img = _helpers.synthetic_rgb_bytes(320, 240)
            for i in range(200):
                trk.update(det.predict(img_path if i % 20 == 0 else (raw_img, 320, 240, 3), preset="fast", imgsz=imgsz))
                if i % 50 == 49:
                    trk.reset()


if __name__ == "__main__":
    unittest.main()
