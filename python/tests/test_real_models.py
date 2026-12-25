"""Real published ``models-v2`` (``folo-n.folo``, ``folo-s.folo``) parity, tracking, export & soak tests.

Gated strictly on ``FOLO_REAL_CHECKPOINTS_DIR`` so CI runners without published checkpoints skip cleanly.
"""

from __future__ import annotations

import json
import subprocess
import unittest
from pathlib import Path
from typing import Any, Dict, List

import _helpers

import folo


def _load_golden_record(path: Path) -> Dict[str, Any]:
    lines = [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    return next(r for r in lines if "boxes" in r)


def _assert_boxes_match_golden(
    tc: unittest.TestCase,
    got: folo.PredictionResult,
    want_boxes: List[Dict[str, Any]],
    *,
    label: str,
) -> None:
    tc.assertEqual(len(got.boxes), len(want_boxes), f"{label}: box count mismatch")
    for idx, (a, b) in enumerate(zip(got.boxes, want_boxes)):
        tc.assertEqual(a.class_id, int(b["class"]), f"{label}[{idx}] class_id")
        if "name" in b:
            tc.assertEqual(a.class_name, str(b["name"]), f"{label}[{idx}] class_name")
        tc.assertAlmostEqual(a.conf, float(b["score"]), places=5, msg=f"{label}[{idx}] conf")
        tc.assertAlmostEqual(a.x1, float(b["x1"]), places=4, msg=f"{label}[{idx}] x1")
        tc.assertAlmostEqual(a.y1, float(b["y1"]), places=4, msg=f"{label}[{idx}] y1")
        tc.assertAlmostEqual(a.x2, float(b["x2"]), places=4, msg=f"{label}[{idx}] x2")
        tc.assertAlmostEqual(a.y2, float(b["y2"]), places=4, msg=f"{label}[{idx}] y2")


class TestRealPublishedModels(unittest.TestCase):
    def _require_assets(self) -> Path:
        d = _helpers.real_checkpoints_dir()
        if d is None:
            self.skipTest(
                "set FOLO_REAL_CHECKPOINTS_DIR to a directory with folo-n.folo, folo-s.folo, and coco_139_rgb.png"
            )
        return d

    def test_exact_box_parity_against_cli_and_golden_on_cpu_and_gpu(self) -> None:
        assets = self._require_assets()
        img_path = assets / "coco_139_rgb.png"
        cli = _helpers.find_folo_cli()
        has_gpu = any(d.kind == "gpu" for d in folo.devices().devices)

        for model_name, expected_family in (("folo-n", "folo"), ("folo-s", "folo2")):
            weights = assets / f"{model_name}.folo"

            # 1. CPU exact parity across fast / balanced / accurate
            with folo.Detector(weights, device="cpu", precision="f32") as det:
                self.assertEqual(det.info.family, expected_family)
                self.assertTrue(det.info.coco_fit)
                self.assertEqual(det.info.checkpoint_profile, "coco_o2m")
                self.assertEqual(len(det.classes), 80)

                for preset, golden_tag in (
                    ("fast", "fast"),
                    ("balanced", "default"),
                    ("accurate", "accurate"),
                ):
                    res = det.predict(img_path, preset=preset)
                    self.assertGreater(len(res), 0, f"{model_name} {preset} found zero boxes")
                    self.assertEqual(res.effective.preset, preset)
                    self.assertEqual(res.effective.refine_edges, preset == "accurate")

                    # Check against golden CLI expectation JSON if present
                    golden_path = assets / f"{model_name}-{golden_tag}-expect.json"
                    if golden_path.is_file():
                        golden = _load_golden_record(golden_path)
                        _assert_boxes_match_golden(
                            self, res, golden["boxes"], label=f"{model_name}/{preset}/golden"
                        )

                    # Check against live `folo predict --json` if CLI binary is present
                    if cli is not None:
                        proc = subprocess.run(
                            [
                                str(cli),
                                "predict",
                                "--model",
                                str(weights),
                                str(img_path),
                                "--device",
                                "cpu",
                                "--preset",
                                preset,
                                "--json",
                            ],
                            check=True,
                            capture_output=True,
                            text=True,
                        )
                        recs = [json.loads(ln) for ln in proc.stdout.splitlines() if ln.strip()]
                        cli_rec = next(r for r in recs if "boxes" in r)
                        _assert_boxes_match_golden(
                            self, res, cli_rec["boxes"], label=f"{model_name}/{preset}/cli"
                        )

                    # NumPy & PIL interop must match predict_file bit-for-bit on real COCO image!
                    if preset == "balanced":
                        try:
                            from PIL import Image as PilImage  # type: ignore[import-not-found]
                        except ImportError:
                            PilImage = None
                        if PilImage is not None:
                            pil_img = PilImage.open(img_path).convert("RGB")
                            res_pil = det.predict(pil_img, preset="balanced")
                            self.assertEqual(res_pil.boxes, res.boxes)
                            try:
                                import numpy as np  # type: ignore[import-not-found]
                            except ImportError:
                                np = None
                            if np is not None:
                                arr = np.asarray(pil_img, dtype=np.uint8)
                                res_np = det.predict(arr, preset="balanced")
                                self.assertEqual(res_np.boxes, res.boxes)
                                res_bgr = det.predict(
                                    np.ascontiguousarray(arr[:, :, ::-1]), preset="balanced", bgr=True
                                )
                                self.assertEqual(res_bgr.boxes, res.boxes)

                # Feed real detections into Tracker and verify stable track_id across repeated frames
                bal = det.predict(img_path, preset="balanced")
                with folo.Tracker() as trk:
                    t1 = trk.update(bal)
                    t2 = trk.update(bal)
                    self.assertEqual(len(t1), len(t2))
                    self.assertGreater(len(t1), 0)
                    self.assertEqual([b.track_id for b in t1], [b.track_id for b in t2])
                    self.assertTrue(all(b.hits == 2 for b in t2))

            # 2. GPU parity & profiling across fast / balanced / accurate when hardware GPU exists
            if has_gpu:
                with folo.Detector(weights, device="gpu:0", precision="f32") as gdet:
                    self.assertEqual(gdet.info.device, "gpu:0")
                    self.assertIsNotNone(gdet.info.adapter)
                    for preset, golden_tag in (
                        ("fast", "fast"),
                        ("balanced", "default"),
                        ("accurate", "accurate"),
                    ):
                        gres = gdet.predict(img_path, preset=preset)
                        self.assertGreaterEqual(len(gres), 10)
                        golden_path = assets / f"{model_name}-{golden_tag}-expect.json"
                        if golden_path.is_file():
                            golden = _load_golden_record(golden_path)
                            self.assertEqual(len(gres), len(golden["boxes"]))
                            self.assertEqual(gres[0].class_id, int(golden["boxes"][0]["class"]))
                            self.assertAlmostEqual(gres[0].conf, float(golden["boxes"][0]["score"]), delta=1e-2)
                            self.assertAlmostEqual(gres[0].x1, float(golden["boxes"][0]["x1"]), delta=2.0)

                    prof = gdet.profile(img_path, budget_ms=50.0, warmup=1, repeats=3)
                    self.assertEqual(prof.device, "gpu:0")
                    self.assertEqual(prof.checkpoint_profile, "coco_o2m")
                    self.assertEqual((prof.probe_width, prof.probe_height), (640, 426))
                    self.assertEqual(len(prof.presets), 3)
                    self.assertIn(prof.recommended, ("fast", "balanced", "accurate"))
                    for entry in prof.presets:
                        self.assertGreater(entry.fps, 0.0)
                        self.assertGreater(entry.mean_detections, 0.0)

    def test_real_export_preserves_coco_fit_and_200_call_soak(self) -> None:
        assets = self._require_assets()
        img_path = assets / "coco_139_rgb.png"
        tmp = _helpers.make_temp_dir("real-export-soak")
        try:
            for model_name in ("folo-n", "folo-s"):
                src = assets / f"{model_name}.folo"
                dst = tmp / f"{model_name}-f16.folo"
                exp = folo.export(src, "folo-f16", dst)
                self.assertTrue(exp.coco_fit, f"{model_name} folo.coco_fit must survive export")
                with folo.Detector(dst, device="cpu", precision="f32") as reloaded:
                    self.assertTrue(reloaded.info.coco_fit)
                    self.assertEqual(reloaded.info.checkpoint_profile, "coco_o2m")

            # 200-call memory-lifecycle soak test on real folo-n.folo (GPU if available, else CPU at 320px)
            has_gpu = any(d.kind == "gpu" for d in folo.devices().devices)
            dev = "gpu:0" if has_gpu else "cpu"
            imgsz = 640 if has_gpu else 320
            with folo.Detector(assets / "folo-n.folo", device=dev, precision="f32") as det, folo.Tracker() as trk:
                raw_img = _helpers.synthetic_rgb_bytes(320, 240)
                for i in range(200):
                    if i % 20 == 0:
                        res = det.predict(img_path, preset="fast", imgsz=imgsz)
                    else:
                        res = det.predict((raw_img, 320, 240, 3), preset="fast", imgsz=imgsz)
                    trk.update(res)
                    if i % 50 == 49:
                        trk.reset()
        finally:
            _helpers.remove_temp_dir(tmp)


if __name__ == "__main__":
    unittest.main()
