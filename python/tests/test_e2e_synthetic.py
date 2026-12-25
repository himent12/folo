"""End-to-end Python SDK tests on a tiny synthetic checkpoint (runs in CI without downloaded weights)."""

from __future__ import annotations

import json
import os
import subprocess
import unittest
from pathlib import Path
from typing import Optional

import _helpers

import folo
from folo.errors import (
    FoloInvalidConfigError,
    FoloInvalidHandleError,
    FoloInvalidWeightsError,
)


class TestSyntheticEndToEnd(unittest.TestCase):
    _tmp_dir: Optional[Path] = None
    _model_path: Optional[Path] = None
    _cli_path: Optional[Path] = None
    _img_a_path: Optional[Path] = None
    _img_b_path: Optional[Path] = None
    _img_a_rgb: bytes = b""
    _img_b_rgb: bytes = b""

    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp_dir = _helpers.make_temp_dir("e2e-synth")
        cls.addClassCleanup(_helpers.remove_temp_dir, cls._tmp_dir)
        cls._img_a_rgb = _helpers.synthetic_rgb_bytes(96, 64)
        cls._img_b_rgb = _helpers.synthetic_rgb_bytes(64, 96)
        cls._img_a_path = cls._tmp_dir / "a.png"
        cls._img_b_path = cls._tmp_dir / "b.png"
        _helpers.write_rgb_png(cls._img_a_path, cls._img_a_rgb, 96, 64)
        _helpers.write_rgb_png(cls._img_b_path, cls._img_b_rgb, 64, 96)

        cls._cli_path = _helpers.find_folo_cli()
        env_model = os.environ.get("FOLO_TEST_MODEL", "").strip()
        if env_model and Path(env_model).is_file():
            cls._model_path = Path(env_model).resolve()
            return

        if cls._cli_path is not None:
            ds_dir = cls._tmp_dir / "shapes"
            subprocess.run(
                [
                    str(cls._cli_path),
                    "dataset",
                    "synth",
                    str(ds_dir),
                    "--images",
                    "4",
                    "--imgsz",
                    "64",
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
            subprocess.run(
                [
                    str(cls._cli_path),
                    "train",
                    "--data",
                    str(ds_dir),
                    "--model",
                    "folo-n",
                    "--imgsz",
                    "64",
                    "--epochs",
                    "1",
                    "--batch",
                    "2",
                    "--device",
                    "cpu",
                    "--project",
                    str(cls._tmp_dir / "runs"),
                    "--name",
                    "synth",
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
            best = cls._tmp_dir / "runs" / "synth" / "weights" / "best.folo"
            if best.is_file():
                cls._model_path = best
                return

        # Fall back to real checkpoint if FOLO_REAL_CHECKPOINTS_DIR is configured without a CLI build.
        real_dir = _helpers.real_checkpoints_dir()
        if real_dir is not None:
            cls._model_path = real_dir / "folo-n.folo"

    @classmethod
    def tearDownClass(cls) -> None:
        _helpers.remove_temp_dir(cls._tmp_dir)

    def _require_model(self) -> Path:
        if self._model_path is None or not self._model_path.is_file():
            self.skipTest("no built folo CLI or FOLO_TEST_MODEL available to generate a synthetic .folo model")
        return self._model_path

    def test_detector_predict_file_rgb_rgba_strided_batch_and_cli_parity(self) -> None:
        model = self._require_model()
        assert self._img_a_path is not None and self._img_b_path is not None

        with folo.Detector(model, device="cpu", precision="f32") as det:
            info = det.info
            self.assertEqual(info.device, "cpu")
            self.assertEqual(info.precision, "f32")
            self.assertEqual(len(det.classes), info.num_classes)

            # File, tight RGB, tight RGBA, and strided RGB must all match bit-for-bit!
            res_file = det.predict(self._img_a_path, preset="balanced", conf=0.01, max_det=15)
            res_call = det(self._img_a_path, preset="balanced", conf=0.01, max_det=15)
            res_rgb = det.predict((self._img_a_rgb, 96, 64, 3), preset="balanced", conf=0.01, max_det=15)

            rgba = bytearray(96 * 64 * 4)
            rgba[0::4] = self._img_a_rgb[0::3]
            rgba[1::4] = self._img_a_rgb[1::3]
            rgba[2::4] = self._img_a_rgb[2::3]
            rgba[3::4] = bytes([200] * (96 * 64))
            res_rgba = det.predict(
                folo.ImageInput(bytes(rgba), 96, 64, 4), preset="balanced", conf=0.01, max_det=15
            )

            row_bytes = 96 * 3
            stride = row_bytes + 16
            padded = bytearray(stride * 64)
            for y in range(64):
                padded[y * stride : y * stride + row_bytes] = self._img_a_rgb[y * row_bytes : (y + 1) * row_bytes]
            res_strided = det.predict(
                folo.ImageInput(padded, 96, 64, 3, stride_bytes=stride),
                preset="balanced",
                conf=0.01,
                max_det=15,
            )

            for label, other in (
                ("__call__", res_call),
                ("rgb", res_rgb),
                ("rgba", res_rgba),
                ("strided", res_strided),
            ):
                self.assertEqual((other.width, other.height), (96, 64), label)
                self.assertEqual(other.boxes, res_file.boxes, f"box mismatch for {label}")
                self.assertEqual(other.effective.preset, "balanced")
                self.assertGreaterEqual(other.timing.total_ms, 0.0)

            # Mixed-aspect batch (files, memory views, mixed path+memory, and empty batch)
            batch_files = det.predict_batch(
                [self._img_a_path, self._img_b_path], preset="fast", conf=0.01, max_det=10
            )
            batch_mem = det.predict_batch(
                [(self._img_a_rgb, 96, 64, 3), (self._img_b_rgb, 64, 96, 3)],
                preset="fast",
                conf=0.01,
                max_det=10,
            )
            batch_mixed = det.predict_batch(
                [self._img_a_path, (self._img_b_rgb, 64, 96, 3)],
                preset="fast",
                conf=0.01,
                max_det=10,
            )
            self.assertEqual(len(batch_files), 2)
            self.assertEqual(batch_files[0].boxes, batch_mem[0].boxes)
            self.assertEqual(batch_files[1].boxes, batch_mem[1].boxes)
            self.assertEqual(len(batch_mixed), 2)
            self.assertEqual((batch_mixed[0].width, batch_mixed[1].width), (96, 64))
            self.assertEqual(det.predict_batch([], preset="fast"), [])

            # Guard against passing a single string to predict_batch or duplicate per_class_conf keys
            with self.assertRaises(FoloInvalidConfigError):
                det.predict_batch(str(self._img_a_path))
            with self.assertRaises(FoloInvalidConfigError):
                det.predict_batch([], preset="turbo")
            with self.assertRaises(FoloInvalidConfigError):
                det.predict(self._img_a_path, per_class_conf={0: 0.2, "0": 0.9})

            # Exact CLI parity if folo binary is present
            if self._cli_path is not None:
                proc = subprocess.run(
                    [
                        str(self._cli_path),
                        "predict",
                        "--model",
                        str(model),
                        str(self._img_a_path),
                        "--device",
                        "cpu",
                        "--preset",
                        "balanced",
                        "--conf",
                        "0.01",
                        "--max-det",
                        "15",
                        "--json",
                    ],
                    check=True,
                    capture_output=True,
                    text=True,
                )
                records = [json.loads(line) for line in proc.stdout.splitlines() if line.strip()]
                cli_rec = next(r for r in records if "boxes" in r)
                self.assertEqual(len(res_file.boxes), len(cli_rec["boxes"]))
                for got, want in zip(res_file.boxes, cli_rec["boxes"]):
                    self.assertEqual(got.class_id, want["class"])
                    self.assertAlmostEqual(got.conf, want["score"], places=5)
                    self.assertAlmostEqual(got.x1, want["x1"], places=4)
                    self.assertAlmostEqual(got.y1, want["y1"], places=4)
                    self.assertAlmostEqual(got.x2, want["x2"], places=4)
                    self.assertAlmostEqual(got.y2, want["y2"], places=4)

        self.assertTrue(det.closed)
        with self.assertRaises(FoloInvalidHandleError):
            det.predict(self._img_a_path)

    def test_profile_export_and_optional_numpy_pillow_interop(self) -> None:
        model = self._require_model()
        assert self._tmp_dir is not None and self._img_a_path is not None

        with folo.Detector(model, device="cpu", precision="f32") as det:
            # Synthetic probe profile — verify real non-zero schema fields
            rep = det.profile(budget_ms=500.0, warmup=0, repeats=1, imgsz=64)
            self.assertEqual(rep.probe_source, "synthetic")
            self.assertTrue(rep.arch)
            self.assertTrue(rep.checkpoint_profile)
            self.assertGreater(rep.probe_width, 0)
            self.assertGreater(rep.probe_height, 0)
            self.assertEqual(len(rep.presets), 3)
            self.assertIn(rep.recommended, ("fast", "balanced", "accurate"))
            for entry in rep.presets:
                self.assertGreater(entry.median_ms, 0.0)
                self.assertGreater(entry.p95_ms, 0.0)
                self.assertGreater(entry.fps, 0.0)
                self.assertGreaterEqual(entry.preprocess_ms, 0.0)
                self.assertGreater(entry.inference_ms, 0.0)
                self.assertGreaterEqual(entry.postprocess_ms, 0.0)
                self.assertIsNotNone(entry.meets_budget)

            # Image-file, raw-RGB, and tight-stride-with-trailing-bytes probe profiles
            rep_file = det.profile(self._img_a_path, override_preset="fast", warmup=0, repeats=1, imgsz=64)
            self.assertEqual(rep_file.probe_source, "image")
            self.assertEqual((rep_file.probe_width, rep_file.probe_height), (96, 64))
            self.assertEqual(rep_file.selected, "fast")
            self.assertTrue(rep_file.overridden)

            rep_rgb = det.profile((self._img_a_rgb, 96, 64, 3), override_preset="fast", warmup=0, repeats=1, imgsz=64)
            self.assertEqual(rep_rgb.probe_source, "image")
            self.assertEqual((rep_rgb.probe_width, rep_rgb.probe_height), (96, 64))

            rep_trailing = det.profile(
                folo.ImageInput(self._img_a_rgb + b"\x00" * 32, 96, 64, 3, stride_bytes=96 * 3),
                override_preset="fast",
                warmup=0,
                repeats=1,
                imgsz=64,
            )
            self.assertEqual((rep_trailing.probe_width, rep_trailing.probe_height), (96, 64))

            # Optional NumPy interop (runs when numpy is installed; skipped gracefully otherwise)
            try:
                import numpy as np  # type: ignore[import-not-found]
            except ImportError:
                np = None
            if np is not None:
                arr = np.frombuffer(self._img_a_rgb, dtype=np.uint8).reshape(64, 96, 3)
                ref = det.predict((self._img_a_rgb, 96, 64, 3), preset="fast", conf=0.01, max_det=10)
                r_np = det.predict(arr, preset="fast", conf=0.01, max_det=10)
                self.assertEqual(r_np.boxes, ref.boxes)

                # BGR -> RGB flag AND negative-stride slice view [..., ::-1]
                bgr_arr = np.ascontiguousarray(arr[:, :, ::-1])
                r_bgr_flag = det.predict(bgr_arr, preset="fast", conf=0.01, max_det=10, bgr=True)
                r_neg_stride = det.predict(bgr_arr[:, :, ::-1], preset="fast", conf=0.01, max_det=10)
                self.assertEqual(r_bgr_flag.boxes, ref.boxes)
                self.assertEqual(r_neg_stride.boxes, ref.boxes)

                # Row-strided crop slice (zero-copy strided FoloImageView)
                crop = arr[4:60, 8:88, :]
                r_crop_view = det.predict(crop, preset="fast", conf=0.01, max_det=10)
                r_crop_copy = det.predict(np.ascontiguousarray(crop), preset="fast", conf=0.01, max_det=10)
                self.assertEqual(r_crop_view.boxes, r_crop_copy.boxes)

            # Optional Pillow interop (runs when PIL is installed; skipped gracefully otherwise)
            try:
                from PIL import Image as PilImage  # type: ignore[import-not-found]
            except ImportError:
                PilImage = None
            if PilImage is not None:
                pil_img = PilImage.frombytes("RGB", (96, 64), self._img_a_rgb)
                ref = det.predict((self._img_a_rgb, 96, 64, 3), preset="fast", conf=0.01, max_det=10)
                self.assertEqual(det.predict(pil_img, preset="fast", conf=0.01, max_det=10).boxes, ref.boxes)
                self.assertEqual(
                    det.predict(pil_img.convert("RGBA"), preset="fast", conf=0.01, max_det=10).boxes,
                    ref.boxes,
                )
                # Real Pillow non-RGB modes must convert cleanly (not bypass via __array_interface__)!
                for mode in ("L", "P", "CMYK", "YCbCr", "HSV"):
                    conv = pil_img.convert(mode)
                    got = det.predict(conv, preset="fast", conf=0.01, max_det=10)
                    want = det.predict(conv.convert("RGB"), preset="fast", conf=0.01, max_det=10)
                    self.assertEqual(got.boxes, want.boxes, f"Pillow mode {mode} mismatch")

            # Unquantized int8 request fails cleanly with FoloInvalidWeightsError
            with self.assertRaises(FoloInvalidWeightsError):
                folo.Detector(model, device="cpu", precision="int8")

        # Export to folo-f16 & onnx
        out_f16 = self._tmp_dir / "exported-f16.folo"
        exp_f16 = folo.export(model, "folo-f16", out_f16)
        self.assertEqual(exp_f16.format, "folo-f16")
        self.assertGreater(exp_f16.bytes, 0)
        self.assertTrue(out_f16.is_file())

        out_onnx = self._tmp_dir / "exported.onnx"
        exp_onnx = folo.export(model, "onnx", out_onnx, imgsz=64, dynamic_batch=True)
        self.assertEqual(exp_onnx.format, "onnx")
        self.assertEqual(exp_onnx.opset, 17)
        self.assertGreater(exp_onnx.bytes, 100)
        self.assertTrue(out_onnx.is_file())

    def test_200_call_memory_lifecycle_soak(self) -> None:
        model = self._require_model()
        with folo.Detector(model, device="cpu", precision="f32", imgsz=64) as det, folo.Tracker() as trk:
            for i in range(200):
                res = det.predict((self._img_a_rgb, 96, 64, 3), preset="fast", conf=0.25, imgsz=64)
                tracks = trk.update(res)
                if i % 50 == 49:
                    trk.reset()
                self.assertEqual((res.width, res.height), (96, 64))
                self.assertGreaterEqual(tracks.frame_id, 1)


if __name__ == "__main__":
    unittest.main()
