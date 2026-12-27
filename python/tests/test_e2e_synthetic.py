"""End-to-end Python SDK tests on a tiny synthetic checkpoint (runs in CI without downloaded weights)."""

from __future__ import annotations

import os
import subprocess
import unittest
from functools import partial
from pathlib import Path
from typing import Optional

import _helpers
import folo
from folo.errors import FoloInvalidConfigError, FoloInvalidHandleError, FoloInvalidWeightsError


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
        cls._img_a_rgb, cls._img_b_rgb = _helpers.synthetic_rgb_bytes(96, 64), _helpers.synthetic_rgb_bytes(64, 96)
        cls._img_a_path, cls._img_b_path = cls._tmp_dir / "a.png", cls._tmp_dir / "b.png"
        _helpers.write_rgb_png(cls._img_a_path, cls._img_a_rgb, 96, 64)
        _helpers.write_rgb_png(cls._img_b_path, cls._img_b_rgb, 64, 96)

        cls._cli_path = _helpers.find_folo_cli()
        if (env_model := os.environ.get("FOLO_TEST_MODEL", "").strip()) and Path(env_model).is_file():
            cls._model_path = Path(env_model).resolve()
            return
        if cls._cli_path is not None:
            ds_dir, cli = cls._tmp_dir / "shapes", str(cls._cli_path)
            run = partial(subprocess.run, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
            run([cli, "dataset", "synth", str(ds_dir), "--images", "4", "--imgsz", "64"])
            run([cli, "train", "--data", str(ds_dir), "--model", "folo-n", "--imgsz", "64",
                 "--epochs", "1", "--batch", "2", "--device", "cpu", "--project", str(cls._tmp_dir / "runs"), "--name", "synth"])
            if (best := cls._tmp_dir / "runs" / "synth" / "weights" / "best.folo").is_file():
                cls._model_path = best
                return
        if (real_dir := _helpers.real_checkpoints_dir()) is not None:
            cls._model_path = real_dir / "folo-n.folo"

    def _require_model(self) -> Path:
        if self._model_path is None or not self._model_path.is_file():
            self.skipTest("no built folo CLI or FOLO_TEST_MODEL available to generate a synthetic .folo model")
        return self._model_path

    def test_detector_predict_file_rgb_rgba_strided_batch_and_cli_parity(self) -> None:
        model = self._require_model()
        assert self._img_a_path is not None and self._img_b_path is not None
        with folo.Detector(model, device="cpu", precision="f32") as det:
            self.assertEqual((det.info.device, det.info.precision, len(det.classes)), ("cpu", "f32", det.info.num_classes))
            predict = partial(det.predict, preset="balanced", conf=0.01, max_det=15)
            rgb_a, rgb_b = (self._img_a_rgb, 96, 64, 3), (self._img_b_rgb, 64, 96, 3)
            res_file = predict(self._img_a_path)
            rgba = bytearray(96 * 64 * 4)
            rgba[0::4], rgba[1::4], rgba[2::4], rgba[3::4] = self._img_a_rgb[0::3], self._img_a_rgb[1::3], self._img_a_rgb[2::3], bytes([200] * (96 * 64))
            stride = 96 * 3 + 16
            padded = _helpers.pad_rows(self._img_a_rgb, 96 * 3, 64, stride)
            for label, other in (
                ("__call__", det(self._img_a_path, preset="balanced", conf=0.01, max_det=15)),
                ("rgb", predict(rgb_a)),
                ("rgba", predict(folo.ImageInput(bytes(rgba), 96, 64, 4))),
                ("strided", predict(folo.ImageInput(padded, 96, 64, 3, stride_bytes=stride))),
            ):
                self.assertEqual((other.width, other.height, other.effective.preset), (96, 64, "balanced"), label)
                self.assertEqual(other.boxes, res_file.boxes, f"box mismatch for {label}")
                self.assertGreaterEqual(other.timing.total_ms, 0.0)

            batch = partial(det.predict_batch, preset="fast", conf=0.01, max_det=10)
            batch_files, batch_mem, batch_mixed = batch([self._img_a_path, self._img_b_path]), batch([rgb_a, rgb_b]), batch([self._img_a_path, rgb_b])
            self.assertEqual([r.boxes for r in batch_files], [r.boxes for r in batch_mem])
            self.assertEqual([r.width for r in batch_mixed], [96, 64])
            self.assertEqual(det.predict_batch([], preset="fast"), [])
            runs = batch(iter([rgb_a, rgb_b, self._img_b_path, self._img_a_path, rgb_b]), rect=True)
            self.assertEqual([r.width for r in runs], [96, 64, 64, 96, 64])

            for fn in (
                lambda: det.predict_batch(str(self._img_a_path)),
                lambda: det.predict_batch([], preset="turbo"),
                lambda: det.predict(self._img_a_path, per_class_conf={0: 0.2, "0": 0.9}),
            ):
                with self.assertRaises(FoloInvalidConfigError):
                    fn()
            if self._cli_path is not None:
                boxes = _helpers.cli_boxes(self._cli_path, model, self._img_a_path, "balanced", "--conf", "0.01", "--max-det", "15")
                _helpers.assert_boxes_match_json(self, res_file.boxes, boxes, label="synth/cli", check_name=False)

        self.assertTrue(det.closed)
        with self.assertRaises(FoloInvalidHandleError):
            det.predict(self._img_a_path)

    def test_profile_export_and_optional_numpy_pillow_interop(self) -> None:
        model = self._require_model()
        assert self._tmp_dir is not None and self._img_a_path is not None
        with folo.Detector(model, device="cpu", precision="f32") as det:
            rep = det.profile(budget_ms=500.0, warmup=0, repeats=1, imgsz=64)
            self.assertEqual((rep.probe_source, len(rep.presets)), ("synthetic", 3))
            self.assertTrue(rep.arch and rep.checkpoint_profile and rep.probe_width > 0 and rep.probe_height > 0)
            self.assertIn(rep.recommended, ("fast", "balanced", "accurate"))
            for e in rep.presets:
                self.assertTrue(e.median_ms > 0 and e.p95_ms > 0 and e.fps > 0 and e.inference_ms > 0)
                self.assertTrue(e.preprocess_ms >= 0 and e.postprocess_ms >= 0 and e.meets_budget is not None)

            profile = partial(det.profile, override_preset="fast", warmup=0, repeats=1, imgsz=64)
            rgb = (self._img_a_rgb, 96, 64, 3)
            rep_file = profile(self._img_a_path)
            self.assertEqual((rep_file.probe_source, rep_file.probe_width, rep_file.probe_height, rep_file.selected, rep_file.overridden),
                             ("image", 96, 64, "fast", True))
            for src in (rgb, folo.ImageInput(self._img_a_rgb + b"\x00" * 32, 96, 64, 3, stride_bytes=96 * 3)):
                r = profile(src)
                self.assertEqual((r.probe_source, r.probe_width, r.probe_height), ("image", 96, 64))

            predict = partial(det.predict, preset="fast", conf=0.01, max_det=10)
            ref = predict(rgb)
            if (np := _helpers.optional_import("numpy")) is not None:
                arr = np.frombuffer(self._img_a_rgb, dtype=np.uint8).reshape(64, 96, 3)
                bgr_arr = np.ascontiguousarray(arr[:, :, ::-1])
                self.assertEqual(predict(arr).boxes, ref.boxes)
                self.assertEqual(predict(bgr_arr, bgr=True).boxes, ref.boxes)
                self.assertEqual(predict(bgr_arr[:, :, ::-1]).boxes, ref.boxes)
                crop = arr[4:60, 8:88, :]
                self.assertEqual(predict(crop).boxes, predict(np.ascontiguousarray(crop)).boxes)

            if (PilImage := _helpers.optional_import("PIL.Image")) is not None:
                pil_img = PilImage.frombytes("RGB", (96, 64), self._img_a_rgb)
                self.assertEqual(predict(pil_img).boxes, ref.boxes)
                self.assertEqual(predict(pil_img.convert("RGBA")).boxes, ref.boxes)
                for mode in ("L", "P", "CMYK", "YCbCr", "HSV"):
                    conv = pil_img.convert(mode)
                    self.assertEqual(predict(conv).boxes, predict(conv.convert("RGB")).boxes, f"Pillow mode {mode} mismatch")

            with self.assertRaises(FoloInvalidWeightsError):
                folo.Detector(model, device="cpu", precision="int8")

        out_f16, out_onnx = self._tmp_dir / "exported-f16.folo", self._tmp_dir / "exported.onnx"
        exp_f16 = folo.export(model, "folo-f16", out_f16)
        self.assertTrue(exp_f16.format == "folo-f16" and exp_f16.bytes > 0 and out_f16.is_file())
        exp_onnx = folo.export(model, "onnx", out_onnx, imgsz=64, dynamic_batch=True)
        self.assertTrue(exp_onnx.format == "onnx" and exp_onnx.opset == 17 and exp_onnx.bytes > 100 and out_onnx.is_file())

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
