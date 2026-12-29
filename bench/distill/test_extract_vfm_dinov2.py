"""Unit tests for `bench/distill/extract_vfm_dinov2.py` (no torch/timm required)."""

from __future__ import annotations

import json, pickle, sys, unittest
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
from _test_support import TempDirCase  # noqa: E402
import extract_vfm_dinov2 as vfm  # noqa: E402


class ExtractVfmDinov2Tests(TempDirCase):
    prefix = "folo-vfm-"

    def test_grid_cost_and_oversampling_warning(self) -> None:
        base = ["--images-dir", "images", "--output", "bank"]
        for flags, side, cost, warn in [
            ([], 20, "0.14 GiB", False),
            (["--grid-h", "37", "--grid-w", "37"], 37, "0.49 GiB", False),
            (["--grid-h", "80", "--grid-w", "80"], 80, "2.29 GiB", True),
        ]:
            summary = vfm.grid_summary(vfm.parse_args(base + flags), (37, 37), 1000)
            self.assertIn(f"stored {side}x{side}x384", summary)
            self.assertIn(cost, summary)
            self.assertEqual("upsampling" in summary, warn)

    def test_fvfm_round_trip_quantization_and_meta_schema(self) -> None:
        grid_h, grid_w, channels = 4, 5, 16
        f0 = np.random.default_rng(7).standard_normal((grid_h, grid_w, channels)).astype(np.float32)
        f1 = np.zeros((grid_h, grid_w, channels), dtype=np.float32)
        out = self.root / "bank"
        opts = dict(model=vfm.DEFAULT_MODEL, license_name=vfm.DEFAULT_LICENSE, grid_h=grid_h, grid_w=grid_w, channels=channels)
        writer = vfm.FvfmWriter(out, **opts); writer.write("000000000009.jpg", f0); writer.write("000000000025.jpg", f1)
        meta = writer.finish()
        self.assertEqual((meta["version"], meta["model"], meta["license"], meta["dtype"], meta["layout"], meta["count"], meta["record_bytes"], meta["files"],
                          json.loads((out / "meta.json").read_text("utf-8")), (out / "features.bin").stat().st_size),
                         (1, vfm.DEFAULT_MODEL, "Apache-2.0", "i8", "hwc", 2, 4 + grid_h * grid_w * channels, ["000000000009.jpg", "000000000025.jpg"], meta, 2 * meta["record_bytes"]))
        self.assertGreater(float(np.min(np.sum(vfm.l2_normalize_hwc(vfm.read_fvfm_record(out, 0)) * vfm.l2_normalize_hwc(f0), axis=-1))), 0.999)
        self.assertTrue(np.all(vfm.read_fvfm_record(out, 1) == 0.0))
        for bad_slot in (-1, 2):
            with self.assertRaisesRegex(IndexError, r"out of range \[0, 2\)"): vfm.read_fvfm_record(out, bad_slot)
        with self.assertRaises(FileExistsError): vfm.FvfmWriter(out, overwrite=False, **opts)

    def test_ortho_projection_is_orthonormal_and_deterministic(self) -> None:
        p1, p2 = vfm.make_ortho_projection(64, 16, seed=42), vfm.make_ortho_projection(64, 16, seed=42)
        np.testing.assert_array_equal(p1, p2)
        np.testing.assert_allclose(p1.T @ p1, np.eye(16, dtype=np.float32), atol=1e-5)

    def test_resize_hwc_bilinear_preserves_constants_and_linear_ramps(self) -> None:
        h, w = 6, 8
        ys, xs = (np.arange(h, dtype=np.float32) + 0.5) / h, (np.arange(w, dtype=np.float32) + 0.5) / w
        grid = np.zeros((h, w, 4), dtype=np.float32)
        grid[:, :, 0], grid[:, :, 1], grid[:, :, 2], grid[:, :, 3] = 1.0, xs[None, :], ys[:, None], 2.0 * xs[None, :] - 0.5 * ys[:, None]
        out = vfm.resize_hwc_bilinear(grid, 3, 4)
        self.assertEqual(out.shape, (3, 4, 4))
        oy, ox = (np.arange(3, dtype=np.float32) + 0.5) / 3.0, (np.arange(4, dtype=np.float32) + 0.5) / 4.0
        for ch, exp, atol in ((0, 1.0, 1e-6), (1, np.broadcast_to(ox[None, :], (3, 4)), 1e-5), (2, np.broadcast_to(oy[:, None], (3, 4)), 1e-5), (3, 2.0 * ox[None, :] - 0.5 * oy[:, None], 1e-5)):
            np.testing.assert_allclose(out[:, :, ch], exp, atol=atol)

    def test_vfm_blocklist_uses_stems_without_parsing_ids(self) -> None:
        val_dir = self.root / "images"; val_dir.mkdir(); (val_dir / "\u00b2.jpg").touch()
        self.assertEqual(vfm.load_val_blocklist(val_images_dir=val_dir), {"\u00b2"})
        ann = self.root / "annotations.json"; ann.write_text(json.dumps({"images": [{"id": "alpha", "file_name": "Img.PNG"}]}), "utf-8")
        self.assertEqual(vfm.load_val_blocklist(ann, val_dir), {"img", "\u00b2"})

    def test_strict_val2017_guard_and_allow_val_override(self) -> None:
        val_dir = self.root / "coco" / "val2017"; val_dir.mkdir(parents=True); (val_dir / "000000000139.jpg").write_bytes(b"fake")
        for kw in (dict(images_dir=val_dir), dict(images_dir=self.root / "coco", recursive=True)):
            with self.assertRaises(ValueError): vfm.discover_images(allow_val=False, **kw)
        self.assertEqual([n for n, _ in vfm.discover_images(val_dir, allow_val=True)], ["000000000139.jpg"])
        train_dir = self.root / "train2017"; train_dir.mkdir()
        for fn in ("000000000139.jpg", "000000000009.jpg"): (train_dir / fn).write_bytes(b"fake")
        val_json = self.root / "instances_val2017.json"; val_json.write_text(json.dumps({"images": [{"id": 139, "file_name": "000000000139.jpg"}]}), "utf-8")
        stems = vfm.load_val_blocklist(val_annotations=val_json)
        with self.assertRaises(ValueError): vfm.discover_images(train_dir, val_stems=stems, allow_val=False)
        (train_dir / "000000000139.jpg").unlink()
        self.assertEqual([n for n, _ in vfm.discover_images(train_dir, val_stems=stems, allow_val=False)], ["000000000009.jpg"])

    def test_image_dataset_is_picklable_for_spawn_workers(self) -> None:
        entries = [("a/001.jpg", Path("/tmp/a/001.jpg")), ("b/002.jpg", Path("/tmp/b/002.jpg"))]
        restored = pickle.loads(pickle.dumps(vfm._ImageDataset(entries, input_size=518)))
        self.assertEqual((len(restored), restored.entries, restored.input_size), (2, entries, 518))

    def test_validate_extract_args_rejects_bad_bounds_before_model_load(self) -> None:
        base = ["--images-dir", "imgs", "--output", "out"]
        vfm.validate_extract_args(vfm.parse_args(base)); vfm.validate_extract_args(vfm.parse_args(base + ["--workers", "0"]))
        with self.assertRaisesRegex(ValueError, "--grid-h and --grid-w must be >= 1, got 0x5"):
            vfm.validate_extract_args(vfm.parse_args(base + ["--grid-h", "0", "--grid-w", "5"]))
        for bad in (["--input-size", "0"], ["--grid-h", "0"], ["--grid-w", "-2"], ["--channels", "0"], ["--batch-size", "0"], ["--workers", "-1"], ["--limit", "0"]):
            with self.subTest(bad_flags=bad), self.assertRaises(ValueError): vfm.validate_extract_args(vfm.parse_args(base + bad))

    def test_exif_orientation_applied_to_jpeg_only(self) -> None:
        try: from PIL import Image
        except ImportError: self.skipTest("Pillow not installed")
        pixels = np.zeros((2, 4, 3), dtype=np.uint8); pixels[:, :, 2], pixels[0, 0] = 255, [255, 0, 0]
        src = Image.fromarray(pixels, mode="RGB"); exif = src.getexif(); exif[274] = 3
        jpg_path, png_path = self.root / "rot180.jpg", self.root / "rot180.png"
        src.save(jpg_path, format="JPEG", quality=100, subsampling=0, exif=exif.tobytes()); src.save(png_path, format="PNG", exif=exif.tobytes())
        jpg_arr, png_arr = vfm._load_resized_rgb(jpg_path, 4), vfm._load_resized_rgb(png_path, 4)
        self.assertTrue(int(jpg_arr[-1, -1, 0]) > int(jpg_arr[0, 0, 0]) and int(png_arr[0, 0, 0]) > int(png_arr[-1, -1, 0]))

    def test_fvfm_writer_claims_output_exclusively(self) -> None:
        feat, out_dir = np.ones((2, 2, 4), dtype=np.float32), self.root / "bank"
        opts = dict(model="test-model", license_name="Apache-2.0", grid_h=2, grid_w=2, channels=4)
        w1 = vfm.FvfmWriter(out_dir, **opts)
        try:
            w1.write("001.jpg", feat)
            with self.assertRaises(FileExistsError): vfm.FvfmWriter(out_dir, overwrite=True, **opts)
            w1.write("002.jpg", feat); meta = w1.finish()
        except BaseException: w1.abort(); raise
        self.assertTrue(meta["count"] == 2 and (out_dir / "features.bin").is_file() and (out_dir / "meta.json").is_file())
        abort_dir = self.root / "abort_bank"
        w2 = vfm.FvfmWriter(abort_dir, **opts); w2.write("001.jpg", feat); w2.abort()
        self.assertEqual(list(abort_dir.glob("*.tmp")), [])
        w3 = vfm.FvfmWriter(abort_dir, **opts); w3.write("001.jpg", feat); self.assertEqual(w3.finish()["count"], 1)

        perm_dir = self.root / "perm_abort_bank"
        w4 = vfm.FvfmWriter(perm_dir, **opts); w4.write("001.jpg", feat)
        orig_unlink = Path.unlink
        def _deny_tmp(self_path: Path, *args, **kwargs):
            if self_path.suffix == ".tmp": raise PermissionError("simulated lock")
            return orig_unlink(self_path, *args, **kwargs)
        Path.unlink = _deny_tmp  # type: ignore[method-assign]
        try: w4.abort()
        finally: Path.unlink = orig_unlink  # type: ignore[method-assign]
        w5 = vfm.FvfmWriter(perm_dir, **opts); w5.write("001.jpg", feat); self.assertEqual(w5.finish()["count"], 1)


if __name__ == "__main__":
    unittest.main()
