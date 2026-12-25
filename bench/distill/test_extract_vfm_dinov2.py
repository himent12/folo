"""Unit tests for `bench/distill/extract_vfm_dinov2.py` (no torch/timm required)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import pickle
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import extract_vfm_dinov2 as vfm  # noqa: E402


def _make_temp_dir() -> tempfile.TemporaryDirectory[str]:
    """Create a temporary directory honoring `FOLO_TEST_TMP` with `folo-vfm-` prefix."""
    tmp_base = os.environ.get("FOLO_TEST_TMP") or None
    if tmp_base:
        Path(tmp_base).mkdir(parents=True, exist_ok=True)
    return tempfile.TemporaryDirectory(dir=tmp_base, prefix="folo-vfm-")


class ExtractVfmDinov2Tests(unittest.TestCase):
    def test_fvfm_round_trip_quantization_and_meta_schema(self) -> None:
        rng = np.random.default_rng(7)
        grid_h, grid_w, channels = 4, 5, 16
        f0 = rng.standard_normal((grid_h, grid_w, channels)).astype(np.float32)
        f1 = np.zeros((grid_h, grid_w, channels), dtype=np.float32)  # zero edge case must stay scale > 0

        with _make_temp_dir() as tmp:
            out = Path(tmp) / "bank"
            writer = vfm.FvfmWriter(
                out,
                model=vfm.DEFAULT_MODEL,
                license_name=vfm.DEFAULT_LICENSE,
                grid_h=grid_h,
                grid_w=grid_w,
                channels=channels,
            )
            writer.write("000000000009.jpg", f0)
            writer.write("000000000025.jpg", f1)
            meta = writer.finish()

            self.assertEqual(meta["version"], 1)
            self.assertEqual(meta["model"], vfm.DEFAULT_MODEL)
            self.assertEqual(meta["license"], "Apache-2.0")
            self.assertEqual(meta["dtype"], "i8")
            self.assertEqual(meta["layout"], "hwc")
            self.assertEqual(meta["count"], 2)
            self.assertEqual(meta["record_bytes"], 4 + grid_h * grid_w * channels)
            self.assertEqual(meta["files"], ["000000000009.jpg", "000000000025.jpg"])

            on_disk = json.loads((out / "meta.json").read_text(encoding="utf-8"))
            self.assertEqual(on_disk, meta)
            self.assertEqual((out / "features.bin").stat().st_size, 2 * meta["record_bytes"])

            # Dequantized normalized tokens match L2-normalized inputs with high cosine similarity (> 0.999).
            dec0 = vfm.read_fvfm_record(out, 0)
            ref0 = vfm.l2_normalize_hwc(f0)
            cos = np.sum(vfm.l2_normalize_hwc(dec0) * ref0, axis=-1)
            self.assertGreater(float(np.min(cos)), 0.999)

            dec1 = vfm.read_fvfm_record(out, 1)
            self.assertTrue(np.all(dec1 == 0.0))

            # Refuses overwriting an existing bank unless overwrite=True.
            with self.assertRaises(FileExistsError):
                vfm.FvfmWriter(
                    out,
                    model=vfm.DEFAULT_MODEL,
                    license_name=vfm.DEFAULT_LICENSE,
                    grid_h=grid_h,
                    grid_w=grid_w,
                    channels=channels,
                    overwrite=False,
                )

    def test_ortho_projection_is_orthonormal_and_deterministic(self) -> None:
        p1 = vfm.make_ortho_projection(64, 16, seed=42)
        p2 = vfm.make_ortho_projection(64, 16, seed=42)
        np.testing.assert_array_equal(p1, p2)
        gram = p1.T @ p1
        np.testing.assert_allclose(gram, np.eye(16, dtype=np.float32), atol=1e-5)

    def test_resize_hwc_bilinear_preserves_constants_and_linear_ramps(self) -> None:
        h, w, c = 6, 8, 4
        ys = (np.arange(h, dtype=np.float32) + 0.5) / h
        xs = (np.arange(w, dtype=np.float32) + 0.5) / w
        grid = np.zeros((h, w, c), dtype=np.float32)
        grid[:, :, 0] = 1.0
        grid[:, :, 1] = xs[None, :]
        grid[:, :, 2] = ys[:, None]
        grid[:, :, 3] = 2.0 * xs[None, :] - 0.5 * ys[:, None]

        out = vfm.resize_hwc_bilinear(grid, 3, 4)
        self.assertEqual(out.shape, (3, 4, 4))
        oy = (np.arange(3, dtype=np.float32) + 0.5) / 3.0
        ox = (np.arange(4, dtype=np.float32) + 0.5) / 4.0
        np.testing.assert_allclose(out[:, :, 0], 1.0, atol=1e-6)
        np.testing.assert_allclose(out[:, :, 1], np.broadcast_to(ox[None, :], (3, 4)), atol=1e-5)
        np.testing.assert_allclose(out[:, :, 2], np.broadcast_to(oy[:, None], (3, 4)), atol=1e-5)
        np.testing.assert_allclose(out[:, :, 3], 2.0 * ox[None, :] - 0.5 * oy[:, None], atol=1e-5)

    def test_strict_val2017_guard_and_allow_val_override(self) -> None:
        with _make_temp_dir() as tmp:
            root = Path(tmp)
            val_dir = root / "coco" / "val2017"
            val_dir.mkdir(parents=True)
            (val_dir / "000000000139.jpg").write_bytes(b"fake")

            # Direct val2017 directory refused by default.
            with self.assertRaises(ValueError):
                vfm.discover_images(val_dir, allow_val=False)

            # Nested val2017 folder refused on recursive scan.
            with self.assertRaises(ValueError):
                vfm.discover_images(root / "coco", recursive=True, allow_val=False)

            # Explicit --allow-val permits non-COCO paths matching the name.
            allowed = vfm.discover_images(val_dir, allow_val=True)
            self.assertEqual([name for name, _ in allowed], ["000000000139.jpg"])

            # Optional val annotations blocklist refuses overlapping stems in train/unlabeled dir.
            train_dir = root / "train2017"
            train_dir.mkdir()
            (train_dir / "000000000139.jpg").write_bytes(b"fake")
            (train_dir / "000000000009.jpg").write_bytes(b"fake")
            val_json = root / "instances_val2017.json"
            val_json.write_text(
                json.dumps({"images": [{"id": 139, "file_name": "000000000139.jpg"}]}),
                encoding="utf-8",
            )
            stems = vfm.load_val_blocklist(val_annotations=val_json)
            with self.assertRaises(ValueError):
                vfm.discover_images(train_dir, val_stems=stems, allow_val=False)

            # Removing the leaked file succeeds cleanly.
            (train_dir / "000000000139.jpg").unlink()
            clean = vfm.discover_images(train_dir, val_stems=stems, allow_val=False)
            self.assertEqual([name for name, _ in clean], ["000000000009.jpg"])

    def test_image_dataset_is_picklable_for_spawn_workers(self) -> None:
        entries = [("a/001.jpg", Path("/tmp/a/001.jpg")), ("b/002.jpg", Path("/tmp/b/002.jpg"))]
        ds = vfm._ImageDataset(entries, input_size=518)
        restored = pickle.loads(pickle.dumps(ds))
        self.assertEqual(len(restored), 2)
        self.assertEqual(restored.entries, entries)
        self.assertEqual(restored.input_size, 518)

    def test_validate_extract_args_rejects_bad_bounds_before_model_load(self) -> None:
        base = ["--images-dir", "imgs", "--output", "out"]
        vfm.validate_extract_args(vfm.parse_args(base))
        vfm.validate_extract_args(vfm.parse_args(base + ["--workers", "0"]))
        for bad_flags in (
            ["--input-size", "0"],
            ["--grid-h", "0"],
            ["--grid-w", "-2"],
            ["--channels", "0"],
            ["--batch-size", "0"],
            ["--workers", "-1"],
            ["--limit", "0"],
        ):
            with self.subTest(bad_flags=bad_flags):
                with self.assertRaises(ValueError):
                    vfm.validate_extract_args(vfm.parse_args(base + bad_flags))

    def test_exif_orientation_applied_to_jpeg_only(self) -> None:
        try:
            from PIL import Image
        except ImportError:
            self.skipTest("Pillow not installed")

        # 4x2 asymmetric image: top-left pixel red (255, 0, 0), rest blue (0, 0, 255).
        # EXIF orientation 3 = 180 deg rotation -> moves red corner to bottom-right.
        pixels = np.zeros((2, 4, 3), dtype=np.uint8)
        pixels[:, :, 2] = 255
        pixels[0, 0] = [255, 0, 0]
        src = Image.fromarray(pixels, mode="RGB")
        exif = src.getexif()
        exif[274] = 3  # Orientation = Rotate 180

        with _make_temp_dir() as tmp:
            jpg_path = Path(tmp) / "rot180.jpg"
            png_path = Path(tmp) / "rot180.png"
            src.save(jpg_path, format="JPEG", quality=100, subsampling=0, exif=exif.tobytes())
            src.save(png_path, format="PNG", exif=exif.tobytes())

            # JPEG must be rotated 180 deg (red moves from top-left to bottom-right).
            jpg_arr = vfm._load_resized_rgb(jpg_path, input_size=4)
            self.assertGreater(int(jpg_arr[-1, -1, 0]), int(jpg_arr[0, 0, 0]))

            # PNG must NOT be EXIF-transposed (matches folo-data::decode_with_path: red stays top-left).
            png_arr = vfm._load_resized_rgb(png_path, input_size=4)
            self.assertGreater(int(png_arr[0, 0, 0]), int(png_arr[-1, -1, 0]))

    def test_fvfm_writer_claims_output_exclusively(self) -> None:
        feat = np.ones((2, 2, 4), dtype=np.float32)
        with _make_temp_dir() as tmp:
            out_dir = Path(tmp) / "bank"
            w1 = vfm.FvfmWriter(
                out_dir,
                model="test-model",
                license_name="Apache-2.0",
                grid_h=2,
                grid_w=2,
                channels=4,
            )
            try:
                w1.write("001.jpg", feat)
                # Concurrent second writer targeting the same output must fail without disturbing w1.
                with self.assertRaises(FileExistsError):
                    vfm.FvfmWriter(
                        out_dir,
                        model="test-model",
                        license_name="Apache-2.0",
                        grid_h=2,
                        grid_w=2,
                        channels=4,
                        overwrite=True,
                    )
                w1.write("002.jpg", feat)
                meta = w1.finish()
            except BaseException:
                w1.abort()
                raise

            self.assertEqual(meta["count"], 2)
            self.assertFalse((out_dir / ".fvfm.lock").exists())
            self.assertTrue((out_dir / "features.bin").is_file())
            self.assertTrue((out_dir / "meta.json").is_file())

            # Aborting releases the lock and cleans up per-writer temp files.
            abort_dir = Path(tmp) / "abort_bank"
            w2 = vfm.FvfmWriter(
                abort_dir,
                model="test-model",
                license_name="Apache-2.0",
                grid_h=2,
                grid_w=2,
                channels=4,
            )
            w2.write("001.jpg", feat)
            w2.abort()
            self.assertFalse((abort_dir / ".fvfm.lock").exists())
            self.assertEqual(list(abort_dir.glob("*.tmp")), [])

            # A stale unlocked .fvfm.lock left behind by a killed process must not block retries.
            stale_dir = Path(tmp) / "stale_bank"
            stale_dir.mkdir(parents=True, exist_ok=True)
            (stale_dir / ".fvfm.lock").write_text("stale\n", encoding="utf-8")
            w3 = vfm.FvfmWriter(
                stale_dir,
                model="test-model",
                license_name="Apache-2.0",
                grid_h=2,
                grid_w=2,
                channels=4,
            )
            w3.write("001.jpg", feat)
            meta3 = w3.finish()
            self.assertEqual(meta3["count"], 1)
            self.assertFalse((stale_dir / ".fvfm.lock").exists())


if __name__ == "__main__":
    unittest.main()
