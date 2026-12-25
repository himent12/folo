"""Unit, ABI, error-handling, image-normalization, and ByteTrack tests (zero external deps)."""

from __future__ import annotations

import ctypes
import math
import unittest

import _helpers  # noqa: F401 - ensures python/ is on sys.path

import folo
from folo._ffi import (
    CFoloBatchPrediction,
    CFoloDetection,
    CFoloImageView,
    CFoloPrediction,
    CFoloTiming,
    CFoloTrackedDetection,
    CFoloTrackList,
    encode_cstr,
)
from folo._images import FileImageSource, MemoryImageSource, normalize_source
from folo.errors import (
    FoloDeviceNotFoundError,
    FoloInvalidConfigError,
    FoloInvalidHandleError,
    FoloInvalidImageError,
    FoloIoError,
    FoloLibraryNotFoundError,
    FoloStatus,
)


class _FakeArray:
    """Minimal duck-typed object implementing ``__array_interface__`` without importing NumPy."""

    def __init__(self, buf: bytearray, shape: tuple[int, ...], typestr: str = "|u1", strides=None) -> None:
        self._buf = buf
        self._arr = (ctypes.c_uint8 * len(buf)).from_buffer(buf)
        self.__array_interface__ = {
            "version": 3,
            "shape": shape,
            "typestr": typestr,
            "data": (ctypes.addressof(self._arr), False),
            "strides": strides,
        }


class _FakePilImage:
    """Minimal duck-typed PIL.Image.Image without importing Pillow."""

    def __init__(self, width: int, height: int, mode: str, raw: bytes) -> None:
        self.size = (width, height)
        self.mode = mode
        self._raw = raw

    def tobytes(self) -> bytes:
        return self._raw

    def convert(self, target: str) -> _FakePilImage:
        if target == "RGB" and self.mode == "L":
            rgb = bytes(v for p in self._raw for v in (p, p, p))
            return _FakePilImage(self.size[0], self.size[1], "RGB", rgb)
        raise ValueError(f"unsupported fake conversion {self.mode} -> {target}")


class TestAbiAndDevices(unittest.TestCase):
    def test_abi_and_library_version(self) -> None:
        self.assertEqual(folo.abi_version(), folo.EXPECTED_ABI_VERSION)
        self.assertEqual(folo.library_version(), folo.__version__)

    def test_devices_report(self) -> None:
        rep = folo.devices()
        self.assertIn(rep.default_device, {d.id for d in rep.devices})
        cpu_entries = [d for d in rep.devices if d.id == "cpu" and d.kind == "cpu"]
        self.assertEqual(len(cpu_entries), 1)
        self.assertIsNotNone(cpu_entries[0].int8_kernel)

    def test_ctypes_struct_layouts(self) -> None:
        self.assertEqual(ctypes.sizeof(CFoloDetection), 24)
        self.assertEqual(ctypes.sizeof(CFoloTiming), 32)
        self.assertGreaterEqual(ctypes.sizeof(CFoloPrediction), 48)
        self.assertGreaterEqual(ctypes.sizeof(CFoloBatchPrediction), 24)
        self.assertGreaterEqual(ctypes.sizeof(CFoloImageView), 32)
        self.assertEqual(ctypes.sizeof(CFoloTrackedDetection), 40)
        self.assertGreaterEqual(ctypes.sizeof(CFoloTrackList), 24)

    def test_missing_library_and_nul_strings(self) -> None:
        with self.assertRaises(FoloLibraryNotFoundError):
            folo.devices(lib="/nonexistent/path/to/libfolo_ffi.missing")
        with self.assertRaises(FoloInvalidConfigError):
            encode_cstr("abc\x00def", name="test")

    def test_detection_box_geometry_properties(self) -> None:
        box = folo.DetectionBox(x1=10.0, y1=20.0, x2=50.0, y2=80.0, conf=0.875, class_id=2, class_name="car")
        self.assertEqual(box.score, 0.875)
        self.assertEqual(box.xyxy, (10.0, 20.0, 50.0, 80.0))
        self.assertEqual(box.xywh, (30.0, 50.0, 40.0, 60.0))
        self.assertEqual(box.tlwh, (10.0, 20.0, 40.0, 60.0))
        self.assertAlmostEqual(box.area, 2400.0)


class TestImageNormalization(unittest.TestCase):
    def test_file_raw_tuple_duck_array_and_duck_pil(self) -> None:
        src_path = normalize_source("photo.jpg")
        self.assertIsInstance(src_path, FileImageSource)
        self.assertEqual(src_path.path, "photo.jpg")

        with self.assertRaises(FoloInvalidImageError):
            normalize_source("photo.jpg", bgr=True)

        # Raw bytes, bytearray, writable & readonly memoryview (including sliced view!)
        rgb = bytes(range(12))  # 2x2 RGB
        for candidate in (
            folo.ImageInput(rgb, 2, 2, 3),
            (rgb, 2, 2),
            (bytearray(rgb), 2, 2, 3),
            (memoryview(bytearray(b"\xFF\xEE" + rgb))[2:], 2, 2, 3),
            (memoryview(b"\xFF\xEE" + rgb)[2:], 2, 2, 3),
        ):
            norm = normalize_source(candidate)
            self.assertIsInstance(norm, MemoryImageSource)
            assert isinstance(norm, MemoryImageSource)
            self.assertEqual((norm.width, norm.height, norm.channels, norm.stride_bytes), (2, 2, 3, 0))
            self.assertEqual(ctypes.string_at(norm.ptr, norm.data_len), rgb)

        # BGR channel swap on 2x1 RGB & RGBA
        bgr3 = bytes([10, 20, 30, 40, 50, 60])
        norm_bgr = normalize_source(folo.ImageInput(bgr3, 2, 1, 3, bgr=True))
        assert isinstance(norm_bgr, MemoryImageSource)
        self.assertEqual(ctypes.string_at(norm_bgr.ptr, norm_bgr.data_len), bytes([30, 20, 10, 60, 50, 40]))

        bgr4 = bytes([1, 2, 3, 255, 4, 5, 6, 128])
        norm_bgra = normalize_source((bgr4, 2, 1, 4), bgr=True)
        assert isinstance(norm_bgra, MemoryImageSource)
        self.assertEqual(
            ctypes.string_at(norm_bgra.ptr, norm_bgra.data_len),
            bytes([3, 2, 1, 255, 6, 5, 4, 128]),
        )

        # Duck-typed __array_interface__ zero-copy (contiguous & row-strided)
        buf = bytearray(rgb)
        fake_arr = _FakeArray(buf, (2, 2, 3), "|u1", strides=None)
        norm_arr = normalize_source(fake_arr)
        assert isinstance(norm_arr, MemoryImageSource)
        self.assertEqual(norm_arr.ptr, fake_arr.__array_interface__["data"][0])

        # Row-strided duck array (row stride 10 > 6) stays zero-copy!
        padded = bytearray(20)
        padded[0:6] = rgb[0:6]
        padded[10:16] = rgb[6:12]
        strided_arr = _FakeArray(padded, (2, 2, 3), "|u1", strides=(10, 3, 1))
        norm_strided = normalize_source(strided_arr)
        assert isinstance(norm_strided, MemoryImageSource)
        self.assertEqual(norm_strided.ptr, strided_arr.__array_interface__["data"][0])
        self.assertEqual(norm_strided.stride_bytes, 10)
        tight_bytes, w, h = norm_strided.to_tight_rgb_bytes()
        self.assertEqual((tight_bytes, w, h), (rgb, 2, 2))

        # Duck-typed PIL image (grayscale auto-converts to RGB)
        fake_pil = _FakePilImage(2, 1, "L", bytes([10, 200]))
        norm_pil = normalize_source(fake_pil)
        assert isinstance(norm_pil, MemoryImageSource)
        self.assertEqual(ctypes.string_at(norm_pil.ptr, norm_pil.data_len), bytes([10, 10, 10, 200, 200, 200]))

    def test_invalid_image_inputs_rejected(self) -> None:
        for bad in (
            b"123456",  # raw bytes without dimensions
            (b"123", 0, 2, 3),  # zero width
            (b"123456", 2, 1, 2),  # bad channels
            (b"12345", 2, 1, 3),  # wrong tight length
            (b"123456", 2, 1, 3, 4),  # stride < row_bytes
            _FakeArray(bytearray(8), (2, 2, 2), "|u1"),  # 2 channels
            _FakeArray(bytearray(12), (2, 2, 3), "<f4"),  # float32 instead of uint8
            _FakeArray(bytearray(4), (2, 2), "|u1"),  # 2D instead of 3D
            12345,  # unsupported type
        ):
            with self.assertRaises(FoloInvalidImageError, msg=f"expected FoloInvalidImageError for {bad!r}"):
                normalize_source(bad)


class TestTrackerAndLoadErrors(unittest.TestCase):
    def test_tracker_lifecycle_update_coasting_and_reset(self) -> None:
        with folo.Tracker(high_thresh=0.5, low_thresh=0.1, new_track_thresh=0.6, track_buffer=5, min_hits=1) as trk:
            self.assertFalse(trk.closed)
            first_id = None
            for step in range(4):
                x = 40.0 + step * 8.0
                # Test DetectionBox, tuple, and dict coercion across steps
                if step == 0:
                    dets = [folo.DetectionBox(x, 50.0, x + 40.0, 110.0, 0.92, 0, class_name="person")]
                elif step == 1:
                    dets = [(x, 50.0, x + 40.0, 110.0, 0.91, 0)]
                else:
                    dets = [{"x1": x, "y1": 50.0, "x2": x + 40.0, "y2": 110.0, "conf": 0.90, "class_id": 0}]
                res = trk.update(dets)
                self.assertEqual(res.frame_id, step + 1)
                self.assertEqual(len(res), 1)
                box = res[0]
                if first_id is None:
                    first_id = box.track_id
                self.assertEqual(box.track_id, first_id)
                self.assertEqual(box.hits, step + 1)
                self.assertEqual(box.class_name, "person")

            # Empty frame coasts the track
            coasting = trk.update([])
            self.assertEqual(len(coasting), 0)
            self.assertEqual(coasting.lost_count, 1)

            # Reset clears state and restarts IDs at 1
            trk.reset()
            after = trk.update([(10.0, 10.0, 60.0, 60.0, 0.95, 2)], class_names=["a", "b", "bicycle"])
            self.assertEqual(after.frame_id, 1)
            self.assertEqual(len(after), 1)
            self.assertEqual(after[0].track_id, 1)
            self.assertEqual(after[0].class_name, "bicycle")

        self.assertTrue(trk.closed)
        trk.close()  # idempotent
        with self.assertRaises(FoloInvalidHandleError):
            trk.update([])
        with self.assertRaises(FoloInvalidHandleError):
            trk.reset()

    def test_tracker_validation_and_edge_cases(self) -> None:
        with self.assertRaises(FoloInvalidConfigError):
            folo.Tracker(min_hits=0)
        with folo.Tracker(high_thresh=0.05, min_hits=2, class_aware=False) as trk:
            # NaN & inverted boxes do not crash; min_hits=2 holds frame 1 tentative
            r1 = trk.update(
                [
                    (10.0, 10.0, 50.0, 50.0, 0.85, 0),
                    (math.nan, 0.0, 10.0, 10.0, 0.90, 0),
                    (60.0, 60.0, 20.0, 20.0, 0.90, 0),
                ]
            )
            self.assertEqual(len(r1), 0)
            r2 = trk.update([(12.0, 11.0, 52.0, 51.0, 0.85, 7)])
            self.assertEqual(len(r2), 1)
            self.assertEqual(r2[0].hits, 2)
            with self.assertRaises(FoloInvalidConfigError):
                trk.update("not-a-list")  # type: ignore[arg-type]

    def test_detector_load_error_mapping(self) -> None:
        with self.assertRaises(FoloInvalidConfigError) as ctx:
            folo.Detector("", device="cpu")
        self.assertEqual(ctx.exception.status, FoloStatus.INVALID_CONFIG)

        with self.assertRaises(FoloIoError) as ctx_io:
            folo.Detector("/nonexistent/does_not_exist.folo", device="cpu")
        self.assertEqual(ctx_io.exception.status, FoloStatus.IO)

        with self.assertRaises(FoloDeviceNotFoundError) as ctx_dev:
            folo.Detector("/nonexistent/does_not_exist.folo", device="gpu:9999")
        self.assertEqual(ctx_dev.exception.status, FoloStatus.DEVICE_NOT_FOUND)

        with self.assertRaises(FoloInvalidConfigError):
            folo.Detector("/nonexistent/does_not_exist.folo", device="cpu", precision="bf16")


if __name__ == "__main__":
    unittest.main()
