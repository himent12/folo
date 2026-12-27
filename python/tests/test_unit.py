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
    _candidate_paths,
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

    def __init__(
        self,
        buf: bytearray,
        shape: tuple[int, ...],
        typestr: str = "|u1",
        strides=None,
        offset: int = 0,
    ) -> None:
        self._buf = buf
        self._arr = (ctypes.c_uint8 * len(buf)).from_buffer(buf)
        self.__array_interface__ = {
            "version": 3,
            "shape": shape,
            "typestr": typestr,
            "data": (ctypes.addressof(self._arr), False),
            "strides": strides,
            "offset": offset,
        }


class _FakePilImage:
    """Minimal duck-typed PIL.Image.Image exposing ``__array_interface__`` like real Pillow."""

    def __init__(self, width: int, height: int, mode: str, raw: bytes) -> None:
        self.size = (width, height)
        self.mode = mode
        self._raw = raw

    @property
    def __array_interface__(self) -> dict[str, object]:
        shape: tuple[int, ...] = (self.size[1], self.size[0]) if self.mode == "L" else (self.size[1], self.size[0], 4)
        return {"version": 3, "shape": shape, "typestr": "|u1", "data": self._raw}

    def tobytes(self) -> bytes:
        return self._raw

    def convert(self, target: str) -> _FakePilImage:
        if target == "RGB" and self.mode == "L":
            rgb = bytes(v for p in self._raw for v in (p, p, p))
            return _FakePilImage(self.size[0], self.size[1], "RGB", rgb)
        if target == "RGB" and self.mode == "CMYK":
            out = bytearray()
            for i in range(0, len(self._raw), 4):
                c, m, y, k = self._raw[i : i + 4]
                out.extend((255 - min(255, c + k), 255 - min(255, m + k), 255 - min(255, y + k)))
            return _FakePilImage(self.size[0], self.size[1], "RGB", bytes(out))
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

    def test_library_discovery_ignores_untrusted_cwd_checkout(self) -> None:
        import os

        tmp = _helpers.make_temp_dir("cwd-sec")
        self.addCleanup(_helpers.remove_temp_dir, tmp)
        (tmp / "Cargo.toml").write_text("[workspace]\n", encoding="utf-8")
        (tmp / "crates" / "folo-ffi").mkdir(parents=True)
        (tmp / "target" / "release").mkdir(parents=True)
        prev_cwd = os.getcwd()
        try:
            os.chdir(tmp)
            candidates = _candidate_paths()
        finally:
            os.chdir(prev_cwd)
        resolved_tmp = tmp.resolve()
        for cand in candidates:
            self.assertNotIn(resolved_tmp, cand.resolve().parents)

    def test_detection_box_geometry_properties(self) -> None:
        box = folo.DetectionBox(x1=10.0, y1=20.0, x2=50.0, y2=80.0, conf=0.875, class_id=2, class_name="car")
        self.assertEqual(box.score, 0.875)
        self.assertEqual(box.xyxy, (10.0, 20.0, 50.0, 80.0))
        self.assertEqual(box.xywh, (30.0, 50.0, 40.0, 60.0))
        self.assertEqual(box.tlwh, (10.0, 20.0, 40.0, 60.0))
        self.assertAlmostEqual(box.area, 2400.0)


def _memory(source: object, *, bgr: bool = False) -> MemoryImageSource:
    norm = normalize_source(source, bgr=bgr)
    assert isinstance(norm, MemoryImageSource)
    return norm


def _pixels(norm: MemoryImageSource) -> bytes:
    return ctypes.string_at(norm.ptr, norm.data_len)


class TestImageNormalization(unittest.TestCase):
    def test_bgra_swaps_only_red_and_blue_and_skips_padding(self) -> None:
        width, height = 17, 3
        row = width * 4
        pixels = bytes((i * 73 + 19) % 256 for i in range(row * height))
        expected = bytes(pixels[i + c] for i in range(0, len(pixels), 4) for c in (2, 1, 0, 3))
        for stride, extra in ((0, 0), (row, 5), (row + 7, 0), (row + 7, 7)):
            gap = bytes(max(0, stride - row))
            packed = gap.join(pixels[i : i + row] for i in range(0, len(pixels), row))
            raw = bytearray(b"!" + packed + bytes(extra))
            buf = memoryview(raw)[1:]
            norm = normalize_source((buf, width, height, 4, stride), bgr=True)
            assert isinstance(norm, MemoryImageSource)
            self.assertEqual((norm.width, norm.height, norm.channels, norm.stride_bytes), (width, height, 4, 0))
            self.assertEqual(ctypes.string_at(norm.ptr, norm.data_len), expected)
            self.assertEqual(buf, packed + bytes(extra))
            with self.assertRaises(FoloInvalidImageError):
                normalize_source((packed[:-1], width, height, 4, stride), bgr=True)
        with self.assertRaises(FoloInvalidImageError):
            normalize_source((pixels + b"!", width, height, 4), bgr=True)

        # Temporary memoryviews must be released even when a bytearray fails validation.
        short_buf = bytearray(pixels[:-1])
        try:
            normalize_source((short_buf, width, height, 4), bgr=True)
        except FoloInvalidImageError:
            short_buf.append(0)
        else:
            self.fail("expected FoloInvalidImageError for short BGRA bytearray")

    def test_bgra_array_buffers_and_fallbacks(self) -> None:
        raw = bytearray(range(24))
        shape = (2, 3, 4)
        # A duck array without a buffer must still use its array-interface pointer.
        # The buffer protocol can describe a flat byte stream while the array
        # interface describes an image starting after a leading sentinel byte.
        class FlatArray(bytearray):
            pass

        flat_storage = bytearray(b"\xff") + raw
        flat = FlatArray(flat_storage)
        flat_iface = dict(_FakeArray(flat_storage, shape).__array_interface__)
        flat_iface["data"] = (flat_iface["data"][0] + 1, False)
        flat.__array_interface__ = flat_iface
        sources = [_FakeArray(raw, shape, "|u1"), flat]
        try:
            import numpy as np  # type: ignore[import-not-found]
        except ImportError:
            pass
        else:
            packed = np.frombuffer(bytes(raw), dtype=np.uint8).reshape(shape)
            sliced = np.frombuffer(b"!" + bytes(raw), dtype=np.uint8)[1:].reshape(shape)
            padded = np.pad(packed, ((0, 0), (0, 1), (0, 0)))[:, :3, :]
            sources.extend([packed, sliced, padded])

            # Masked BGRA arrays must preserve fill_value consistently across packed and strided layouts.
            mask = np.zeros(shape, dtype=bool)
            mask[0, 0, 0] = True
            packed_ma = np.ma.masked_array(packed.copy(), mask=mask, fill_value=99)
            strided_ma = np.ma.masked_array(
                np.pad(packed, ((0, 0), (0, 1), (0, 0))),
                mask=np.pad(mask, ((0, 0), (0, 1), (0, 0))),
                fill_value=99,
            )[:, :3, :]
            packed_ma_norm = normalize_source(packed_ma, bgr=True)
            strided_ma_norm = normalize_source(strided_ma, bgr=True)
            assert isinstance(packed_ma_norm, MemoryImageSource)
            assert isinstance(strided_ma_norm, MemoryImageSource)
            packed_ma_bytes = ctypes.string_at(packed_ma_norm.ptr, packed_ma_norm.data_len)
            strided_ma_bytes = ctypes.string_at(strided_ma_norm.ptr, strided_ma_norm.data_len)
            self.assertEqual(packed_ma_bytes, strided_ma_bytes)
            self.assertEqual(list(packed_ma_bytes[:4]), [2, 1, 99, 3])
        expected = bytes(raw[i + c] for i in range(0, len(raw), 4) for c in (2, 1, 0, 3))
        for source in sources:
            norm = normalize_source(source, bgr=True)
            assert isinstance(norm, MemoryImageSource)
            self.assertEqual(ctypes.string_at(norm.ptr, norm.data_len), expected)
        # Fallback path must release the temporary memoryview before returning.
        flat.append(0)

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
            norm = _memory(candidate)
            self.assertIsInstance(norm, MemoryImageSource)
            self.assertEqual((norm.width, norm.height, norm.channels, norm.stride_bytes), (2, 2, 3, 0))
            self.assertEqual(_pixels(norm), rgb)

        # BGR channel swap on 2x1 RGB & RGBA
        bgr3 = bytes([10, 20, 30, 40, 50, 60])
        norm_bgr = _memory(folo.ImageInput(bgr3, 2, 1, 3, bgr=True))
        self.assertEqual(_pixels(norm_bgr), bytes([30, 20, 10, 60, 50, 40]))

        bgr4 = bytes([1, 2, 3, 255, 4, 5, 6, 128])
        norm_bgra = _memory((bgr4, 2, 1, 4), bgr=True)
        self.assertEqual(
            _pixels(norm_bgra),
            bytes([3, 2, 1, 255, 6, 5, 4, 128]),
        )

        padded_bgra = bytearray(bgr4[:4] + b"\xaa\xbb" + bgr4[4:])
        swapped = _memory(folo.ImageInput(padded_bgra, 1, 2, 4, stride_bytes=6, bgr=True))
        self.assertEqual(_pixels(swapped), _pixels(norm_bgra))
        self.assertEqual(padded_bgra, bgr4[:4] + b"\xaa\xbb" + bgr4[4:])

        # Duck-typed __array_interface__ zero-copy (contiguous, offset, row-strided, and bgr=True without tobytes)
        buf = bytearray(rgb)
        fake_arr = _FakeArray(buf, (2, 2, 3), "|u1", strides=None)
        norm_arr = _memory(fake_arr)
        self.assertEqual(norm_arr.ptr, fake_arr.__array_interface__["data"][0])

        # Offset support in __array_interface__
        offset_buf = bytearray(b"\xAA\xBB\xCC" + rgb)
        offset_arr = _FakeArray(offset_buf, (2, 2, 3), "|u1", strides=None, offset=3)
        norm_off = _memory(offset_arr)
        self.assertEqual(_pixels(norm_off), rgb)

        # Duck-typed __array_interface__ without tobytes() still works with bgr=True
        fake_bgr = _FakeArray(bytearray([10, 20, 30, 40, 50, 60]), (1, 2, 3), "|u1", strides=None)
        norm_fake_bgr = _memory(fake_bgr, bgr=True)
        self.assertEqual(
            _pixels(norm_fake_bgr),
            bytes([30, 20, 10, 60, 50, 40]),
        )

        # Non-contiguous stepped memoryview with bgr=True succeeds cleanly
        stepped_mv = memoryview(bytearray([10, 0, 20, 0, 30, 0]))[::2]
        norm_stepped = _memory(folo.ImageInput(stepped_mv, 1, 1, 3, bgr=True))
        self.assertEqual(_pixels(norm_stepped), bytes([30, 20, 10]))

        # Non-contiguous 3-D strided memoryview (e.g. memoryview(frame[::2])) resets stride when packed
        rows4 = bytearray(4 * 2 * 3)
        for r in range(4):
            for c in range(2):
                off = (r * 2 + c) * 3
                rows4[off : off + 3] = bytes([r * 10 + c, r * 10 + c + 1, r * 10 + c + 2])
        mv_3d = memoryview(rows4).cast("B", shape=(4, 2, 3))[::2]
        self.assertFalse(mv_3d.c_contiguous)
        expected_rgb = bytes(rows4[0:6] + rows4[12:18])
        norm_mv3d_rgb = _memory(folo.ImageInput(mv_3d, 2, 2, 3, stride_bytes=12, bgr=False))
        self.assertEqual(norm_mv3d_rgb.stride_bytes, 0)
        self.assertEqual(_pixels(norm_mv3d_rgb), expected_rgb)

        norm_mv3d_bgr = _memory(folo.ImageInput(mv_3d, 2, 2, 3, stride_bytes=12, bgr=True))
        self.assertEqual(norm_mv3d_bgr.stride_bytes, 0)
        expected_bgr = bytearray(expected_rgb)
        expected_bgr[0::3], expected_bgr[2::3] = expected_rgb[2::3], expected_rgb[0::3]
        self.assertEqual(_pixels(norm_mv3d_bgr), bytes(expected_bgr))

        # Non-contiguous 2-D padded byte memoryview preserves per-row padding width when packed
        rows4_pad = _helpers.pad_rows(bytes(rows4), 6, 4, 8, fill=bytes([0xAA, 0xBB]))
        mv_2d_pad = memoryview(rows4_pad).cast("B", shape=(4, 8))[::2]
        self.assertFalse(mv_2d_pad.c_contiguous)
        for declared_stride in (8, 16):
            norm_pad_rgb = _memory(folo.ImageInput(mv_2d_pad, 2, 2, 3, stride_bytes=declared_stride))
            self.assertEqual((norm_pad_rgb.stride_bytes, norm_pad_rgb.to_tight_rgb_bytes()), (8, (expected_rgb, 2, 2)))
            norm_pad_bgr = _memory(folo.ImageInput(mv_2d_pad, 2, 2, 3, stride_bytes=declared_stride, bgr=True))
            self.assertEqual((norm_pad_bgr.stride_bytes, _pixels(norm_pad_bgr)), (0, bytes(expected_bgr)))
        # Explicit tight (stride_bytes=0) still rejects a padded 2-D view cleanly
        with self.assertRaises(FoloInvalidImageError):
            _memory(folo.ImageInput(mv_2d_pad, 2, 2, 3, stride_bytes=0))

        # Row-strided duck array (row stride 10 > 6) stays zero-copy!
        padded = _helpers.pad_rows(rgb, 6, 2, 10)
        strided_arr = _FakeArray(padded, (2, 2, 3), "|u1", strides=(10, 3, 1))
        norm_strided = _memory(strided_arr)
        self.assertEqual((norm_strided.ptr, norm_strided.stride_bytes), (strided_arr.__array_interface__["data"][0], 10))
        self.assertEqual(norm_strided.to_tight_rgb_bytes(), (rgb, 2, 2))

        swapped = _memory(strided_arr, bgr=True)
        self.assertEqual((swapped.stride_bytes, _pixels(swapped)), (0, bytes([2, 1, 0, 5, 4, 3, 8, 7, 6, 11, 10, 9])))

        # Explicit tight stride with trailing bytes trims cleanly in to_tight_rgb_bytes()
        norm_trailing = _memory(folo.ImageInput(rgb + b"\x99\x88\x77\x66", 2, 2, 3, stride_bytes=6))
        self.assertEqual(norm_trailing.to_tight_rgb_bytes(), (rgb, 2, 2))

        # Duck-typed PIL image WITH __array_interface__ still dispatches to PIL adapter (L and CMYK)!
        fake_pil = _FakePilImage(2, 1, "L", bytes([10, 200]))
        norm_pil = _memory(fake_pil)
        self.assertEqual(_pixels(norm_pil), bytes([10, 10, 10, 200, 200, 200]))

        fake_cmyk = _FakePilImage(1, 1, "CMYK", bytes([0, 255, 255, 0]))
        norm_cmyk = _memory(fake_cmyk)
        self.assertEqual((norm_cmyk.channels, _pixels(norm_cmyk)), (3, bytes([255, 0, 0])))

    def test_writable_buffer_stays_borrowed_until_source_is_released(self) -> None:
        for offset in (0, 2):
            data = bytearray(offset + 6)
            norm = _memory((memoryview(data)[offset:] if offset else data, 2, 1))
            data[offset] = 42
            self.assertEqual(_pixels(norm)[0], 42)
            with self.assertRaises(BufferError):
                data.append(1)
            del norm
            data.append(1)

    def test_short_strided_buffer_diagnostics(self) -> None:
        for bgr, expected in (
            (False, "strided image buffer too short: expected >= 14 bytes, got 12"),
            (True, "image buffer length (12) is smaller than required (14 bytes)"),
        ):
            with self.subTest(bgr=bgr), self.assertRaises(FoloInvalidImageError) as ctx:
                normalize_source(folo.ImageInput(bytes(12), 2, 2, stride_bytes=8, bgr=bgr))
            self.assertEqual(ctx.exception.message, expected)

    def test_invalid_image_inputs_rejected(self) -> None:
        for bad in (
            b"123456",  # raw bytes without dimensions
            (b"123", 0, 2, 3),  # zero width
            (b"123", 1.9, 1, 3),  # float dimension
            (b"123", "1", 1, 3),  # string dimension
            (b"123", True, 1, 3),  # bool dimension
            (b"123", 2**32, 1, 3),  # uint32 overflow
            (b"123456", 2, 1, 2),  # bad channels
            (b"12345", 2, 1, 3),  # wrong tight length
            folo.ImageInput(b"1234", 1, 1, 3, bgr=True),  # excess tight length with bgr=True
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

            # Empty frame coasts the track; reacquisition preserves track_id AND cached class_name
            coasting = trk.update([])
            self.assertEqual(len(coasting), 0)
            self.assertEqual(coasting.lost_count, 1)
            reacq = trk.update([(72.0, 50.0, 112.0, 110.0, 0.90, 0)])
            self.assertEqual(len(reacq), 1)
            self.assertEqual(reacq[0].track_id, first_id)
            self.assertEqual(reacq[0].class_name, "person")

            # Reset clears state, restarts IDs at 1, and clears cached class names
            trk.reset()
            after_reset_unnamed = trk.update([(10.0, 10.0, 60.0, 60.0, 0.95, 0)])
            self.assertEqual(after_reset_unnamed.frame_id, 1)
            self.assertEqual(after_reset_unnamed[0].track_id, 1)
            self.assertEqual(after_reset_unnamed[0].class_name, "")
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
            for bad_args, bad_kwargs in (
                (("not-a-list",), {}),
                (([(0.0, 0.0, 10.0, 10.0, 0.9, 2**32)],), {}),
                (([(0.0, 0.0, 10.0, 10.0, "bad", 0)],), {}),
                (([folo.DetectionBox(0.0, 0.0, 10.0, 10.0, 0.9, True)],), {}),  # type: ignore[arg-type]
                (([folo.DetectionBox(0.0, 0.0, 10.0, 10.0, 0.9, 1.5)],), {}),  # type: ignore[arg-type]
                (([(0.0, 0.0, 10.0, 10.0, 0.9, 0)],), {"class_names": "person"}),
            ):
                with self.assertRaises(FoloInvalidConfigError):
                    trk.update(*bad_args, **bad_kwargs)  # type: ignore[arg-type]

    def test_profile_report_schema_and_strict_bool_options(self) -> None:
        raw = {
            "arch": "folo-n", "device": "cpu", "precision": "f32", "task": "predict",
            "probe_size": {"width": 640, "height": 426}, "probe_source": "image",
            "warmup": 1, "repeats": 3, "budget_ms": 50.0, "recommended": "balanced",
            "selected": "balanced", "overridden": False, "meets_budget": True, "reason": "fits budget",
            "presets": [{
                "preset": "balanced", "median_ms": 20.0, "p90_ms": 22.0, "p95_ms": 23.0,
                "min_ms": 19.0, "max_ms": 24.0, "preprocess_ms": 1.0, "inference_ms": 18.0,
                "postprocess_ms": 1.0, "mean_detections": 18.0, "meets_budget": True,
                "effective": {
                    "preset": "balanced", "task": "predict", "checkpoint_profile": "coco_o2m",
                    "imgsz": 640, "rect": True, "conf": 0.25, "iou": 0.78, "max_det": 300,
                    "multi_label": False, "head": "o2m", "fusion": "sebf", "fusion_iou": 0.78,
                    "score": "dfl-rank", "nms_kind": "soft_gaussian", "nms_sigma": 0.5,
                    "iou_alpha": 0.0, "refine_edges": False,
                },
            }],
        }
        self.assertIs(type(folo.ProfileReport.from_dict({"budget_ms": 50}).budget_ms), int)
        rep = folo.ProfileReport.from_dict(raw)
        self.assertEqual((rep.arch, rep.probe_width, rep.probe_height, rep.checkpoint_profile), ("folo-n", 640, 426, "coco_o2m"))
        self.assertEqual(len(rep.presets), 1)
        e = rep.presets[0]
        for got, want in (
            (e.fps, 50.0), (e.p95_ms, 23.0), (e.preprocess_ms, 1.0),
            (e.inference_ms, 18.0), (e.postprocess_ms, 1.0), (e.mean_detections, 18.0),
            (e.effective.nms_sigma or 0.0, 0.5),
        ):
            self.assertAlmostEqual(got, want)
        self.assertTrue(e.meets_budget)

        # Non-bool flags and duplicate per_class_conf keys are rejected cleanly
        with self.assertRaises(FoloInvalidConfigError):
            folo.export("a.folo", "onnx", "b.onnx", half="false")  # type: ignore[arg-type]
        with self.assertRaises(FoloInvalidConfigError):
            folo.Detector("a.folo", device="cpu", tensor_cores="yes")  # type: ignore[arg-type]

    def test_detector_load_error_mapping(self) -> None:
        missing = "/nonexistent/does_not_exist.folo"
        for args, kwargs, exc_cls, status in (
            (("",), {"device": "cpu"}, FoloInvalidConfigError, FoloStatus.INVALID_CONFIG),
            ((missing,), {"device": "cpu"}, FoloIoError, FoloStatus.IO),
            ((missing,), {"device": "gpu:9999"}, FoloDeviceNotFoundError, FoloStatus.DEVICE_NOT_FOUND),
            ((missing,), {"device": "cpu", "precision": "bf16"}, FoloInvalidConfigError, FoloStatus.INVALID_CONFIG),
        ):
            with self.assertRaises(exc_cls) as ctx:
                folo.Detector(*args, **kwargs)
            self.assertEqual(ctx.exception.status, status)


if __name__ == "__main__":
    unittest.main()
