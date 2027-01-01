"""Unit, ABI, error-handling, image-normalization, and ByteTrack tests (zero external deps)."""

from __future__ import annotations

import ctypes, gc, io, math, os, re, sys, types, unittest
from typing import Any
from unittest import mock

import _helpers  # noqa: F401 - ensures python/ is on sys.path
import folo
from folo._ffi import (
    CFoloBatchPrediction, CFoloClassifyResult, CFoloClassScore, CFoloClassShare, CFoloDepthResult, CFoloDetection, CFoloImageView,
    CFoloMask, CFoloObbDetection, CFoloObbResult, CFoloPoseResult, CFoloPrediction, CFoloSegmentResult, CFoloSemsegResult,
    CFoloTiming, CFoloTrackedDetection, CFoloTrackList, FoloLib, _NativeHandle, _candidate_paths, encode_cstr,
)
from folo._images import FileImageSource, MemoryImageSource, normalize_source, runs_no_user_code
from folo._pillow import _ArrowArray, _ArrowSchema, borrow_pixels
from folo.errors import (
    FoloDeviceNotFoundError, FoloInvalidConfigError, FoloInvalidHandleError,
    FoloInvalidImageError, FoloIoError, FoloLibraryNotFoundError, FoloStatus,
)


class _FakeArray:
    """Minimal duck-typed object implementing ``__array_interface__`` without importing NumPy."""

    def __init__(self, buf: bytearray, shape: tuple[int, ...], typestr: str = "|u1", strides=None, offset: int = 0) -> None:
        self._buf, self._arr = buf, (ctypes.c_uint8 * len(buf)).from_buffer(buf)
        self.__array_interface__ = {
            "version": 3, "shape": shape, "typestr": typestr,
            "data": (ctypes.addressof(self._arr), False), "strides": strides, "offset": offset,
        }


class _FakePilImage:
    """Minimal duck-typed PIL.Image.Image exposing ``__array_interface__`` like real Pillow."""

    def __init__(self, width: int, height: int, mode: str, raw: bytes) -> None:
        self.size, self.mode, self._raw = (width, height), mode, raw

    @property
    def __array_interface__(self) -> dict[str, object]:
        shape: tuple[int, ...] = (self.size[1], self.size[0]) if self.mode == "L" else (self.size[1], self.size[0], 4)
        return {"version": 3, "shape": shape, "typestr": "|u1", "data": self._raw}

    def tobytes(self) -> bytes: return self._raw

    def convert(self, target: str) -> _FakePilImage:
        if target == "RGB" and self.mode == "L":
            return _FakePilImage(*self.size, "RGB", bytes(v for p in self._raw for v in (p, p, p)))
        if target == "RGB" and self.mode == "CMYK":
            out = bytes(255 - min(255, self._raw[i + j] + self._raw[i + 3]) for i in range(0, len(self._raw), 4) for j in range(3))
            return _FakePilImage(*self.size, "RGB", out)
        raise ValueError(f"unsupported fake conversion {self.mode} -> {target}")


def _pillow(version: object) -> object:
    """Makes the SDK see this version of Pillow, installed or not."""
    return mock.patch.dict(sys.modules, {"PIL": types.SimpleNamespace(__version__=version)})


def _batch_pixels(sources: object) -> list[bytes]:
    """The RGB pixels that ``predict_batch`` hands to the native library once it has read every source."""
    detector = object.__new__(folo.Detector)
    _NativeHandle.__init__(detector, None, "Detector", lambda handle: None)  # type: ignore[arg-type]
    detector._handle = ctypes.c_void_p(1)
    run = lambda handle, items, opts: [i.to_tight_rgb_bytes()[0] for i in items]
    with mock.patch.object(detector, "_run_batch_unlocked", run): return detector.predict_batch(sources)  # type: ignore[arg-type,return-value]


def _memory(source: object, *, bgr: bool = False) -> MemoryImageSource:
    norm = normalize_source(source, bgr=bgr)
    assert isinstance(norm, MemoryImageSource)
    return norm


def _pixels(norm: MemoryImageSource) -> bytes: return ctypes.string_at(norm.ptr, norm.data_len)


def _in_rgb(norm: MemoryImageSource) -> bytes:
    """The pixels that the native library reads through the view: red first, alpha kept, no padding."""
    view = norm.to_c_view()
    count, blue_first = view.channels & 0xFF, view.channels > 0xFF
    raw, stride = ctypes.string_at(view.data, view.data_len), view.stride_bytes or view.width * count
    rows = b"".join(raw[y * stride : y * stride + view.width * count] for y in range(view.height))
    order = (2, 1, 0, 3)[:count] if blue_first else range(count)
    return bytes(rows[i + c] for i in range(0, len(rows), count) for c in order)


class TestAbiAndDevices(unittest.TestCase):
    @_helpers.needs_library
    def test_abi_and_library_version(self) -> None:
        self.assertEqual((folo.abi_version(), folo.library_version()), (folo.EXPECTED_ABI_VERSION, folo.__version__))

    @_helpers.needs_library
    def test_devices_report(self) -> None:
        rep = folo.devices()
        self.assertIn(rep.default_device, {d.id for d in rep.devices})
        cpu_entries = [d for d in rep.devices if d.id == "cpu" and d.kind == "cpu"]
        self.assertEqual(len(cpu_entries), 1)
        self.assertIsNotNone(cpu_entries[0].int8_kernel)

    def test_ctypes_struct_layouts(self) -> None:
        for st, size in ((CFoloDetection, 24), (CFoloTiming, 32), (CFoloTrackedDetection, 40)):
            self.assertEqual(ctypes.sizeof(st), size)
        for st, min_size in ((CFoloPrediction, 48), (CFoloBatchPrediction, 24), (CFoloImageView, 32), (CFoloTrackList, 24)):
            self.assertGreaterEqual(ctypes.sizeof(st), min_size)

    def test_the_header_and_the_bindings_declare_the_same(self) -> None:
        if not (header := _helpers.REPO_ROOT / "crates/folo-ffi/include/folo.h").is_file(): self.skipTest("no checkout")
        text = re.sub(r"/\*.*?\*/", "", header.read_text("utf-8"), flags=re.S)
        c_types: dict[str, Any] = {
            "uint32_t": ctypes.c_uint32, "uint64_t": ctypes.c_uint64, "size_t": ctypes.c_size_t, "float": ctypes.c_float,
            "double": ctypes.c_double, "float*": ctypes.POINTER(ctypes.c_float), "const char*": ctypes.c_char_p,
            "uint8_t*": ctypes.c_void_p, "const uint8_t*": ctypes.c_void_p, "uint8_t* class_map": ctypes.POINTER(ctypes.c_uint8),
        }
        for struct in (CFoloDetection, CFoloTiming, CFoloPrediction, CFoloBatchPrediction, CFoloImageView, CFoloMask, CFoloSegmentResult,
                       CFoloPoseResult, CFoloClassScore, CFoloClassifyResult, CFoloObbDetection, CFoloObbResult, CFoloClassShare,
                       CFoloSemsegResult, CFoloDepthResult, CFoloTrackedDetection, CFoloTrackList):
            name = struct.__name__[1:]
            body = re.search(r"typedef struct %s \{(.*?)\} %s;" % (name, name), text, re.S)
            assert body is not None, name
            fields: list[Any] = []
            for kind, field, length in re.findall(r"([^;]+?)\s+(\w+)(?:\[(\d+)\])?;", body.group(1)):
                c_type = c_types.get(f"{kind.strip()} {field}") or c_types[kind.strip()]
                fields.append((field, c_type * int(length) if length else c_type))
            self.assertEqual(fields, [tuple(field) for field in struct._fields_], name)
            c_types.update({name: struct, name + "*": ctypes.POINTER(struct)})  # For the structs after it.

        class Library:  # Answers every name but one, and remembers it.
            def __init__(self, missing: str = "") -> None: self.names: list[str] = []; self.missing = missing
            def __getattr__(self, name: str) -> object:
                if name == self.missing: raise AttributeError(name)
                self.names.append(name)
                return types.SimpleNamespace()

        def bind(missing: str = "") -> FoloLib:
            bound = object.__new__(FoloLib); bound.path, bound._cdll = "old.so", Library(missing)  # type: ignore[assignment]
            bound._bind_symbols()
            return bound
        self.assertEqual(sorted(bind()._cdll.names), sorted(set(re.findall(r"\b(folo_\w+)\(", text))))
        # Libraries from before `folo_postprocess` still do everything else. Any other gap is an error.
        older = bind("folo_postprocess")
        self.assertIsNone(older.folo_postprocess)
        self.assertEqual(len(older._cdll.names) + 1, len(bind()._cdll.names))
        for name in ("folo_tracker_update", "folo_depth_load"):
            with self.assertRaisesRegex(FoloLibraryNotFoundError, f"old.so is missing required symbol `{name}`"): bind(name)

    def test_missing_library_and_nul_strings(self) -> None:
        with self.assertRaises(FoloLibraryNotFoundError): folo.devices(lib="/nonexistent/path/to/libfolo_ffi.missing")
        with self.assertRaises(FoloInvalidConfigError): encode_cstr("abc\x00def", name="test")

    def test_library_discovery_ignores_untrusted_cwd_checkout(self) -> None:
        tmp = _helpers.make_temp_dir("cwd-sec"); self.addCleanup(_helpers.remove_temp_dir, tmp)
        (tmp / "Cargo.toml").write_text("[workspace]\n", encoding="utf-8")
        for sub in ("crates/folo-ffi", "target/release"): (tmp / sub).mkdir(parents=True)
        prev_cwd = os.getcwd()
        try:
            os.chdir(tmp); candidates = _candidate_paths()
        finally:
            os.chdir(prev_cwd)
        resolved_tmp = tmp.resolve()
        for cand in candidates: self.assertNotIn(resolved_tmp, cand.resolve().parents)

    def test_detection_box_geometry_properties(self) -> None:
        box = folo.DetectionBox(x1=10.0, y1=20.0, x2=50.0, y2=80.0, conf=0.875, class_id=2, class_name="car")
        self.assertEqual((box.score, box.xyxy, box.xywh, box.tlwh), (0.875, (10.0, 20.0, 50.0, 80.0), (30.0, 50.0, 40.0, 60.0), (10.0, 20.0, 40.0, 60.0)))
        self.assertAlmostEqual(box.area, 2400.0)


class TestImageNormalization(unittest.TestCase):
    def test_bgr_arrays_are_borrowed_where_rgb_ones_are(self) -> None:
        if (np := _helpers.optional_import("numpy")) is None:
            self.skipTest("NumPy not installed")
        for channels in (3, 4):
            frame = np.arange(3 * 7 * channels, dtype=np.uint8).reshape(3, 7, channels)
            readonly = np.frombuffer(b"!" + frame.tobytes(), dtype=np.uint8, offset=1).reshape(frame.shape)
            in_place = [frame, readonly, frame[:, 1:6], readonly[1:], np.pad(frame, ((0, 0), (0, 2), (0, 0)))[:, :7]]
            # A step inside a row, a flip, another order of the axes: nothing that a pointer and a row stride can describe.
            copied = [np.pad(frame, ((0, 0), (0, 0), (0, 2)))[..., :channels], np.asfortranarray(frame), readonly[:, ::2],
                      frame[::-1, ::-1], frame.transpose(1, 0, 2), np.broadcast_to(frame[:1], frame.shape)]
            if channels == 4: copied.append(frame[..., ::-1])  # Alpha first.
            kept = []
            for source, borrowed in [*((s, True) for s in in_place), *((s, False) for s in copied)]:
                with self.subTest(channels=channels, strides=source.strides, writable=source.flags.writeable):
                    height, width, _ = source.shape
                    want = source[..., [2, 1, 0, 3][:channels]].tobytes()
                    norm = _memory(source, bgr=True)
                    self.assertEqual((norm.width, norm.height, norm.channels, norm.to_c_view().channels), (width, height, channels, 0x100 | channels))
                    self.assertEqual(norm.ptr == source.ctypes.data, borrowed)
                    self.assertEqual(_in_rgb(norm), want)
                    self.assertEqual(norm.to_tight_rgb_bytes(), (source[..., 2::-1].tobytes(), width, height))
                    rgb = _memory(source)
                    self.assertEqual((rgb.ptr == norm.ptr, rgb.to_c_view().channels, _in_rgb(rgb)), (borrowed, channels, source.tobytes()))
                    for bgr in (False, True):
                        own = normalize_source(source, bgr=bgr, borrow=False)
                        kept.append((own, want if bgr else source.tobytes()))

            # A capture loop reads the next frame into the same array while its earlier frames wait in a batch.
            frame.fill(0)
            for norm, want in kept:
                self.assertEqual(_in_rgb(norm), want)

    def test_views_of_three_colors_are_borrowed_with_their_order(self) -> None:
        if (np := _helpers.optional_import("numpy")) is None:
            self.skipTest("NumPy not installed")
        def parts() -> tuple[Any, Any]:
            return np.arange(63, dtype=np.uint8).reshape(3, 7, 3), np.arange(84, dtype=np.uint8).reshape(3, 7, 4)
        three, four = parts()
        readonly = np.frombuffer(b"!" + four.tobytes(), dtype=np.uint8, offset=1).reshape(four.shape)
        # Each view with the address of its first pixel in memory, its bytes per pixel and whether it turns the colors around.
        for view, start, size, turned in (
            (three[..., ::-1], three, 3, True), (three[1:, 2:6, ::-1], three[1:, 2:], 3, True), (three[1:2, ::1, ::-1], three[1:], 3, True),
            (four[..., :3], four, 4, False), (four[..., 2::-1], four, 4, True), (four[:2, 1:5, :3], four[:, 1:], 4, False),
            (readonly[..., :3], readonly, 4, False), (readonly[1:, :, 2::-1], readonly[1:], 4, True),
            # The byte after each pixel's blue is the alpha of the next one, and the last pixel has a next one.
            (four[:, :-1, 1:], four[..., 1:], 4, False), (four[:-1, :, :0:-1], four[..., 1:], 4, True),
        ):
            for bgr in (False, True):
                with self.subTest(strides=view.strides, shape=view.shape, bgr=bgr):
                    norm = _memory(view, bgr=bgr)
                    self.assertEqual((norm.ptr, norm.channels, norm.bgr), (start.ctypes.data, size, bgr != turned))
                    want = view[..., ::-1].tobytes() if bgr else view.tobytes()
                    self.assertEqual(norm.to_tight_rgb_bytes(), (want, view.shape[1], view.shape[0]))
                    self.assertEqual(bytes(v for i, v in enumerate(_in_rgb(norm)) if i % size < 3), want)

        # A fourth byte after the last pixel that is not known to be memory is never read, and masked arrays fill what is masked.
        alone = np.lib.stride_tricks.as_strided(four, (3, 7, 3), (28, 4, 1))
        masked = np.ma.masked_array(three, mask=three % 4 == 0, fill_value=231)[..., ::-1]
        for view, pixels in ((four[..., 1:], four[..., 1:]), (four[..., :0:-1], four[..., :0:-1]), (alone, alone), (masked, masked.filled())):
            for bgr in (False, True):
                norm = _memory(view, bgr=bgr)
                self.assertFalse(four.ctypes.data <= norm.ptr < four.ctypes.data + four.nbytes or three.ctypes.data <= norm.ptr < three.ctypes.data + three.nbytes)
                self.assertEqual((norm.channels, norm.to_tight_rgb_bytes()[0]), (3, (pixels[..., ::-1] if bgr else pixels).tobytes()))

        # Copies for a batch do not change with the array.
        kept = [(normalize_source(view, borrow=False), view.tobytes()) for view in (three[..., ::-1], four[..., :3], four[1:, 1:, 2::-1])]
        three.fill(0); four.fill(0)
        for norm, want in kept:
            assert isinstance(norm, MemoryImageSource)
            self.assertEqual(norm.to_tight_rgb_bytes()[0], want)

    def test_an_array_type_cannot_claim_bytes_that_it_does_not_have(self) -> None:
        if (np := _helpers.optional_import("numpy")) is None:
            self.skipTest("NumPy not installed")
        memory = np.arange(200, dtype=np.uint8)
        start, later = memory.ctypes.data, memory[100:]

        class Foreign:
            def __init__(self, strides: Any, address: int, base: Any = None) -> None:
                self.base = base
                self.__array_interface__ = {"shape": (3, 7, 3), "typestr": "|u1", "strides": strides, "data": (address, False), "version": 3}

            def tobytes(self) -> bytes:
                return bytes(63)

        class Derived(np.ndarray):
            base = memory

        # The last pixel of each ends at byte 83. ``base`` starts after it, or holds the next byte but is not known to stay.
        derived = Derived((3, 7, 3), np.uint8, memory[:83].data, 0, (28, 4, 1))
        for name, source, want in (
            ("later base", Foreign((28, 4, 1), start, later), bytes(63)), ("foreign base", Foreign((28, 4, 1), start, memory), bytes(63)),
            ("derived base", derived, derived.tobytes()),
            ("float step", Foreign((21, 3.0, -1), start + 2), bytes(63)), ("float color", Foreign((21, 3, -1.0), start + 2), bytes(63)),
            ("no address 0", Foreign((21, 3, -1), 2), bytes(63)), ("no address -1", Foreign((21, 3, -1), 1), bytes(63)),
        ):
            with self.subTest(name):
                norm = _memory(source)
                self.assertFalse(norm.ptr < 3 or start <= norm.ptr < start + memory.nbytes)
                self.assertEqual((type(norm.channels), norm.data_len, norm.to_tight_rgb_bytes()[0]), (int, 63, want))

    def test_one_bgr_row_may_declare_any_stride(self) -> None:
        _helpers.optional_import("numpy")
        for hidden in ({}, {"numpy": None}):
            with mock.patch.dict(sys.modules, hidden):
                for stride in (6, 7, 1 << 40, 1 << 70):
                    norm = _memory((b"\1\2\3\4\5\6", 2, 1, 3, stride), bgr=True)
                    self.assertEqual((_in_rgb(norm), norm.to_c_view().stride_bytes), (b"\3\2\1\6\5\4", 0))

    def test_readonly_memoryview_is_borrowed_with_numpy(self) -> None:
        pixels = bytes(range(24))
        for offset, stride in ((0, 0), (0, 12), (6, 0)):
            view = memoryview(pixels)[offset : offset + (18 if stride else 12)]
            norm = _memory((view, 2, 2, 3, stride) if stride else (view, 2, 2))
            self.assertEqual((_pixels(norm), norm.stride_bytes), (bytes(view), stride))
            if _helpers.optional_import("numpy") is not None:
                self.assertEqual(norm.ptr, ctypes.cast(pixels, ctypes.c_void_p).value + offset)
        with mock.patch.dict(sys.modules, {"numpy": None}):
            self.assertEqual(_pixels(_memory((memoryview(pixels), 4, 2))), pixels)

    def test_pillow_pixels_are_borrowed_or_copied_exactly(self) -> None:
        if (Image := _helpers.optional_import("PIL.Image")) is None:
            self.skipTest("Pillow not installed")
        def rgb(norm: MemoryImageSource) -> bytes: return norm.to_tight_rgb_bytes()[0]
        raw = bytes((i * 37 + 11) % 256 for i in range(31 * 7 * 4))
        rgba, image = Image.frombytes("RGBA", (31, 7), raw), Image.frombytes("RGB", (31, 7), raw[: 31 * 7 * 3])
        borrowed = _memory(rgba)
        self.assertEqual((borrowed.channels, _pixels(borrowed)), (4, raw))
        # Every kind of storage: loaded, cropped, transposed, converted, resized, and one Pillow cannot export.
        # RGBA buffers are mapped, not copied: exporting them crashed Pillow before 13.
        sources = [image, rgba, image.crop((3, 1, 20, 6)), image.transpose(Image.Transpose.ROTATE_90), image.convert("L"),
                   image.resize((9, 5)), Image.new("RGB", (1, 1), (1, 2, 3))]
        sources += [Image.frombuffer(mode, (31, 7), raw, "raw", mode, 0, step) for mode in ("RGB", "RGBA") for step in (1, -1)]
        if (np := _helpers.optional_import("numpy")) is not None:
            sources.append(Image.fromarray(np.frombuffer(raw, np.uint8).reshape(7, 31, 4)))
        core = _helpers.optional_import("PIL.Image").core
        alignment = core.get_alignment()
        try:
            core.set_alignment(16)  # Rows of 31 pixels then end in padding.
            sources += [image.copy(), rgba.copy()]
        finally: core.set_alignment(alignment)
        for source in sources:
            for refuse in (False, True):
                with self.subTest(mode=source.mode, size=source.size, refuse=refuse), \
                        mock.patch("folo._images.borrow_pixels", side_effect=(lambda *a: None) if refuse else borrow_pixels):
                    self.assertEqual(rgb(_memory(source)), source.convert("RGB").tobytes())
                    self.assertEqual(rgb(_memory(source, bgr=True)), source.convert("RGB").tobytes("raw", "BGR"))
        # The pixels outlive the image, and an image Pillow has yet to decode reports its own error.
        norm = _memory(image.copy()); gc.collect()
        self.assertEqual(rgb(norm), image.tobytes())
        if int(_helpers.optional_import("PIL").__version__.split(".")[0]) >= 13:
            self.assertEqual([type(owner).__name__ for owner in norm.keepalive[1]], ["PyCapsule"] * 2)
        png = io.BytesIO(); image.save(png, "PNG")
        self.assertEqual(rgb(_memory(Image.open(png))), image.tobytes())
        with self.assertRaises(OSError): normalize_source(Image.open(io.BytesIO(png.getvalue()[:60])))

    def test_pillow_images_that_change_when_loaded_or_serialize_themselves(self) -> None:
        if (Image := _helpers.optional_import("PIL.Image")) is None:
            self.skipTest("Pillow not installed")
        image = Image.frombytes("RGB", (5, 3), bytes(range(45)))
        class Lazy(Image.Image):  # type: ignore[misc,name-defined]
            """Has the size and mode of its file's header until it is loaded, as TIFF, EPS and ICO images can."""
            def load(self) -> object:
                self._mode, self._size = self.im.mode, self.im.size
                return super().load()
        class Inverted(Image.Image):  # type: ignore[misc,name-defined]
            def tobytes(self) -> bytes: return bytes(255 - value for value in super().tobytes())
        def of(kind: type, mode: str, size: tuple[int, int]) -> object:
            made = kind(); made.im, made._mode, made._size = image.copy().im, mode, size
            return made
        patched = image.copy(); patched.tobytes = lambda: bytes(45)
        tiff = io.BytesIO(); exif = Image.Exif(); exif[0x0112] = 6  # Rotated by 90 degrees.
        image.save(tiff, "TIFF", exif=exif)
        turned = Image.open(tiff); turned.load()
        cases = ((lambda: of(Lazy, "RGB", (3, 5)), image.size, image.tobytes()), (lambda: of(Lazy, "L", (9, 9)), image.size, image.tobytes()),
                 (lambda: Image.open(tiff), turned.size, turned.tobytes()), (lambda: patched, image.size, bytes(45)),
                 (lambda: of(Inverted, "RGB", (5, 3)), image.size, bytes(255 - value for value in image.tobytes())))
        for make, size, want in cases:
            for bgr in (False, True):
                rgb, width, height = _memory(make(), bgr=bgr).to_tight_rgb_bytes()
                swapped = Image.frombytes("RGB", size, want).tobytes("raw", "BGR") if bgr else want
                self.assertEqual(((width, height), rgb), (size, swapped))

    def test_batches_with_sources_that_run_code_borrow_nothing(self) -> None:
        def seen(first: object, change: object) -> bytes:
            class Mutator(_FakePilImage):
                def tobytes(self) -> bytes: change(); return super().tobytes()  # type: ignore[operator]
            return _batch_pixels([first, Mutator(2, 2, "RGB", bytes(12))])[0]
        _helpers.optional_import("numpy")
        buffer = bytearray(range(12))
        self.assertEqual(seen((memoryview(buffer).toreadonly(), 2, 2), lambda: buffer.__setitem__(0, 99)), bytes(range(12)))
        if (Image := _helpers.optional_import("PIL.Image")) is None: return
        image = Image.frombytes("RGB", (2, 2), bytes(range(12)))
        self.assertEqual(seen(image, lambda: image.paste((9, 9, 9), (0, 0, 2, 2))), bytes(range(12)))

        class Custom(Image.Image): pass  # type: ignore[misc,name-defined]
        array = _FakeArray(bytearray(12), (2, 2, 3))
        for source, plain in ((image, True), ("a.png", True), ((b"", 1, 1), True), (Custom(), False), (array, False), (object(), False)):
            self.assertIs(runs_no_user_code(source), plain, source)

    def test_batches_from_generators_keep_each_frame(self) -> None:
        _helpers.optional_import("numpy")  # Read-only buffers are only ever borrowed once NumPy is loaded.
        seen, buffer, wanted = _batch_pixels, bytearray(12), [bytes([value] * 12) for value in (1, 2, 3)]
        def reused() -> object:
            for value in (1, 2, 3):
                buffer[:] = bytes([value] * 12)
                yield memoryview(buffer).toreadonly(), 2, 2
        self.assertEqual(seen(reused()), wanted)
        self.assertEqual(seen([(memoryview(frame), 2, 2) for frame in wanted]), wanted)
        if (Image := _helpers.optional_import("PIL.Image")) is None: return
        sequence = _helpers.optional_import("PIL.ImageSequence")
        frames = [Image.frombytes("RGB", (8, 8), bytes((i * step) % 256 for i in range(192))) for step in (3, 5, 7)]
        self.assertEqual(seen(frames), [frame.tobytes() for frame in frames])
        for kind in ("TIFF", "PNG", "GIF"):
            file = io.BytesIO(); frames[0].save(file, kind, save_all=True, append_images=frames[1:])
            want = [frame.convert("RGB").tobytes() for frame in sequence.Iterator(Image.open(file))]
            self.assertEqual(len(set(want)), 3)
            self.assertEqual(seen(sequence.Iterator(Image.open(file))), want, kind)

    def test_pillow_export_with_an_unexpected_layout_is_refused(self) -> None:
        exports: list[object] = []
        class Capsules:
            def __init__(self, result: object) -> None: self.result = result
            def __arrow_c_array__(self) -> object:
                exports.append(self.result)
                if isinstance(self.result, Exception): raise self.result
                return self.result
        # Versions whose export crashes, leaks or misreads the image are never asked for it.
        for version in ("9.5.0.post1", "11.1.0", "11.2.1", "12.3.0", "12.99", "", "unknown", None, 13):
            with _pillow(version): self.assertIsNone(borrow_pixels(Capsules(None), 2, 2))
        with mock.patch.dict(sys.modules, {"PIL": None}): self.assertIsNone(borrow_pixels(Capsules(None), 2, 2))
        self.assertEqual(exports, [])
        for version in ("13.0.0", "13.1.0.dev0", "20.0"):
            with _pillow(version): self.assertIsNone(borrow_pixels(Capsules(None), 2, 2))
        self.assertEqual(len(exports), 3)
        supported = _pillow("13.0.0"); supported.start(); self.addCleanup(supported.stop)  # type: ignore[attr-defined]
        for source in (object(), Capsules(ValueError("too big")), Capsules(None), Capsules((1, 2)), Capsules((None,))):
            self.assertIsNone(borrow_pixels(source, 2, 2))

        # Capsules as Pillow makes them for a 2x2 image, then with one field wrong at a time.
        new_capsule = ctypes.PYFUNCTYPE(ctypes.py_object, ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p)(("PyCapsule_New", ctypes.pythonapi))
        def export(form: bytes = b"+w:4", child: bytes = b"C", offset: int = 0, count: int = 4, size: int = 16, null: bool = False,
                   nulls: int = 0, leaf_nulls: int = 0, dictionary: str = "") -> bool:
            pixels = (ctypes.c_uint8 * 16)()
            indexed = {name: ctypes.addressof(pixels) for name in [dictionary]}.get
            leaf_schema = _ArrowSchema(format=child, dictionary=indexed("leaf_schema"))
            buffers = (ctypes.c_void_p * 2)(None, None if null else ctypes.addressof(pixels))
            leaf = _ArrowArray(length=size, null_count=leaf_nulls, n_buffers=2, buffers=buffers, dictionary=indexed("leaf"))
            schema = _ArrowSchema(format=form, n_children=1, dictionary=indexed("schema"), children=(ctypes.POINTER(_ArrowSchema) * 1)(ctypes.pointer(leaf_schema)))
            array = _ArrowArray(length=count, null_count=nulls, offset=offset, n_children=1, dictionary=indexed("array"), children=(ctypes.POINTER(_ArrowArray) * 1)(ctypes.pointer(leaf)))
            capsules = tuple(new_capsule(ctypes.addressof(s), n, None) for s, n in ((schema, b"arrow_schema"), (array, b"arrow_array")))
            borrowed = borrow_pixels(Capsules(capsules), 2, 2)
            self.assertIn(borrowed and borrowed.ptr, (None, ctypes.addressof(pixels)))
            return borrowed is not None
        # Another library may give the shared function other types, which must neither matter nor be changed.
        shared = ctypes.pythonapi.PyCapsule_GetPointer
        with mock.patch.object(shared, "argtypes", [ctypes.c_int]), mock.patch.object(shared, "restype", ctypes.c_int):
            self.assertTrue(export())
            self.assertEqual((shared.argtypes, shared.restype), ([ctypes.c_int], ctypes.c_int))
        for wrong in ({"form": b"+w:3"}, {"form": b"+l"}, {"child": b"c"}, {"child": b"I"}, {"offset": 1}, {"count": 3}, {"size": 12}, {"null": True},
                      {"nulls": 1}, {"nulls": -1}, {"leaf_nulls": 1}, *({"dictionary": name} for name in ("schema", "leaf_schema", "array", "leaf"))):
            self.assertFalse(export(**wrong), wrong)  # type: ignore[arg-type]

    def test_real_pillow_exports_match_their_size(self) -> None:
        if (Image := _helpers.optional_import("PIL.Image")) is None:
            self.skipTest("Pillow not installed")
        safe = int(_helpers.optional_import("PIL").__version__.split(".")[0]) >= 13
        self.assertEqual(borrow_pixels(Image.new("RGB", (4, 3)), 4, 3) is not None, safe)
        self.assertIsNone(borrow_pixels(Image.new("RGB", (4, 3)), 4, 4))
        self.assertIsNone(borrow_pixels(Image.new("L", (4, 3)), 4, 3))

    def test_numpy_bgr_mask_fill_and_validation(self) -> None:
        if (np := _helpers.optional_import("numpy")) is None:
            self.skipTest("NumPy not installed")
        frame = np.arange(18, dtype=np.uint8).reshape(2, 3, 3)
        masked = np.ma.masked_array(frame, mask=frame % 4 == 0, fill_value=231)
        for source in (masked, masked[:, 1:]):
            self.assertEqual(_in_rgb(_memory(source, bgr=True)), source.filled()[..., ::-1].tobytes())
            self.assertEqual(_in_rgb(_memory(source)), source.filled().tobytes())

        class CustomArray(np.ndarray):
            def tobytes(self) -> bytes:
                return b"\xa5" * self.size

        for source in (frame, np.zeros((2, 4, 4), dtype=np.uint8)[:, ::2]):
            custom = source.view(CustomArray)
            self.assertEqual(_in_rgb(_memory(custom, bgr=True)), custom.tobytes())

        for invalid in (frame.astype(np.int8), frame[:0], frame[..., :2]):
            with self.assertRaises(FoloInvalidImageError):
                normalize_source(invalid, bgr=True)

    def test_bgra_buffers_with_and_without_padding(self) -> None:
        width, height, row = 17, 3, 68
        pixels = bytes((i * 73 + 19) % 256 for i in range(row * height))
        raw = _helpers.bgra_to_rgba(pixels)
        for stride, extra in ((0, 0), (row, 5), (row + 7, 0), (row + 7, 7)):
            packed = bytes(max(0, stride - row)).join(pixels[i : i + row] for i in range(0, len(pixels), row))
            buf = memoryview(bytearray(b"!" + packed + bytes(extra)))[1:]
            norm = _memory((buf, width, height, 4, stride), bgr=True)
            self.assertEqual((norm.width, norm.height, norm.channels, norm.stride_bytes, _in_rgb(norm)), (width, height, 4, stride, raw))
            self.assertEqual(norm.to_tight_rgb_bytes()[0], bytes(value for i, value in enumerate(raw) if i % 4 != 3))
            with self.assertRaises(FoloInvalidImageError): normalize_source((packed[:-1], width, height, 4, stride), bgr=True)
        with self.assertRaises(FoloInvalidImageError): normalize_source((pixels + b"!", width, height, 4), bgr=True)
        # Temporary memoryviews must be released even when a bytearray fails validation.
        short_buf = bytearray(pixels[:-1])
        with self.assertRaises(FoloInvalidImageError): normalize_source((short_buf, width, height, 4), bgr=True)
        short_buf.append(0)

    def test_bgra_array_buffers_and_fallbacks(self) -> None:
        raw, shape = bytearray(range(24)), (2, 3, 4)
        class FlatArray(bytearray): pass
        flat_storage = bytearray(b"\xff") + raw
        flat = FlatArray(flat_storage)
        flat_iface = dict(_FakeArray(flat_storage, shape).__array_interface__)
        flat_iface["data"] = (flat_iface["data"][0] + 1, False); flat.__array_interface__ = flat_iface
        sources: list[object] = [_FakeArray(raw, shape, "|u1"), flat]
        if (np := _helpers.optional_import("numpy")) is not None:
            packed = np.frombuffer(bytes(raw), dtype=np.uint8).reshape(shape)
            sliced = np.frombuffer(b"!" + bytes(raw), dtype=np.uint8)[1:].reshape(shape)
            padded = np.pad(packed, ((0, 0), (0, 1), (0, 0)))[:, :3, :]
            sources.extend([packed, sliced, padded])
            mask = np.zeros(shape, dtype=bool); mask[0, 0, 0] = True
            packed_ma = np.ma.masked_array(packed.copy(), mask=mask, fill_value=99)
            strided_ma = np.ma.masked_array(np.pad(packed, ((0, 0), (0, 1), (0, 0))), mask=np.pad(mask, ((0, 0), (0, 1), (0, 0))), fill_value=99)[:, :3, :]
            packed_bytes, strided_bytes = _in_rgb(_memory(packed_ma, bgr=True)), _in_rgb(_memory(strided_ma, bgr=True))
            self.assertEqual((packed_bytes, list(packed_bytes[:4])), (strided_bytes, [2, 1, 99, 3]))
        expected = _helpers.bgra_to_rgba(raw)
        for source in sources: self.assertEqual(_in_rgb(_memory(source, bgr=True)), expected)
        flat.append(0)

    def test_file_raw_tuple_duck_array_and_duck_pil(self) -> None:
        src_path = normalize_source("photo.jpg")
        self.assertIsInstance(src_path, FileImageSource)
        self.assertEqual(src_path.path, "photo.jpg")
        with self.assertRaises(FoloInvalidImageError):
            normalize_source("photo.jpg", bgr=True)

        rgb = bytes(range(12))  # 2x2 RGB
        for candidate in (
            folo.ImageInput(rgb, 2, 2, 3), (rgb, 2, 2), (bytearray(rgb), 2, 2, 3),
            (memoryview(bytearray(b"\xFF\xEE" + rgb))[2:], 2, 2, 3), (memoryview(b"\xFF\xEE" + rgb)[2:], 2, 2, 3),
        ):
            norm = _memory(candidate)
            self.assertEqual((norm.width, norm.height, norm.channels, norm.stride_bytes, _pixels(norm)), (2, 2, 3, 0, rgb))

        bgr3, bgr4 = bytes([10, 20, 30, 40, 50, 60]), bytes([1, 2, 3, 255, 4, 5, 6, 128])
        rgb3, rgba4 = bytes([30, 20, 10, 60, 50, 40]), bytes([3, 2, 1, 255, 6, 5, 4, 128])
        self.assertEqual(_in_rgb(_memory(folo.ImageInput(bgr3, 2, 1, 3, bgr=True))), rgb3)
        self.assertEqual(_in_rgb(_memory((bgr4, 2, 1, 4), bgr=True)), rgba4)
        padded_bgra = bytearray(bgr4[:4] + b"\xaa\xbb" + bgr4[4:])
        self.assertEqual(_in_rgb(_memory(folo.ImageInput(padded_bgra, 1, 2, 4, stride_bytes=6, bgr=True))), rgba4)
        self.assertEqual(padded_bgra, bgr4[:4] + b"\xaa\xbb" + bgr4[4:])

        fake_arr = _FakeArray(bytearray(rgb), (2, 2, 3), "|u1")
        self.assertEqual(_memory(fake_arr).ptr, fake_arr.__array_interface__["data"][0])
        self.assertEqual(_pixels(_memory(_FakeArray(bytearray(b"\xAA\xBB\xCC" + rgb), (2, 2, 3), offset=3))), rgb)
        self.assertEqual(_in_rgb(_memory(_FakeArray(bytearray(bgr3), (1, 2, 3)), bgr=True)), rgb3)

        stepped_mv = memoryview(bytearray([10, 0, 20, 0, 30, 0]))[::2]
        self.assertEqual(_in_rgb(_memory(folo.ImageInput(stepped_mv, 1, 1, 3, bgr=True))), bytes([30, 20, 10]))

        # Non-contiguous 3-D and 2-D padded strided memoryviews
        rows4 = bytearray(b for r in range(4) for c in range(2) for b in (r * 10 + c, r * 10 + c + 1, r * 10 + c + 2))
        mv_3d = memoryview(rows4).cast("B", shape=(4, 2, 3))[::2]
        self.assertFalse(mv_3d.c_contiguous)
        expected_rgb = bytes(rows4[0:6] + rows4[12:18])
        expected_bgr = bytearray(expected_rgb)
        expected_bgr[0::3], expected_bgr[2::3] = expected_rgb[2::3], expected_rgb[0::3]
        for bgr_flag, want in ((False, expected_rgb), (True, bytes(expected_bgr))):
            norm = _memory(folo.ImageInput(mv_3d, 2, 2, 3, stride_bytes=12, bgr=bgr_flag))
            self.assertEqual((norm.stride_bytes, _in_rgb(norm)), (0, want))

        mv_2d_pad = memoryview(_helpers.pad_rows(bytes(rows4), 6, 4, 8, fill=bytes([0xAA, 0xBB]))).cast("B", shape=(4, 8))[::2]
        self.assertFalse(mv_2d_pad.c_contiguous)
        for declared_stride in (8, 16):
            n_rgb = _memory(folo.ImageInput(mv_2d_pad, 2, 2, 3, stride_bytes=declared_stride))
            self.assertEqual((n_rgb.stride_bytes, n_rgb.to_tight_rgb_bytes()), (8, (expected_rgb, 2, 2)))
            n_bgr = _memory(folo.ImageInput(mv_2d_pad, 2, 2, 3, stride_bytes=declared_stride, bgr=True))
            self.assertEqual((n_bgr.stride_bytes, _in_rgb(n_bgr), n_bgr.to_tight_rgb_bytes()[0]), (8, bytes(expected_bgr), bytes(expected_bgr)))
        with self.assertRaises(FoloInvalidImageError):
            _memory(folo.ImageInput(mv_2d_pad, 2, 2, 3, stride_bytes=0))

        # Row-strided duck array (zero-copy) & trailing bytes trim & duck PIL images
        strided_arr = _FakeArray(_helpers.pad_rows(rgb, 6, 2, 10), (2, 2, 3), strides=(10, 3, 1))
        norm_strided = _memory(strided_arr)
        self.assertEqual((norm_strided.ptr, norm_strided.stride_bytes, norm_strided.to_tight_rgb_bytes()),
                         (strided_arr.__array_interface__["data"][0], 10, (rgb, 2, 2)))
        strided_bgr = _memory(strided_arr, bgr=True)
        self.assertEqual((strided_bgr.ptr, strided_bgr.stride_bytes, _in_rgb(strided_bgr)),
                         (norm_strided.ptr, 10, bytes([2, 1, 0, 5, 4, 3, 8, 7, 6, 11, 10, 9])))
        self.assertEqual(_memory(folo.ImageInput(rgb + b"\x99\x88\x77\x66", 2, 2, 3, stride_bytes=6)).to_tight_rgb_bytes(), (rgb, 2, 2))
        self.assertEqual(_pixels(_memory(_FakePilImage(2, 1, "L", bytes([10, 200])))), bytes([10, 10, 10, 200, 200, 200]))
        norm_cmyk = _memory(_FakePilImage(1, 1, "CMYK", bytes([0, 255, 255, 0])))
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
            b"123456", (b"123", 0, 2, 3), (b"123", 1.9, 1, 3), (b"123", "1", 1, 3),
            (b"123", True, 1, 3), (b"123", 2**32, 1, 3), (b"123456", 2, 1, 2),
            (b"12345", 2, 1, 3), folo.ImageInput(b"1234", 1, 1, 3, bgr=True),
            (b"123456", 2, 1, 3, 4), _FakeArray(bytearray(8), (2, 2, 2)),
            _FakeArray(bytearray(12), (2, 2, 3), "<f4"), _FakeArray(bytearray(4), (2, 2)), 12345,
        ):
            with self.assertRaises(FoloInvalidImageError, msg=f"expected FoloInvalidImageError for {bad!r}"):
                normalize_source(bad)


class TestTrackerAndLoadErrors(unittest.TestCase):
    @_helpers.needs_library
    def test_tracker_lifecycle_update_coasting_and_reset(self) -> None:
        with folo.Tracker(high_thresh=0.5, low_thresh=0.1, new_track_thresh=0.6, track_buffer=5, min_hits=1) as trk:
            self.assertFalse(trk.closed)
            first_id = None
            for step in range(4):
                x = 40.0 + step * 8.0
                dets = (
                    [folo.DetectionBox(x, 50.0, x + 40.0, 110.0, 0.92, 0, class_name="person")] if step == 0
                    else [(x, 50.0, x + 40.0, 110.0, 0.91, 0)] if step == 1
                    else [{"x1": x, "y1": 50.0, "x2": x + 40.0, "y2": 110.0, "conf": 0.90, "class_id": 0}]
                )
                res = trk.update(dets)
                self.assertEqual((res.frame_id, len(res)), (step + 1, 1))
                first_id = res[0].track_id if first_id is None else first_id
                self.assertEqual((res[0].track_id, res[0].hits, res[0].class_name), (first_id, step + 1, "person"))

            coasting = trk.update([])
            self.assertEqual((len(coasting), coasting.lost_count), (0, 1))
            reacq = trk.update([(72.0, 50.0, 112.0, 110.0, 0.90, 0)])
            self.assertEqual((len(reacq), reacq[0].track_id, reacq[0].class_name), (1, first_id, "person"))

            trk.reset()
            unnamed = trk.update([(10.0, 10.0, 60.0, 60.0, 0.95, 0)])
            self.assertEqual((unnamed.frame_id, unnamed[0].track_id, unnamed[0].class_name), (1, 1, ""))
            trk.reset()
            after = trk.update([(10.0, 10.0, 60.0, 60.0, 0.95, 2)], class_names=["a", "b", "bicycle"])
            self.assertEqual((after.frame_id, len(after), after[0].track_id, after[0].class_name), (1, 1, 1, "bicycle"))

        self.assertTrue(trk.closed)
        trk.close()
        _helpers.assert_raises_all(self, FoloInvalidHandleError, (lambda: trk.update([]), trk.reset))

    @_helpers.needs_library
    def test_tracker_validation_and_edge_cases(self) -> None:
        with self.assertRaises(FoloInvalidConfigError): folo.Tracker(min_hits=0)
        with folo.Tracker(high_thresh=0.05, min_hits=2, class_aware=False) as trk:
            self.assertEqual(len(trk.update([(10.0, 10.0, 50.0, 50.0, 0.85, 0), (math.nan, 0.0, 10.0, 10.0, 0.90, 0), (60.0, 60.0, 20.0, 20.0, 0.90, 0)])), 0)
            r2 = trk.update([(12.0, 11.0, 52.0, 51.0, 0.85, 7)])
            self.assertEqual((len(r2), r2[0].hits), (1, 2))
            _helpers.assert_raises_all(self, FoloInvalidConfigError, (
                lambda: trk.update("not-a-list"),  # type: ignore[arg-type]
                lambda: trk.update([(0.0, 0.0, 10.0, 10.0, 0.9, 2**32)]),
                lambda: trk.update([(0.0, 0.0, 10.0, 10.0, "bad", 0)]),  # type: ignore[list-item]
                lambda: trk.update([folo.DetectionBox(0.0, 0.0, 10.0, 10.0, 0.9, True)]),  # type: ignore[arg-type]
                lambda: trk.update([folo.DetectionBox(0.0, 0.0, 10.0, 10.0, 0.9, 1.5)]),  # type: ignore[arg-type]
                lambda: trk.update([(0.0, 0.0, 10.0, 10.0, 0.9, 0)], class_names="person"),
            ))

    @_helpers.needs_library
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
        self.assertEqual((rep.arch, rep.probe_width, rep.probe_height, rep.checkpoint_profile, len(rep.presets)), ("folo-n", 640, 426, "coco_o2m", 1))
        e = rep.presets[0]
        for got, want in ((e.fps, 50.0), (e.p95_ms, 23.0), (e.preprocess_ms, 1.0), (e.inference_ms, 18.0),
                          (e.postprocess_ms, 1.0), (e.mean_detections, 18.0), (e.effective.nms_sigma or 0.0, 0.5)):
            self.assertAlmostEqual(got, want)
        self.assertTrue(e.meets_budget)
        _helpers.assert_raises_all(self, FoloInvalidConfigError, (
            lambda: folo.export("a.folo", "onnx", "b.onnx", half="false"),  # type: ignore[arg-type]
            lambda: folo.Detector("a.folo", device="cpu", tensor_cores="yes"),  # type: ignore[arg-type]
        ))

    @_helpers.needs_library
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
