"""Semantic segmentation and depth: native results, the pixel maps, ``Results``, drawing and PNGs, then real models."""

from __future__ import annotations

import array, copy, ctypes, dataclasses, gc, json, pickle, struct, subprocess, sys, threading, unittest, zlib
from fractions import Fraction
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple
from unittest import mock

import _helpers
import folo
from folo import _decode
from folo._ffi import CFoloClassShare, CFoloDepthResult, CFoloSemsegResult, CFoloTiming
from folo.errors import (
    FoloInternalError, FoloInvalidConfigError, FoloInvalidHandleError, FoloInvalidImageError, FoloInvalidWeightsError, FoloIoError,
    FoloMissingToolError,
)
from folo.maps import NativeResult, NativeValues, own

CLASSES = ("road", 'a"],"timing":{b', "sky")
NAMES = dict(enumerate(CLASSES))
TIMING = {"preprocess_ms": 1.0, "inference_ms": 2.0, "postprocess_ms": 0.5, "total_ms": 3.5}
# An image of 4x3 pixels. No row or column is like another, so a map that is turned or mirrored does not pass.
CLASS_IDS = (2, 2, 2, 0,
             2, 2, 0, 0,
             2, 0, 0, 1)
DEPTHS = (8.0, 7.5, 7.0, 6.5,
          4.0, 3.5, 3.0, 2.5,
          1.0, 0.75, 0.5, 0.25)
WIDTH, HEIGHT = 4, 3


def _report(**fields: object) -> bytes:
    text = {"image": {"width": WIDTH, "height": HEIGHT}, **fields, "timing": TIMING, "device": "cpu", "precision": "f32", "effective": {"imgsz": 64}}
    return json.dumps(text, separators=(",", ":")).encode()


def segmented(free: Callable[[Any], None] = lambda result: None) -> folo.SemsegResult:
    """What the native library would return for ``CLASS_IDS``, decoded. ``free`` gets the native result at the end of its life."""
    shares = [(i, CLASS_IDS.count(i), CLASS_IDS.count(i) / 12) for i in (2, 0, 1)]
    table = (CFoloClassShare * 3)(*(CFoloClassShare(*share, CLASSES[share[0]].encode()) for share in shares))
    text = _report(classes=[{"class": i, "name": CLASSES[i], "pixels": n, "fraction": part} for i, n, part in shares])
    native = CFoloSemsegResult(WIDTH, HEIGHT, (ctypes.c_uint8 * 12)(*CLASS_IDS), 12, table, 3, CFoloTiming(1.0, 2.0, 0.5, 3.5), text)
    return _decode.decode_class_map(_decode.SEMSEG_RESULT.unpack_from(native), CLASSES, own(native, free))


def measured(free: Callable[[Any], None] = lambda result: None) -> folo.DepthResult:
    """What the native library would return for ``DEPTHS``, decoded. ``free`` gets the native result at the end of its life."""
    mean = sum(DEPTHS) / 12
    native = CFoloDepthResult(WIDTH, HEIGHT, (ctypes.c_float * 12)(*DEPTHS), 12, 0.25, 8.0, mean, CFoloTiming(1.0, 2.0, 0.5, 3.5), _report(depth={"min": 0.25, "max": 8.0, "mean": mean}))
    return _decode.decode_depth(_decode.DEPTH_RESULT.unpack_from(native), own(native, free))


def map_of(result: Any) -> Any:
    return result.class_map if isinstance(result, folo.SemsegResult) else result.depth


#: Whether maps stay in native memory. They do unless the garbage collector of this Python looks into their owner.
IN_PLACE = not gc.is_tracked(own(None, lambda result: None))
MAKERS: Tuple[Tuple[Callable[..., Any], Any], ...] = ((segmented, CLASS_IDS), (measured, DEPTHS))


def read_gray_png(path: str) -> Tuple[int, int, int, List[int]]:
    """Width, height, bits per value and values of a gray PNG, read without Pillow: what is in the file, not what it makes of it."""
    raw, at, packed, head = Path(path).read_bytes(), 8, b"", b""
    while at < len(raw):
        (size,), kind = struct.unpack_from(">I", raw, at), raw[at + 4 : at + 8]
        if kind == b"IHDR": head = raw[at + 8 : at + 8 + size]
        if kind == b"IDAT": packed += raw[at + 8 : at + 8 + size]
        at += size + 12
    width, height, bits, color = struct.unpack_from(">IIBB", head)
    assert color == 0, "not gray"
    step, data, rows = bits // 8, zlib.decompress(packed), [bytearray(width * bits // 8)]
    for y in range(height):
        start = y * (width * step + 1)
        kind_, line, above = data[start], bytearray(data[start + 1 : start + 1 + width * step]), rows[-1]
        for i in range(len(line)):
            a, b, c = line[i - step] if i >= step else 0, above[i], above[i - step] if i >= step else 0
            near = min((abs(b - c), 0, a), (abs(a - c), 1, b), (abs(a + b - 2 * c), 2, c))[2]
            line[i] = (line[i] + (0, a, b, (a + b) // 2, near)[kind_]) & 0xFF
        rows.append(line)
    pixels = b"".join(rows[1:])
    return width, height, bits, list(struct.unpack(f">{width * height}{'H' if step == 2 else 'B'}", pixels))


class TestNativeResults(unittest.TestCase):
    def test_struct_formats_match_the_ctypes_layouts(self) -> None:
        for layout, kind in ((_decode.SEMSEG_RESULT, CFoloSemsegResult), (_decode.CLASS_SHARE, CFoloClassShare), (_decode.DEPTH_RESULT, CFoloDepthResult)):
            self.assertEqual(layout.size, ctypes.sizeof(kind), kind.__name__)

    def test_classes_of_pixels(self) -> None:
        result = segmented()
        self.assertEqual((result.width, result.height, result.device, result.precision, result.effective.imgsz), (4, 3, "cpu", "f32", 64))
        self.assertEqual([[result.class_map.pixels[y, x] for x in range(4)] for y in range(3)], [list(CLASS_IDS[i : i + 4]) for i in (0, 4, 8)])
        self.assertEqual([(one.class_id, one.pixels, one.class_name) for one in result], [(2, 6, "sky"), (0, 5, "road"), (1, 1, CLASSES[1])])
        self.assertEqual((result[0].fraction, len(result), result.boxes, result.timing.total_ms, result.class_names), (0.5, 3, (), 3.5, CLASSES))
        self.assertEqual(result.raw_json["classes"][2]["name"], CLASSES[1])

    def test_depths(self) -> None:
        result = measured()
        self.assertEqual((result.width, result.height, result.depth.shape, result.effective.imgsz, result.boxes), (4, 3, (3, 4), 64, ()))
        self.assertEqual([[result.depth.pixels[y, x] for x in range(4)] for y in range(3)], [list(DEPTHS[i : i + 4]) for i in (0, 4, 8)])
        self.assertEqual((result.depth.min, result.depth.max, result.depth.mean), (0.25, 8.0, ctypes.c_float(sum(DEPTHS) / 12).value))
        self.assertAlmostEqual(result.raw_json["depth"]["mean"], sum(DEPTHS) / 12)
        self.assertTrue(result, "a depth map is a result, although it has no boxes")

    def test_results_can_be_copied_and_sent_to_another_process(self) -> None:
        for result in (segmented(), measured()):
            for other in (pickle.loads(pickle.dumps(result)), copy.deepcopy(result), copy.copy(result)):
                self.assertEqual(other, result)
        self.assertNotEqual(segmented().class_map, folo.ClassMap(4, 3, bytes(12)))
        self.assertNotEqual(segmented().class_map, folo.ClassMap(3, 4, bytes(CLASS_IDS)))


    @unittest.skipUnless(IN_PLACE, "this Python copies the maps")
    def test_native_memory_lives_as_long_as_something_uses_it(self) -> None:
        freed: List[Any] = []
        for make, values in MAKERS:
            freed.clear()
            native = map_of(make(freed.append))
            sent, copied, fields = pickle.loads(pickle.dumps(native)), copy.deepcopy(native), dataclasses.asdict(native)
            self.assertEqual([type(one) for one in (sent._data, copied._data, fields["_data"])], [bytes] * 3)
            twin, _ = copy.copy(native), gc.collect()
            self.assertEqual((freed, native == sent == copied == twin, len({native, sent, copied, twin})), ([], True, 1))
            del native
            self.assertEqual(freed, [])  # `twin` has the same memory.
            pixels = twin.pixels  # These are a copy, and the map uses it as well.
            self.assertEqual((len(freed), type(pixels.obj), sum(pixels.tolist(), []), twin), (1, bytes, list(values), sent))
            with self.assertRaises(TypeError): pixels.obj[0] = 0
            self.assertIn(twin, {sent})

    @unittest.skipUnless(IN_PLACE, "this Python copies the maps")
    def test_arrays_keep_native_memory(self) -> None:
        if _helpers.optional_import("numpy") is None: self.skipTest("needs NumPy")
        freed: List[Any] = []
        for make, values in MAKERS:
            freed.clear()
            native = map_of(make(freed.append))
            rows = native.numpy()[1:]
            native.pixels  # The map lets go of the native memory, and the array does not.
            del native
            gc.collect()
            self.assertEqual((freed, rows.ravel().tolist()), ([], list(values[4:])))
            with self.assertRaises(ValueError): rows.flags.writeable = True
            base = rows
            while (below := getattr(base, "base", None)) is not None: base = below
            self.assertIsInstance(base, NativeValues)  # And not a `memoryview`, whose `release()` would free the result.
            with self.assertRaises(TypeError): memoryview(base)
            self.assertEqual([name for name in dir(base) if not name.startswith("_")], ["of"])  # Nothing that gives the memory away.
            del base
            self.assertTrue(memoryview(rows).readonly)
            del rows
            self.assertEqual(len(freed), 1)

    def test_maps_can_be_saved_while_another_thread_reads_pixels(self) -> None:
        for make, _ in MAKERS:
            found, reads = map_of(make()), []

            class Racing(type(found)):  # type: ignore[misc]
                """Its storage becomes `bytes` right after it is read, as if another thread had asked for ``pixels``."""

                def __getattribute__(self, name: str) -> Any:
                    value = object.__getattribute__(self, name)
                    if name == "_data":
                        reads.append(type(value))
                        vars(self)["_data"] = bytes(value)
                    return value

            object.__setattr__(found, "__class__", Racing)
            self.assertEqual(bytes(found._buffer()), bytes(vars(found)["_data"]))
            self.assertEqual(reads, [NativeValues] if IN_PLACE else [bytes])

    def test_native_results_have_one_owner(self) -> None:
        freed: List[Any] = []
        owner = NativeResult(ctypes.pointer(ctypes.c_int(1)), freed.append)
        for action in (copy.copy, copy.deepcopy, pickle.dumps):
            with self.assertRaisesRegex(TypeError, "cannot be copied or pickled"): action(owner)
        owner.__del__()
        del owner
        self.assertEqual(len(freed), 1)
        NativeResult(ctypes.POINTER(ctypes.c_int)(), freed.append)  # A call that failed: there is nothing to free.
        self.assertEqual(len(freed), 1)

    @unittest.skipUnless(IN_PLACE, "this Python copies the maps")
    def test_reference_cycles_do_not_free_memory_too_early(self) -> None:
        # The garbage collector calls every `__del__` of such a group before it takes the group apart.
        seen: List[Any] = []
        kept: List[Any] = []
        freed: List[Any] = []

        class Worker:
            def __init__(self, found: Any, end: Callable[[Any], None]) -> None: self.found, self.end, self.me = found, end, self
            def __del__(self) -> None: self.end(self.found)

        def reads(found: Any) -> Any:
            try: yield
            finally: seen.append(bytes(found._data))

        def free(native: Any) -> None:
            freed.append(native)
            ctypes.memset(native.class_map if hasattr(native, "class_map") else native.depth, 0, 12)

        for make, values in MAKERS:
            want = bytes(map_of(make())._data)
            read: Callable[[Any], None] = lambda found: seen.append(bytes(found._data))
            for case in ("result first", "worker first", "generator", "rescued", "rescued twice"):
                with self.subTest(make=make.__name__, case=case):
                    for log in (seen, kept, freed): log.clear()
                    if case == "result first": Worker(map_of(make(free)), read)
                    elif case == "worker first":
                        worker = Worker(None, read)
                        worker.found = map_of(make(free))
                        del worker
                    elif case == "generator":
                        worker = Worker(None, lambda found: None)
                        worker.found = reads(map_of(make(free)))
                        next(worker.found)
                        del worker
                    else:
                        Worker(map_of(make(free)), kept.append)
                        gc.collect()
                        self.assertEqual((freed, bytes(kept[0]._data)), ([], want))
                        if case == "rescued twice": Worker(kept.pop(), read)
                        else: read(kept.pop())
                    gc.collect()
                    self.assertEqual((seen, len(freed)), ([want], 1))

    def test_maps_are_copied_if_the_collector_sees_their_owner(self) -> None:
        if sys.implementation.name == "cpython" and sys.version_info < (3, 15): self.assertTrue(IN_PLACE)
        for make, values in MAKERS:
            freed: List[Any] = []
            with mock.patch.object(gc, "is_tracked", lambda owner: True): found = map_of(make(freed.append))
            self.assertEqual((type(found._data), len(freed), sum(found.pixels.tolist(), [])), (bytes, 1, list(values)))

    def test_native_values_equal_their_bytes(self) -> None:
        size = (1 << 16) + 3  # More than one piece.
        plain = bytes(range(256)) * 256 + b"abc"
        def native(data: bytes) -> NativeValues:
            memory = (ctypes.c_ubyte * len(data)).from_buffer_copy(data)
            return NativeValues(own(memory, lambda result: None), ctypes.addressof(memory), len(data))
        values = native(plain)
        self.assertEqual((len(values), bytes(values), hash(values)), (size, plain, hash(plain)))
        self.assertTrue(values == plain and plain == values and values == native(plain) and values == values)
        for other in (plain[:-1] + b"x", b"x" + plain[1:], plain[:-1], b""):
            self.assertFalse(values == other or other == values or values == native(other))
        self.assertNotEqual(values, 5)


class TestMaps(unittest.TestCase):
    def test_pixels_are_a_view_that_cannot_be_changed(self) -> None:
        for pixels, last in ((segmented().class_map.pixels, 1), (measured().depth.pixels, 0.25)):
            self.assertEqual((pixels.shape, pixels.readonly, pixels[2, 3], pixels[-1, -1]), ((3, 4), True, last, last))
            with self.assertRaises(IndexError): pixels[3, 0]
            with self.assertRaises(TypeError): pixels[0, 0] = 1  # type: ignore[index]

    def test_sizes_are_checked(self) -> None:
        for size, data in (((4, 3), bytes(11)), ((4, 3), bytes(13)), ((0, 0), b""), ((-1, -1), b"x"), ((-4, -3), bytes(12))):
            with self.assertRaisesRegex(ValueError, "are not the values of"): folo.ClassMap(*size, data)
        with self.assertRaisesRegex(ValueError, "12 bytes are not the values of 4x3 pixels"): folo.DepthMap(4, 3, bytes(12), min=0.0, max=0.0, mean=0.0)
        with self.assertRaises(TypeError): folo.ClassMap(4.0, 3, bytes(12))  # type: ignore[arg-type]

    def test_maps_copy_what_they_are_given(self) -> None:
        classes, depth = segmented().class_map, measured().depth
        numbers = {"min": 0.25, "max": 8.0, "mean": depth.mean}
        with classes.pixels.cast("B") as flat, depth.pixels.cast("B") as raw:
            again, far = folo.ClassMap(4, 3, flat), folo.DepthMap(4, 3, raw, **numbers)
            rows = folo.ClassMap(2, 3, flat[::2])  # Every second value.
        self.assertEqual((again, far, rows.pixels.tolist()), (classes, depth, [[2, 2], [2, 0], [2, 0]]))
        self.assertEqual((folo.ClassMap(4, 3, classes.pixels), folo.DepthMap(4, 3, depth.pixels, **numbers)), (classes, depth))
        changing = bytearray(CLASS_IDS)
        again = folo.ClassMap(4, 3, memoryview(changing))
        changing[0] = 1
        self.assertEqual((again, again.pixels.readonly), (classes, True))

    def test_a_map_cannot_be_changed(self) -> None:
        for one, fields in ((segmented().class_map, ("width", "height", "_data")), (measured().depth, ("width", "height", "min", "max", "mean"))):
            known = {one: "found"}
            for name in fields:
                with self.subTest(name), self.assertRaises(AttributeError): setattr(one, name, 1)
            self.assertEqual((known[one], known[copy.deepcopy(one)]), ("found", "found"))

    def test_arrays(self) -> None:
        if (np := _helpers.optional_import("numpy")) is None:
            with self.assertRaisesRegex(FoloMissingToolError, r"DepthMap.numpy\(\) needs NumPy"): measured().depth.numpy()
            return
        classes, depths = segmented().class_map, measured().depth
        for found, want, kind in ((classes, CLASS_IDS, np.uint8), (depths, DEPTHS, np.float32)):
            values = found.numpy()
            self.assertEqual((values.dtype, values.shape, values.flags.writeable, values.ravel().tolist()), (kind, (3, 4), False, list(want)))
            self.assertTrue(np.shares_memory(values, found.numpy()), "copied")
            self.assertTrue(np.array_equal(values, np.asarray(found.pixels)))
            self.assertTrue(np.shares_memory(found.numpy(), np.asarray(found.pixels)), "copied more than once")
        self.assertEqual(int((classes.numpy() == 0).sum()), segmented().shares[1].pixels)
        self.assertEqual(float(depths.numpy()[1:, :2].min()), 0.75)

    def test_saved_maps_are_labels(self) -> None:
        if _helpers.optional_import("PIL.Image") is None: self.skipTest("Pillow not installed")
        tmp = _helpers.make_temp_dir("maps"); self.addCleanup(_helpers.remove_temp_dir, tmp)
        self.assertEqual(read_gray_png(segmented().class_map.save(tmp / "masks" / "a.png")), (4, 3, 8, list(CLASS_IDS)))
        depth = measured().depth
        self.assertEqual(read_gray_png(depth.save(tmp / "a.PNG")), (4, 3, 16, [round(d * 1000) for d in DEPTHS]))
        self.assertEqual(read_gray_png(depth.save(tmp / "b.png", scale=8191.875))[3][0], 65535)
        # 0 would say that nothing was measured, so what is that near becomes 1.
        self.assertEqual(read_gray_png(depth.save(tmp / "c.png", scale=1))[3], [8, 8, 7, 7, 4, 4, 3, 3, 1, 1, 1, 1])
        numpy = _helpers.optional_import("numpy")
        for scale in (Fraction(256), *((numpy.int64(256), numpy.float32(256)) if numpy else ())):  # Such as one out of a table.
            self.assertEqual(read_gray_png(depth.save(tmp / "c.png", scale=scale))[3], [round(d * 256) for d in DEPTHS])  # type: ignore[arg-type]
        # As the encoder of FOLO's datasets does it: what is not a finite number above 0 was not measured, all is rounded in 32
        # bits, and the values count, not the range that a caller states.
        def saved(*depths: float) -> List[int]:
            data = array.array("f", depths)
            return read_gray_png(folo.DepthMap(len(data), 1, data.tobytes(), min=1.0, max=1.0, mean=1.0).save(tmp / "c.png"))[3]
        self.assertEqual(saved(0.0, 0.0001, 1.0, -0.0, -2.0, float("nan"), float("inf"), float("-inf"), 0.0015, 2.0**-149), [0, 1, 1000, 0, 0, 0, 0, 0, 2, 1])
        self.assertEqual(saved(65.535, 65.5354), [65535, 65535])
        with self.assertRaisesRegex(ValueError, "65.5355 does not fit"): saved(1.0, 65.5355)
        with self.assertRaisesRegex(ValueError, "8 does not fit into 16 bits with scale=8192: use a smaller one"): depth.save(tmp / "d.png", scale=8192)
        for scale in (0, -1.0, float("nan"), float("inf"), "1000", True, 1e-50, 1e50, 10**400):
            with self.subTest(scale), self.assertRaisesRegex(ValueError, "scale must be a number above 0"): depth.save(tmp / "d.png", scale=scale)  # type: ignore[arg-type]
        for one in (segmented().class_map, depth):
            with self.assertRaisesRegex(ValueError, r"must end in \.png"): one.save(tmp / "d.jpg")
        self.assertEqual(sorted(path.name for path in tmp.iterdir()), ["a.PNG", "b.png", "c.png", "masks"])


class TestResults(unittest.TestCase):
    def test_each_task_fills_its_own_field(self) -> None:
        classes, depth = folo.Results(segmented(), NAMES, task="semseg"), folo.Results(measured(), {}, task="depth")
        self.assertEqual((classes.class_map, classes.depth, depth.class_map, depth.depth), (segmented().class_map, None, None, measured().depth))
        for result in (classes, depth):
            self.assertEqual((len(result), bool(result), result.boxes.xyxy, result.boxes.id, result.orig_shape), (0, True, [], None, (3, 4)))
            self.assertEqual((result.probs, result.obb, result.masks, result.keypoints), (None,) * 4)

    def test_summary_and_log_line(self) -> None:
        result = folo.Results(segmented(), NAMES, task="semseg")
        self.assertEqual(result.verbose(), f"sky 50%, road 42%, {CLASSES[1]} 8%, 3.5 ms")
        rows = [{"name": "sky", "class": 2, "pixels": 6, "fraction": 0.5}, {"name": "road", "class": 0, "pixels": 5, "fraction": 0.41667},
                {"name": CLASSES[1], "class": 1, "pixels": 1, "fraction": 0.08333}]
        self.assertEqual((result.summary(), result.summary(normalize=True), json.loads(result.to_json())), (rows, rows, rows))
        many = copy.copy(segmented())
        many.__dict__["shares"] = tuple(folo.ClassShare(i, 1, part, f"c{i}") for i, part in enumerate((0.9, 0.05, 0.02, 0.01, 0.005, 0.002, 0.001)))
        self.assertEqual(folo.Results(many, NAMES).verbose(), "c0 90%, c1 5%, c2 2%, c3 1%, c4 <1%, 2 more, 3.5 ms")
        result = folo.Results(measured(), {}, task="depth")
        self.assertEqual((result.verbose(), result.summary(decimals=2)), ("0.25 to 8, mean 3.71, 3.5 ms", [{"min": 0.25, "max": 8.0, "mean": 3.71}]))

    def test_data_frames_and_label_files(self) -> None:
        frame = mock.Mock()
        with mock.patch.dict(sys.modules, {"pandas": frame}):
            for result, columns, count in ((segmented(), "name class pixels fraction", 3), (measured(), "min max mean", 1)):
                folo.Results(result, NAMES).to_df()
                (rows,), options = frame.DataFrame.call_args
                self.assertEqual((options["columns"], set(rows[0]), len(rows)), (columns.split(), set(columns.split()), count))
        for result, name in ((segmented(), "class_map"), (measured(), "depth")):
            with self.assertRaisesRegex(ValueError, f"a value per pixel: use {name}.save"): folo.Results(result, NAMES).save_txt("never-written.txt")
        self.assertFalse(Path("never-written.txt").exists())

    def test_plot_of_classes(self) -> None:
        if (Image := _helpers.optional_import("PIL.Image")) is None: self.skipTest("Pillow not installed")
        image = Image.new("RGB", (4, 3), (100, 100, 100))
        result = folo.Results(segmented(), NAMES, orig_img=image, task="semseg")
        drawn = result.plot(labels=False)
        colors = [(255, 56, 56), (44, 153, 168), (255, 112, 31)]  # Those of the boxes of these classes.
        for i, class_id in enumerate(CLASS_IDS):
            for got, want in zip(drawn.getpixel((i % 4, i // 4)), colors[class_id]): self.assertAlmostEqual(got, (100 + want) / 2, delta=1)
        self.assertEqual((result.plot(class_map=False).tobytes(), image.getpixel((0, 0))), (image.tobytes(), (100, 100, 100)))
        # Every class that a map can hold has a colour of its own.
        self.assertEqual(len({folo._draw._map_color(i) for i in range(256)}), 256)
        large = Image.new("RGB", (400, 300))
        found = copy.copy(segmented()); found.__dict__.update(width=400, height=300, class_map=folo.ClassMap(400, 300, bytes(120000)))
        texts = [folo.Results(found, NAMES, orig_img=large).plot(**options).tobytes() for options in ({}, {"conf": False}, {"labels": False})]
        self.assertEqual(len(set(texts)), 3)

    def test_plot_of_depths(self) -> None:
        if (Image := _helpers.optional_import("PIL.Image")) is None: self.skipTest("Pillow not installed")
        image = Image.new("RGB", (4, 3), (100, 100, 100))
        result = folo.Results(measured(), {}, orig_img=image, task="depth")
        far, near = (48, 18, 59), (122, 4, 3)
        drawn = result.plot(labels=False)
        self.assertEqual((drawn.getpixel((0, 0)), drawn.getpixel((3, 2)), image.getpixel((0, 0))), (far, near, (100, 100, 100)))
        # 4.0 is 51.6% of the way from far to near: the colour of level 132 of 255, close to that of 135.
        for got, want in zip(drawn.getpixel((0, 1)), (183, 247, 53)): self.assertAlmostEqual(got, want, delta=12)
        # With ends of its own, two images have the same colours for the same depths. What is beyond an end has its colour.
        other = result.plot(labels=False, depth_range=(0.5, 4.0))
        self.assertEqual([other.getpixel(at) for at in ((0, 0), (0, 1), (2, 2), (3, 2))], [far, far, near, near])
        self.assertEqual(result.plot(depth=False).tobytes(), image.tobytes())
        flat = copy.copy(measured()); flat.__dict__["depth"] = folo.DepthMap(4, 3, array.array("f", [2.0] * 12).tobytes(), min=2.0, max=2.0, mean=2.0)
        self.assertEqual(folo.Results(flat, {}, orig_img=image).plot(labels=False).getcolors(), [(12, near)])
        for bad in ((4.0, 0.5), (0.0, float("nan")), (float("-inf"), 1.0), (-1e308, 1e308), (0.0, 1e-308)):
            with self.subTest(bad), self.assertRaisesRegex(ValueError, "the nearest and the farthest depth"): result.plot(depth_range=bad)
        tmp = _helpers.make_temp_dir("depth"); self.addCleanup(_helpers.remove_temp_dir, tmp)
        with Image.open(result.save(tmp / "a.png", labels=False)) as saved: self.assertEqual(saved.convert("RGB").tobytes(), drawn.tobytes())
        self.assertEqual(result.save_crop(tmp / "crops"), [])


class TestFoloOnTaskModels(unittest.TestCase):
    """``Folo`` with scripted models."""

    FRAME = (bytes(4 * 3 * 3), 4, 3)

    def model(self, task: str) -> folo.Folo:
        tmp = _helpers.make_temp_dir("task-model"); self.addCleanup(_helpers.remove_temp_dir, tmp)
        model = folo.Folo(_helpers.write_folo_header(tmp / "m.folo", task=task), device="cpu")
        self.addCleanup(model.close)
        return model

    def test_predictions(self) -> None:
        for kind, task, result in ((folo.SemanticSegmenter, "semseg", segmented()), (folo.DepthEstimator, "depth", measured())):
            network = object.__new__(kind)
            folo._ffi._NativeHandle.__init__(network, None, kind.__name__, lambda handle: None)  # type: ignore[arg-type,attr-defined]
            network._handle, network._info = ctypes.c_void_p(1), folo.DetectorInfo.from_dict({"task": task, "classes": list(CLASSES) if task == "semseg" else []})
            model = self.model(task)
            model._detector = network
            with self.subTest(task), mock.patch.object(kind, "predict", return_value=result) as predict:
                results: Any = model([self.FRAME] * 3, batch=2, imgsz=64, bgr=True)
                self.assertEqual([call.args for call in predict.call_args_list], [(self.FRAME,)] * 3)
                self.assertEqual(predict.call_args.kwargs, {"bgr": True, "imgsz": 64})
                self.assertEqual([(r.task, r.prediction) for r in results], [(task, result)] * 3)
                for options, name in (({"conf": 0.5}, "conf"), ({"preset": "fast", "iou": 0.5}, "iou`, `preset"), ({"classes": [0]}, "classes")):
                    with self.assertRaisesRegex(FoloInvalidConfigError, f"`{name}` is not an option of `{task}` models"): model(self.FRAME, **options)

    def test_what_these_models_cannot_do(self) -> None:
        for task in ("semseg", "depth"):
            model = self.model(task)
            for call, error in ((lambda: model.track(self.FRAME), r"track\(\) follows boxes"), (lambda: model("clip.mp4"), "videos are for detection models"),
                                (model.profile, r"profile\(\)"), (lambda: model.benchmark("d"), r"benchmark\(\)"),
                                (lambda: model.val("d"), r"val\(\) is for detection, instance segmentation and pose models"),
                                (lambda: model.train("d"), r"train\(\) is for detection, instance segmentation and pose models"), (model.export, "")):
                with self.subTest(task, error=error), self.assertRaisesRegex(FoloInvalidConfigError, f"{error}.*`{task}` model"): call()


@_helpers.needs_library
class TestRealModels(unittest.TestCase):
    """Models with random decoders on the tiny detector of the end-to-end tests: what they find is arbitrary, but not trivial."""

    WIDTH, HEIGHT = 96, 64

    def setUp(self) -> None:
        if (models := _helpers.task_models()) is None: self.skipTest("no built folo program")
        self.models = models
        self.rgb = _helpers.synthetic_rgb_bytes(self.WIDTH, self.HEIGHT)
        self.frame = (self.rgb, self.WIDTH, self.HEIGHT)
        self.tmp = _helpers.make_temp_dir("task-image"); self.addCleanup(_helpers.remove_temp_dir, self.tmp)
        self.sources = _helpers.same_picture(self.tmp, self.rgb, self.WIDTH, self.HEIGHT)

    def check_native(self, model: Any, kind: Any, values: str, result: Any) -> Any:
        """Calls the library once more without the SDK's decoder, and compares every pixel. Returns the struct."""
        found = ctypes.POINTER(kind)()
        path = str(self.tmp / "a.png").encode()
        self.assertEqual(getattr(model._lib, f"folo_{model._symbols}_predict_file")(model._handle, path, b'{"imgsz":96}', ctypes.byref(found)), 0)
        self.addCleanup(getattr(model._lib, f"folo_{model._symbols}_result_free"), found)
        got = [[row[x] for x in range(self.WIDTH)] for row in ([result.pixels[y, x] for x in range(self.WIDTH)] for y in range(self.HEIGHT))]
        native = getattr(found.contents, values)
        self.assertEqual(got, [[native[y * self.WIDTH + x] for x in range(self.WIDTH)] for y in range(self.HEIGHT)])
        return found.contents

    def test_classes_of_pixels(self) -> None:
        with folo.SemanticSegmenter(self.models["semseg"], device="cpu") as model:
            self.assertEqual((model.info.task, model.info.ignore_index, model.info.min_depth, model.classes), ("semseg", 255, None, ("circle", "square", "triangle")))
            result = model.predict(self.frame, imgsz=96)
            self.assertEqual((result.class_map.shape, result.effective.imgsz), ((self.HEIGHT, self.WIDTH), 96))
            ids = [i for row in result.class_map.pixels.tolist() for i in row]
            self.assertEqual([(one.class_id, one.pixels, one.class_name) for one in result],
                             sorted(((i, ids.count(i), model.classes[i]) for i in set(ids)), key=lambda one: (-one[1], one[0])))
            self.assertEqual([one.fraction for one in result], [one.pixels / len(ids) for one in result])
            self.assertGreater(len(result), 1, "a map with one class proves little")
            self.assertEqual([(row["class"], row["name"], row["pixels"]) for row in result.raw_json["classes"]], [(one.class_id, one.class_name, one.pixels) for one in result])
            self.check_native(model, CFoloSemsegResult, "class_map", result.class_map)
            trimmed = model.predict(self.frame, imgsz=96, rect=True)
            self.assertEqual((trimmed.class_map.shape, trimmed.effective.rect, result.effective.rect), ((self.HEIGHT, self.WIDTH), True, False))
            self.assertNotEqual(trimmed.class_map, result.class_map)
            for name, source, bgr in self.sources:
                with self.subTest(name): self.assertEqual(model(source, bgr=bgr, imgsz=96).class_map, result.class_map)
            # The checks above would prove nothing with a model that answers the same to every picture.
            for source, bgr in ((self.frame, True), ((bytes(len(self.rgb)), *self.frame[1:]), False)):
                other = [i for row in model(source, bgr=bgr, imgsz=96).class_map.pixels.tolist() for i in row]
                self.assertGreater(sum(a != b for a, b in zip(ids, other)), len(ids) / 20)
            self.assertEqual(model(self.frame, imgsz=128, detailed_timing=True).class_map.shape, (self.HEIGHT, self.WIDTH))
        with self.assertRaises(FoloInvalidHandleError): model.predict(self.frame)

    def test_depths(self) -> None:
        with folo.DepthEstimator(self.models["depth"], device="cpu") as model:
            self.assertEqual((model.info.task, model.info.min_depth, model.info.max_depth, model.info.ignore_index, model.classes), ("depth", 0.5, 20.0, None, ()))
            result = model.predict(self.frame, imgsz=96)
            depths = [d for row in result.depth.pixels.tolist() for d in row]
            self.assertEqual((result.depth.shape, result.depth.min, result.depth.max), ((self.HEIGHT, self.WIDTH), min(depths), max(depths)))
            self.assertAlmostEqual(result.depth.mean, sum(depths) / len(depths), places=5)
            self.assertTrue(0.5 <= result.depth.min < result.depth.max - 1.0 and result.depth.max <= 20.0, result.depth)
            native = self.check_native(model, CFoloDepthResult, "depth", result.depth)
            self.assertEqual((native.min_depth, native.max_depth, native.mean_depth), (result.depth.min, result.depth.max, result.depth.mean))
            trimmed = model.predict(self.frame, imgsz=96, rect=True)
            self.assertEqual((trimmed.depth.shape, trimmed.effective.rect, result.effective.rect), ((self.HEIGHT, self.WIDTH), True, False))
            self.assertNotEqual(trimmed.depth, result.depth)
            for name, source, bgr in self.sources:
                with self.subTest(name): self.assertEqual(model(source, bgr=bgr, imgsz=96).depth, result.depth)
            for source, bgr in ((self.frame, True), ((bytes(len(self.rgb)), *self.frame[1:]), False)):
                other = [d for row in model(source, bgr=bgr, imgsz=96).depth.pixels.tolist() for d in row]
                self.assertGreater(sum(abs(a - b) for a, b in zip(depths, other)) / len(depths), 0.05)
        with self.assertRaises(FoloInvalidHandleError): model.predict(self.frame)

    def test_depth_maps_of_the_program(self) -> None:
        """``folo predict --save-maps`` writes the depths of Python, and the same pixels as ``DepthMap.save``."""
        cli, model = _helpers.find_folo_cli(), str(self.models["depth"])
        assert cli is not None, "setUp needs the program too"
        command = [str(cli), "predict", "--model", model, str(self.tmp / "a.png"), "--imgsz", "96", "--device", "cpu", "--json",
                   "--save", str(self.tmp / "out"), "--save-maps", "--depth-scale", "256"]
        lines = [json.loads(line) for line in subprocess.run(command, check=True, capture_output=True, text=True).stdout.splitlines()]
        with folo.DepthEstimator(model, device="cpu") as estimator:
            depth = estimator.predict(self.tmp / "a.png", imgsz=96).depth
        # Times 256 is exact, and halves are rounded up.
        steps = [max(int(d * 256 + 0.5), 1) for row in depth.pixels.tolist() for d in row]
        written = read_gray_png(str(self.tmp / "out" / "depths" / "a.png"))
        self.assertEqual(written, (self.WIDTH, self.HEIGHT, 16, steps))
        if _helpers.optional_import("PIL.Image") is not None:
            self.assertEqual(read_gray_png(depth.save(str(self.tmp / "python.png"), scale=256)), written)
        # JSON has the shortest digits of a 32-bit number, Python its exact value.
        limits = struct.unpack("<2f", struct.pack("<2f", lines[0]["depth"]["min"], lines[0]["depth"]["max"]))
        self.assertEqual((limits, lines[1]["depth_scale"]), ((depth.min, depth.max), 256))

    def test_masks_of_the_program(self) -> None:
        """``folo predict --save-maps`` writes the classes of Python, and the same pixels as ``ClassMap.save``."""
        cli, model = _helpers.find_folo_cli(), str(self.models["semseg"])
        assert cli is not None, "setUp needs the program too"
        command = [str(cli), "predict", "--model", model, str(self.tmp / "a.png"), "--imgsz", "96", "--device", "cpu", "--json",
                   "--save", str(self.tmp / "out"), "--save-maps"]
        lines = [json.loads(line) for line in subprocess.run(command, check=True, capture_output=True, text=True).stdout.splitlines()]
        with folo.SemanticSegmenter(model, device="cpu") as segmenter:
            result = segmenter.predict(self.tmp / "a.png", imgsz=96)
        written = read_gray_png(str(self.tmp / "out" / "masks" / "a.png"))
        self.assertEqual(written, (self.WIDTH, self.HEIGHT, 8, [i for row in result.class_map.pixels.tolist() for i in row]))
        if _helpers.optional_import("PIL.Image") is not None:
            self.assertEqual(read_gray_png(result.class_map.save(str(self.tmp / "python.png"))), written)
        # JSON shortens any number that fits in 32 bits (`clean_floats`), Python keeps the exact 64-bit value.
        def f32(value: float) -> float: return struct.unpack("<f", struct.pack("<f", value))[0]
        shares = [(one["class"], one["name"], one["pixels"], f32(one["fraction"])) for one in lines[0]["semseg"]["classes"]]
        self.assertEqual(shares, [(one.class_id, one.class_name, one.pixels, f32(one.fraction)) for one in result.shares])

    def test_bad_input_is_refused(self) -> None:
        options: Tuple[Dict[str, Any], ...] = ({"imgsz": 33}, {"imgsz": 0}, {"imgsz": -64}, {"imgsz": "64"}, {"imgsz": 64.5}, {"imgsz": True}, {"bgr": "yes"}, {"detailed_timing": 1}, {"rect": 1})
        for kind, task in ((folo.SemanticSegmenter, "semseg"), (folo.DepthEstimator, "depth")):
            with kind(self.models[task], device="cpu") as model:
                for bad in options:
                    with self.subTest(task, bad=bad), self.assertRaises(FoloInvalidConfigError): model.predict(self.frame, **bad)
                for source in ((b"12", 1, 1), (b"", 0, 0), (self.rgb, self.WIDTH, self.HEIGHT + 1)):
                    with self.subTest(task, source=source[1:]), self.assertRaises(FoloInvalidImageError): model.predict(source)
                with self.assertRaises(FoloIoError): model.predict(self.tmp / "missing.png")
                with self.assertRaises(TypeError): model.predict(self.frame, conf=0.5)
                self.assertEqual(model.predict((b"\x10\x20\x30", 1, 1), imgsz=64).height, 1)
            for other in ("semseg", "depth", "classify", "segment"):
                if other != task:
                    with self.subTest(task, other=other), self.assertRaises(FoloInvalidWeightsError): kind(self.models[other], device="cpu")
        for task in ("semseg", "depth"):
            with self.subTest(task), self.assertRaises(FoloInvalidWeightsError): folo.Detector(self.models[task], device="cpu")

    def test_damaged_weights_are_an_error_and_not_a_map(self) -> None:
        for task, name in (("semseg", "decoder.out.bias"), ("depth", "depth.out.bias")):
            _, table, _ = _helpers.read_folo(self.models[task])
            raw = bytearray(self.models[task].read_bytes())
            start = 8 + struct.unpack_from("<Q", raw)[0] + table[name]["data_offsets"][0]
            raw[start : start + 4] = struct.pack("<f", float("nan"))
            (self.tmp / f"{task}.folo").write_bytes(raw)
            with self.subTest(task), folo.Folo(self.tmp / f"{task}.folo", device="cpu", imgsz=64) as model:
                with self.assertRaisesRegex(FoloInternalError, "not finite"): model(self.frame)

    @unittest.skipUnless(IN_PLACE, "this Python copies the maps")
    def test_maps_stay_valid_without_their_model(self) -> None:
        other_frame = (bytes(reversed(self.rgb)), self.WIDTH, self.HEIGHT)
        for task, kind, field in (("semseg", folo.SemanticSegmenter, "class_map"), ("depth", folo.DepthEstimator, "depth")):
            freed: List[bool] = []
            find = kind._function

            def function(model: Any, lib: Any, name: str) -> Any:
                native = find(model, lib, name)
                return (lambda result: (freed.append(bool(result)), native(result))) if name == "result_free" else native

            with self.subTest(task), mock.patch.object(kind, "_function", function):
                model: Any = kind(self.models[task], device="cpu", imgsz=64)
                held = getattr(model.predict(self.frame), field)  # Only the map is kept, not its result.
                copied = pickle.loads(pickle.dumps(held))
                want = copied.pixels.tolist()
                rows = held.numpy()[2:4] if _helpers.optional_import("numpy") is not None else None
                for _ in range(3): self.assertNotEqual(getattr(model.predict(other_frame), field), held)
                self.assertEqual((freed, held), ([True] * 3, copied))
                with self.assertRaises(FoloIoError): model.predict(self.tmp / "missing.png")
                model.close()
                gc.collect()
                self.assertEqual((freed, held, copy.deepcopy(held)), ([True] * 3, copied, copied))
                pixels = held.pixels
                del held
                if rows is not None: self.assertEqual((freed, rows.tolist()), ([True] * 3, want[2:4]))  # Two rows keep the whole map.
                left = [rows]
                rows = None
                thread = threading.Thread(target=left.clear)
                thread.start(); thread.join()
                self.assertEqual((freed, pixels.tolist()), ([True] * 4, want))

    def test_folo_runs_both(self) -> None:
        for task, kind, field in (("semseg", folo.SemanticSegmenter, "class_map"), ("depth", folo.DepthEstimator, "depth")):
            with self.subTest(task), folo.Folo(self.models[task], device="cpu", imgsz=96) as model, kind(self.models[task], device="cpu") as alone:
                result: Any = model(self.tmp / "a.png")
                self.assertEqual((model.task, result.task, type(model.detector), Path(result.path).name), (task, task, kind, "a.png"))
                self.assertEqual(model.names, {0: "circle", 1: "square", 2: "triangle"} if task == "semseg" else {})
                self.assertEqual(getattr(result, field), getattr(alone(self.frame, imgsz=96), field))
                self.assertEqual([getattr(r, field) for r in model([self.frame] * 2, batch=2, stream=True)], [getattr(result, field)] * 2)
                if (Image := _helpers.optional_import("PIL.Image")) is not None:
                    saved: Any = model(self.tmp / "a.png", save=True, save_dir=self.tmp / task)
                    with Image.open(saved.save_path) as drawn: self.assertEqual(drawn.size, (self.WIDTH, self.HEIGHT))


if __name__ == "__main__":
    unittest.main()
