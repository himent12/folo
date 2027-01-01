"""Image classification and oriented boxes: native results, options, ``Results``, drawing and labels, then real models."""

from __future__ import annotations

import copy, ctypes, json, math, pickle, sys, unittest
from pathlib import Path
from typing import Any, Dict, List, Tuple
from unittest import mock

import _helpers
import folo
from folo import _decode
from folo._ffi import CFoloClassifyResult, CFoloClassScore, CFoloObbDetection, CFoloObbResult, CFoloTiming
from folo.errors import FoloInvalidConfigError, FoloInvalidHandleError, FoloInvalidImageError, FoloInvalidWeightsError
from folo.tasks import _task_options

CLASSES = ("ship", 'a"],"timing":{b', "plane")
NAMES = dict(enumerate(CLASSES))
TIMING = {"preprocess_ms": 1.0, "inference_ms": 2.0, "postprocess_ms": 0.5, "total_ms": 3.5}
# A 3-4-5 triangle turns the first box, so that its corners are round numbers. The second is upright, the third at the edge.
TURNED = math.atan2(3, 4)
BOXES = ((20.0, 15.0, 20.0, 10.0, TURNED, 0.875, 0), (30.0, 10.0, 8.0, 4.0, 0.0, 0.5, 2), (0.0, 0.0, 10.0, 5.0, TURNED, 0.25, 0))
CORNERS = (((25.0, 25.0), (31.0, 17.0), (15.0, 5.0), (9.0, 13.0)), ((34.0, 12.0), (34.0, 8.0), (26.0, 8.0), (26.0, 12.0)),
           ((2.5, 5.0), (5.5, 1.0), (-2.5, -5.0), (-5.5, -1.0)))
PROBS = (0.125, 0.25, 0.625)


def _report(**fields: object) -> bytes:
    head = {"image": {"width": 40, "height": 30}, **fields, "timing": TIMING, "device": "cpu", "precision": "f32"}
    head["effective"] = {"imgsz": 64, "top_k": 2} if "top" in fields else {"imgsz": 64, "conf": 0.25, "iou": 0.45, "max_det": 300, "agnostic_nms": True, "classes": [0, 2]}
    return json.dumps(head, separators=(",", ":")).encode()


def classified() -> folo.ClassifyResult:
    """What the native library would return for ``PROBS`` with ``top_k=2``, decoded."""
    order = (2, 1)
    table = (CFoloClassScore * 2)(*(CFoloClassScore(i, PROBS[i], CLASSES[i].encode()) for i in order))
    text = _report(top=[{"class": i, "name": CLASSES[i], "score": PROBS[i]} for i in order])
    native = CFoloClassifyResult(40, 30, table, 2, (ctypes.c_float * 3)(*PROBS), 3, CFoloTiming(1.0, 2.0, 0.5, 3.5), text)
    return _decode.decode_classes(_decode.CLASSIFY_RESULT.unpack_from(native), CLASSES)


def oriented(count: int = 3) -> folo.ObbResult:
    """What the native library would return for the first ``count`` of ``BOXES``, decoded."""
    found = [CFoloObbDetection(*box[:5], (ctypes.c_float * 8)(*(v for corner in corners for v in corner)), *box[5:]) for box, corners in zip(BOXES, CORNERS)]
    text = _report(boxes=[{"class": box[6], "name": CLASSES[box[6]], "score": box[5]} for box in BOXES[:count]])
    native = CFoloObbResult(40, 30, (CFoloObbDetection * 3)(*found), count, CFoloTiming(1.0, 2.0, 0.5, 3.5), text)
    return _decode.decode_obb(_decode.OBB_RESULT.unpack_from(native), CLASSES)


def tracked(*boxes: Tuple[int, float, int]) -> folo.TrackResult:
    """Tracks as ``(class id, score, track id)``, all in one place."""
    tracks = tuple(folo.DetectionBox(9.0, 5.0, 31.0, 25.0, conf, cls, CLASSES[cls], track_id=id_, age=1, hits=1) for cls, conf, id_ in boxes)
    return folo.TrackResult(1, len(tracks), 0, tracks)


class NearlyEqual(unittest.TestCase):
    def assertNear(self, got: Any, want: Any, delta: float = 1e-4) -> None:
        """Compares numbers in tuples and lists of the same shape."""
        if isinstance(want, (tuple, list)):
            self.assertEqual(len(got), len(want))
            for a, b in zip(got, want): self.assertNear(a, b, delta)
        else:
            self.assertAlmostEqual(got, want, delta=delta)


class TestNativeResults(NearlyEqual):
    def test_struct_formats_match_the_ctypes_layouts(self) -> None:
        for layout, kind in ((_decode.CLASS_SCORE, CFoloClassScore), (_decode.CLASSIFY_RESULT, CFoloClassifyResult),
                             (_decode.OBB, CFoloObbDetection), (_decode.OBB_RESULT, CFoloObbResult)):
            self.assertEqual(layout.size, ctypes.sizeof(kind))

    def test_classes(self) -> None:
        result = classified()
        self.assertEqual((result.width, result.height, result.probs, result.device, result.precision), (40, 30, PROBS, "cpu", "f32"))
        self.assertEqual(result.top, (folo.ClassScore(2, 0.625, "plane"), folo.ClassScore(1, 0.25, CLASSES[1])))
        # As a sequence it is its best classes, so that a result is never empty and thus never false.
        self.assertEqual((len(result), result[0].class_name, [one.class_id for one in result], result[0].score), (2, "plane", [2, 1], 0.625))
        self.assertEqual((result.boxes, result.class_names, result.timing.total_ms), ((), CLASSES, 3.5))
        self.assertEqual((result.effective.top_k, result.effective.imgsz, result.effective.classes), (2, 64, None))
        self.assertNotIn("raw_json", vars(result))
        self.assertEqual(result.raw_json["top"][0]["name"], "plane")
        self.assertEqual(pickle.loads(pickle.dumps(classified())), result)

    def test_rotated_boxes(self) -> None:
        result = oriented()
        first = result[0]
        self.assertIsInstance(first, folo.DetectionBox)
        self.assertNear(first.xywhr, BOXES[0][:5])
        self.assertEqual((first.corners, first.xyxy, first.conf, first.class_name), (CORNERS[0], (9.0, 5.0, 31.0, 25.0), 0.875, "ship"))
        self.assertEqual((first.area, first.track_id, first.xywh), (200.0, None, (20.0, 15.0, 22.0, 20.0)))
        self.assertEqual([box.class_id for box in result], [0, 2, 0])
        self.assertEqual((result.effective.classes, result.effective.agnostic_nms, result.effective.top_k), ((0, 2), True, None))
        self.assertEqual(copy.copy(first), first)
        self.assertEqual(pickle.loads(pickle.dumps(oriented())), result)
        self.assertEqual((len(oriented(0)), oriented(0).boxes), (0, ()))
        # The dataclass itself makes the same box as the decoder, which does not go through it.
        self.assertEqual(folo.OrientedBox(9.0, 5.0, 31.0, 25.0, 0.875, 0, "ship", cx=20.0, cy=15.0, w=20.0, h=10.0, angle=first.angle, corners=CORNERS[0]), first)


class TestOptions(unittest.TestCase):
    """What reaches the library, from models whose network is not loaded."""

    def sent(self, kind: Any, **options: Any) -> Any:
        model = object.__new__(kind)
        model._info = folo.DetectorInfo.from_dict({"classes": list(CLASSES)})
        with mock.patch.object(kind, "_run", side_effect=lambda source, encoded, bgr, decode: (encoded, bgr)):
            encoded, bgr = model("picture", **options)
        self.assertIs(bgr, options.get("bgr", False))
        return json.loads(encoded) if encoded is not None else None

    def test_options(self) -> None:
        self.assertIsNone(self.sent(folo.Classifier))
        self.assertIsNone(self.sent(folo.ObbDetector, bgr=True))
        self.assertEqual(self.sent(folo.Classifier, top_k=3, imgsz=96, detailed_timing=True), {"top_k": 3, "imgsz": 96, "detailed_timing": True})
        self.assertEqual(self.sent(folo.ObbDetector, conf=0.0, iou=0.5, max_det=7, imgsz=64, agnostic_nms=True),
                         {"conf": 0.0, "iou": 0.5, "max_det": 7, "imgsz": 64, "agnostic_nms": True})

    def test_trimmed_inputs(self) -> None:
        for kind in (folo.Segmenter, folo.PoseEstimator, folo.ObbDetector, folo.SemanticSegmenter, folo.DepthEstimator):
            with self.subTest(kind):
                self.assertIs((self.sent(kind, rect=True) or {}).get("rect"), True)
                self.assertNotIn("rect", self.sent(kind, rect=False) or {})
                for bad in (1, None, "yes"):
                    with self.assertRaisesRegex(FoloInvalidConfigError, "rect must be a bool"): self.sent(kind, rect=bad)
        with self.assertRaises(TypeError): self.sent(folo.Classifier, rect=True)  # It sees the square in the middle.

    def test_classes_are_ids_and_names(self) -> None:
        for classes, want in ((0, [0]), ("ship", ["ship"]), ([2, "ship"], [2, "ship"]), ((), []), ({1}, [1]), ((i for i in (1, 0)), [1, 0])):
            with self.subTest(want=want): self.assertEqual(self.sent(folo.ObbDetector, classes=classes), {"classes": want})
        for bad in (True, 1.5, [None], [1.0], [[0]], [True], object()):
            with self.subTest(bad=bad), self.assertRaisesRegex(FoloInvalidConfigError, "ids or names of classes"): self.sent(folo.ObbDetector, classes=bad)

    def test_flags_are_checked_and_settings_are_encoded_once(self) -> None:
        for kind, bad in ((folo.Classifier, {"detailed_timing": 1}), (folo.ObbDetector, {"agnostic_nms": "yes"}), (folo.ObbDetector, {"conf": math.nan}),
                          (folo.Classifier, {"top_k": [3]}), (folo.Classifier, {"imgsz": {1}})):
            with self.subTest(bad):
                if bad == {"top_k": [3]}: self.assertEqual(self.sent(kind, **bad), bad)  # For the library to refuse.
                else:
                    with self.assertRaises(FoloInvalidConfigError): self.sent(kind, **bad)
        options: Dict[str, Any] = dict(top_k=4, imgsz=None, detailed_timing=False)
        self.assertIs(_task_options(**options), _task_options(**options))
        # Equal to Python, but not to the library.
        self.assertNotEqual(_task_options(**{**options, "top_k": 1}), _task_options(**{**options, "top_k": True}))


class TestContainers(NearlyEqual):
    def test_probabilities(self) -> None:
        result = folo.Results(classified(), NAMES, task="classify")
        self.assertEqual((result.probs.data, result.probs.top1, result.probs.top1conf, result.probs.top5), (PROBS, 2, 0.625, [2, 1, 0]))
        self.assertEqual((len(result.boxes), len(result), bool(result), result.obb, result.masks), (0, 0, True, None, None))
        self.assertIsNone(folo.Results(oriented(), NAMES).probs)
        if (np := _helpers.optional_import("numpy")) is not None:
            array = result.probs.numpy()
            self.assertEqual((array.dtype, array.shape, int(array.argmax())), (np.float32, (3,), 2))

    def test_rotated_boxes(self) -> None:
        obb = folo.Results(oriented(), NAMES, task="obb").obb
        self.assertEqual((len(obb), obb.conf, obb.cls, obb.id, obb.orig_shape), (3, (0.875, 0.5, 0.25), (0, 2, 0), None, (30, 40)))
        self.assertNear(obb.xywhr, [box[:5] for box in BOXES])
        # Computed from the angles, in the same order as the corners of the library.
        self.assertNear(obb.xyxyxyxy, CORNERS)
        self.assertNear(obb.xyxyxyxyn[0], [(x / 40, y / 30) for x, y in CORNERS[0]])
        self.assertNear(obb.xyxy[0], (9.0, 5.0, 31.0, 25.0))
        self.assertNear(obb.data[1], (30.0, 10.0, 8.0, 4.0, 0.0, 0.5, 2.0))
        with self.assertRaisesRegex(ValueError, "orig_shape"): folo.ObbBoxes(((0.0, 0.0, 1.0, 1.0, 0.0),), (0.5,), (0,)).xyxyxyxyn
        if _helpers.optional_import("numpy") is not None:
            self.assertEqual((obb.numpy().shape, folo.Results(oriented(0), NAMES).obb.numpy().shape), ((3, 7), (0, 7)))
            self.assertEqual(folo.Results(oriented(), NAMES, tracks=tracked()).obb.numpy().shape, (0, 8))

    def test_equal_scores_keep_their_rotated_boxes(self) -> None:
        result = oriented()
        for box in result.boxes: box.__dict__.update(conf=0.5, class_id=1)
        tracks = folo.TrackResult(1, 2, 0, tracked((1, 0.5, 7), (1, 0.5, 8)).tracks, {"sources": [2, 0]})
        self.assertEqual([math.isnan(box[0]) for box in folo.Results(result, NAMES, tracks=tracks).obb.xywhr], [True, True])  # type: ignore[union-attr]
        _helpers.tracked_from(tracks, result.boxes)
        self.assertEqual(folo.Results(result, NAMES, tracks=tracks).obb.xywhr, (result.boxes[2].xywhr, result.boxes[0].xywhr))  # type: ignore[union-attr]

    def test_a_track_has_the_box_of_its_detection(self) -> None:
        result = folo.Results(oriented(), NAMES, tracks=tracked((2, 0.5, 7), (0, 0.75, 8)))
        self.assertEqual((result.obb.id, result.obb.conf, result.obb.cls), ((7, 8), (0.5, 0.75), (2, 0)))
        self.assertNear(result.obb.xywhr[0], BOXES[1][:5])
        self.assertTrue(all(map(math.isnan, result.obb.xywhr[1])), "no detection has this score, so its angle is not known")
        self.assertNear(result.obb.data[0], (30.0, 10.0, 8.0, 4.0, 0.0, 7.0, 0.5, 2.0))
        rows = result.summary()
        self.assertEqual((rows[0]["track_id"], rows[0]["corners"], "obb" in rows[1] or "corners" in rows[1]), (7, [list(c) for c in CORNERS[1]], False))
        json.loads(result.to_json(), parse_constant=self.fail)  # No NaN.


class TestResults(NearlyEqual):
    def test_summary_and_log_line(self) -> None:
        result = folo.Results(classified(), NAMES, task="classify")
        self.assertEqual(result.verbose(), f"plane 0.62, {CLASSES[1]} 0.25, 3.5 ms")
        rows = [{"name": "plane", "class": 2, "confidence": 0.625}, {"name": CLASSES[1], "class": 1, "confidence": 0.25}]
        self.assertEqual((result.summary(), result.summary(normalize=True), json.loads(result.to_json())), (rows, rows, rows))
        result = folo.Results(oriented(), NAMES, task="obb")
        self.assertEqual(result.verbose(), "2 ship, 1 plane, 3.5 ms")
        self.assertEqual(result.summary(decimals=3)[0], {
            "name": "ship", "class": 0, "confidence": 0.875, "box": {"x1": 9.0, "y1": 5.0, "x2": 31.0, "y2": 25.0},
            "corners": [[25.0, 25.0], [31.0, 17.0], [15.0, 5.0], [9.0, 13.0]], "obb": {"cx": 20.0, "cy": 15.0, "w": 20.0, "h": 10.0, "angle": 0.644},
        })
        row = result.summary(normalize=True)[1]
        self.assertEqual((row["corners"][2], "obb" in row), ([0.65, 0.26667], False))

    def test_data_frames(self) -> None:
        frame = mock.Mock()
        with mock.patch.dict(sys.modules, {"pandas": frame}):
            for result, normalize, columns in (
                (classified(), False, "name class confidence"), (oriented(1), False, "name class confidence x1 y1 x2 y2 cx cy w h angle"),
                (oriented(1), True, "name class confidence x1 y1 x2 y2"),
            ):
                folo.Results(result, NAMES).to_df(normalize=normalize)
                (rows,), options = frame.DataFrame.call_args
                self.assertEqual(options["columns"], columns.split())
                self.assertLessEqual(set(options["columns"]), set(rows[0]))

    def test_labels(self) -> None:
        tmp = _helpers.make_temp_dir("labels"); self.addCleanup(_helpers.remove_temp_dir, tmp)
        def lines(result: Any, **options: Any) -> List[str]:
            with open(folo.Results(result, NAMES, **options.pop("results", {})).save_txt(tmp / "new" / "a.txt", **options), encoding="utf-8") as file: return file.read().splitlines()
        self.assertEqual(lines(classified()), ["0.625000 plane", f"0.250000 {CLASSES[1]}"])
        broken = copy.copy(classified())
        broken.__dict__["top"] = tuple(folo.ClassScore(i, 0.5, name) for i, name in enumerate(("cat\ndog", "a\r\nb \u2028c", "two  spaces")))
        self.assertEqual(lines(broken), ["0.500000 cat dog", "0.500000 a b  c", "0.500000 two  spaces"])
        rows = lines(oriented(), save_conf=True)
        self.assertEqual(rows[0], "0 0.625000 0.833333 0.775000 0.566667 0.375000 0.166667 0.225000 0.433333 0.875000")
        self.assertEqual(lines(oriented(), results={"tracks": tracked((2, 0.5, 7), (0, 0.75, 8))}),
                         ["2 0.850000 0.400000 0.850000 0.266667 0.650000 0.266667 0.650000 0.400000 7"])

    def test_labels_of_rotated_boxes_at_the_edge(self) -> None:
        """What reads these labels refuses corners outside the image."""
        def label(cx: float, cy: float, w: float, h: float, angle: float) -> List[Tuple[float, float]]:
            result = copy.copy(oriented(1))
            result.__dict__["boxes"] = (folo.OrientedBox(-99.0, -99.0, 99.0, 99.0, 0.5, 0, "ship", cx=cx, cy=cy, w=w, h=h, angle=angle),)
            tmp = _helpers.make_temp_dir("labels"); self.addCleanup(_helpers.remove_temp_dir, tmp)
            with open(folo.Results(result, NAMES).save_txt(tmp / "a.txt"), encoding="utf-8") as file: values = file.read().split()[1:]
            return [(float(x) * 40, float(y) * 30) for x, y in zip(values[::2], values[1::2])]

        # A long box that enters from the left ends where it leaves the image. Half of a square on its corner has a quarter in it.
        self.assertNear(label(0.0, 15.0, 20.0, 2.0, TURNED), [(7.4, 21.8), (8.6, 20.2), (1.2, 14.65), (0.0, 16.25)])
        r = math.sqrt(50)
        self.assertNear(label(0.0, 15.0, 20.0, 20.0, math.pi / 4), [(r, 15 + r), (2 * r, 15.0), (r, 15 - r), (0.0, 15.0)], 1e-3)
        # Upright ones, at one edge, at two, and at all of them.
        self.assertNear(label(20.0, 30.0, 4.0, 20.0, 0.0), [(22.0, 30.0), (22.0, 20.0), (18.0, 20.0), (18.0, 30.0)])
        self.assertNear(label(40.0, 30.0, 20.0, 10.0, 0.0), [(40.0, 30.0), (40.0, 25.0), (30.0, 25.0), (30.0, 30.0)])
        self.assertNear(label(20.0, 15.0, 400.0, 300.0, 0.0), [(40.0, 30.0), (40.0, 0.0), (0.0, 0.0), (0.0, 30.0)])
        # Boxes that pass by a corner of the image, and one far away: the upright box around the first two reaches into it.
        for outside in ((-2.0, -2.0, 2.0, 16.0, math.pi / 4), (42.0, 32.0, 2.0, 16.0, math.pi / 4), (90.0, 15.0, 4.0, 4.0, 0.0)):
            with self.subTest(outside): self.assertEqual(label(*outside), [])
        # Cut at both ends and at any angle: still that angle, inside the image and the box, and no smaller than a search finds.
        for cx, cy, w, h, angle in ((20.0, 15.0, 50.0, 8.0, math.pi / 4), (20.0, 15.0, 60.0, 25.0, 0.3), (36.0, 4.0, 30.0, 12.0, 1.2), (3.0, 27.0, 18.0, 18.0, 0.7), (20.0, 15.0, 90.0, 90.0, 0.6)):
            with self.subTest(cx=cx, cy=cy, w=w, h=h, angle=angle):
                (p, q, r_, s), (cos, sin) = label(cx, cy, w, h, angle), (math.cos(angle), math.sin(angle))
                own = [((x - cx) * cos + (y - cy) * sin, (y - cy) * cos - (x - cx) * sin) for x, y in (p, q, r_, s)]
                (right, below), (_, above), (left, _), _ = own
                self.assertNear(own, [(right, below), (right, above), (left, above), (left, below)])  # The same angle and order.
                self.assertTrue(-w / 2 - 1e-4 <= left < right <= w / 2 + 1e-4 and -h / 2 - 1e-4 <= above < below <= h / 2 + 1e-4)
                fits = lambda u, v: 0 <= cx + u * cos - v * sin <= 40 and 0 <= cy + u * sin + v * cos <= 30
                steps = [i / 24 - 0.5 for i in range(25)]
                inside = [[fits(u * w, v * h) for v in steps] for u in steps]
                best = max(((i - k) * (j - m) for i in range(25) for k in range(i) for j in range(25) for m in range(j)
                            if inside[i][j] and inside[i][m] and inside[k][j] and inside[k][m]), default=0) * w * h / 576
                self.assertGreaterEqual((right - left) * (below - above), best - 1e-3)

    def test_plot(self) -> None:
        if (Image := _helpers.optional_import("PIL.Image")) is None: self.skipTest("Pillow not installed")
        gray, red = (100, 100, 100), (255, 56, 56)
        image = Image.new("RGB", (40, 30), gray)
        result = folo.Results(oriented(1), NAMES, orig_img=image, task="obb")
        drawn = result.plot(labels=False, line_width=1)
        middle = lambda a, b: tuple(round((p + q) / 2) for p, q in zip(CORNERS[0][a], CORNERS[0][b]))
        for a, b in ((0, 1), (1, 2), (2, 3), (3, 0)):
            x, y = middle(a, b)
            self.assertIn(red, {drawn.getpixel((x + i, y + j)) for i in (-1, 0, 1) for j in (-1, 0, 1)}, (a, b))
        # Nothing along the upright box, whose corners are empty.
        self.assertEqual({drawn.getpixel(at) for at in ((9, 5), (30, 5), (9, 24), (30, 24), (20, 15))}, {gray})
        self.assertNotEqual(result.plot(line_width=1).tobytes(), drawn.tobytes())
        self.assertEqual(result.plot(boxes=False).tobytes(), image.tobytes())
        # Without a known angle a track is drawn as the upright box that it is.
        upright = folo.Results(oriented(1), NAMES, orig_img=image, tracks=tracked((0, 0.75, 20))).plot(labels=False, line_width=1)
        self.assertEqual((upright.getpixel((9, 5)), upright.getpixel((30, 5))), (red, red))
        # The label starts at the highest corner, and at the edge of the image when that one is above it.
        wide = Image.new("RGB", (400, 60), gray)
        for top in (-60.0, 0.0):
            high = copy.copy(oriented(1))
            high.__dict__["boxes"] = (folo.OrientedBox(100.0, top, 300.0, 50.0, 0.5, 0, "ship", cx=200.0, cy=(top + 50.0) / 2, w=200.0, h=50.0 - top),)
            row = [x for x in range(400) if folo.Results(high, NAMES, orig_img=wide).plot(line_width=1).getpixel((x, 1)) == red]
            self.assertTrue(row[0] == 100 and row[20] < 140, (top, row[:21]))  # Its letters are not red.

        listed = folo.Results(classified(), NAMES, orig_img=image, task="classify")
        self.assertEqual(listed.plot().getpixel((0, 0)), (255, 112, 31))
        self.assertNotEqual(listed.plot().tobytes(), listed.plot(conf=False).tobytes())
        for off in ({"probs": False}, {"labels": False}): self.assertEqual(listed.plot(**off).tobytes(), image.tobytes())
        self.assertEqual(image.getpixel((0, 0)), gray)

    def test_crops(self) -> None:
        if (Image := _helpers.optional_import("PIL.Image")) is None: self.skipTest("Pillow not installed")
        tmp = _helpers.make_temp_dir("crops"); self.addCleanup(_helpers.remove_temp_dir, tmp)
        image = Image.new("RGB", (40, 30))
        (path,) = folo.Results(oriented(1), NAMES, orig_img=image).save_crop(tmp)
        with Image.open(path) as crop: self.assertEqual(crop.size, (22, 20))
        self.assertEqual(folo.Results(classified(), NAMES, orig_img=image).save_crop(tmp), [])


class TestFoloOnTaskModels(unittest.TestCase):
    """``Folo`` with scripted models."""

    FRAME = (bytes(40 * 30 * 3), 40, 30)

    def model(self, task: str) -> folo.Folo:
        tmp = _helpers.make_temp_dir("task-model"); self.addCleanup(_helpers.remove_temp_dir, tmp)
        model = folo.Folo(_helpers.write_folo_header(tmp / "m.folo", task=task), device="cpu")
        self.addCleanup(model.close)
        return model

    def scripted(self, kind: Any, task: str, result: Any) -> Tuple[folo.Folo, mock.Mock]:
        network = object.__new__(kind)
        folo._ffi._NativeHandle.__init__(network, None, kind.__name__, lambda handle: None)  # type: ignore[arg-type,attr-defined]
        network._handle, network._info = ctypes.c_void_p(1), folo.DetectorInfo.from_dict({"task": task, "classes": list(CLASSES)})
        model = self.model(task)
        model._detector = network
        patch = mock.patch.object(kind, "predict", return_value=result)
        self.addCleanup(patch.stop)
        return model, patch.start()

    def test_predictions(self) -> None:
        model, predict = self.scripted(folo.Classifier, "classify", classified())
        results: Any = model([self.FRAME] * 3, batch=2, top_k=2, bgr=True)
        self.assertEqual([call.args for call in predict.call_args_list], [(self.FRAME,)] * 3)
        self.assertEqual(predict.call_args.kwargs, {"bgr": True, "top_k": 2})
        self.assertEqual([(r.task, r.probs.top1) for r in results], [("classify", 2)] * 3)
        for options, name in (({"conf": 0.5}, "conf"), ({"preset": "fast", "iou": 0.5}, "iou`, `preset"), ({"polygons": True}, "polygons")):
            with self.subTest(name), self.assertRaisesRegex(FoloInvalidConfigError, f"`{name}` is not an option of `classify` models"): model(self.FRAME, **options)
        model, predict = self.scripted(folo.ObbDetector, "obb", oriented())
        self.assertEqual(model(self.FRAME, conf=0.5, classes=["ship"], agnostic_nms=True).obb.cls, (0, 2, 0))  # type: ignore[union-attr]
        self.assertEqual(predict.call_args.kwargs, {"bgr": False, "conf": 0.5, "classes": ("ship",), "agnostic_nms": True})
        # An iterator holds for every image, not only for the first.
        for call in (lambda: model([self.FRAME] * 3, batch=2, classes=iter(["ship", 2])), lambda: list(model([self.FRAME] * 3, stream=True, classes=(i for i in ("ship", 2)))),
                     lambda: model([self.FRAME] * 3, classes={"ship": 1, 2: 1}.keys())):
            predict.reset_mock(); call()
            self.assertEqual([one.kwargs["classes"] for one in predict.call_args_list], [("ship", 2)] * 3)
        with self.assertRaisesRegex(FoloInvalidConfigError, "ids or names of classes"): model(self.FRAME, classes=1.5)
        with self.assertRaisesRegex(FoloInvalidConfigError, "`conf_inclusive` is not an option of `obb` models"): model(self.FRAME, conf_inclusive=True)

    def test_tracking_asks_for_weak_boxes_and_keeps_the_exact_conf(self) -> None:
        model, predict = self.scripted(folo.ObbDetector, "obb", oriented())
        with mock.patch("folo.model.Tracker") as tracker:
            tracker.return_value.update.return_value = tracked((2, 0.5, 7))
            tracker.return_value.uses_frames = False
            result: Any = model.track(self.FRAME)
            self.assertEqual(predict.call_args.kwargs, {"bgr": False, "conf": 0.1})
            self.assertEqual((result.obb.id, len(tracker.return_value.update.call_args.args[0])), ((7,), 3))
            # These models find boxes from `conf` on, so those with exactly that score count here too.
            model.track(self.FRAME, conf=0.5)
            self.assertEqual([box.conf for box in tracker.return_value.update.call_args.args[0]], [0.875, 0.5])
            self.assertEqual(predict.call_args.kwargs, {"bgr": False, "conf": 0.5})
            predict.reset_mock(); model.track([self.FRAME] * 3, classes=iter([0]))
            self.assertEqual([one.kwargs["classes"] for one in predict.call_args_list], [(0,)] * 3)
            # A loaded model does not need its file any more, and is still what it was when another one takes its place.
            path = Path(str(model.weights))
            for change in (lambda: _helpers.write_folo_header(path, task="classify"), path.unlink):
                change(); predict.reset_mock(); model.track(self.FRAME, conf=0.5)
                self.assertEqual(predict.call_args.kwargs, {"bgr": False, "conf": 0.5})
        # The tracker does not get the boxes that `conf` drops, and its sources count without them.
        same = oriented()
        for box, conf in zip(same.boxes, (0.25, 0.5, 0.5)): box.__dict__.update(conf=conf, class_id=2)
        model, predict = self.scripted(folo.ObbDetector, "obb", same)
        with mock.patch("folo.model.Tracker") as tracker:
            tracker.return_value.uses_frames = False
            for sources, want in (([1, 0], [2, 1]), ([0, 1], [1, 2]), ([1, 2], [None, None]), ([1], [None, None])):
                made = folo.TrackResult(1, 2, 0, tracked((2, 0.5, 7), (2, 0.5, 8)).tracks, {"sources": sources})
                tracker.return_value.update.side_effect = lambda boxes, tracks=made, **_: _helpers.tracked_from(tracks, boxes)
                turned: Any = model.track(self.FRAME, conf=0.5).obb  # type: ignore[union-attr]
                self.assertEqual([next((i for i, box in enumerate(same.boxes) if box.xywhr == row), None) for row in turned.xywhr], want)
        with self.assertRaisesRegex(FoloInvalidConfigError, r"track\(\) follows boxes.*`classify` model"): self.model("classify").track(self.FRAME, stream=True)

    def test_what_these_models_cannot_do(self) -> None:
        for task in ("classify", "obb"):
            model = self.model(task)
            for call, error in ((lambda: model("clip.mp4"), "videos are for detection models"), (model.profile, r"profile\(\)"),
                                (lambda: model.benchmark("d"), r"benchmark\(\)"), (lambda: model.val("d"), r"val\(\) is for detection, instance segmentation and pose models"),
                                (lambda: model.train("d"), r"train\(\) is for detection, instance segmentation and pose models"), (model.export, "")):
                with self.subTest(task, error=error), self.assertRaisesRegex(FoloInvalidConfigError, f"{error}.*`{task}` model"): call()


@_helpers.needs_library
class TestRealModels(NearlyEqual):
    """Models with random heads on the tiny detector of the end-to-end tests: what they find is arbitrary, but not trivial."""

    WIDTH, HEIGHT = 96, 64
    OPTIONS: Dict[str, Any] = {"conf": 0.0005, "imgsz": 192}

    def setUp(self) -> None:
        if (models := _helpers.task_models()) is None: self.skipTest("no built folo program")
        self.models, self.detector = models, _helpers.synthetic_run().model  # type: ignore[union-attr]
        self.rgb = _helpers.synthetic_rgb_bytes(self.WIDTH, self.HEIGHT)
        self.frame = (self.rgb, self.WIDTH, self.HEIGHT)
        tmp = _helpers.make_temp_dir("task-image"); self.addCleanup(_helpers.remove_temp_dir, tmp)
        self.sources = _helpers.same_picture(tmp, self.rgb, self.WIDTH, self.HEIGHT)

    def test_classifier(self) -> None:
        with folo.Classifier(self.models["classify"], device="cpu") as model:
            self.assertEqual((model.info.task, model.info.embed, model.classes), ("classify", 24, ("circle", "square", "triangle")))
            result = model.predict(self.frame, imgsz=96)
            self.assertNear(sum(result.probs), 1.0, 1e-5)
            self.assertEqual([(one.class_id, one.conf, one.class_name) for one in result],
                             [(i, result.probs[i], model.classes[i]) for i in sorted(range(3), key=lambda i: -result.probs[i])])
            self.assertEqual([(row["class"], row["name"]) for row in result.raw_json["top"]], [(one.class_id, one.class_name) for one in result])
            self.assertEqual((result.width, result.height, result.effective.imgsz, result.effective.top_k), (self.WIDTH, self.HEIGHT, 96, 3))
            self.assertGreater(max(result.probs) - min(result.probs), 0.01, "a model that cannot decide proves little")
            for name, source, bgr in self.sources:
                with self.subTest(name): self.assertEqual(model(source, bgr=bgr, imgsz=96).probs, result.probs)
            # The checks above and below would prove nothing with a model that answers the same to every picture.
            others = [model(source, bgr=bgr, imgsz=96).probs for source, bgr in ((self.frame, True), ((bytes(len(self.rgb)), *self.frame[1:]), False))]
            for other in others: self.assertGreater(max(abs(a - b) for a, b in zip(other, result.probs)), 1e-4)
            best = model(self.frame, imgsz=96, top_k=1, detailed_timing=True)
            self.assertEqual((best.top, best.probs), (result.top[:1], result.probs))
            # Only the square in the middle counts.
            side = self.HEIGHT
            cut = b"".join(self.rgb[(y * self.WIDTH + (self.WIDTH - side) // 2) * 3 :][: side * 3] for y in range(side))
            self.assertNear(model((cut, side, side), imgsz=96).probs, result.probs, 1e-6)
            left = b"".join(self.rgb[y * self.WIDTH * 3 :][: side * 3] for y in range(side))
            self.assertGreater(max(abs(a - b) for a, b in zip(model((left, side, side), imgsz=96).probs, result.probs)), 1e-5)
            for bad in ({"top_k": 0}, {"top_k": -1}, {"top_k": [3]}, {"imgsz": 33}, {"bgr": "yes"}):
                with self.subTest(bad), self.assertRaises(FoloInvalidConfigError): model.predict(self.frame, **bad)
            with self.assertRaises(FoloInvalidImageError): model.predict((b"12", 1, 1))
        with self.assertRaises(FoloInvalidHandleError): model.predict(self.frame)

    def test_oriented_boxes(self) -> None:
        with folo.ObbDetector(self.models["obb"], device="cpu") as model:
            self.assertEqual((model.info.task, model.info.head_mode, model.info.has_o2o, model.info.embed), ("obb", "o2m", False, None))
            result = model.predict(self.frame, **self.OPTIONS)
            self.assertGreater(len(result), 3)
            self.assertGreater(len({round(box.angle, 2) for box in result}), 3, "boxes that all lie the same prove little")
            self.assertGreater(len({box.class_id for box in result}), 1)
            for box, row in zip(result.boxes, result.raw_json["boxes"]):
                self.assertNear(box.xywhr, [row[key] for key in ("cx", "cy", "w", "h", "angle")])
                self.assertNear(box.corners, row["corners"])
                self.assertEqual((box.class_id, box.class_name), (row["class"], row["name"]))
                self.assertTrue(0.0 <= box.angle < math.pi / 2)
            self.assertNear(folo.Results(result, NAMES).obb.xyxyxyxy, [box.corners for box in result], 1e-3)
            for name, source, bgr in self.sources:
                with self.subTest(name): self.assertEqual(model(source, bgr=bgr, **self.OPTIONS).boxes, result.boxes)
            self.assertNotEqual(model(self.frame, bgr=True, **self.OPTIONS).boxes, result.boxes)
            trimmed = model(self.frame, rect=True, **self.OPTIONS)
            self.assertEqual((trimmed.effective.rect, result.effective.rect, len(trimmed) > 3), (True, False, True))
            self.assertNotEqual(trimmed.boxes, result.boxes)

            names = model.classes
            wanted = result[0].class_id
            only = model.predict(self.frame, classes=names[wanted].upper(), **self.OPTIONS)
            self.assertEqual(({box.class_id for box in only}, only.effective.classes), ({wanted}, (wanted,)))
            self.assertEqual(only.boxes, model.predict(self.frame, classes=[wanted], **self.OPTIONS).boxes)
            self.assertEqual(only.boxes, tuple(box for box in result if box.class_id == wanted))
            self.assertEqual(model.predict(self.frame, classes=[], **self.OPTIONS).boxes, ())
            self.assertEqual(model.predict(self.frame, max_det=2, **self.OPTIONS).boxes, result.boxes[:2])
            self.assertEqual(model.predict(self.frame, conf=1.0).boxes, ())
            fewer = model.predict(self.frame, agnostic_nms=True, iou=0.1, **self.OPTIONS)
            self.assertTrue(fewer.effective.agnostic_nms and len(fewer) < len(model.predict(self.frame, iou=0.1, **self.OPTIONS)))
            for bad in ({"classes": "boat"}, {"classes": 3}, {"conf": 2.0}, {"max_det": 0}, {"iou": "x"}, {"agnostic_nms": 1}):
                with self.subTest(bad), self.assertRaises(FoloInvalidConfigError): model.predict(self.frame, **bad)
        for kind, task in ((folo.ObbDetector, "classify"), (folo.Classifier, "obb"), (folo.Detector, "obb"), (folo.Detector, "classify")):
            with self.subTest(kind, task=task), self.assertRaises(FoloInvalidWeightsError): kind(self.models[task], device="cpu")

    def test_folo_runs_both(self) -> None:
        with folo.Folo(self.models["classify"], device="cpu", imgsz=96) as model, folo.Classifier(self.models["classify"], device="cpu") as alone:
            result: Any = model(self.frame, top_k=2)
            self.assertEqual((model.task, result.task, len(result.prediction.top), model.names[2]), ("classify", "classify", 2, "triangle"))
            self.assertEqual(result.probs.data, alone(self.frame, imgsz=96).probs)
            self.assertEqual([r.probs for r in model([self.frame] * 2, batch=2, stream=True)], [result.probs] * 2)
        with folo.Folo(self.models["obb"], device="cpu", imgsz=192) as model:
            result = model(self.frame, conf=0.0005)
            self.assertEqual((model.task, result.task, len(result.obb), len(result.boxes)), ("obb", "obb", len(result.prediction), len(result.prediction)))
            low = {"high_thresh": 0.0002, "low_thresh": 0.0001, "new_track_thresh": 0.0002}
            frames: Any = model.track([self.frame] * 2, conf=0.0005, tracker=low)
            self.assertGreater(len(frames[1].obb), 3)
            self.assertEqual((frames[1].obb.id, frames[1].boxes.id), (tuple(frames[0].boxes.id), frames[0].boxes.id))
            # The picture stands still, so every track is still where its detection is.
            for box, turned in zip(frames[1].boxes, frames[1].obb.xyxy): self.assertNear(turned, box.xyxy, 0.5)
            self.assertEqual(frames[1].obb.xywhr, tuple(result.prediction.boxes[i].xywhr for i in frames[1].tracks.sources))


if __name__ == "__main__":
    unittest.main()
