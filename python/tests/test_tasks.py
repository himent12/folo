"""Segmentation and pose: native results, ``Results.masks`` and ``keypoints``, drawing and labels, then real models."""

from __future__ import annotations

import copy, ctypes, dataclasses, json, pickle, unittest
from typing import Any, List, Optional, Sequence, Set, Tuple
from unittest import mock

import _helpers
import folo
from folo import _decode
from folo._ffi import CFoloDetection, CFoloMask, CFoloPoseResult, CFoloSegmentResult, CFoloTiming
from folo.errors import FoloInvalidConfigError, FoloInvalidHandleError, FoloInvalidImageError, FoloInvalidWeightsError, FoloIoError, FoloMissingToolError
from folo.results import _detections_of

CLASSES = ("cat", 'd"],"timing":{og')
TIMING = {"preprocess_ms": 1.0, "inference_ms": 2.0, "postprocess_ms": 0.5, "total_ms": 3.5}
EFFECTIVE = {"imgsz": 64, "conf": 0.25, "iou": 0.7, "max_det": 300, "nms_kind": "standard", "multi_label": False, "conf_inclusive": False}
BOXES = ((2.0, 1.0, 12.0, 4.0, 0.875, 0), (0.0, 0.0, 9.0, 3.0, 0.5, 1), (5.0, 5.0, 6.0, 6.0, 0.25, 0))
# A 10 x 3 window with a hole in its second row, a 9 x 1 one, and an object without pixels.
MASKS = ((2, 1, 10, 3, 27), (0, 2, 9, 1, 9), (0, 0, 0, 0, 0))
BITS = bytes((0xFF, 0xC0, 0b11000111, 0xC0, 0xFF, 0xC0)), bytes((0xFF, 0x80)), b""
POLYGONS = [[[[12.0, 1.0], [12.0, 4.0], [2.0, 4.0], [2.0, 1.0]], [[4.0, 2.0], [4.0, 3.0], [7.0, 3.0], [7.0, 2.0]]], [[[9.0, 2.0], [9.0, 3.0], [0.0, 3.0], [0.0, 2.0]]], []]
POINTS = (((3.0, 2.0, 0.75), (11.0, 3.0, 0.25)), ((1.0, 1.0, 0.5), (8.0, 2.0, 1.0)), ((5.0, 5.0, 0.0), (6.0, 6.0, 0.0)))


def _dumps(value: object) -> bytes: return json.dumps(value, separators=(",", ":"), ensure_ascii=False).encode()


def _report(objects: Sequence[dict], **more: object) -> bytes:
    names = [dict(zip(("x1", "y1", "x2", "y2", "score", "class"), box), name=CLASSES[box[5]]) for box in BOXES]
    wire = [{**name, **extra} for name, extra in zip(names, objects)]
    return _dumps({"image": {"width": 16, "height": 8}, "boxes": wire, **more, "timing": TIMING, "device": "cpu", "precision": "f32", "effective": EFFECTIVE})


def segments(polygons: bool = True, count: int = 3) -> folo.SegmentResult:
    """What the native library would return for the objects above, decoded."""
    pixels = b"".join(BITS[:count])
    data = (ctypes.c_uint8 * max(1, len(pixels)))(*pixels)
    masks, at = [], ctypes.addressof(data)
    for (x, y, w, h, area), bits in zip(MASKS[:count], BITS):
        masks.append(CFoloMask(x, y, w, h, (w + 7) // 8, area, at if bits else None))
        at += len(bits)
    table, dets = (CFoloMask * max(1, count))(*masks), (CFoloDetection * max(1, count))(*(CFoloDetection(*box) for box in BOXES[:count]))
    text = _report([{"polygons": p} if polygons else {} for p in POLYGONS[:count]])
    native = CFoloSegmentResult(16, 8, dets, table, count, ctypes.addressof(data) if pixels else None, len(pixels), 0, CFoloTiming(1.0, 2.0, 0.5, 3.5), text)
    return _decode.decode_segments(_decode.SEGMENT_RESULT.unpack_from(native), CLASSES, polygons)


def poses(shape: Tuple[int, int] = (2, 3), stride: int = 3) -> folo.PoseResult:
    values = [v for points in POINTS for x, y, conf in points for v in (x, y, conf, *([9.0] * (stride - 3)))]
    floats, dets = (ctypes.c_float * len(values))(*values), (CFoloDetection * 3)(*(CFoloDetection(*box) for box in BOXES))
    native = CFoloPoseResult(16, 8, dets, 3, floats, 2, stride, CFoloTiming(1.0, 2.0, 0.5, 3.5), _report([{}] * 3, kpt_count=2))
    return _decode.decode_poses(_decode.POSE_RESULT.unpack_from(native), CLASSES, shape)


def _with(result: Any, **fields: object) -> Any:
    """A copy of a result with other fields."""
    other = copy.copy(result)
    other.__dict__.update(fields)
    return other


def tracked(*boxes: Tuple[int, float, float]) -> folo.TrackResult:
    """Tracks of detections by index, each moved by a bit, as a filter does."""
    tracks = [folo.DetectionBox(*(v + move for v in BOXES[i][:4]), BOXES[i][4], BOXES[i][5], CLASSES[BOXES[i][5]], track_id=int(id_), age=1, hits=1)
              for i, id_, move in boxes]
    return folo.TrackResult(1, len(tracks), 0, tuple(tracks))


NAMES = dict(enumerate(CLASSES))


class TestNativeResults(unittest.TestCase):
    def test_struct_formats_match_the_ctypes_layouts(self) -> None:
        for layout, kind in ((_decode.MASK, CFoloMask), (_decode.SEGMENT_RESULT, CFoloSegmentResult), (_decode.POSE_RESULT, CFoloPoseResult)):
            self.assertEqual(layout.size, ctypes.sizeof(kind))
        fields = dict(x=1, y=2, width=3, height=4, stride_bytes=2**20, area=2**40, data=2**20 + 7)
        self.assertEqual(_decode.MASK.unpack(bytes(CFoloMask(**fields))), tuple(fields.values()))

    def test_masks_are_copied_with_their_windows(self) -> None:
        result = segments()
        self.assertIsInstance(result, folo.PredictionResult)
        self.assertEqual((result.width, result.height, result.device, result.timing.total_ms), (16, 8, "cpu", 3.5))
        self.assertEqual([(*box.xyxy, box.conf, box.class_id) for box in result.boxes], list(BOXES))
        self.assertEqual([box.class_name for box in result.boxes], [CLASSES[0], CLASSES[1], CLASSES[0]])
        self.assertEqual([(m.x, m.y, m.width, m.height, m.area, m.bits) for m in result.masks], [(*m, b) for m, b in zip(MASKS, BITS)])
        self.assertEqual([m.stride_bytes for m in result.masks], [2, 2, 0])
        self.assertEqual(result.masks[0].xyxy, (2, 1, 12, 4))
        self.assertEqual(segments(count=0).masks, ())

    def test_outlines_are_read_when_they_are_asked_for(self) -> None:
        result = segments()
        self.assertNotIn("raw_json", result.__dict__)
        want = tuple(tuple(tuple(map(tuple, outline)) for outline in outlines) for outlines in POLYGONS)
        self.assertEqual(result.polygons, want)
        self.assertIs(result.polygons, result.polygons)
        self.assertIsNone(segments(polygons=False).polygons)
        # An image without objects says the same, though its report has no outlines either way.
        self.assertEqual((segments(count=0).polygons, segments(polygons=False, count=0).polygons), ((), None))
        by_hand = folo.SegmentResult(result.width, result.height, result.boxes, result.timing, "cpu", "f32", result.effective, masks=result.masks)
        self.assertEqual((by_hand.polygons, len(folo.Results(by_hand, NAMES).summary())), (None, 3))
        self.assertEqual(pickle.loads(pickle.dumps(result)), result)

    def test_keypoints_keep_their_object(self) -> None:
        for stride in (3, 5):
            result = poses(stride=stride)
            self.assertEqual((result.keypoints, result.kpt_shape, len(result)), (POINTS, (2, 3), 3))
            self.assertEqual((result.device, result.effective.max_det, result.effective.mask_threshold), ("cpu", 300, None))
            self.assertNotIn("raw_json", result.__dict__)  # The settings are read without the keypoints before them.

    def test_mask_arrays(self) -> None:
        if (np := _helpers.optional_import("numpy")) is None:
            with self.assertRaisesRegex(FoloMissingToolError, "pip install numpy"): segments().masks[0].numpy()
            return
        hole = np.ones((3, 10), bool); hole[1, 2:5] = False
        arrays = [mask.numpy() for mask in segments().masks]
        self.assertTrue((arrays[0] == hole).all() and arrays[0].dtype == bool)
        self.assertEqual([(a.shape, int(a.sum())) for a in arrays], [((3, 10), 27), ((1, 9), 9), ((0, 0), 0)])


class TestResults(unittest.TestCase):
    def test_masks_belong_to_the_boxes(self) -> None:
        result = folo.Results(segments(), NAMES, task="segment")
        masks = result.masks
        assert masks is not None
        self.assertEqual((len(masks), masks.data, masks.orig_shape, result.keypoints), (3, segments().masks, (8, 16), None))
        self.assertEqual(masks.xy[0], ((12.0, 1.0), (12.0, 4.0), (2.0, 4.0), (2.0, 1.0)))
        self.assertEqual(([len(p) for p in masks.polygons], masks.xy[2], masks.xyn[1][0]), ([2, 1, 0], (), (9 / 16, 2 / 8)))
        self.assertEqual((masks, repr(masks)), (folo.Results(segments(), NAMES).masks, "Masks(3 masks, orig_shape=(8, 16))"))
        self.assertEqual((copy.deepcopy(masks), pickle.loads(pickle.dumps(masks))), (masks, masks))
        with self.assertRaises(AttributeError): masks.missing  # type: ignore[attr-defined]
        if _helpers.optional_import("numpy") is not None:
            full = masks.numpy()
            self.assertEqual((full.shape, full.sum(axis=(1, 2)).tolist(), full[0, 2, 1:13].tolist()), ((3, 8, 16), [27, 9, 0], [False, True, True, False, False, False, True, True, True, True, True, False]))
            with self.assertRaisesRegex(ValueError, "outlines only"): folo.Masks(masks.xy, (8, 16)).numpy()
            self.assertEqual(folo.Results(segments(count=0), NAMES).masks.numpy().shape, (0, 8, 16))  # type: ignore[union-attr]
        with self.assertRaises(ValueError): folo.Masks(masks.xy, (8, 16), masks.data[:1])

    def test_masks_without_outlines(self) -> None:
        result = folo.Results(segments(polygons=False), NAMES)
        assert result.masks is not None
        self.assertEqual((len(result.masks), repr(result.masks)), (3, "Masks(3 masks, orig_shape=(8, 16))"))
        self.assertNotIn("polygons", result.summary()[0])
        again = folo.Results(segments(polygons=False), NAMES).masks
        self.assertEqual((result.masks, hash(result.masks)), (again, hash(again)))
        self.assertNotEqual(result.masks, folo.Results(segments(), NAMES).masks)
        for use in (lambda: result.masks.xy, lambda: result.masks.xyn, lambda: result.save_txt("never.txt")):
            with self.assertRaisesRegex(ValueError, "polygons=False"): use()

    def test_keypoints_belong_to_the_boxes(self) -> None:
        keypoints = folo.Results(poses(), NAMES).keypoints
        assert keypoints is not None and keypoints.conf is not None
        self.assertEqual((keypoints.xy[0], keypoints.conf[0], keypoints.data[1][1]), (((3.0, 2.0), (11.0, 3.0)), (0.75, 0.25), (8.0, 2.0, 1.0)))
        plain = folo.Results(poses((2, 2)), NAMES).keypoints
        assert plain is not None
        self.assertEqual((plain.conf, plain.data[0]), (None, [(3.0, 2.0), (11.0, 3.0)]))
        if _helpers.optional_import("numpy") is not None:
            self.assertEqual((keypoints.numpy().shape, plain.numpy().shape, folo.Keypoints((), (8, 16)).numpy().shape), ((3, 2, 3), (3, 2, 2), (0, 0, 2)))

    def test_tracks_have_the_mask_and_keypoints_of_their_detection(self) -> None:
        tracks = tracked((2, 5, 0.5), (0, 7, -0.25))  # In another order, and without the second detection.
        masks = folo.Results(segments(), NAMES, tracks=tracks).masks
        points = folo.Results(poses(), NAMES, tracks=tracks).keypoints
        assert masks is not None and points is not None
        self.assertEqual((masks.data, [len(p) for p in masks.polygons]), ((segments().masks[2], segments().masks[0]), [0, 2]))
        self.assertEqual(points.data, [list(POINTS[2]), list(POINTS[0])])
        self.assertEqual([row["track_id"] for row in folo.Results(segments(), NAMES, tracks=tracks).summary() if row["polygons"]], [7])
        none = folo.Results(segments(), NAMES, tracks=folo.TrackResult(1, 0, 0, ()))
        self.assertEqual((len(none.masks), none.masks.xy, none.summary()), (0, (), []))  # type: ignore[arg-type,union-attr]

    def test_an_image_without_objects_or_tracks(self) -> None:
        nothing = folo.TrackResult(1, 0, 0, ())
        without_outlines = folo.Results(segments(polygons=False), NAMES, tracks=nothing).masks
        assert without_outlines is not None
        self.assertEqual((len(without_outlines), repr(without_outlines), bool(without_outlines)), (0, "Masks(0 masks, orig_shape=(8, 16))", False))
        tmp = _helpers.make_temp_dir("task-empty"); self.addCleanup(_helpers.remove_temp_dir, tmp)
        self.assertEqual(open(folo.Results(segments(polygons=False), NAMES, tracks=nothing).save_txt(tmp / "a.txt")).read(), "")
        empty = [folo.Results(poses(shape), NAMES, tracks=nothing).keypoints for shape in ((2, 3), (2, 2))]
        none = [folo.Results(_with(poses(shape), boxes=(), keypoints=()), NAMES).keypoints for shape in ((2, 3), (2, 2))]
        self.assertEqual([len(k) for k in empty + none if k is not None], [0] * 4)
        if (np := _helpers.optional_import("numpy")) is not None:
            self.assertEqual(without_outlines.numpy().shape, (0, 8, 16))
            self.assertEqual([k.numpy().shape for k in empty + none if k is not None], [(0, 2, 3), (0, 2, 2)] * 2)
            found = folo.Results(poses(), NAMES).keypoints
            self.assertEqual(np.concatenate([k.numpy() for k in (empty[0], found, none[0]) if k is not None]).shape, (3, 2, 3))

    def test_a_track_has_the_only_detection_with_its_class_and_score(self) -> None:
        def box(x: float, conf: float = 0.5, class_id: int = 0) -> folo.DetectionBox: return folo.DetectionBox(x, 0.0, x + 10, 10.0, conf, class_id)
        def rows(*tracks: folo.DetectionBox) -> List[Optional[int]]: return _detections_of(folo.TrackResult(1, len(tracks), 0, tracks), found)
        found = [box(0.0), box(4.0), box(30.0, class_id=1), box(30.0, 0.25), box(0.0, 0.6)]
        # The library has 32 bits for a score.
        self.assertEqual(rows(box(31.0, class_id=1), box(0.0, 0.25), box(9.0, 0.6000000238418579)), [2, 3, 4])
        # Two detections have this class and score, and no detection has the other: better no mask than one of another object.
        self.assertEqual(rows(box(0.0), box(0.0, 0.75)), [None, None])

    def test_sources_say_which_detection_a_track_has(self) -> None:
        def box(x: float, conf: float = 0.5, class_id: int = 0) -> folo.DetectionBox: return folo.DetectionBox(x, 0.0, x + 10, 10.0, conf, class_id)
        found = [box(0.0), box(0.0), box(4.0), box(30.0, 0.25), box(30.0, 0.6), box(0.0, class_id=1)]
        both, apart = (box(1.0), box(1.0)), (box(1.0), box(30.0, 0.25))

        def rows(tracks: Sequence[folo.DetectionBox], sources: Any, given: Sequence[Any] = found, among: Any = None) -> List[Optional[int]]:
            result = folo.TrackResult(1, len(tracks), 0, tuple(tracks), {} if sources == "old library" else {"sources": sources})
            return _detections_of(_helpers.tracked_from(result, given), given if among is None else among)
        self.assertEqual(rows(both, [2, 0]), [2, 0])
        self.assertEqual(rows((box(9.0, 0.6000000238418579), *both), [4, 1, 0]), [4, 1, 0])  # The library has 32 bits for a score.
        self.assertEqual(rows((), []), [])
        # A track without its detection has another class or score than the library says. The other tracks keep theirs.
        self.assertEqual(rows((*both, box(30.0, 0.25)), [2, 0, 4]), [2, 0, None])
        self.assertEqual(rows(apart, [5, 3]), [None, 3])
        for wrong in ([0], [0, 0], [0, -1], [0, 6], [0, "1"], [0, True], [], {}, "0", None, False, 0):
            with self.subTest(wrong): self.assertEqual(rows(apart, wrong), [None, None])
        # The tracker got them in another order and not all, or only some are left since then.
        part = [found[3], box(7.0), found[2]]
        self.assertEqual(rows((*both, box(30.0, 0.25)), [1, 2, 0], part, [*found, part[1]]), [6, 2, 3])
        self.assertEqual(rows(both, [1, 2], [found[3], found[1], found[2]], found), [None, 2])  # Equal to one that it did not get.
        for left, want in ((found[1:], [1, None]), (found[:1], [None, 0]), ([found[2]], [0, None]), (found[3:], [None, None]), ([found[1]], [None, None]), ([], [None, None])):
            self.assertEqual(rows(both, [2, 0], among=left), want)
        self.assertEqual(rows((box(1.0),), [2], among=found[:1]), [None])  # Not that of another object with the same score.
        # One that is there twice has no row of its own, and that says nothing about the others.
        one, other = box(0.0, 0.75), box(9.0, 0.875)
        for sources, track, want in (([99], 0.875, None), ([0], 0.875, None), ([0], 0.75, None), ([1], 0.75, None), ([2], 0.875, 2)):
            self.assertEqual(rows((box(1.0, track),), sources, [one, one, other]), [want])
        self.assertEqual(rows(both, [2, 0], among=[*found, found[3], found[3]]), [2, 0])
        self.assertEqual(rows(both, [2, 0], among=[*found, found[0]]), [2, None])
        # The tracker got the same object twice, and nobody can say which of the two is left.
        for sources, want in (([0, 1, 2], [None, None, 1]), ([1, 2], [None, 1])):
            self.assertEqual(rows([box(1.0, 0.75), box(1.0, 0.75), box(1.0, 0.875)][-len(sources):], sources, [one, one, other], [one, other]), want)
        # For a plain result, nobody looks at the objects.
        for among, want in ((found[:3], [None, None, 2]), (found[2::-1], [None, None, 0]), (found[1:3], [None, None, 1]), (found[3:], [None] * 3)):
            plain = _helpers.tracked_from(folo.TrackResult(1, 3, 0, (*both, box(1.0)), {"sources": [1, 0, 2]}), found[:3], plain=True)
            self.assertEqual((_detections_of(plain, among), _detections_of(pickle.loads(pickle.dumps(plain)), among)), (want, want))
        # A box that no tracker would take moves the others, and has no track itself.
        for bad in (box(0.0, class_id=-1), *(folo.DetectionBox(x, 0.0, 10.0, 10.0, 0.5, 0) for x in ("bad", 10**400))):  # type: ignore[arg-type]
            self.assertEqual(rows(both, [0, 1], found[1:3], [bad, *found[1:3]]), [1, 2])
        # Python's own 64 bits for a score are as good, in either of them.
        precise = [box(0.0, 0.6), box(20.0, 0.6)]
        short = [box(one.x1, 0.6000000238418579) for one in precise]
        for tracks, given in ((precise, precise), (short, precise), (precise, short)):
            self.assertEqual((rows(tracks, [0, 1], given), rows(tracks, [0, 1], given, given[::-1])), ([0, 1], [1, 0]))
        # Copies are as good, except for boxes that are equal in everything.
        copies = [copy.copy(one) for one in found]
        for tracks, sources, wanted in ((both, [2, 1], [2, None]), (apart, [2, 3], [2, 3])): self.assertEqual(rows(tracks, sources, among=copies), wanted)
        self.assertEqual(rows(both, [1, 0], [(0.0, 0.0, 10.0, 10.0, 0.5, 0), dict(x1=4, y1=0, x2=14, y2=10, conf=0.5, class_id=0)], found[1:]), [1, 0])
        # Without sources, or with other boxes than those of the tracker, only a class and score that are unique count, on both sides.
        moved = [folo.DetectionBox(one.x1 + 1, one.y1, one.x2, one.y2, one.conf, one.class_id) for one in found]
        for source, among in (("old library", found), ([2, 3], moved)):
            self.assertEqual((rows(both, source, among=among), rows(apart, source, among=among)), ([None, None], [None, 3]))
            self.assertEqual(rows(both, source, among=among[2:]), [None, None])  # It can only be that of one of them.
        self.assertEqual(rows(both[:1], "old library", among=found[2:]), [0])
        self.assertEqual(rows((*both, box(30.0, 0.25)), [2, 0, 3], among=[*moved[:2], *found[2:3], *moved[3:]]), [2, None, 3])  # Some are cut off.
        self.assertEqual(rows(both[:1], [2], among=moved[:1]), [None])
        self.assertEqual(_detections_of(folo.TrackResult(1, 2, 0, apart, {"sources": [0, 1]}), found), [None, 3])  # Made by hand.
        for wrong in ([0, 0], None): self.assertEqual(_detections_of(folo.TrackResult(1, 2, 0, apart, {"sources": wrong}), found), [None, None])

    def test_copied_and_pickled_tracks_fit_their_detections(self) -> None:
        pose = _with(poses(), boxes=tuple(folo.DetectionBox(*BOXES[i][:4], 0.5, 1) for i in (0, 0, 2)))
        tracks = folo.TrackResult(1, 2, 0, pose.boxes[:2], {"sources": [1, 0]})
        for given in (pose.boxes, list(pose.boxes)):
            pair = (_helpers.tracked_from(tracks, given), pose)
            for clone in (lambda p: p, copy.deepcopy, lambda p: pickle.loads(pickle.dumps(p)), lambda p: (copy.copy(p[0]), p[1])):
                mine, its = clone(pair)
                self.assertEqual(folo.Results(its, NAMES, tracks=mine).keypoints.data, [list(POINTS[1]), list(POINTS[0])])  # type: ignore[union-attr]

    def test_some_of_the_tracks_keep_their_keypoints(self) -> None:
        pose = _with(poses(), boxes=tuple(folo.DetectionBox(*box[:4], conf, 1) for box, conf in zip(BOXES, (0.5, 0.75, 0.875))))
        tracks = folo.TrackResult(1, 3, 0, tuple(pose.boxes[i] for i in (2, 0, 1)), {"sources": [2, 0, 1]})
        for plain in (False, True):
            _helpers.tracked_from(tracks, pose.boxes, plain=plain)
            self.assertEqual(_detections_of(tracks, pose.boxes), [2, 0, 1])
            for some, want in ((tracks.tracks[:2], [2, 0]), (tracks.tracks[1:], [0, 1]), (tracks.tracks[::-1], [1, 0, 2]), ((), [])):
                kept = dataclasses.replace(tracks, tracks=some)
                self.assertEqual(_detections_of(kept, pose.boxes), want)
                self.assertEqual(folo.Results(pose, NAMES, tracks=kept).keypoints.data, [list(POINTS[i]) for i in want])  # type: ignore[union-attr]
        # It is the rule for older libraries, which does not guess either. What the tracker itself returned has to fit.
        same = _with(pose, boxes=(pose.boxes[0], *[dataclasses.replace(pose.boxes[2], x1=0.0)] * 2))
        self.assertEqual(_detections_of(dataclasses.replace(tracks, tracks=tracks.tracks[:2]), same.boxes), [None, 0])
        short = _helpers.tracked_from(folo.TrackResult(1, 2, 0, tracks.tracks[:2], {"sources": [2, 0, 1]}), pose.boxes)
        self.assertEqual((short.sources, _detections_of(short, pose.boxes)), (None, [None, None]))

    def test_tracks_keep_nothing_but_boxes(self) -> None:
        given = [dict(x1=0, y1=0, x2=10, y2=10, conf=0.5, class_id=0, frame=memoryview(b"RGB"))] * 2
        tracks = _helpers.tracked_from(folo.TrackResult(1, 1, 0, (folo.DetectionBox(0.0, 0.0, 10.0, 10.0, 0.5, 0),), {"sources": [1]}), given)
        for mine in (tracks, pickle.loads(pickle.dumps(tracks))):
            for among in (1, 2): self.assertEqual(_detections_of(mine, [folo.DetectionBox(0.0, 0.0, 10.0, 10.0, 0.5, 0)] * among), [None])

    def test_filtered_detections_leave_no_wrong_keypoints(self) -> None:
        pose = _with(poses(), boxes=tuple(folo.DetectionBox(*box[:4], 0.5, 1) for box in BOXES))
        tracks = _helpers.tracked_from(folo.TrackResult(1, 2, 0, pose.boxes[:2], {"sources": [2, 0]}), pose.boxes)
        kept = _with(pose, boxes=pose.boxes[:1], keypoints=pose.keypoints[:1])
        data = folo.Results(kept, NAMES, tracks=tracks).keypoints.data  # type: ignore[union-attr]
        self.assertEqual((data[0] == list(POINTS[0]), data[1]), (False, list(POINTS[0])))

    def test_equal_scores_keep_their_masks_and_keypoints(self) -> None:
        same = tuple(folo.DetectionBox(*box[:4], 0.5, 1, CLASSES[1]) for box in BOXES)
        for made in (segments(), poses()):
            result = _with(made, boxes=same)
            tracks = folo.TrackResult(1, 2, 0, tuple(folo.DetectionBox(0.0, 0.0, 1.0, 1.0, 0.5, 1, CLASSES[1], i, 1, 1) for i in (4, 5)), {"sources": [2, 0]})
            _helpers.tracked_from(tracks, result.boxes)
            drawn = folo.Results(result, NAMES, tracks=tracks)
            if isinstance(made, folo.SegmentResult): self.assertEqual(drawn.masks.data, (made.masks[2], made.masks[0]))  # type: ignore[union-attr]
            else: self.assertEqual(drawn.keypoints.data, [list(POINTS[2]), list(POINTS[0])])  # type: ignore[union-attr]

    def test_a_track_that_no_detection_explains(self) -> None:
        tracks = tracked((0, 1, 0.0), (1, 2, 0.0))
        tracks.tracks[1].__dict__["conf"] = 0.75
        masks, points, plain = (folo.Results(r, NAMES, tracks=tracks) for r in (segments(), poses(), poses((2, 2))))
        self.assertEqual((masks.masks.data[1].area, masks.masks.xy[1]), (0, ()))  # type: ignore[union-attr]
        self.assertEqual((points.keypoints.data[1], plain.keypoints.data[1]), ([(0.0, 0.0, 0.0)] * 2, []))  # type: ignore[union-attr]
        tmp = _helpers.make_temp_dir("task-made-up"); self.addCleanup(_helpers.remove_temp_dir, tmp)
        for result, ends in ((masks, ["1"]), (points, ["0 0 0 1", "0 0 0 0 0 0 2"]), (plain, ["1"])):
            lines = open(result.save_txt(tmp / "a.txt")).read().splitlines()
            self.assertEqual([line.endswith(end) for line, end in zip(lines, ends)], [True] * len(ends), lines)
            self.assertEqual(len(lines), len(ends))
        if _helpers.optional_import("numpy") is not None:
            for result, k in ((points, 3), (plain, 2)):
                array = result.keypoints.numpy()  # type: ignore[union-attr]
                self.assertEqual((array.shape, array[0, 0].tolist()), ((2, 2, k), list(POINTS[0][0][:k])))
                self.assertEqual(bool((array[1] != array[1]).all()), k == 2)

    def test_summary_has_outlines_and_keypoints(self) -> None:
        rows = folo.Results(segments(), NAMES).summary()
        self.assertEqual([row["polygons"] for row in rows], POLYGONS)
        self.assertEqual(folo.Results(segments(), NAMES).summary(normalize=True)[1]["polygons"][0][0], [9 / 16, 0.25])
        self.assertEqual(folo.Results(poses(), NAMES).summary()[0]["keypoints"], [[3.0, 2.0, 0.75], [11.0, 3.0, 0.25]])
        self.assertEqual(folo.Results(poses((2, 2)), NAMES).summary(normalize=True)[0]["keypoints"][0], [0.1875, 0.25])
        json.loads(folo.Results(segments(), NAMES).to_json())

    def test_labels_fit_the_task(self) -> None:
        tmp = _helpers.make_temp_dir("task-txt"); self.addCleanup(_helpers.remove_temp_dir, tmp)
        folo.Results(segments(), NAMES).save_txt(tmp / "seg.txt", save_conf=True)
        self.assertEqual((tmp / "seg.txt").read_text().splitlines(), [
            "0 0.750000 0.125000 0.750000 0.500000 0.125000 0.500000 0.125000 0.125000 0.875000",
            "1 0.562500 0.250000 0.562500 0.375000 0.000000 0.375000 0.000000 0.250000 0.500000",
        ])
        folo.Results(poses(), NAMES, tracks=tracked((1, 9, 0.0))).save_txt(tmp / "pose.txt")
        self.assertEqual((tmp / "pose.txt").read_text(), "1 0.281250 0.187500 0.562500 0.375000 0.062500 0.125000 2 0.500000 0.250000 2 9\n")
        folo.Results(poses((2, 2)), NAMES).save_txt(tmp / "pose2.txt")
        self.assertTrue((tmp / "pose2.txt").read_text().startswith("0 0.437500 0.312500 0.625000 0.375000 0.187500 0.250000 0.687500 0.375000\n"))
        folo.Results(poses(), NAMES).save_txt(tmp / "pose.txt")
        self.assertTrue((tmp / "pose.txt").read_text().splitlines()[0].endswith(" 0.187500 0.250000 2 0 0 0"))
        folo.Results(_with(poses(), keypoints=(((-1.0, 9.0, 1.0), (17.0, 4.0, 1.0)),) * 3), NAMES).save_txt(tmp / "pose.txt")
        self.assertTrue((tmp / "pose.txt").read_text().splitlines()[0].endswith(" 0.000000 1.000000 2 1.000000 0.500000 2"))

    def test_plot_draws_masks_and_skeletons(self) -> None:
        if (Image := _helpers.optional_import("PIL.Image")) is None: self.skipTest("Pillow not installed")
        gray = (100, 100, 100)
        image = Image.new("RGB", (40, 30), gray)
        # A 16 x 10 block at (8, 9) with a hole of 4 x 4 pixels.
        rows = [0xFFFF if not 3 <= y < 7 else 0xFC3F for y in range(10)]
        mask = folo.InstanceMask(8, 9, 16, 10, sum(bin(r).count("1") for r in rows), b"".join(r.to_bytes(2, "big") for r in rows))
        make = lambda **extra: dict(width=40, height=30, boxes=(folo.DetectionBox(8.0, 9.0, 24.0, 19.0, 0.9, 0, "cat"),), timing=folo.Timing(0, 0, 0, 0),
                                    device="cpu", precision="f32", effective=folo.EffectiveInference.from_dict({}), **extra)
        result = folo.Results(folo.SegmentResult(**make(masks=(mask,))), NAMES, orig_img=image)
        drawn = result.plot(boxes=False)
        red = (255, 56, 56)
        tint = drawn.getpixel((10, 11))
        self.assertEqual([drawn.getpixel(at) for at in ((8, 9), (23, 18), (13, 13), (7, 9), (24, 18), (15, 15))], [red, red, red, gray, gray, gray])
        self.assertTrue(gray[0] < tint[0] < red[0] and tint[1] < gray[1], tint)
        self.assertEqual(result.plot(boxes=False, masks=False).tobytes(), image.tobytes())
        self.assertNotEqual(result.plot().tobytes(), drawn.tobytes())
        self.assertEqual(image.getpixel((8, 9)), gray)

        # Of the 17 points of a person only the shoulders are there, and the limb between them. The others are not.
        points = [(2.0, 2.0, 0.4)] * 17
        points[5], points[6] = (10.0, 20.0, 0.5), (30.0, 20.0, 1.0)
        pose = folo.Results(folo.PoseResult(**make(keypoints=(tuple(points),), kpt_shape=(17, 3))), NAMES, orig_img=image)
        drawn = pose.plot(boxes=False)
        self.assertEqual((drawn.getpixel((2, 2)), drawn.getpixel((20, 10))), (gray, gray))
        self.assertEqual(len({drawn.getpixel((x, 20)) for x in (10, 20, 30)} | {gray}), 4)
        self.assertEqual(pose.plot(boxes=False, keypoints=False).tobytes(), image.tobytes())
        # Without visibility scores all points count, and a layout that nobody knows has no limbs.
        other = folo.Results(folo.PoseResult(**make(keypoints=(((10.0, 20.0, 1.0), (30.0, 20.0, 1.0)),), kpt_shape=(2, 2))), NAMES, orig_img=image).plot(boxes=False)
        self.assertTrue(other.getpixel((10, 20)) != gray != other.getpixel((30, 20)) and other.getpixel((20, 20)) == gray)


class TestFoloOnTaskModels(unittest.TestCase):
    """``Folo`` with scripted task models: which one it opens, and what it asks of it."""

    def model(self, task: str) -> folo.Folo:
        tmp = _helpers.make_temp_dir("task-model"); self.addCleanup(_helpers.remove_temp_dir, tmp)
        model = folo.Folo(_helpers.write_folo_header(tmp / "m.folo", task=task), device="cpu")
        self.addCleanup(model.close)
        return model

    def test_the_file_decides_which_model_is_opened(self) -> None:
        for task, name in (("detect", "Detector"), ("segment", "Segmenter"), ("pose", "PoseEstimator"), ("classify", "Classifier"),
                           ("obb", "ObbDetector"), ("semseg", "SemanticSegmenter"), ("depth", "DepthEstimator"), ("omni", "Detector")):
            with self.subTest(task), mock.patch("folo.model.inspect_task", return_value=task) as inspect, mock.patch.dict("folo.model._TASK_MODELS"), \
                    mock.patch(f"folo.model.{name}") as kind:
                if name != "Detector": folo.model._TASK_MODELS[task] = kind  # type: ignore[attr-defined]
                model = self.model(task)
                self.assertIs(model.detector, kind.return_value)
                self.assertIs(model.detector, kind.return_value)
                inspect.assert_called_once_with(model.weights, lib=None)
                kind.assert_called_once_with(model.weights, "cpu", "f32", imgsz=None, tensor_cores=False, lib=None)

    def scripted(self, kind: Any, task: str, result: folo.PredictionResult) -> Tuple[folo.Folo, mock.Mock]:
        """A model whose network is not loaded, and the mock that answers for its ``predict``."""
        network = object.__new__(kind)
        folo._ffi._NativeHandle.__init__(network, None, kind.__name__, lambda handle: None)  # type: ignore[arg-type,attr-defined]
        network._handle, network._info = ctypes.c_void_p(1), folo.DetectorInfo.from_dict({"task": task, "classes": list(CLASSES)})
        model = self.model(task)
        model._detector = network
        patch = mock.patch.object(kind, "predict", return_value=result)
        self.addCleanup(patch.stop)
        return model, patch.start()

    def test_options_and_batches(self) -> None:
        frame = (bytes(16 * 8 * 3), 16, 8)
        with mock.patch("folo.model._TASK_OPTIONS", dict(folo.model._TASK_OPTIONS)):  # type: ignore[attr-defined]
            model, predict = self.scripted(folo.Segmenter, "segment", segments())
            results = model([frame] * 3, batch=2, conf=0.5, mask_threshold=0.4, bgr=True)
            self.assertEqual([call.args for call in predict.call_args_list], [(frame,)] * 3)
            self.assertEqual(predict.call_args.kwargs, {"bgr": True, "conf": 0.5, "mask_threshold": 0.4, "polygons": True})
            self.assertEqual([(r.task, len(r.masks)) for r in results], [("segment", 3)] * 3)
            model(frame, polygons=False, preset=None, rect=True)
            self.assertEqual(predict.call_args.kwargs, {"bgr": False, "polygons": False, "rect": True})
            for options, name in (({"preset": "fast"}, "preset"), ({"fusion": "w2", "tta": True}, "fusion`, `tta"), ({"batch_size": 2}, "batch_size")):
                with self.subTest(name), self.assertRaisesRegex(FoloInvalidConfigError, f"`{name}` is not an option of `segment` models"): model(frame, **options)
            model, predict = self.scripted(folo.PoseEstimator, "pose", poses())
            self.assertEqual(model(frame).keypoints.xy[0][0], (3.0, 2.0))  # type: ignore[union-attr]
            self.assertEqual(predict.call_args.kwargs, {"bgr": False})
            with self.assertRaisesRegex(FoloInvalidConfigError, "`mask_threshold` is not an option of `pose` models"): model(frame, mask_threshold=0.5)

    def test_what_only_detectors_can_do(self) -> None:
        for task in ("segment", "pose"):
            model = self.model(task)
            for call, error in ((lambda: model("clip.mp4"), "videos are for detection models"), (lambda: model.track("rtsp://camera", stream=True), "videos"),
                                (model.profile, "profile"), (lambda: model.benchmark("d"), "benchmark")):
                with self.subTest(task, error=error), self.assertRaisesRegex(FoloInvalidConfigError, f"{error}.*`{task}` model"): call()


def _filled(outlines: Sequence[Sequence[Tuple[float, float]]], height: int) -> Set[Tuple[int, int]]:
    """The pixels inside a shape by the even-odd rule, row by row. Its outlines run along the edges of pixels."""
    crossings: List[List[float]] = [[] for _ in range(height)]
    for outline in outlines:
        for (x0, y0), (_, y1) in zip(outline, [*outline[1:], outline[0]]):
            for y in range(int(min(y0, y1)), int(max(y0, y1))): crossings[y].append(x0)
    return {(x, y) for y, row in enumerate(crossings) for start, end in zip(sorted(row)[::2], sorted(row)[1::2]) for x in range(int(start), int(end))}


def _pixels(mask: folo.InstanceMask) -> Set[Tuple[int, int]]:
    rows = [mask.bits[y * mask.stride_bytes : (y + 1) * mask.stride_bytes] for y in range(mask.height)]
    return {(mask.x + x, mask.y + y) for y, row in enumerate(rows) for x in range(mask.width) if row[x // 8] >> (7 - x % 8) & 1}


@_helpers.needs_library
class TestRealTaskModels(unittest.TestCase):
    """Models with random heads on the tiny detector of the end-to-end tests: their shapes are arbitrary, but not trivial."""

    WIDTH, HEIGHT = 96, 64
    OPTIONS = {"conf": 0.0005, "imgsz": 192}

    def setUp(self) -> None:
        if (models := _helpers.task_models()) is None: self.skipTest("no built folo program")
        self.models, self.detector = models, _helpers.synthetic_run().model  # type: ignore[union-attr]
        self.rgb = _helpers.synthetic_rgb_bytes(self.WIDTH, self.HEIGHT)
        self.frame = (self.rgb, self.WIDTH, self.HEIGHT)

    def sources(self) -> List[Tuple[str, Any, bool]]:
        """The same picture in every form."""
        tmp = _helpers.make_temp_dir("task-image"); self.addCleanup(_helpers.remove_temp_dir, tmp)
        return _helpers.same_picture(tmp, self.rgb, self.WIDTH, self.HEIGHT)

    def test_inspect_task(self) -> None:
        self.assertEqual({name: folo.inspect_task(path) for name, path in {**self.models, "detect": self.detector}.items()},
                         {"pose2": "pose", **{task: task for task in ("detect", "segment", "pose", "classify", "obb", "semseg", "depth")}})
        with self.assertRaises(FoloIoError): folo.inspect_task("missing.folo")
        with self.assertRaises(FoloInvalidWeightsError): folo.Segmenter(self.models["pose"], device="cpu")
        with self.assertRaises(FoloInvalidWeightsError): folo.PoseEstimator(self.detector, device="cpu")
        with self.assertRaises(FoloInvalidWeightsError): folo.Detector(self.models["segment"], device="cpu")

    def test_boxes_masks_and_outlines_agree(self) -> None:
        with folo.Segmenter(self.models["segment"], device="cpu") as model, folo.Detector(self.detector, device="cpu") as detector:
            self.assertEqual((model.info.task, model.info.num_protos, model.info.kpt_shape, model.classes), ("segment", 32, None, detector.classes))
            options: Any = {"polygons": True, "max_det": 20, **self.OPTIONS}
            result = model.predict(self.frame, **options)
            plain = detector.predict(self.frame, preset="fast", rect=False, head="o2m", **self.OPTIONS)
            self.assertGreater(len(result), 3)
            for box in result:  # Rounding differs between the two, and with it the order of boxes with equal scores.
                self.assertTrue(any(max(map(abs, map(float.__sub__, box.xyxy, other.xyxy))) < 0.01 for other in plain), box)
            assert result.polygons is not None
            shapes = set()
            for box, mask, outlines in zip(result.boxes, result.masks, result.polygons):
                pixels = _pixels(mask)
                self.assertEqual((len(pixels), _filled(outlines, self.HEIGHT)), (mask.area, pixels))
                self.assertTrue(all(box.x1 - 1 <= x <= box.x2 + 1 and box.y1 - 1 <= y <= box.y2 + 1 for x, y in pixels))
                shapes.add((mask.area, len(outlines)))
            self.assertGreater(len(shapes), 2, "masks that all look the same prove little")
            for name, source, bgr in self.sources():
                with self.subTest(name):
                    other = model(source, bgr=bgr, **options)
                    self.assertEqual((other.boxes, other.masks, other.polygons), (result.boxes, result.masks, result.polygons))
            trimmed = model.predict(self.frame, rect=True, **options)
            self.assertEqual((trimmed.effective.rect, result.effective.rect, len(trimmed.masks) > 3), (True, False, True))
            self.assertNotEqual(trimmed.masks, result.masks)
            looser = model.predict(self.frame, **{**options, "mask_threshold": 0.0, "polygons": False})
            self.assertEqual((looser.effective.mask_threshold, looser.polygons), (0.0, None))
            self.assertGreater(sum(m.area for m in looser.masks), sum(m.area for m in result.masks))
            nothing = [model.predict(self.frame, conf=1.0, polygons=polygons) for polygons in (False, True)]
            self.assertEqual([(len(n.masks), n.polygons) for n in nothing], [(0, None), (0, ())])
            for bad in ({"nms_kind": "soft_linear"}, {"mask_threshold": 2.0}, {"polygons": 1}, {"bgr": "yes"}):
                with self.subTest(bad), self.assertRaises(FoloInvalidConfigError): model.predict(self.frame, **bad)
            with self.assertRaises(FoloInvalidImageError): model.predict((b"12", 1, 1))
        with self.assertRaises(FoloInvalidHandleError): model.predict(self.frame)

    def test_keypoints_agree_with_the_report(self) -> None:
        for name, shape in (("pose", (13, 3)), ("pose2", (5, 2))):
            with folo.PoseEstimator(self.models[name], device="cpu") as model:
                self.assertEqual((model.info.task, model.info.kpt_shape, len(model.info.flip_idx or ())), ("pose", shape, shape[0]))
                result = model.predict(self.frame, **self.OPTIONS)
                self.assertGreater(len(result), 3)
                self.assertEqual((result.kpt_shape, {len(points) for points in result.keypoints}), (shape, {shape[0]}))
                self.assertGreater(len(set(result.keypoints)), 3)
                trimmed = model.predict(self.frame, rect=True, **self.OPTIONS)
                self.assertEqual((trimmed.effective.rect, result.effective.rect, len(trimmed.keypoints) > 3), (True, False, True))
                self.assertNotEqual(trimmed.keypoints, result.keypoints)
                for points, row in zip(result.keypoints, result.raw_json["boxes"]):
                    for point, wire in zip(points, row["keypoints"]):
                        for a, b in zip(point, wire): self.assertAlmostEqual(a, b, places=4)
                self.assertEqual({conf for points in result.keypoints for *_, conf in points} == {1.0}, shape[1] == 2)
                for form, source, bgr in self.sources() if name == "pose" else ():
                    with self.subTest(form): self.assertEqual(model(source, bgr=bgr, **self.OPTIONS).keypoints, result.keypoints)

    def test_folo_runs_and_tracks_both(self) -> None:
        low = {"high_thresh": 0.0002, "low_thresh": 0.0001, "new_track_thresh": 0.0002}
        for name in ("segment", "pose"):
            with folo.Folo(self.models[name], device="cpu", imgsz=192) as model:
                result: Any = model(self.frame, conf=0.0005)
                self.assertEqual((model.task, result.task, model.names[0]), (name, name, model.info.classes[0]))
                part = lambda r: r.masks if name == "segment" else r.keypoints
                self.assertEqual(len(part(result)), len(result.boxes))
                streamed = list(model([self.frame] * 2, conf=0.0005, batch=2, stream=True))
                self.assertEqual([part(r) == part(result) for r in streamed], [True] * 2)
                for kind, options in (("bytetrack", {}), ("botsort", {"fuse_score": False}), ("ocsort", {})):
                    with self.subTest(name, tracker=kind):
                        frames: Any = model.track([self.frame] * 2, conf=0.0005, tracker={"kind": kind, **low, **options})
                        self.assertGreater(len(frames[1].boxes), 3)
                        self.assertEqual(frames[1].boxes.id, frames[0].boxes.id)
                        # The picture stands still, so every track is still where its detection is.
                        sure = 0
                        for i, box in enumerate(frames[1].boxes):
                            alike = [j for j, d in enumerate(result.prediction.boxes) if (d.class_id, d.conf) == (box.class_id, box.conf)]
                            mine = part(frames[1]).data[i]
                            if len(alike) == 1:
                                sure += 1
                                self.assertEqual(mine, part(result).data[alike[0]])
                                for a, b in zip(result.prediction.boxes[alike[0]].xyxy, box.xyxy): self.assertAlmostEqual(a, b, delta=0.5)
                            else:  # This model has seen so little that some of its scores are equal.
                                self.assertEqual(mine, part(result).data[frames[1].tracks.sources[i]])
                                self.assertIn(frames[1].tracks.sources[i], alike)
                        self.assertGreater(sure, 3)
                if _helpers.optional_import("PIL.Image") is not None:
                    self.assertNotEqual(result.plot(boxes=False).tobytes(), self.rgb)


if __name__ == "__main__":
    unittest.main()
