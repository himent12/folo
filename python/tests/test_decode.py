"""Native results to SDK objects: struct layouts, JSON read on demand, the options cache and tracker input."""

from __future__ import annotations

import copy, ctypes, dataclasses, json, math, pickle, threading, types, unittest
from unittest import mock

import _helpers  # noqa: F401 - ensures python/ is on sys.path
import folo
from folo import _decode
from folo._ffi import CFoloDetection, CFoloPrediction, CFoloTiming, CFoloTrackedDetection
from folo.detector import _build_predict_options, _cached_predict_options, _encode_predict_options
from folo.errors import FoloInvalidConfigError
from folo.tracker import _coerce_detection, _pack_detection

CLASSES = ("cat", 'q"],"timing":{"x', "dög")
EFFECTIVE = {"preset": "balanced", "task": "predict", "checkpoint_profile": "coco_o2m", "imgsz": 640, "conf": 0.25, "nms_sigma": 0.5}
META = {"device": "gpu:0", "precision": "f32", "effective": EFFECTIVE, "iou_rank_blend": 0.5}
BOXES = [(1.5, 2.0, 30.25, 40.0, 0.875, 1), (3.0, 4.0, 5.0, 6.0, 0.5, 7), (0.0, 0.0, 1.0, 1.0, 0.25, 2), (0.0, 1.0, 1.0, 2.0, 0.25, 9)]


def _report(boxes=BOXES, **changes: object) -> dict[str, object]:
    names = {7: 'extra "}', 9: "ninth"}
    wire = [dict(zip(("x1", "y1", "x2", "y2", "score", "class"), b), name=names.get(b[5]) or CLASSES[b[5]]) for b in boxes]
    timing = {"preprocess_ms": 1.0, "inference_ms": 2.0, "postprocess_ms": 0.5, "total_ms": 3.5}
    return {"image": "a],\"timing\":{.png", "boxes": wire, "timing": timing, **META, **changes}


def _decode_native(text, boxes=BOXES) -> folo.PredictionResult:
    dets = (CFoloDetection * max(1, len(boxes)))(*(CFoloDetection(*b) for b in boxes))
    native = CFoloPrediction(64, 48, dets, len(boxes), CFoloTiming(1.0, 2.0, 0.5, 3.5), text)
    return _decode.decode_prediction(_decode.PREDICTION.unpack_from(native), CLASSES)


def _dumps(report: object) -> bytes: return json.dumps(report, separators=(",", ":"), ensure_ascii=False).encode()


class TestPredictionDecoding(unittest.TestCase):
    def test_struct_formats_match_the_ctypes_layouts(self) -> None:
        self.assertEqual(ctypes.sizeof(CFoloPrediction), 64 if ctypes.sizeof(ctypes.c_void_p) == 8 else ctypes.sizeof(CFoloPrediction))
        self.assertEqual((_decode.DETECTION.size, _decode.TRACK.size), (ctypes.sizeof(CFoloDetection), ctypes.sizeof(CFoloTrackedDetection)))
        det = CFoloDetection(1.0, 2.0, 3.0, 4.0, 0.5, 2**32 - 1)
        self.assertEqual(_decode.DETECTION.unpack(bytes(det)), (1.0, 2.0, 3.0, 4.0, 0.5, 2**32 - 1))
        fields = dict(track_id=2**40, age=3, hits=4, class_id=5, score=0.5, x1=1.0, y1=2.0, x2=3.0, y2=4.0)
        self.assertEqual(_decode.TRACK.unpack(bytes(CFoloTrackedDetection(**fields))), tuple(fields.values()))
        text, dets = b"{}", (CFoloDetection * 1)(det)
        native = CFoloPrediction(7, 8, dets, 1, CFoloTiming(1.0, 2.0, 3.0, 4.0), text)
        got = _decode.PREDICTION.unpack_from(native)
        self.assertEqual((got[:2], got[2], got[3:8]), ((7, 8), ctypes.addressof(dets), (1, 1.0, 2.0, 3.0, 4.0)))
        self.assertEqual(ctypes.string_at(got[8]), text)

    def test_result_matches_the_report_with_and_without_the_short_parse(self) -> None:
        report = _report()
        # Orders in which the metadata cannot be split off: `timing` last, and `device` ahead of the boxes.
        timing_last, device_first = dict(sorted(report.items())), {"device": report["device"], **report}
        spaced = json.dumps(report).encode()
        for text in (_dumps(report), _dumps(timing_last), _dumps(device_first), spaced):
            res = _decode_native(text)
            self.assertEqual((res.width, res.height, res.device, res.precision, res.iou_rank_blend), (64, 48, "gpu:0", "f32", 0.5))
            self.assertEqual(res.effective, folo.EffectiveInference.from_dict(EFFECTIVE))
            self.assertEqual(res.timing, folo.Timing(1.0, 2.0, 0.5, 3.5))
            self.assertEqual(res.boxes, tuple(folo.DetectionBox(*b[:5], b[5], w["name"]) for b, w in zip(BOXES, report["boxes"])))
            self.assertEqual(res.raw_json, report)
            self.assertEqual(res.class_names, CLASSES)
        self.assertEqual(vars(res.boxes[0]), vars(folo.DetectionBox(*BOXES[0], CLASSES[1])))
        # Frames of one loop share their metadata, and a changed setting is never served from it.
        self.assertIs(_decode_native(_dumps(report)).effective, _decode_native(_dumps(_report([])), []).effective)
        self.assertIsNone(_decode_native(_dumps(_report(iou_rank_blend=None))).iou_rank_blend)
        self.assertEqual(_decode_native(_dumps(_report(device="cpu"))).device, "cpu")
        for text in (None, b"{}"):
            bare = _decode_native(text, BOXES[:2])
            self.assertEqual((bare.device, [b.class_name for b in bare], bare.raw_json), ("", [CLASSES[1], ""], {}))
        with self.assertRaises(ValueError): _decode_native(b'{"boxes":')

    def test_raw_json_is_parsed_once_and_behaves_like_a_field(self) -> None:
        text, report = _dumps(_report()), _report()
        fresh = lambda: _decode_native(text)
        res = fresh()
        self.assertNotIn("raw_json", vars(res))
        self.assertIs(res.raw_json, res.raw_json)
        self.assertNotIn("_raw_json", vars(res))
        self.assertEqual(fresh(), fresh())
        self.assertNotEqual(fresh(), _decode_native(_dumps(_report(image="b.png"))))
        built = folo.PredictionResult(**{f.name: getattr(res, f.name) for f in dataclasses.fields(res)})
        self.assertEqual((built, built.raw_json, repr(built)), (fresh(), report, repr(fresh())))
        for clone in (copy.copy, copy.deepcopy, lambda r: pickle.loads(pickle.dumps(r)), dataclasses.replace):
            self.assertEqual((clone(fresh()), clone(fresh()).raw_json), (res, report))
        self.assertEqual(dataclasses.asdict(fresh())["raw_json"], report)
        self.assertEqual(dataclasses.replace(fresh(), width=5).width, 5)
        with self.assertRaises(dataclasses.FrozenInstanceError): fresh().raw_json = {}  # type: ignore[misc]
        with self.assertRaisesRegex(AttributeError, "'PredictionResult' object has no attribute 'nope'"): fresh().nope
        with self.assertRaises(AttributeError): object.__new__(folo.PredictionResult).raw_json

        # Threads that all find it unparsed still get one dict: each parses only when the others are parsing too.
        shared, parsing, seen, loads = fresh(), threading.Barrier(4), [], json.loads
        def together(raw: bytes) -> object: parsing.wait(10); return loads(raw)
        with mock.patch("folo.types.json", types.SimpleNamespace(loads=together)):
            threads = [threading.Thread(target=lambda: seen.append(shared.raw_json)) for _ in range(4)]
            for thread in threads: thread.start()
            for thread in threads: thread.join()
        self.assertEqual((len(seen), {id(value) for value in seen}), (4, {id(shared.raw_json)}))

    def test_tracks_match_the_report(self) -> None:
        rows = [(2**33, 9, 8, 1, 0.5, 1.0, 2.0, 3.0, 4.0), (2, 1, 1, 4, 0.25, 0.0, 0.0, 1.0, 1.0), (3, 1, 1, 1, 0.25, 0.0, 0.0, 1.0, 1.0)]
        native, asked = (CFoloTrackedDetection * 3)(*(CFoloTrackedDetection(*r) for r in rows)), []
        def name_of(class_id: int) -> str: asked.append(class_id); return f"c{class_id}"
        counts, tracks = {"frame_id": 5, "active_count": 2, "lost_count": 4}, [{"track_id": 1}]
        for report, want in (({**counts, "tracks": tracks}, (2, 4)), ({"tracks": tracks, **counts}, (2, 4)), ({"lost_count": 4, "tracks": tracks, "active_count": 2}, (2, 4)), ({"tracks": tracks}, (3, 0)), ({}, (3, 0))):
            res = _decode.decode_tracks(ctypes.addressof(native), 3, 5, _dumps(report), name_of)
            self.assertEqual((res.frame_id, (res.active_count, res.lost_count), res.raw_json), (5, want, report))
            self.assertEqual(res.tracks, tuple(
                folo.DetectionBox(*r[5:], r[4], r[3], f"c{r[3]}", track_id=r[0], age=r[1], hits=r[2]) for r in rows))
        self.assertEqual(asked, [1, 4] * 5)
        self.assertEqual(_decode.decode_tracks(0, 0, 1, b"{}", name_of).tracks, ())

        def result(report: object) -> folo.TrackResult: return _decode.decode_tracks(ctypes.addressof(native), 3, 5, _dumps(report), name_of)
        whole = {**counts, "tracks": tracks, "sources": [7, 0, 2]}
        nested = {"count": 2, "a": [], "sources": [0, 1, 2]}
        for report in (whole, {**whole, "later": nested}, {**whole, "later": [nested]}, {"sources": [7, 0, 2], "tracks": tracks, **counts}, {**counts, "tracks": [nested], "sources": [7, 0, 2]}):
            read, first = result(report), result(report)
            # As the library writes it, the tracks before them are not parsed.
            with mock.patch("folo.types.json.loads", side_effect=AssertionError("parsed the tracks") if list(report)[-1] == "sources" else json.loads):
                self.assertEqual((read.sources, read.sources, (read.active_count, read.lost_count)), ((7, 0, 2), (7, 0, 2), (2, 4)))
            self.assertEqual((read.raw_json, first.raw_json, first.sources), (report, report, (7, 0, 2)))
            for clone in (copy.copy, copy.deepcopy, lambda r: pickle.loads(pickle.dumps(r)), dataclasses.replace):
                self.assertEqual((clone(result(report)), clone(result(report)).sources), (read, (7, 0, 2)))
        # An older library does not write them. What does not fit is as good as nothing.
        for wrong in ({}, {"sources": None}, {"sources": [0, 1]}, {"sources": [0, 1, 2, 3]}, {"sources": [0, 1, 1]}, {"sources": [0, 1, -1]},
                      {"sources": [0, 1, True]}, {"sources": [0, 1, 2.0]}, {"sources": [0, 1, "2"]}, {"sources": [0, 1, None]}, {"sources": {"0": 1}}, {"sources": 3},
                      {"sources": nested}, {"sources": [nested]}, {"sources": None, "later": nested}, {"later": nested}, {"sources": [[0], [1], [2]]}):
            self.assertIsNone(result({**counts, "tracks": tracks, **wrong}).sources)
        self.assertEqual((_decode.decode_tracks(0, 0, 1, _dumps({**counts, "tracks": [], "sources": []}), name_of).sources, folo.TrackResult(1, 0, 0, ()).sources), ((), None))
        self.assertEqual([_decode.decode_tracks(0, 0, 1, b"{}", name_of, *names).class_names for names in ((), (CLASSES,))], [(), CLASSES])


class TestNativeInput(unittest.TestCase):
    def _options(self, **changes: object) -> dict[str, object]:
        names = ("preset", "conf", "iou", "imgsz", "max_det", "rect", "head", "fusion", "fusion_iou", "score", "nms_kind", "nms_sigma",
                 "iou_alpha", "iou_rank_blend", "refine_edges", "multi_label", "per_class_conf")
        return {**dict.fromkeys(names), "conf_inclusive": False, "detailed_timing": False, **changes}

    def test_cached_options_encode_like_uncached_ones(self) -> None:
        _cached_predict_options.cache_clear()
        cases = [{}, {"preset": "fast", "conf": 1}, {"preset": "fast", "conf": 1.0}, {"preset": "fast", "conf": True}, {"rect": False}, {"rect": 0},
                 {"nms_kind": "hard"}, {"nms_kind": {"soft_gaussian": {"sigma": 0.5}}}, {"per_class_conf": {0: 0.5}}, {"detailed_timing": True}]
        for _ in range(2):
            for case in cases:
                opts = self._options(**case)
                self.assertEqual(_build_predict_options(**opts), _encode_predict_options(**opts), case)
        self.assertEqual((_cached_predict_options.cache_info().hits, _cached_predict_options.cache_info().misses), (8, 8))
        # A caller may change a mapping between frames, and errors are raised every time.
        thresholds = {0: 0.5}
        first = _build_predict_options(**self._options(per_class_conf=thresholds))
        thresholds[0] = 0.75
        self.assertNotEqual(_build_predict_options(**self._options(per_class_conf=thresholds)), first)
        for bad in ({"conf": math.nan}, {"preset": ["fast", object()]}, {"conf_inclusive": 1}):
            for _ in range(2):
                with self.assertRaises(FoloInvalidConfigError): _build_predict_options(**self._options(**bad))

    def test_packed_detections_equal_converted_ones(self) -> None:
        class Sub(folo.DetectionBox): pass
        box = folo.DetectionBox
        for item in (box(1.5, 2, 3.0, 4.0, 0.9, 3, "cat"), box(1.0, 2.0, 3.0, 4.0, 0.9, 0), box(1e300, -1e300, math.inf, 1.0, 0.1, 2**32 - 1, "far"),
                     box("1", "2.5", 3.0, 4.0, 0.9, 1), Sub(1.0, 2.0, 3.0, 4.0, 0.5, 6, "sub"), (1.0, 2.0, 3.0, 4.0, 0.5, 7),  # type: ignore[arg-type]
                     {"x1": 1.0, "y1": 2.0, "x2": 3.0, "y2": 4.0, "conf": 0.5, "class_id": 0, "class_name": "map"}):
            fast, slow = {}, {}
            self.assertEqual(_pack_detection(item, fast), bytes(_coerce_detection(item, slow)))
            self.assertEqual(fast, slow)
        self.assertTrue(math.isnan(_decode.DETECTION.unpack(_pack_detection(box(math.nan, 0.0, 1.0, 1.0, 0.5, 0), {}))[0]))
        for bad in (box(0.0, 0.0, 1.0, 1.0, 0.5, True), box(0.0, 0.0, 1.0, 1.0, 0.5, -1), box(0.0, 0.0, 1.0, 1.0, 0.5, 2**32),
                    box(0.0, 0.0, 1.0, 1.0, 0.5, 1.5), box(None, 0.0, 1.0, 1.0, 0.5, 1), box(0.0, 0.0, 1.0, 1.0, "bad", 1)):  # type: ignore[arg-type]
            names: dict[int, str] = {}
            with self.assertRaises(FoloInvalidConfigError): _pack_detection(bad, names)
            self.assertEqual(names, {})


if __name__ == "__main__":
    unittest.main()
