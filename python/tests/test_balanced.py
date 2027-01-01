"""`preset="balanced"` for exported models: when it runs, what it says, and that the library chooses the boxes."""

from __future__ import annotations

import ctypes, json, re, sys, unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List
from unittest import mock

import _helpers
import folo
from folo import _dataset, _ffi  # Here, because a module that is first imported while `sys.modules` is patched is gone afterwards.
from folo._dataset import Labeled, Split
from folo._ffi import DEFAULT_PRESET, get_lib
import test_runtimes
from test_runtimes import METADATA, fake_onnxruntime

np: Any = _helpers.optional_import("numpy")


def has_library(function: str = "folo_abi_version") -> bool:
    try: return getattr(get_lib(), function) is not None
    except folo.FoloError: return False


def metadata(**values: str) -> Dict[str, str]:
    """What an ONNX file says about a model with 16 bins. ``coco_fit="true"`` is its key ``folo.coco_fit``."""
    return {**METADATA, "folo.onnx.reg_max": "16", **{f"folo.{key}": value for key, value in values.items()}}


def coco() -> Dict[str, str]:
    from folo._balanced import COCO_CLASSES

    return metadata(coco_fit="true", classes=json.dumps(COCO_CLASSES))


class TestTheDefault(unittest.TestCase):
    def test_it_is_balanced_but_not_the_text_of_a_caller(self) -> None:
        self.assertEqual((DEFAULT_PRESET, json.dumps(DEFAULT_PRESET), repr(DEFAULT_PRESET)), ("balanced", '"balanced"', "'balanced'"))
        self.assertIsNot(DEFAULT_PRESET, "balanced")
        from folo.detector import _build_predict_options
        names = ("conf iou imgsz max_det rect head fusion fusion_iou score nms_kind nms_sigma iou_alpha iou_rank_blend refine_edges "
                 "multi_label per_class_conf").split()
        options = {**dict.fromkeys(names), "conf_inclusive": False, "detailed_timing": False}
        self.assertEqual(*(_build_predict_options(preset=preset, **options) for preset in (DEFAULT_PRESET, "balanced")))


    def test_the_tracker_asks_for_each_of_them(self) -> None:
        # An exported model scores boxes again only for a caller who asks, and then the detector needs a lower threshold.
        tmp = _helpers.make_temp_dir("floors")
        self.addCleanup(_helpers.remove_temp_dir, tmp)
        detector: Any = mock.Mock()
        detector.predict.side_effect = lambda source, *, preset, **_: SimpleNamespace(
            effective=SimpleNamespace(score="none" if preset is DEFAULT_PRESET else "dfl-loop", head="o2m"))
        item: Any = SimpleNamespace(source=None, path=None)
        for first, second, want in ((DEFAULT_PRESET, "balanced", [0.1, 0.0242, 0.1]), ("balanced", DEFAULT_PRESET, [0.0242, 0.1, 0.0242])):
            detector.predict.reset_mock()
            with self.subTest(want), folo.Folo(_helpers.write_folo_header(tmp / "m.folo"), device="cpu") as model:
                model._detector = detector  # Only the answers of the model's own detector are remembered.
                floors = [model._track_floor(detector, item, False, {"preset": preset}, 0.1) for preset in (first, second, first)]
                model._detector = None
                self.assertEqual([round(floor, 4) for floor in floors], want)
                self.assertEqual(detector.predict.call_count, 2)  # The third one was remembered.


@unittest.skipIf(np is None, "NumPy is not installed")
class TestBalanced(unittest.TestCase):
    ROWS = test_runtimes.TestExportedDetector.ROWS
    IMAGE = np.zeros((64, 64, 3), np.uint8) if np is not None else None

    def setUp(self) -> None:
        self.tmp = _helpers.make_temp_dir("balanced")
        self.addCleanup(_helpers.remove_temp_dir, self.tmp)
        self.path = self.tmp / "m.onnx"
        self.path.touch()

    def patch(self, patch: Any) -> Any:
        self.addCleanup(patch.stop)
        return patch.start()

    def open(self, about: Dict[str, str], rows: Any = ROWS, **options: Any) -> Any:
        from folo.runtimes import ExportedDetector

        self.patch(mock.patch.dict(sys.modules, {"onnxruntime": fake_onnxruntime(rows, metadata=about)}))
        return ExportedDetector(self.path, **options)

    def without_library(self, error: Any = folo.FoloLibraryNotFoundError) -> Any:
        from folo import runtimes

        return self.patch(mock.patch.object(runtimes, "get_lib", side_effect=error("the library is older than this SDK")))

    def test_it_runs_only_when_the_caller_asks(self) -> None:
        load = self.without_library()
        detector = self.open(metadata())
        fast = detector.predict(self.IMAGE, preset="fast")
        self.assertEqual(fast.effective.notes, ())
        for options in ({}, {"preset": None}, {"preset": DEFAULT_PRESET}):
            result = detector.predict(self.IMAGE, **options)
            self.assertEqual((result.boxes, result.effective.fusion, result.effective.score, result.effective.iou), (fast.boxes, "none", "none", 0.7))
        self.assertIn('pass preset="balanced"', detector.predict(self.IMAGE).effective.notes[0])
        with folo.Folo(self.path) as model:  # Its own default is passed on as such.
            self.assertIn('pass preset="balanced"', model(self.IMAGE).prediction.effective.notes[0])
        load.assert_not_called()

    def test_without_the_library_it_says_that_fast_ran(self) -> None:
        for error in (folo.FoloLibraryNotFoundError, folo.FoloAbiMismatchError):
            self.without_library(error)
            detector = self.open(metadata())
            result = detector.predict(self.IMAGE, preset="balanced")
            self.assertEqual((result.effective.preset, result.effective.fusion, len(result.boxes)), ("fast", "none", 2))
            self.assertRegex(result.effective.notes[0], "ran as fast, .*older than this SDK")
            self.assertEqual(self.record(detector), ("fast", "none", "none", 0.7))

    @unittest.skipUnless(has_library(), "the native library is not built")
    def test_a_library_from_before_it_still_tracks(self) -> None:
        load = ctypes.CDLL

        class Older:
            """The built library without the one function, for the real binding."""

            def __init__(self, path: str) -> None:
                self._library = load(path)
                self._handle = self._library._handle

            def __getattr__(self, name: str) -> Any:
                if name == "folo_postprocess":
                    raise AttributeError(name)
                return getattr(self._library, name)

        with mock.patch.object(ctypes, "CDLL", Older):
            lib = _ffi.FoloLib(get_lib().path)
        self.patch(mock.patch.dict(_ffi._LIB_CACHE, {lib.path: lib}))
        self.assertIs(get_lib(), lib)
        self.patch(mock.patch.dict(sys.modules, {"onnxruntime": fake_onnxruntime(self.ROWS, metadata=metadata())}))
        with folo.Folo(self.path) as model:
            for preset in ("fast", "balanced"):
                result = model.track(self.IMAGE, preset=preset)
                self.assertEqual(sorted(result.boxes.id), [1, 2])
                self.assertEqual((result.prediction.effective.preset, result.prediction.effective.fusion), ("fast", "none"))
        self.assertRegex(result.prediction.effective.notes[0], "ran as fast, .* is older than this SDK")

    def record(self, detector: Any, **options: Any) -> Any:
        """What the record of ``val`` says about the settings, for a dataset of one image."""
        _helpers.write_rgb_png(self.tmp / "0.png", self.IMAGE.tobytes(), 64, 64)
        split = Split(detector.classes, [Labeled(str(self.tmp / "0.png"), [(8, 8, 40, 40)], [0])])
        with mock.patch.object(_dataset, "load_split", return_value=split):
            self.last = detector.validate("data", preset="balanced", **options)
        return tuple(self.last[name] for name in ("preset", "fusion", "score", "iou"))

    def test_models_that_it_cannot_run_for_say_why(self) -> None:
        load = self.without_library()
        final = ((8, 8, 40, 40, 0.9, 0),)
        for about, rows, why in (
            (METADATA, self.ROWS, "export it again"), (metadata(**{"onnx.reg_max": "1"}), self.ROWS, "reg_max below 2"), (metadata(**{"onnx.head": "o2o"}), final, None),
        ):
            detector = self.open(about, rows)
            for options in ({}, {"preset": "balanced"}):
                effective = detector.predict(self.IMAGE, **options).effective
                self.assertEqual((effective.preset, effective.fusion, len(effective.notes)), ("fast", "none", why is not None))
                if why is not None: self.assertIn(why, effective.notes[0])
        load.assert_not_called()

    def test_info_says_what_the_file_says(self) -> None:
        cat = json.dumps(["cat", "dog"])
        rows = [[*row[:4], *np.zeros(80)] for row in self.ROWS]
        for changes, want in (
            ({}, (True, False, "coco_o2m")), ({"coco_fit": "false"}, (False, False, "custom_o2m")), ({"classes": cat}, (True, False, "custom_o2m")),
            ({"onnx.reg_max": "8"}, (True, False, "custom_o2m")),
            ({"onnx.reg_max": "1"}, (True, False, "non_standard")), ({"config": '{"iou_head": true}'}, (True, True, "iou_head")),
            ({"config": '{"iou_head": null}'}, (True, False, "coco_o2m")), ({"onnx.iou_head": "true"}, (True, True, "iou_head")),
        ):
            about = {**coco(), **{f"folo.{key}": value for key, value in changes.items()}}
            with self.subTest(changes):
                detector = self.open(about, self.ROWS if "classes" in changes else rows)
                info = detector.info
                self.assertEqual((info.coco_fit, info.has_iou_head, info.checkpoint_profile), want)
                self.assertEqual(detector.predict(self.IMAGE).effective.checkpoint_profile, want[2])
        # Translated names do not change what the model was trained on, and a file that says nothing stays "exported".
        self.assertEqual(self.open(coco(), rows, names=[f"Klasse {i}" for i in range(80)]).info.checkpoint_profile, "coco_o2m")
        self.assertEqual((info := self.open(METADATA).info).checkpoint_profile, "exported")
        self.assertFalse(info.coco_fit)

    def test_the_classes_are_those_of_the_library(self) -> None:
        from folo._balanced import COCO_CLASSES

        source = Path(__file__).resolve().parents[2] / "crates/folo-vision/src/preset/coco.rs"
        if not source.is_file(): self.skipTest("not in the repository")
        listed = re.search(r"COCO_CLASSES: \[&str; 80\] = \[(.*?)\];", source.read_text(encoding="utf-8"), re.S)
        assert listed is not None
        self.assertEqual(COCO_CLASSES, tuple(re.findall('"(.+?)"', listed[1])))

    def test_cards_say_it_too(self) -> None:
        from folo.runtimes import _file_card, _openvino_fit

        path = self.tmp / "metadata.json"
        card = {"names": {"0": "cat"}, "shape": [1, 3, 64, 64], "outputs": [{"name": "detections", "tensor": "detections"}], "end_to_end": False}
        said = {"reg_max": 16, "iou_head": False, "coco_fit": True}
        for more, want in (({}, (None, False, False)), (said, (16, True, False))):
            path.write_text(json.dumps({**card, **more}))
            self.assertEqual(_file_card(path).fit, want)
        for name, value in (("reg_max", -1), ("reg_max", "16"), ("coco_fit", "true"), ("iou_head", 1)):
            path.write_text(json.dumps({**card, **said, name: value}))
            with self.subTest(name, value=value), self.assertRaisesRegex(folo.FoloInvalidWeightsError, "is not the model card"): _file_card(path)
        # Folders of earlier exports have it in the network itself.
        stored = {"folo.onnx.reg_max": "16", "folo.coco_fit": "true", "folo.config": '{"reg_max": 16}'}
        for known, want in ((stored, (16, True, False)), ({}, (None, False, False))):
            graph = SimpleNamespace(has_rt_info=lambda at: at[0] == "framework" and at[1] in known, get_rt_info=lambda at: SimpleNamespace(value=known[at[1]]))
            self.assertEqual(_openvino_fit(graph), want)

    def test_numbers_of_numpy_reach_the_library(self) -> None:
        from folo import runtimes

        given: List[Dict[str, Any]] = []
        self.patch(mock.patch.object(runtimes, "get_lib"))
        self.patch(mock.patch.object(runtimes, "Balanced", side_effect=lambda *args, **options: given.append(json.loads(json.dumps(options)))))
        detector = self.open(metadata())
        detector.predict(self.IMAGE, preset="balanced", conf=np.float32(0.5), iou=np.float32(0.75), per_class_conf={"1": np.float32(0.25)})
        self.record(detector, conf=np.float32(0.125), iou=np.float64(0.5))
        detector.predict(self.IMAGE, preset="balanced")
        self.assertEqual([(options["conf"], options["iou"], options.get("per_class_conf")) for options in given], [(0.5, 0.75, {"1": 0.25}), (0.125, 0.5, None), (None, None, None)])

    @unittest.skipUnless(np is not None and has_library("folo_postprocess"), "the native library is not built")
    def test_the_library_finds_what_only_its_neighbours_lift(self) -> None:
        # Eight places see the same object, none of them with a score over 0.25.
        row: List[float] = [8, 8, 40, 40, *np.zeros(80)]
        row[4 + 2] = 0.2
        marked = self.open(coco(), [row] * 8)
        self.assertEqual(len(marked.predict(self.IMAGE).boxes), 0)
        result = marked.predict(np.zeros((128, 128, 3), np.uint8), preset="balanced")
        box, = result.boxes
        self.assertEqual((box.class_name, [round(x, 3) for x in box.xyxy]), ("car", [16, 16, 80, 80]))
        self.assertTrue(0.3 < box.conf < 0.4, box.conf)
        effective = result.effective
        self.assertEqual((effective.preset, effective.checkpoint_profile, effective.fusion, effective.score), ("balanced", "coco_o2m", "sebf", "dfl-loop"))
        self.assertEqual((round(effective.iou, 4), effective.conf, effective.imgsz, effective.rect), (0.78, 0.25, 64, False))
        self.assertIn("without the box distribution", effective.notes[0])
        for options, count in (({"per_class_conf": {"2": 0.5}}, 0), ({"score": "none"}, 0), ({"conf": 0.1, "score": "none", "fusion": "none"}, 1), ({"conf": 0.5}, 0)):
            self.assertEqual(len(marked.predict(self.IMAGE, preset="balanced", **options).boxes), count, options)
        preset, fusion, score, iou = self.record(marked)
        self.assertEqual((preset, fusion, score, round(iou, 4)), ("balanced", "sebf", "dfl-loop", 0.78))
        self.assertIn("without the box distribution", self.last["notes"][0])

    @unittest.skipUnless(np is not None and has_library("folo_postprocess"), "the native library is not built")
    def test_the_library_and_the_sdk_agree_on_the_kind_of_model(self) -> None:
        rows = [[*row, *np.zeros(78)] for row in self.ROWS]
        for changes in ({}, {"coco_fit": "false"}, {"onnx.reg_max": "8"}, {"config": '{"iou_head": true}'}, {"classes": json.dumps([f"c{i}" for i in range(80)])}):
            with self.subTest(changes):
                detector = self.open({**coco(), **{f"folo.{key}": value for key, value in changes.items()}}, rows)
                result = detector.predict(self.IMAGE, preset="balanced")
                self.assertEqual(result.effective.checkpoint_profile, detector.info.checkpoint_profile)
                self.assertEqual(result.effective.score, "none" if changes else "dfl-loop")
                if changes: self.assertEqual([(b.class_id, round(b.conf, 3)) for b in result.boxes], [(0, 0.9), (1, 0.7)])


if __name__ == "__main__":
    unittest.main()
