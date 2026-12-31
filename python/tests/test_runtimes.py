"""Exported models behind `folo.Folo`: the same boxes and accuracy as the weights, clear errors, and the benchmark table."""

from __future__ import annotations

import json, os, struct, sys, unittest, warnings
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any, Dict, List, Sequence, Tuple
from unittest import mock

import _helpers
import folo
from folo import _converters
from folo._weights import exported_format

np: Any = _helpers.optional_import("numpy")
pillow = _helpers.optional_import("PIL.Image")
HAS_LIB = _helpers.optional_import("folo") is not None and _helpers.find_folo_cli() is not None
METADATA = {
    "folo.classes": '["cat", "dog"]', "folo.arch": "folo-n", "folo.onnx.imgsz": "[64, 64]", "folo.onnx.strides": "[8, 16, 32]",
    "folo.onnx.head": "o2m", "folo.onnx.outputs": "decoded",
}


def installed(name: str) -> bool:
    return _converters._has_module(name)


def fake_onnxruntime(rows: Any, *, shape: Sequence[Any] = (1, 3, 64, 64), metadata: Dict[str, str] = METADATA, name: str = "detections") -> Any:
    """A module like onnxruntime whose graph gives ``rows`` for every image. ``seen`` has the batches it got."""
    seen: List[Any] = []

    class Session:
        def __init__(self, path: str, options: Any, providers: Any) -> None: pass
        def get_providers(self) -> List[str]: return ["CPUExecutionProvider"]
        def get_modelmeta(self) -> Any: return SimpleNamespace(custom_metadata_map=metadata)
        def get_inputs(self) -> Any: return [SimpleNamespace(name="images", shape=list(shape), type="tensor(float)")]
        def get_outputs(self) -> Any: return [SimpleNamespace(name=name)]
        def run(self, names: Any, feed: Dict[str, Any]) -> Any:
            seen.append(feed["images"])
            return [np.repeat(np.asarray(rows, np.float32)[None], len(feed["images"]), axis=0)]

    module: Any = ModuleType("onnxruntime")
    module.InferenceSession, module.SessionOptions, module.seen = Session, SimpleNamespace, seen
    module.get_available_providers = lambda: ["CPUExecutionProvider"]
    return module


class TestWithoutARuntime(unittest.TestCase):
    """What needs no optional package."""

    def setUp(self) -> None:
        self.tmp = _helpers.make_temp_dir("runtimes")
        self.addCleanup(_helpers.remove_temp_dir, self.tmp)

    def test_exported_models_are_told_apart_by_their_files(self) -> None:
        (self.tmp / "ir").mkdir()
        (self.tmp / "ir" / "model.xml").touch()
        (self.tmp / "photos").mkdir()
        kinds = {name: exported_format(self.tmp / name) for name in ("a.onnx", "b.engine", "ir", "photos", "c.folo", "folo-n")}
        self.assertEqual(kinds, {"a.onnx": "onnx", "b.engine": "tensorrt", "ir": "openvino", "photos": None, "c.folo": None, "folo-n": None})

    def test_what_only_weights_can_do_is_refused(self) -> None:
        path = self.tmp / "m.onnx"
        with self.assertRaisesRegex(folo.FoloIoError, "does not exist"): folo.Folo(path)
        path.touch()
        with self.assertRaisesRegex(folo.FoloInvalidConfigError, "fixed by its export"): folo.Folo(path, precision="f16")
        with folo.Folo(path) as model:
            for call in (lambda: model.train("data"), model.profile, lambda: model.export("onnx"), lambda: model.benchmark("data")):
                with self.assertRaisesRegex(folo.FoloInvalidConfigError, r"needs the \.folo weights"): call()
            with self.assertRaisesRegex(folo.FoloInvalidConfigError, "pass the frames"): model.predict("clip.mp4")
            with self.assertRaisesRegex(folo.FoloInvalidConfigError, "`coco` only applies to .folo weights"): model.val("data", coco=True)
        weights = self.tmp / "m.folo"
        _helpers.write_folo_header(weights)
        with self.assertRaisesRegex(folo.FoloInvalidConfigError, "names only applies"): folo.Folo(weights, names=["a"])

    def test_a_missing_package_is_named_with_its_command(self) -> None:
        path = self.tmp / "m.onnx"
        path.touch()
        with mock.patch.dict(sys.modules, {"numpy": None}):
            sys.modules.pop("folo.runtimes", None)
            with self.assertRaisesRegex(folo.FoloMissingToolError, "pip install numpy"): folo.Folo(path)("x.png")
        if np is not None:
            with mock.patch.dict(sys.modules, {"onnxruntime": None}):
                with self.assertRaisesRegex(folo.FoloMissingToolError, "pip install onnxruntime"): folo.Folo(path)("x.png")

    def test_a_package_loads_without_its_telemetry_unless_the_user_decided(self) -> None:
        variable = _converters._OPT_OUT["onnxruntime"]
        loaded = SimpleNamespace(import_module=lambda name: os.environ.get(variable))
        for given, already, want in ((None, False, "1"), ("0", False, "0"), (None, True, None)):
            with mock.patch.dict(os.environ), mock.patch.dict(sys.modules), mock.patch.object(_converters, "import_module", loaded.import_module):
                os.environ.pop(variable, None)
                sys.modules.pop("onnxruntime", None)
                if given is not None: os.environ[variable] = given
                if already: sys.modules["onnxruntime"] = ModuleType("onnxruntime")
                self.assertEqual(_converters.load_package("onnxruntime"), want)


@unittest.skipIf(np is None, "NumPy is not installed")
class TestSelection(unittest.TestCase):
    """The NumPy copies of FOLO's own box selection and scoring."""

    def test_suppression_matches_the_definition(self) -> None:
        from folo._select import Rules, suppress

        rng = np.random.default_rng(3)
        for multi_label in (False, True):
            corners = rng.uniform(0, 60, (80, 2)).astype(np.float32)
            boxes = np.concatenate((corners, corners + rng.uniform(5, 40, (80, 2)).astype(np.float32)), axis=1)
            scores = rng.uniform(0, 1, (80, 3)).astype(np.float32)
            got = suppress(boxes, scores, Rules(0.4, 0.5, 12, multi_label))
            pairs = [(float(scores[i, c]), i, int(c)) for i in range(80) for c in (range(3) if multi_label else (scores[i].argmax(),)) if scores[i, c] > 0.4]
            kept: List[Tuple[float, int, int]] = []
            for score, i, c in sorted(pairs, key=lambda p: -p[0]):
                if all(k != c or self._iou(boxes[i], boxes[j]) <= 0.5 for _, j, k in kept): kept.append((score, i, c))
            self.assertGreater(len(kept), 12)
            self.assertEqual([(float(s), int(c)) for s, c in zip(got.scores, got.classes)], [(s, c) for s, _, c in kept[:12]])
            np.testing.assert_array_equal(got.boxes, boxes[[i for _, i, _ in kept[:12]]])

    def test_one_to_one_heads_take_the_best_places(self) -> None:
        from folo._select import Rules, take_best, take_rows

        boxes = np.arange(16, dtype=np.float32).reshape(4, 4)
        scores = np.array([[0.2, 0.9], [0.8, 0.7], [0.1, 0.1], [0.6, 0.65]], np.float32)
        for rules, want in (
            (Rules(0.15, 0.7, 300), [(0, 1), (1, 0), (3, 1)]), (Rules(0.15, 0.7, 2), [(0, 1), (1, 0)]),
            (Rules(0.15, 0.7, 300, True), [(0, 1), (1, 0), (1, 1), (3, 1)]),  # At most as many labels as there are places.
            (Rules(np.array([0.85, 0.15], np.float32), 0.7, 300), [(0, 1), (3, 1)]),
        ):
            with self.subTest(rules):
                got = take_best(boxes, scores, rules)
                self.assertEqual([(int(b[0]) // 4, int(c)) for b, c in zip(got.boxes, got.classes)], want)
                self.assertEqual(got.scores.tolist(), [scores[at] for at in want])
        # Places 0 and 1 have the same corners. Their best class is the same, so these are two boxes, and class 0 is an extra label.
        rows = np.array([[1, 1, 5, 5, 0.9, 1], [1, 1, 5, 5, 0.8, 1], [1, 1, 5, 5, 0.7, 0], [2, 2, 6, 6, 0.6, 0]], np.float32)
        self.assertEqual(take_rows(rows, Rules(0.1, 0.7, 300)).scores.tolist(), rows[[0, 1, 3], 4].tolist())
        self.assertEqual(len(take_rows(rows, Rules(0.1, 0.7, 300, True)).scores), 4)

    @staticmethod
    def _iou(a: Any, b: Any) -> float:
        w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
        both = max(0.0, float(w)) * max(0.0, float(h))
        return both / (float((a[2] - a[0]) * (a[3] - a[1])) + float((b[2] - b[0]) * (b[3] - b[1])) - both)

    def test_accuracy_of_known_cases(self) -> None:
        from folo._evaluate import Evaluator
        from folo._select import Detections

        def measure(boxes: Any, scores: Any, classes: Any, truths: Any, kinds: Any) -> Dict[str, Any]:
            evaluator = Evaluator(2)
            shape = np.asarray(boxes, np.float32).reshape(-1, 4)
            evaluator.add(Detections(shape, np.asarray(scores, np.float32), np.asarray(classes, np.intp)), np.asarray(truths, np.float32).reshape(-1, 4), np.asarray(kinds, np.intp))
            return evaluator.record(("cat", "dog"))

        box, far = [0, 0, 10, 10], [30, 30, 50, 50]
        perfect = measure([box, far], [0.9, 0.8], [0, 1], [box, far], [0, 1])
        self.assertAlmostEqual(perfect["map50_95"], 1.0, places=2)
        self.assertEqual(measure([], [], [], [box], [0])["map50_95"], 0.0)
        self.assertEqual(measure([box], [0.9], [1], [box], [0])["map50"], 0.0)  # The right place, the wrong class.
        # Two thirds of overlap counts for the four thresholds up to 0.65 of the ten.
        shifted = measure([[2, 0, 12, 10]], [0.9], [0], [box], [0])
        self.assertAlmostEqual(shifted["map50"], 1.0, places=2)
        self.assertAlmostEqual(shifted["map50_95"], 0.4, places=2)


@unittest.skipIf(np is None, "NumPy is not installed")
class TestExportedDetector(unittest.TestCase):
    """Options, errors and batches, with a stand-in for the runtime."""

    # Corners, then the scores of cat and dog. The second row overlaps the first, and the last is weak.
    ROWS = ((8, 8, 40, 40, 0.9, 0.1), (9, 9, 41, 41, 0.8, 0.0), (40, 40, 60, 60, 0.0, 0.7), (0, 0, 9, 9, 0.1, 0.0))

    def setUp(self) -> None:
        self.tmp = _helpers.make_temp_dir("exported")
        self.addCleanup(_helpers.remove_temp_dir, self.tmp)
        self.path = self.tmp / "m.onnx"
        self.path.touch()

    def open(self, rows: Any = ROWS, **options: Any) -> Any:
        from folo.runtimes import ExportedDetector

        self.runtime = fake_onnxruntime(rows, **options)
        patch = mock.patch.dict(sys.modules, {"onnxruntime": self.runtime})
        patch.start()
        self.addCleanup(patch.stop)
        return ExportedDetector(self.path)

    def test_boxes_come_back_in_image_pixels(self) -> None:
        detector = self.open()
        result = detector.predict(np.zeros((128, 128, 3), np.uint8))
        self.assertEqual([(b.class_name, round(b.conf, 3), b.xyxy) for b in result.boxes], [("cat", 0.9, (16, 16, 80, 80)), ("dog", 0.7, (80, 80, 120, 120))])
        self.assertEqual((result.effective.preset, result.effective.imgsz, result.effective.rect), ("fast", 64, False))
        self.assertIn("balanced as fast", result.effective.notes[0])
        self.assertEqual((detector.runtime, detector.batch, detector.info.head_mode, detector.info.arch), ("onnxruntime", 1, "o2m", "folo-n"))
        self.assertEqual(len(detector.predict(np.zeros((64, 64, 3), np.uint8), conf=0.05, iou=1.0).boxes), 4)
        self.assertEqual([b.class_id for b in detector.predict(np.zeros((64, 64, 3), np.uint8), per_class_conf={0: 0.95}).boxes], [1])

    def test_a_fixed_batch_is_filled_up(self) -> None:
        detector = self.open(shape=(4, 3, 64, 64))
        results = detector.predict_batch([np.full((64, 64, 3), 255, np.uint8)] * 5)
        self.assertEqual([len(r.boxes) for r in results], [2] * 5)
        self.assertEqual([batch.shape for batch in self.runtime.seen[1:]], [(4, 3, 64, 64)] * 2)
        self.assertEqual(self.runtime.seen[2].max(axis=(1, 2, 3)).tolist(), [1.0, 0.0, 0.0, 0.0])

    def test_open_sizes_trim_the_padding(self) -> None:
        detector = self.open(shape=("batch", 3, "height", "width"))
        detector.predict(np.zeros((32, 64, 3), np.uint8))
        detector.predict(np.zeros((32, 64, 3), np.uint8), rect=False, imgsz=128)
        self.assertEqual([batch.shape for batch in self.runtime.seen[1:]], [(1, 3, 32, 64), (1, 3, 128, 128)])

    def test_final_rows_of_a_one_to_one_head(self) -> None:
        rows = ((8, 8, 40, 40, 0.9, 0), (9, 9, 41, 41, 0.8, 0), (8, 8, 40, 40, 0.6, 1), (0, 0, 9, 9, 0.1, 1))
        detector = self.open(rows, metadata={**METADATA, "folo.onnx.head": "o2o"})
        boxes = detector.predict(np.zeros((64, 64, 3), np.uint8)).boxes
        self.assertEqual([(b.class_id, round(b.conf, 3)) for b in boxes], [(0, 0.9), (0, 0.8)])  # Not suppressed, one label per box.
        self.assertEqual(len(detector.predict(np.zeros((64, 64, 3), np.uint8), multi_label=True).boxes), 3)

    def test_options_that_an_export_cannot_follow_are_refused(self) -> None:
        detector, image = self.open(), np.zeros((64, 64, 3), np.uint8)
        for options, why in (
            ({"preset": "accurate"}, "accurate preset"), ({"preset": "best"}, "unknown preset"), ({"fusion": "sebf"}, "`fusion` needs"),
            ({"tta": True}, "`tta` is not"), ({"head": "o2o"}, "exported with the o2m head"), ({"imgsz": 128}, "exported for 64 pixels"),
            ({"rect": True}, "fixed input size"), ({"conf": 1.5}, "conf must be"), ({"max_det": 0}, "max_det must be"), ({"per_class_conf": {7: 0.5}}, "'?7'? is not a class"),
        ):
            with self.subTest(options), self.assertRaisesRegex(folo.FoloInvalidConfigError, why): detector.predict(image, **options)
        self.assertEqual(len(detector.predict(image, fusion="none", score=None).boxes), 2)
        detector.close()
        detector.close()
        with self.assertRaises(folo.FoloInvalidHandleError): detector.predict(image)

    def test_files_that_are_no_folo_export_are_refused(self) -> None:
        with self.assertRaisesRegex(folo.FoloInvalidWeightsError, "was not exported by FOLO"): self.open(metadata={})
        with self.assertRaisesRegex(folo.FoloInvalidWeightsError, "outputs boxes"): self.open(name="boxes")
        with self.assertRaisesRegex(folo.FoloInvalidWeightsError, "input of shape"): self.open(shape=(1, 1, 64, 64))
        self.open()
        with self.assertRaisesRegex(folo.FoloDeviceNotFoundError, "onnxruntime-gpu"): folo.Folo(self.path, device="gpu")(np.zeros((8, 8, 3), np.uint8))
        with self.assertRaisesRegex(folo.FoloInvalidConfigError, "3 entries"): folo.Folo(self.path, names=["a", "b", "c"])(np.zeros((8, 8, 3), np.uint8))

    def test_the_model_object_predicts_and_tracks(self) -> None:
        self.open()
        frames = [np.zeros((64, 64, 3), np.uint8)] * 3
        with folo.Folo(self.path) as model:
            self.assertEqual((model.names, model.task), ({0: "cat", 1: "dog"}, "detect"))
            self.assertEqual([len(result) for result in model(frames, batch=2)], [2, 2, 2])
            if HAS_LIB:  # The tracker is native.
                self.assertEqual([result.boxes.id for result in model.track(frames)], [[1, 2]] * 3)

    def test_tensorrt_through_its_own_helper(self) -> None:
        rows = np.asarray(self.ROWS, np.float32)[None]

        class Runner:
            active = 0

            def __init__(self, engine: bytes) -> None: self.engine = engine
            def activate(self) -> None: Runner.active += 1
            def deactivate(self) -> None: Runner.active -= 1
            def get_input_metadata(self, use_numpy_dtypes: bool) -> Any: return {"images": (SimpleNamespace(numpy=lambda: np.float32), [1, 3, 64, 64])}
            def infer(self, feed: Dict[str, Any]) -> Dict[str, Any]: return {"detections": rows}

        modules = {
            "tensorrt": ModuleType("tensorrt"), "polygraphy": ModuleType("polygraphy"), "polygraphy.backend": ModuleType("polygraphy.backend"),
            "polygraphy.backend.common": SimpleNamespace(BytesFromPath=lambda path: Path(path).read_bytes()),
            "polygraphy.backend.trt": SimpleNamespace(TrtRunner=Runner, EngineFromBytes=lambda data: data),
        }
        engine = self.tmp / "m.engine"
        engine.write_bytes(b"engine")
        image = np.zeros((64, 64, 3), np.uint8)
        with mock.patch.dict(sys.modules, modules):
            with folo.Folo(engine, names={0: "cat", 1: "dog"}) as model:
                self.assertEqual([b.class_name for b in model(image).boxes], ["cat", "dog"])
                self.assertEqual((model.info.device, Runner.active), ("gpu:0", 1))
            self.assertEqual(Runner.active, 0)
            # Six columns could also be the final boxes of a one-to-one head.
            with self.assertRaisesRegex(folo.FoloInvalidConfigError, "pass names="): folo.Folo(engine)(image)
            self.assertEqual(Runner.active, 0)
            with self.assertRaises(folo.FoloDeviceNotFoundError): folo.Folo(engine, device="cpu", names=["a", "b"])(image)


def picture(seed: int, width: int, height: int) -> Any:
    """Random blocks, which are not the same for any two seeds."""
    rng = np.random.default_rng(seed)
    return np.kron(rng.integers(0, 256, (height // 8 + 1, width // 8 + 1, 3), np.uint8), np.ones((8, 8, 1), np.uint8))[:height, :width].copy()


def write_lively_weights(source: Path, target: Path) -> None:
    """Rescales a checkpoint after one epoch, whose signal dies out on the way: it gives the same boxes for every image.

    These weights give small boxes that depend on the image, so that a wrong input or decoding shows.
    """
    raw = bytearray(source.read_bytes())
    start = 8 + struct.unpack_from("<Q", raw)[0]
    for name, tensor in json.loads(raw[8:start]).items():
        if name.startswith(("__metadata__", "optim", "sched")) or not name.endswith(("running_var", "out.weight", "out.bias")): continue
        begin, end = tensor["data_offsets"]
        values = np.frombuffer(raw, np.float32, (end - begin) // 4, start + begin)
        if name.endswith("out.bias"):
            if ".box." in name: values[:] = np.tile(-0.7 * np.arange(16), 4)  # Close edges are more likely than far ones.
        else:
            values *= 0.12 if name.endswith("running_var") else 0.1 if ".box." in name else 0.05
    target.write_bytes(raw)


@unittest.skipIf(np is None or not HAS_LIB, "needs NumPy and a built folo program")
class TestRealRuntimes(unittest.TestCase):
    """A real network in the real runtimes, compared with FOLO's own."""

    @classmethod
    def setUpClass(cls) -> None:
        run = _helpers.synthetic_run()
        assert run is not None
        cls.tmp = _helpers.make_temp_dir("real-runtimes")
        cls.addClassCleanup(_helpers.remove_temp_dir, cls.tmp)
        write_lively_weights(run.model, cls.tmp / "lively.folo")
        cls.model = folo.Folo(cls.tmp / "lively.folo", device="cpu")
        cls.addClassCleanup(cls.model.close)
        cls.images = [picture(i, *size) for i, size in enumerate(((64, 64), (96, 64), (50, 81), (200, 133)))]
        cls.data = cls.tmp / "data"
        for name in ("images/val", "labels/val"): (cls.data / name).mkdir(parents=True)
        names = ", ".join(cls.model.names.values())
        (cls.data / "data.yaml").write_text(f"path: .\ntrain: images/val\nval: images/val\nnames: [{names}]\n")
        for i, image in enumerate(cls.images):
            height, width = image.shape[:2]
            _helpers.write_rgb_png(cls.data / "images/val" / f"{i}.png", image.tobytes(), width, height)
            # The labels are the model's own boxes, made narrower in each image, so that the accuracy is neither 0 nor 1.
            # The overlaps of 0.87, 0.74 and 0.61 are not close to a threshold, where the last digit would decide.
            boxes = cls.model.detector.predict(image, preset="fast", conf=0.001, rect=False).boxes[:12:2]
            rows = [(b.class_id, b.xywh[0] / width, b.xywh[1] / height, b.xywh[2] * (1 - 0.13 * i) / width, b.xywh[3] / height) for b in boxes]
            (cls.data / "labels/val" / f"{i}.txt").write_text("".join("{} {:.6f} {:.6f} {:.6f} {:.6f}\n".format(*row) for row in rows))

    def test_the_boxes_depend_on_the_image(self) -> None:
        first, second = (self.model.detector.predict(picture(seed, 64, 64), preset="fast").boxes for seed in (0, 1))
        self.assertGreater(len(first), 5)
        self.assertNotEqual([b.xyxy for b in first], [b.xyxy for b in second])

    def exported(self, kind: str, name: str, **options: Any) -> Path:
        """An export that the tests share."""
        path = self.tmp / f"{name}{'.onnx' if kind == 'onnx' else '_openvino_model'}"
        if not path.exists(): self.model.export(kind, path, **options)
        return path

    def compare_boxes(self, kind: str) -> None:
        for name, options in (("fixed", {}), ("open", {"dynamic": True}), ("raw", {"decode": False})):
            with self.subTest(name): self.compare_export(self.exported(kind, name, **options), rect=name == "open")

    def compare_export(self, path: Path, rect: bool) -> None:
        with folo.Folo(path, device="cpu") as exported:
            self.assertEqual(exported.names, self.model.names)
            self.assertEqual(exported.info.imgsz, 64)
            for image in self.images:
                # Every place that the network looks at, and what is left with the usual thresholds.
                for settings in ({"conf": 1e-5, "iou": 1.0, "multi_label": True}, {"conf": 0.001}):
                    want = self.model.detector.predict(image, preset="fast", rect=rect, **settings)
                    got = exported.predict(image, **settings)
                    self.assertGreater(len(want.boxes), 60 if "iou" in settings else 10)
                    # Each box has its twin on the other side. Those with nearly the same score may come in another order.
                    self.assertEqual(len(got.boxes), len(want.boxes))
                    ours, theirs = (np.array([(*b.xyxy, 100 * b.conf, 1000 * b.class_id) for b in boxes]) for boxes in (got.boxes, want.boxes))
                    apart = abs(ours[:, None] - theirs[None]).max(axis=2)
                    self.assertLess(max(apart.min(axis=0).max(), apart.min(axis=1).max()), 0.02)

    def compare_accuracy(self, path: Path) -> None:
        want = self.model.val(self.data, preset="fast", imgsz=64)
        with folo.Folo(path, device="cpu") as exported, warnings.catch_warnings():
            warnings.simplefilter("error")
            got = exported.val(self.data, batch=3)
        self.assertGreater(want.map50_95, 0.1)
        self.assertLess(want.map50_95, 0.95)
        for name in ("map50", "map50_95", "precision", "recall"):
            self.assertAlmostEqual(getattr(got, name), getattr(want, name), places=4, msg=name)
        self.assertEqual([c.name for c in got.per_class], [c.name for c in want.per_class])
        np.testing.assert_allclose([c.map50_95 for c in got.per_class], [c.map50_95 for c in want.per_class], atol=1e-4)

    @unittest.skipUnless(installed("onnxruntime"), "onnxruntime is not installed")
    def test_onnx_finds_the_same_boxes(self) -> None:
        self.compare_boxes("onnx")

    @unittest.skipUnless(installed("onnxruntime") and pillow, "onnxruntime or Pillow is not installed")
    def test_onnx_has_the_same_accuracy(self) -> None:
        self.compare_accuracy(self.exported("onnx", "fixed"))

    @unittest.skipUnless(installed("openvino"), "OpenVINO is not installed")
    def test_openvino_finds_the_same_boxes(self) -> None:
        self.compare_boxes("openvino")

    @unittest.skipUnless(installed("openvino") and pillow, "OpenVINO or Pillow is not installed")
    def test_openvino_has_the_same_accuracy(self) -> None:
        self.compare_accuracy(self.exported("openvino", "fixed"))

    @unittest.skipUnless(installed("onnxruntime") and pillow, "onnxruntime or Pillow is not installed")
    def test_benchmark(self) -> None:
        kept = self.tmp / "kept"
        report = self.model.benchmark(self.data, formats=["onnx"], imgsz=64, runs=2, output=kept)
        weights, onnx = report
        self.assertEqual((weights.format, onnx.format, report.images, report.passed), ("folo", "onnx", 4, True))
        self.assertAlmostEqual(onnx.map50_95, weights.map50_95, places=4)
        self.assertEqual(onnx.delta_map_vs_folo, onnx.map50_95 - weights.map50_95)
        self.assertEqual(onnx.size_mb, (kept / f"{self.model.weights.stem}.onnx").stat().st_size / 1e6)
        self.assertGreater(onnx.latency_ms, onnx.inference_ms)
        self.assertEqual(report["onnx"], onnx)
        self.assertLessEqual({"format", "size_mb", "latency_ms", "map50", "map50_95", "delta_map_vs_folo", "validated"}, set(report.summary()[1]))
        self.assertRegex(str(report), r"(?s)tolerance 0.01.*format +size_mb.*\nfolo .*\nonnx .* yes ")


@unittest.skipIf(np is None or pillow is None or not HAS_LIB, "needs NumPy, Pillow and a built folo program")
class TestBenchmarkErrors(unittest.TestCase):
    def test_a_format_that_fails_does_not_stop_the_others(self) -> None:
        run = _helpers.synthetic_run()
        assert run is not None
        with folo.Folo(run.model, device="cpu") as model, mock.patch.dict(sys.modules, {"onnxruntime": None}):
            report = model.benchmark(run.dataset, formats=["onnx", "folo"], runs=1, imgsz=64)
            self.assertEqual([row.format for row in report], ["folo", "onnx"])
            self.assertIn("pip install onnxruntime", report["onnx"].error)
            self.assertFalse(report.passed or report["onnx"].validated)
            self.assertIn("pip install onnxruntime", str(report))
            for options, why in (({"formats": "onnx"}, "must be a list"), ({"formats": ["ncnn"]}, "ncnn cannot run"), ({"runs": 0}, "runs must be"), ({"tolerance": 2}, "tolerance must be")):
                with self.subTest(options), self.assertRaisesRegex(folo.FoloInvalidConfigError, why): model.benchmark(run.dataset, **options)


if __name__ == "__main__":
    unittest.main()
