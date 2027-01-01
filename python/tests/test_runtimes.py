"""Exported models behind `folo.Folo`: the same boxes and accuracy as the weights, clear errors, and the benchmark table."""

from __future__ import annotations

import json, os, struct, sys, threading, unittest, warnings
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


def fill(rows: Any, batch: Any) -> Any:
    """What a graph gives for ``batch`` when it finds only ``rows`` in every image: one row for each of its places."""
    rows = np.asarray(rows, np.float32)
    height, width = batch.shape[2:]
    every = np.zeros((sum((height // s) * (width // s) for s in (8, 16, 32)), rows.shape[1]), np.float32)
    every[: len(rows)] = rows
    return np.repeat(every[None], len(batch), axis=0)


def fake_onnxruntime(
    rows: Any, *, shape: Sequence[Any] = (1, 3, 64, 64), metadata: Dict[str, str] = METADATA, name: str = "detections", inputs: int = 1,
    answer: Any = fill, opens: Any = None, able: Sequence[str] = ("CPUExecutionProvider",),
) -> Any:
    """A module like onnxruntime whose graph gives ``answer(rows, batch)``. ``seen`` has the batches it got, ``given`` the options."""
    seen: List[Any] = []
    given: List[Any] = []

    class Session:
        def __init__(self, path: str, options: Any, providers: Any) -> None: given.append(options)
        def get_providers(self) -> List[str]: return ["CPUExecutionProvider"]
        def get_modelmeta(self) -> Any: return SimpleNamespace(custom_metadata_map=metadata)
        def get_inputs(self) -> Any: return [SimpleNamespace(name="images", shape=list(shape), type="tensor(float)")] * inputs
        def get_outputs(self) -> Any: return [SimpleNamespace(name=name)]
        def run(self, names: Any, feed: Dict[str, Any]) -> Any:
            seen.append(feed["images"])
            return [answer(rows, feed["images"])]

    def options() -> Any:
        if opens is not None: raise opens
        return SimpleNamespace()

    module: Any = ModuleType("onnxruntime")
    module.InferenceSession, module.SessionOptions, module.seen, module.given = Session, options, seen, given
    module.get_available_providers = lambda: list(able)
    return module


def fake_tensorrt(answer: Any, dtype: str = "float32") -> Tuple[Dict[str, Any], Any]:
    """Modules like TensorRT and polygraphy whose engines give ``answer(batch)``, and the class of their runners."""
    class Runner:
        active = 0

        def __init__(self, engine: bytes) -> None: self.engine = engine
        def activate(self) -> None: Runner.active += 1
        def deactivate(self) -> None: Runner.active -= 1
        def get_input_metadata(self, use_numpy_dtypes: bool) -> Any: return {"images": (SimpleNamespace(numpy=lambda: getattr(np, dtype)), [1, 3, 64, 64])}
        def infer(self, feed: Dict[str, Any]) -> Dict[str, Any]: return answer(feed["images"])

    return {
        "tensorrt": ModuleType("tensorrt"), "polygraphy": ModuleType("polygraphy"), "polygraphy.backend": ModuleType("polygraphy.backend"),
        "polygraphy.backend.common": SimpleNamespace(BytesFromPath=lambda path: Path(path).read_bytes()),
        "polygraphy.backend.trt": SimpleNamespace(TrtRunner=Runner, EngineFromBytes=lambda data: data),
    }, Runner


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
        for given, already, want in ((None, False, ("1", 1)), ("1", False, ("1", 1)), ("0", False, ("0", 0)), (None, True, (None, 0))):
            # The Windows package only listens to the call, and OpenVINO only to its variable.
            quieted = mock.Mock()
            load = lambda name: SimpleNamespace(variable=os.environ.get(variable), **({"disable_telemetry_events": quieted} if name == "onnxruntime" else {}))
            with mock.patch.dict(os.environ), mock.patch.dict(sys.modules), mock.patch.object(_converters, "import_module", load):
                os.environ.pop(variable, None)
                for name in _converters._OPT_OUT: sys.modules.pop(name, None)
                if given is not None: os.environ[variable] = given
                if already: sys.modules["onnxruntime"] = ModuleType("onnxruntime")
                self.assertEqual((_converters.load_package("onnxruntime").variable, quieted.call_count), want)
                _converters.load_package("openvino")


@unittest.skipIf(np is None, "NumPy is not installed")
class TestThreads(unittest.TestCase):
    """How many threads a runtime may start. Rust's standard library and Rayon have the same rules."""

    def setUp(self) -> None:
        self.tmp = _helpers.make_temp_dir("threads")
        self.addCleanup(_helpers.remove_temp_dir, self.tmp)

    def quota(self, group: str, **limits: str) -> Any:
        """The quota in a tree with the groups a and a/b. ``limits`` are their files, and ``top`` is that of the root."""
        from folo.runtimes import _quota

        mount = self.tmp / "cgroup"
        (mount / "a" / "b").mkdir(parents=True, exist_ok=True)
        for name, folder in (("top", mount), ("a", mount / "a"), ("b", mount / "a" / "b")):
            (folder / "cgroup.controllers").write_text("cpu\n")
            (folder / "cpu.max").unlink() if (folder / "cpu.max").exists() else None
            if name in limits: (folder / "cpu.max").write_text(limits[name])
        (self.tmp / "self").write_bytes(group.encode())  # Linux ends lines with a line feed only.
        return _quota(self.tmp / "self", mount)

    def test_the_quota_of_a_container(self) -> None:
        for limits, want in (
            ({}, None), ({"b": "max 100000\n"}, None), ({"b": "200000 100000\n"}, 2), ({"b": "350000 100000\n"}, 3), ({"b": "50000 100000\n"}, 0),
            ({"a": "300000 100000\n", "b": "max 100000\n"}, 3), ({"a": "300000 100000\n", "b": "800000 100000\n"}, 3), ({"top": "100000 50000\n"}, 2),
            ({"b": ""}, None), ({"b": "many 100000\n"}, None), ({"b": "100000 0\n"}, None),
            ({"a": "300000 100000\n", "b": "-100000 100000\n"}, 3), ({"b": "-100000 -100000\n"}, None), ({"b": "100000\n"}, None),
        ):
            with self.subTest(limits): self.assertEqual(self.quota("0::/a/b\n", **limits), want)
        self.assertEqual(self.quota("0::/\n", top="400000 100000\n", a="100000 100000\n"), 4, "only the groups above count")
        self.assertIsNone(self.quota("0::/elsewhere\n", top="100000 100000\n"), "this group is not in the tree")
        self.assertIsNone(self.quota("4:cpu,cpuacct:/a/b\n", b="100000 100000\n"), "cgroup v1")
        from folo.runtimes import _quota
        self.assertIsNone(_quota(self.tmp / "missing", self.tmp))

    def test_any_name_of_a_group_is_read(self) -> None:
        from folo.runtimes import _quota

        names = [b"app", "a\u2028b".encode(), b"a\x0bb", b"app-\xff"]
        for name in names if sys.platform == "linux" else names[:1]:  # Other systems do not allow all of these names.
            with self.subTest(name):
                folder = self.tmp / "cgroup" / os.fsdecode(name)
                folder.mkdir(parents=True)
                (folder / "cgroup.controllers").touch()
                (folder / "cpu.max").write_text("200000 100000")
                (self.tmp / "self").write_bytes(b"1:name=x:/\n0::/" + name + b"\n")
                self.assertEqual(_quota(self.tmp / "self", self.tmp / "cgroup"), 2)
        (self.tmp / "self").write_bytes(b"0::/a\0b\n")
        self.assertIsNone(_quota(self.tmp / "self", self.tmp / "cgroup"), "no folder can have this name")

    def test_a_sandbox_can_forbid_to_ask_for_the_processors(self) -> None:
        from folo import runtimes

        with mock.patch.object(sys, "platform", "linux"), mock.patch.object(os, "sched_getaffinity", side_effect=PermissionError, create=True), \
                mock.patch.object(os, "cpu_count", return_value=8), mock.patch.dict(os.environ):
            os.environ.pop("RAYON_NUM_THREADS", None)
            for quota, want in ((None, 8), (3, 3)):
                with self.subTest(quota=quota), mock.patch.object(runtimes, "_quota", return_value=quota): self.assertEqual(runtimes._own_threads(), want)

    def test_the_number_of_the_own_engine(self) -> None:
        from folo import runtimes

        for given, cpus, quota, want in (
            (None, 8, None, 8), (None, 8, 3, 3), (None, 2, 3, 2), (None, 8, 0, 1), ("5", 8, 3, 5), ("+5", 8, None, 5), ("20", 8, None, 20),
            ("0", 8, 3, 3), ("", 8, 3, 3), ("-1", 8, 3, 3), ("two", 8, 3, 3), (" 2", 8, 3, 3), ("2.5", 8, None, 8),
            (str(2**64), 8, 3, 3), (str(2**64 - 1), 8, 3, 2**64 - 1), ("9" * 4400, 8, 3, 3),
        ):
            with self.subTest(given=given, cpus=cpus, quota=quota), mock.patch.dict(os.environ), \
                    mock.patch.multiple(runtimes, _allowed_cpus=lambda: set(range(cpus)), _quota=lambda: quota):
                os.environ.pop("RAYON_NUM_THREADS", None)
                if given is not None: os.environ["RAYON_NUM_THREADS"] = given
                self.assertEqual(runtimes._own_threads(), want)

    def test_two_processors_of_one_core_count_once(self) -> None:
        from folo.runtimes import _cores

        for i, siblings in enumerate(("0-1", "0-1", "2-3", "2-3", "4")):
            folder = self.tmp / f"cpu{i}" / "topology"
            folder.mkdir(parents=True)
            (folder / "thread_siblings_list").write_text(siblings + "\n")
        (self.tmp / "cpufreq").mkdir()
        (self.tmp / "cpu5").mkdir()  # Switched off: it has no topology.
        self.assertEqual([_cores(cpus, self.tmp) for cpus in (None, {0, 1}, {1, 2}, {4})], [3, 1, 2, 1])

    def test_where_nobody_knows_the_cores_any_lower_number_counts(self) -> None:
        from folo import runtimes

        cores = runtimes._cores
        with mock.patch.multiple(runtimes, _cores=lambda cpus: cores(cpus, self.tmp / "none"), _allowed_cpus=lambda: set(range(8)), _quota=lambda: None), \
                mock.patch.object(os, "cpu_count", return_value=8), mock.patch.dict(os.environ):
            for given, want in (("", None), ("6", 6), ("7", 7), ("8", None), ("20", None)):
                os.environ["RAYON_NUM_THREADS"] = given
                with self.subTest(given): self.assertEqual([runtimes._thread_limit(cpus) for cpus in (None, set(range(8)))], [want, want])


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
        # The best class of a box is under its own threshold. That does not make it a box of its second class.
        strict = np.array([0.1, 0.95], np.float32)
        self.assertEqual(take_rows(rows, Rules(strict, 0.7, 300)).scores.tolist(), rows[[3], 4].tolist())
        self.assertEqual(len(take_rows(rows, Rules(strict, 0.7, 2)).scores), 0)  # Nor does it make room for a weaker one.
        self.assertEqual(len(take_best(boxes, scores, Rules(strict, 0.7, 1)).scores), 0)

    def test_a_score_that_is_no_number_does_not_hide_the_others(self) -> None:
        from folo._select import Rules, suppress, take_best

        boxes, nan = np.array([[0, 0, 5, 5], [20, 0, 25, 5], [40, 0, 45, 5]], np.float32), np.nan
        scores = np.array([[nan, 0.6], [0.7, nan], [nan, nan]], np.float32)
        for choose in (suppress, take_best):
            for multi_label in (False, True):
                got = choose(boxes, scores, Rules(0.1, 0.7, 300, multi_label))
                self.assertEqual([(round(float(s), 3), int(c)) for s, c in zip(got.scores, got.classes)], [(0.7, 0), (0.6, 1)])

    @unittest.skipIf(pillow is None, "Pillow is not installed")
    def test_sixteen_bits_of_gray_are_scaled_and_not_cut_off(self) -> None:
        from folo._draw import open_rgb
        from folo._images import normalize_source

        tmp = _helpers.make_temp_dir("gray")
        self.addCleanup(_helpers.remove_temp_dir, tmp)
        values = np.arange(65536, dtype="<u2").reshape(256, 256)
        want = np.repeat(((values.astype(np.uint32) + 128) // 257).astype(np.uint8)[..., None], 3, axis=2)
        image = pillow.frombytes("I;16", (256, 256), values.tobytes())
        image.save(tmp / "gray.png")
        with pillow.open(tmp / "gray.png") as opened:
            for source in (tmp / "gray.png", image, opened): np.testing.assert_array_equal(np.asarray(open_rgb(source)), want)
            for source in (image, opened): self.assertEqual(normalize_source(source).to_tight_rgb_bytes()[0], want.tobytes())

    def test_boxes_trained_with_a_margin_shrink_by_it(self) -> None:
        from folo._select import decode

        def side(bin: int) -> List[float]: return [100.0 * (i == bin) for i in range(4)]

        # One place per stride of a 32 x 32 canvas is filled: its box ends 0, 1 or 2 cells of 8 pixels away on each side.
        sides = np.zeros((1, 16, 21), np.float32)
        for place, bins in ((5, (1, 1, 1, 1)), (6, (0, 0, 0, 0)), (9, (2, 0, 2, 0))): sides[0, :, place] = np.ravel([side(b) for b in bins])
        plain, wide = (decode(sides, np.zeros((1, 1, 21), np.float32), None, (32, 32), (8, 16, 32), margin)[0][0] for margin in (0, 2))
        np.testing.assert_allclose(plain[[5, 6, 9]], [[4, 4, 20, 20], [20, 12, 20, 12], [-4, 20, 28, 20]], atol=1e-4)
        np.testing.assert_allclose(wide[[5, 6, 9]], [[6, 6, 18, 18], [20, 12, 20, 12], [-2, 20, 26, 20]], atol=1e-4)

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
        self.assertIn("balanced runs as fast", result.effective.notes[0])
        self.assertEqual((detector.runtime, detector.batch, detector.info.head_mode, detector.info.arch), ("onnxruntime", 1, "o2m", "folo-n"))
        self.assertEqual(len(detector.predict(np.zeros((64, 64, 3), np.uint8), conf=0.05, iou=1.0).boxes), 4)
        self.assertEqual([b.class_id for b in detector.predict(np.zeros((64, 64, 3), np.uint8), per_class_conf={0: 0.95}).boxes], [1])

    def test_a_fixed_batch_is_filled_up(self) -> None:
        detector = self.open(shape=(4, 3, 64, 64))
        results = detector.predict_batch([np.full((64, 64, 3), 255, np.uint8)] * 5)
        self.assertEqual([len(r.boxes) for r in results], [2] * 5)
        self.assertEqual([batch.shape for batch in self.runtime.seen[1:]], [(4, 3, 64, 64)] * 2)
        self.assertEqual(self.runtime.seen[2].max(axis=(1, 2, 3)).tolist(), [1.0, 0.0, 0.0, 0.0])
        for batch in (0, -1, 1.5, True):  # Refused, although this graph takes four images whatever it says.
            with self.assertRaisesRegex(folo.FoloInvalidConfigError, "batch must be"): detector.validate("data", batch=batch)

    def test_an_iterator_may_reuse_its_memory(self) -> None:
        detector, frame = self.open(shape=("batch", 3, 64, 64)), np.zeros((64, 64, 3), np.uint8)

        def frames() -> Any:
            for value in (51, 255):
                frame[:] = value
                yield frame

        self.assertEqual(len(detector.predict_batch(frames())), 2)
        np.testing.assert_allclose(self.runtime.seen[-1].max(axis=(1, 2, 3)), [0.2, 1.0])
        with self.assertRaisesRegex(folo.FoloInvalidConfigError, "a single image"): detector.predict_batch("photo.png")

    def test_open_sizes_trim_the_padding(self) -> None:
        detector = self.open(shape=("batch", 3, "height", "width"))
        detector.predict(np.zeros((32, 64, 3), np.uint8))
        detector.predict(np.zeros((32, 64, 3), np.uint8), rect=False, imgsz=128)
        self.assertEqual([batch.shape for batch in self.runtime.seen[1:]], [(1, 3, 32, 64), (1, 3, 128, 128)])

    def test_a_graph_in_the_shape_of_a_camera(self) -> None:
        detector = self.open(shape=(1, 3, 32, 64), metadata={**METADATA, "folo.onnx.imgsz": "[32, 64]"})
        result = detector.predict(np.zeros((240, 640, 3), np.uint8))  # Ten times as large as its 64x24 on the canvas.
        self.assertEqual((self.runtime.seen[-1].shape, result.effective.imgsz), ((1, 3, 32, 64), 64))
        self.assertEqual(result.boxes[0].xyxy, (80, 40, 400, 240))  # Without the 4 rows of padding above, and cut at the bottom.
        detector.predict(np.zeros((640, 240, 3), np.uint8))  # Upright: it fits, but small.
        self.assertEqual(self.runtime.seen[-1].shape, (1, 3, 32, 64))
        detector.predict(np.zeros((66, 130, 3), np.uint8))  # 64x32.49 in a square of 64, so it fills the whole canvas.
        self.assertEqual(self.runtime.seen[-1].max(), 0)
        with self.assertRaisesRegex(folo.FoloInvalidConfigError, "exported for 64x32 pixels: .* imgsz=128 and your camera's frame=, or with dynamic=True"):
            detector.predict(np.zeros((64, 64, 3), np.uint8), imgsz=128)

    def test_pictures_of_the_camera_keep_their_size_from_the_square(self) -> None:
        from folo._canvas import graph_size
        from folo._letterbox import Letterbox

        for size in [(1920, 1153), (1153, 1920), *((w, h) for w in range(1, 2000, 37) for h in range(1, 2000, 41))]:
            canvas = graph_size(640, size)
            self.assertEqual(Letterbox.into(*size, canvas), Letterbox.fit(*size, (640, 640), rect=True), size)
            self.assertEqual(Letterbox.into(*size, (640, 640)), Letterbox.fit(*size, (640, 640)), size)
            if canvas != (640, 384): self.assertEqual(Letterbox.into(*size, (640, 384)), Letterbox.fit(*size, (640, 384)), size)
        self.assertEqual(Letterbox.into(1920, 1153, (640, 384)).resized, (640, 384))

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
        def changed(**values: str) -> Dict[str, str]: return {**METADATA, **{f"folo.{key.replace('_', '.')}": value for key, value in values.items()}}

        for why, options in (
            ("was not exported by FOLO", {"metadata": {}}), ("outputs boxes", {"name": "boxes"}), ("input of shape", {"shape": (1, 1, 64, 64)}),
            ("has 2 inputs", {"inputs": 2}), ("input size is \\[\\]", {"metadata": changed(onnx_imgsz="[]")}), ("input size is 100", {"metadata": changed(onnx_imgsz="[100, 100]")}),
            ("no FOLO export writes", {"metadata": changed(onnx_imgsz="64]")}), ("strides is", {"metadata": changed(onnx_strides="[0]")}),
            ("dfl_margin is", {"metadata": changed(config='{"dfl_margin": -1}')}), ("no FOLO export writes", {"metadata": changed(config="[1]")}),
            ("head is 'both'", {"metadata": changed(onnx_head="both")}), ("says that they are raw", {"metadata": changed(onnx_outputs="raw")}),
            ("not \\(84, 6\\)", {"answer": lambda rows, batch: fill(rows, batch)[:, :80]}), ("for 1 images", {"answer": lambda rows, batch: fill(rows, batch)[0]}),
            # The scores of three classes are not a score and a class id, and neither are those of two.
            ("not \\(84, 6\\)", {"rows": [[1, 1, 5, 5, 0.9, 0.1, 0.2]], "metadata": changed(onnx_head="o2o")}),
            ("class ids that are not", {"metadata": changed(onnx_head="o2o")}), ("class ids that are not", {"rows": [[1, 1, 5, 5, 0.9, 2]], "metadata": changed(onnx_head="o2o")}),
            ("cannot be opened by ONNX Runtime: no memory", {"opens": RuntimeError("no memory")}),
        ):
            with self.subTest(why, **{k: str(v) for k, v in options.items()}), self.assertRaisesRegex(folo.FoloInvalidWeightsError, why): self.open(**options)
        with self.assertRaisesRegex(folo.FoloNotSupportedError, "is a segment model"): self.open(metadata=changed(task="segment"))
        with self.assertRaisesRegex(folo.FoloInvalidConfigError, "3 classes, but 2 names"): self.open(rows=[[1, 1, 5, 5, 0.9, 0.1, 0.2]])
        self.open()
        with self.assertRaisesRegex(folo.FoloDeviceNotFoundError, "onnxruntime-gpu"): folo.Folo(self.path, device="gpu")(np.zeros((8, 8, 3), np.uint8))
        for names, why in ((["a", "b", "c"], "3 entries"), ("ab", "must be a list"), ({"a": 1}, "must be a list")):
            with self.assertRaisesRegex(folo.FoloInvalidConfigError, why): folo.Folo(self.path, names=names)(np.zeros((8, 8, 3), np.uint8))

    def test_a_runtime_that_fails_or_answers_for_fewer_images_is_an_error(self) -> None:
        answers = {"now": fill}
        detector = self.open(shape=("batch", 3, 64, 64), answer=lambda rows, batch: answers["now"](rows, batch))
        images = [np.zeros((64, 64, 3), np.uint8)] * 3
        self.assertEqual(len(detector.predict_batch(images)), 3)
        answers["now"] = lambda rows, batch: fill(rows, batch)[:2]
        with self.assertRaisesRegex(folo.FoloInvalidWeightsError, "for 3 images"): detector.predict_batch(images)
        def crash(rows: Any, batch: Any) -> Any: raise RuntimeError("device lost")
        answers["now"] = crash
        with self.assertRaisesRegex(folo.FoloInternalError, "onnxruntime could not run .*device lost"): detector.predict_batch(images)

    def limited(self, own: int, cores: int = 12) -> Any:
        """FOLO's own engine would use ``own`` threads, on a computer with ``cores`` cores."""
        from folo import runtimes

        return mock.patch.multiple(runtimes, _own_threads=lambda: own, _cores=lambda cpus: cores)

    def test_onnx_runtime_gets_a_number_only_when_it_is_lower(self) -> None:
        # FOLO counts both processors of a core, so its number can be higher than that of the cores.
        for own, want in ((1, 1), (11, 11), (12, None), (20, None)):
            for able in (("CPUExecutionProvider",), ("CUDAExecutionProvider", "CPUExecutionProvider")):  # The fake GPU falls back to the processor.
                with self.subTest(own=own, able=able), self.limited(own):
                    self.open(able=able)
                    self.assertEqual([getattr(options, "intra_op_num_threads", None) for options in self.runtime.given], [want])

    def test_openvino_gets_a_number_only_when_it_is_lower(self) -> None:
        from folo.runtimes import _open_openvino

        folder = self.tmp / "ir"
        folder.mkdir()
        (folder / "model.xml").touch()
        (folder / "metadata.json").write_text(json.dumps({"names": {"0": "cat"}, "shape": [1, 3, 64, 64], "outputs": [{"name": "detections", "tensor": "detections"}], "end_to_end": False}))
        size = SimpleNamespace(is_dynamic=False, get_length=lambda: 64)
        image = SimpleNamespace(get_partial_shape=lambda: [size] * 4, get_element_type=lambda: SimpleNamespace(to_dtype=lambda: np.float32))
        compiled = SimpleNamespace(inputs=[image], outputs=[], create_infer_request=lambda: None)
        graph = SimpleNamespace(has_rt_info=lambda path: False)
        for own, devices, want in ((2, ["CPU"], 2), (12, ["CPU"], None), (2, ["CPU", "GPU"], None)):
            compile_model = mock.Mock(return_value=compiled)
            module: Any = ModuleType("openvino")
            module.Core = lambda: SimpleNamespace(available_devices=devices, read_model=lambda path: graph, compile_model=compile_model)
            with self.subTest(own=own, devices=devices), self.limited(own), mock.patch.dict(sys.modules, {"openvino": module}):
                _open_openvino(folder, "auto")
                self.assertEqual(compile_model.call_args.args[2].get("INFERENCE_NUM_THREADS"), want)

    def test_an_openvino_folder_with_other_files(self) -> None:
        from folo.runtimes import _file_card, _network

        for name in ("a.xml", "b.xml"): (self.tmp / name).touch()
        with self.assertRaisesRegex(folo.FoloInvalidConfigError, "pass one of a.xml, b.xml"): _network(self.tmp)
        (self.tmp / "model.xml").touch()
        self.assertEqual(_network(self.tmp).name, "model.xml")
        # Early exports with open sizes said 1 for them, and nothing about the decoding.
        card = {"names": {"0": "cat"}, "shape": [1, 3, 1, 1], "outputs": [{"name": "detections", "tensor": "detections"}], "end_to_end": False}
        path = self.tmp / "metadata.json"
        for change, want in (
            ({}, (0, "decoded", "", None, None)), ({"shape": [1, 3, 96, 96], "end_to_end": True}, (96, "end2end", "o2o", None, None)),
            ({"imgsz": 128, "head": "o2o", "outputs": [{"name": "0", "tensor": "box_raw"}], "strides": [8, 16, 32], "dfl_margin": 2}, (128, "raw", "o2o", (8, 16, 32), 2)),
        ):
            path.write_text(json.dumps({**card, **change}))
            got = _file_card(path)
            self.assertEqual((got.imgsz, got.outputs, got.head, got.strides, got.margin), want)
        for broken in ("[]", "{}", "{", json.dumps({**card, "imgsz": "big"}), json.dumps({**card, "end_to_end": 1}), json.dumps({**card, "names": None})):
            path.write_text(broken)
            with self.subTest(broken), self.assertRaisesRegex(folo.FoloInvalidWeightsError, "is not the model card"): _file_card(path)

    def test_the_model_object_predicts_and_tracks(self) -> None:
        self.open()
        frames = [np.zeros((64, 64, 3), np.uint8)] * 3
        with folo.Folo(self.path) as model:
            self.assertEqual((model.names, model.task), ({0: "cat", 1: "dog"}, "detect"))
            self.assertEqual([len(result) for result in model(frames, batch=2)], [2, 2, 2])
            if HAS_LIB:  # The tracker is native.
                self.assertEqual([result.boxes.id for result in model.track(frames)], [[1, 2]] * 3)

    def engine(self, answer: Any, card: Any = None, **options: Any) -> Any:
        """An engine that gives ``answer(batch)``, with or without the card that an export writes. Returns the class of its runner."""
        modules, runner = fake_tensorrt(answer, **options)
        patch = mock.patch.dict(sys.modules, modules)
        patch.start()
        self.addCleanup(patch.stop)
        self.path = self.tmp / "m.engine"
        self.path.write_bytes(b"engine")
        about = self.tmp / "m.metadata.json"
        if card is not None:
            names = card.pop("tensors", ("detections",))
            about.write_text(json.dumps({"names": {"0": "cat", "1": "dog"}, "shape": [1, 3, 64, 64], "imgsz": 64, "arch": "folo-n", "head": "o2m", "strides": [8, 16, 32],
                                         "dfl_margin": 0, "end_to_end": False, "outputs": [{"name": n, "tensor": n} for n in names], **card}))
        elif about.exists(): about.unlink()
        return runner

    def test_tensorrt_through_its_own_helper(self) -> None:
        image = np.zeros((64, 64, 3), np.uint8)
        runner = self.engine(lambda batch: {"detections": fill(self.ROWS, batch)}, card={})
        with folo.Folo(self.path) as model:
            self.assertEqual([b.class_name for b in model(image).boxes], ["cat", "dog"])
            self.assertEqual((model.info.device, model.info.arch, runner.active), ("gpu:0", "folo-n", 1))
        self.assertEqual(runner.active, 0)
        with self.assertRaises(folo.FoloDeviceNotFoundError): folo.Folo(self.path, device="cpu")(image)
        seen: list = []  # TensorRT 11 makes FP16 engines that take and give float16.
        self.engine(lambda batch: seen.append(batch.dtype) or {"detections": fill(self.ROWS, batch).astype(np.float16)}, {}, dtype="float16")
        with folo.Folo(self.path) as model: self.assertEqual(([b.class_name for b in model(image).boxes], model.info.precision), (["cat", "dog"], "f16"))
        self.assertEqual(set(seen), {np.dtype(np.float16)})
        self.engine(lambda batch: {"detections": fill(self.ROWS, batch)[:, :7]}, card={})
        with self.assertRaisesRegex(folo.FoloInvalidWeightsError, "not \\(84, 6\\)"): folo.Folo(self.path)(image)

    def test_final_boxes_of_an_engine_are_not_taken_for_scores(self) -> None:
        final = ((8, 8, 40, 40, 0.9, 1), (9, 9, 41, 41, 0.8, 1), (0, 0, 9, 9, 0.1, 0))
        want, image = [("dog", 0.9), ("dog", 0.8)], np.zeros((64, 64, 3), np.uint8)
        for rows, card, names in ((84, {"end_to_end": True, "head": "o2o"}, None), (50, None, ["cat", "dog"]), (84, None, ["cat", "dog", "cow"])):
            with self.subTest(rows=rows, card=card, names=names):
                runner = self.engine(lambda batch: {"detections": fill(final, batch)[:, :rows]}, card)
                with folo.Folo(self.path, names=names) as model:
                    self.assertEqual([(b.class_name, round(b.conf, 3)) for b in model(image).boxes], want)
                    self.assertEqual(model.info.head_mode, "o2o")
        # As many rows as places, and whole numbers in the last column: nothing says which of the two it is.
        self.engine(lambda batch: {"detections": fill(final, batch)})
        with self.assertRaisesRegex(folo.FoloInvalidWeightsError, r"can be final boxes or .* m\.metadata\.json"): folo.Folo(self.path, names=["cat", "dog"])(image)
        runner = self.engine(lambda batch: {"detections": fill(final, batch)[:, :50]})
        with self.assertRaisesRegex(folo.FoloInvalidConfigError, "pass names="): folo.Folo(self.path)(image)
        self.assertEqual(runner.active, 0)
        self.engine(lambda batch: {"detections": fill(self.ROWS, batch)})
        with folo.Folo(self.path, names=["cat", "dog"]) as model: self.assertEqual(len(model(image).boxes), 2)

    def test_raw_outputs_of_an_engine_need_its_card(self) -> None:
        # Two places next to each other that give the same box. Suppression drops one.
        boxes, scores = np.zeros((1, 64, 84), np.float32), np.full((1, 2, 84), -20, np.float32)
        for place, shift in ((9, 2), (10, 3)):
            for side, cells in enumerate((shift, 1, 4 - shift, 1)): boxes[0, side * 16 + cells, place] = 50
            scores[0, 0, place] = 2
        image, tensors = np.zeros((64, 64, 3), np.uint8), ("box_raw", "cls_raw")
        for head, count in (("o2m", 1), ("o2o", 2)):
            self.engine(lambda batch: {"box_raw": boxes, "cls_raw": scores}, {"head": head, "tensors": tensors})
            with folo.Folo(self.path) as model:
                self.assertEqual((len(model(image).boxes), model.info.head_mode), (count, head))
                self.assertEqual((model(image).prediction.effective.iou_alpha, model.info.has_iou_head), (0.0, False))
        # With an IoU head, half of the score is how well the box fits, and the settings say so for boxes from any export.
        quality = np.zeros((1, 1, 84), np.float32)
        self.engine(lambda batch: {"box_raw": boxes, "cls_raw": scores, "iou_raw": quality}, {"tensors": (*tensors, "iou_raw")})
        with folo.Folo(self.path) as model:
            box, = model(image).boxes
            self.assertAlmostEqual(box.conf, (0.5 / (1 + np.exp(-2))) ** 0.5, places=5)
            self.assertEqual((model(image).prediction.effective.iou_alpha, model.info.has_iou_head), (0.5, True))
        self.engine(lambda batch: {"detections": fill(self.ROWS, batch)}, {"reg_max": 16, "iou_head": True, "coco_fit": False})
        with folo.Folo(self.path) as model: self.assertEqual(model(image).prediction.effective.iou_alpha, 0.5)
        for card in (None, {"tensors": tensors, "strides": None}, {"tensors": tensors, "dfl_margin": None}, {"tensors": tensors, "head": ""}):
            self.engine(lambda batch: {"box_raw": boxes, "cls_raw": scores}, card)
            with self.assertRaisesRegex(folo.FoloInvalidWeightsError, "does not say how to decode"): folo.Folo(self.path, names=["cat", "dog"])(image)

    def test_closing_waits_for_a_prediction_in_another_thread(self) -> None:
        from folo.runtimes import ExportedDetector

        started, go, seen = threading.Event(), threading.Event(), []

        def answer(batch: Any) -> Any:
            if batch.any():
                started.set()
                go.wait(10)
                seen.append(runner.active)
            return {"detections": fill(self.ROWS, batch)}

        runner = self.engine(answer, card={})
        detector, boxes = ExportedDetector(self.path), []
        session = detector._open()
        predicting = threading.Thread(target=lambda: boxes.extend(detector.predict(np.full((64, 64, 3), 9, np.uint8)).boxes))
        closing = threading.Thread(target=detector.close)
        predicting.start()
        self.assertTrue(started.wait(10))
        closing.start()
        closing.join(0.05)
        self.assertTrue(closing.is_alive())
        go.set()
        for thread in (predicting, closing): thread.join(10)
        self.assertEqual((seen, len(boxes), runner.active), ([1], 2, 0))
        # A prediction that had the session before it was closed is told so, and a second close changes nothing.
        with self.assertRaises(folo.FoloInvalidHandleError): session.run(np.zeros((1, 3, 64, 64), np.float32))
        session.close()
        self.assertEqual(runner.active, 0)


def picture(seed: int, width: int, height: int) -> Any:
    """Random blocks, which are not the same for any two seeds."""
    rng = np.random.default_rng(seed)
    return np.kron(rng.integers(0, 256, (height // 8 + 1, width // 8 + 1, 3), np.uint8), np.ones((8, 8, 1), np.uint8))[:height, :width].copy()


def write_lively_weights(source: Path, target: Path, **config: Any) -> None:
    """Rescales a checkpoint after one epoch, whose signal dies out on the way: it gives the same boxes for every image.

    These weights give small boxes that depend on the image, so that a wrong input or decoding shows. ``config`` changes the
    configuration of the model.
    """
    raw = bytearray(source.read_bytes())
    start = 8 + struct.unpack_from("<Q", raw)[0]
    header = json.loads(raw[8:start])
    for name, tensor in header.items():
        if name.startswith(("__metadata__", "optim", "sched")) or not name.endswith(("running_var", "out.weight", "out.bias")): continue
        begin, end = tensor["data_offsets"]
        values = np.frombuffer(raw, np.float32, (end - begin) // 4, start + begin)
        if name.endswith("out.bias"):
            if ".box." in name: values[:] = np.tile(-0.7 * np.arange(16), 4)  # Close edges are more likely than far ones.
        else:
            values *= 0.12 if name.endswith("running_var") else 0.1 if ".box." in name else 0.05
    if config:
        about = header["__metadata__"]
        about["folo.config"] = json.dumps({**json.loads(about["folo.config"]), **config})
        text = json.dumps(header).encode()
        text += b" " * (-len(text) % 64)
        raw = bytearray(struct.pack("<Q", len(text)) + text) + raw[start:]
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
        # As large as the input, a little larger, upright and smaller (so it is enlarged), and more than twice as large.
        cls.images = [picture(i, *size) for i, size in enumerate(((64, 64), (96, 64), (31, 50), (200, 133)))]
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

    def compare_margin(self, kind: str) -> None:
        """A model that was trained on larger boxes makes them smaller again, before suppression."""
        with folo.Folo(self.wide(), device="cpu") as model:
            boxes = [m.detector.predict(self.images[0], preset="fast", rect=False).boxes for m in (self.model, model)]
            self.assertNotEqual([b.xyxy for b in boxes[0]], [b.xyxy for b in boxes[1]])
            for decoded in (True, False):
                path = self.tmp / f"wide-{decoded}{'.onnx' if kind == 'onnx' else '_openvino_model'}"
                model.export(kind, path, decode=decoded)
                with self.subTest(decoded=decoded): self.compare_export(path, rect=False, model=model)

    def wide(self) -> Path:
        path = self.tmp / "wide.folo"
        if not path.exists(): write_lively_weights(self.model.weights, path, dfl_margin=2)
        return path

    def compare_frames(self, kind: str) -> None:
        """A graph in the shape of a camera gives its pictures the canvas that FOLO gives them, here 64x32 or 32x64."""
        # The tight ones have 32.49 pixels on the short side. Fitted into the canvas itself, the long side would lose one.
        for name, (width, height) in (
            ("wide", (96, 40)), ("upright", (40, 96)), ("uneven", (201, 77)), ("tight", (130, 66)), ("tight-upright", (66, 130)),
        ):
            path = self.exported(kind, name, frame=(width, height))
            # The last one is twice as large, so it has the same shape.
            pictures = [picture(7, width, height), picture(8, width, height), picture(9, 2 * width, 2 * height)]
            with self.subTest(name): self.compare_export(path, rect=True, images=pictures)

    def compare_export(self, path: Path, rect: bool, model: Any = None, images: Any = None) -> None:
        model = model or self.model
        with folo.Folo(path, device="cpu") as exported:
            self.assertEqual(exported.names, self.model.names)
            self.assertEqual(exported.info.imgsz, 64)
            for image in images or self.images:
                # Every place that the network looks at, and what is left with the usual thresholds.
                for settings in ({"conf": 1e-5, "iou": 1.0, "multi_label": True}, {"conf": 0.001}):
                    want = model.detector.predict(image, preset="fast", rect=rect, **settings)
                    got = exported.predict(image, **settings)
                    self.assertGreater(len(want.boxes), (60 if "iou" in settings else 10) // (2 if images else 1))  # Half a square has half the places.
                    self.assert_same(got.boxes, want.boxes)

    def assert_same(self, got: Any, want: Any) -> None:
        """Each box has its twin on the other side. Those with nearly the same score may come in another order."""
        self.assertEqual(len(got), len(want))
        ours, theirs = (np.array([(*b.xyxy, 100 * b.conf, 1000 * b.class_id) for b in boxes]) for boxes in (got, want))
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
        self.compare_margin("onnx")
        self.compare_frames("onnx")

    @unittest.skipUnless(installed("onnxruntime") and pillow, "onnxruntime or Pillow is not installed")
    def test_onnx_runs_balanced(self) -> None:
        fused = []
        for name, options in (("fixed", {}), ("raw", {"decode": False})):
            with folo.Folo(self.exported("onnx", name, **options), device="cpu") as exported:
                self.assertEqual((exported.info.checkpoint_profile, exported.info.coco_fit), ("custom_o2m", False))
                # Without fusion nothing depends on what the graph leaves out, so the weights find the same boxes.
                settings = {"preset": "balanced", "fusion": "none", "conf": 0.001}
                self.assert_same(exported.detector.predict(self.images[0], **settings).boxes, self.model.detector.predict(self.images[0], rect=False, **settings).boxes)
                result = exported.detector.predict(self.images[0], preset="balanced", conf=0.001)
                self.assertEqual((result.effective.fusion, result.effective.score), ("sebf", "none"))
                self.assertNotEqual([b.xyxy for b in result.boxes], [b.xyxy for b in exported.detector.predict(self.images[0], conf=0.001).boxes])
                fused.append(result.boxes)
                metrics = exported.val(self.data, preset="balanced")
                self.assertEqual((metrics.raw["preset"], metrics.raw["fusion"]), ("balanced", "sebf"))
                self.assertGreater(metrics.map50, 0.1)
        self.assert_same(*fused)

    @unittest.skipUnless(installed("onnxruntime") and pillow, "onnxruntime or Pillow is not installed")
    def test_files_look_the_same_to_both(self) -> None:
        gray = np.array(self.images[0][..., 0], "<u2") * 256 + 77
        images = {"gray16": pillow.frombytes("I;16", (64, 64), gray.astype("<u2").tobytes()), "palette": pillow.fromarray(self.images[0]).convert("P")}
        with folo.Folo(self.exported("onnx", "fixed"), device="cpu") as exported:
            for name, image in images.items():
                path = self.tmp / f"{name}.png"
                image.save(path)
                want, got = (d.predict(path, preset="fast", conf=0.001, rect=r).boxes for d, r in ((self.model.detector, False), (exported.detector, None)))
                self.assertGreater(len(want), 10)
                np.testing.assert_allclose([(*b.xyxy, b.conf) for b in got], [(*b.xyxy, b.conf) for b in want], atol=0.02, err_msg=name)

    @unittest.skipUnless(installed("onnxruntime") and pillow, "onnxruntime or Pillow is not installed")
    def test_onnx_has_the_same_accuracy(self) -> None:
        self.compare_accuracy(self.exported("onnx", "fixed"))
        # A graph in the shape of a camera says that its accuracy is not that of a square one.
        path = self.exported("onnx", "wide", frame=(96, 40))
        with folo.Folo(path, device="cpu") as exported, self.assertWarnsRegex(UserWarning, "takes 64x32 pixels.*do not compare this accuracy") as told:
            self.assertGreater(exported.val(self.data).map50, 0.1)
        self.assertEqual(len([w for w in told.warnings if "do not compare" in str(w.message)]), 1)

    @unittest.skipUnless(installed("openvino"), "OpenVINO is not installed")
    def test_openvino_finds_the_same_boxes(self) -> None:
        self.compare_boxes("openvino")
        self.compare_margin("openvino")
        self.compare_frames("openvino")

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
    def setUp(self) -> None:
        run = _helpers.synthetic_run()
        assert run is not None
        self.data, self.model = run.dataset, folo.Folo(run.model, device="cpu")
        self.addCleanup(self.model.close)
        self.tmp = _helpers.make_temp_dir("benchmark")
        self.addCleanup(_helpers.remove_temp_dir, self.tmp)

    def test_what_is_missing_fails_before_anything_runs(self) -> None:
        for name in ("images", "labels"): (self.tmp / name / "val").mkdir(parents=True)
        _helpers.write_rgb_png(self.tmp / "images/val/0.png", bytes(64 * 64 * 3), 64, 64)
        (self.tmp / "labels/val/0.txt").touch()
        (self.tmp / "data.yaml").write_text(f"path: .\ntrain: images/val\nval: images/val\nnames: [{', '.join(self.model.names.values())}]\n")
        with mock.patch.object(folo.Folo, "val") as val:
            with mock.patch.dict(sys.modules, {"PIL": None}), self.assertRaisesRegex(folo.FoloMissingToolError, "pip install pillow"):
                self.model.benchmark(self.data, formats=["folo"])
            with self.assertRaisesRegex(folo.FoloInvalidConfigError, "val split .* has no labels"): self.model.benchmark(self.tmp, formats=["folo"])
            val.assert_not_called()

    def test_only_the_whole_split_counts(self) -> None:
        from folo.benchmark import BenchmarkRow, _judged

        def metrics(value: float, images: int = 4, boxes: int = 9) -> folo.ValMetrics:
            return folo.ValMetrics.from_dict({"map50": value, "map50_95": value, "precision": 0, "recall": 0, "images": images, "boxes": boxes})

        for theirs, ours, want in (
            (metrics(0.5), metrics(0.495), (True, None)), (metrics(0.5), metrics(0.48), (False, None)),
            (metrics(0.5), metrics(0.5, images=3), (False, "measured on 3 images with 9 labels, but the split has 4 with 9")),
            (metrics(0.5), metrics(0.5, boxes=8), (False, "measured on 4 images with 8 labels, but the split has 4 with 9")),
            (metrics(0.5, images=3), metrics(0.5), (False, None)),
        ):
            row = _judged(BenchmarkRow("onnx", metrics=ours), theirs, (4, 9), 0.01)
            self.assertEqual((row.validated, row.error), want)

    def test_a_runtime_that_breaks_gets_a_row(self) -> None:
        with mock.patch.dict(sys.modules, {"onnxruntime": fake_onnxruntime((), opens=RuntimeError("no memory"))}):
            report = self.model.benchmark(self.data, formats=["onnx", "folo"], runs=1, imgsz=64)
        self.assertTrue(report["folo"].validated)
        self.assertRegex(report["onnx"].error, "cannot be opened by ONNX Runtime: no memory")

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
