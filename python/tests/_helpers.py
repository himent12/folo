"""Shared stdlib-only helpers for FOLO Python SDK unittest suites."""

from __future__ import annotations

import array, atexit, copy, ctypes, json, math, os, random, shutil, struct, subprocess, sys, tempfile, unittest, zlib
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, NamedTuple, Optional, Sequence, Tuple, Type, Union
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
PYTHON_DIR = REPO_ROOT / "python"
if str(PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(PYTHON_DIR))


def make_temp_dir(prefix: str) -> Path:
    """Creates a scratch directory inside ``FOLO_TEST_TMP`` when set."""
    if base := os.environ.get("FOLO_TEST_TMP", "").strip(): Path(base).mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix=f"folo-py-{prefix}-", dir=base or None))

def remove_temp_dir(path: Optional[Path]) -> None:
    if path is not None and path.exists(): shutil.rmtree(path, ignore_errors=True)

def temp_dir(tc: unittest.TestCase, prefix: str) -> Path:
    tmp = make_temp_dir(prefix); tc.addCleanup(remove_temp_dir, tmp); return tmp

def class_temp_dir(cls: Any, prefix: str) -> Path:
    tmp = make_temp_dir(prefix); cls.addClassCleanup(remove_temp_dir, tmp); return tmp

def start_patch(tc: unittest.TestCase, patcher: Any) -> Any:
    started = patcher.start(); tc.addCleanup(patcher.stop); return started

TIMING: Dict[str, float] = {"preprocess_ms": 1.0, "inference_ms": 2.0, "postprocess_ms": 0.5, "total_ms": 3.5}

def c_timing() -> Any:
    from folo._ffi import CFoloTiming
    return CFoloTiming(1.0, 2.0, 0.5, 3.5)

def json_bytes(value: Any) -> bytes: return json.dumps(value, separators=(",", ":"), ensure_ascii=False).encode()

def report_bytes(width: int, height: int, effective: Dict[str, Any], **fields: Any) -> bytes:
    return json_bytes({"image": {"width": width, "height": height}, **fields, "timing": TIMING, "device": "cpu", "precision": "f32", "effective": effective})

def with_fields(obj: Any, **fields: Any) -> Any:
    other = copy.copy(obj); other.__dict__.update(fields); return other

def make_prediction(*boxes: Any, width: int = 100, height: int = 50, timing: Any = None, effective: Any = None) -> Any:
    """Builds a minimal ``folo.PredictionResult`` containing ``boxes`` for unit tests."""
    import folo
    return folo.PredictionResult(
        width, height, boxes, timing or folo.Timing(0, 0, 0, 0), "cpu", "f32",
        folo.EffectiveInference.from_dict({}) if effective is None else effective,
    )

def assert_struct_sizes(tc: unittest.TestCase, *pairs: Tuple[Any, Any]) -> None:
    """Asserts that every ``(struct_layout, ctypes_struct)`` pair matches in byte size."""
    for layout, kind in pairs: tc.assertEqual(layout.size, ctypes.sizeof(kind), kind.__name__)

def assert_roundtrip(tc: unittest.TestCase, obj: Any) -> None:
    """Asserts that ``obj`` preserves equality across pickle, deep copy, and shallow copy."""
    import pickle
    for other in (pickle.loads(pickle.dumps(obj)), copy.deepcopy(obj), copy.copy(obj)): tc.assertEqual(other, obj)


def synthetic_rgb_bytes(width: int, height: int) -> bytes:
    """Generates a deterministic HWC RGB ``uint8`` gradient + high-contrast box image."""
    buf, w1, h1, wh2 = bytearray(width * height * 3), max(1, width - 1), max(1, height - 1), max(1, width + height - 2)
    x0, x1, y0, y1 = width // 4, 3 * width // 4, height // 4, 3 * height // 4
    for y in range(height):
        for x in range(width):
            off = (y * width + x) * 3
            buf[off : off + 3] = (230, 45, 60) if (x0 <= x < x1 and y0 <= y < y1) else ((x * 255 // w1) & 0xFF, (y * 255 // h1) & 0xFF, ((x + y) * 127 // wh2) & 0xFF)
    return bytes(buf)

def write_rgb_png(path: Path, rgb: bytes, width: int, height: int) -> None:
    """Writes an uncompressed-filter RGB PNG using only Python stdlib ``struct`` and ``zlib``."""
    assert len(rgb) == width * height * 3
    chunk = lambda tag, payload: struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", zlib.crc32(tag + payload) & 0xFFFFFFFF)
    row = width * 3
    raw = b"".join(b"\x00" + rgb[y * row : (y + 1) * row] for y in range(height))
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))

def find_folo_cli() -> Optional[Path]:
    """Locates a built ``folo`` CLI binary if present in ``FOLO_CLI``, ``CARGO_TARGET_DIR``, or ``target/``."""
    exe = "folo.exe" if sys.platform == "win32" else "folo"
    if (env_cli := os.environ.get("FOLO_CLI", "").strip()) and Path(env_cli).is_file(): return Path(env_cli).resolve()
    roots = ([Path(ct)] if (ct := os.environ.get("CARGO_TARGET_DIR", "").strip()) else []) + [REPO_ROOT / "target"]
    for root in roots:
        for profile in ("release", "fast", "debug"):
            if (cand := root / profile / exe).is_file(): return cand.resolve()
    return None

def prediction_boxes(records: str) -> List[Dict[str, Any]]:
    """Read the first prediction from CLI JSON lines, including saved golden runs."""
    return next(rec["boxes"] for line in records.splitlines() if line.strip() and "boxes" in (rec := json.loads(line)))

def cli_boxes(cli: Path, model: Path, image: Path, preset: str, *options: str) -> List[Dict[str, Any]]:
    """Run the CPU reference with the same preset and overrides as the SDK."""
    cmd = [str(cli), "predict", "--model", str(model), str(image), "--device", "cpu", "--preset", preset, *options, "--json"]
    return prediction_boxes(subprocess.run(cmd, check=True, capture_output=True, text=True).stdout)

def pad_rows(raw: bytes, row_bytes: int, height: int, stride: int, fill: bytes = b"") -> bytearray:
    """Packs ``height`` tightly packed rows into a strided buffer with optional per-row trailing pad bytes."""
    out = bytearray(stride * height)
    for y in range(height):
        dst = y * stride; out[dst : dst + row_bytes] = raw[y * row_bytes : (y + 1) * row_bytes]
        if fill: out[dst + row_bytes : dst + row_bytes + len(fill)] = fill
    return out

def optional_import(module: str, attr: Optional[str] = None) -> Any:
    """Imports an optional runtime extra (e.g. NumPy, PIL.Image) or returns ``None`` if unavailable."""
    from folo._converters import load_package  # Without the telemetry of some packages.
    try: mod = load_package(module); return getattr(mod, attr) if attr else mod
    except ImportError: return None

@lru_cache(maxsize=None)
def _has_library() -> bool:
    from folo import FoloLibraryNotFoundError, abi_version
    try: return abi_version() > 0
    except FoloLibraryNotFoundError:
        if os.environ.get("FOLO_LIB", "").strip(): raise  # A run that names a library must not skip its tests.
        return False

def needs_library(test: Any) -> Any:
    """Skips a test that calls native code when no ``folo_ffi`` library was built."""
    return unittest.skipUnless(_has_library(), "no built folo library")(test)

def bgra_to_rgba(pixels: Union[bytes, bytearray]) -> bytes:
    """Reference BGRA->RGBA byte swap for unit tests."""
    return bytes(pixels[i + c] for i in range(0, len(pixels), 4) for c in (2, 1, 0, 3))


def assert_raises_all(tc: unittest.TestCase, exc: Type[BaseException], calls: Iterable[Callable[[], Any]]) -> None:
    """Asserts that every zero-argument callable in ``calls`` raises ``exc``."""
    for fn in calls:
        with tc.assertRaises(exc): fn()

def assert_raises_regex_all(tc: unittest.TestCase, exc: Type[BaseException], cases: Iterable[Tuple[Callable[[], Any], str]]) -> None:
    """Asserts that every ``(callable, regex)`` pair raises ``exc`` matching ``regex``."""
    for fn, pattern in cases:
        with tc.subTest(pattern=pattern), tc.assertRaisesRegex(exc, pattern): fn()

class OlderCdll:
    """Proxies a native library while hiding one symbol to simulate an older ``folo-ffi`` build."""
    def __init__(self, library: Any, missing: str) -> None:
        self._library, self._missing = library, missing
        if hasattr(library, "_handle"): self._handle = library._handle
    def __getattr__(self, name: str) -> Any:
        if name == self._missing: raise AttributeError(name)
        return getattr(self._library, name)

def assert_task_unsupported(tc: unittest.TestCase, tasks: Sequence[str], *, frame: Any = None, track_video: bool = False, val_train_export: bool = False) -> None:
    """Asserts that detector-only methods raise ``FoloInvalidConfigError`` naming each task."""
    import folo
    for task in tasks:
        m = task_folo(tc, task)
        calls: List[Tuple[Callable[[], Any], str]] = [
            *([(lambda: m.track(frame), r"track\(\) follows boxes")] if frame is not None else []),
            (lambda: m("clip.mp4"), "videos are for detection models"), (m.profile, r"profile\(\)"), (lambda: m.benchmark("d"), r"benchmark\(\)"),
            *([(lambda: m.track("rtsp://camera", stream=True), "videos")] if track_video else []),
            *([(lambda: m.val("d"), r"val\(\) is for detection, instance segmentation and pose models"),
               (lambda: m.train("d"), r"train\(\) is for detection, instance segmentation and pose models"), (m.export, "")] if val_train_export else []),
        ]
        for call, error in calls:
            with tc.subTest(task, error=error), tc.assertRaisesRegex(folo.FoloInvalidConfigError, f"{error}.*`{task}` model"): call()

def assert_boxes_match_json(tc: unittest.TestCase, got_boxes: Sequence[Any], want_boxes: List[Dict[str, Any]], *, label: str = "boxes", check_name: bool = True) -> None:
    """Asserts SDK ``DetectionBox`` results match CLI/golden JSON boxes within standard tolerances."""
    tc.assertEqual(len(got_boxes), len(want_boxes), f"{label}: box count mismatch")
    for idx, (a, b) in enumerate(zip(got_boxes, want_boxes)):
        tc.assertEqual(a.class_id, int(b["class"]), f"{label}[{idx}] class_id")
        if check_name and "name" in b: tc.assertEqual(a.class_name, str(b["name"]), f"{label}[{idx}] class_name")
        tc.assertAlmostEqual(a.conf, float(b["score"]), places=5, msg=f"{label}[{idx}] conf")
        for coord in ("x1", "y1", "x2", "y2"): tc.assertAlmostEqual(getattr(a, coord), float(b[coord]), places=4, msg=f"{label}[{idx}] {coord}")


def real_checkpoints_dir() -> Optional[Path]:
    """Returns ``FOLO_REAL_CHECKPOINTS_DIR`` when ``folo-n.folo``, ``folo-s.folo``, and ``coco_139_rgb.png`` exist."""
    raw = os.environ.get("FOLO_REAL_CHECKPOINTS_DIR", "").strip()
    d = Path(raw) if raw else None
    return d if d and all((d / f).is_file() for f in ("folo-n.folo", "folo-s.folo", "coco_139_rgb.png")) else None


class SyntheticRun(NamedTuple):
    """The tiny model that the end-to-end tests share, its dataset, and what training it reported."""
    model: Path; dataset: Path; result: Any; events: List[Dict[str, Any]]


@lru_cache(maxsize=None)
def synthetic_run() -> Optional[SyntheticRun]:
    """Trains one tiny model with ``Folo.train`` the first time a test asks, or returns ``None`` without a built CLI."""
    if (cli := find_folo_cli()) is None: return None
    import folo
    tmp = make_temp_dir("synthetic"); atexit.register(remove_temp_dir, tmp)
    dataset, events = tmp / "shapes", []
    subprocess.run([str(cli), "dataset", "synth", str(dataset), "--images", "4", "--imgsz", "64"],
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    model = folo.Folo("folo-n", device="cpu", pretrained=False, cli=cli)
    result = model.train(dataset, epochs=1, batch=2, imgsz=64, project=tmp / "runs", name="synth", on_event=events.append, verbose=False)
    assert model.weights is not None
    return SyntheticRun(model.weights, dataset, result, events)


def read_folo(path: Path) -> Tuple[Dict[str, str], Dict[str, Any], bytes]:
    """The metadata, the tensor table and the tensor bytes of a ``.folo`` file."""
    raw = path.read_bytes()
    (length,) = struct.unpack_from("<Q", raw)
    header = json.loads(raw[8 : 8 + length])
    return header.pop("__metadata__"), header, raw[8 + length :]


def without_checksums(meta: Dict[str, str]) -> Dict[str, str]:
    """The metadata for a checkpoint whose weights a test changes. With the old checksums it would count as damaged."""
    if "folo.train" not in meta: return meta
    train = json.loads(meta["folo.train"])
    return {**meta, "folo.train": json.dumps({key: value for key, value in train.items() if key not in ("data_crc32", "ema_crc32")})}


def write_task_model(detector: Path, path: Path, task: str, kpt_shape: Sequence[int] = (13, 3), seed: int = 0) -> Path:
    """Adds the head of a model of another task, with random weights, to an unfused detector's file.

    A ``segment`` or ``pose`` model finds what the detector finds. Its masks and keypoints mean nothing, but differ from
    object to object. The detector has learned so little that its deep layers hardly see the picture, so the layers of the
    other models are amplified: their boxes, angles, probabilities, classes and distances mean nothing either, but depend on
    the picture.
    """
    meta, table, data = read_folo(detector)
    config = json.loads(meta["folo.config"])
    tensors = {
        name: (entry["shape"], data[slice(*entry["data_offsets"])]) for name, entry in table.items()
        if not name.startswith(("ema.", "optim.", "sched."))
    }
    rng = random.Random(seed)

    def add(name: str, shape: Sequence[int], value: Optional[float] = None, spread: float = 1.0) -> None:
        size = math.prod(shape)
        tensors[name] = list(shape), array.array("f", [value] * size if value is not None else (rng.gauss(0.0, spread) for _ in range(size))).tobytes()
    def conv(name: str, inputs: int, outputs: int, gain: float = 1.0, size: int = 3) -> None:
        add(f"{name}.conv.weight", (outputs, inputs, size, size), spread=(size * size * inputs) ** -0.5)
        for part, value in (("weight", gain), ("bias", 0.0), ("running_mean", 0.0), ("running_var", 1.0)): add(f"{name}.bn.{part}", (outputs,), value)
    def last(name: str, inputs: int, outputs: int) -> None:
        add(f"{name}.weight", (outputs, inputs, 1, 1), spread=2 * inputs**-0.5); add(f"{name}.bias", (outputs,))
    def edges_only(name: str) -> None:
        """Lets a convolution answer to edges only, so that what follows it is not the same everywhere."""
        shape, raw = tensors[name]; kernels = array.array("f", raw)
        for at in range(0, len(kernels), 9):
            mean = sum(kernels[at : at + 9]) / 9
            for i in range(at, at + 9): kernels[i] -= mean
        tensors[name] = shape, kernels.tobytes()

    channels = [tensors[f"head.box.{level}.conv0.conv.weight"][0][1] for level in ("p3", "p4", "p5")]
    if task not in ("segment", "pose"):
        for name, (shape, raw) in tensors.items():
            if name.endswith(".bn.weight"): tensors[name] = shape, array.array("f", [v * (2.0 if task == "classify" else 2.6) for v in array.array("f", raw)]).tobytes()
    extra: Dict[str, Any] = {}
    branch, outputs = {"segment": ("coef", 32), "pose": ("kpt", math.prod(kpt_shape)), "obb": ("angle", 1)}.get(task, ("", 0))
    if task == "segment":
        extra = {"num_protos": 32}
        # So that the masks have a shape and are not all or nothing.
        conv("proto.cv1", channels[0], channels[0], 50.0); conv("proto.cv2", channels[0], channels[0]); last("proto.out", channels[0], 32)
        edges_only("proto.cv1.conv.weight"); add("proto.out.bias", (32,), 0.0)
    elif task == "pose": extra = {"kpt_shape": list(kpt_shape), "flip_idx": list(range(kpt_shape[0]))}
    elif task == "classify":
        extra, tensors = {"embed": 24, "dropout": 0.0}, {n: t for n, t in tensors.items() if n.startswith("backbone.")}
        conv("head.conv", tensors["backbone.psa.cv2.conv.weight"][0][0], 24, 20.0, size=1)
        add("head.linear.weight", (config["num_classes"], 24)); add("head.linear.bias", (config["num_classes"],), 0.0)
    elif task in ("semseg", "depth"):
        # The convolution before the last one answers to edges only, so that not every pixel gets the same.
        tensors, width = {n: t for n, t in tensors.items() if not n.startswith("head.")}, (channels[0] if task == "semseg" else max(channels[0] // 2, 32))
        if task == "semseg":
            extra = {"ignore_index": 255}
            for i, inputs in enumerate(channels): conv(f"decoder.lateral{i}", inputs, width, size=1)
            conv("decoder.fuse", width, width, 200.0); last("decoder.out", width, config["num_classes"])
        else:
            extra = {"min_depth": 0.5, "max_depth": 20.0}; conv("depth.entry", channels[2], width, size=1)
            for i, inputs in enumerate(channels[1::-1]): conv(f"depth.stage{i}.lateral", inputs, width, size=1); conv(f"depth.stage{i}.fuse", width, width)
            conv("depth.refine", width, width, 50.0); last("depth.out", width, 1)
        edges_only("decoder.fuse.conv.weight" if task == "semseg" else "depth.refine.conv.weight")
    hidden = max(channels[0] // 4, outputs)
    for level, width in zip(("p3", "p4", "p5"), channels) if branch else ():
        conv(f"{branch}.{level}.conv0", width, hidden, 400.0 if task == "obb" else 1.0); conv(f"{branch}.{level}.conv1", hidden, hidden); last(f"{branch}.{level}.out", hidden, outputs)
        if task == "obb": edges_only(f"{branch}.{level}.conv0.conv.weight")

    config = {"family": f"folo-{task}", "spec": 1, "arch": meta["folo.arch"], "classes": json.loads(meta["folo.classes"]), "imgsz": int(meta["folo.imgsz"]), "detector": config, **extra}
    header: Dict[str, Any] = {"__metadata__": {
        "folo.format": "1", "folo.task": task, "folo.kind": "weights", "folo.arch": f"{meta['folo.arch']}-{task}",
        "folo.dtype": "F32", "folo.version": meta["folo.version"], "folo.created": meta["folo.created"], "folo.config": json.dumps(config),
    }}
    body = bytearray()
    for name in sorted(tensors):
        shape, raw = tensors[name]; header[name] = {"dtype": "F32", "shape": shape, "data_offsets": [len(body), len(body) + len(raw)]}; body += raw
    text = json.dumps(header).encode(); text += b" " * (-len(text) % 8)
    path.write_bytes(struct.pack("<Q", len(text)) + text + body)
    return path


@lru_cache(maxsize=None)
def task_models() -> Optional[Dict[str, Path]]:
    """The model of :func:`synthetic_run` as one of every other task, and a ``pose2`` model without visibility, or ``None``."""
    if (run := synthetic_run()) is None: return None
    folder = make_temp_dir("task-models"); atexit.register(remove_temp_dir, folder)
    specs = (("segment", "segment", ()), ("pose", "pose", ()), ("pose2", "pose", ((5, 2),)),
             ("classify", "classify", ()), ("obb", "obb", ()), ("semseg", "semseg", ()), ("depth", "depth", ()))
    return {name: write_task_model(run.model, folder / f"{name}.folo", task, *extra) for name, task, extra in specs}


def same_picture(folder: Path, rgb: bytes, width: int, height: int) -> List[Tuple[str, Any, bool]]:
    """A picture in every form that ``predict`` takes: what it is, the source, and its ``bgr``. The file goes to ``folder``."""
    import folo
    write_rgb_png(folder / "a.png", rgb, width, height)
    bgr = bytearray(rgb); bgr[0::3], bgr[2::3] = rgb[2::3], rgb[0::3]
    row = width * 3; padded = pad_rows(bytes(bgr), row, height, row + 5)
    found: List[Tuple[str, Any, bool]] = [
        ("file", folder / "a.png", False), ("rgb", (rgb, width, height), False), ("bgr", (bytes(bgr), width, height), True),
        ("padded bgr", folo.ImageInput(padded, width, height, stride_bytes=row + 5, bgr=True), False),
    ]
    if (np := optional_import("numpy")) is not None:
        array_ = np.frombuffer(rgb, np.uint8).reshape(height, width, 3)
        wide = np.zeros((height, width + 3, 3), np.uint8); wide[:, 1:-2] = array_[..., ::-1]
        found += [("array", array_, False), ("bgr crop", wide[:, 1:-2], True)]
    if (Image := optional_import("PIL.Image")) is not None:
        found.append(("pillow", Image.frombytes("RGB", (width, height), rgb), False))
    return found


def write_folo_header(
    path: Path, classes: Sequence[str] = ("cat", "dog"), imgsz: int = 64, task: Optional[str] = None, arch: Optional[str] = None,
    *, config: Optional[Dict[str, Any]] = None, metadata: Optional[Dict[str, str]] = None,
) -> Path:
    """Writes a ``.folo`` file with metadata and no tensors: enough for whatever only plans or passes the file on."""
    if metadata is None:
        if task is not None:  # Other tasks keep these in their config.
            metadata = {"folo.format": "1", "folo.task": task, "folo.config": json.dumps({"classes": list(classes), "imgsz": imgsz, **(config or {})})}
        else:
            metadata = {"folo.format": "1", "folo.classes": json.dumps(list(classes)), "folo.imgsz": str(imgsz)}
            if config is not None: metadata["folo.config"] = json.dumps(config)
        if arch is not None: metadata["folo.arch"] = arch
    header = json.dumps({"__metadata__": metadata}).encode()
    path.write_bytes(struct.pack("<Q", len(header)) + header)
    return path


def task_folo(tc: unittest.TestCase, task: str) -> Any:
    """Creates a ``folo.Folo`` pointing at a header-only ``.folo`` file for ``task``, closed on cleanup."""
    import folo
    model = folo.Folo(write_folo_header(temp_dir(tc, "task-model") / "m.folo", task=task), device="cpu")
    tc.addCleanup(model.close); return model


def scripted_task(tc: unittest.TestCase, kind: Any, task: str, result: Any, classes: Sequence[str]) -> Tuple[Any, mock.Mock]:
    """A ``Folo`` whose task model is not loaded, and the mock that answers for its ``predict``."""
    import folo
    network = object.__new__(kind)
    folo._ffi._NativeHandle.__init__(network, None, kind.__name__, lambda handle: None)  # type: ignore[arg-type,attr-defined]
    network._handle, network._info = ctypes.c_void_p(1), folo.DetectorInfo.from_dict({"task": task, "classes": list(classes)})
    model = task_folo(tc, task); model._detector = network
    return model, start_patch(tc, mock.patch.object(kind, "predict", return_value=result))


def assert_plan_matches_export(
    tc: unittest.TestCase, model: Any, out: Path, options_list: Iterable[Dict[str, Any]], *, imgsz: Optional[int] = None,
) -> None:
    """Asserts ``_Request.expected_specs()`` matches the actual exported ONNX tensor specs for every option set."""
    from folo import _serving, export_formats
    shapes = lambda specs: [[(t.name, t.dtype, [d if isinstance(d, int) else None for d in t.shape]) for t in side] for side in specs]
    for options in options_list:
        with tc.subTest(model.weights, **options):
            settings: Dict[str, Any] = {"half": False, "int8": False, "dynamic": False, "dynamic_batch": False, "imgsz": imgsz, "batch": None, **options}
            decode = {"decode": settings.pop("decode")} if "decode" in settings else {}
            request = export_formats._Request(model.weights, "onnx", None, options=decode, **settings)
            tc.assertEqual(shapes(request.expected_specs()), shapes(_serving.tensor_specs(model.export("onnx", out, **options).raw_json)))


class RealTaskTestBase(unittest.TestCase):
    """Shared setup for real task-model tests built on the tiny synthetic detector."""
    WIDTH, HEIGHT = 96, 64

    def setUp(self) -> None:
        if (models := task_models()) is None: self.skipTest("no built folo program")
        self.models, self.detector = models, synthetic_run().model  # type: ignore[union-attr]
        self.rgb, self.tmp = synthetic_rgb_bytes(self.WIDTH, self.HEIGHT), temp_dir(self, "task-image")
        self.frame, self.sources = (self.rgb, self.WIDTH, self.HEIGHT), same_picture(self.tmp, self.rgb, self.WIDTH, self.HEIGHT)

    def check_sources(self, model: Any, want: Any, extract: Callable[[Any], Any], **options: Any) -> None:
        for name, source, bgr in self.sources:
            with self.subTest(name): self.assertEqual(extract(model(source, bgr=bgr, **options)), want)


def write_program(path: Path, body: str) -> Path:
    """Writes an executable Python script that stands in for an external program."""
    if sys.platform == "win32":  # It has no shebang lines, but finds and runs `name.cmd` when asked for `name`.
        path.with_name(f"{path.name}.stub").write_text(body, encoding="utf-8")
        path = path.with_name(f"{path.name}.cmd")
        path.write_text(f'@"{sys.executable}" "%~dp0%~n0.stub" %*\n', encoding="utf-8")
        return path
    path.write_text(f"#!{sys.executable}\n{body}", encoding="utf-8"); path.chmod(0o755); return path


def tracked_from(tracks: Any, given: Sequence[Any], *, plain: bool = False) -> Any:
    """These tracks as if ``Tracker.update`` had returned them for ``given``, or for a ``PredictionResult`` with these boxes."""
    from folo.tracker import _pack_detection
    packed = [_pack_detection(item, {}) for item in given]
    tracks._remember(None if plain else given, packed, b"".join(packed)); return tracks
