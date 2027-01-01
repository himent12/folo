"""Runs exported models in their own runtime (ONNX Runtime, OpenVINO or TensorRT) behind the interface of the detector.

Resizing, box selection and scoring follow FOLO's own code, so that an exported model and the ``.folo`` file it came from
differ only by what the other runtime computes. This module needs NumPy, and a runtime is imported when a model uses it.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import sys
import threading
import time
import warnings
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, NamedTuple, Optional, Sequence, Set, Tuple, Union

from ._converters import load_package
from ._ffi import DEFAULT_PRESET, PathLike, _is_strict_int, _require_bool, get_lib
from ._images import FileImageSource, normalize_source, runs_no_user_code
from ._weights import engine_card, exported_format
from .errors import (
    FoloAbiMismatchError, FoloDeviceNotFoundError, FoloError, FoloInvalidImageError, FoloIoError, FoloLibraryNotFoundError,
    FoloMissingToolError, FoloNotSupportedError, FoloStatus, _invalid_config, _status_error,
)
from .types import DetectionBox, DetectorInfo, EffectiveInference, PredictionResult, Timing

try:
    import numpy as np
except ImportError as _exc:
    raise FoloMissingToolError("running an exported model needs NumPy: pip install numpy", code="missing_tool") from _exc

from ._balanced import Balanced, Fit
from ._canvas import MAX_SIDE, STRIDE, check_side
from ._letterbox import Letterbox
from ._select import IOU_ALPHA, Detections, Rules, decode, suppress, take_best, take_rows

Names = Union[Sequence[str], Mapping[int, str]]

_INV_255 = np.float32(1 / 255)
_DEVICE = re.compile(r"auto|cpu|gpu(?::(\d+))?")
# Options of the detector that need more than the outputs of an exported graph, with the values that ask for nothing.
_NATIVE_ONLY: Dict[str, Tuple[Any, ...]] = {
    "fusion": ("none",), "score": ("none",), "nms_kind": ("standard",), "refine_edges": (False,), "fusion_iou": (),
    "nms_sigma": (), "iou_alpha": (), "iou_rank_blend": (),
}


# The outputs of FOLO's ONNX export that are read here, each with one entry per image.
_OUTPUTS = ("detections", "box_raw", "cls_raw", "iou_raw")


class Card(NamedTuple):
    """What an exported file says about its model."""

    names: Tuple[str, ...] = ()
    arch: str = ""
    #: 0 when the file does not say.
    imgsz: int = 0
    #: ``raw``, ``decoded`` (boxes and scores of every place) or ``end2end`` (final boxes). Empty when the file does not say.
    outputs: str = ""
    #: ``o2m`` or ``o2o``, the head that the graph was exported with. Empty when the file does not say.
    head: str = ""
    #: What raw outputs are decoded with, or None when the file does not say.
    strides: Optional[Tuple[int, ...]] = None
    margin: Optional[int] = None
    #: The names of the outputs in the file, and the tensors of FOLO's ONNX export that they are.
    tensors: Mapping[str, str] = {}
    quality_alpha: float = 0.0
    fit: Fit = Fit()
    metadata: Mapping[str, Any] = {}


class Session(NamedTuple):
    """A loaded model of one runtime."""

    runtime: str
    device: str
    #: ``(batch, channels, height, width)``, with None for a size that is open.
    shape: Tuple[Optional[int], ...]
    dtype: Any
    card: Card
    run: Any
    close: Any


def _bad_model(path: Path, why: str) -> FoloError:
    return _status_error(FoloStatus.INVALID_WEIGHTS, f"{path} {why}")


def _closed() -> FoloError:
    return _status_error(FoloStatus.INVALID_HANDLE, "the exported model has been closed")


def _runtime(module: str, install: str, what: str) -> Any:
    try:
        return load_package(module)
    except ImportError as exc:
        raise FoloMissingToolError(f"running {what} needs {install.split()[-1]}: {install} ({exc})", code="missing_tool") from exc


def _gpu_number(device: str) -> Optional[int]:
    """The number in ``gpu:N``, 0 for ``gpu``, and None for the processor or ``auto``."""
    if not isinstance(device, str) or (match := _DEVICE.fullmatch(device.strip().lower())) is None:
        raise _invalid_config(f"device must be auto, cpu or gpu:N, got {device!r}")
    return int(match[1] or 0) if device.strip().lower().startswith("gpu") else None


def _names_of(raw: Any) -> Tuple[str, ...]:
    """Class names from a list, or from a mapping by class id."""
    if isinstance(raw, Mapping):
        by_id = {int(k): str(v) for k, v in raw.items()}
        return tuple(by_id.get(i, str(i)) for i in range(max(by_id, default=-1) + 1))
    if isinstance(raw, (str, bytes)):
        raise ValueError(f"expected a list of class names, got {raw!r}")
    return tuple(map(str, raw))


# --- Model cards ----------------------------------------------------------------------------------------------------

def _whole(values: Any, what: str, least: int = 1) -> Tuple[int, ...]:
    """A list of whole numbers in a card."""
    if not isinstance(values, list) or not values or not all(_is_strict_int(v) and v >= least for v in values):
        raise ValueError(f"{what} is {values!r}")
    return tuple(values)


def _card(names: Any, arch: Any, sizes: Any, head: str, raw: bool, strides: Any, margin: Any, **more: Any) -> Card:
    """A card whose values fit together. Raises ``ValueError`` or ``TypeError`` for others."""
    if head not in ("", "o2m", "o2o"):
        raise ValueError(f"the head is {head!r}")
    # Early exports with open sizes wrote 1 for them.
    if (imgsz := max(_whole(sizes, "the input size"))) < STRIDE:
        imgsz = 0
    if imgsz % STRIDE or imgsz > MAX_SIDE:
        raise ValueError(f"the input size is {imgsz}")
    return Card(
        _names_of(names), str(arch), imgsz, "raw" if raw else "end2end" if head == "o2o" else "decoded", head,
        _whole(strides, "strides") if strides is not None else None,
        _whole([margin], "dfl_margin", 0)[0] if margin is not None else None, **more,
    )


def _file_card(path: Path) -> Card:
    """The card that :meth:`folo.Folo.export` writes for a format whose own files do not describe the model."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if (task := data.get("task", "detect")) != "detect":
            raise _status_error(FoloStatus.NOT_SUPPORTED, f"{path} describes a {task} model: only detection models run here")
        tensors = {str(output["name"]): str(output["tensor"]) for output in data["outputs"]}
        final = _require_bool(data["end_to_end"], name="end_to_end")
        size = data.get("imgsz")
        fit = Fit()
        if "reg_max" in data:  # Earlier exports did not write it.
            fit = Fit(
                _whole([data["reg_max"]], "reg_max", 0)[0], _require_bool(data["coco_fit"], name="coco_fit"),
                _require_bool(data["iou_head"], name="iou_head"),
            )
        return _card(
            data["names"], data.get("arch", ""), [size] if size is not None else data["shape"][2:],
            "o2o" if final else str(data.get("head", "")), "box_raw" in tensors.values(), data.get("strides"), data.get("dfl_margin"),
            tensors=tensors, fit=fit, metadata=data,
        )
    except FoloNotSupportedError:
        raise
    except (ValueError, LookupError, TypeError, AttributeError, FoloError) as exc:
        raise _bad_model(path, f"is not the model card of a FOLO export: {exc!r}") from exc


# --- ONNX Runtime ---------------------------------------------------------------------------------------------------

# The first one that is there runs a model on `gpu`. CUDA and ROCm are told which card to use by number, as is DirectML.
_ONNX_GPU = ("CUDAExecutionProvider", "ROCMExecutionProvider", "MIGraphXExecutionProvider", "DmlExecutionProvider")


def _onnx_card(path: Path, metadata: Mapping[str, str]) -> Card:
    if (task := metadata.get("folo.task", "detect")) != "detect":
        raise _status_error(FoloStatus.NOT_SUPPORTED, f"{path} is a {task} model: only detection models run here")
    if "folo.onnx.head" not in metadata:
        raise _bad_model(path, "was not exported by FOLO: its metadata does not describe the outputs")
    try:
        config = json.loads(metadata.get("folo.config", "null"))
        return _card(
            json.loads(metadata.get("folo.classes", "[]")), metadata.get("folo.arch", ""),
            json.loads(metadata.get("folo.onnx.imgsz", "[1]")), metadata["folo.onnx.head"], metadata.get("folo.onnx.outputs") == "raw",
            json.loads(metadata.get("folo.onnx.strides", "null")), config.get("dfl_margin", 0) if config is not None else None,
            quality_alpha=float(metadata.get("folo.onnx.iou_fusion_alpha", 0.0)), fit=Fit.read(metadata), metadata=dict(metadata),
        )
    except (ValueError, TypeError, AttributeError) as exc:
        raise _bad_model(path, f"has metadata that no FOLO export writes: {exc}") from exc


def _only_input(path: Path, inputs: Sequence[Any]) -> Any:
    if len(inputs) != 1:
        raise _bad_model(path, f"has {len(inputs)} inputs, not one image")
    return inputs[0]


def _allowed_cpus() -> Set[int]:
    """The processors that this process may use. Only Linux can say that it is not all of them, and a sandbox can forbid to ask."""
    if sys.platform == "linux":
        with contextlib.suppress(OSError):
            return os.sched_getaffinity(0)
    return set(range(os.cpu_count() or 1))


def _quota(listing: Path = Path("/proc/self/cgroup"), mount: Path = Path("/sys/fs/cgroup")) -> Optional[int]:
    """How many cores the CPU quota of a container leaves (cgroup v2), or None without one. As in Rust's standard library,
    the quotas of the groups above count too, and a part of a core is not counted."""
    found = []
    with contextlib.suppress(OSError, ValueError, StopIteration):
        # The name of a group can hold any bytes, also some that other functions take for the end of a line.
        group = next(line[3:] for line in os.fsdecode(listing.read_bytes()).split("\n") if line.startswith("0::"))
        folder = mount / group.lstrip("/")
        for folder in (folder, *folder.parents) if (folder / "cgroup.controllers").exists() else ():
            if folder != mount and mount not in folder.parents:
                break
            with contextlib.suppress(OSError, ValueError):  # Without a limit the file says "max".
                limit, period = map(int, (folder / "cpu.max").read_bytes().split()[:2])
                if limit >= 0 and period > 0:
                    found.append(limit // period)
    return min(found, default=None)


def _own_threads() -> int:
    """How many threads FOLO's own engine uses here."""
    if re.fullmatch(r"\+?[0-9]{1,20}", given := os.environ.get("RAYON_NUM_THREADS", "")) and 0 < int(given) < 2**64:
        return int(given)
    cpus, quota = len(_allowed_cpus()), _quota()
    return max(1, cpus if quota is None else min(cpus, quota))


def _cores(cpus: Optional[Set[int]], folder: Path = Path("/sys/devices/system/cpu")) -> int:
    """How many cores these processors belong to, or with None all that are switched on. Two processors can share a core.
    Only Linux says which. Elsewhere this is the number of processors."""
    names = ["cpu[0-9]*"] if cpus is None else [f"cpu{i}" for i in cpus]
    with contextlib.suppress(OSError):
        if found := {path.read_bytes() for name in names for path in folder.glob(f"{name}/topology/thread_siblings_list")}:
            return len(found)
    return (os.cpu_count() or 1) if cpus is None else len(cpus)


def _thread_limit(cpus: Optional[Set[int]]) -> Optional[int]:
    """The number of threads for a runtime that starts one for each core of ``cpus`` (None: of the computer), or None if
    that is right already.

    A runtime does not see a quota, and ONNX Runtime not even which processors it may use. Threads that outnumber the
    cores of the process wait for each other, which makes a model several times slower.
    """
    return own if (own := _own_threads()) < _cores(cpus) else None


def _open_onnx(path: Path, device: str) -> Session:
    ort = _runtime("onnxruntime", "pip install onnxruntime", "an ONNX model")
    number, wanted = _gpu_number(device), device.strip().lower()
    able = [name for name in _ONNX_GPU if name in ort.get_available_providers()] if wanted != "cpu" else []
    if number is not None and not able:
        raise _no_device(device, "this onnxruntime has no GPU support: pip install onnxruntime-gpu")
    providers: List[Any] = [(able[0], {"device_id": str(number or 0)})] if able else []
    options = ort.SessionOptions()
    options.log_severity_level = 3
    # Also for a GPU: without the vendor's libraries the session falls back to the processor.
    if threads := _thread_limit(None):
        options.intra_op_num_threads = threads
    session = ort.InferenceSession(str(path), options, providers=[*providers, "CPUExecutionProvider"])
    # Without the vendor's libraries it falls back to the processor and only logs that.
    on_gpu = session.get_providers()[0] != "CPUExecutionProvider"
    if number is not None and not on_gpu:
        raise _no_device(device, f"ONNX Runtime could not start {able[0]}: check the driver and its libraries")
    card = _onnx_card(path, session.get_modelmeta().custom_metadata_map)
    image, names = _only_input(path, session.get_inputs()), [output.name for output in session.get_outputs()]

    def run(batch: Any) -> Dict[str, Any]:
        return dict(zip(names, session.run(None, {image.name: batch})))

    shape = tuple(size if isinstance(size, int) else None for size in image.shape)
    dtype = np.float16 if image.type == "tensor(float16)" else np.float32
    return Session("onnxruntime", f"gpu:{number or 0}" if on_gpu else "cpu", shape, dtype, card, run, lambda: None)


# --- OpenVINO -------------------------------------------------------------------------------------------------------

def _network(folder: Path) -> Path:
    """The network in a folder, which may hold other files too."""
    found = sorted(folder.glob("*.xml"))
    if (own := folder / "model.xml") in found or len(found) == 1:  # The name that `Folo.export` gives it.
        return own if own in found else found[0]
    raise _invalid_config(f"{folder} has several networks: pass one of {', '.join(path.name for path in found)}")


def _openvino_fit(graph: Any) -> Fit:
    """From the metadata of the ONNX file that the network was converted from, for folders whose card is from an earlier export."""
    found = {}
    for name in ("folo.config", "folo.onnx.reg_max", "folo.onnx.iou_head", "folo.coco_fit"):
        if graph.has_rt_info(["framework", name]):
            found[name] = str(graph.get_rt_info(["framework", name]).value)
    return Fit.read(found)


def _open_openvino(path: Path, device: str) -> Session:
    ov = _runtime("openvino", "pip install openvino", "an OpenVINO model")
    folder = path if path.is_dir() else path.parent
    network = path if path.is_file() else _network(folder)
    if not (about := folder / "metadata.json").is_file():
        raise _bad_model(folder, "has no metadata.json: export it again with Folo.export('openvino')")
    card, number, core = _file_card(about), _gpu_number(device), ov.Core()
    gpus = [name for name in core.available_devices if name.split(".")[0] == "GPU"]
    if number is not None and number >= len(gpus):
        raise _no_device(device, f"OpenVINO found {len(gpus)} GPUs")
    on_gpu = bool(gpus) and device.strip().lower() != "cpu"
    # A processor with bfloat16 would use it, which moves scores.
    config: Dict[str, Any] = {"PERFORMANCE_HINT": "LATENCY", **({} if on_gpu else {"INFERENCE_PRECISION_HINT": "f32"})}
    if not on_gpu and (threads := _thread_limit(_allowed_cpus())):
        config["INFERENCE_NUM_THREADS"] = threads
    graph = core.read_model(str(network))
    if card.fit.reg_max is None:
        card = card._replace(fit=_openvino_fit(graph))
    compiled = core.compile_model(graph, gpus[number or 0] if on_gpu else "CPU", config)
    image = _only_input(network, compiled.inputs)
    names = [output.get_any_name() for output in compiled.outputs]
    request, lock = compiled.create_infer_request(), threading.Lock()

    def run(batch: Any) -> Dict[str, Any]:
        with lock:  # The outputs belong to the request until they are copied.
            request.infer({0: batch})
            return {name: request.get_output_tensor(i).data.copy() for i, name in enumerate(names)}

    shape = tuple(None if size.is_dynamic else size.get_length() for size in image.get_partial_shape())
    dtype = np.dtype(image.get_element_type().to_dtype()).type
    return Session("openvino", f"gpu:{number or 0}" if on_gpu else "cpu", shape, dtype, card, run, lambda: None)


# --- TensorRT -------------------------------------------------------------------------------------------------------

def _open_tensorrt(path: Path, device: str) -> Session:
    _runtime("tensorrt", "pip install tensorrt", "a TensorRT engine")
    # NVIDIA's own helper, which moves the tensors to the GPU and back.
    common = _runtime("polygraphy.backend.common", "pip install polygraphy", "a TensorRT engine")
    trt = _runtime("polygraphy.backend.trt", "pip install polygraphy", "a TensorRT engine")
    if _gpu_number(device) not in (None, 0) or device.strip().lower() == "cpu":
        raise _no_device(device, "a TensorRT engine runs on the first GPU: pick another one with CUDA_VISIBLE_DEVICES")
    about = engine_card(path)
    card = _file_card(about) if about.is_file() else Card()
    runner = trt.TrtRunner(trt.EngineFromBytes(common.BytesFromPath(str(path))))
    runner.activate()
    lock, active = threading.Lock(), [True]

    def run(batch: Any) -> Dict[str, Any]:
        with lock:  # The outputs are only valid until the next call.
            if not active:
                raise _closed()
            return {key: np.array(value) for key, value in runner.infer({name: batch}).items()}

    def close() -> None:
        with lock:  # Another thread may be using the engine.
            if active:
                active.clear()
                runner.deactivate()

    try:
        name, (kind, sizes) = _only_input(path, list(runner.get_input_metadata(use_numpy_dtypes=False).items()))
        shape = tuple(size if isinstance(size, int) and size > 0 else None for size in sizes)
        return Session("tensorrt", "gpu:0", shape, np.dtype(kind.numpy()).type, card, run, close)
    except BaseException:
        close()
        raise


def _no_device(device: str, why: str) -> FoloDeviceNotFoundError:
    return FoloDeviceNotFoundError(f"device {device} is not available: {why}", status=FoloStatus.DEVICE_NOT_FOUND, code="device_not_found")


_OPENERS = {
    "onnx": ("ONNX Runtime", _open_onnx), "openvino": ("OpenVINO", _open_openvino),
    "tensorrt": ("TensorRT, which runs an engine only on the kind of GPU it was built on", _open_tensorrt),
}


# --- The detector ---------------------------------------------------------------------------------------------------

def _places(height: int, width: int, strides: Sequence[int] = (8, 16, 32)) -> int:
    """The number of places where a detector looks for an object."""
    return sum(-(-height // stride) * -(-width // stride) for stride in strides)


def _pixels(source: Any, bgr: bool, borrow: bool = True) -> Tuple[Any, Any]:
    """An image as an RGB ``(height, width, 3)`` array, and what must stay alive while the array is used."""
    if isinstance(normalized := normalize_source(source, bgr=bgr), FileImageSource):
        from ._draw import open_rgb

        try:
            return np.asarray(open_rgb(normalized.path)), None
        except FoloError:
            raise
        except Exception as exc:  # Pillow raises many kinds of errors for a broken file.
            if isinstance(exc, OSError) and exc.errno is not None:
                raise FoloIoError(f"cannot read {normalized.path}: {exc.strerror}", status=FoloStatus.IO, code="io_error") from exc
            raise FoloInvalidImageError(
                f"cannot decode {normalized.path}: {exc}", status=FoloStatus.INVALID_IMAGE, code="invalid_image",
            ) from exc
    import ctypes

    size = (normalized.height, normalized.width, normalized.channels)
    memory = (ctypes.c_uint8 * normalized.data_len).from_address(normalized.ptr)
    stride = normalized.stride_bytes or normalized.width * normalized.channels
    view = np.ndarray(size, np.uint8, buffer=memory, strides=(stride, normalized.channels, 1))
    rgb = view[..., 2::-1] if normalized.bgr else view[..., :3]
    return (rgb, normalized) if borrow else (rgb.copy(), None)


def _fraction(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.floating)) or not 0.0 <= value <= 1.0:
        raise _invalid_config(f"{name} must be a number in 0..=1, got {value!r}")
    return float(value)


def _given_fraction(value: Any, name: str) -> Optional[float]:
    return None if value is None else _fraction(value, name)


class ExportedDetector:
    """An exported model with the interface of :class:`folo.Detector`. :class:`folo.Folo` opens one for such a file.

    It keeps every box that FOLO's ``fast`` preset keeps, unless you pass ``preset="balanced"``. That fuses boxes, and for
    models fitted to COCO it also scores them again, both in FOLO's library and without the distribution of each side of a box,
    which an export does not give. ``effective`` of a result says what ran. ``accurate`` needs the picture too and is refused.
    """

    def __init__(
        self, path: PathLike, device: str = "auto", *, imgsz: Optional[int] = None, names: Optional[Names] = None,
        lib: Optional[PathLike] = None,
    ) -> None:
        """Opens ``path``: an ``.onnx`` file, a folder with OpenVINO IR, or a TensorRT ``.engine``.

        ``names`` are the class names. What :meth:`folo.Folo.export` writes has them, for an engine in the ``.metadata.json``
        next to it. An engine from another tool needs them here. ``lib`` is FOLO's library, which only ``balanced`` uses.
        """
        self.path, self._lib = Path(path), lib
        if (kind := exported_format(self.path)) is None:
            raise _bad_model(self.path, "is not an ONNX file, an OpenVINO folder or a TensorRT engine")
        if not self.path.exists():
            raise FoloIoError(f"{self.path} does not exist", status=FoloStatus.IO, code="io_error")
        self.format = kind
        title, opener = _OPENERS[kind]
        try:
            self._session: Optional[Session] = opener(self.path, device)
        except (FoloError, MemoryError):
            raise
        except Exception as exc:  # The errors of the runtimes share no base class.
            raise _bad_model(self.path, f"cannot be opened by {title}: {exc}") from exc
        try:
            self._setup(self._session, imgsz, names)
        except BaseException:
            self.close()
            raise

    def _setup(self, session: Session, imgsz: Optional[int], names: Optional[Names]) -> None:
        card, shape = session.card, session.shape
        if len(shape) != 4 or shape[1] != 3 or (shape[2] is None) != (shape[3] is None):
            raise _bad_model(self.path, f"has an input of shape {shape}, not (batch, 3, height, width)")
        self._batch = shape[0]
        self._fixed = (shape[3], shape[2]) if shape[2] is not None and shape[3] is not None else None
        self._imgsz, self._strides = card.imgsz or 640, card.strides or (8, 16, 32)
        self._imgsz = self._side(imgsz) if imgsz is not None else max(self._fixed) if self._fixed else self._imgsz
        try:
            given = _names_of(names) if names is not None else ()
        except (TypeError, ValueError) as exc:
            raise _invalid_config(f"names must be a list, or a mapping by class id: {exc}") from exc
        if given and card.names and len(given) != len(card.names):
            raise _invalid_config(f"names has {len(given)} entries, but {self.path} has {len(card.names)} classes")
        # One small run says what the outputs are, and warms the runtime up.
        width, height = self._fixed or (STRIDE * 2, STRIDE * 2)
        outputs = self._run(session, np.zeros((self._batch or 1, 3, height, width), session.dtype))
        self._kind, count = self._layout(outputs, card, len(given or card.names), _places(height, width))
        self._classes = given or card.names or tuple(map(str, range(count)))
        if not self._classes:
            raise _invalid_config(f"{self.path} does not hold its class names: pass names=")
        if self._kind != "end2end" and len(self._classes) != count:
            raise _invalid_config(f"{self.path} has {count} classes, but {len(self._classes)} names")
        self._check(outputs, height, width)
        self._head = card.head or ("o2o" if self._kind == "end2end" else "o2m")
        # An engine with an older card shows its IoU head only by this output. All exports with one use the same weight,
        # and only the metadata of a decoded ONNX graph names it.
        self._fit = fit = card.fit._replace(iou_head=card.fit.iou_head or "iou_raw" in outputs or card.quality_alpha > 0)
        self._iou_alpha = card.quality_alpha or (IOU_ALPHA if fit.iou_head else 0.0)
        precision = "f16" if session.dtype is np.float16 else "f32"
        # Names that the caller gives, such as translated ones, do not change what the model was trained on.
        self._trained_on = card.names or self._classes
        profile = fit.profile(self._head, self._trained_on, self._strides)
        self._info = DetectorInfo(
            arch=card.arch, family=card.arch.split("-")[0], scale=card.arch.split("-")[-1] if "-" in card.arch else "",
            task="detect", device=session.device, adapter=None, precision=precision, precision_fallback=None,
            tensor_cores=False, tensor_cores_status=None, imgsz=self._imgsz, model_imgsz=card.imgsz or self._imgsz,
            in_channels=3, num_classes=len(self._classes), classes=self._classes,
            head_mode=self._head, has_o2o=self._head == "o2o", has_iou_head=fit.iou_head,
            coco_fit=fit.coco_fit, checkpoint_profile=profile,
            is_int8=False, raw_json={"runtime": session.runtime, "format": self.format, **card.metadata},
        )

    def _run(self, session: Session, batch: Any) -> Dict[str, Any]:
        """The outputs of the graph, under the names that they have in FOLO's ONNX export."""
        try:
            outputs = session.run(batch)
        except (FoloError, MemoryError):
            raise
        except Exception as exc:
            raise _status_error(FoloStatus.INTERNAL, f"{session.runtime} could not run {self.path}: {exc}") from exc
        named = {session.card.tensors.get(name, name): value for name, value in outputs.items()}
        for name in _OUTPUTS:
            if name in named and (named[name].ndim != 3 or len(named[name]) != len(batch)):
                raise _bad_model(self.path, f"gave `{name}` with the shape {named[name].shape} for {len(batch)} images")
        return named

    def _layout(self, outputs: Dict[str, Any], card: Card, names: int, places: int) -> Tuple[str, int]:
        """What the graph gives, as in :attr:`Card.outputs`, and the number of its classes, or 0 if the outputs do not tell."""
        raw = {"box_raw", "cls_raw"} <= set(outputs)
        if not raw and "detections" not in outputs:
            raise _bad_model(self.path, f"has the outputs {', '.join(outputs)}, which are not those of a FOLO detector")
        if card.outputs and raw != (card.outputs == "raw"):
            raise _bad_model(self.path, f"has the outputs {', '.join(outputs)}, but says that they are {card.outputs}")
        if raw:
            if card.strides is None or card.margin is None or not card.head:
                raise _bad_model(self.path, "has raw outputs and does not say how to decode them: export it again with Folo.export()")
            return "raw", outputs["cls_raw"].shape[1]
        kind = card.outputs or self._guess(outputs["detections"], names, places)
        return kind, 0 if kind == "end2end" else outputs["detections"].shape[2] - 4

    def _guess(self, rows: Any, names: int, places: int) -> str:
        """Tells final boxes (corners, score and class id) from the scores of two classes, for an engine without a card."""
        if rows.shape[2] != 6:
            return "decoded"
        if rows.shape[1] != places or names not in (0, 2):
            return "end2end"
        if (rows[..., 5] % 1 == 0).all():
            raise _bad_model(
                self.path, "has six columns, which can be final boxes or the scores of two classes: build it with Folo.export('tensorrt'), "
                f"which writes that to {engine_card(self.path).name}",
            )
        return "decoded"

    def _check(self, outputs: Dict[str, Any], height: int, width: int) -> None:
        """Refuses outputs that do not fit the model, which would give wrong boxes instead of an error."""
        places, classes = _places(height, width, self._strides), len(self._classes)
        if self._kind == "raw":
            sides = outputs["box_raw"].shape[1]
            want = {"box_raw": (max(8, sides - sides % 4), places), "cls_raw": (classes, places), "iou_raw": (1, places)}
        else:
            rows = outputs["detections"]
            want = {"detections": (places, 4 + classes) if self._kind == "decoded" else (rows.shape[1], 6)}
        for name, size in want.items():
            if name in outputs and outputs[name].shape[1:] != size:
                raise _bad_model(self.path, f"gives `{name}` with the size {outputs[name].shape[1:]} for an image, not {size}")
        if self._kind == "end2end":
            ids = rows[..., 5]
            if not ((ids >= 0) & (ids < classes) & (ids % 1 == 0)).all():
                raise _bad_model(self.path, f"gives class ids that are not those of its {classes} classes")

    # --- State ------------------------------------------------------------------------------------------------------

    @property
    def info(self) -> DetectorInfo:
        """What the file says about its model, and the device that runs it."""
        return self._info

    @property
    def classes(self) -> Tuple[str, ...]:
        """Class names by class id."""
        return self._classes

    @property
    def runtime(self) -> str:
        """The package that runs the model: ``onnxruntime``, ``openvino`` or ``tensorrt``."""
        return str(self._info.raw_json["runtime"])

    @property
    def batch(self) -> Optional[int]:
        """The number of images the graph takes at once, or None when it takes any number."""
        return self._batch

    def close(self) -> None:
        """Frees the model. Safe to call twice."""
        session, self._session = self._session, None
        if session is not None:
            session.close()

    def __enter__(self) -> ExportedDetector:
        self._open()
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def _open(self) -> Session:
        if (session := self._session) is None:
            raise _closed()
        return session

    # --- Prediction -------------------------------------------------------------------------------------------------

    def __call__(self, source: Any, **options: Any) -> PredictionResult:
        """Shorthand for :meth:`predict`."""
        return self.predict(source, **options)

    def predict(self, source: Any, *, bgr: bool = False, **options: Any) -> PredictionResult:
        """Finds objects in one image. ``options`` are those of :meth:`predict_batch`."""
        return self.predict_batch((source,), bgr=bgr, **options)[0]

    def predict_batch(
        self, sources: Iterable[Any], *, preset: Optional[str] = DEFAULT_PRESET, conf: Optional[float] = None,
        iou: Optional[float] = None, imgsz: Optional[int] = None, max_det: Optional[int] = None, rect: Optional[bool] = None,
        head: Optional[str] = None, multi_label: Optional[bool] = None,
        per_class_conf: Optional[Mapping[Union[int, str], float]] = None, conf_inclusive: bool = False,
        detailed_timing: bool = False, bgr: bool = False, **native: Any,
    ) -> List[PredictionResult]:
        """Finds objects in several images, with the meaning that these options have in :meth:`folo.Detector.predict`.

        A graph of a fixed size always sees its whole canvas. One with open sizes trims the padding unless ``rect=False``.
        Without ``preset`` it runs as ``fast``.
        """
        session = self._open()
        if isinstance(sources, (str, bytes, bytearray, memoryview, os.PathLike)):
            raise _invalid_config("predict_batch expects an iterable of image sources: use predict() for a single image")
        for name, value in (("bgr", bgr), ("conf_inclusive", conf_inclusive), ("detailed_timing", detailed_timing)):
            _require_bool(value, name=name)
        self._check_preset(preset, head, native)
        conf, iou = _given_fraction(conf, "conf"), _given_fraction(iou, "iou")
        rules = Rules(
            self._thresholds(0.25 if conf is None else conf, per_class_conf),
            0.7 if iou is None else iou, _count(max_det, 300, "max_det"),
            _require_bool(multi_label if multi_label is not None else False, name="multi_label"), conf_inclusive,
        )
        balanced, notes = self._balanced(
            preset, conf=conf, iou=iou, max_det=max_det, multi_label=multi_label, conf_inclusive=conf_inclusive,
            per_class_conf={int(k): float(v) for k, v in per_class_conf.items()} if per_class_conf else None,
            fusion=native.get("fusion"), score=native.get("score"),
        )
        side, trim = self._side(imgsz) if imgsz is not None else self._imgsz, self._trims(rect)
        effective = EffectiveInference(
            preset="fast" if preset is not None else None, task="predict", checkpoint_profile=self._info.checkpoint_profile,
            imgsz=side, rect=trim,
            conf=0.25 if conf is None else conf, iou=rules.iou, max_det=rules.max_det, multi_label=rules.multi_label,
            head=self._head, fusion="none", fusion_iou=0.0, score="none", nms_kind="standard", nms_sigma=None,
            iou_alpha=self._iou_alpha, refine_edges=False,
            overrides=tuple(name for name, value in (
                ("imgsz", imgsz), ("rect", rect), ("conf", conf), ("iou", iou), ("max_det", max_det), ("multi_label", multi_label),
                ("fusion", native.get("fusion")), ("score", native.get("score")),
            ) if value is not None), notes=notes,
        )
        started = time.perf_counter()
        # A generator, or a source with code of its own, may reuse the memory of an earlier image.
        borrow = type(sources) in (list, tuple) and all(map(runs_no_user_code, sources))
        loaded = [_pixels(source, bgr, borrow) for source in sources]
        images = [pixels for pixels, _ in loaded]
        if not images:
            return []
        target = self._fixed or (side, side)
        sizes = [(image.shape[1], image.shape[0]) for image in images]
        fits = [Letterbox.fit(*size, target, rect=True) if trim else Letterbox.into(*size, target) for size in sizes]
        if trim and len({fit.out for fit in fits}) > 1:  # Images of one batch share a canvas.
            fits = [Letterbox.fit(*size, target) for size in sizes]
        found, spent = self._detect(session, images, fits, rules, balanced)
        if balanced is not None:
            effective = balanced.describe(effective)
        shares = [ms / len(images) for ms in spent]
        reading = (time.perf_counter() - started) * 1e3 / len(images) - sum(shares)
        timing = Timing(shares[0] + max(reading, 0.0), shares[1], shares[2], max(reading, 0.0) + sum(shares))
        return [
            PredictionResult(
                *fit.orig, self._boxes(fit.inverse(detections.boxes), detections), timing, session.device, self._info.precision, effective,
                class_names=self._classes,
            )
            for fit, detections in zip(fits, found)
        ]

    def _boxes(self, corners: Any, found: Detections) -> Tuple[DetectionBox, ...]:
        names = self._classes
        return tuple(
            DetectionBox(x1, y1, x2, y2, score, c, names[c] if c < len(names) else str(c))
            for (x1, y1, x2, y2), score, c in zip(corners.tolist(), found.scores.tolist(), found.classes.tolist())
        )

    def _detect(
        self, session: Session, images: Sequence[Any], fits: Sequence[Letterbox], rules: Rules, balanced: Optional[Balanced],
    ) -> Tuple[List[Detections], List[float]]:
        """The boxes of every image in canvas pixels, and the milliseconds of preparing, running and selecting them."""
        found: List[Detections] = []
        spent = [0.0, 0.0, 0.0]
        size = self._batch or len(images)
        for start in range(0, len(images), size):
            t0 = time.perf_counter()
            part = fits[start : start + size]
            width, height = part[0].out
            # A graph with a fixed batch gets empty images for the missing ones.
            batch = np.zeros((size if self._batch else len(part), 3, height, width), np.float32)
            for row, image, fit in zip(batch, images[start : start + size], part):
                np.multiply(fit.apply(image).transpose(2, 0, 1), _INV_255, out=row, dtype=np.float32)
            batch = batch.astype(session.dtype, copy=False)
            t1 = time.perf_counter()
            outputs = self._run(session, batch)
            t2 = time.perf_counter()
            self._check(outputs, height, width)
            found += self._select(outputs, len(part), (height, width), session.card, rules, balanced)
            for i, end in enumerate((t1 - t0, t2 - t1, time.perf_counter() - t2)):
                spent[i] += end * 1e3
        return found, spent

    def _select(
        self, outputs: Dict[str, Any], count: int, size: Tuple[int, int], card: Card, rules: Rules, balanced: Optional[Balanced],
    ) -> List[Detections]:
        if self._kind == "raw":
            boxes, scores = decode(
                outputs["box_raw"][:count], outputs["cls_raw"][:count], _head(outputs, count), size, self._strides, card.margin or 0,
            )
            if balanced is not None:
                return [balanced.choose(rows, size) for rows in np.concatenate((boxes, scores), axis=2)]
            choose = take_best if self._head == "o2o" else suppress
            return [choose(b, s, rules) for b, s in zip(boxes, scores)]
        rows = outputs["detections"][:count]
        if self._kind == "end2end":
            return [take_rows(image, rules) for image in rows]
        if balanced is not None:
            return [balanced.choose(image, size) for image in rows]
        rows = rows.astype(np.float32, copy=False)
        return [suppress(image[:, :4], image[:, 4:], rules) for image in rows]

    # --- Options ----------------------------------------------------------------------------------------------------

    def _check_preset(self, preset: Optional[str], head: Optional[str], native: Mapping[str, Any]) -> None:
        if preset not in (None, "fast", "balanced", "accurate"):
            raise _invalid_config(f"unknown preset {preset!r}: an exported model takes fast or balanced")
        for name, value in native.items():
            if name not in _NATIVE_ONLY:
                raise _invalid_config(f"`{name}` is not an option of an exported model")
            if value is not None and value not in _NATIVE_ONLY[name]:
                raise _invalid_config(f"`{name}` needs FOLO's own runtime: an exported graph does not have the outputs it uses")
        if preset == "accurate":
            raise _invalid_config("the accurate preset needs FOLO's own runtime: an exported model takes fast or balanced")
        if head is not None and head != self._head:
            raise _invalid_config(f"{self.path} was exported with the {self._head} head: export it again with head={head!r}")

    def _balanced(self, preset: Optional[str], **options: Any) -> Tuple[Optional[Balanced], Tuple[str, ...]]:
        """What chooses the boxes for ``balanced``, or None where the rules of ``fast`` do, and what to tell the caller."""
        if preset != "balanced" or self._head == "o2o":  # A one-to-one head has one box for each object already.
            return None, ()
        fit = self._fit
        if fit.reg_max is None:
            return None, ("balanced runs as fast: the file does not say how the model predicts boxes, so export it again with Folo.export()",)
        if fit.reg_max < 2:
            return None, ("balanced runs as fast: this model predicts each side of a box as one number (reg_max below 2)",)
        if preset is DEFAULT_PRESET:
            return None, ('an exported model runs as fast by default: pass preset="balanced" to refine its boxes',)
        try:
            lib = get_lib(self._lib)
        except (FoloLibraryNotFoundError, FoloAbiMismatchError) as exc:
            return None, (f"balanced ran as fast, because it needs FOLO's library: {exc}",)
        if lib.folo_postprocess is None:
            return None, (f"balanced ran as fast, because it needs a newer library: {lib.path} is older than this SDK, so build or install it again",)
        return Balanced(lib, fit, self._info.arch, self._trained_on, self._strides, **options), ()

    def _side(self, imgsz: int) -> int:
        """Checks an input size against the graph."""
        check_side(imgsz)
        if self._fixed is not None and imgsz != max(self._fixed):
            width, height = self._fixed
            size, again = (f"{width}", f"imgsz={imgsz}") if width == height else (f"{width}x{height}", f"imgsz={imgsz} and your camera's frame=")
            raise _invalid_config(f"{self.path} was exported for {size} pixels: export it again with {again}, or with dynamic=True")
        return imgsz

    def _trims(self, rect: Optional[bool]) -> bool:
        if rect is not None and _require_bool(rect, name="rect") and self._fixed is not None:
            raise _invalid_config(f"{self.path} has a fixed input size: rect=True needs an export with dynamic=True")
        return self._fixed is None and rect is not False

    def _thresholds(self, conf: float, per_class: Optional[Mapping[Union[int, str], float]]) -> Any:
        if per_class is None:
            return conf
        if not isinstance(per_class, Mapping):
            raise _invalid_config(f"per_class_conf must be a mapping, got {type(per_class).__name__}")
        limits = np.full(len(self._classes), conf, np.float32)
        for key, value in per_class.items():
            if not (_is_strict_int(key) or isinstance(key, str) and key.isdecimal()) or not 0 <= int(key) < len(limits):
                raise _invalid_config(f"per_class_conf key {key!r} is not a class id of this model")
            limits[int(key)] = _fraction(value, f"per_class_conf[{key}]")
        return limits

    # --- Validation -------------------------------------------------------------------------------------------------

    def validate(
        self, data: PathLike, *, split: Optional[str] = None, imgsz: Optional[int] = None, batch: Optional[int] = None,
        conf: Optional[float] = None, iou: Optional[float] = None, max_det: Optional[int] = None, preset: Optional[str] = None,
        cli: Optional[PathLike] = None,
    ) -> Dict[str, Any]:
        """Measures accuracy on a dataset as ``folo val`` does, and returns a record with the same names.

        The program reads the labels. Images go through on square canvases of ``imgsz`` pixels, ``batch`` at a time, or as
        many as a graph with a fixed batch takes. A graph that was exported with ``frame=`` gets them on its own canvas.
        """
        from ._dataset import load_split
        from ._evaluate import Evaluator

        session, started = self._open(), time.perf_counter()
        self._check_preset(preset, None, {})
        conf, iou = _given_fraction(conf, "conf"), _given_fraction(iou, "iou")
        balanced, notes = self._balanced(preset, task="val", conf=conf, iou=iou, max_det=max_det)
        side = self._side(imgsz) if imgsz is not None else self._imgsz
        rules = Rules(0.001 if conf is None else conf, 0.7 if iou is None else iou, _count(max_det, 300, "max_det"), multi_label=True)
        size, name = _count(batch, 8, "batch"), split if split is not None else "val"
        size = self._batch or size
        dataset = load_split(data, name, cli=cli)
        if len(dataset.names) > len(self._classes):
            raise _invalid_config(f"the dataset has {len(dataset.names)} classes but the model only {len(self._classes)}")
        if dataset.names != self._classes:
            warnings.warn("the dataset's class names differ from the model's: class ids are compared as they are", stacklevel=3)
        evaluator, target = Evaluator(len(self._classes)), self._fixed or (side, side)
        if target[0] != target[1]:
            warnings.warn(
                f"{self.path} takes {target[0]}x{target[1]} pixels, so images of another shape can get smaller than on a square: "
                "do not compare this accuracy with that of a square graph", stacklevel=3,
            )
        for start in range(0, len(dataset.images), size):
            part = dataset.images[start : start + size]
            images = [_pixels(image.path, False)[0] for image in part]
            fits = [Letterbox.into(image.shape[1], image.shape[0], target) for image in images]
            for labels, fit, found in zip(part, fits, self._detect(session, images, fits, rules, balanced)[0]):
                truths = fit.forward(np.array(labels.boxes, np.float32).reshape(-1, 4))
                evaluator.add(found._replace(boxes=fit.clip(found.boxes)), truths, np.array(labels.classes, np.intp))
        ran = {"preset": "fast", "fusion": "none", "score": "none", "iou": rules.iou, "notes": list(notes)}
        if balanced is not None:
            ran = balanced.ran(*ran)
        return {
            "model": str(self.path), "data": os.fspath(data), "split": name, "imgsz": side, **evaluator.record(self._classes),
            "device": session.device, "dtype": self._info.precision, "head": self._head, **ran, "runtime": session.runtime,
            "seconds": time.perf_counter() - started, "coco": None,
        }


def _head(outputs: Mapping[str, Any], count: int) -> Optional[Any]:
    quality = outputs.get("iou_raw")
    return quality[:count] if quality is not None else None


def _count(value: Optional[int], default: int, name: str) -> int:
    if value is None:
        return default
    if not _is_strict_int(value) or value < 1:
        raise _invalid_config(f"{name} must be an integer of at least 1, got {value!r}")
    return value


__all__ = ("ExportedDetector",)
