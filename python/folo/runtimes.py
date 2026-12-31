"""Runs exported models in their own runtime (ONNX Runtime, OpenVINO or TensorRT) behind the interface of the detector.

Resizing, box selection and scoring follow FOLO's own code, so that an exported model and the ``.folo`` file it came from
differ only by what the other runtime computes. This module needs NumPy, and a runtime is imported when a model uses it.
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
import warnings
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, NamedTuple, Optional, Sequence, Tuple, Union

from ._converters import load_package
from ._ffi import PathLike, _is_strict_int, _require_bool
from ._images import FileImageSource, normalize_source
from ._weights import exported_format
from .errors import (
    FoloDeviceNotFoundError, FoloError, FoloInvalidImageError, FoloIoError, FoloMissingToolError, FoloStatus,
    _invalid_config, _status_error,
)
from .types import DetectionBox, DetectorInfo, EffectiveInference, PredictionResult, Timing

try:
    import numpy as np
except ImportError as _exc:
    raise FoloMissingToolError("running an exported model needs NumPy: pip install numpy", code="missing_tool") from _exc

from ._letterbox import STRIDE, Letterbox
from ._select import Detections, Rules, decode, suppress, take_best, take_rows

Names = Union[Sequence[str], Mapping[int, str]]

_MAX_SIDE = 8192
_INV_255 = np.float32(1 / 255)
_DEVICE = re.compile(r"auto|cpu|gpu(?::(\d+))?")
# Options of the detector that need more than the outputs of an exported graph, with the values that ask for nothing.
_NATIVE_ONLY: Dict[str, Tuple[Any, ...]] = {
    "fusion": ("none",), "score": ("none",), "nms_kind": ("standard",), "refine_edges": (False,), "fusion_iou": (),
    "nms_sigma": (), "iou_alpha": (), "iou_rank_blend": (),
}


class Card(NamedTuple):
    """What an exported file says about its model."""

    names: Tuple[str, ...] = ()
    arch: str = ""
    imgsz: int = 0
    strides: Tuple[int, ...] = (8, 16, 32)
    #: Whether the graph gives final boxes. None when the file does not say.
    end_to_end: Optional[bool] = None
    #: ``o2m`` or ``o2o``, the head that the graph was exported with.
    head: str = ""
    #: The names of the outputs in the file, and the tensors of FOLO's ONNX export that they are.
    tensors: Mapping[str, str] = {}
    quality_alpha: float = 0.0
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
    return tuple(map(str, raw))


# --- ONNX Runtime ---------------------------------------------------------------------------------------------------

# The first one that is there runs a model on `gpu`. CUDA and ROCm are told which card to use by number, as is DirectML.
_ONNX_GPU = ("CUDAExecutionProvider", "ROCMExecutionProvider", "MIGraphXExecutionProvider", "DmlExecutionProvider")


def _onnx_card(metadata: Mapping[str, str]) -> Card:
    sizes = json.loads(metadata.get("folo.onnx.imgsz", "[0]"))
    return Card(
        _names_of(json.loads(metadata.get("folo.classes", "[]"))), metadata.get("folo.arch", ""), int(max(sizes)),
        tuple(json.loads(metadata.get("folo.onnx.strides", "[8, 16, 32]"))),
        metadata["folo.onnx.head"] == "o2o" and metadata.get("folo.onnx.outputs") != "raw", metadata["folo.onnx.head"], {},
        float(metadata.get("folo.onnx.iou_fusion_alpha", 0.0)), dict(metadata),
    )


def _open_onnx(path: Path, device: str) -> Session:
    ort = _runtime("onnxruntime", "pip install onnxruntime", "an ONNX model")
    number, wanted = _gpu_number(device), device.strip().lower()
    able = [name for name in _ONNX_GPU if name in ort.get_available_providers()] if wanted != "cpu" else []
    if number is not None and not able:
        raise _no_device(device, "this onnxruntime has no GPU support: pip install onnxruntime-gpu")
    providers: List[Any] = [(able[0], {"device_id": str(number or 0)})] if able else []
    options = ort.SessionOptions()
    options.log_severity_level = 3
    try:
        session = ort.InferenceSession(str(path), options, providers=[*providers, "CPUExecutionProvider"])
        metadata = session.get_modelmeta().custom_metadata_map
    except Exception as exc:  # Its errors share no base class.
        raise _bad_model(path, f"cannot be opened by ONNX Runtime: {exc}") from exc
    # Without the vendor's libraries it falls back to the processor and only logs that.
    on_gpu = session.get_providers()[0] != "CPUExecutionProvider"
    if number is not None and not on_gpu:
        raise _no_device(device, f"ONNX Runtime could not start {able[0]}: check the driver and its libraries")
    if "folo.onnx.head" not in metadata:
        raise _bad_model(path, "was not exported by FOLO: its metadata does not describe the outputs")
    image, names = session.get_inputs()[0], [output.name for output in session.get_outputs()]

    def run(batch: Any) -> Dict[str, Any]:
        return dict(zip(names, session.run(None, {image.name: batch})))

    shape = tuple(size if isinstance(size, int) else None for size in image.shape)
    dtype = np.float16 if image.type == "tensor(float16)" else np.float32
    return Session("onnxruntime", f"gpu:{number or 0}" if on_gpu else "cpu", shape, dtype, _onnx_card(metadata), run, lambda: None)


# --- OpenVINO -------------------------------------------------------------------------------------------------------

def _openvino_card(folder: Path) -> Card:
    """The ``metadata.json`` that :meth:`folo.Folo.export` writes next to the network."""
    path = folder / "metadata.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        tensors = {str(output["name"]): str(output["tensor"]) for output in data["outputs"]}
        return Card(
            _names_of(data["names"]), str(data.get("arch", "")), int(data.get("imgsz") or max(data["shape"][2:])), (8, 16, 32),
            bool(data["end_to_end"]), str(data.get("head", "")), tensors, 0.0, data,
        )
    except OSError as exc:
        raise _bad_model(folder, "has no metadata.json: export it again with Folo.export('openvino')") from exc
    except (ValueError, LookupError, TypeError, AttributeError) as exc:
        raise _bad_model(path, f"is not the model card of a FOLO export: {exc!r}") from exc


def _open_openvino(path: Path, device: str) -> Session:
    ov = _runtime("openvino", "pip install openvino", "an OpenVINO model")
    folder = path if path.is_dir() else path.parent
    network = path if path.is_file() else next(iter(sorted(folder.glob("*.xml"))))
    card, number, core = _openvino_card(folder), _gpu_number(device), ov.Core()
    gpus = [name for name in core.available_devices if name.split(".")[0] == "GPU"]
    if number is not None and number >= len(gpus):
        raise _no_device(device, f"OpenVINO found {len(gpus)} GPUs")
    on_gpu = bool(gpus) and device.strip().lower() != "cpu"
    # A processor with bfloat16 would use it, which moves scores.
    config = {"PERFORMANCE_HINT": "LATENCY", **({} if on_gpu else {"INFERENCE_PRECISION_HINT": "f32"})}
    try:
        model = core.read_model(str(network))
        compiled = core.compile_model(model, gpus[number or 0] if on_gpu else "CPU", config)
    except Exception as exc:
        raise _bad_model(network, f"cannot be opened by OpenVINO: {exc}") from exc
    image = compiled.inputs[0]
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
    runner = trt.TrtRunner(trt.EngineFromBytes(common.BytesFromPath(str(path))))
    try:
        runner.activate()
    except Exception as exc:
        raise _bad_model(path, f"cannot be opened by TensorRT (an engine only runs on the kind of GPU it was built on): {exc}") from exc
    try:
        ((name, (kind, sizes)),) = runner.get_input_metadata(use_numpy_dtypes=False).items()
        lock = threading.Lock()

        def run(batch: Any) -> Dict[str, Any]:
            with lock:  # The outputs are only valid until the next call.
                return {key: np.array(value) for key, value in runner.infer({name: batch}).items()}

        shape = tuple(size if isinstance(size, int) and size > 0 else None for size in sizes)
        return Session("tensorrt", "gpu:0", shape, np.dtype(kind.numpy()).type, Card(), run, runner.deactivate)
    except BaseException:
        runner.deactivate()
        raise


def _no_device(device: str, why: str) -> FoloDeviceNotFoundError:
    return FoloDeviceNotFoundError(f"device {device} is not available: {why}", status=FoloStatus.DEVICE_NOT_FOUND, code="device_not_found")


_OPENERS = {"onnx": _open_onnx, "openvino": _open_openvino, "tensorrt": _open_tensorrt}


# --- The detector ---------------------------------------------------------------------------------------------------

def _pixels(source: Any, bgr: bool) -> Tuple[Any, Any]:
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
    return view[..., :3], normalized


def _fraction(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.floating)) or not 0.0 <= value <= 1.0:
        raise _invalid_config(f"{name} must be a number in 0..=1, got {value!r}")
    return float(value)


class ExportedDetector:
    """An exported model with the interface of :class:`folo.Detector`. :class:`folo.Folo` opens one for such a file.

    It keeps every box that FOLO's ``fast`` preset keeps. The other presets use more outputs of the network than an export
    has, so ``balanced`` runs as ``fast`` here, and ``accurate`` is refused.
    """

    def __init__(self, path: PathLike, device: str = "auto", *, imgsz: Optional[int] = None, names: Optional[Names] = None) -> None:
        """Opens ``path``: an ``.onnx`` file, a folder with OpenVINO IR, or a TensorRT ``.engine``.

        ``names`` are the class names. ONNX and OpenVINO exports hold them, and a TensorRT engine does not.
        """
        self.path = Path(path)
        if (kind := exported_format(self.path)) is None:
            raise _bad_model(self.path, "is not an ONNX file, an OpenVINO folder or a TensorRT engine")
        if not self.path.exists():
            raise FoloIoError(f"{self.path} does not exist", status=FoloStatus.IO, code="io_error")
        self.format = kind
        self._session: Optional[Session] = _OPENERS[kind](self.path, device)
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
        self._imgsz = card.imgsz or 640
        self._imgsz = self._side(imgsz) if imgsz is not None else max(self._fixed) if self._fixed else self._imgsz
        given = _names_of(names) if names is not None else ()
        if given and card.names and len(given) != len(card.names):
            raise _invalid_config(f"names has {len(given)} entries, but {self.path} has {len(card.names)} classes")
        # One small run says what the outputs are, and warms the runtime up.
        side = self._fixed or (STRIDE * 2, STRIDE * 2)
        outputs = self._named(session.run(np.zeros((self._batch or 1, 3, side[1], side[0]), session.dtype)), session)
        self._end_to_end, count = self._layout(outputs, card, len(given or card.names))
        self._classes = given or card.names or tuple(map(str, range(count)))
        if not self._end_to_end and len(self._classes) != count:
            raise _invalid_config(f"{self.path} has {count} classes, but {len(self._classes)} names")
        precision = "f16" if session.dtype is np.float16 else "f32"
        self._info = DetectorInfo(
            arch=card.arch, family=card.arch.split("-")[0], scale=card.arch.split("-")[-1] if "-" in card.arch else "",
            task="detect", device=session.device, adapter=None, precision=precision, precision_fallback=None,
            tensor_cores=False, tensor_cores_status=None, imgsz=self._imgsz, model_imgsz=card.imgsz or self._imgsz,
            in_channels=3, num_classes=len(self._classes), classes=self._classes,
            head_mode="o2o" if self._end_to_end else card.head or "o2m",
            has_o2o=self._end_to_end, has_iou_head=card.quality_alpha > 0, coco_fit=False, checkpoint_profile="exported",
            is_int8=False, raw_json={"runtime": session.runtime, "format": self.format, **card.metadata},
        )

    def _named(self, outputs: Dict[str, Any], session: Session) -> Dict[str, Any]:
        return {session.card.tensors.get(name, name): value for name, value in outputs.items()}

    def _layout(self, outputs: Dict[str, Any], card: Card, names: int) -> Tuple[bool, int]:
        """Whether the graph gives final boxes, and how many classes it has as far as its outputs tell."""
        if {"box_raw", "cls_raw"} <= set(outputs):
            return False, outputs["cls_raw"].shape[1]
        rows = outputs.get("detections")
        if rows is None or rows.ndim != 3 or rows.shape[2] < 5:
            raise _bad_model(self.path, f"has the outputs {', '.join(outputs)}, which are not those of a FOLO detector")
        if card.end_to_end is not None:
            return card.end_to_end, rows.shape[2] - 4
        # Six columns are final boxes, or the scores of two classes. Only a file without a card leaves that open.
        if rows.shape[2] == 6 and not names:
            raise _invalid_config(f"{self.path} does not hold its class names: pass names=")
        return rows.shape[2] == 6 and names != 2, rows.shape[2] - 4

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
            raise _status_error(FoloStatus.INVALID_HANDLE, "the exported model has been closed")
        return session

    # --- Prediction -------------------------------------------------------------------------------------------------

    def __call__(self, source: Any, **options: Any) -> PredictionResult:
        """Shorthand for :meth:`predict`."""
        return self.predict(source, **options)

    def predict(self, source: Any, *, bgr: bool = False, **options: Any) -> PredictionResult:
        """Finds objects in one image. ``options`` are those of :meth:`predict_batch`."""
        return self.predict_batch((source,), bgr=bgr, **options)[0]

    def predict_batch(
        self, sources: Iterable[Any], *, preset: Optional[str] = "balanced", conf: Optional[float] = None,
        iou: Optional[float] = None, imgsz: Optional[int] = None, max_det: Optional[int] = None, rect: Optional[bool] = None,
        head: Optional[str] = None, multi_label: Optional[bool] = None,
        per_class_conf: Optional[Mapping[Union[int, str], float]] = None, conf_inclusive: bool = False,
        detailed_timing: bool = False, bgr: bool = False, **native: Any,
    ) -> List[PredictionResult]:
        """Finds objects in several images, with the meaning that these options have in :meth:`folo.Detector.predict`.

        A graph of a fixed size always sees its whole canvas. One with open sizes trims the padding unless ``rect=False``.
        """
        session = self._open()
        for name, value in (("bgr", bgr), ("conf_inclusive", conf_inclusive), ("detailed_timing", detailed_timing)):
            _require_bool(value, name=name)
        notes = self._check_preset(preset, head, native)
        rules = Rules(
            self._thresholds(0.25 if conf is None else _fraction(conf, "conf"), per_class_conf),
            0.7 if iou is None else _fraction(iou, "iou"), _count(max_det, 300, "max_det"),
            _require_bool(multi_label if multi_label is not None else False, name="multi_label"), conf_inclusive,
        )
        side, trim = self._side(imgsz) if imgsz is not None else self._imgsz, self._trims(rect)
        effective = EffectiveInference(
            preset="fast" if preset is not None else None, task="predict", checkpoint_profile="exported", imgsz=side, rect=trim,
            conf=0.25 if conf is None else float(conf), iou=rules.iou, max_det=rules.max_det, multi_label=rules.multi_label,
            head=self._info.head_mode, fusion="none", fusion_iou=0.0, score="none", nms_kind="standard", nms_sigma=None,
            iou_alpha=session.card.quality_alpha, refine_edges=False,
            overrides=tuple(name for name, value in (
                ("imgsz", imgsz), ("rect", rect), ("conf", conf), ("iou", iou), ("max_det", max_det), ("multi_label", multi_label),
            ) if value is not None), notes=notes,
        )
        started = time.perf_counter()
        loaded = [_pixels(source, bgr) for source in sources]
        images = [pixels for pixels, _ in loaded]
        if not images:
            return []
        target = self._fixed or (side, side)
        fits = [Letterbox.fit(image.shape[1], image.shape[0], target, rect=trim) for image in images]
        if trim and len({fit.out for fit in fits}) > 1:  # Images of one batch share a canvas.
            fits = [Letterbox.fit(*fit.orig, target) for fit in fits]
        found, spent = self._detect(session, images, fits, rules)
        shares = [ms / len(images) for ms in spent]
        reading = (time.perf_counter() - started) * 1e3 / len(images) - sum(shares)
        timing = Timing(shares[0] + max(reading, 0.0), shares[1], shares[2], max(reading, 0.0) + sum(shares))
        return [
            PredictionResult(
                *fit.orig, self._boxes(fit.inverse(detections.boxes), detections), timing, session.device, self._info.precision, effective,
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
        self, session: Session, images: Sequence[Any], fits: Sequence[Letterbox], rules: Rules,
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
            outputs = session.run(batch)
            t2 = time.perf_counter()
            found += self._select(self._named(outputs, session), len(part), (height, width), session.card, rules)
            for i, end in enumerate((t1 - t0, t2 - t1, time.perf_counter() - t2)):
                spent[i] += end * 1e3
        return found, spent

    def _select(self, outputs: Dict[str, Any], count: int, size: Tuple[int, int], card: Card, rules: Rules) -> List[Detections]:
        if "detections" not in outputs:
            boxes, scores = decode(outputs["box_raw"][:count], outputs["cls_raw"][:count], _head(outputs, count), size, card.strides)
            choose = take_best if self._info.head_mode == "o2o" else suppress
            return [choose(b, s, rules) for b, s in zip(boxes, scores)]
        rows = outputs["detections"][:count]
        if self._end_to_end:
            return [take_rows(image, rules) for image in rows]
        rows = rows.astype(np.float32, copy=False)
        return [suppress(image[:, :4], image[:, 4:], rules) for image in rows]

    # --- Options ----------------------------------------------------------------------------------------------------

    def _check_preset(self, preset: Optional[str], head: Optional[str], native: Mapping[str, Any]) -> Tuple[str, ...]:
        if preset not in (None, "fast", "balanced", "accurate"):
            raise _invalid_config(f"unknown preset {preset!r}: an exported model takes fast")
        for name, value in native.items():
            if name not in _NATIVE_ONLY:
                raise _invalid_config(f"`{name}` is not an option of an exported model")
            if value is not None and value not in _NATIVE_ONLY[name]:
                raise _invalid_config(f"`{name}` needs FOLO's own runtime: an exported graph does not have the outputs it uses")
        if preset == "accurate":
            raise _invalid_config("the accurate preset needs FOLO's own runtime: an exported model takes fast")
        if head is not None and head != self._info.head_mode:
            raise _invalid_config(f"{self.path} was exported with the {self._info.head_mode} head: export it again with head={head!r}")
        if preset == "balanced" and self._info.head_mode != "o2o":
            return ("an exported model runs balanced as fast: the graph does not have the outputs that balanced refines boxes with",)
        return ()

    def _side(self, imgsz: int) -> int:
        """Checks an input size against the graph."""
        if not _is_strict_int(imgsz) or not STRIDE <= imgsz <= _MAX_SIDE or imgsz % STRIDE:
            raise _invalid_config(f"imgsz must be a multiple of 32 in 32..=8192, got {imgsz!r}")
        if self._fixed is not None and imgsz != max(self._fixed):
            raise _invalid_config(
                f"{self.path} was exported for {max(self._fixed)} pixels: export it again with imgsz={imgsz}, or with dynamic=True"
            )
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

        The program reads the labels. Images go through on square canvases of ``imgsz`` pixels, ``batch`` at a time.
        """
        from ._dataset import load_split
        from ._evaluate import Evaluator

        session, started = self._open(), time.perf_counter()
        self._check_preset(preset, None, {})
        side = self._side(imgsz) if imgsz is not None else self._imgsz
        rules = Rules(0.001 if conf is None else _fraction(conf, "conf"), 0.7 if iou is None else _fraction(iou, "iou"),
                      _count(max_det, 300, "max_det"), multi_label=True)
        size, name = self._batch or _count(batch, 8, "batch"), split if split is not None else "val"
        dataset = load_split(data, name, cli=cli)
        if len(dataset.names) > len(self._classes):
            raise _invalid_config(f"the dataset has {len(dataset.names)} classes but the model only {len(self._classes)}")
        if dataset.names != self._classes:
            warnings.warn("the dataset's class names differ from the model's: class ids are compared as they are", stacklevel=3)
        evaluator, target = Evaluator(len(self._classes)), self._fixed or (side, side)
        for start in range(0, len(dataset.images), size):
            part = dataset.images[start : start + size]
            images = [_pixels(image.path, False)[0] for image in part]
            fits = [Letterbox.fit(image.shape[1], image.shape[0], target) for image in images]
            for labels, fit, found in zip(part, fits, self._detect(session, images, fits, rules)[0]):
                truths = fit.forward(np.array(labels.boxes, np.float32).reshape(-1, 4))
                evaluator.add(found._replace(boxes=fit.clip(found.boxes)), truths, np.array(labels.classes, np.intp))
        return {
            "model": str(self.path), "data": os.fspath(data), "split": name, "imgsz": side, **evaluator.record(self._classes),
            "device": session.device, "dtype": self._info.precision, "head": self._info.head_mode, "preset": "fast",
            "fusion": "none", "score": "none", "runtime": session.runtime, "seconds": time.perf_counter() - started, "coco": None,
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
