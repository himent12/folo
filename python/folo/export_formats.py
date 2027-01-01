"""Every format :meth:`folo.Folo.export` can write, and the plan of steps that gets there.

``folo`` and ``onnx`` come from the native library, or from the ``folo`` program for segmentation and pose models. The others
start from that ONNX export: Triton and DeepStream folders are written here with the standard library, and the rest run a
converter that has to be installed.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import tempfile
import time
from dataclasses import dataclass, field, replace
from pathlib import Path, PurePosixPath
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from . import _converters as drivers
from ._canvas import Size, check_frame, check_side, graph_size
from ._cli import build_flags, find_cli, run_cli
from ._converters import ExportStep, Job, Tool
from ._ffi import PathLike, _is_strict_int, _require_bool
from ._serving import TensorSpec, tensor_specs
from ._weights import class_names, engine_card, read_metadata, weights_dir
from .detector import export as export_native
from .errors import FoloCliNotFoundError, FoloError, FoloMissingToolError, _invalid_config
from .types import ExportResult

_ONNX_OPTIONS = frozenset(("dynamic_hw", "project_neck", "decode", "max_det", "head"))
_DETECTOR_OPTIONS = frozenset(("project_neck", "max_det", "head"))
_STRIDES = (8, 16, 32)
_PROGRAM = "the folo program"


@dataclass(frozen=True)
class ExportFormat:
    """What one export format is, what it accepts and what it needs."""

    name: str
    title: str
    #: Added to the name of the weights. A folder when it does not start with a dot.
    suffix: str
    aliases: Tuple[str, ...] = ()
    half: bool = True
    #: ``""``: not available, ``"weights"``: no data needed, ``"data"``: calibrated on ``data=``.
    int8: str = ""
    #: The sizes that may stay open: ``""``, ``"batch"`` or ``"all"``.
    dynamic: str = ""
    #: Any one of these is enough. None means nothing has to be installed.
    tools: Tuple[Tool, ...] = ()
    install: str = ""
    options: Tuple[str, ...] = ()
    driver: Optional[Callable[[Job], List[ExportStep]]] = field(default=None, repr=False)
    #: Whether FOLO's own tests run the exported file and compare its boxes. The other formats are written as their tools
    #: document it, so check a converted model on a few images before relying on it.
    validated: bool = False

    @property
    def is_folder(self) -> bool:
        """Whether the export is a folder of files. A Core ML package counts as one file, though it is stored as a folder."""
        return not self.suffix.startswith(".")

    @property
    def available(self) -> bool:
        """Whether this machine has what the format needs."""
        return not self.tools or any(tool.available for tool in self.tools)


_TENSORRT_TOOLS = (Tool(commands=("trtexec",)), Tool(modules=("tensorrt",)))
_TENSORRT_INSTALL = "install TensorRT and put `trtexec` on PATH, or `pip install tensorrt` (NVIDIA GPU only)"

_FORMATS = (
    ExportFormat("folo", "FOLO weights", ".folo", int8="data", options=("data", "split", "images"), validated=True),
    ExportFormat("onnx", "ONNX opset 17", ".onnx", dynamic="all", validated=True),
    ExportFormat(
        "tensorrt", "NVIDIA TensorRT engine", ".engine", ("engine",), dynamic="batch", tools=_TENSORRT_TOOLS,
        install=_TENSORRT_INSTALL, driver=drivers.tensorrt,
    ),
    ExportFormat(
        "openvino", "Intel OpenVINO IR", "_openvino", dynamic="all", tools=(Tool(modules=("openvino",)),),
        install="pip install openvino", driver=drivers.openvino,
    ),
    ExportFormat(
        "coreml", "Apple Core ML package", ".mlpackage", ("mlpackage",),
        tools=(Tool(modules=("coremltools", "torch", "onnx2torch")),), install=drivers.COREML_INSTALL,
        driver=drivers.coreml,
    ),
    ExportFormat(
        "tflite", "TensorFlow Lite / LiteRT", ".tflite", ("litert",), tools=(Tool(commands=("onnx2tf",)),),
        install="pip install onnx2tf and the packages its README lists", driver=drivers.tflite,
    ),
    ExportFormat(
        "ncnn", "Tencent ncnn", "_ncnn", tools=(Tool(commands=("pnnx",)), Tool(commands=("onnx2ncnn",))),
        install="pip install pnnx", driver=drivers.ncnn,
    ),
    ExportFormat(
        "mnn", "Alibaba MNN", ".mnn", int8="weights", tools=(Tool(commands=("MNNConvert", "mnnconvert")),),
        install="pip install MNN", driver=drivers.mnn,
    ),
    ExportFormat(
        "rknn", "Rockchip RKNN", ".rknn", half=False, int8="data", tools=(Tool(modules=("rknn",)),),
        install="pip install rknn-toolkit2 (Linux)", options=("target", "data"), driver=drivers.rknn,
    ),
    ExportFormat(
        "triton", "NVIDIA Triton model repository", "_triton", dynamic="batch", driver=drivers.triton,
        options=(
            "name", "version", "backend", "max_batch_size", "preferred_batch_sizes", "max_queue_delay_us", "instances",
            "gpus", "cpu", "tensorrt",
        ),
    ),
    ExportFormat(
        "deepstream", "NVIDIA DeepStream nvinfer folder", "_deepstream", driver=drivers.deepstream,
        options=("conf", "iou", "gpu_id", "interval", "gie_unique_id"),
    ),
)

#: Every format by its name. ``get_format`` also knows the aliases.
SUPPORTED_EXPORT_FORMATS: Dict[str, ExportFormat] = {f.name: f for f in _FORMATS}
_BY_ALIAS = {alias: f for f in _FORMATS for alias in (f.name, *f.aliases)}


def get_format(name: str) -> ExportFormat:
    """The format called ``name``, which may be an alias such as ``engine`` or ``litert``."""
    if isinstance(name, str) and (found := _BY_ALIAS.get(name.strip().lower())) is not None:
        return found
    raise _invalid_config(f"unknown export format {name!r}; supported: {', '.join(sorted(_BY_ALIAS))}")


@dataclass(frozen=True)
class ExportPlan:
    """What an export would do. ``<work>`` in a step stands for the temporary folder it uses."""

    format: str
    weights: str
    output: str
    #: The options of the ONNX export the conversion starts from. Empty for ``folo``.
    onnx: Dict[str, Any]
    steps: Tuple[ExportStep, ...]
    #: Tools that are not installed, with ``install`` saying how to get them.
    missing: Tuple[str, ...] = ()
    install: str = ""
    #: See :attr:`ExportFormat.validated`.
    validated: bool = False

    @property
    def ready(self) -> bool:
        """Whether everything the plan needs is installed."""
        return not self.missing

    @property
    def _needs(self) -> str:
        """The missing tools as text. Any one of the converters will do, but the program is needed as well."""
        converters = " or ".join(tool for tool in self.missing if tool != _PROGRAM)
        return ", and ".join(filter(None, (_PROGRAM if _PROGRAM in self.missing else "", converters)))

    def __str__(self) -> str:
        lines = [f"{self.format}: {self.weights} -> {self.output}"]
        if (frame := self.onnx.get("frame")) is not None:
            (width, height), (w, h) = frame, graph_size(self.onnx["imgsz"], frame)
            lines.append(f"  input: {w}x{h} (width x height), for pictures of {width}x{height}")
        lines += [f"  {i}. {step.description}: {step}" for i, step in enumerate(self.steps, 1)]
        if self.missing:
            lines.append(f"  missing: {self._needs} ({self.install})")
        if not self.validated:
            lines.append("  not validated: FOLO's tests do not run this format, so compare its boxes before relying on it")
        return "\n".join(lines)


class _Request:
    """The checked options of one export call."""

    def __init__(
        self, weights: Path, format: str, output: Optional[PathLike], *, half: bool, int8: bool, dynamic: bool,
        dynamic_batch: bool, imgsz: Optional[int], batch: Optional[int], options: Mapping[str, Any], frame: Optional[Size] = None,
    ) -> None:
        self.format, self.weights = get_format(format), weights
        spec, metadata = self.format, read_metadata(weights)
        self.task = metadata.get("folo.task", "detect")
        if self.task not in ("detect", "segment", "pose"):
            raise _invalid_config(f"export() is for detection, instance segmentation and pose models, and {weights} is a `{self.task}` model")
        for name, value in (("half", half), ("int8", int8), ("dynamic", dynamic), ("dynamic_batch", dynamic_batch)):
            _require_bool(value, name=name)
        given = {name: value for name, value in options.items() if value is not None}
        self.onnx = {name: given.pop(name) for name in tuple(given) if name in _ONNX_OPTIONS}
        if unknown := sorted(set(given) - set(spec.options)):
            accepted = ", ".join(spec.options) or "no options of its own"
            raise _invalid_config(f"`{'`, `'.join(unknown)}` does not apply to {spec.name}, which takes {accepted}")
        self.options: Dict[str, Any] = given
        if self.task != "detect":
            if refused := sorted(_DETECTOR_OPTIONS & set(self.onnx)):
                raise _invalid_config(f"`{'`, `'.join(refused)}` is for detection models, and {weights} is a `{self.task}` model")
            if spec.name == "deepstream" or spec.name == "folo" and int8:
                what = "the box parser for DeepStream" if spec.name == "deepstream" else "int8 for folo"
                raise _invalid_config(f"{what} is for detection models, and {weights} is a `{self.task}` model")
        self._check_precision(half, int8)
        self.half, self.int8 = half, int8
        for name, count in (("batch", batch), ("images", given.get("images"))):
            if count is not None and (not _is_strict_int(count) or count < 1):
                raise _invalid_config(f"{name} must be an integer of at least 1, got {count!r}")
        if not isinstance(given.get("split", ""), str):
            raise _invalid_config(f"split must be the name of a dataset split, got {given['split']!r}")

        self.classes = class_names(weights)
        config = json.loads(metadata.get("folo.config", "{}"))
        network = config.get("detector", {}) if self.task != "detect" else config
        #: What raw outputs are decoded with.
        self.decoding = {"strides": list(network.get("strides", _STRIDES)), "dfl_margin": network.get("dfl_margin", 0)}
        #: The channels of the raw boxes, and of the IoU that some v2 models predict for each of them.
        self.box_channels, self.iou_channels = 4 * int(network.get("reg_max", 16)), int(bool(network.get("iou_head")))
        #: What a model card says about another task than detection, or for a detector what ``balanced`` needs to know.
        self.about: Dict[str, Any] = {"task": self.task} if self.task != "detect" else {
            "reg_max": self.box_channels // 4, "iou_head": bool(self.iou_channels), "coco_fit": False,
        }
        if self.task == "pose" and "kpt_shape" in config:
            self.about["kpt_shape"] = config["kpt_shape"]
        self.protos = int(config.get("num_protos", 32)) if self.task == "segment" else 0
        self.imgsz = check_side(imgsz if imgsz is not None else int(metadata.get("folo.imgsz", config.get("imgsz", 640))))
        self.frame = check_frame(frame)
        if spec.name == "folo":
            used = [n for n, v in (("dynamic", dynamic), ("dynamic_batch", dynamic_batch), ("batch", batch), ("frame", frame)) if v]
            if used := sorted({*used, *self.onnx, *(("imgsz",) if imgsz is not None and not int8 else ())}):
                raise _invalid_config(f"`{'`, `'.join(used)}` does not apply to folo: only exported graphs have fixed sizes")
        self.batch = batch
        self._set_axes(dynamic, dynamic_batch, batch)
        self.output = self._output(output)

    def _check_precision(self, half: bool, int8: bool) -> None:
        spec = self.format
        if half and int8:
            raise _invalid_config("half and int8 are different precisions: pass one of them")
        if half and not spec.half:
            raise _invalid_config(f"{spec.name} picks its own float precision: leave half out")
        if int8 and not spec.int8:
            able = ", ".join(f.name for f in _FORMATS if f.int8)
            raise _invalid_config(f"int8 is not available for {spec.name} (formats that have it: {able})")
        if int8 and spec.int8 == "data" and self.options.get("data") is None:
            raise _invalid_config(f"int8 for {spec.name} is calibrated on images: pass data=")
        if not int8:
            if unused := sorted({"data", "split", "images"} & set(self.options)):
                raise _invalid_config(f"`{'`, `'.join(unused)}` only applies with int8=True")

    def _set_axes(self, dynamic: bool, dynamic_batch: bool, batch: Optional[int]) -> None:
        spec, hw = self.format, _require_bool(self.onnx.pop("dynamic_hw", False), name="dynamic_hw")
        if hw and spec.dynamic != "all" or (dynamic or dynamic_batch) and not spec.dynamic:
            what = "a fixed height and width" if spec.dynamic == "batch" else "fixed sizes"
            raise _invalid_config(f"{spec.name} is exported with {what}: leave the dynamic options out")
        if spec.name == "triton":
            size = self.options.setdefault("max_batch_size", batch if batch is not None else 8)
            if batch is not None and size != batch:
                raise _invalid_config(f"batch={batch} and max_batch_size={size} mean the same for triton: pass one of them")
            # Triton only batches a graph that leaves the batch size open.
            dynamic_batch, self.batch = size != 0, size or 1
        elif spec.name == "deepstream":
            dynamic_batch = True  # The last batch of a stream group may be smaller.
        axes = {"dynamic_batch": dynamic or dynamic_batch, "dynamic_hw": hw or (dynamic and spec.dynamic == "all")}
        self.onnx.update((name, True) for name, on in axes.items() if on)
        if self.frame is not None and axes["dynamic_hw"]:
            raise _invalid_config("frame fixes the height and width that dynamic leaves open: pass one of them")
        if spec.name != "folo":
            self.onnx["imgsz"] = self.imgsz
            if self.frame is not None:
                self.onnx["frame"] = self.frame
            if not axes["dynamic_batch"]:
                self.onnx["batch"] = self.batch if self.batch is not None else 1
            elif spec.name in ("onnx", "openvino") and batch is not None:
                raise _invalid_config("batch fixes the size that dynamic leaves open: pass one of them")
        if spec.name == "deepstream" and self.onnx.get("decode") is False:
            raise _invalid_config("DeepStream's box parser reads decoded boxes: leave decode out")
        if spec.name == "ncnn" and self.onnx.get("decode"):
            raise _invalid_config("pnnx converts the decode step wrongly: ncnn models have the raw outputs, so leave decode out")
        if spec.name == "ncnn" and self.batch not in (None, 1):
            raise _invalid_config("ncnn runs one image at a time: leave batch out")
        if spec.name != "folo":
            # Boxes in pixels and scores in 0..1 cannot share one int8 scale, so rknn int8 keeps the raw outputs apart.
            self.onnx.setdefault("decode", not (spec.name == "ncnn" or self.int8 and spec.name == "rknn"))
        if self.half and (
            drivers.reads_fp16_from_the_graph(self.tool()) if self.tools == _TENSORRT_TOOLS
            else spec.name in ("onnx", "triton") and not self.options.get("tensorrt")
        ):
            self.onnx["half"] = True  # The others get an f32 graph and lower the precision themselves.

    def _output(self, output: Optional[PathLike]) -> Path:
        spec, stem = self.format, self.weights.stem
        if spec.name == "triton":
            self.options.setdefault("name", stem)
        if output is not None:
            path = Path(output)
        else:
            # A published model sits in the weight cache, which is no place for exports.
            cached = self.weights.resolve().parent == weights_dir().resolve()
            tag = "-int8" if self.int8 else "-f16" if self.half else "-fused" if spec.name == "folo" else ""
            target = f"-{self.options.get('target', 'rk3588')}" if spec.name == "rknn" else ""
            path = (Path() if cached else self.weights.parent) / f"{stem}{tag}{target}{spec.suffix}"
        if path.exists():
            if path.is_dir() != (spec.is_folder or spec.name == "coreml"):
                raise _invalid_config(f"{path} is a {'folder' if path.is_dir() else 'file'}, but {spec.name} writes the other kind")
            if path.samefile(self.weights):
                raise _invalid_config(f"exporting to {path} would replace the weights")
            if spec.name == "coreml":
                _require_package(path)
        if spec.name == "tensorrt" and os.path.lexists(card := engine_card(path)) and not _is_card(card):
            raise _invalid_config(f"{card} is not the model card of an earlier export, which this one would replace")
        return path

    def expected_specs(self) -> Tuple[Tuple[TensorSpec, ...], Tuple[TensorSpec, ...]]:
        """The tensors of the ONNX export, as far as a plan needs them before it exists."""
        batch = "batch" if self.onnx.get("dynamic_batch") else self.onnx.get("batch", 1)
        width, height = graph_size(self.imgsz, self.frame)
        size: Tuple[Union[int, str], ...] = ("height", "width") if self.onnx.get("dynamic_hw") else (height, width)
        dtype, anchors = "float16" if self.onnx.get("half") else "float", sum((height // s) * (width // s) for s in self.decoding["strides"])
        count: Union[int, str] = "anchors" if self.onnx.get("dynamic_hw") else anchors
        inputs = (TensorSpec("images", dtype, (batch, 3, *size)),)
        # What a task has for each box: the coefficients of its mask, or its keypoints.
        own = self.protos or math.prod(self.about.get("kpt_shape", (0,)))
        others: Tuple[TensorSpec, ...] = ()
        if self.protos:
            side: Tuple[Union[int, str], ...] = ("proto_height", "proto_width") if self.onnx.get("dynamic_hw") else (height // 4, width // 4)
            others = (TensorSpec("proto_out", dtype, (batch, self.protos, *side)),)
        if self.onnx["decode"]:
            name = "detections" if self.task == "detect" else "det_out"
            return inputs, (TensorSpec(name, dtype, (batch, count, 4 + len(self.classes) + own)), *others)
        channels = (
            ("box_raw", self.box_channels), ("cls_raw", len(self.classes)), ("iou_raw", self.iou_channels),
            ("coef_raw" if self.protos else "kpt_raw", own),
        )
        return inputs, (*(TensorSpec(name, dtype, (batch, n, count)) for name, n in channels if n), *others)

    @property
    def tools(self) -> Tuple[Tool, ...]:
        """The tools that can do this export. Any one of them is enough."""
        if self.options.get("backend") == "tensorrt":
            return _TENSORRT_TOOLS
        # onnx2ncnn cannot lower the precision.
        return self.format.tools[:1] if self.format.name == "ncnn" and self.half else self.format.tools

    def tool(self) -> Tool:
        """The installed tool to use, or the first choice when there is none."""
        return next((t for t in self.tools if t.available), self.tools[0] if self.tools else Tool())

    def job(
        self, work: Path, out: Path, specs: Tuple[Tuple[TensorSpec, ...], Tuple[TensorSpec, ...]], end_to_end: bool,
        exported: Mapping[str, Any],
    ) -> Job:
        batch = self.batch if self.batch is not None else 8 if self.format.name == "tensorrt" and self.onnx.get("dynamic_batch") else 1
        options = {**self.options, **{k: self.onnx[k] for k in ("max_det",) if k in self.onnx}}

        def known(*names: str) -> Dict[str, Any]:
            return {name: exported[name] for name in names if name in exported}

        return Job(
            work / "model.onnx", out, *specs, self.classes, self.half, self.int8, batch, end_to_end,
            {"imgsz": self.imgsz, **known("arch", "head"), **self.decoding, **self.about, **known("coco_fit")},
            options, self.tool(),
        )

    def native_step(self, target: Path) -> ExportStep:
        kind = self.native_format
        if self.task != "detect":
            return ExportStep(f"export {kind} with the folo program", command=("folo", *self.export_flags(target)))
        options = "".join(f", {k}={v!r}" for k, v in sorted(self.onnx.items()))
        return ExportStep(f"export {kind} with FOLO", code=f"folo.export({str(self.weights)!r}, {kind!r}, {str(target)!r}{options})")

    @property
    def native_format(self) -> str:
        return "onnx" if self.format.name != "folo" else "folo-f16" if self.half else "folo"

    def export_flags(self, target: Path) -> List[str]:
        """The command that writes what the native library writes for detection models."""
        flags = {"model": self.weights, "format": self.native_format, "output": target, **{k: v for k, v in self.onnx.items() if v is not False}}
        if self.frame is not None:
            flags["frame"] = "{}x{}".format(*self.frame)
        return ["export", *build_flags("export", flags, cli="folo")]  # Only `False` would ask the program.

    def quantize_flags(self) -> List[str]:
        flags = {"model": self.weights, **self.options, "imgsz": self.imgsz, "output": self.output}
        return ["quantize", *build_flags("quantize", flags, cli="folo")]  # Only `False` would ask the program.


def export_model(
    weights: PathLike, format: str = "onnx", output: Optional[PathLike] = None, *, half: bool = False, int8: bool = False,
    dynamic: bool = False, dynamic_batch: bool = False, imgsz: Optional[int] = None, frame: Optional[Size] = None, batch: Optional[int] = None,
    dry_run: bool = False, verbose: bool = False, lib: Optional[PathLike] = None, cli: Optional[PathLike] = None, **options: Any,
) -> Union[ExportResult, ExportPlan]:
    """Exports a ``.folo`` file to any of :data:`SUPPORTED_EXPORT_FORMATS`. See :meth:`folo.Folo.export`."""
    request = _Request(
        Path(weights), format, output, half=half, int8=int8, dynamic=dynamic, dynamic_batch=dynamic_batch, imgsz=imgsz,
        frame=frame, batch=batch, options=options,
    )
    # Planned first, so that a bad option or a missing tool fails before anything is written.
    plan = _plan(request, cli)
    if dry_run:
        return plan
    if request.format.name == "folo" and int8:
        return _quantize(request, verbose, cli)
    if request.task != "detect":
        find_cli(cli)
    if not plan.ready:
        raise FoloMissingToolError(
            f"exporting to {plan.format} needs {plan._needs}, which is not installed here: {plan.install}",
            code="missing_tool",
        )
    request.output.parent.mkdir(parents=True, exist_ok=True)
    if request.format.driver is not None:
        return _convert(request, request.format.driver, verbose, lib, cli)
    if request.task == "detect":
        return _start(request, request.output, verbose, lib, cli)
    # The program does not replace a file. So it writes next to it, and the file is moved into place.
    with tempfile.TemporaryDirectory(prefix=".folo-export-", dir=request.output.parent) as folder:
        made = Path(folder).absolute() / f"model{request.format.suffix}"
        result = _start(request, made, verbose, lib, cli)
        os.replace(made, request.output)
    return ExportResult.from_dict({**result.raw_json, "path": str(request.output)})


def _start(request: _Request, target: Path, verbose: bool, lib: Optional[PathLike], cli: Optional[PathLike]) -> ExportResult:
    """Writes the ``.folo`` file, or the ONNX file that is the export or that a converter starts from."""
    if request.task == "detect":
        return export_native(request.weights, request.native_format, target, lib=lib, **request.onnx)
    return ExportResult.from_dict(run_cli(request.export_flags(target), cli=find_cli(cli), verbose=verbose)[-1])


def _plan(request: _Request, cli: Optional[PathLike]) -> ExportPlan:
    spec, work = request.format, Path("<work>")
    if spec.name == "folo" and request.int8:
        command = ("folo", *request.quantize_flags())
        steps: Tuple[ExportStep, ...] = (ExportStep("calibrate int8 with the folo program", command=command),)
    elif spec.driver is None:
        steps = (request.native_step(request.output),)
    else:
        job = request.job(work, request.output, request.expected_specs(), end_to_end=False, exported={})
        steps = (request.native_step(job.onnx), *spec.driver(job))
    tools, install = request.tools, _TENSORRT_INSTALL if request.tools is _TENSORRT_TOOLS else spec.install
    missing = () if not tools or any(t.available for t in tools) else tuple(map(str, tools))
    if spec.name == "folo" and request.int8 or request.task != "detect":
        try:
            find_cli(cli)
        except FoloCliNotFoundError as exc:
            missing, install = (_PROGRAM, *missing), f"{exc}; {install}" if missing else str(exc)
    return ExportPlan(spec.name, str(request.weights), str(request.output), dict(request.onnx), steps, missing, install if missing else "", spec.validated)


def _quantize(request: _Request, verbose: bool, cli: Optional[PathLike]) -> ExportResult:
    program, start = find_cli(cli), time.perf_counter()
    request.output.parent.mkdir(parents=True, exist_ok=True)
    record = run_cli(request.quantize_flags(), cli=program, verbose=verbose)[-1]
    return _result(request, {**record, "fused": True}, (request.output,), start)


def _convert(
    request: _Request, driver: Callable[[Job], List[ExportStep]], verbose: bool, lib: Optional[PathLike], cli: Optional[PathLike],
) -> ExportResult:
    spec, output, start = request.format, request.output, time.perf_counter()
    # Next to the output, so that finished files move into place in one step and a failure leaves nothing behind.
    with tempfile.TemporaryDirectory(prefix=".folo-export-", dir=output.parent) as folder:
        work = Path(folder).absolute()  # Relative before Python 3.12, and a converter may run in another folder.
        exported = _start(request, work / "model.onnx", verbose, lib, cli)
        out = work / "out" / output.name
        (out if spec.is_folder else out.parent).mkdir(parents=True)
        specs = tensor_specs(exported.raw_json)
        end_to_end = request.onnx["decode"] and specs[1][0].shape[-1] == 6 and exported.raw_json.get("head") == "o2o"
        for step in driver(request.job(work, out, specs, end_to_end, exported.raw_json)):
            assert step.run is not None
            try:
                step.run(verbose)
            except (FoloError, OSError):
                raise
            except Exception as exc:  # Whatever a converter raises, callers catch one kind of error.
                raise FoloError(f"could not {step.description}: {type(exc).__name__}: {exc}", code="export_failed") from exc
        if spec.name == "tensorrt":  # Both or none: an old card would describe another engine.
            moves = [(out, output), (engine_card(out), engine_card(output))]
            _replace_all(moves, output)
            files = tuple(target for _, target in moves)
        else:
            files = _install(out, output, folder=spec.is_folder)
    return _result(request, exported.raw_json, files, start)


def _is_card(path: Path) -> bool:
    """Whether a file is a model card that an export wrote."""
    try:
        card = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return isinstance(card, dict) and {"names", "outputs", "end_to_end"} <= set(card)


def _require_package(path: Path) -> None:
    """Refuses to replace a folder unless it is empty or a Core ML package with nothing else in it."""
    names = {p.name for p in path.iterdir()} - {".DS_Store"}
    if names and not (names == {"Manifest.json", "Data"} and _is_package(path)):
        raise _invalid_config(f"{path} is a folder with other files in it, not a Core ML package")


def _is_package(path: Path) -> bool:
    """Whether the manifest names a model that ``Data`` holds, and ``Data`` holds nothing that the manifest does not list."""
    data = path / "Data"
    try:
        manifest = json.loads((path / "Manifest.json").read_text(encoding="utf-8"))
        listed = {key: PurePosixPath(entry["path"]) for key, entry in manifest["itemInfoEntries"].items()}
        root = listed[manifest["rootModelIdentifier"]]
    except (OSError, ValueError, LookupError, TypeError, AttributeError):
        return False
    if any(not path.parts or path.is_absolute() or ".." in path.parts for path in listed.values()):
        return False  # An entry for all of `Data`, or for something outside, says nothing about the files.
    found = (p for p in data.rglob("*") if (p.is_symlink() or not p.is_dir()) and p.name != ".DS_Store")
    files = [PurePosixPath(p.relative_to(data).as_posix()) for p in found]
    return root in files and (data / root).is_file() and all({file, *file.parents} & set(listed.values()) for file in files)


def _install(made: Path, output: Path, *, folder: bool) -> Tuple[Path, ...]:
    """Moves what a driver wrote to its place. In an existing folder it replaces only the files it brings."""
    names = [p.relative_to(made) for p in sorted(made.rglob("*")) if p.is_file()] if folder else []
    if made.is_file() or not os.path.lexists(output):
        os.replace(made, output)
    elif not folder:  # A Core ML package is a folder that belongs together.
        _require_package(output)
        _replace_all([(made, output)], output)
    else:
        for name in names:
            blocked = [output / p for p in name.parents if (output / p).exists() and not (output / p).is_dir()]
            if blocked or (output / name).is_dir():
                raise _invalid_config(f"{(blocked or [output / name])[0]} is in the way of the exported {name.as_posix()}")
        _replace_all([(made / name, output / name) for name in names], output)
    return tuple(output / name for name in names) or (output,)


def _replace_all(moves: Sequence[Tuple[Path, Path]], output: Path) -> None:
    """Moves every new file or folder to its place, or none: what it replaces waits next to ``output`` until all are."""
    kept = Path(tempfile.mkdtemp(prefix=".folo-replaced-", dir=output.parent)).absolute()
    try:
        for number, (source, target) in enumerate(moves):
            target.parent.mkdir(parents=True, exist_ok=True)
            if os.path.lexists(target):
                os.replace(target, kept / str(number))
            os.replace(source, target)
    except BaseException as exc:
        try:
            for number, (source, target) in enumerate(moves):
                was_moved, old = not os.path.lexists(source), kept / str(number)
                if was_moved:
                    os.replace(target, source)
                if os.path.lexists(old):
                    os.replace(old, target)
        except OSError as undo:
            raise FoloError(
                f"could not replace {output} ({exc}) nor undo it ({undo}): the previous files are in {kept}", code="export_failed",
            ) from exc
        shutil.rmtree(kept, ignore_errors=True)
        raise
    shutil.rmtree(kept, ignore_errors=True)


def _size(path: Path) -> int:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file()) if path.is_dir() else path.stat().st_size


def _result(request: _Request, record: Mapping[str, Any], files: Tuple[Path, ...], start: float) -> ExportResult:
    data = {
        **record, "path": str(request.output), "bytes": sum(map(_size, files)), "format": request.format.name,
        "dtype": "int8" if request.int8 else "f16" if request.half else "f32", "seconds": time.perf_counter() - start,
        "classes": list(request.classes), "files": [str(f) for f in files], "validated": request.format.validated,
    }
    return replace(ExportResult.from_dict(data), files=tuple(data["files"]), validated=request.format.validated)
