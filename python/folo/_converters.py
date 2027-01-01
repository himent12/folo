"""How each deployment tool turns FOLO's ONNX export into its own format.

A driver returns the steps of a conversion without running them, so a plan can be shown, tested and checked for missing
tools on a machine that has none of them. Nothing here is imported before a step runs.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from importlib import import_module
from importlib.util import find_spec
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, NamedTuple, Optional, Sequence, Tuple

from ._serving import (
    PARSER_FILE, TensorSpec, class_labels, deepstream_config, deepstream_makefile, deepstream_parser, triton_config,
)
from ._ffi import _is_strict_int
from ._sources import IMAGE_SUFFIXES
from ._weights import engine_card
from .errors import FoloError, _invalid_config

_MAX_CALIBRATION_IMAGES = 200
# The newest torch that coremltools is tested with. Current versions have dropped the tracing it needs.
COREML_INSTALL = 'pip install coremltools onnx2torch "torch==2.7.*"'


# These packages report their use to their makers, unless this variable was set before they load.
_OPT_OUT = {"onnxruntime": "ORT_DISABLE_TELEMETRY", "openvino": "OPENVINO_TELEMETRY_OPTOUT", "mlflow": "MLFLOW_DISABLE_TELEMETRY"}


def load_package(name: str) -> Any:
    """Imports an optional package without its telemetry. A caller who set the variable, or loaded the package, has decided."""
    quiet = name in _OPT_OUT and name not in sys.modules and os.environ.setdefault(_OPT_OUT[name], "1") == "1"
    package = import_module(name)
    # ONNX Runtime for Windows does not read its variable, only this.
    if quiet and (disable := getattr(package, "disable_telemetry_events", None)) is not None:
        disable()
    return package


@dataclass(frozen=True)
class ExportStep:
    """One step of an export: a program to run, or a call made in this process."""

    description: str
    command: Tuple[str, ...] = ()
    code: str = ""
    run: Optional[Callable[[bool], None]] = field(default=None, repr=False, compare=False)

    def __str__(self) -> str:
        return " ".join(self.command) or self.code


class Tool(NamedTuple):
    """A way to do a conversion: programs (any one of ``commands``) and Python packages (all ``modules``)."""

    commands: Tuple[str, ...] = ()
    modules: Tuple[str, ...] = ()

    @property
    def available(self) -> bool:
        """Whether one of the programs and all of the packages are installed."""
        return (not self.commands or self.program is not None) and all(map(_has_module, self.modules))

    @property
    def program(self) -> Optional[str]:
        """The path of the first of ``commands`` that is on ``PATH``."""
        return next((path for name in self.commands if (path := shutil.which(name))), None)

    def __str__(self) -> str:
        return " + ".join((*self.commands[:1], *self.modules))


def _has_module(name: str) -> bool:
    try:
        return find_spec(name) is not None
    except (ImportError, ValueError):
        return False


class Job(NamedTuple):
    """One conversion. ``out`` is where the driver writes: a file, or a folder that exists already."""

    onnx: Path
    out: Path
    inputs: Tuple[TensorSpec, ...]
    outputs: Tuple[TensorSpec, ...]
    classes: Tuple[str, ...]
    half: bool
    int8: bool
    batch: int
    end_to_end: bool
    #: The size and kind of the network, for formats whose files do not keep them.
    about: Mapping[str, Any]
    options: Mapping[str, Any]
    tool: Tool

    @property
    def shape(self) -> Tuple[int, ...]:
        """The input shape with the open sizes filled in."""
        sizes = (self.batch, 3, self.about["imgsz"], self.about["imgsz"])
        return tuple(size if isinstance(d, str) else d for d, size in zip(self.inputs[0].shape, sizes))


def _program(description: str, command: Sequence[str], *, cwd: Optional[Path] = None) -> ExportStep:
    argv = tuple(command)

    def run(verbose: bool) -> None:
        program = shutil.which(argv[0]) or argv[0]
        try:
            done = subprocess.run(
                (program, *argv[1:]), cwd=cwd, stdin=subprocess.DEVNULL, encoding="utf-8", errors="replace",
                stdout=None if verbose else subprocess.PIPE, stderr=None if verbose else subprocess.STDOUT,
            )
        except OSError as exc:
            raise FoloError(f"cannot run {argv[0]}: {exc}", code="export_failed") from exc
        if done.returncode != 0:
            tail = (done.stdout or "").strip()[-3000:]
            raise FoloError(
                f"{argv[0]} failed with exit code {done.returncode}" + (f":\n{tail}" if tail else ""), code="export_failed",
            )

    return ExportStep(description, command=argv, run=run)


def _call(description: str, code: str, run: Callable[[], None]) -> ExportStep:
    return ExportStep(description, code=code, run=lambda verbose: run())


def _write(folder: Path, name: str, text: str) -> ExportStep:
    def run() -> None:
        path = folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8", newline="\n") as file:  # `write_text` takes no newline before Python 3.10.
            file.write(text)

    return _call(f"write {name}", f"write {folder / name}", run)


def _copy_onnx(job: Job, name: str) -> ExportStep:
    def run() -> None:
        target = job.out / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(job.onnx), str(target))

    return _call(f"add the ONNX model as {name}", f"move {job.onnx} to {job.out / name}", run)


def _model_card(
    job: Job, path: Optional[Path] = None, *, input_name: Optional[str] = None, output_names: Sequence[str] = (),
    input_type: Optional[str] = None,
) -> ExportStep:
    """What a runtime needs to know and the converted files do not say, by default in ``metadata.json``.

    The names are those in the converted model.
    """
    path = path if path is not None else job.out / "metadata.json"
    names = output_names or [t.name for t in job.outputs]
    card = {
        "names": {str(i): name for i, name in enumerate(job.classes)}, "input": input_name or job.inputs[0].name,
        **({"input_type": input_type} if input_type else {}), "shape": list(job.shape),
        "outputs": [{"name": n, "tensor": t.name} for n, t in zip(names, job.outputs)],
        "end_to_end": job.end_to_end, **job.about,
    }
    return _write(path.parent, path.name, json.dumps(card, indent=2, ensure_ascii=False) + "\n")


def _dims(shape: Sequence[int]) -> str:
    return "x".join(map(str, shape))


# --- TensorRT -------------------------------------------------------------------------------------------------------

def reads_fp16_from_the_graph(tool: Tool) -> bool:
    """Whether this TensorRT has no switch for FP16 and takes the types from the graph alone, as 11 and newer do.

    An FP32 graph would give an FP32 engine there. False if the tool is not installed, which only a plan gets to see.
    """
    if not tool.available:
        return False
    if (program := tool.program) is None:
        try:
            return not hasattr(import_module("tensorrt").BuilderFlag, "FP16")
        except (ImportError, OSError, AttributeError) as exc:
            raise FoloError(f"cannot load TensorRT to see how it builds FP16 engines: {exc}", code="export_failed") from exc
    try:
        done = subprocess.run(
            (program, "--help"), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=120,
            encoding="utf-8", errors="replace",
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise FoloError(f"cannot ask trtexec how it builds FP16 engines: {exc}", code="export_failed") from exc
    # A list that was cut off could lack the switch of a version that has it.
    if done.returncode != 0 or re.search(r"^\s*--saveEngine\b", done.stdout, re.MULTILINE) is None:
        raise FoloError(
            f"trtexec --help does not list its options (exit code {done.returncode}):\n{done.stdout.strip()[-3000:]}", code="export_failed",
        )
    return re.search(r"^\s*--fp16\b", done.stdout, re.MULTILINE) is None


def _require_fp16(layers: Sequence[Any]) -> None:
    """Refuses an engine whose convolutions do not run in FP16, by the list of layers it gives with detailed profiling.

    Only convolutions count: the decode at the end of FOLO's FP16 graph keeps some steps in FP32.
    """
    def is_convolution(layer: Mapping[str, Any]) -> bool:
        kind, pattern = " ".join(str(layer[k]) for k in ("LayerType", "ParameterType") if layer.get(k)), "conv(?!ert)|corr"
        # TensorRT 11 calls them `correlation`, or `fusion` when one is joined with the steps after it, which only its name tells.
        # Next to another kind a name does not count, because it comes from the graph and can say anything.
        if re.search(pattern, kind, re.IGNORECASE):
            return True
        return kind.lower() in ("", "fusion") and re.search(pattern, str(layer.get("Name")), re.IGNORECASE) is not None

    def reads(layer: Mapping[str, Any]) -> List[str]:
        # TensorRT 10 has the type inside the format.
        types = [str(t.get("Datatype") or t.get("Format/Datatype") or t.get("Format")) for t in layer.get("Inputs") or ()]
        return types or ["no type at all"]

    found = [reads(layer) for layer in layers if isinstance(layer, dict) and is_convolution(layer)] or [reads({})]
    types = {t for each in found for t in each}
    if not all(re.search(r"\b(half|fp16|float16)\b", t, re.IGNORECASE) for t in types):
        raise FoloError(
            f"TensorRT built an engine whose convolutions should read FP16, but it lists {', '.join(sorted(types))}", code="export_failed",
        )


def _engine_steps(job: Job, target: Path) -> List[ExportStep]:
    image, dynamic = job.inputs[0], isinstance(job.inputs[0].shape[0], str)
    smallest = (1, *job.shape[1:])
    description = "build the TensorRT engine for this GPU"
    switch = job.half and image.dtype != "float16"
    if switch and not job.tool.available:
        description += " (TensorRT 11 and newer: without --fp16, from an FP16 graph)"
    if job.tool.commands:
        command = ["trtexec", f"--onnx={job.onnx}", f"--saveEngine={target}"]
        if switch:
            command.append("--fp16")
        if dynamic:
            command += [
                f"--{bound}Shapes={image.name}:{_dims(shape)}"
                for bound, shape in (("min", smallest), ("opt", job.shape), ("max", job.shape))
            ]
        return [_program(description, command)]

    def build() -> None:
        trt = import_module("tensorrt")
        logger = trt.Logger(trt.Logger.WARNING)
        builder = trt.Builder(logger)
        # TensorRT 10 has only explicit batches and no longer defines the flag.
        explicit = getattr(trt.NetworkDefinitionCreationFlag, "EXPLICIT_BATCH", None)
        network = builder.create_network(*(() if explicit is None else (1 << int(explicit),)))
        parser = trt.OnnxParser(network, logger)
        if not parser.parse(job.onnx.read_bytes()):
            errors = "; ".join(str(parser.get_error(i)) for i in range(parser.num_errors))
            raise FoloError(f"TensorRT cannot read the ONNX model: {errors}", code="export_failed")
        config = builder.create_builder_config()
        if switch:
            config.set_flag(trt.BuilderFlag.FP16)
        elif job.half:
            config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED  # Otherwise the engine does not tell its types.
        if dynamic:
            profile = builder.create_optimization_profile()
            profile.set_shape(image.name, smallest, job.shape, job.shape)
            config.add_optimization_profile(profile)
        if (engine := builder.build_serialized_network(network, config)) is None:
            raise FoloError("TensorRT could not build an engine from the ONNX model", code="export_failed")
        if job.half and not switch:
            inspector = trt.Runtime(logger).deserialize_cuda_engine(engine).create_engine_inspector()
            _require_fp16(json.loads(inspector.get_engine_information(trt.LayerInformationFormat.JSON))["Layers"])
        target.write_bytes(bytes(engine))

    code = f"tensorrt.Builder(...).build_serialized_network({str(job.onnx)!r}) -> {str(target)!r}"
    return [_call(description, code, build)]


def tensorrt(job: Job) -> List[ExportStep]:
    """A TensorRT engine for this machine's GPU, with ``trtexec`` or the ``tensorrt`` package, and a model card next to it."""
    dtype = "float16" if job.inputs[0].dtype == "float16" else "float32"
    return [*_engine_steps(job, job.out), _model_card(job, engine_card(job.out), input_type=dtype)]


# --- Python converters ----------------------------------------------------------------------------------------------

def openvino(job: Job) -> List[ExportStep]:
    """A folder with OpenVINO IR (``model.xml`` and ``model.bin``) and a model card."""
    xml = job.out / "model.xml"

    def convert() -> None:
        ov = load_package("openvino")
        ov.save_model(ov.convert_model(str(job.onnx)), str(xml), compress_to_fp16=job.half)

    code = f"openvino.save_model(openvino.convert_model({str(job.onnx)!r}), {str(xml)!r}, compress_to_fp16={job.half})"
    return [_call("convert to OpenVINO IR", code, convert), _model_card(job)]


def coreml(job: Job) -> List[ExportStep]:
    """A Core ML package that takes an image, through a traced PyTorch copy of the graph."""
    def convert() -> None:
        ct, torch, onnx2torch = (import_module(m) for m in ("coremltools", "torch", "onnx2torch"))
        if not hasattr(torch.jit, "trace"):
            raise FoloError(
                f"coremltools reads traced models, and torch {torch.__version__} can no longer trace: {COREML_INSTALL}",
                code="export_failed",
            )
        network = onnx2torch.convert(str(job.onnx)).eval()
        with torch.no_grad():
            traced = torch.jit.trace(network, torch.rand(*job.shape), check_trace=False)
        # An image input: Core ML scales its 0..255 pixels to the 0..1 the model reads.
        image = ct.ImageType(name=job.inputs[0].name, shape=job.shape, scale=1 / 255, color_layout=ct.colorlayout.RGB)
        model = ct.convert(
            traced, inputs=[image], outputs=[ct.TensorType(name=t.name) for t in job.outputs], convert_to="mlprogram",
            compute_precision=ct.precision.FLOAT16 if job.half else ct.precision.FLOAT32,
        )
        model.user_defined_metadata["names"] = json.dumps({str(i): n for i, n in enumerate(job.classes)}, ensure_ascii=False)
        model.save(str(job.out))

    precision = "FLOAT16" if job.half else "FLOAT32"
    code = f"coremltools.convert(torch.jit.trace(onnx2torch.convert({str(job.onnx)!r}), ...), compute_precision={precision})"
    return [_call("convert to a Core ML package", code, convert)]


def rknn(job: Job) -> List[ExportStep]:
    """A model for a Rockchip NPU, with ``int8`` calibrated on the images of ``data``."""
    target, data = str(job.options.get("target", "rk3588")), job.options.get("data")

    def convert() -> None:
        converter = import_module("rknn.api").RKNN(verbose=False)

        def check(code: int, what: str) -> None:
            if code != 0:
                raise FoloError(f"RKNN could not {what} (error {code})", code="export_failed")

        try:
            check(converter.config(mean_values=[[0, 0, 0]], std_values=[[255, 255, 255]], target_platform=target), "set the target")
            check(converter.load_onnx(model=str(job.onnx)), "read the ONNX model")
            dataset = {"dataset": str(_calibration_list(Path(str(data)), job.onnx.parent))} if job.int8 else {}
            check(converter.build(do_quantization=job.int8, **dataset), "build the model")
            check(converter.export_rknn(str(job.out)), "write the model")
        finally:
            converter.release()

    code = f"rknn.api.RKNN().build(do_quantization={job.int8}) for {target}"
    return [_call(f"convert for the {target} NPU", code, convert)]


def _calibration_list(data: Path, work: Path) -> Path:
    """RKNN's list of calibration images: ``data`` itself when it is a text file, else the images in that folder."""
    if data.is_file() and data.suffix.lower() not in (".yaml", ".yml"):  # A dataset file lists folders, not images.
        return data
    images = sorted(p for p in data.rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES) if data.is_dir() else []
    if not images:
        raise _invalid_config(f"int8 calibration needs a folder of images or a text file that lists them, got {data}")
    listing = work / "calibration.txt"
    # Evenly spaced, because neighbouring files are often frames of one video.
    chosen = images[:: max(1, -(-len(images) // _MAX_CALIBRATION_IMAGES))]
    listing.write_text("".join(f"{os.path.abspath(p)}\n" for p in chosen), encoding="utf-8")
    return listing


# --- Command-line converters ----------------------------------------------------------------------------------------

def tflite(job: Job) -> List[ExportStep]:
    """A TensorFlow Lite file, with ``onnx2tf``. Its input is NHWC."""
    folder = job.onnx.parent / "tflite"
    written = folder / f"{job.onnx.stem}_float{16 if job.half else 32}.tflite"

    def keep() -> None:
        if not written.is_file():
            raise FoloError(f"onnx2tf did not write {written.name}", code="export_failed")
        shutil.move(str(written), str(job.out))

    return [
        _program("convert to TensorFlow Lite (NHWC input)", ("onnx2tf", "-i", str(job.onnx), "-o", str(folder), "-n")),
        _call("keep the wanted precision", f"move {written} to {job.out}", keep),
    ]


def ncnn(job: Job) -> List[ExportStep]:
    """A folder with an ncnn network and a model card, with ``pnnx`` or the older ``onnx2ncnn``."""
    param, weights = job.out / "model.ncnn.param", job.out / "model.ncnn.bin"
    if job.tool.commands[0] == "onnx2ncnn":
        return [_program("convert to ncnn", ("onnx2ncnn", str(job.onnx), str(param), str(weights))), _model_card(job)]
    convert = _program("convert to ncnn", (
        "pnnx", str(job.onnx), f"inputshape=[{','.join(map(str, job.shape))}]", f"ncnnparam={param}", f"ncnnbin={weights}",
        f"fp16={int(job.half)}",
    ), cwd=job.onnx.parent)
    # pnnx numbers the inputs and outputs instead of keeping their names.
    return [convert, _model_card(job, input_name="in0", output_names=[f"out{i}" for i in range(len(job.outputs))])]


def mnn(job: Job) -> List[ExportStep]:
    """An MNN file. ``int8`` only quantizes the weights, so it needs no images."""
    program = next((name for name in job.tool.commands if shutil.which(name)), job.tool.commands[0])
    command = [program, "-f", "ONNX", "--modelFile", str(job.onnx), "--MNNModel", str(job.out), "--bizCode", "folo"]
    if job.half:
        command.append("--fp16")
    if job.int8:
        command += ["--weightQuantBits", "8"]
    return [_program("convert to MNN", command)]


# --- Serving configurations -----------------------------------------------------------------------------------------

def _pick(options: Mapping[str, Any], *names: str) -> Dict[str, Any]:
    return {name: options[name] for name in names if options.get(name) is not None}


def triton(job: Job) -> List[ExportStep]:
    """A model repository for Triton Inference Server, which runs the ONNX file or a TensorRT engine."""
    name, version = str(job.options["name"]), job.options.get("version", 1)
    if name in ("", ".", "..") or any(c in name for c in "/\\") or not _is_strict_int(version) or version < 1:
        raise _invalid_config(f"Triton needs a folder name and a version of at least 1, got name={name!r} version={version!r}")
    backend = job.options.get("backend", "onnxruntime")
    config = triton_config(
        name, job.inputs, job.outputs, backend=backend, half=job.half,
        **_pick(job.options, "max_batch_size", "preferred_batch_sizes", "max_queue_delay_us", "instances", "gpus", "cpu", "tensorrt"),
    )
    steps = [_write(job.out / name, "config.pbtxt", config), _write(job.out / name, "labels.txt", class_labels(job.classes))]
    if backend == "onnxruntime":
        return [*steps, _copy_onnx(job, f"{name}/{version}/model.onnx")]
    folder = job.out / name / str(version)
    prepare = _call("make the version folder", f"mkdir {folder}", lambda: folder.mkdir(parents=True, exist_ok=True))
    return [*steps, prepare, *_engine_steps(job, folder / "model.plan")]


def deepstream(job: Job) -> List[ExportStep]:
    """A folder for DeepStream's ``nvinfer``: the ONNX file, its configuration, and a box parser to build with ``make``."""
    config = deepstream_config(
        job.inputs, job.outputs, num_classes=len(job.classes), end_to_end=job.end_to_end, batch=job.batch, half=job.half,
        **_pick(job.options, "conf", "iou", "max_det", "gpu_id", "interval", "gie_unique_id"),
    )
    return [
        _write(job.out, "config_infer_primary_folo.txt", config), _write(job.out, "labels.txt", class_labels(job.classes)),
        _write(job.out, PARSER_FILE, deepstream_parser()),
        _write(job.out, "Makefile", deepstream_makefile(end_to_end=job.end_to_end)), _copy_onnx(job, "model.onnx"),
    ]
