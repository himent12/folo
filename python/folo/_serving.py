"""Deployment folders for NVIDIA Triton and DeepStream, written from an ONNX export with the standard library only."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from .errors import _invalid_config

Dim = Union[int, str]
_TRITON_TYPES = {"float": "TYPE_FP32", "float16": "TYPE_FP16"}  # As ONNX names them.
PARSER_FILE, PARSER_LIB, PARSER_FUNCTION = "nvdsinfer_folo_parser.cpp", "libnvdsinfer_folo_parser.so", "NvDsInferParseFolo"


@dataclass(frozen=True)
class TensorSpec:
    """One input or output of an exported graph. A symbolic dimension is a string."""

    name: str
    dtype: str
    shape: Tuple[Dim, ...]

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> TensorSpec:
        """Reads one entry of ``inputs`` or ``outputs`` in the ONNX export's record."""
        shape = tuple(d if isinstance(d, str) else int(d) for d in data["shape"])
        return cls(str(data["name"]), str(data["dtype"]), shape)


def tensor_specs(onnx_json: Mapping[str, Any]) -> Tuple[Tuple[TensorSpec, ...], Tuple[TensorSpec, ...]]:
    """The inputs and outputs that ``folo.export(..., "onnx", ...)`` reports in ``raw_json``."""
    inputs, outputs = (tuple(TensorSpec.from_dict(t) for t in onnx_json[key]) for key in ("inputs", "outputs"))
    return inputs, outputs


def _quoted(text: str) -> str:
    """A protobuf text format string literal."""
    out = []
    for char in text:
        if char in '"\\':
            out.append("\\" + char)
        elif char.isprintable():
            out.append(char)
        else:
            out.extend(f"\\{byte:03o}" for byte in char.encode("utf-8"))
    return '"' + "".join(out) + '"'


def _triton_tensor(tensor: TensorSpec, *, batched: bool) -> str:
    if (dtype := _TRITON_TYPES.get(tensor.dtype)) is None:
        raise _invalid_config(f"Triton has no type for the {tensor.dtype} tensor `{tensor.name}`")
    if batched and isinstance(tensor.shape[0], int):
        raise _invalid_config(
            f"Triton can only batch a model with a dynamic batch dimension, but `{tensor.name}` is {list(tensor.shape)}: "
            "export with dynamic_batch=True or use max_batch_size=0"
        )
    # With batching on, Triton adds the batch dimension itself.
    dims = ", ".join(str(d) if isinstance(d, int) else "-1" for d in tensor.shape[1 if batched else 0 :])
    return f"  {{\n    name: {_quoted(tensor.name)}\n    data_type: {dtype}\n    dims: [ {dims} ]\n  }}"


def _positive(name: str, value: Any, *, zero: bool = False) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < (0 if zero else 1):
        raise _invalid_config(f"{name} must be an integer of at least {0 if zero else 1}, got {value!r}")
    return value


def triton_config(
    name: str, inputs: Sequence[TensorSpec], outputs: Sequence[TensorSpec], *, backend: str = "onnxruntime",
    max_batch_size: int = 8, preferred_batch_sizes: Optional[Sequence[int]] = None, max_queue_delay_us: int = 2000,
    instances: int = 1, gpus: Sequence[int] = (), cpu: bool = False, tensorrt: bool = False, half: bool = False,
) -> str:
    """The ``config.pbtxt`` of a model repository for Triton's ``onnxruntime`` or ``tensorrt`` backend.

    ``max_batch_size=0`` turns batching off. ``tensorrt=True`` makes ONNX Runtime run the graph through TensorRT,
    in FP16 with ``half=True``. Otherwise the precision is that of the exported file.
    """
    if backend not in ("onnxruntime", "tensorrt"):
        raise _invalid_config(f"Triton backend must be onnxruntime or tensorrt, got {backend!r}")
    if cpu and (tensorrt or backend == "tensorrt" or gpus):
        raise _invalid_config("a CPU instance group cannot use TensorRT or list GPUs")
    if tensorrt and backend == "tensorrt":
        raise _invalid_config("tensorrt=True is an option of the onnxruntime backend; the tensorrt backend always uses it")
    batched = _positive("max_batch_size", max_batch_size, zero=True) > 0
    blocks = [f"name: {_quoted(name)}", f'backend: "{backend}"', f"max_batch_size: {max_batch_size}"]
    for label, tensors in (("input", inputs), ("output", outputs)):
        blocks.append(f"{label} [\n" + ",\n".join(_triton_tensor(t, batched=batched) for t in tensors) + "\n]")
    group = [f"    count: {_positive('instances', instances)}", f"    kind: {'KIND_CPU' if cpu else 'KIND_GPU'}"]
    if gpus:
        group.append(f"    gpus: [ {', '.join(str(_positive('gpus', g, zero=True)) for g in gpus)} ]")
    blocks.append("instance_group [\n  {\n" + "\n".join(group) + "\n  }\n]")
    if batched and max_batch_size > 1:
        sizes = preferred_batch_sizes if preferred_batch_sizes is not None else (max_batch_size,)
        for size in sizes:
            if _positive("preferred_batch_sizes", size) > max_batch_size:
                raise _invalid_config(f"preferred batch size {size} is over max_batch_size {max_batch_size}")
        lines = [f"  preferred_batch_size: [ {', '.join(map(str, sizes))} ]"] if sizes else []
        lines.append(f"  max_queue_delay_microseconds: {_positive('max_queue_delay_us', max_queue_delay_us, zero=True)}")
        blocks.append("dynamic_batching {\n" + "\n".join(lines) + "\n}")
    if tensorrt:
        blocks.append(
            "optimization {\n  execution_accelerators {\n    gpu_execution_accelerator: [\n      {\n"
            '        name: "tensorrt"\n'
            f'        parameters {{ key: "precision_mode" value: "{"FP16" if half else "FP32"}" }}\n'
            "      }\n    ]\n  }\n}"
        )
    return "\n".join(blocks) + "\n"


def class_labels(classes: Sequence[str]) -> str:
    """One class name per line. A line break in a name would shift later classes, and DeepStream cuts names at ``;``."""
    return "".join(" ".join(name.replace(";", ",").split()) + "\n" for name in classes)


def deepstream_config(
    inputs: Sequence[TensorSpec], outputs: Sequence[TensorSpec], *, num_classes: int, end_to_end: bool,
    onnx_file: str = "model.onnx", batch: int = 1, half: bool = False, conf: float = 0.25, iou: float = 0.7,
    max_det: int = 300, gpu_id: int = 0, interval: int = 0, gie_unique_id: int = 1,
) -> str:
    """The ``config_infer_primary_folo.txt`` of DeepStream's ``nvinfer`` for a decoded FOLO export."""
    image, detections = inputs[0], outputs[0]
    if len(outputs) != 1 or detections.name != "detections":
        raise _invalid_config("DeepStream needs the decoded `detections` output: export with decode=True")
    _, channels, height, width = image.shape
    if not all(isinstance(d, int) for d in (channels, height, width)):
        raise _invalid_config("DeepStream needs a fixed input height and width: export without dynamic or dynamic_hw")
    for name, value in (("conf", conf), ("iou", iou)):
        if not 0.0 <= value <= 1.0:
            raise _invalid_config(f"{name} must be in 0..=1, got {value}")
    properties: Dict[str, Any] = {
        "gpu-id": _positive("gpu_id", gpu_id, zero=True),
        # FOLO reads RGB in [0, 1]: 1 / 255, no mean.
        "net-scale-factor": "0.0039215697906911373", "model-color-format": 0,
        # The name nvinfer saves the engine it builds under, so that the next start finds it.
        "onnx-file": onnx_file, "model-engine-file": f"{onnx_file}_b{batch}_gpu{gpu_id}_{'fp16' if half else 'fp32'}.engine",
        "labelfile-path": "labels.txt",
        "batch-size": _positive("batch", batch), "infer-dims": f"{channels};{height};{width}",
        "network-mode": 2 if half else 0, "num-detected-classes": _positive("num_classes", num_classes),
        "interval": _positive("interval", interval, zero=True), "gie-unique-id": _positive("gie_unique_id", gie_unique_id),
        "process-mode": 1, "network-type": 0,
        # A one-to-one head has no duplicates to suppress.
        "cluster-mode": 4 if end_to_end else 2,
        # FOLO centres the image on its canvas.
        "maintain-aspect-ratio": 1, "symmetric-padding": 1,
        "output-blob-names": detections.name,
        "parse-bbox-func-name": PARSER_FUNCTION, "custom-lib-path": PARSER_LIB,
    }
    limits: Dict[str, Any] = {"pre-cluster-threshold": conf, "topk": _positive("max_det", max_det)}
    if not end_to_end:
        limits["nms-iou-threshold"] = iou
    sections: List[Tuple[str, Dict[str, Any]]] = [("property", properties), ("class-attrs-all", limits)]
    return "\n".join(f"[{name}]\n" + "".join(f"{k}={v}\n" for k, v in keys.items()) for name, keys in sections)


def deepstream_parser() -> str:
    """The C++ source of the box parser that the config names."""
    return (Path(__file__).resolve().parent / "_templates" / PARSER_FILE).read_text(encoding="utf-8")


def deepstream_makefile(*, end_to_end: bool) -> str:
    """Builds the parser against an installed DeepStream SDK."""
    return (
        "# Builds the FOLO box parser. DEEPSTREAM is the installed SDK, CUDA the CUDA toolkit.\n"
        "DEEPSTREAM ?= /opt/nvidia/deepstream/deepstream\nCUDA ?= /usr/local/cuda\nCXX ?= g++\n\n"
        f"{PARSER_LIB}: {PARSER_FILE}\n"
        f"\t$(CXX) -std=c++17 -O2 -Wall -fPIC -shared -DFOLO_END_TO_END={int(end_to_end)} "
        "-I$(DEEPSTREAM)/sources/includes -I$(CUDA)/include -o $@ $<\n\n"
        f"clean:\n\trm -f {PARSER_LIB}\n\n.PHONY: clean\n"
    )
