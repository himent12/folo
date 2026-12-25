"""Typed dataclasses returned and accepted by the FOLO Python SDK."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Iterator, Optional, Tuple, Union, overload


@dataclass(frozen=True)
class ImageInput:
    """Raw HWC ``uint8`` image buffer passed directly to ``Detector.predict`` / ``predict_batch`` / ``profile``.

    Attributes:
        data: Contiguous or row-strided byte buffer (``bytes``, ``bytearray``, or ``memoryview``).
        width: Image width in pixels (``> 0``).
        height: Image height in pixels (``> 0``).
        channels: Channel count: ``3`` (RGB) or ``4`` (RGBA).
        stride_bytes: Row stride in bytes; ``0`` means tightly packed (``width * channels``).
        bgr: If ``True``, channels 0 and 2 are swapped (BGR/BGRA -> RGB/RGBA) before inference.
    """

    data: Union[bytes, bytearray, memoryview]
    width: int
    height: int
    channels: int = 3
    stride_bytes: int = 0
    bgr: bool = False


@dataclass(frozen=True)
class DetectionBox:
    """One detected or tracked bounding box in original image pixel coordinates."""

    x1: float
    y1: float
    x2: float
    y2: float
    conf: float
    class_id: int
    class_name: str = ""
    track_id: Optional[int] = None
    age: Optional[int] = None
    hits: Optional[int] = None

    @property
    def score(self) -> float:
        """Confidence score in ``[0, 1]`` (alias for :attr:`conf`)."""
        return self.conf

    @property
    def xyxy(self) -> Tuple[float, float, float, float]:
        """Corner coordinates ``(x1, y1, x2, y2)`` in original image pixels."""
        return (self.x1, self.y1, self.x2, self.y2)

    @property
    def xywh(self) -> Tuple[float, float, float, float]:
        """Center-size coordinates ``(cx, cy, width, height)`` in original image pixels."""
        w = max(0.0, self.x2 - self.x1)
        h = max(0.0, self.y2 - self.y1)
        return (self.x1 + 0.5 * w, self.y1 + 0.5 * h, w, h)

    @property
    def tlwh(self) -> Tuple[float, float, float, float]:
        """Top-left-size coordinates ``(x1, y1, width, height)`` in original image pixels."""
        return (self.x1, self.y1, max(0.0, self.x2 - self.x1), max(0.0, self.y2 - self.y1))

    @property
    def area(self) -> float:
        """Box area in square pixels."""
        return max(0.0, self.x2 - self.x1) * max(0.0, self.y2 - self.y1)


@dataclass(frozen=True)
class Timing:
    """Per-stage inference timing breakdown in milliseconds."""

    preprocess_ms: float
    inference_ms: float
    postprocess_ms: float
    total_ms: float

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> Timing:
        return cls(
            preprocess_ms=float(data.get("preprocess_ms", 0.0)),
            inference_ms=float(data.get("inference_ms", 0.0)),
            postprocess_ms=float(data.get("postprocess_ms", 0.0)),
            total_ms=float(data.get("total_ms", 0.0)),
        )


@dataclass(frozen=True)
class EffectiveInference:
    """Resolved inference settings actually executed for a prediction or profile entry."""

    preset: Optional[str]
    task: str
    checkpoint_profile: str
    imgsz: int
    rect: bool
    conf: float
    iou: float
    max_det: int
    multi_label: bool
    head: str
    fusion: str
    fusion_iou: float
    score: str
    nms_kind: str
    nms_sigma: Optional[float]
    iou_alpha: float
    refine_edges: bool
    overrides: Tuple[str, ...] = ()
    notes: Tuple[str, ...] = ()

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> EffectiveInference:
        raw_sigma = data.get("nms_sigma")
        return cls(
            preset=data.get("preset"),
            task=str(data.get("task", "predict")),
            checkpoint_profile=str(data.get("checkpoint_profile", "")),
            imgsz=int(data.get("imgsz", 0)),
            rect=bool(data.get("rect", False)),
            conf=float(data.get("conf", 0.0)),
            iou=float(data.get("iou", 0.0)),
            max_det=int(data.get("max_det", 0)),
            multi_label=bool(data.get("multi_label", False)),
            head=str(data.get("head", "")),
            fusion=str(data.get("fusion", "")),
            fusion_iou=float(data.get("fusion_iou", 0.0)),
            score=str(data.get("score", "")),
            nms_kind=str(data.get("nms_kind", "")),
            nms_sigma=float(raw_sigma) if raw_sigma is not None else None,
            iou_alpha=float(data.get("iou_alpha", 0.0)),
            refine_edges=bool(data.get("refine_edges", False)),
            overrides=tuple(str(x) for x in data.get("overrides", ())),
            notes=tuple(str(x) for x in data.get("notes", ())),
        )


@dataclass(frozen=True)
class PredictionResult:
    """Single-image detection result returned by :meth:`folo.Detector.predict`."""

    width: int
    height: int
    boxes: Tuple[DetectionBox, ...]
    timing: Timing
    device: str
    precision: str
    effective: EffectiveInference
    iou_rank_blend: Optional[float] = None
    raw_json: Dict[str, Any] = field(default_factory=dict, repr=False)

    def __len__(self) -> int:
        return len(self.boxes)

    def __iter__(self) -> Iterator[DetectionBox]:
        return iter(self.boxes)

    @overload
    def __getitem__(self, index: int) -> DetectionBox: ...

    @overload
    def __getitem__(self, index: slice) -> Tuple[DetectionBox, ...]: ...

    def __getitem__(self, index: Union[int, slice]) -> Union[DetectionBox, Tuple[DetectionBox, ...]]:
        return self.boxes[index]


@dataclass(frozen=True)
class TrackResult:
    """Active tracked objects returned by :meth:`folo.Tracker.update`."""

    frame_id: int
    active_count: int
    lost_count: int
    tracks: Tuple[DetectionBox, ...]
    raw_json: Dict[str, Any] = field(default_factory=dict, repr=False)

    def __len__(self) -> int:
        return len(self.tracks)

    def __iter__(self) -> Iterator[DetectionBox]:
        return iter(self.tracks)

    @overload
    def __getitem__(self, index: int) -> DetectionBox: ...

    @overload
    def __getitem__(self, index: slice) -> Tuple[DetectionBox, ...]: ...

    def __getitem__(self, index: Union[int, slice]) -> Union[DetectionBox, Tuple[DetectionBox, ...]]:
        return self.tracks[index]


@dataclass(frozen=True)
class DeviceInfo:
    """One compute device reported by :func:`folo.devices`."""

    id: str
    kind: str
    name: str
    backend: str
    ordinal: Optional[int] = None
    device_type: Optional[str] = None
    memory_bytes: Optional[int] = None
    shader_f16: bool = False
    tensor_cores: bool = False
    int8_kernel: Optional[str] = None
    int8_fast: Optional[bool] = None

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> DeviceInfo:
        return cls(
            id=str(data["id"]),
            kind=str(data["kind"]),
            name=str(data["name"]),
            backend=str(data["backend"]),
            ordinal=data.get("ordinal"),
            device_type=data.get("device_type"),
            memory_bytes=data.get("memory_bytes"),
            shader_f16=bool(data.get("shader_f16", False)),
            tensor_cores=bool(data.get("tensor_cores", False)),
            int8_kernel=data.get("int8_kernel"),
            int8_fast=data.get("int8_fast"),
        )


@dataclass(frozen=True)
class DevicesReport:
    """Compute device inventory returned by :func:`folo.devices`."""

    default_device: str
    devices: Tuple[DeviceInfo, ...]
    raw_json: Dict[str, Any] = field(default_factory=dict, repr=False)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> DevicesReport:
        return cls(
            default_device=str(data.get("default_device", "cpu")),
            devices=tuple(DeviceInfo.from_dict(d) for d in data.get("devices", ())),
            raw_json=data,
        )


@dataclass(frozen=True)
class DetectorInfo:
    """Loaded checkpoint metadata returned by :attr:`folo.Detector.info`."""

    arch: str
    family: str
    scale: str
    task: str
    device: str
    adapter: Optional[str]
    precision: str
    precision_fallback: Optional[str]
    tensor_cores: bool
    tensor_cores_status: Optional[str]
    imgsz: int
    model_imgsz: int
    in_channels: int
    num_classes: int
    classes: Tuple[str, ...]
    head_mode: str
    has_o2o: bool
    has_iou_head: bool
    coco_fit: bool
    checkpoint_profile: str
    is_int8: bool
    raw_json: Dict[str, Any] = field(default_factory=dict, repr=False)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> DetectorInfo:
        return cls(
            arch=str(data.get("arch", "")),
            family=str(data.get("family", "")),
            scale=str(data.get("scale", "")),
            task=str(data.get("task", "")),
            device=str(data.get("device", "")),
            adapter=data.get("adapter"),
            precision=str(data.get("precision", "")),
            precision_fallback=data.get("precision_fallback"),
            tensor_cores=bool(data.get("tensor_cores", False)),
            tensor_cores_status=data.get("tensor_cores_status"),
            imgsz=int(data.get("imgsz", 0)),
            model_imgsz=int(data.get("model_imgsz", 0)),
            in_channels=int(data.get("in_channels", 3)),
            num_classes=int(data.get("num_classes", 0)),
            classes=tuple(str(c) for c in data.get("classes", ())),
            head_mode=str(data.get("head_mode", "")),
            has_o2o=bool(data.get("has_o2o", False)),
            has_iou_head=bool(data.get("has_iou_head", False)),
            coco_fit=bool(data.get("coco_fit", False)),
            checkpoint_profile=str(data.get("checkpoint_profile", "")),
            is_int8=bool(data.get("is_int8", False)),
            raw_json=data,
        )


@dataclass(frozen=True)
class PresetProfileEntry:
    """Measured latency summary for one inference preset in :class:`ProfileReport`."""

    preset: str
    median_ms: float
    p90_ms: float
    p95_ms: float
    min_ms: float
    max_ms: float
    preprocess_ms: float
    inference_ms: float
    postprocess_ms: float
    mean_detections: float
    meets_budget: Optional[bool]
    effective: EffectiveInference

    @property
    def fps(self) -> float:
        """Throughput derived from :attr:`median_ms` (``1000.0 / median_ms``), or ``0.0`` if non-positive."""
        return 1000.0 / self.median_ms if self.median_ms > 0.0 else 0.0

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> PresetProfileEntry:
        return cls(
            preset=str(data.get("preset", "")),
            median_ms=float(data.get("median_ms", 0.0)),
            p90_ms=float(data.get("p90_ms", 0.0)),
            p95_ms=float(data.get("p95_ms", 0.0)),
            min_ms=float(data.get("min_ms", 0.0)),
            max_ms=float(data.get("max_ms", 0.0)),
            preprocess_ms=float(data.get("preprocess_ms", 0.0)),
            inference_ms=float(data.get("inference_ms", 0.0)),
            postprocess_ms=float(data.get("postprocess_ms", 0.0)),
            mean_detections=float(data.get("mean_detections", 0.0)),
            meets_budget=data.get("meets_budget"),
            effective=EffectiveInference.from_dict(data.get("effective") or {}),
        )


@dataclass(frozen=True)
class ProfileReport:
    """Hardware latency-budget preset profile returned by :meth:`folo.Detector.profile`."""

    arch: str
    model_id: Optional[str]
    device: str
    precision: str
    task: str
    checkpoint_profile: str
    probe_source: str
    probe_width: int
    probe_height: int
    warmup: int
    repeats: int
    recommended: str
    selected: str
    overridden: bool
    meets_budget: Optional[bool]
    budget_ms: Optional[float]
    reason: str
    presets: Tuple[PresetProfileEntry, ...]
    raw_json: Dict[str, Any] = field(default_factory=dict, repr=False)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> ProfileReport:
        probe = data.get("probe_size") or {}
        presets = tuple(PresetProfileEntry.from_dict(p) for p in data.get("presets", ()))
        cp = str(data.get("checkpoint_profile") or (presets[0].effective.checkpoint_profile if presets else ""))
        return cls(
            arch=str(data.get("arch", "")),
            model_id=data.get("model_id"),
            device=str(data.get("device", "")),
            precision=str(data.get("precision", "")),
            task=str(data.get("task", "predict")),
            checkpoint_profile=cp,
            probe_source=str(data.get("probe_source", "")),
            probe_width=int(probe.get("width", 0)),
            probe_height=int(probe.get("height", 0)),
            warmup=int(data.get("warmup", 0)),
            repeats=int(data.get("repeats", 0)),
            recommended=str(data.get("recommended", "")),
            selected=str(data.get("selected", "")),
            overridden=bool(data.get("overridden", False)),
            meets_budget=data.get("meets_budget"),
            budget_ms=data.get("budget_ms"),
            reason=str(data.get("reason", "")),
            presets=presets,
            raw_json=data,
        )


@dataclass(frozen=True)
class ExportResult:
    """Summary returned by :func:`folo.export`."""

    path: str
    bytes: int
    format: str
    dtype: str
    fused: bool
    source: str
    arch: str
    classes: Tuple[str, ...]
    coco_fit: bool
    seconds: float
    opset: Optional[int] = None
    imgsz: Optional[int] = None
    raw_json: Dict[str, Any] = field(default_factory=dict, repr=False)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> ExportResult:
        return cls(
            path=str(data.get("path", "")),
            bytes=int(data.get("bytes", 0)),
            format=str(data.get("format", "")),
            dtype=str(data.get("dtype", "")),
            fused=bool(data.get("fused", False)),
            source=str(data.get("source", "")),
            arch=str(data.get("arch", "")),
            classes=tuple(str(c) for c in data.get("classes", ())),
            coco_fit=bool(data.get("coco_fit", False)),
            seconds=float(data.get("seconds", 0.0)),
            opset=data.get("opset"),
            imgsz=data.get("imgsz"),
            raw_json=data,
        )
