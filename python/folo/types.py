"""Typed dataclasses returned and accepted by the FOLO Python SDK."""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from typing import Any, Callable, ClassVar, Dict, Iterator, Optional, Tuple, Type, TypeVar, Union, overload

_T = TypeVar("_T")


def _opt_float(val: Any) -> Optional[float]:
    return float(val) if val is not None else None


def _str_tuple(val: Any) -> Tuple[str, ...]:
    return tuple(str(x) for x in (val or ()))


_FIELD_CONVS: Dict[str, Tuple[Callable[[Any], Any], Any]] = {
    "str": (str, ""), "int": (int, 0), "float": (float, 0.0), "bool": (bool, False), "Tuple[str, ...]": (_str_tuple, ()),
}


def _from_fields(
    cls: Type[_T], data: Dict[str, Any], *,
    defaults: Optional[Dict[str, Any]] = None,
    convs: Optional[Dict[str, Callable[[Any], Any]]] = None,
    required: Tuple[str, ...] = (), **extra: Any,
) -> _T:
    kw: Dict[str, Any] = dict(extra)
    defs, ov = defaults or {}, convs or {}
    for f in fields(cls):
        if f.name in kw:
            continue
        conv, default = _FIELD_CONVS.get(f.type, (None, None))
        conv = ov.get(f.name, conv)
        raw = data[f.name] if f.name in required else data.get(f.name, defs.get(f.name, default))
        kw[f.name] = conv(raw) if conv is not None else raw
    return cls(**kw)


class _BoxSequence:
    _items_attr: ClassVar[str]

    def _items(self) -> Tuple[DetectionBox, ...]:
        return getattr(self, self._items_attr)

    def __len__(self) -> int:
        return len(self._items())

    def __iter__(self) -> Iterator[DetectionBox]:
        return iter(self._items())

    @overload
    def __getitem__(self, index: int) -> DetectionBox: ...
    @overload
    def __getitem__(self, index: slice) -> Tuple[DetectionBox, ...]: ...
    def __getitem__(self, index: Union[int, slice]) -> Union[DetectionBox, Tuple[DetectionBox, ...]]:
        return self._items()[index]


@dataclass(frozen=True)
class ImageInput:
    """Raw HWC ``uint8`` image buffer passed directly to ``Detector.predict`` / ``predict_batch`` / ``profile``."""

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
        w, h = max(0.0, self.x2 - self.x1), max(0.0, self.y2 - self.y1)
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
        return _from_fields(cls, data)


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
        return _from_fields(cls, data, defaults={"task": "predict"}, convs={"nms_sigma": _opt_float})


@dataclass(frozen=True)
class PredictionResult(_BoxSequence):
    """Single-image detection result returned by :meth:`folo.Detector.predict`."""

    _items_attr = "boxes"
    width: int
    height: int
    boxes: Tuple[DetectionBox, ...]
    timing: Timing
    device: str
    precision: str
    effective: EffectiveInference
    iou_rank_blend: Optional[float] = None
    raw_json: Dict[str, Any] = field(default_factory=dict, repr=False)


@dataclass(frozen=True)
class TrackResult(_BoxSequence):
    """Active tracked objects returned by :meth:`folo.Tracker.update`."""

    _items_attr = "tracks"
    frame_id: int
    active_count: int
    lost_count: int
    tracks: Tuple[DetectionBox, ...]
    raw_json: Dict[str, Any] = field(default_factory=dict, repr=False)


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
        return _from_fields(cls, data, required=("id", "kind", "name", "backend"))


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
        return _from_fields(cls, data, defaults={"in_channels": 3}, raw_json=data)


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
        return _from_fields(cls, data, effective=EffectiveInference.from_dict(data.get("effective") or {}))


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
        return _from_fields(
            cls, data, defaults={"task": "predict"}, checkpoint_profile=cp,
            probe_width=int(probe.get("width", 0)), probe_height=int(probe.get("height", 0)),
            presets=presets, raw_json=data,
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
        return _from_fields(cls, data, raw_json=data)
