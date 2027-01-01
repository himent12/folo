"""Typed dataclasses returned and accepted by the FOLO Python SDK."""

from __future__ import annotations

import json
import math
from collections import Counter
from dataclasses import dataclass, field
from typing import (
    TYPE_CHECKING, Any, Callable, ClassVar, Dict, Generic, Iterable, Iterator, Mapping, Optional, Sequence, Set, Tuple, Type, TypeVar, Union,
    overload,
)

from .errors import FoloMissingToolError
from .maps import ClassMap, DepthMap

_T = TypeVar("_T")
#: A closed line through these points in image pixels.
Outline = Tuple[Tuple[float, float], ...]


def _number(value: Any) -> float:
    """A number of a record. JSON has no NaN, so the program writes null."""
    return math.nan if value is None else float(value)


def _opt_float(val: Any) -> Optional[float]:
    return float(val) if val is not None else None


def _opt_ints(val: Any) -> Optional[Tuple[int, ...]]:
    return tuple(int(x) for x in val) if val is not None else None


def _str_tuple(val: Any) -> Tuple[str, ...]:
    return tuple(str(x) for x in (val or ()))


def _from_spec(
    cls: Type[_T],
    data: Dict[str, Any],
    spec: Dict[str, Tuple[Optional[Callable[[Any], Any]], Any]],
    **extra: Any,
) -> _T:
    kw: Dict[str, Any] = {}
    for key, (conv, default) in spec.items():
        raw = data[key] if default is ... else data.get(key, default)
        kw[key] = conv(raw) if conv is not None else raw
    kw.update(extra)
    return cls(**kw)


_R = TypeVar("_R", bound="_NativeReport")
_Item = TypeVar("_Item")


class _NativeReport:
    """A result whose ``raw_json`` is parsed from the native JSON text the first time it is read."""

    @classmethod
    def _with_json(cls: Type[_R], raw: bytes, **fields: Any) -> _R:
        """Builds the frozen dataclass from every field but ``raw_json``, keeping ``raw`` to parse on demand."""
        result = object.__new__(cls)
        result.__dict__.update(fields, _raw_json=raw)
        return result

    if not TYPE_CHECKING:
        # Only called for attributes that are not set, so an ordinary field access never comes here.
        def __getattr__(self, name: str) -> Any:
            state = self.__dict__
            if name == "raw_json":
                if (raw := state.get("_raw_json")) is not None:
                    # setdefault: threads that race here all get the same dict.
                    state.setdefault("raw_json", json.loads(raw))
                    state.pop("_raw_json", None)
                if "raw_json" in state:
                    return state["raw_json"]
            raise AttributeError(f"{type(self).__name__!r} object has no attribute {name!r}")


class _NativeResult(_NativeReport, Generic[_Item]):
    """A report that is also a sequence of what was found."""

    _items_attr: ClassVar[str]

    def _items(self) -> Tuple[_Item, ...]:
        return getattr(self, self._items_attr)

    def __len__(self) -> int:
        return len(self._items())

    def __iter__(self) -> Iterator[_Item]:
        return iter(self._items())

    @overload
    def __getitem__(self, index: int) -> _Item: ...
    @overload
    def __getitem__(self, index: slice) -> Tuple[_Item, ...]: ...
    def __getitem__(self, index: Union[int, slice]) -> Union[_Item, Tuple[_Item, ...]]:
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
class OrientedBox(DetectionBox):
    """One rotated box. Its :attr:`xyxy`, :attr:`xywh` and :attr:`tlwh` are those of the upright box around it.

    That one can reach outside the image, like the rotated box itself.
    """

    cx: float = 0.0
    cy: float = 0.0
    #: The side along :attr:`angle`, and the one across it.
    w: float = 0.0
    h: float = 0.0
    #: In radians, from 0 to under π/2, clockwise on the screen.
    angle: float = 0.0
    #: The four corners ``(x, y)`` in the order that draws the box.
    corners: Tuple[Tuple[float, float], ...] = ()

    @property
    def xywhr(self) -> Tuple[float, float, float, float, float]:
        """Centre, sides and angle ``(cx, cy, w, h, angle)`` in original image pixels and radians."""
        return self.cx, self.cy, self.w, self.h, self.angle

    @property
    def area(self) -> float:
        """Area of the rotated box in square pixels."""
        return self.w * self.h


@dataclass(frozen=True)
class ClassScore:
    """One class that an image may belong to, and its probability."""

    class_id: int
    conf: float
    class_name: str = ""

    @property
    def score(self) -> float:
        """Probability in ``[0, 1]`` (alias for :attr:`conf`)."""
        return self.conf


@dataclass(frozen=True)
class ClassShare:
    """How much of an image one class covers."""

    class_id: int
    #: The number of pixels of the class, and their part of the image: over 0, and at most 1.
    pixels: int
    fraction: float
    class_name: str = ""


@dataclass(frozen=True)
class Timing:
    """Per-stage inference timing breakdown in milliseconds."""

    preprocess_ms: float
    inference_ms: float
    postprocess_ms: float
    total_ms: float

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> Timing:
        return cls(*(float(data.get(k, 0.0)) for k in ("preprocess_ms", "inference_ms", "postprocess_ms", "total_ms")))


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
    #: A pixel belongs to an object when its probability is over this. ``None`` for models without masks.
    mask_threshold: Optional[float] = None
    #: How many classes a classification model names. ``None`` for other models.
    top_k: Optional[int] = None
    #: The ids of the only classes that an oriented-box model looked for, or ``None`` for all of them.
    classes: Optional[Tuple[int, ...]] = None
    #: Whether boxes of different classes could drop each other, for oriented-box models.
    agnostic_nms: bool = False

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> EffectiveInference:
        return _from_spec(cls, data, {
            "preset": (None, None), "task": (str, "predict"), "checkpoint_profile": (str, ""),
            "imgsz": (int, 0), "rect": (bool, False), "conf": (float, 0.0), "iou": (float, 0.0),
            "max_det": (int, 0), "multi_label": (bool, False), "head": (str, ""), "fusion": (str, ""),
            "fusion_iou": (float, 0.0), "score": (str, ""), "nms_kind": (str, ""),
            "nms_sigma": (_opt_float, None), "iou_alpha": (float, 0.0), "refine_edges": (bool, False),
            "overrides": (_str_tuple, ()), "notes": (_str_tuple, ()), "mask_threshold": (_opt_float, None),
            "top_k": (None, None), "classes": (_opt_ints, None), "agnostic_nms": (bool, False),
        })


@dataclass(frozen=True)
class PredictionResult(_NativeResult[DetectionBox]):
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
    #: Every class that the model knows, by class id, or empty when that is not known.
    class_names: Union[Sequence[str], Mapping[int, str]] = field(default=(), repr=False, compare=False)


@dataclass(frozen=True)
class InstanceMask:
    """The pixels of one object, as a window of the image around all of them.

    ``bits`` holds one bit per pixel of the window, row after row. The leftmost pixel is in the highest bit of a byte, and
    every row is padded to whole bytes. An object without any pixel has a window of size 0.
    """

    x: int
    y: int
    width: int
    height: int
    #: The number of pixels that belong to the object.
    area: int
    bits: bytes = field(repr=False)

    @property
    def stride_bytes(self) -> int:
        """Bytes per row of :attr:`bits`."""
        return (self.width + 7) // 8

    @property
    def xyxy(self) -> Tuple[int, int, int, int]:
        """The window's corners ``(x1, y1, x2, y2)`` in image pixels. The last two are not part of it."""
        return self.x, self.y, self.x + self.width, self.y + self.height

    def numpy(self) -> Any:
        """The window as a ``(height, width)`` array of ``bool``. Needs NumPy."""
        try:
            import numpy as np
        except ImportError as exc:
            raise FoloMissingToolError("InstanceMask.numpy() needs NumPy: pip install numpy") from exc
        rows = np.frombuffer(self.bits, np.uint8).reshape(self.height, self.stride_bytes)
        return np.unpackbits(rows, axis=1, count=self.width).view(np.bool_)


@dataclass(frozen=True)
class SegmentResult(PredictionResult):
    """Boxes and masks of one image, returned by :meth:`folo.Segmenter.predict`."""

    #: One mask per box, in the same order.
    masks: Tuple[InstanceMask, ...] = ()

    @property
    def polygons(self) -> Optional[Tuple[Tuple[Outline, ...], ...]]:
        """The outlines of each mask in image pixels, or ``None`` when they were not asked for with ``polygons=True``.

        The largest one of a mask comes first. Separate parts and holes have outlines of their own, so filling all of them
        with the even-odd rule gives the mask again.
        """
        state = self.__dict__
        if "_polygons" not in state:
            found = [box.get("polygons") for box in self.raw_json.get("boxes", ())]
            # A result that was not made by the library may have no report.
            state["_polygons"] = None if None in found or len(found) != len(self.boxes) else tuple(
                tuple(tuple((float(x), float(y)) for x, y in outline) for outline in outlines) for outlines in found
            )
        return state["_polygons"]


@dataclass(frozen=True)
class PoseResult(PredictionResult):
    """Boxes and keypoints of one image, returned by :meth:`folo.PoseEstimator.predict`."""

    #: The keypoints ``(x, y, conf)`` of each box, in image pixels and in the order of the model's dataset. ``conf`` is the
    #: probability that a keypoint is there, and 1 for a model that does not predict it.
    keypoints: Tuple[Tuple[Tuple[float, float, float], ...], ...] = ()
    #: Keypoints per object, and 3 when the model predicts ``conf``, else 2.
    kpt_shape: Tuple[int, int] = (0, 3)


@dataclass(frozen=True)
class ObbResult(PredictionResult):
    """Rotated boxes of one image, returned by :meth:`folo.ObbDetector.predict`."""

    boxes: Tuple[OrientedBox, ...]


@dataclass(frozen=True)
class ClassifyResult(_NativeResult[ClassScore]):
    """What an image shows as a whole, returned by :meth:`folo.Classifier.predict`. As a sequence it is :attr:`top`."""

    _items_attr = "top"
    width: int
    height: int
    #: The most likely classes, the best first: ``top_k`` of them, or all if the model has fewer.
    top: Tuple[ClassScore, ...]
    #: The probability of every class, by class id.
    probs: Tuple[float, ...] = field(repr=False)
    timing: Timing
    device: str
    precision: str
    effective: EffectiveInference
    raw_json: Dict[str, Any] = field(default_factory=dict, repr=False)
    #: Every class that the model knows, by class id.
    class_names: Union[Sequence[str], Mapping[int, str]] = field(default=(), repr=False, compare=False)

    @property
    def boxes(self) -> Tuple[DetectionBox, ...]:
        """Always empty: a classification model does not say where something is."""
        return ()


@dataclass(frozen=True)
class SemsegResult(_NativeResult[ClassShare]):
    """The class of every pixel of one image, returned by :meth:`folo.SemanticSegmenter.predict`. As a sequence it is :attr:`shares`."""

    _items_attr = "shares"
    width: int
    height: int
    #: The class of every pixel, at the size of the image.
    class_map: ClassMap
    #: The classes in the image, the largest first.
    shares: Tuple[ClassShare, ...]
    timing: Timing
    device: str
    precision: str
    effective: EffectiveInference
    raw_json: Dict[str, Any] = field(default_factory=dict, repr=False)
    #: Every class that the model knows, by class id.
    class_names: Union[Sequence[str], Mapping[int, str]] = field(default=(), repr=False, compare=False)

    @property
    def boxes(self) -> Tuple[DetectionBox, ...]:
        """Always empty: a class of pixels is not divided into objects."""
        return ()


@dataclass(frozen=True)
class DepthResult(_NativeReport):
    """How far away every pixel of one image is, returned by :meth:`folo.DepthEstimator.predict`."""

    width: int
    height: int
    #: The depth of every pixel, at the size of the image.
    depth: DepthMap
    timing: Timing
    device: str
    precision: str
    effective: EffectiveInference
    raw_json: Dict[str, Any] = field(default_factory=dict, repr=False)

    @property
    def boxes(self) -> Tuple[DetectionBox, ...]:
        """Always empty: a depth model does not look for objects."""
        return ()


@dataclass(frozen=True)
class TrackResult(_NativeResult[DetectionBox]):
    """Active tracked objects returned by :meth:`folo.Tracker.update`."""

    _items_attr = "tracks"
    frame_id: int
    active_count: int
    lost_count: int
    tracks: Tuple[DetectionBox, ...]
    raw_json: Dict[str, Any] = field(default_factory=dict, repr=False)
    #: Every class that the model knows, by class id, or empty when the tracker was not told.
    class_names: Union[Sequence[str], Mapping[int, str]] = field(default=(), repr=False, compare=False)

    @property
    def sources(self) -> Optional[Tuple[int, ...]]:
        """For each of :attr:`tracks`, the index of its detection in what :meth:`folo.Tracker.update` got for this frame.

        Use it to look up what else you know about that detection. It is for the tracks in the order in which the tracker
        returned them. ``None`` when an older native library does not say it, and also when what it says cannot be right, such as
        an index that is there twice or past the last detection. :class:`folo.Results` then uses none of it. A copy with fewer or
        more tracks has none either.
        """
        found = self._read_sources()
        return None if found is False else found

    def _read_sources(self) -> Any:
        """:attr:`sources`, or ``False`` when none are reported for these tracks, and ``None`` when they make no sense."""
        state = self.__dict__
        if "_sources" not in state:
            try: state["_sources"] = self._usable(self._reported_sources())
            except KeyError: state["_sources"] = False
        return state["_sources"]

    def _reported_sources(self) -> Any:
        """The sources as the library wrote them, or a ``KeyError`` when it did not."""
        if (raw := self.__dict__.get("_raw_json")) is not None:
            # As the library writes it, they are the end of the report, and the long list of tracks need not be parsed.
            _, key, end = raw.rpartition(b'],"sources":[')
            if key and end.endswith(b"]}") and not end[:-2].strip(b"0123456789,"):
                return _JSON.decode(f"[{end[:-2].decode()}]")
            if b'"sources"' not in raw:
                raise KeyError("sources")
        return self.raw_json["sources"]

    def _usable(self, found: Any) -> Any:
        count = self.__dict__.get("_count", math.inf)  # Only what the tracker itself returned has one.
        if not isinstance(found, list) or not set(map(type, found)) <= {int}:
            return None
        if len(set(found)) != len(found) or min(found, default=0) < 0 or max(found, default=-1) >= count:
            return None
        if len(found) != len(self.tracks):  # In a copy, someone has taken tracks out, and these are for all of them.
            return False if count == math.inf else None
        return tuple(found)

    def _remember(self, given: Optional[Iterable[Any]], packed: Sequence[bytes], data: bytes) -> None:
        """Notes what the tracker got for this frame, for :class:`folo.Results`: its bytes, and not the boxes themselves.

        Only the objects tell those apart that are equal in everything. ``_twins`` has them by index, or ``None`` for what is not a
        box or was given twice. Without ``given``, nobody has looked for such boxes yet.
        """
        state = self.__dict__
        state["_count"], state["_given"] = len(packed), data
        if given is not None:
            state["_twins"] = {}
            if repeated := _repeated(packed):
                twins = {index: item if isinstance(item, DetectionBox) else None for index, item in enumerate(given) if index in repeated}
                times = Counter(map(id, twins.values()))
                state["_twins"] = {index: box if times[id(box)] == 1 else None for index, box in twins.items()}


def _repeated(keys: Sequence[Any]) -> Set[int]:
    """The places of those that are there more than once."""
    if len(set(keys)) == len(keys):
        return set()
    times = Counter(keys)
    return {index for index, key in enumerate(keys) if times[key] > 1}


_JSON = json.JSONDecoder()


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
        return _from_spec(cls, data, {
            "id": (str, ...), "kind": (str, ...), "name": (str, ...), "backend": (str, ...),
            "ordinal": (None, None), "device_type": (None, None), "memory_bytes": (None, None),
            "shader_f16": (bool, False), "tensor_cores": (bool, False),
            "int8_kernel": (None, None), "int8_fast": (None, None),
        })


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
    """Loaded checkpoint metadata returned by :attr:`folo.Detector.info`, and by ``info`` of the other models."""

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
    #: For segmentation models, how many prototypes a mask is mixed from.
    num_protos: Optional[int] = None
    #: For pose models, the keypoints per object and the values of each: 3 with a probability, else 2.
    kpt_shape: Optional[Tuple[int, int]] = None
    #: For pose models, the keypoint that takes the place of each one in a mirror image, when the dataset said so.
    flip_idx: Optional[Tuple[int, ...]] = None
    #: For classification models, how many values describe an image before the last layer.
    embed: Optional[int] = None
    #: For semantic segmentation models, the value of pixels without a class in the masks that they learned from.
    ignore_index: Optional[int] = None
    #: For depth models, the smallest and the largest depth that they can give.
    min_depth: Optional[float] = None
    max_depth: Optional[float] = None

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> DetectorInfo:
        return _from_spec(cls, data, {
            "arch": (str, ""), "family": (str, ""), "scale": (str, ""), "task": (str, ""),
            "device": (str, ""), "adapter": (None, None), "precision": (str, ""),
            "precision_fallback": (None, None), "tensor_cores": (bool, False),
            "tensor_cores_status": (None, None), "imgsz": (int, 0), "model_imgsz": (int, 0),
            "in_channels": (int, 3), "num_classes": (int, 0), "classes": (_str_tuple, ()),
            "head_mode": (str, ""), "has_o2o": (bool, False), "has_iou_head": (bool, False),
            "coco_fit": (bool, False), "checkpoint_profile": (str, ""), "is_int8": (bool, False),
            "num_protos": (None, None), "kpt_shape": (_opt_ints, None), "flip_idx": (_opt_ints, None),
            "embed": (None, None), "ignore_index": (None, None), "min_depth": (_opt_float, None), "max_depth": (_opt_float, None),
        }, raw_json=data)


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
        floats = (
            "median_ms", "p90_ms", "p95_ms", "min_ms", "max_ms",
            "preprocess_ms", "inference_ms", "postprocess_ms", "mean_detections",
        )
        return _from_spec(
            cls, data,
            {"preset": (str, ""), **{k: (float, 0.0) for k in floats}, "meets_budget": (None, None)},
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
        return _from_spec(cls, data, {
            "arch": (str, ""), "model_id": (None, None), "device": (str, ""), "precision": (str, ""),
            "task": (str, "predict"), "probe_source": (str, ""), "warmup": (int, 0), "repeats": (int, 0),
            "recommended": (str, ""), "selected": (str, ""), "overridden": (bool, False),
            "meets_budget": (None, None), "budget_ms": (None, None), "reason": (str, ""),
        }, checkpoint_profile=cp, probe_width=int(probe.get("width", 0)),
           probe_height=int(probe.get("height", 0)), presets=presets, raw_json=data)


@dataclass(frozen=True)
class ExportResult:
    """Summary returned by :func:`folo.export` and :meth:`folo.Folo.export`.

    ``files`` lists what a deployment format wrote; for the native formats it is empty and ``path`` is the file.
    ``validated`` is ``False`` for formats that FOLO's own tests do not run and compare.
    """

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
    files: Tuple[str, ...] = ()
    validated: bool = True
    #: What the model does: ``detect``, ``segment`` or ``pose``.
    task: str = "detect"
    #: The size of the graph's input. None for weights and for a graph that leaves it open. ``imgsz`` is the longer side.
    height: Optional[int] = None
    width: Optional[int] = None

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> ExportResult:
        return _from_spec(cls, data, {
            "path": (str, ""), "bytes": (int, 0), "format": (str, ""), "dtype": (str, ""),
            "fused": (bool, False), "source": (str, ""), "arch": (str, ""), "classes": (_str_tuple, ()),
            "coco_fit": (bool, False), "seconds": (float, 0.0), "opset": (None, None), "imgsz": (None, None), "task": (str, "detect"),
            "height": (None, None), "width": (None, None),
        }, raw_json=data)


@dataclass(frozen=True)
class ClassMetrics:
    """Validation metrics of one class."""

    class_id: int
    name: str
    map50: float
    map50_95: float
    precision: float
    recall: float


@dataclass(frozen=True)
class TaskMetrics:
    """Accuracy of the masks or keypoints of a model, which :class:`ValMetrics` has next to that of the boxes.

    Masks are compared by the IoU of their pixels, and keypoints by their OKS.
    """

    map50: float
    map50_95: float
    #: COCO's average recall: the mean over the thresholds from 0.50 to 0.95. That of the boxes is at one confidence.
    recall: float
    #: mAP at each of these thresholds, in steps of 0.05.
    map_per_iou: Tuple[float, ...] = ()

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> TaskMetrics:
        """Reads the ``masks`` or ``keypoints`` of a ``folo val --json`` record."""
        map50, map50_95, recall = (_number(data.get(k)) for k in ("map50", "map50_95", "recall"))
        return cls(map50, map50_95, recall, tuple(map(_number, data.get("map_per_iou") or ())))


@dataclass(frozen=True)
class ValMetrics:
    """Accuracy on a dataset, returned by :meth:`folo.Folo.val`. ``raw`` is the whole ``folo val --json`` record.

    The numbers of a segmentation or pose model are those of its boxes. ``masks`` or ``keypoints`` has those of its own task.
    """

    map50: float
    map50_95: float
    precision: float
    recall: float
    per_class: Tuple[ClassMetrics, ...] = ()
    #: The confidence that ``precision`` and ``recall`` are taken at, when known.
    best_f1_conf: Optional[float] = None
    raw: Dict[str, Any] = field(default_factory=dict, repr=False)
    #: Accuracy of the masks, for a segmentation model.
    masks: Optional[TaskMetrics] = None
    #: Accuracy of the keypoints, for a pose model.
    keypoints: Optional[TaskMetrics] = None

    @property
    def fitness(self) -> float:
        """The mAP50-95 that picks the best weights of a run: that of the masks or keypoints where the model has them."""
        return (self.masks or self.keypoints or self).map50_95

    @classmethod
    def from_dict(cls, data: Dict[str, Any], names: Tuple[str, ...] = ()) -> ValMetrics:
        """Reads a ``folo val --json`` record. ``names`` are the class names, for a record that only has their numbers."""
        rows = []
        for row in data.get("per_class") or ():
            index = int(row["class"])
            name = row.get("name") or (names[index] if index < len(names) else str(index))
            rows.append(ClassMetrics(index, str(name), *(_number(row[k]) for k in ("map50", "map50_95", "precision", "recall"))))
        map50, map50_95, precision, recall = (_number(data[k]) for k in ("map50", "map50_95", "precision", "recall"))
        return cls(
            map50, map50_95, precision, recall,
            per_class=tuple(rows), best_f1_conf=_opt_float(data.get("best_f1_conf")), raw=data,
            masks=TaskMetrics.from_dict(data["masks"]) if data.get("masks") else None,
            keypoints=TaskMetrics.from_dict(data["keypoints"]) if data.get("keypoints") else None,
        )


@dataclass(frozen=True)
class TrainResult:
    """A finished training run, returned by :meth:`folo.Folo.train`. ``raw`` is the last ``folo train --json`` record."""

    run_dir: str
    best_weights: Optional[str]
    last_weights: Optional[str]
    #: Validation metrics of the best epoch.
    metrics: Optional[ValMetrics]
    #: ``"completed"``, or ``"stopped"`` when it was asked to end early.
    status: str
    epochs: int
    epochs_completed: int
    early_stopped: bool = False
    best_epoch: Optional[int] = None
    #: The ``epoch`` record of every epoch, with ``train_loss``, ``val`` and ``duration_s``.
    history: Tuple[Dict[str, Any], ...] = field(default=(), repr=False)
    raw: Dict[str, Any] = field(default_factory=dict, repr=False)
    #: What a run with ``lora_rank`` trained, without the pretrained weights: ``best.lora.folo`` next to the best weights.
    lora_adapter: Optional[str] = None

    @classmethod
    def from_dict(cls, data: Dict[str, Any], history: Tuple[Dict[str, Any], ...] = (), names: Tuple[str, ...] = ()) -> TrainResult:
        """Reads the last ``folo train --json`` record. ``history`` holds its ``epoch`` records and ``names`` the class names."""
        weights, best, metrics = data.get("weights") or {}, data.get("best") or {}, data.get("best_metrics")
        return cls(
            run_dir=str(data["run_dir"]), best_weights=weights.get("best"), last_weights=weights.get("last"),
            metrics=ValMetrics.from_dict(metrics, names) if metrics else None, status=str(data.get("status", "")),
            epochs=int(data.get("epochs", 0)), epochs_completed=int(data.get("epochs_completed", 0)),
            early_stopped=bool(data.get("early_stopped", False)), best_epoch=best.get("epoch"), history=history, raw=data,
        )
