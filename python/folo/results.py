"""What :class:`folo.Folo` returns for an image: boxes with every coordinate form, plus drawing, saving and JSON."""

from __future__ import annotations

import ctypes
import json
import math
import os
import struct
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Dict, Iterator, List, Mapping, NoReturn, Optional, Sequence, Tuple, Union, overload

from ._decode import DETECTION
from ._ffi import PathLike
from .errors import FoloError, FoloMissingToolError
from .maps import ClassMap, DepthMap
from .tracker import _pack_detection
from .types import (
    ClassifyResult, ClassShare, DepthResult, DetectionBox, InstanceMask, ObbResult, Outline, PoseResult, PredictionResult, SegmentResult,
    SemsegResult, TrackResult, _repeated,
)

Point = Tuple[float, float]
Row = Tuple[float, ...]


def _numpy(what: str) -> Any:
    try:
        import numpy
    except ImportError as exc:
        raise FoloMissingToolError(f"{what} needs NumPy: pip install numpy") from exc
    return numpy


class Boxes(Sequence[DetectionBox]):
    """The boxes of one image. Each property holds one entry per box, in the same order, as plain Python values."""

    __slots__ = ("_items", "_shape", "names", "is_track")

    def __init__(
        self, items: Sequence[DetectionBox], orig_shape: Tuple[int, int], names: Mapping[int, str], *,
        is_track: Optional[bool] = None,
    ) -> None:
        self._items, self._shape, self.names = tuple(items), orig_shape, names
        #: Whether the boxes were tracked, which also holds for a tracked frame without any.
        self.is_track = is_track if is_track is not None else bool(items) and all(box.track_id is not None for box in items)

    def __len__(self) -> int:
        return len(self._items)

    def __iter__(self) -> Iterator[DetectionBox]:
        return iter(self._items)

    @overload
    def __getitem__(self, index: int) -> DetectionBox: ...
    @overload
    def __getitem__(self, index: slice) -> Boxes: ...
    def __getitem__(self, index: Union[int, slice]) -> Union[DetectionBox, Boxes]:
        if isinstance(index, slice):
            return Boxes(self._items[index], self._shape, self.names, is_track=self.is_track)
        return self._items[index]

    def __repr__(self) -> str:
        return f"Boxes({len(self)} boxes, orig_shape={self._shape})"

    @property
    def xyxy(self) -> List[Tuple[float, float, float, float]]:
        """Corners ``(x1, y1, x2, y2)`` in image pixels."""
        return [box.xyxy for box in self._items]

    @property
    def xywh(self) -> List[Tuple[float, float, float, float]]:
        """Centre and size ``(cx, cy, width, height)`` in image pixels."""
        return [box.xywh for box in self._items]

    @property
    def xyxyn(self) -> List[Tuple[float, float, float, float]]:
        """Corners as fractions of the image's width and height."""
        return [self._normalized(box.xyxy) for box in self._items]

    @property
    def xywhn(self) -> List[Tuple[float, float, float, float]]:
        """Centre and size as fractions of the image's width and height."""
        return [self._normalized(box.xywh) for box in self._items]

    def _normalized(self, box: Tuple[float, float, float, float]) -> Tuple[float, float, float, float]:
        height, width = self._shape
        return box[0] / width, box[1] / height, box[2] / width, box[3] / height

    @property
    def conf(self) -> List[float]:
        """Confidence scores in ``[0, 1]``."""
        return [box.conf for box in self._items]

    @property
    def cls(self) -> List[int]:
        """Class ids, the keys of :attr:`names`."""
        return [box.class_id for box in self._items]

    @property
    def id(self) -> Optional[List[int]]:
        """Track ids, empty without boxes, or ``None`` when the boxes were not tracked."""
        if not self.is_track:
            return None
        return [box.track_id for box in self._items if box.track_id is not None]

    @property
    def data(self) -> List[Row]:
        """Rows ``(x1, y1, x2, y2, conf, cls)``, or ``(x1, y1, x2, y2, id, conf, cls)`` for tracked boxes."""
        ids = self.id
        if ids is None:
            return [(*box.xyxy, box.conf, float(box.class_id)) for box in self._items]
        return [(*box.xyxy, float(i), box.conf, float(box.class_id)) for box, i in zip(self._items, ids)]

    def numpy(self) -> Any:
        """:attr:`data` as an ``(N, 6)`` or ``(N, 7)`` ``float32`` array. Needs NumPy."""
        rows = self.data
        return _numpy("Boxes.numpy()").asarray(rows, dtype="float32").reshape(len(rows), 7 if self.is_track else 6)


@dataclass(frozen=True)
class Probs:
    """Class probabilities of an image, for classification models."""

    data: Tuple[float, ...]

    def _top(self, count: int) -> List[int]:
        return sorted(range(len(self.data)), key=lambda i: (-self.data[i], i))[:count]

    @property
    def top1(self) -> int:
        """The most likely class id."""
        if not self.data:
            raise ValueError("there are no class probabilities")
        return self._top(1)[0]

    @property
    def top1conf(self) -> float:
        """The probability of :attr:`top1`."""
        return self.data[self.top1]

    @property
    def top5(self) -> List[int]:
        """Up to five class ids, the most likely first."""
        return self._top(5)

    @property
    def top5conf(self) -> List[float]:
        """The probabilities of :attr:`top5`."""
        return [self.data[i] for i in self._top(5)]

    def numpy(self) -> Any:
        """:attr:`data` as a ``float32`` array with one value per class. Needs NumPy."""
        return _numpy("Probs.numpy()").asarray(self.data, dtype="float32")


@dataclass(frozen=True)
class ObbBoxes:
    """Rotated boxes ``(cx, cy, width, height, radians)`` in image pixels, for oriented detection models.

    The width lies along the angle, which turns clockwise on the screen.
    """

    xywhr: Tuple[Tuple[float, float, float, float, float], ...]
    conf: Tuple[float, ...]
    cls: Tuple[int, ...]
    #: Track ids, or ``None`` when the boxes were not tracked.
    id: Optional[Tuple[int, ...]] = None
    #: The image's ``(height, width)``, when it is known.
    orig_shape: Optional[Tuple[int, int]] = None

    def __post_init__(self) -> None:
        _same_length("ObbBoxes", len(self.xywhr), conf=self.conf, cls=self.cls, id=self.id)

    @classmethod
    def _of(cls, result: ObbResult, rows: Sequence[Optional[int]], boxes: Boxes) -> ObbBoxes:
        """The rotated boxes of the detections ``rows``, with the scores and ids of ``boxes``. NaN where none is known."""
        found = tuple(result.boxes[row].xywhr if row is not None else (math.nan,) * 5 for row in rows)
        ids = boxes.id
        return cls(found, tuple(boxes.conf), tuple(boxes.cls), None if ids is None else tuple(ids), (result.height, result.width))

    def __len__(self) -> int:
        return len(self.xywhr)

    @property
    def xyxyxyxy(self) -> List[Tuple[Point, Point, Point, Point]]:
        """The four corners of each box, going around it."""
        cos, sin = math.cos, math.sin
        corners = []
        for cx, cy, w, h, angle in self.xywhr:
            (ux, uy), (vx, vy) = (w / 2 * cos(angle), w / 2 * sin(angle)), (-h / 2 * sin(angle), h / 2 * cos(angle))
            corners.append((
                (cx + ux + vx, cy + uy + vy), (cx + ux - vx, cy + uy - vy),
                (cx - ux - vx, cy - uy - vy), (cx - ux + vx, cy - uy + vy),
            ))
        return corners

    @property
    def xyxyxyxyn(self) -> List[Tuple[Point, ...]]:
        """The corners as fractions of the image's width and height."""
        if self.orig_shape is None:
            raise ValueError("these boxes have no orig_shape, so there is nothing to divide by")
        height, width = self.orig_shape
        return [tuple((x / width, y / height) for x, y in corners) for corners in self.xyxyxyxy]

    @property
    def xyxy(self) -> List[Tuple[float, float, float, float]]:
        """The upright box around each rotated one."""
        return [
            (min(x for x, _ in c), min(y for _, y in c), max(x for x, _ in c), max(y for _, y in c))
            for c in self.xyxyxyxy
        ]

    @property
    def data(self) -> List[Row]:
        """Rows ``(cx, cy, w, h, radians, conf, cls)``, or ``(cx, cy, w, h, radians, id, conf, cls)`` for tracked boxes."""
        if self.id is None:
            return [(*box, conf, float(cls)) for box, conf, cls in zip(self.xywhr, self.conf, self.cls)]
        return [(*box, float(i), conf, float(cls)) for box, i, conf, cls in zip(self.xywhr, self.id, self.conf, self.cls)]

    def numpy(self) -> Any:
        """:attr:`data` as an ``(N, 7)`` or ``(N, 8)`` ``float32`` array. Needs NumPy."""
        return _numpy("ObbBoxes.numpy()").asarray(self.data, dtype="float32").reshape(len(self), 7 if self.id is None else 8)


@dataclass(frozen=True, repr=False, eq=False)
class Masks:
    """The mask of each object, for segmentation models: its outlines in image pixels and the pixels themselves."""

    #: One outline per object, the one around its largest part. Empty for an object without any pixel.
    xy: Tuple[Outline, ...]
    orig_shape: Tuple[int, int]
    #: The pixels of each object, as a window of the image. Empty when only the outlines are known.
    data: Tuple[InstanceMask, ...] = ()
    #: All outlines of each object, the largest first. Holes have outlines of their own.
    #: A plain default would stay on the class, where ``__getattr__`` could not fill it in.
    polygons: Tuple[Tuple[Outline, ...], ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        _same_length("Masks", len(self.xy), data=self.data or None, polygons=self.polygons or None)

    @classmethod
    def _of(cls, result: SegmentResult, rows: Sequence[Optional[int]]) -> Masks:
        """The masks of the detections ``rows``. Their outlines are only read from the result when they are asked for."""
        masks = object.__new__(cls)
        masks.__dict__.update(
            orig_shape=(result.height, result.width), _found=(result, rows),
            data=tuple(result.masks[row] if row is not None else InstanceMask(0, 0, 0, 0, 0, b"") for row in rows),
        )
        return masks

    if not TYPE_CHECKING:
        # Only called for attributes that are not set yet.
        def __getattr__(self, name: str) -> Any:
            state = self.__dict__
            if name not in ("xy", "polygons") or "_found" not in state:
                raise AttributeError(f"{type(self).__name__!r} object has no attribute {name!r}")
            result, rows = state["_found"]
            if (outlines := result.polygons) is None:
                raise ValueError("the outlines of the masks were not asked for: predict without polygons=False")
            state["polygons"] = tuple(outlines[row] if row is not None else () for row in rows)
            state["xy"] = tuple(parts[0] if parts else () for parts in state["polygons"])
            return state[name]

    def __len__(self) -> int:
        # Those of a result have their pixels, also when there are none: asking for `xy` would read the outlines.
        return len(self.data if "_found" in self.__dict__ else self.data or self.xy)

    def __repr__(self) -> str:
        return f"Masks({len(self)} masks, orig_shape={self.orig_shape})"

    def _key(self) -> Tuple[Any, ...]:
        try: outlines = self.xy, self.polygons
        except ValueError: outlines = None  # Not asked for.
        return self.orig_shape, self.data, outlines

    def __eq__(self, other: object) -> bool:
        return self._key() == other._key() if isinstance(other, Masks) else NotImplemented

    def __hash__(self) -> int:
        return hash(self._key())

    @property
    def xyn(self) -> List[Outline]:
        """:attr:`xy` as fractions of the image's width and height."""
        height, width = self.orig_shape
        return [tuple((x / width, y / height) for x, y in outline) for outline in self.xy]

    def numpy(self) -> Any:
        """The masks at the size of the image, as an ``(N, height, width)`` array of ``bool``. Needs NumPy.

        This takes one byte per object and pixel of the image. The windows in :attr:`data` are much smaller.
        """
        if not self.data and len(self):
            raise ValueError("these masks have outlines only, not pixels")
        full = _numpy("Masks.numpy()").zeros((len(self), *self.orig_shape), dtype=bool)
        for image, mask in zip(full, self.data):
            image[mask.y : mask.y + mask.height, mask.x : mask.x + mask.width] = mask.numpy()
        return full


@dataclass(frozen=True)
class Keypoints:
    """The keypoints of each object in image pixels, for pose models. ``conf`` is ``None`` without visibility scores."""

    xy: Tuple[Tuple[Point, ...], ...]
    orig_shape: Tuple[int, int]
    conf: Optional[Tuple[Tuple[float, ...], ...]] = None

    def __post_init__(self) -> None:
        _same_length("Keypoints", len(self.xy), conf=self.conf)

    @classmethod
    def _of(cls, result: PoseResult, rows: Sequence[Optional[int]]) -> Keypoints:
        """The keypoints of the detections ``rows``."""
        count, has_conf = result.kpt_shape[0], result.kpt_shape[1] == 3
        # What no detection explains has no keypoints. Their probability says so, if they have one.
        missing = ((0.0, 0.0, 0.0),) * count if has_conf else ()
        found = [result.keypoints[row] if row is not None else missing for row in rows]
        keypoints = cls(
            tuple(tuple((x, y) for x, y, _ in points) for points in found), (result.height, result.width),
            tuple(tuple(conf for _, _, conf in points) for points in found) if has_conf else None,
        )
        keypoints.__dict__["_per_object"] = count
        return keypoints

    def __len__(self) -> int:
        return len(self.xy)

    @property
    def xyn(self) -> List[Tuple[Point, ...]]:
        """The keypoints as fractions of the image's width and height."""
        height, width = self.orig_shape
        return [tuple((x / width, y / height) for x, y in points) for points in self.xy]

    @property
    def data(self) -> List[List[Row]]:
        """Rows ``(x, y, conf)`` of each object, or ``(x, y)`` without visibility scores."""
        if self.conf is None:
            return [[(x, y) for x, y in points] for points in self.xy]
        return [[(x, y, c) for (x, y), c in zip(points, conf)] for points, conf in zip(self.xy, self.conf)]

    def numpy(self) -> Any:
        """:attr:`data` as an ``(N, K, 3)`` or ``(N, K, 2)`` ``float32`` array. Needs NumPy.

        What a model returns has its ``K`` also without any object, so the arrays of several images can be joined. A track whose
        detection is not known has the probability 0 for each point, or is all NaN when the model gives no probabilities.
        """
        rows, columns = self.data, 2 if self.conf is None else 3
        count = self.__dict__.get("_per_object", max(map(len, rows), default=0))
        none = [(math.nan,) * columns] * count
        return _numpy("Keypoints.numpy()").asarray([row or none for row in rows], dtype="float32").reshape(len(rows), count, columns)


def _detections_of(tracks: TrackResult, found: Sequence[DetectionBox]) -> List[Optional[int]]:
    """The index in ``found`` of the detection that each track was matched to in this frame, or ``None`` when that is not sure.

    The library says which one it was of those that the tracker got. ``found`` can be the same ones, or some of them in any order,
    and also boxes that were made from them.
    """
    state, sources = tracks.__dict__, tracks._read_sources()
    if sources is None:  # Reported, but wrong.
        return [None] * len(tracks.tracks)
    if sources is False or "_given" not in state:  # From an older library, or not as a tracker returned them.
        return _by_class_and_score(tracks, found)
    given, twins, packed, size = state["_given"], state.get("_twins"), _packed(found), DETECTION.size
    if twins is None:  # The tracker got a plain result. Boxes of it that are equal in everything cannot be told apart.
        twins = state["_twins"] = dict.fromkeys(_repeated([given[at:at + size] for at in range(0, len(given), size)]))
    if not twins and len(packed) == state["_count"] and b"".join(packed) == given:
        return [row if _repeats(track, found[row].class_id, found[row].conf) else None for row, track in zip(sources, tracks.tracks)]
    own = [given[source * size:(source + 1) * size] for source in sources]
    places = _only_places(packed)
    rows = [places.get(one) for one in own]
    if None in rows:  # It is gone, or someone has moved it since then. Then its score and class, the last 8 bytes, can still tell.
        alike, only = _only_places([one[-8:] for one in packed]), _only_places([given[at - 8:at] for at in range(size, len(given) + 1, size)])
        rows = [row if row is not None or only[one[-8:]] is None else alike.get(one[-8:]) for row, one in zip(rows, own)]
    if twins:
        objects = _only_places([id(box) for box in found])  # ``None`` stands for a twin that cannot be told apart, and is in no result.
        rows = [objects.get(id(twins[source])) if source in twins else row for source, row in zip(sources, rows)]
    repeated = DETECTION.iter_unpack(b"".join(own))
    return [row if _repeats(track, one[5], one[4]) else None for row, one, track in zip(rows, repeated, tracks.tracks)]


def _repeats(track: DetectionBox, class_id: int, conf: float) -> bool:
    """Whether the track has the class and score of its detection, as every track does. The library has 32 bits for a score."""
    return track.class_id == class_id and (
        track.conf == conf or track.conf == (short := ctypes.c_float(conf).value) or ctypes.c_float(track.conf).value == short)


def _packed(boxes: Sequence[DetectionBox]) -> List[bytes]:
    """The bytes that a tracker gets for each box, or none for one that it would not take."""
    def one(box: DetectionBox) -> bytes:
        try: return _pack_detection(box, {})
        except (FoloError, OverflowError, TypeError, ValueError): return b""

    try: return [DETECTION.pack(box.x1, box.y1, box.x2, box.y2, box.conf, box.class_id) for box in boxes]
    except (struct.error, OverflowError, TypeError): return [one(box) for box in boxes]


def _only_places(keys: Sequence[Any]) -> Dict[Any, Optional[int]]:
    """Where each key is, or ``None`` for one that is there more than once."""
    places: Dict[Any, Optional[int]] = {key: index for index, key in enumerate(keys)}
    if len(places) != len(keys):
        places.update((key, None) for key, times in Counter(keys).items() if times > 1)
    return places


def _by_class_and_score(tracks: TrackResult, found: Sequence[DetectionBox]) -> List[Optional[int]]:
    """Like :func:`_detections_of`, without knowing which ones they were.

    A track repeats the class and the exact score of its detection, but its box is smoothed and can be closer to that of another
    one. So detections with the same class and score cannot be told apart, and neither can such tracks.
    """
    def key(box: DetectionBox) -> Tuple[int, float]: return box.class_id, ctypes.c_float(box.conf).value  # As the library has it.

    places = _only_places([key(box) for box in found])
    keys = [key(track) for track in tracks.tracks]
    only = _only_places(keys)
    return [places.get(one) if only[one] is not None else None for one in keys]


def _same_length(kind: str, count: int, **columns: Optional[Sequence[Any]]) -> None:
    for name, column in columns.items():
        if column is not None and len(column) != count:
            raise ValueError(f"{kind}.{name} has {len(column)} entries for {count} objects")


class Results:
    """Everything found in one image.

    ``orig_img`` is what the caller passed, not a copy: :meth:`plot` draws on what it holds at that moment.

    ``boxes`` has the upright box around each rotated one for an oriented-box model. It is empty for models that do not look
    for objects: those have ``probs``, ``class_map`` or ``depth``.
    """

    #: Where :meth:`save` last wrote the drawing.
    save_path: Optional[str]

    def __init__(
        self, prediction: Union[PredictionResult, ClassifyResult, SemsegResult, DepthResult], names: Mapping[int, str], *, orig_img: Any = None, path: Optional[str] = None,
        bgr: bool = False, tracks: Optional[TrackResult] = None, task: str = "detect", probs: Optional[Probs] = None,
        obb: Optional[ObbBoxes] = None, masks: Optional[Masks] = None, keypoints: Optional[Keypoints] = None,
    ) -> None:
        self.prediction, self.tracks, self.names, self.task = prediction, tracks, names, task
        self.orig_img, self.path, self.save_path, self._bgr = orig_img, path, None, bgr
        boxes = prediction.boxes if tracks is None else tracks.tracks
        self.boxes = Boxes(boxes, self.orig_shape, names, is_track=tracks is not None)
        if isinstance(prediction, (SegmentResult, PoseResult, ObbResult)):
            rows = _detections_of(tracks, prediction.boxes) if tracks is not None else range(len(boxes))
            if masks is None and isinstance(prediction, SegmentResult):
                masks = Masks._of(prediction, rows)
            elif keypoints is None and isinstance(prediction, PoseResult):
                keypoints = Keypoints._of(prediction, rows)
            elif obb is None and isinstance(prediction, ObbResult):
                obb = ObbBoxes._of(prediction, rows, self.boxes)
        if probs is None and isinstance(prediction, ClassifyResult):
            probs = Probs(prediction.probs)
        #: The probability of every class, or ``None`` when the model does not classify the whole image.
        self.probs = probs
        #: The rotated box of each of :attr:`boxes`, in the same order, or ``None`` when the model has none.
        self.obb = obb
        self._top = prediction.top if isinstance(prediction, ClassifyResult) else None
        #: The class of every pixel, or ``None`` when the model is not for semantic segmentation.
        self.class_map: Optional[ClassMap] = prediction.class_map if isinstance(prediction, SemsegResult) else None
        #: How far away every pixel is, or ``None`` when the model does not say.
        self.depth: Optional[DepthMap] = prediction.depth if isinstance(prediction, DepthResult) else None
        self._shares: Tuple[ClassShare, ...] = prediction.shares if isinstance(prediction, SemsegResult) else ()
        #: The mask of each of :attr:`boxes`, in the same order, or ``None`` when the model has no masks.
        self.masks = masks
        #: The keypoints of each of :attr:`boxes`, in the same order, or ``None`` when the model has none.
        self.keypoints = keypoints
        #: The score from which on ``prediction`` has the detections that were offered to the tracker. None when it only has
        #: those that the tracker follows.
        self._offered: Optional[float] = 0.0

    @property
    def orig_shape(self) -> Tuple[int, int]:
        """The image's ``(height, width)``."""
        return self.prediction.height, self.prediction.width

    @property
    def speed(self) -> Dict[str, float]:
        """Milliseconds spent in ``preprocess``, ``inference`` and ``postprocess``."""
        t = self.prediction.timing
        return {"preprocess": t.preprocess_ms, "inference": t.inference_ms, "postprocess": t.postprocess_ms}

    def __len__(self) -> int:
        return len(self.boxes)

    def __bool__(self) -> bool:
        return True  # An image without objects is still a result: `if results:` must not depend on the picture.

    def _not_a_list(self) -> NoReturn:
        raise TypeError(
            "one image gives one Results, not a list. Use results.boxes for its boxes, or pass a list of images to get a "
            "list of Results"
        )

    # Without these, Python would fall back to len() and __getitem__ and report something less helpful.
    def __getitem__(self, index: Any) -> NoReturn:
        self._not_a_list()

    def __iter__(self) -> Iterator[Any]:
        self._not_a_list()

    def __repr__(self) -> str:
        return f"Results({self.verbose()!r}, path={self.path!r}, orig_shape={self.orig_shape})"

    def verbose(self) -> str:
        """One line for a log, such as ``2 person, 1 dog, 14.2 ms``.

        For a classification it is ``cat 0.91, dog 0.05, 3.1 ms``, for semantic segmentation ``road 62%, sky 21%, 9.8 ms`` with
        the five largest classes, and for depth ``1.24 to 8.93, mean 3.1, 9.8 ms``.
        """
        if self._top is not None:
            return ", ".join([*(f"{one.class_name} {one.conf:.2f}" for one in self._top), f"{self.prediction.timing.total_ms:.1f} ms"])
        if self.depth is not None:
            return f"{self.depth.min:.3g} to {self.depth.max:.3g}, mean {self.depth.mean:.3g}, {self.prediction.timing.total_ms:.1f} ms"
        if self.class_map is not None:
            from ._draw import percent

            shown = [f"{one.class_name} {percent(one)}" for one in self._shares[:5]]
            more = [f"{len(self._shares) - 5} more"] if len(self._shares) > 5 else []
            return ", ".join([*shown, *more, f"{self.prediction.timing.total_ms:.1f} ms"])
        counts: Dict[str, int] = {}
        for box in self.boxes:
            label = box.class_name or str(box.class_id)
            counts[label] = counts.get(label, 0) + 1
        found = ", ".join(f"{n} {label}" for label, n in counts.items()) or "no detections"
        return f"{found}, {self.prediction.timing.total_ms:.1f} ms"

    def summary(self, *, normalize: bool = False, decimals: int = 5) -> List[Dict[str, Any]]:
        """One dictionary per box: ``name``, ``class``, ``confidence``, ``box`` and, when tracked, ``track_id``.

        With masks there are also ``polygons``, all outlines of the object as lists of ``[x, y]``, unless they were not asked
        for. With keypoints there are ``keypoints``, a list of ``[x, y, conf]``, or ``[x, y]`` without visibility scores.

        For rotated boxes there are ``corners``, four of ``[x, y]``, and ``obb`` with ``cx``, ``cy``, ``w``, ``h`` and
        ``angle``. ``normalize=True`` leaves ``obb`` out: its sides are not along those of the image.

        Models without boxes have other dictionaries. A classification has one per class in ``prediction.top``, with ``name``,
        ``class`` and ``confidence``. Semantic segmentation has one per class in the image, with ``name``, ``class``,
        ``pixels`` and ``fraction``. Depth has a single one with ``min``, ``max`` and ``mean``.
        """
        if self._top is not None:
            return [{"name": one.class_name, "class": one.class_id, "confidence": round(one.conf, decimals)} for one in self._top]
        if self.class_map is not None:
            return [
                {"name": one.class_name, "class": one.class_id, "pixels": one.pixels, "fraction": round(one.fraction, decimals)}
                for one in self._shares
            ]
        if self.depth is not None:
            return [{name: round(getattr(self.depth, name), decimals) for name in _DEPTHS}]
        height, width = self.orig_shape if normalize else (1, 1)

        def point(x: float, y: float, *conf: float) -> List[float]:
            return [round(value, decimals) for value in (x / width, y / height, *conf)]

        polygons = self.masks.polygons if self.masks is not None and self._has_outlines() else ()
        keypoints = self.keypoints.data if self.keypoints is not None else ()
        corners = self.obb.xyxyxyxy if self.obb is not None else ()
        rows = []
        for i, (box, xyxy) in enumerate(zip(self.boxes, self.boxes.xyxyn if normalize else self.boxes.xyxy)):
            row: Dict[str, Any] = {
                "name": box.class_name, "class": box.class_id, "confidence": round(box.conf, decimals),
                "box": {key: round(value, decimals) for key, value in zip(("x1", "y1", "x2", "y2"), xyxy)},
            }
            if box.track_id is not None:
                row["track_id"] = box.track_id
            if polygons:
                row["polygons"] = [[point(x, y) for x, y in outline] for outline in polygons[i]]
            if keypoints:
                row["keypoints"] = [point(*values) for values in keypoints[i]]
            if self.obb is not None and _is_known(corners[i]):
                row["corners"] = [point(x, y) for x, y in corners[i]]
                if not normalize:
                    row["obb"] = {key: round(value, decimals) for key, value in zip(_XYWHR, self.obb.xywhr[i])}
            rows.append(row)
        return rows

    def _has_outlines(self) -> bool:
        return not isinstance(self.prediction, SegmentResult) or self.prediction.polygons is not None

    def to_json(self, *, normalize: bool = False, decimals: int = 5, indent: Optional[int] = None) -> str:
        """:meth:`summary` as JSON text."""
        return json.dumps(self.summary(normalize=normalize, decimals=decimals), indent=indent, ensure_ascii=False)

    def plot(
        self, *, line_width: Optional[int] = None, labels: bool = True, conf: bool = True, boxes: bool = True,
        masks: bool = True, keypoints: bool = True, probs: bool = True, class_map: bool = True, depth: bool = True,
        depth_range: Optional[Tuple[float, float]] = None,
    ) -> Any:
        """The image with everything that was found in it, as a new ``PIL.Image``. Needs Pillow.

        That is the boxes with their class names, scores and track ids, the masks as a tint with an outline, and the keypoints
        with a probability of at least 0.5. The 17 keypoints of a COCO person are joined to a skeleton. Rotated boxes are
        drawn as they are. The classes of a classification are listed in the corner.

        For semantic segmentation every pixel is tinted in the colour of its class, and the classes are listed in the corner. A
        depth map takes the place of the image: near is red and far is blue, and the corner says how near and how far. To give
        the frames of a video the same colours, set both ends with ``depth_range``, such as ``(0, 20)``.

        ``boxes``, ``masks``, ``keypoints``, ``probs``, ``class_map`` and ``depth`` can each be switched off, and ``labels``
        for all text.
        """
        from ._draw import draw_boxes, draw_class_map, draw_classes, draw_depth, draw_keypoints, draw_masks, open_rgb

        image = open_rgb(self._image(), bgr=self._bgr)
        if class_map and self.class_map is not None:
            draw_class_map(image, self.class_map, self._shares, line_width=line_width, labels=labels, conf=conf)
        if depth and self.depth is not None:
            draw_depth(image, self.depth, line_width=line_width, labels=labels, depth_range=depth_range)
        if masks and self.masks is not None:
            draw_masks(image, self.boxes, self.masks.data)
        if boxes:
            corners = [c if _is_known(c) else None for c in self.obb.xyxyxyxy] if self.obb is not None else None
            draw_boxes(image, self.boxes, line_width=line_width, labels=labels, conf=conf, corners=corners)
        if keypoints and self.keypoints is not None:
            draw_keypoints(image, self.keypoints.data, line_width=line_width)
        if probs and labels and self._top:
            draw_classes(image, self._top, line_width=line_width, conf=conf)
        return image

    def _image(self) -> Any:
        if self.orig_img is None:
            raise ValueError(
                "this Results has no image: the frames of a video are not kept. Use save=True for an annotated video, or "
                "pass the frames yourself"
            )
        return self.orig_img

    def save(self, path: PathLike, **plot_options: Any) -> str:
        """Writes :meth:`plot` to ``path``, creating its folder, and returns the path. The suffix picks the format."""
        target = Path(path)
        if isinstance(self.orig_img, (str, os.PathLike)) and _same_file(target, Path(self.orig_img)):
            raise ValueError(f"{target} is the input image: save the drawing under another name")
        image = self.plot(**plot_options)
        target.parent.mkdir(parents=True, exist_ok=True)
        image.save(target, **({"quality": 95} if target.suffix.lower() in (".jpg", ".jpeg") else {}))
        self.save_path = str(target)
        return self.save_path

    def save_txt(self, path: PathLike, *, save_conf: bool = False) -> str:
        """Writes one YOLO label line per object, ``class cx cy w h [conf] [track id]``, and returns the path.

        Coordinates are fractions of the image, cut off at its edges. An existing file is replaced. Without boxes the file
        is empty, which marks an image with nothing in it.

        The labels fit the model's task. For a segmentation model the outline of the object's largest part takes the place
        of the box, ``class x1 y1 x2 y2 x3 y3 ...``. For a pose model ``x y v`` follows for every keypoint, or ``x y``
        without visibility scores. ``v`` is 2, or 0 when the probability is under 0.5. For an oriented-box model it is
        ``class x1 y1 x2 y2 x3 y3 x4 y4``, the four corners. Of a box that goes over the edge it is the largest box at
        the same angle that fits inside both that one and the image.

        Labels cannot say what a whole image shows, so a classification model gets one line ``probability name`` for each
        class in ``prediction.top``. Line breaks in a name become spaces.

        A value for every pixel does not fit into such a file: save ``class_map`` or ``depth`` as a PNG with its ``save``.
        """
        if self.class_map is not None or self.depth is not None:
            name = "class_map" if self.depth is None else "depth"
            raise ValueError(f"a label file has a line per object, and this result has a value per pixel: use {name}.save('labels.png')")
        if self._top is not None:
            # A line break in a name would make two lines of one.
            return _write_lines(path, [f"{one.conf:.6f} {' '.join(one.class_name.splitlines())}" for one in self._top])
        height, width = self.orig_shape
        outlines = self.masks.xyn if self.masks is not None and len(self.boxes) else None  # Without boxes none are missing.
        keypoints = self.keypoints.data if self.keypoints is not None else None
        rotated = self.obb.xyxyxyxy if self.obb is not None else None
        lines = []
        for i, box in enumerate(self.boxes):
            x1, x2 = (min(max(x / width, 0.0), 1.0) for x in (box.x1, box.x2))
            y1, y2 = (min(max(y / height, 0.0), 1.0) for y in (box.y1, box.y2))
            if x2 <= x1 or y2 <= y1:
                continue  # A track that left the image.
            values = [(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1]
            if outlines is not None:
                values = [v for point in outlines[i] for v in point]
                if not values:
                    continue  # No pixel is over the threshold, and a line without an outline is broken.
            if rotated is not None:
                visible = _visible(rotated[i], width, height) if _is_known(rotated[i]) else ()
                if not visible:
                    continue  # Nothing of it is in the image, or its angle is not known.
                values = [v for x, y in visible for v in (x / width, y / height)]
            if keypoints is not None and not keypoints[i]:
                continue  # A pose line without keypoints is broken too.
            line = f"{box.class_id} " + " ".join(f"{v:.6f}" for v in values)
            for x, y, *seen in keypoints[i] if keypoints is not None else ():
                x, y = min(max(x / width, 0.0), 1.0), min(max(y / height, 0.0), 1.0)
                line += (f" {x:.6f} {y:.6f}" + (" 2" if seen else "")) if not seen or seen[0] >= 0.5 else " 0 0 0"
            line += f" {box.conf:.6f}" if save_conf else ""
            lines.append(line + (f" {box.track_id}" if box.track_id is not None else ""))
        return _write_lines(path, lines)

    def save_crop(self, save_dir: PathLike) -> List[str]:
        """Writes each box as an image to ``save_dir/<class>/<image name>_<n>.jpg`` and returns the paths. Needs Pillow.

        Of a rotated box that is the upright one around it.
        """
        from ._draw import open_rgb

        image, stem, paths = open_rgb(self._image(), bgr=self._bgr), Path(self.path).stem if self.path else "image", []
        for box in self.boxes:
            left, top = max(0, math.floor(box.x1)), max(0, math.floor(box.y1))
            right, bottom = min(image.width, math.ceil(box.x2)), min(image.height, math.ceil(box.y2))
            if right <= left or bottom <= top:
                continue
            folder = Path(save_dir) / _folder_name(box)
            folder.mkdir(parents=True, exist_ok=True)
            number = 1
            while (target := folder / f"{stem}_{number}.jpg").exists():  # Frames without a name share the stem.
                number += 1
            image.crop((left, top, right, bottom)).save(target, quality=95)
            paths.append(str(target))
        return paths

    def to_df(self, *, normalize: bool = False, decimals: int = 5) -> Any:
        """One row per box as a ``pandas.DataFrame``: ``name, class, confidence, x1, y1, x2, y2`` and ``track_id``.

        Rotated boxes also have ``cx, cy, w, h, angle``, unless ``normalize`` is on. The rows of a classification are its
        most likely classes and have the first three columns only. For semantic segmentation and depth the columns are the keys
        of :meth:`summary`.
        """
        try:
            import pandas
        except ImportError as exc:
            raise FoloMissingToolError("Results.to_df() needs pandas: pip install pandas") from exc
        columns = ["name", "class", "confidence"]
        if self.class_map is not None or self.depth is not None:
            columns = ["name", "class", "pixels", "fraction"] if self.depth is None else list(_DEPTHS)
        elif self._top is None:
            columns += ["x1", "y1", "x2", "y2", *(_XYWHR if self.obb is not None and not normalize else ())]
        columns += ["track_id"] if self.tracks is not None else []
        rows = [{**row.pop("box", {}), **row.pop("obb", {}), **row} for row in self.summary(normalize=normalize, decimals=decimals)]
        return pandas.DataFrame(rows, columns=columns)


_XYWHR = ("cx", "cy", "w", "h", "angle")
_DEPTHS = ("min", "max", "mean")


def _is_known(corners: Sequence[Point]) -> bool:
    """Whether a rotated box is there: that of a track is NaN when its detection is not known."""
    return corners[0][0] == corners[0][0]


def _visible(corners: Sequence[Point], width: float, height: float) -> Sequence[Point]:
    """The largest box at the same angle that is inside both this one and the image, or nothing if they do not meet.

    Moving corners to the edge of the image would turn the box, and find boxes that only pass by a corner of the image.
    """
    if all(0.0 <= x <= width and 0.0 <= y <= height for x, y in corners):
        return corners
    # The points of the box are its first corner plus shares `s` and `t` of the two sides that follow it.
    (x, y), (x1, y1), (x2, y2), _ = corners
    (ax, ay), (bx, by) = (x1 - x, y1 - y), (x2 - x1, y2 - y1)
    lows: List[Tuple[float, float, float]] = []
    highs: List[Tuple[float, float, float]] = []
    # Each edge of the image limits the corner that is furthest that way: `s * along + t * across <= room`. So it bounds one
    # end of the shares `s` by `limit - by_t0 * t0 - by_t1 * t1`. A side along an edge is all inside or all outside of it.
    for along, across, near, far in ((ax, bx, x, width - x), (ay, by, y, height - y)):
        along = along if abs(along) > 1e-9 else 1e-9
        for side, turn, room in ((-along, -across, near), (along, across, far)):
            bound = room / side, 0.0 if turn > 0 else turn / side, turn / side if turn > 0 else 0.0
            (lows if side < 0 else highs).append(bound)
    (a, a0, a1), (b, b0, b1) = lows
    (c, c0, c1), (d, d0, d1) = highs

    def reach(t0: float, t1: float) -> Tuple[float, float]:
        return max(0.0, a - a0 * t0 - a1 * t1, b - b0 * t0 - b1 * t1), min(1.0, c - c0 * t0 - c1 * t1, d - d0 * t0 - d1 * t1)

    def size(t0: float, t1: float) -> float:
        s0, s1 = reach(t0, t1)
        return (s1 - s0) * (t1 - t0 if s1 > s0 else 1.0)  # Below 0 it tells how far from fitting it is.

    share, t0 = _peak(lambda t: _peak(lambda other: size(t, other), t, 1.0)[0], 0.0, 1.0)
    if share * abs(ax * by - ay * bx) < 1e-6:
        return ()
    t1 = _peak(lambda other: size(t0, other), t0, 1.0)[1]
    s0, s1 = reach(t0, t1)
    return [
        (min(max(x + s * ax + t * bx, 0.0), width), min(max(y + s * ay + t * by, 0.0), height))  # But for rounding, inside.
        for s, t in ((s0, t0), (s1, t0), (s1, t1), (s0, t1))
    ]


def _peak(value: Callable[[float], float], low: float, high: float) -> Tuple[float, float]:
    """The highest value of a function that rises to one peak and falls, and where that is, by golden section search."""
    golden, ends = (math.sqrt(5) - 1) / 2, (low, high)
    a, b = high - golden * (high - low), low + golden * (high - low)
    at_a, at_b = value(a), value(b)
    for _ in range(32):  # To less than a millionth of the range.
        if at_a < at_b:
            low, a, at_a = a, b, at_b
            b = low + golden * (high - low)
            at_b = value(b)
        else:
            high, b, at_b = b, a, at_a
            a = high - golden * (high - low)
            at_a = value(a)
    return max((at_a, a), (at_b, b), *((value(end), end) for end in ends))


def _write_lines(path: PathLike, lines: Sequence[str]) -> str:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("".join(line + "\n" for line in lines), encoding="utf-8")
    return str(target)


def _folder_name(box: DetectionBox) -> str:
    """A class name as one safe folder name. It comes from the weights file, so it could be ``..`` or hold a slash."""
    name = "".join(c if c.isalnum() or c in " -_" else "_" for c in box.class_name).strip()
    return name or f"class_{box.class_id}"


def _same_file(a: Path, b: Path) -> bool:
    try:
        return a.samefile(b)
    except OSError:  # One of them does not exist.
        return False
