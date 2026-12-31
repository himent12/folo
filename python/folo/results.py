"""What :class:`folo.Folo` returns for an image: boxes with every coordinate form, plus drawing, saving and JSON."""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterator, List, Mapping, NoReturn, Optional, Sequence, Tuple, Union, overload

from ._ffi import PathLike
from .errors import FoloMissingToolError
from .types import DetectionBox, PredictionResult, TrackResult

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


@dataclass(frozen=True)
class ObbBoxes:
    """Rotated boxes ``(cx, cy, width, height, radians)`` in image pixels, for oriented detection models."""

    xywhr: Tuple[Tuple[float, float, float, float, float], ...]
    conf: Tuple[float, ...]
    cls: Tuple[int, ...]
    id: Optional[Tuple[int, ...]] = None

    def __post_init__(self) -> None:
        _same_length("ObbBoxes", len(self.xywhr), conf=self.conf, cls=self.cls, id=self.id)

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
    def xyxy(self) -> List[Tuple[float, float, float, float]]:
        """The upright box around each rotated one."""
        return [
            (min(x for x, _ in c), min(y for _, y in c), max(x for x, _ in c), max(y for _, y in c))
            for c in self.xyxyxyxy
        ]


@dataclass(frozen=True)
class Masks:
    """One outline per object in image pixels, for segmentation models."""

    xy: Tuple[Tuple[Point, ...], ...]
    orig_shape: Tuple[int, int]

    def __len__(self) -> int:
        return len(self.xy)

    @property
    def xyn(self) -> List[Tuple[Point, ...]]:
        """The outlines as fractions of the image's width and height."""
        height, width = self.orig_shape
        return [tuple((x / width, y / height) for x, y in outline) for outline in self.xy]


@dataclass(frozen=True)
class Keypoints:
    """The keypoints of each object in image pixels, for pose models. ``conf`` is ``None`` without visibility scores."""

    xy: Tuple[Tuple[Point, ...], ...]
    orig_shape: Tuple[int, int]
    conf: Optional[Tuple[Tuple[float, ...], ...]] = None

    def __post_init__(self) -> None:
        _same_length("Keypoints", len(self.xy), conf=self.conf)

    def __len__(self) -> int:
        return len(self.xy)

    @property
    def xyn(self) -> List[Tuple[Point, ...]]:
        """The keypoints as fractions of the image's width and height."""
        height, width = self.orig_shape
        return [tuple((x / width, y / height) for x, y in points) for points in self.xy]


def _same_length(kind: str, count: int, **columns: Optional[Sequence[Any]]) -> None:
    for name, column in columns.items():
        if column is not None and len(column) != count:
            raise ValueError(f"{kind}.{name} has {len(column)} entries for {count} objects")


class Results:
    """Everything found in one image.

    ``orig_img`` is what the caller passed, not a copy: :meth:`plot` draws on what it holds at that moment.
    """

    #: Where :meth:`save` last wrote the drawing.
    save_path: Optional[str]

    def __init__(
        self, prediction: PredictionResult, names: Mapping[int, str], *, orig_img: Any = None, path: Optional[str] = None,
        bgr: bool = False, tracks: Optional[TrackResult] = None, task: str = "detect", probs: Optional[Probs] = None,
        obb: Optional[ObbBoxes] = None, masks: Optional[Masks] = None, keypoints: Optional[Keypoints] = None,
    ) -> None:
        self.prediction, self.tracks, self.names, self.task = prediction, tracks, names, task
        self.orig_img, self.path, self.save_path, self._bgr = orig_img, path, None, bgr
        boxes = prediction.boxes if tracks is None else tracks.tracks
        self.boxes = Boxes(boxes, self.orig_shape, names, is_track=tracks is not None)
        self.probs, self.obb, self.masks, self.keypoints = probs, obb, masks, keypoints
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
        """One line for a log, such as ``2 person, 1 dog, 14.2 ms``."""
        counts: Dict[str, int] = {}
        for box in self.boxes:
            label = box.class_name or str(box.class_id)
            counts[label] = counts.get(label, 0) + 1
        found = ", ".join(f"{n} {label}" for label, n in counts.items()) or "no detections"
        return f"{found}, {self.prediction.timing.total_ms:.1f} ms"

    def summary(self, *, normalize: bool = False, decimals: int = 5) -> List[Dict[str, Any]]:
        """One dictionary per box: ``name``, ``class``, ``confidence``, ``box`` and, when tracked, ``track_id``."""
        rows = []
        for box, xyxy in zip(self.boxes, self.boxes.xyxyn if normalize else self.boxes.xyxy):
            row: Dict[str, Any] = {
                "name": box.class_name, "class": box.class_id, "confidence": round(box.conf, decimals),
                "box": {key: round(value, decimals) for key, value in zip(("x1", "y1", "x2", "y2"), xyxy)},
            }
            if box.track_id is not None:
                row["track_id"] = box.track_id
            rows.append(row)
        return rows

    def to_json(self, *, normalize: bool = False, decimals: int = 5, indent: Optional[int] = None) -> str:
        """:meth:`summary` as JSON text."""
        return json.dumps(self.summary(normalize=normalize, decimals=decimals), indent=indent, ensure_ascii=False)

    def plot(self, *, line_width: Optional[int] = None, labels: bool = True, conf: bool = True) -> Any:
        """The image with its boxes, class names, scores and track ids, as a new ``PIL.Image``. Needs Pillow."""
        from ._draw import draw_boxes, open_rgb

        return draw_boxes(open_rgb(self._image(), bgr=self._bgr), self.boxes, line_width=line_width, labels=labels, conf=conf)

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
        """Writes the boxes as YOLO labels, one ``class cx cy w h [conf] [track id]`` line each, and returns the path.

        Coordinates are fractions of the image, cut off at its edges. An existing file is replaced. Without boxes the file
        is empty, which marks an image with nothing in it.
        """
        height, width = self.orig_shape
        lines = []
        for box in self.boxes:
            x1, x2 = (min(max(x / width, 0.0), 1.0) for x in (box.x1, box.x2))
            y1, y2 = (min(max(y / height, 0.0), 1.0) for y in (box.y1, box.y2))
            if x2 <= x1 or y2 <= y1:
                continue  # A track that left the image.
            line = f"{box.class_id} " + " ".join(f"{v:.6f}" for v in ((x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1))
            line += f" {box.conf:.6f}" if save_conf else ""
            lines.append(line + (f" {box.track_id}" if box.track_id is not None else ""))
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("".join(line + "\n" for line in lines), encoding="utf-8")
        return str(target)

    def save_crop(self, save_dir: PathLike) -> List[str]:
        """Writes each box as an image to ``save_dir/<class>/<image name>_<n>.jpg`` and returns the paths. Needs Pillow."""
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
        """One row per box as a ``pandas.DataFrame``: ``name, class, confidence, x1, y1, x2, y2`` and ``track_id``."""
        try:
            import pandas
        except ImportError as exc:
            raise FoloMissingToolError("Results.to_df() needs pandas: pip install pandas") from exc
        columns = ["name", "class", "confidence", "x1", "y1", "x2", "y2", *(("track_id",) if self.tracks is not None else ())]
        rows = [{**row.pop("box"), **row} for row in self.summary(normalize=normalize, decimals=decimals)]
        return pandas.DataFrame(rows, columns=columns)


def _folder_name(box: DetectionBox) -> str:
    """A class name as one safe folder name. It comes from the weights file, so it could be ``..`` or hold a slash."""
    name = "".join(c if c.isalnum() or c in " -_" else "_" for c in box.class_name).strip()
    return name or f"class_{box.class_id}"


def _same_file(a: Path, b: Path) -> bool:
    try:
        return a.samefile(b)
    except OSError:  # One of them does not exist.
        return False
