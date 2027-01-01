"""What the solutions share: which boxes count, where an object is, what time it is, geometry, and drawing."""

from __future__ import annotations

import math
from typing import Any, Callable, Dict, FrozenSet, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

from .._ffi import _is_strict_int
from ..errors import _invalid_config
from ..results import Results
from ..types import DetectionBox, PredictionResult, TrackResult

Point = Tuple[float, float]
#: What ``update`` takes: a result of ``Folo.track`` or ``Folo.predict``, of the native classes, or any boxes.
Source = Union[Results, TrackResult, PredictionResult, Iterable[DetectionBox]]
Classes = Union[int, str, Iterable[Union[int, str]]]

_ANCHORS: Dict[str, Tuple[float, float]] = {
    "center": (0.5, 0.5), "bottom": (0.5, 1.0), "top": (0.5, 0.0), "left": (0.0, 0.5), "right": (1.0, 0.5),
}


def number(value: Any, name: str, *, above: float = -math.inf, least: float = -math.inf, most: float = math.inf) -> float:
    """``value`` as a finite float, or a clear error."""
    is_number = isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
    if is_number and value > above and least <= value <= most:
        return float(value)
    limits = " and ".join(f"{sign} {limit:g}" for sign, limit in ((">", above), (">=", least), ("<=", most)) if math.isfinite(limit))
    raise _invalid_config(f"{name} must be a finite number {limits}".rstrip() + f", got {value!r}")


def count(value: Any, name: str, *, least: int = 1) -> int:
    """``value`` as an integer of at least ``least``, or a clear error."""
    if not _is_strict_int(value) or value < least:
        raise _invalid_config(f"{name} must be an integer of at least {least}, got {value!r}")
    return int(value)


def choice(value: Any, name: str, allowed: Iterable[str]) -> str:
    """``value`` when it is one of ``allowed``, or a clear error."""
    if value not in (options := tuple(allowed)):
        raise _invalid_config(f"{name} must be one of {', '.join(options)}, got {value!r}")
    return str(value)


def points(value: Any, name: str, *, least: int, most: Optional[int] = None) -> Tuple[Point, ...]:
    """Image points as pairs of floats, or a clear error."""
    try:
        found = tuple((float(x), float(y)) for x, y in value)
    except (TypeError, ValueError):
        raise _invalid_config(f"{name} must be a list of (x, y) points in image pixels, got {value!r}") from None
    if not least <= len(found) <= (most or len(found)):
        raise _invalid_config(f"{name} needs {least if most == least else f'at least {least}'} points, got {len(found)}")
    if not all(math.isfinite(v) for point in found for v in point):
        raise _invalid_config(f"{name} has a point that is not finite: {found}")
    if all(p == found[0] for p in found) or len(found) > 2 and all(cross(found[0], b, p) == 0 for b in found for p in found):
        raise _invalid_config(f"the points of {name} are all {'the same' if len(found) == 2 else 'on one line'}: {found}")
    return found


# --- Geometry -------------------------------------------------------------------------------------------------------

def cross(a: Point, b: Point, p: Point) -> float:
    """Over 0 when ``p`` is to the right of the way from ``a`` to ``b`` as the image shows it, and 0 on that line."""
    return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])


def distance_to_line(p: Point, a: Point, b: Point) -> float:
    """Signed distance in pixels from the endless line through ``a`` and ``b``, with the sign of :func:`cross`."""
    return cross(a, b, p) / math.dist(a, b)


def distance_to_segment(p: Point, a: Point, b: Point) -> float:
    """Distance in pixels from the piece of line between ``a`` and ``b``."""
    dx, dy = b[0] - a[0], b[1] - a[1]
    length = dx * dx + dy * dy
    along = min(1.0, max(0.0, ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / length)) if length else 0.0
    return math.dist(p, (a[0] + along * dx, a[1] + along * dy))


def crossing(p: Point, q: Point, a: Point, b: Point) -> Optional[float]:
    """How far along the way from ``p`` to ``q`` it meets the piece of line from ``a`` to ``b``: 0 to 1, or None."""
    start, end = cross(a, b, p), cross(a, b, q)
    if start == end or start * end > 0:  # Along the line or on one side of it.
        return None
    along = start / (start - end)
    met = (p[0] + along * (q[0] - p[0]), p[1] + along * (q[1] - p[1]))
    dx, dy = b[0] - a[0], b[1] - a[1]
    place = ((met[0] - a[0]) * dx + (met[1] - a[1]) * dy) / (dx * dx + dy * dy)
    return along if -1e-9 <= place <= 1 + 1e-9 else None


def inside(p: Point, polygon: Sequence[Point]) -> bool:
    """Whether ``p`` is in the polygon, which may be concave."""
    x, y = p
    found = False
    for (x1, y1), (x2, y2) in zip(polygon, (*polygon[1:], polygon[0])):
        if (y1 > y) != (y2 > y) and x < x1 + (y - y1) * (x2 - x1) / (y2 - y1):
            found = not found
    return found


# --- Objects and time -----------------------------------------------------------------------------------------------

def label(box: DetectionBox) -> str:
    """The class of a box as people know it."""
    return box.class_name or str(box.class_id)


class Solution:
    """The part that every solution has: a filter for classes, and an anchor that says where an object is."""

    def __init__(self, classes: Optional[Classes], anchor: str = "center") -> None:
        given: Iterable[Any] = () if classes is None else (classes,) if isinstance(classes, (int, str)) else tuple(classes)
        for item in given:
            if not isinstance(item, str) and not _is_strict_int(item):
                raise _invalid_config(f"classes takes class ids and names, got {item!r}")
        if classes is not None and not given:
            raise _invalid_config("classes is empty, so nothing would count: leave it out for all classes")
        self._wanted: Optional[FrozenSet[Union[int, str]]] = frozenset(given) if classes is not None else None
        self._anchor = _ANCHORS[choice(anchor, "anchor", _ANCHORS)]
        self._checked: Any = None

    def _select(self, source: Source, *, tracked: bool) -> List[DetectionBox]:
        """The boxes of a result that count. With ``tracked`` every one of them must have a track id."""
        if isinstance(source, Results):
            self._check_names(source.names)
            if tracked and source.tracks is None:
                raise self._not_tracked()
            boxes: Iterable[DetectionBox] = source.boxes
        elif isinstance(source, (TrackResult, PredictionResult)):
            self._check_names(source.class_names)
            boxes = source.tracks if isinstance(source, TrackResult) else source.boxes
        else:
            boxes = tuple(source)
            if wrong := [box for box in boxes if not isinstance(box, DetectionBox)]:
                raise TypeError(f"expected one result or its boxes, got a list with {type(wrong[0]).__name__}: pass the results one by one")
        wanted = self._wanted
        found = [box for box in boxes if wanted is None or box.class_id in wanted or box.class_name in wanted]
        if tracked and any(box.track_id is None for box in found):
            raise self._not_tracked()
        return found

    def _not_tracked(self) -> Exception:
        return _invalid_config(f"{type(self).__name__} follows objects by their track ids: use the results of model.track(), not predict()")

    def _check_names(self, names: Union[Sequence[str], Mapping[int, str]]) -> None:
        """Refuses a class that the model does not have, because a typo would leave it out without a word."""
        if self._wanted is None or not names or names is self._checked:
            return
        by_id = names if isinstance(names, Mapping) else dict(enumerate(names))
        known = {*by_id, *by_id.values()}
        if unknown := [item for item in self._wanted if item not in known]:
            have = ", ".join(list(by_id.values())[:10]) + (", ..." if len(by_id) > 10 else "")
            raise _invalid_config(f"the model has no class {', '.join(map(repr, sorted(unknown, key=str)))} (it has {have})")
        self._checked = names

    def _where(self, box: DetectionBox) -> Point:
        across, down = self._anchor
        return box.x1 + across * (box.x2 - box.x1), box.y1 + down * (box.y2 - box.y1)


#: Times are sums and differences of floats, so they are compared with this many seconds to spare.
SPARE = 1e-6


class Clock:
    """The time of each frame in seconds, from a frame rate or from the caller."""

    def __init__(self, fps: Optional[float]) -> None:
        self._fps = number(fps, "fps", above=0) if fps is not None else None
        self.reset()

    def reset(self) -> None:
        """Starts again at 0."""
        self.now: Optional[float] = None
        self._base, self._frames = 0.0, -1

    def tick(self, timestamp: Optional[float]) -> Optional[float]:
        """The time of the next frame, or None when nothing says what it is."""
        if timestamp is not None:
            base, frames = number(timestamp, "timestamp"), 0
        elif self._fps is None:
            return None
        else:
            base, frames = self._base, self._frames + 1
        now = base + (frames / self._fps if self._fps is not None else 0.0)
        if self.now is not None and now < self.now:
            raise _invalid_config(f"timestamp went back from {self.now:g} to {now:g} seconds: call reset() for another video")
        # Only now, so that a frame that was refused leaves the clock as it was.
        self.now, self._base, self._frames = now, base, frames
        return now


def no_time(what: str) -> Exception:
    """The error for a measurement in seconds without a clock."""
    return _invalid_config(f"{what} needs the time: pass fps= when you create it, or timestamp= in seconds with every update")


# --- Drawing --------------------------------------------------------------------------------------------------------

class Canvas:
    """A copy of an image to draw on, with lines and text that fit its size."""

    def __init__(self, image: Any, bgr: bool) -> None:
        from .._draw import _font, _pillow, open_rgb

        _, ImageDraw, ImageFont, _ = _pillow()
        self.image = open_rgb(image, bgr=bgr)
        self._draw = ImageDraw.Draw(self.image)
        self.width = max(2, round(sum(self.image.size) / 2 * 0.003))
        self._font = _font(ImageFont, max(12, self.width * 6))

    def outline(self, corners: Sequence[Point], index: int = 0) -> None:
        """A line through two points, or a closed shape through more."""
        from .._draw import _color

        closed = [*corners, corners[0], corners[1]] if len(corners) > 2 else list(corners)
        self._draw.line(closed, fill=_color(index)[0], width=self.width, joint="curve")

    def text(self, at: Point, text: str, index: int = 0, line: Sequence[Point] = ()) -> None:
        """A label with its middle at ``at``, moved so that all of it is in the image.

        When the label would hide a ``line``, or all but the tips of it, it goes next to that line: below it, above it, or to
        the right or left of it, where the image has room first. Without any room it stays on the line.
        """
        from .._draw import _color

        fill, ink = _color(index)
        try:
            left, top, right, bottom = self._draw.textbbox((0, 0), text, font=self._font)
        except UnicodeEncodeError:  # The old built-in font knows only Latin-1.
            text = text.encode("ascii", "replace").decode("ascii")
            left, top, right, bottom = self._draw.textbbox((0, 0), text, font=self._font)
        w, h = right - left + 2 * self.width, bottom - top + 2 * self.width
        x = max(0.0, min(at[0] - w / 2, self.image.width - w))
        y = max(0.0, min(at[1] - h / 2, self.image.height - h))
        gap = 2 * self.width  # Pillow rounds to whole pixels, and a shorter tip is hard to see.
        if line and all(x - gap < px < x + w + gap and y - gap < py < y + h + gap for px, py in line):
            xs, ys = [px for px, _ in line], [py for _, py in line]
            spots = (x, max(ys) + gap), (x, min(ys) - gap - h), (max(xs) + gap, y), (min(xs) - gap - w, y)
            fits = (spot for spot in spots if 0 <= spot[0] <= self.image.width - w and 0 <= spot[1] <= self.image.height - h)
            x, y = next(fits, (x, y))
        self._draw.rectangle((x, y, x + w, y + h), fill=fill)
        self._draw.text((x + self.width - left, y + self.width - top), text, fill=ink, font=self._font)


def middle(corners: Sequence[Point]) -> Point:
    """The mean of some points."""
    return sum(x for x, _ in corners) / len(corners), sum(y for _, y in corners) / len(corners)


class Tracks:
    """State per track id.

    A track that was not seen for ``forget_after`` frames is dropped, so that the memory does not grow with the stream.
    """

    def __init__(self, make: Callable[[], Any], forget_after: int) -> None:
        self._make, self._limit = make, count(forget_after, "forget_after")
        self.reset()

    def reset(self) -> None:
        """Forgets every track."""
        self.frame = -1
        self._states: Dict[int, List[Any]] = {}

    def next_frame(self) -> int:
        """Counts a frame, drops old tracks, and returns its number from 0."""
        self.frame += 1
        if self.frame % 32 == 0:  # Not every time: it looks at all of them.
            self._states = {key: entry for key, entry in self._states.items() if self.frame - entry[0] <= self._limit}
        return self.frame

    def get(self, track_id: int) -> Any:
        """The state of a track that is in this frame, new when it was not seen for too long."""
        entry = self._states.get(track_id)
        if entry is None or self.frame - entry[0] > self._limit:
            entry = self._states[track_id] = [self.frame, self._make()]
        entry[0] = self.frame
        return entry[1]

    def items(self) -> List[Tuple[int, Any]]:
        """The tracks that are remembered: those whose state would go on if they were in the next frame."""
        return [(key, state) for key, (seen, state) in self._states.items() if self.frame - seen < self._limit]
