"""Counts objects: those that cross a line or enter a region, and those that stay in each of several regions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import AbstractSet, Any, Dict, Iterable, List, Mapping, NamedTuple, Optional, Sequence, Set, Tuple, Union

from ..errors import _invalid_config
from ..types import DetectionBox
from ._common import (
    SPARE, Canvas, Classes, Clock, Point, Solution, Source, Tracks, crossing, distance_to_line, distance_to_segment, inside, label,
    middle, no_time, number, points,
)


@dataclass(frozen=True)
class Crossing:
    """One object that crossed the line, or the edge of the region."""

    track_id: int
    class_id: int
    class_name: str
    #: ``in`` or ``out``.
    direction: str
    #: The number of the ``update`` that saw it, from 0.
    frame: int
    #: Where the object was after it crossed.
    point: Point


class _Path:
    """Where a track was: the last point, the last clear side, and whether it met the line since then."""

    __slots__ = ("last", "met", "side")

    def __init__(self) -> None:
        self.last: Optional[Point] = None
        self.side = 0
        self.met = False


class ObjectCounter(Solution):
    """Counts tracked objects that cross a line, or that enter and leave a region.

    >>> from folo import DetectionBox
    >>> counter = ObjectCounter([(0, 50), (100, 50)])
    >>> for y in (20, 40, 60):
    ...     crossed = counter.update([DetectionBox(40, y - 5, 50, y + 5, 0.9, 0, "car", track_id=1)])
    >>> crossed[0].direction, counter.in_count, counter.out_count
    ('in', 1, 0)

    **Two points are a line.** Crossing to its right-hand side, seen along the way from the first point to the second, is
    ``in``. So for a line drawn from left to right, down is ``in``. Swap the points to swap the directions. An object that
    goes around an end of the line does not count.

    **Three or more points are a region.** An object that is inside when it first appears did not enter, so only its way out
    counts.

    Every crossing counts, so an object that comes back counts again.
    """

    def __init__(
        self, region: Iterable[Point], *, classes: Optional[Classes] = None, anchor: str = "center", margin: float = 0.0,
        forget_after: int = 300,
    ) -> None:
        """``region`` holds two or more ``(x, y)`` points in image pixels.

        ``classes`` are the ids or names that count. ``anchor`` is the point of a box that has to cross: ``center``,
        ``bottom``, ``top``, ``left`` or ``right``. An object only counts when it is more than ``margin`` pixels past the
        line, so that one that stands on it does not count again and again. After ``forget_after`` frames without an object
        its path starts anew.
        """
        super().__init__(classes, anchor)
        self.region = points(region, "region", least=2)
        self._margin = number(margin, "margin", least=0)
        self._tracks = Tracks(_Path, forget_after)
        self._counts: Dict[str, Dict[str, int]] = {}

    @property
    def in_count(self) -> int:
        """How many crossed inwards."""
        return sum(row["in"] for row in self._counts.values())

    @property
    def out_count(self) -> int:
        """How many crossed outwards."""
        return sum(row["out"] for row in self._counts.values())

    @property
    def per_class(self) -> Dict[str, Dict[str, int]]:
        """The counts of each class that crossed, such as ``{"car": {"in": 3, "out": 1}}``."""
        return {name: dict(row) for name, row in self._counts.items()}

    def reset(self) -> None:
        """Sets the counts to 0 and forgets every object."""
        self._counts.clear()
        self._tracks.reset()

    def update(self, result: Source) -> List[Crossing]:
        """Takes the tracked objects of the next frame, and returns those that crossed in it."""
        boxes, frame = self._select(result, tracked=True), self._tracks.next_frame()
        found = []
        for box in boxes:
            path, point = self._tracks.get(_track(box)), self._where(box)
            if direction := (self._line(path, point) if len(self.region) == 2 else self._polygon(path, point)):
                self._counts.setdefault(label(box), {"in": 0, "out": 0})[direction] += 1
                found.append(Crossing(_track(box), box.class_id, label(box), direction, frame, point))
            path.last = point
        return found

    def _line(self, path: _Path, point: Point) -> Optional[str]:
        a, b = self.region
        off = distance_to_line(point, a, b)
        side = 1 if off > 0 else -1 if off < 0 else 0
        path.met |= path.last is not None and crossing(path.last, point, a, b) is not None
        if side == path.side:  # It turned around within the margin, so that does not count for a way around the line later.
            path.met = False
        # Where an object is first seen is its side, also within the margin.
        return self._moved(path, side if abs(off) > self._margin or not path.side else 0, path.met)

    def _polygon(self, path: _Path, point: Point) -> Optional[str]:
        corners = self.region
        side = 1 if inside(point, corners) else -1
        if self._margin and path.side and side != path.side:
            edge = min(distance_to_segment(point, a, b) for a, b in zip(corners, (*corners[1:], corners[0])))
            side = 0 if edge <= self._margin else side
        return self._moved(path, side, True)

    @staticmethod
    def _moved(path: _Path, side: int, met: bool) -> Optional[str]:
        """The direction when an object is on another side than before. Side 0 is too close to tell."""
        if side == 0:
            return None
        before, path.side, path.met = path.side, side, False
        return ("in" if side > 0 else "out") if met and before not in (0, side) else None

    def draw(self, image: Any, *, bgr: bool = False) -> Any:
        """A copy of ``image`` with the line or region and the counts, as a ``PIL.Image``. Needs Pillow."""
        canvas = Canvas(image, bgr)
        canvas.outline(self.region)
        canvas.text(middle(self.region), f"in {self.in_count}  out {self.out_count}")
        return canvas.image


def _track(box: DetectionBox) -> int:
    assert box.track_id is not None  # `_select` made sure.
    return box.track_id


# --- Regions --------------------------------------------------------------------------------------------------------

#: Polygons by name, or a list of them.
Regions = Union[Mapping[str, Iterable[Point]], Iterable[Iterable[Point]]]


class Visit(NamedTuple):
    """One stay of an object in a region. Times are seconds on the clock of the counter."""

    region: str
    track_id: int
    class_name: str
    entered: float
    left: float

    @property
    def seconds(self) -> float:
        """How long it stayed."""
        return self.left - self.entered


@dataclass(frozen=True)
class RegionStatus:
    """One region after an update."""

    name: str
    #: Objects inside in this frame, in all and per class.
    count: int
    per_class: Mapping[str, int]
    #: The most objects that were inside at once.
    peak: int
    #: Seconds since each track that is inside came in.
    dwell: Mapping[int, float]
    #: Visits that ended in this update.
    finished: Tuple[Visit, ...]
    #: The number of visits that ended so far, and how long they took.
    visits: int
    mean_dwell: float
    max_dwell: float


class _Region:
    """The polygon and running totals of one region. ``present`` has ``[entered, last seen inside, class, missed]`` per track.

    ``missed`` says whether there was a frame without the track since then. Visits of less than ``least`` seconds do not count.
    """

    def __init__(self, name: str, corners: Tuple[Point, ...], least: float) -> None:
        self.name, self.corners, self._least = name, corners, least
        self.reset()

    def reset(self) -> None:
        self.present: Dict[int, List[Any]] = {}
        self._outside: Set[int] = set()
        self.count = self.peak = self.visits = 0
        self.total = self.longest = 0.0

    @property
    def mean(self) -> float:
        """How long the visits that ended took on average."""
        return self.total / self.visits if self.visits else 0.0

    def stay(self, box: DetectionBox, now: float) -> float:
        """Notes that a track is inside, and returns the seconds since it came in."""
        entry = self.present.setdefault(_track(box), [now, now, label(box), False])
        entry[1:] = now, label(box), False
        self._outside.discard(_track(box))
        entered: float = entry[0]
        return now - entered

    def stays(self, outside: AbstractSet[int]) -> Dict[int, float]:
        """How long each track was seen inside so far, from the first that came in. ``outside`` are those seen elsewhere now.

        Leaves out those that do not count yet, and those that were outside when they were last seen.
        """
        self._outside = self.present.keys() & (self._outside | outside)
        return {
            key: last - start for key, (start, last, _, _) in self.present.items()
            if key not in self._outside and last - start >= self._least - SPARE
        }

    def leave(self, now: float, patience: float, inside: AbstractSet[Optional[int]]) -> List[Visit]:
        """Ends the visits of tracks that were gone for longer than ``patience``. ``inside`` are those in this frame."""
        gone = []
        for key, entry in self.present.items():
            entry[3] |= key not in inside
            if entry[3] and (not patience or now - entry[1] > patience + SPARE):  # Two frames can have the same time.
                gone.append(key)
        return self.finish(gone)

    def finish(self, tracks: Iterable[int]) -> List[Visit]:
        """Ends the visits of these tracks when they were last seen inside."""
        ended = [Visit(self.name, key, name, start, last) for key in tracks for start, last, name, _ in (self.present.pop(key),)]
        ended = [visit for visit in ended if visit.seconds >= self._least - SPARE]
        for visit in ended:
            self.visits += 1
            self.total += visit.seconds
            self.longest = max(self.longest, visit.seconds)
        return ended


class Zones(Solution):
    """Several regions with the visits to them, and a clock."""

    def __init__(
        self, regions: Regions, fps: Optional[float], classes: Optional[Classes], anchor: str, patience: float, least: float = 0.0,
    ) -> None:
        super().__init__(classes, anchor)
        named = regions.items() if isinstance(regions, Mapping) else ((str(i), region) for i, region in enumerate(regions, 1))
        self._regions = [_Region(str(name), points(corners, f"region {name}", least=3), least) for name, corners in named]
        if not self._regions:
            raise _invalid_config(f"{type(self).__name__} needs at least one polygon, got none")
        self._clock, self._patience = Clock(fps), number(patience, "patience", least=0)

    def reset(self) -> None:
        """Forgets every object and visit, and starts the clock again."""
        self._clock.reset()
        for region in self._regions:
            region.reset()

    def finish(self) -> List[Visit]:
        """Ends the visits that are still going on, for the end of a video, and returns them."""
        return [visit for region in self._regions for visit in region.finish(tuple(region.present))]


class RegionCounter(Zones):
    """Counts the objects in each of several regions, and measures how long each one stays.

    >>> from folo import DetectionBox
    >>> zones = RegionCounter({"till": [(0, 0), (100, 0), (100, 100), (0, 100)]}, fps=10)
    >>> for _ in range(21):
    ...     status = zones.update([DetectionBox(40, 40, 60, 60, 0.9, 0, "person", track_id=7)])
    >>> status["till"].count, status["till"].dwell
    (1, {7: 2.0})

    Occupancy works for the results of ``predict`` too. The time that an object stays needs the track ids of ``track``.
    Regions may overlap.
    """

    def __init__(
        self, regions: Regions, *, fps: Optional[float] = None, classes: Optional[Classes] = None, anchor: str = "center",
        patience: float = 1.0,
    ) -> None:
        """``regions`` maps names to three or more ``(x, y)`` points in image pixels. A list gets the names ``1``, ``2``, ...

        ``fps`` is the number of frames per second that reach :meth:`update`, so half the video's when every second frame is
        skipped. Detections flicker, so an object that is missing for up to ``patience`` seconds is still on the same visit.
        With 0, the first frame without it ends the visit. ``classes`` and ``anchor`` are those of :class:`ObjectCounter`.
        """
        super().__init__(regions, fps, classes, anchor, patience)

    def update(self, result: Source, *, timestamp: Optional[float] = None) -> Dict[str, RegionStatus]:
        """Takes the objects of the next frame, and returns the state of every region by name.

        ``timestamp`` is the time of the frame in seconds, for a camera whose frames do not come at a steady rate.
        """
        boxes = [(box, self._where(box)) for box in self._select(result, tracked=False)]
        now = self._clock.tick(timestamp)
        if now is None and (any(box.track_id is not None for box, _ in boxes) or any(region.present for region in self._regions)):
            raise no_time("RegionCounter")
        return {
            region.name: self._status(region, [box for box, at in boxes if inside(at, region.corners)], now) for region in self._regions
        }

    def _status(self, region: _Region, boxes: Sequence[DetectionBox], now: Optional[float]) -> RegionStatus:
        # First, so that a track that comes back too late ends one visit and starts the next.
        finished = region.leave(now, self._patience, {box.track_id for box in boxes}) if now is not None else []
        per_class: Dict[str, int] = {}
        dwell: Dict[int, float] = {}
        for box in boxes:
            per_class[label(box)] = per_class.get(label(box), 0) + 1
            if box.track_id is not None and now is not None:
                dwell[box.track_id] = region.stay(box, now)
        region.count, region.peak = len(boxes), max(region.peak, len(boxes))
        return RegionStatus(
            region.name, len(boxes), per_class, region.peak, dwell, tuple(finished), region.visits, region.mean, region.longest,
        )

    def draw(self, image: Any, *, bgr: bool = False) -> Any:
        """A copy of ``image`` with every region, its name and its count, as a ``PIL.Image``. Needs Pillow."""
        canvas = Canvas(image, bgr)
        for i, region in enumerate(self._regions):
            canvas.outline(region.corners, i)
        for i, region in enumerate(self._regions):
            canvas.text(middle(region.corners), f"{region.name}: {region.count}", i)
        return canvas.image


__all__ = ("Crossing", "ObjectCounter", "RegionCounter", "RegionStatus", "Visit")
