"""Measures how far objects are from each other, and says when two of them come too close."""

from __future__ import annotations

import math
from itertools import combinations
from typing import Any, Dict, List, NamedTuple, Optional, Tuple

from ..types import DetectionBox
from ._common import Canvas, Classes, Point, Solution, Source, count, middle, number


class Distance(NamedTuple):
    """The distance between two objects in one frame."""
    first: DetectionBox; second: DetectionBox
    #: Metres with ``pixels_per_meter``, else pixels.
    value: float
    #: Whether they are closer than ``min_distance``.
    close: bool
    #: Whether they came that close just now, so that one encounter gives one alert.
    alert: bool
    #: The two places that were measured, in image pixels.
    points: Tuple[Point, Point]


class DistanceCalculator(Solution):
    """Measures the distance between every two objects.

    >>> from folo import DetectionBox
    >>> gaps = DistanceCalculator(pixels_per_meter=20, min_distance=3, anchor="bottom")
    >>> for x in (100, 50, 40):
    ...     worker = DetectionBox(0, 0, 20, 60, 0.9, 0, "person", track_id=1)
    ...     pair = gaps.update([worker, DetectionBox(x, 0, x + 20, 60, 0.9, 1, "forklift", track_id=2)])[0]
    ...     print(pair.value, pair.close, pair.alert)
    5.0 False False
    2.5 True True
    2.0 True False

    A distance in the image is one on the ground only for a camera that looks straight down, where one scale fits everywhere.
    For a camera at an angle, two people behind each other look closer than they are.
    """

    def __init__(
        self, *, pixels_per_meter: Optional[float] = None, min_distance: Optional[float] = None, cooldown: int = 30,
        classes: Optional[Classes] = None, anchor: str = "center",
    ) -> None:
        """Distances are in metres with ``pixels_per_meter``, and in pixels without it. So is ``min_distance``.

        Two objects that are closer than ``min_distance`` give one alert, and another one only after they were apart, or out of
        sight, for more than ``cooldown`` frames. ``classes`` are the ids or names to measure between. ``anchor`` is the point
        of a box that is measured: ``center``, ``bottom``, ``top``, ``left`` or ``right``.
        """
        super().__init__(classes, anchor)
        self.unit = "px" if pixels_per_meter is None else "m"
        self._pixels = 1.0 if pixels_per_meter is None else number(pixels_per_meter, "pixels_per_meter", above=0)
        self._least = number(min_distance, "min_distance", above=0) if min_distance is not None else None
        self._cooldown = count(cooldown, "cooldown", least=0)
        self.reset()

    def reset(self) -> None:
        """Forgets who was close to whom."""
        self._frame, self._close, self._last = 0, {}, []  # type: ignore[var-annotated]
        self._close: Dict[Tuple[int, int], int]; self._last: List[Distance]

    def update(self, result: Source) -> List[Distance]:
        """Takes the objects of the next frame, and returns every pair of them, the closest first.

        Results of ``predict`` work too. Without track ids every frame in which two objects are close is an alert. The number
        of pairs grows with the square of the number of objects.
        """
        boxes = self._select(result, tracked=False)
        self._frame += 1
        self._close = {pair: seen for pair, seen in self._close.items() if self._frame - seen <= self._cooldown + 1}
        places = [(box, self._where(box)) for box in boxes]
        self._last = sorted((self._pair(*a, *b) for a, b in combinations(places, 2)), key=lambda pair: pair.value)
        return list(self._last)

    def _pair(self, first: DetectionBox, start: Point, second: DetectionBox, end: Point) -> Distance:
        value = math.dist(start, end) / self._pixels  # Times 1 / pixels, 98 / 49 is less than 2.
        close = alert = self._least is not None and value < self._least
        if close and first.track_id is not None and second.track_id is not None:
            key = min(first.track_id, second.track_id), max(first.track_id, second.track_id)
            alert = key not in self._close
            self._close[key] = self._frame
        return Distance(first, second, value, close, alert, (start, end))

    def draw(self, image: Any, *, bgr: bool = False) -> Any:
        """A copy of ``image`` with a line and the distance between two objects, as a ``PIL.Image``. Needs Pillow.

        With ``min_distance`` it shows the pairs that are too close, in red, and without it every pair.
        """
        canvas = Canvas(image, bgr)
        shown = [pair for pair in reversed(self._last) if pair.close or self._least is None]
        for pair in shown:
            canvas.outline(pair.points, 0 if pair.close else 1)
        for pair in shown:  # The closest last, so that its label is on top.
            digits = 1 if self.unit == "m" else 0
            canvas.text(middle(pair.points), f"{pair.value:.{digits}f} {self.unit}", 0 if pair.close else 1, pair.points)
        return canvas.image


__all__ = ("Distance", "DistanceCalculator")
