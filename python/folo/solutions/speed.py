"""Estimates how fast tracked objects move, from a known scale or from the time between two lines."""

from __future__ import annotations

import math
from collections import deque
from typing import Any, Deque, Dict, Iterable, Optional, Tuple

from ..errors import _invalid_config
from ._common import SPARE, Canvas, Classes, Clock, Point, Solution, Source, Tracks, choice, crossing, middle, no_time, number, points

_UNITS = {"km/h": 3.6, "mph": 3600 / 1609.344, "m/s": 1.0}


class _Motion:
    """What is known about one track: its recent places, when it met each line, and its last speed in metres per second."""

    __slots__ = ("met", "path", "speed")

    def __init__(self) -> None:
        self.path: Deque[Tuple[float, Point]] = deque()
        self.met: Dict[int, float] = {}
        self.speed: Optional[float] = None


class SpeedEstimator(Solution):
    """Estimates the speed of every tracked object.

    >>> from folo import DetectionBox
    >>> speed = SpeedEstimator(fps=10, pixels_per_meter=20)
    >>> for frame in range(11):
    ...     now = speed.update([DetectionBox(10 * frame, 0, 10 * frame + 40, 40, 0.9, 0, "car", track_id=1)])
    >>> round(now[1], 6)      # 10 pixels per frame are 5 metres per second.
    18.0

    There are two ways to tell it how large things are:

    - ``pixels_per_meter`` is one scale for the whole image. That is right for a camera that looks straight down, or straight
      at the plane where objects move. The speed is the distance over the last ``window`` seconds.
    - ``lines`` and ``distance`` are two lines across the road, and the metres between them. The speed is what an object
      needed from one to the other, in either direction. That is right for a camera at an angle too, where a metre close by
      has more pixels than one far away.

    An estimate is as good as the calibration and the clock. It is no replacement for a certified instrument.
    """

    def __init__(
        self, *, fps: Optional[float] = None, pixels_per_meter: Optional[float] = None,
        lines: Optional[Tuple[Iterable[Point], Iterable[Point]]] = None, distance: Optional[float] = None, unit: str = "km/h",
        window: float = 0.5, classes: Optional[Classes] = None, anchor: str = "center", forget_after: int = 300,
    ) -> None:
        """``fps`` is the number of frames per second that reach :meth:`update`. Leave it out to pass a ``timestamp`` each time.

        ``unit`` is ``km/h``, ``mph`` or ``m/s``. A longer ``window`` gives a steadier value that follows later.
        ``classes``, ``anchor`` and ``forget_after`` are those of :class:`ObjectCounter`.
        """
        super().__init__(classes, anchor)
        self.unit = choice(unit, "unit", _UNITS)
        if (pixels_per_meter is None) == (lines is None) or (lines is None) != (distance is None):
            raise _invalid_config("SpeedEstimator needs pixels_per_meter=, or lines= together with distance=")
        self._scale = 1 / number(pixels_per_meter, "pixels_per_meter", above=0) if pixels_per_meter is not None else None
        self._lines = tuple(points(line, f"line {i}", least=2, most=2) for i, line in enumerate(lines, 1)) if lines is not None else ()
        if lines is not None and len(self._lines) != 2:
            raise _invalid_config(f"lines must hold two lines, got {len(self._lines)}")
        self._distance = number(distance, "distance", above=0) if distance is not None else 0.0
        self._clock, self._window = Clock(fps), number(window, "window", above=0)
        self._tracks = Tracks(_Motion, forget_after)
        self._shown: Dict[int, Point] = {}

    @property
    def speeds(self) -> Dict[int, float]:
        """The last speed of every track that is remembered, by track id."""
        return {key: self._in_unit(motion.speed) for key, motion in self._tracks.items() if motion.speed is not None}

    def _in_unit(self, speed: float) -> float:
        return speed * _UNITS[self.unit]

    def reset(self) -> None:
        """Forgets every object, and starts the clock again."""
        self._clock.reset()
        self._tracks.reset()
        self._shown = {}

    def update(self, result: Source, *, timestamp: Optional[float] = None) -> Dict[int, float]:
        """Takes the tracked objects of the next frame, and returns the speed of those whose speed is known, by track id.

        With a scale that is after ``window`` seconds, and with lines once an object has met both. ``timestamp`` is the time
        of the frame in seconds, for a camera whose frames do not come at a steady rate.
        """
        boxes, now = self._select(result, tracked=True), self._clock.tick(timestamp)
        if now is None:
            raise no_time("SpeedEstimator")
        self._tracks.next_frame()
        self._shown, speeds = {}, {}
        for box in boxes:
            assert box.track_id is not None
            motion, point = self._tracks.get(box.track_id), self._where(box)
            if self._scale is not None:
                self._follow(motion, now, point, self._scale)
            else:
                self._time_lines(motion, now, point)
            self._shown[box.track_id] = point
            if motion.speed is not None:
                speeds[box.track_id] = self._in_unit(motion.speed)
        return speeds

    def _follow(self, motion: _Motion, now: float, point: Point, scale: float) -> None:
        path = motion.path
        path.append((now, point))
        # Half of a tiny window, so that it never takes no time at all for enough.
        enough = self._window - min(SPARE, self._window / 2)
        # Keep one place from before the window, so that the distance covers all of it.
        while len(path) > 2 and now - path[1][0] >= enough:
            path.popleft()
        start, origin = path[0]
        if now - start >= enough:
            motion.speed = math.dist(origin, point) * scale / (now - start)

    def _time_lines(self, motion: _Motion, now: float, point: Point) -> None:
        if motion.path:
            before, last = motion.path[0]
            met = [(along, i) for i, line in enumerate(self._lines) if (along := crossing(last, point, *line)) is not None]
            for along, i in sorted(met):
                motion.met[i] = before + along * (now - before)
                if len(motion.met) == 2:
                    took = abs(motion.met[0] - motion.met[1])
                    motion.speed = self._distance / took if took > 0 else motion.speed
                    motion.met.clear()  # The way back is a new measurement.
        motion.path.clear()
        motion.path.append((now, point))

    def draw(self, image: Any, *, bgr: bool = False) -> Any:
        """A copy of ``image`` with the speed of each object in the last update, and the lines. Needs Pillow."""
        canvas, speeds = Canvas(image, bgr), self.speeds
        for i, line in enumerate(self._lines):
            canvas.outline(line, i)
            canvas.text(middle(line), f"line {i + 1}", i)
        for key, point in self._shown.items():
            if key in speeds:
                canvas.text(point, f"#{key} {speeds[key]:.0f} {self.unit}", key)
        return canvas.image


__all__ = ("SpeedEstimator",)
