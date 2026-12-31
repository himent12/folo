"""Counts repetitions of an exercise from the angle of a joint."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .._ffi import _is_strict_int
from ..errors import _invalid_config
from ..results import Results
from ._common import Canvas, Classes, Point, Solution, Tracks, number


@dataclass(frozen=True)
class RepStatus:
    """One person after an update."""

    #: Repetitions that are complete.
    count: int
    #: ``up``, ``down``, or None until the angle was at least ``up_angle`` or at most ``down_angle`` for the first time.
    stage: Optional[str]
    #: Degrees from 0 to 180, or None when a keypoint of the joint is not visible.
    angle: Optional[float]
    #: Whether this frame completed a repetition.
    completed: bool


class _Person:
    """The stage of one track, and how often it changed."""

    __slots__ = ("changes", "stage")

    def __init__(self) -> None:
        self.stage: Optional[str] = None
        self.changes = 0

    @property
    def count(self) -> int:
        return self.changes // 2  # There and back.


class RepCounter(Solution):
    """Counts repetitions, such as squats or push-ups, for each tracked person. Needs a pose model.

    >>> from folo import Folo
    >>> squats = RepCounter((11, 13, 15), up_angle=160, down_angle=100)     # doctest: +SKIP
    >>> with Folo("people-pose.folo") as model:                             # doctest: +SKIP
    ...     for result in model.track(frames, stream=True):
    ...         for person, status in squats.update(result).items():
    ...             print(person, status.count, status.stage)

    The three keypoints are a joint: the angle at the second one, between the first and the third. A straight leg has 180
    degrees. In COCO's order (5, 7, 9) is the left elbow, (6, 8, 10) the right one, (11, 13, 15) the left knee and
    (12, 14, 16) the right one.

    A repetition is the way from one stage to the other and back, so it counts when somebody is back in the stage in which they
    began. Between the two angles the stage stays as it was, so that a shaky angle does not count twice. Choose angles that
    a proper repetition passes for sure.

    The angle is that in the image. It is right when the camera sees the joint from the side.
    """

    def __init__(
        self, keypoints: Sequence[int], *, up_angle: float = 145.0, down_angle: float = 90.0, min_conf: float = 0.5,
        classes: Optional[Classes] = None, forget_after: int = 300,
    ) -> None:
        """``keypoints`` are the numbers of three keypoints from 0, in the order of the model's dataset.

        The stage is ``up`` from ``up_angle`` degrees on and ``down`` up to ``down_angle``. A frame in which one of the
        keypoints has a probability under ``min_conf`` is left out. ``classes`` are the ids or names that count. After
        ``forget_after`` frames without a person, their count starts again at 0.
        """
        super().__init__(classes)
        joint = tuple(keypoints) if isinstance(keypoints, Sequence) else ()
        if len(joint) != 3 or not all(_is_strict_int(i) and i >= 0 for i in joint) or len(set(joint)) != 3:
            raise _invalid_config(f"keypoints must be three different keypoint numbers from 0, such as (5, 7, 9), got {keypoints!r}")
        self._joint = joint
        self._down = number(down_angle, "down_angle", above=0, most=180)
        self._up = number(up_angle, "up_angle", above=self._down, most=180)
        self._min_conf = number(min_conf, "min_conf", least=0, most=1)
        self._people = Tracks(_Person, forget_after)
        self.reset()

    @property
    def counts(self) -> Dict[int, int]:
        """The repetitions of everybody who is remembered, by track id."""
        return {key: person.count for key, person in self._people.items()}

    def reset(self) -> None:
        """Sets the counts to 0 and forgets everybody."""
        self._people.reset()
        self._shown: List[Tuple[int, RepStatus, Tuple[Point, ...]]] = []
        #: The repetitions of everybody so far, also of those who are forgotten.
        self.total = 0

    def update(self, result: Results) -> Dict[int, RepStatus]:
        """Takes the result of ``model.track`` for the next frame, and returns the state of everybody in it by track id."""
        if not isinstance(result, Results) or result.keypoints is None:
            raise _invalid_config("RepCounter needs keypoints: pass the results of model.track() with a pose model one by one")
        rows = {box.track_id: row for box, row in zip(result.boxes, result.keypoints.data)}
        found = [(box.track_id, self._corners(rows[box.track_id])) for box in self._select(result, tracked=True)]
        self._people.next_frame()
        self._shown, people = [], {}
        for key, corners in found:
            assert key is not None  # `_select` made sure.
            person = self._people.get(key)
            before = person.count
            angle = _angle(*corners) if corners else None
            stage = None if angle is None else "up" if angle >= self._up else "down" if angle <= self._down else None
            if stage is not None and stage != person.stage:
                person.changes += person.stage is not None
                person.stage = stage
            people[key] = status = RepStatus(person.count, person.stage, angle, person.count > before)
            self.total += status.completed
            if angle is not None:
                self._shown.append((key, status, corners))
        return people

    def _corners(self, row: Sequence[Sequence[float]]) -> Tuple[Point, ...]:
        """The three points of the joint, or none when one of them cannot be seen."""
        if not row:  # A track whose detection is not known.
            return ()
        if (last := max(self._joint)) >= len(row):
            raise _invalid_config(f"the model has the keypoints 0 to {len(row) - 1}, so there is no keypoint {last}")
        found = [row[i] for i in self._joint]
        seen = all(math.isfinite(x) and math.isfinite(y) and all(p >= self._min_conf for p in conf) for x, y, *conf in found)
        return tuple((x, y) for x, y, *_ in found) if seen else ()

    def draw(self, image: Any, *, bgr: bool = False) -> Any:
        """A copy of ``image`` with the joint, count, stage and angle of everybody whose joint was visible in the last update.

        Gives a ``PIL.Image``. Needs Pillow.
        """
        canvas = Canvas(image, bgr)
        for key, _, (start, corner, end) in self._shown:
            canvas.outline((start, corner), key)
            canvas.outline((corner, end), key)
        for key, status, (_, corner, _) in self._shown:
            canvas.text(corner, f"#{key}: {status.count}, {status.stage or 'between'} {status.angle:.0f}°", key)
        return canvas.image


def _angle(start: Point, corner: Point, end: Point) -> Optional[float]:
    """The angle at ``corner`` in degrees, or None when one of the others is at the same place."""
    a, b = (start[0] - corner[0], start[1] - corner[1]), (end[0] - corner[0], end[1] - corner[1])
    if a == (0, 0) or b == (0, 0):
        return None
    return math.degrees(math.atan2(abs(a[0] * b[1] - a[1] * b[0]), a[0] * b[0] + a[1] * b[1]))


__all__ = ("RepCounter", "RepStatus")
