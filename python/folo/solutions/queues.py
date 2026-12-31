"""Watches queues: how many are waiting, for how long, and when that is too much."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional, Tuple

from ._common import SPARE, Canvas, Classes, Source, count, inside, middle, no_time, number
from .counting import Regions, Visit, Zones


@dataclass(frozen=True)
class QueueStatus:
    """One queue after an update."""

    name: str
    #: How many are waiting, and the most that were waiting at once.
    length: int
    peak: int
    #: Seconds that each track has waited so far, by track id, from the first in the queue to the last.
    waiting: Mapping[int, float]
    #: Whether the queue is longer than ``max_length``, or somebody has waited for longer than ``max_wait``.
    alert: bool
    #: Those who lost their place in this update, because they were gone for longer than ``patience``.
    finished: Tuple[Visit, ...]
    #: How many lost their place so far, and how long they had waited.
    visits: int
    mean_wait: float
    longest_wait: float


class QueueManager(Zones):
    """Measures one or more queues of tracked objects, such as people at a till or cars at a gate.

    >>> from folo import DetectionBox
    >>> tills = QueueManager({"till 1": [(0, 0), (100, 0), (100, 100), (0, 100)]}, fps=10, min_wait=1, max_length=1)
    >>> for frame in range(31):
    ...     people = [DetectionBox(40, 40, 60, 60, 0.9, 0, "person", track_id=7)]
    ...     if frame >= 10:
    ...         people.append(DetectionBox(20, 40, 30, 60, 0.9, 0, "person", track_id=8))
    ...     status = tills.update(people)["till 1"]
    >>> status.length, status.waiting, status.alert
    (2, {7: 3.0, 8: 2.0}, True)

    :class:`RegionCounter` says who is in a zone in this frame. This class says who is in the queue: with ``min_wait``, people
    who only walk through are left out, and somebody whom the model misses for a moment keeps the place and the time. Somebody
    who is seen outside is not waiting, but gets the place and the time back when they return within ``patience`` seconds.

    When the tracker loses somebody and finds them again under another id, their time starts again.
    """

    def __init__(
        self, queues: Regions, *, fps: Optional[float] = None, min_wait: float = 0.0, max_length: Optional[int] = None,
        max_wait: Optional[float] = None, classes: Optional[Classes] = None, anchor: str = "center", patience: float = 1.0,
    ) -> None:
        """``queues`` maps names to the polygons where people wait. ``fps``, ``classes``, ``anchor`` and ``patience`` are those
        of :class:`RegionCounter`.

        Only those who were in the polygon for ``min_wait`` seconds are in the queue. That time is part of their wait. With
        more than ``max_length`` in the queue, or a wait of more than ``max_wait`` seconds, the status has ``alert`` set.
        """
        super().__init__(queues, fps, classes, anchor, patience, number(min_wait, "min_wait", least=0))
        self._max_length = count(max_length, "max_length", least=0) if max_length is not None else None
        self._max_wait = number(max_wait, "max_wait", least=0) if max_wait is not None else None
        self._last: Dict[str, QueueStatus] = {}

    def reset(self) -> None:
        """Forgets everybody, and starts the clock again."""
        super().reset()
        self._last = {}

    def update(self, result: Source, *, timestamp: Optional[float] = None) -> Dict[str, QueueStatus]:
        """Takes the tracked objects of the next frame, and returns the state of every queue by name.

        ``timestamp`` is the time of the frame in seconds, for a camera whose frames do not come at a steady rate.
        """
        boxes, now = self._select(result, tracked=True), self._clock.tick(timestamp)
        if now is None:
            raise no_time("QueueManager")
        self._last = {}
        for queue in self._regions:
            here = [box for box in boxes if inside(self._where(box), queue.corners)]
            ids = {box.track_id for box in here}
            finished = queue.leave(now, self._patience, ids)
            for box in here:
                queue.stay(box, now)
            waiting = queue.stays({box.track_id for box in boxes if box.track_id is not None} - ids)
            queue.peak = max(queue.peak, len(waiting))
            too_long = self._max_length is not None and len(waiting) > self._max_length
            too_slow = self._max_wait is not None and any(wait > self._max_wait + SPARE for wait in waiting.values())
            self._last[queue.name] = QueueStatus(
                queue.name, len(waiting), queue.peak, waiting, too_long or too_slow, tuple(finished), queue.visits, queue.mean,
                queue.longest,
            )
        return dict(self._last)

    def draw(self, image: Any, *, bgr: bool = False) -> Any:
        """A copy of ``image`` with every queue, its length and its longest wait, as a ``PIL.Image``. Needs Pillow.

        A queue with an alert is red.
        """
        from .._draw import _PALETTE

        canvas = Canvas(image, bgr)
        for i, queue in enumerate(self._regions):
            status = self._last.get(queue.name)
            color = 0 if status is not None and status.alert else 1 + i % (len(_PALETTE) - 1)  # Only an alert is red.
            canvas.outline(queue.corners, color)
            waiting = status.waiting if status is not None else {}
            canvas.text(middle(queue.corners), f"{queue.name}: {len(waiting)} waiting, {max(waiting.values(), default=0.0):.0f} s", color)
        return canvas.image


__all__ = ("QueueManager", "QueueStatus")
