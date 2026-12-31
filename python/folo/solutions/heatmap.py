"""Adds up where objects were over many frames, and paints that over an image."""

from __future__ import annotations

import math
from itertools import accumulate
from typing import Any, Dict, List, Optional, Tuple

from ..errors import _invalid_config
from ..results import Results
from ..types import PredictionResult
from ._common import Classes, Solution, Source, choice, count, number

# Colours from cold to hot, evenly spaced. Between them the colour changes steadily.
_COLORS: Dict[str, Tuple[str, ...]] = {
    "turbo": ("#30123b", "#4669db", "#26bce1", "#3ff58c", "#afdf2c", "#fbb938", "#ef5a11", "#b31c03", "#7a0403"),
    "inferno": ("#000004", "#320a5e", "#781c6d", "#bc3754", "#ed6925", "#fbb61a", "#fcffa4"),
    "jet": ("#00007f", "#0000ff", "#007fff", "#00ffff", "#7fff7f", "#ffff00", "#ff7f00", "#ff0000", "#7f0000"),
}


class Heatmap(Solution):
    """Shows where objects are most of the time.

    >>> from folo import DetectionBox
    >>> heat = Heatmap(size=(64, 32), cell=16)
    >>> heat.update([DetectionBox(0, 0, 20, 10, 0.9, 0, "person"), DetectionBox(16, 0, 32, 16, 0.8, 0, "person")])
    >>> heat.grid
    [[1.0, 2.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]]

    Every update adds 1 to each part of the image that a box covers, so the result is the number of objects times frames.
    With ``radius`` it adds a spot at the ``anchor`` of the box instead: ``anchor="bottom"`` shows where people stand.
    Results of ``predict`` and ``track`` both work. Memory and time per box do not depend on how long the stream runs.
    """

    def __init__(
        self, *, classes: Optional[Classes] = None, size: Optional[Tuple[int, int]] = None, cell: int = 8,
        radius: Optional[float] = None, anchor: str = "center", decay: float = 1.0, colormap: str = "turbo",
    ) -> None:
        """``size`` is the ``(width, height)`` of the frames. A result knows it, and a list of boxes does not.

        ``cell`` is the side of the squares in pixels that are counted together. ``decay`` multiplies what is there before
        every frame: with 0.99 the map forgets a visit after some hundred frames, and with 1.0 it never does. ``colormap``
        is ``turbo``, ``inferno`` or ``jet``. ``classes`` are the ids or names that count.
        """
        super().__init__(classes, anchor)
        self._cell, self._decay = count(cell, "cell"), number(decay, "decay", above=0, most=1)
        self._radius = number(radius, "radius", above=0) if radius is not None else None
        if radius is None and anchor != "center":
            raise _invalid_config("anchor only applies with radius=: without it every box counts as a whole")
        self._colors = _COLORS[choice(colormap, "colormap", _COLORS)]
        self._given: Optional[Tuple[int, int]] = None
        if size is not None:
            try:
                width, height = size
            except (TypeError, ValueError):
                raise _invalid_config(f"size must be (width, height), got {size!r}") from None
            self._given = count(width, "the width in size"), count(height, "the height in size")
        self.reset()

    def reset(self) -> None:
        """Empties the map."""
        self._size, self._weight = self._given, 1.0
        self._corners: List[List[float]] = []
        if self._size is not None:
            self._start(self._size)

    def _start(self, size: Tuple[int, int]) -> None:
        self._size, (self._columns, self._rows) = size, (-(-side // self._cell) for side in size)
        # A box adds 1 at two of its corners and takes it away at the others. Adding up along both axes then fills it, so a
        # box costs four additions however large it is.
        self._corners = [[0.0] * (self._columns + 1) for _ in range(self._rows + 1)]

    @property
    def size(self) -> Optional[Tuple[int, int]]:
        """The ``(width, height)`` of the frames, or None before the first one."""
        return self._size

    @property
    def grid(self) -> List[List[float]]:
        """The counts as rows of cells, from the top left. Empty before the first frame."""
        rows, above = [], [0.0] * (self._columns + 1) if self._corners else []
        for row in self._corners[:-1]:
            above = [a + b for a, b in zip(above, accumulate(row))]
            # What was taken away again leaves a rounding error when old visits fade.
            rows.append([v / self._weight if v > 1e-9 * self._weight else 0.0 for v in above[:-1]])
        return rows

    def update(self, result: Source) -> None:
        """Adds the objects of the next frame."""
        boxes = self._select(result, tracked=False)
        size: Optional[Tuple[int, int]] = None
        if isinstance(result, Results):
            size = result.orig_shape[1], result.orig_shape[0]
        elif isinstance(result, PredictionResult):
            size = result.width, result.height
        if self._size is None:
            if size is None:
                raise _invalid_config("a list of boxes does not say how large the frames are: pass size=(width, height) to Heatmap")
            self._start(size)
        elif size is not None and size != self._size:
            raise _invalid_config(f"this frame is {size[0]}x{size[1]}, but the map is for {self._size[0]}x{self._size[1]}")
        # New visits weigh more instead of old ones less, so that a frame does not touch the whole map.
        self._weight /= self._decay
        if self._weight > 1e100:
            self._corners = [[v / self._weight for v in row] for row in self._corners]
            self._weight = 1.0
        for box in boxes:
            corners = box.xyxy
            if self._radius is not None:
                x, y = self._where(box)
                corners = x - self._radius, y - self._radius, x + self._radius, y + self._radius
            self._add(*corners)

    def _add(self, x1: float, y1: float, x2: float, y2: float) -> None:
        left, right = max(0, math.floor(x1 / self._cell)), min(self._columns, math.ceil(x2 / self._cell))
        top, bottom = max(0, math.floor(y1 / self._cell)), min(self._rows, math.ceil(y2 / self._cell))
        if left < right and top < bottom:
            for row, sign in ((self._corners[top], self._weight), (self._corners[bottom], -self._weight)):
                row[left] += sign
                row[right] -= sign

    def draw(self, image: Any, *, opacity: float = 0.6, bgr: bool = False) -> Any:
        """A copy of ``image`` under the map, as a ``PIL.Image``. The busiest place is the hottest colour. Needs Pillow.

        Places where nothing was stay as they are, and the hottest one is covered by ``opacity``.
        """
        from .._draw import _pillow, open_rgb

        opacity = number(opacity, "opacity", least=0, most=1)
        Image, _, _, _ = _pillow()
        under, grid = open_rgb(image, bgr=bgr), self.grid
        if self._size is not None and under.size != self._size:
            raise _invalid_config(f"this image is {under.width}x{under.height}, but the map is for {self._size[0]}x{self._size[1]}")
        peak = max((max(row) for row in grid), default=0.0)
        if not peak:
            return under
        heat = Image.new("L", (self._columns, self._rows))
        heat.putdata([round(v / peak * 255) for row in grid for v in row])
        # The last cells may stick out of the image.
        width, height = (n * self._cell for n in heat.size)
        heat = heat.resize((width, height), Image.BICUBIC).crop((0, 0, *under.size))
        colors = Image.merge("RGB", [heat.point(self._ramp(channel)) for channel in range(3)])
        # Cold places fade out, so that the image stays visible around the warm ones.
        under.paste(colors, (0, 0), heat.point([round(255 * opacity * min(1.0, v / 64)) for v in range(256)]))
        return under

    def _ramp(self, channel: int) -> List[int]:
        """One colour channel for each of the 256 levels of heat."""
        stops = [int(color[1 + 2 * channel : 3 + 2 * channel], 16) for color in self._colors]
        levels = []
        for level in range(256):
            place = level / 255 * (len(stops) - 1)
            i = min(int(place), len(stops) - 2)
            levels.append(round(stops[i] + (place - i) * (stops[i + 1] - stops[i])))
        return levels


__all__ = ("Heatmap",)
