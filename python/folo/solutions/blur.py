"""Makes detected objects unrecognizable, such as faces and number plates."""

from __future__ import annotations

import math
import warnings
from typing import Any, Dict, List, Optional, Tuple

from ..errors import _invalid_config
from ..results import Results
from ..types import DetectionBox, PredictionResult, TrackResult
from ._common import Classes, Solution, Source, choice, count, number

_MODES = ("blur", "pixelate", "fill")


class ObjectBlurrer(Solution):
    """Covers detected objects, for recordings that must not show faces, number plates or screens.

    >>> from pathlib import Path
    >>> from folo import Folo
    >>> Path("out").mkdir(exist_ok=True)                                    # doctest: +SKIP
    >>> blurrer = ObjectBlurrer(["face", "license_plate"], hold=5)          # doctest: +SKIP
    >>> with Folo("faces.folo") as model:                                   # doctest: +SKIP
    ...     for i, result in enumerate(model.track(frames, stream=True)):
    ...         blurrer.apply(result).save(f"out/{i:06}.jpg")

    It covers what the model finds, so a missed face stays visible. Use a low ``conf``, and ``hold`` for a tracked object
    that drops out for some frames. A tracker follows only objects that score well once. With the results of
    :meth:`folo.Folo.track` every other detection is covered too, but only in its own frame: ``hold`` needs a track. The
    results of a video file do not have those detections.

    ``fill`` leaves nothing of the pixels. ``blur`` and ``pixelate`` look better, but somebody who has other pictures of the
    same object may still match them.
    """

    def __init__(
        self, classes: Optional[Classes] = None, *, mode: str = "blur", strength: float = 0.5, padding: float = 0.1,
        hold: int = 0, color: Any = "black",
    ) -> None:
        """``classes`` are the ids or names to cover, by default all. A name that the model does not have is an error.

        ``mode`` is ``blur``, ``pixelate`` or ``fill`` with ``color``. ``strength`` goes from 0 to 1 and is relative to the
        object, so near and far ones are equally hard to recognize. ``padding`` makes boxes larger on every side, as a
        fraction of their size. For ``hold`` frames after a track was lost, its last place stays covered.
        """
        super().__init__(classes)
        self._mode, self._color = choice(mode, "mode", _MODES), color
        self._strength = number(strength, "strength", above=0, most=1)
        self._padding, self._hold = number(padding, "padding", least=0), count(hold, "hold", least=0)
        self._warned = False
        self.reset()

    def reset(self) -> None:
        """Forgets the places that ``hold`` keeps covered, for another video."""
        self._frame = 0
        self._held: Dict[int, Tuple[int, DetectionBox]] = {}

    def apply(self, result: Source, image: Any = None, *, bgr: bool = False) -> Any:
        """The image with every object covered, as a new ``PIL.Image``. The input stays as it is. Needs Pillow.

        A result of ``predict`` or ``track`` holds its image. Pass ``image`` for one without, such as a frame of a video file.
        ``bgr=True`` says that this array is in OpenCV's channel order.
        """
        from .._draw import open_rgb

        boxes = self._select(result, tracked=self._hold > 0)
        size: Optional[Tuple[int, int]] = None
        if isinstance(result, Results):
            size = result.orig_shape[1], result.orig_shape[0]
            if image is None:
                image, bgr = result._image(), result._bgr
        elif isinstance(result, PredictionResult):
            size = result.width, result.height
        if image is None:
            raise _invalid_config("these boxes come without their image: pass it as the second argument")
        original = open_rgb(image, bgr=bgr)
        if size is not None and original.size != size:
            raise _invalid_config(
                f"the image is {original.width}x{original.height}, but the boxes are for {size[0]}x{size[1]}: they would cover "
                "the wrong places"
            )
        others = self._not_followed(result)  # After the checks, so that a call that fails does not use up the one warning.
        held = self._remembered(boxes)
        areas = {area for box in (*boxes, *(box for _, box in held.values()), *others) if (area := self._area(box, original.size))}
        # A tracked object is among the detections too, with a slightly different box. So each area is made from the original,
        # and the largest comes last: every pixel is covered once, by the strongest cover.
        covered = original.copy()
        for area in sorted(areas, key=lambda area: (max(area[2] - area[0], area[3] - area[1]), area)):
            covered.paste(self._cover(original.crop(area)), area)
        self._frame, self._held = self._frame + 1, held  # Last, so that a call that fails uses up no frame of `hold`.
        return covered

    def _not_followed(self, result: Source) -> List[DetectionBox]:
        """The detections of a tracked result. Those that never scored enough for the tracker are not among its boxes."""
        if isinstance(result, Results):
            if result.tracks is None:
                return []
            if (least := result._offered) is not None:
                return self._select([box for box in result.prediction.boxes if box.conf >= least], tracked=False)
        if isinstance(result, (Results, TrackResult)) and not self._warned:
            warnings.warn(
                "these results only have the objects that the tracker follows, so other detections stay visible: use predict(), "
                "or give the frames to track() and not the file", RuntimeWarning, stacklevel=3,
            )
            self._warned = True  # Only now: a program can turn warnings into errors.
        return []

    def _remembered(self, boxes: List[DetectionBox]) -> Dict[int, Tuple[int, DetectionBox]]:
        """The last box of each track, and its frame: those of this frame, and of tracks that were lost a moment ago."""
        if not self._hold:
            return {}
        frame = self._frame + 1
        held = {**self._held, **{box.track_id: (frame, box) for box in boxes if box.track_id is not None}}
        return {key: entry for key, entry in held.items() if frame - entry[0] <= self._hold}

    def _area(self, box: DetectionBox, size: Tuple[int, int]) -> Optional[Tuple[int, int, int, int]]:
        """The whole pixels that a box and its padding touch, or None outside the image."""
        across, down = self._padding * abs(box.x2 - box.x1), self._padding * abs(box.y2 - box.y1)
        left, right = max(0, math.floor(min(box.x1, box.x2) - across)), min(size[0], math.ceil(max(box.x1, box.x2) + across))
        top, bottom = max(0, math.floor(min(box.y1, box.y2) - down)), min(size[1], math.ceil(max(box.y1, box.y2) + down))
        return (left, top, right, bottom) if left < right and top < bottom else None

    def _cover(self, part: Any) -> Any:
        from PIL import ImageFilter

        from .._draw import _pillow

        Image, _, _, _ = _pillow()
        if self._mode == "fill":
            return Image.new("RGB", part.size, self._color)
        longest = max(part.size)
        if self._mode == "blur":
            return part.filter(ImageFilter.GaussianBlur(max(1.0, longest * self._strength / 3)))
        # From 16 blocks along the longer side down to 2. Blocks of one pixel would change nothing.
        block = longest / max(2, round(16 * (1 - self._strength)))
        few = tuple(max(1, min(round(side / block), side // 2)) for side in part.size)
        return part.resize(few, Image.BOX).resize(part.size, Image.NEAREST)


__all__ = ("ObjectBlurrer",)
