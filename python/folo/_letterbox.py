"""FOLO's image resize and letterbox in NumPy, pixel for pixel, for exported models that run outside the native library.

The rules are those of ``crates/folo-data`` (``resize``, ``letterbox``): a box filter first when an image shrinks by two or
more, then bilinear sampling with 11-bit weights, centred on a gray canvas.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any, NamedTuple, Tuple

import numpy as np

from . import _canvas
from ._canvas import STRIDE

PAD_VALUE = 114
_BITS = 11
_ONE = 1 << _BITS


class Letterbox(NamedTuple):
    """How an image of ``orig`` size was fitted into a canvas of ``out`` size. All sizes are ``(width, height)``."""

    orig: Tuple[int, int]
    resized: Tuple[int, int]
    out: Tuple[int, int]
    pad: Tuple[int, int]

    @classmethod
    def fit(cls, width: int, height: int, target: Tuple[int, int], *, rect: bool = False) -> Letterbox:
        """The geometry for ``target``. ``rect`` trims the padding to the next multiple of 32."""
        (w, h), out = _canvas.fit(width, height, target, rect=rect)
        return cls((width, height), (w, h), out, ((out[0] - w) // 2, (out[1] - h) // 2))

    @classmethod
    def into(cls, width: int, height: int, canvas: Tuple[int, int]) -> Letterbox:
        """The geometry for a graph that only takes ``canvas``.

        A picture that a square of the longer side would trim to this canvas gets the size it has there. Fitted into the canvas
        itself it could lose a pixel: 1920x1153 is 640x384.33 in a square of 640, rounded to 640x384, but 639x384 in 640x384.
        """
        trimmed = cls.fit(width, height, (max(canvas), max(canvas)), rect=True)
        return trimmed if trimmed.out == canvas else cls.fit(width, height, canvas)

    @property
    def ratio(self) -> Any:
        """Canvas pixels per image pixel, for ``x1 y1 x2 y2``."""
        x, y = (np.float32(r) / np.float32(o) for r, o in zip(self.resized, self.orig))
        return np.array((x, y, x, y), np.float32)

    @property
    def offset(self) -> Any:
        """The padding before the image, for ``x1 y1 x2 y2``."""
        return np.array(self.pad * 2, np.float32)

    def forward(self, boxes: Any) -> Any:
        """Boxes from image pixels to canvas pixels."""
        return boxes * self.ratio + self.offset

    def inverse(self, boxes: Any) -> Any:
        """Boxes from canvas pixels to image pixels, cut at the edges of the image."""
        return np.clip((boxes - self.offset) / self.ratio, 0, np.array(self.orig * 2, np.float32))

    def clip(self, boxes: Any) -> Any:
        """Boxes in canvas pixels, cut at the edges of the image in it."""
        end = self.offset + np.array(self.orig * 2, np.float32) * self.ratio
        return np.clip(boxes, self.offset, end)

    def apply(self, image: Any) -> Any:
        """The canvas with the resized ``image`` in it, both ``(height, width, 3)`` arrays of bytes."""
        (w, h), (left, top), (width, height) = self.resized, self.pad, self.out
        small = resize(image, w, h)
        if (w, h) == (width, height):
            return small
        canvas = np.full((height, width, 3), PAD_VALUE, np.uint8)
        canvas[top : top + h, left : left + w] = small
        return canvas


@lru_cache(maxsize=32)
def _taps(dst: int, src: int, extent: float) -> Tuple[Any, Any, Any]:
    """The two source positions of every output position, and the weight of the second."""
    at = np.clip((np.arange(dst) + 0.5) * (extent / dst) - 0.5, 0.0, src - 1)
    first = np.floor(at)
    weight = np.minimum(np.floor((at - first) * _ONE + 0.5), _ONE).astype(np.uint32)
    low = first.astype(np.intp)
    return low, np.minimum(low + 1, src - 1), weight


def _shrink(image: Any, fx: int, fy: int) -> Any:
    """The rounded mean of every ``fx`` by ``fy`` block. Blocks at the right and bottom edge may be partial."""
    height, width = image.shape[:2]
    # Wide enough for the sum of a whole block. Images over 8 million pixels per output pixel need the longer type.
    kind = np.uint32 if fx * fy <= 0xFFFF_FFFF // 2 // 255 else np.uint64
    if height % fy == 0 and width % fx == 0:
        total = np.zeros((height // fy, width // fx, 3), kind)
        for y in range(fy):
            for x in range(fx):
                total += image[y::fy, x::fx]
        return ((total + fx * fy // 2) // (fx * fy)).astype(np.uint8)
    rows, columns = np.arange(0, height, fy), np.arange(0, width, fx)
    total = np.add.reduceat(np.add.reduceat(image, rows, axis=0, dtype=kind), columns, axis=1, dtype=kind)
    count = (np.minimum(fy, height - rows)[:, None] * np.minimum(fx, width - columns)[None, :]).astype(kind)[..., None]
    return ((total + count // 2) // count).astype(np.uint8)


def resize(image: Any, width: int, height: int) -> Any:
    """``image`` at another size."""
    src_h, src_w = image.shape[:2]
    if (src_w, src_h) == (width, height):
        return image
    fx, fy = max(src_w // width, 1), max(src_h // height, 1)
    if fx > 1 or fy > 1:
        image = _shrink(image, fx, fy)
        if (src_w, src_h) == (fx * width, fy * height):
            return image
    x0, x1, wx = _taps(width, image.shape[1], src_w / fx)
    y0, y1, wy = _taps(height, image.shape[0], src_h / fy)
    wx, wy = wx[None, :, None], wy[:, None, None]
    lines = image.take(x0, axis=1) * (_ONE - wx) + image.take(x1, axis=1) * wx
    mixed = lines.take(y0, axis=0) * (_ONE - wy) + lines.take(y1, axis=0) * wy
    return ((mixed + (1 << (2 * _BITS - 1))) >> (2 * _BITS)).astype(np.uint8)


__all__ = ("Letterbox", "resize", "PAD_VALUE", "STRIDE")
