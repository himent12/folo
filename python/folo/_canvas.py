"""The canvas that an image is fitted into. Without NumPy, so that an export can be planned without it."""

from __future__ import annotations

import math
from typing import Any, Optional, Tuple

from ._ffi import _is_strict_int
from .errors import _invalid_config

STRIDE = 32
MAX_SIDE = 8192
Size = Tuple[int, int]


def _round(value: float) -> int:
    """Rounds halves up, as Rust does for positive numbers. Python's ``round`` goes to the even one."""
    return math.floor(value + 0.5)


def fit(width: int, height: int, target: Size, *, rect: bool) -> Tuple[Size, Size]:
    """The size of an image fitted into ``target``, and of its canvas, which ``rect`` cuts to the next multiple of 32.

    All sizes are ``(width, height)``.
    """
    scale = min(target[0] / width, target[1] / height)
    w = min(max(_round(width * scale), 1), target[0])
    h = min(max(_round(height * scale), 1), target[1])
    return (w, h), (-(-w // STRIDE) * STRIDE, -(-h // STRIDE) * STRIDE) if rect else target


def graph_size(imgsz: int, frame: Optional[Size]) -> Size:
    """``(width, height)`` of a graph: a square, or the canvas of a picture as large as ``frame``."""
    return (imgsz, imgsz) if frame is None else fit(*frame, (imgsz, imgsz), rect=True)[1]


def check_side(imgsz: Any) -> int:
    """``imgsz``, or an error if it is not one side of a canvas."""
    if not _is_strict_int(imgsz) or not STRIDE <= imgsz <= MAX_SIDE or imgsz % STRIDE:
        two = "; for a graph that is not square, export with frame=(width, height) of your camera's pictures" if isinstance(imgsz, (tuple, list)) else ""
        raise _invalid_config(f"imgsz must be a multiple of 32 in 32..=8192, got {imgsz!r}{two}")
    return int(imgsz)


def check_frame(frame: Any) -> Optional[Size]:
    """``frame``, or an error if it is not the size of a picture."""
    if frame is None:
        return None
    if not isinstance(frame, (tuple, list)) or len(frame) != 2 or not all(_is_strict_int(v) and 1 <= v <= MAX_SIDE for v in frame):
        raise _invalid_config(f"frame must be (width, height) of your camera's pictures, each in 1..=8192, got {frame!r}")
    return frame[0], frame[1]


__all__ = ("STRIDE", "MAX_SIDE", "fit", "graph_size", "check_side", "check_frame")
