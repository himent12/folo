"""Draws boxes with Pillow, which is only imported when something is drawn."""

from __future__ import annotations

import os
from typing import Any, Iterable, Optional, Tuple

from ._images import MemoryImageSource, _is_pil_image, normalize_source
from ._pillow import to_rgb
from .errors import FoloMissingToolError
from .types import DetectionBox

# Told apart at a glance next to each other, and dark or light enough for the text colour picked below.
_PALETTE = (
    "#ff3838", "#2c99a8", "#ff701f", "#6473ff", "#cfd231", "#cb38ff", "#48f90a", "#ff95c8", "#00c2ff", "#92cc17",
    "#520085", "#3ddb86", "#ffb21d", "#344593", "#ff37c7", "#1a9334", "#8438ff", "#00d4bb", "#ff9d97", "#0018ec",
)


def _pillow() -> Tuple[Any, Any, Any, Any]:
    try:
        from PIL import Image, ImageDraw, ImageFont, ImageOps
    except ImportError as exc:
        raise FoloMissingToolError("drawing needs Pillow: pip install pillow") from exc
    return Image, ImageDraw, ImageFont, ImageOps


def open_rgb(source: Any, *, bgr: bool = False) -> Any:
    """Any image that ``predict`` takes as a new RGB ``PIL.Image``, upright like the one the detector saw."""
    Image, _, _, ImageOps = _pillow()
    if isinstance(source, (str, os.PathLike)):
        with Image.open(source) as file:
            # FOLO turns JPEGs upright by their EXIF orientation, and no other format.
            return to_rgb(ImageOps.exif_transpose(file) if file.format in ("JPEG", "MPO") else file)
    if _is_pil_image(source) and not bgr:
        return to_rgb(source) if source.mode != "RGB" else source.copy()
    pixels = normalize_source(source, bgr=bgr)
    assert isinstance(pixels, MemoryImageSource)
    data, width, height = pixels.to_tight_rgb_bytes()
    return Image.frombytes("RGB", (width, height), data)


def _color(index: int) -> Tuple[str, str]:
    """A box colour and the text colour that reads on it."""
    fill = _PALETTE[index % len(_PALETTE)]
    r, g, b = (int(fill[i : i + 2], 16) for i in (1, 3, 5))
    return fill, "black" if 0.299 * r + 0.587 * g + 0.114 * b > 140 else "white"


def _label(box: DetectionBox, conf: bool) -> str:
    parts = [f"#{box.track_id}"] if box.track_id is not None else []
    parts.append(box.class_name or str(box.class_id))
    if conf:
        parts.append(f"{box.conf:.2f}")
    return " ".join(parts)


def _font(ImageFont: Any, size: int) -> Any:
    try:
        return ImageFont.load_default(size)
    except TypeError:  # Before Pillow 10.1 the built-in font has one size.
        return ImageFont.load_default()


def draw_boxes(
    image: Any, boxes: Iterable[DetectionBox], *, line_width: Optional[int] = None, labels: bool = True, conf: bool = True,
) -> Any:
    """Draws on ``image`` and returns it. Tracked boxes are coloured by track, others by class."""
    _, ImageDraw, ImageFont, _ = _pillow()
    draw, (width, height) = ImageDraw.Draw(image), image.size
    line = line_width if line_width is not None else max(2, round((width + height) / 2 * 0.003))
    font = _font(ImageFont, max(12, line * 6))
    # The best boxes come first, so draw them last, on top of the others.
    for box in reversed(list(boxes)):
        fill, ink = _color(box.class_id if box.track_id is None else box.track_id)
        x1, y1, x2, y2 = box.xyxy
        draw.rectangle((min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)), outline=fill, width=line)
        if not labels:
            continue
        text = _label(box, conf)
        try:
            left, top, right, bottom = draw.textbbox((0, 0), text, font=font)
        except UnicodeEncodeError:  # The old built-in font knows only Latin-1.
            text = text.encode("ascii", "replace").decode("ascii")
            left, top, right, bottom = draw.textbbox((0, 0), text, font=font)
        w, h = right - left + 2 * line, bottom - top + 2 * line
        # Above the box, or inside it at the top edge of the image, and never past the right edge.
        x, y = max(0.0, min(x1, width - w)), y1 - h if y1 >= h else y1
        draw.rectangle((x, y, x + w, y + h), fill=fill)
        draw.text((x + line - left, y + line - top), text, fill=ink, font=font)
    return image
