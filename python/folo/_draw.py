"""Draws boxes, masks, skeletons and class names with Pillow, which is only imported when something is drawn."""

from __future__ import annotations

import colorsys
import math
import os
from typing import Any, Callable, Iterable, Optional, Sequence, Tuple

from ._images import MemoryImageSource, _is_pil_image, normalize_source
from ._pillow import to_rgb
from .errors import FoloMissingToolError
from .maps import ClassMap, DepthMap
from .types import ClassScore, ClassShare, DetectionBox, InstanceMask

# Told apart at a glance next to each other, and dark or light enough for the text colour picked below.
_PALETTE = (
    "#ff3838", "#2c99a8", "#ff701f", "#6473ff", "#cfd231", "#cb38ff", "#48f90a", "#ff95c8", "#00c2ff", "#92cc17",
    "#520085", "#3ddb86", "#ffb21d", "#344593", "#ff37c7", "#1a9334", "#8438ff", "#00d4bb", "#ff9d97", "#0018ec",
)


# The limbs between COCO's 17 keypoints of a person, and between the 13 of the figures in FOLO's synthetic datasets. A model
# does not say which of its keypoints belong together, so this goes by their number.
_LIMBS = {
    17: (
        (15, 13), (13, 11), (16, 14), (14, 12), (11, 12), (5, 11), (6, 12), (5, 6), (5, 7), (6, 8), (7, 9), (8, 10), (1, 2),
        (0, 1), (0, 2), (1, 3), (2, 4), (3, 5), (4, 6),
    ),
    13: ((0, 1), (0, 2), (1, 2), (1, 3), (2, 4), (3, 5), (4, 6), (1, 7), (2, 8), (7, 8), (7, 9), (8, 10), (9, 11), (10, 12)),
}
_MASK_ALPHA = 115  # Of 255.
# Every 15th of the 256 colours of Google's Turbo, by Anton Mikhailov, from far to near.
_TURBO = (
    "#30123b", "#3f3e9c", "#4666dd", "#458cfd", "#2fb2f4", "#1ad4d0", "#22ebaa", "#52fa7a", "#8bff4b", "#b7f735", "#dbe236",
    "#f5c53a", "#fea130", "#f9751d", "#e84b0c", "#ce2d04", "#a91601", "#7a0403",
)
_DRAWN_CONF = 0.5  # Keypoints that are less likely to be there are left out.


def _pillow(purpose: str = "drawing") -> Tuple[Any, Any, Any, Any]:
    try:
        from PIL import Image, ImageDraw, ImageFont, ImageOps
    except ImportError as exc:
        raise FoloMissingToolError(f"{purpose} needs Pillow: pip install pillow") from exc
    return Image, ImageDraw, ImageFont, ImageOps


def open_rgb(source: Any, *, bgr: bool = False, purpose: str = "drawing") -> Any:
    """Any image that ``predict`` takes as a new RGB ``PIL.Image``, upright like the one the detector saw."""
    Image, _, _, ImageOps = _pillow(purpose)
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


def _rgb(color: str) -> Tuple[int, int, int]:
    return int(color[1:3], 16), int(color[3:5], 16), int(color[5:7], 16)


def _with_text(fill: str) -> Tuple[str, str]:
    """A colour and the text colour that reads on it."""
    r, g, b = _rgb(fill)
    return fill, "black" if 0.299 * r + 0.587 * g + 0.114 * b > 140 else "white"


def _color(index: int) -> Tuple[str, str]:
    """A box colour and the text colour that reads on it."""
    return _with_text(_PALETTE[index % len(_PALETTE)])


def _map_color(class_id: int) -> str:
    """The colour of a class in a map: that of its boxes, but no two of the 256 classes that a map can hold share one."""
    if class_id < len(_PALETTE):
        return _PALETTE[class_id]
    step = class_id - len(_PALETTE)  # Steps of the golden ratio keep the hues of following classes apart.
    rgb = colorsys.hsv_to_rgb(step * 0.618034 % 1.0, *((0.8, 0.95), (0.9, 0.6), (0.45, 1.0))[step % 3])
    return "#" + "".join(f"{round(v * 255):02x}" for v in rgb)


def _box_color(box: DetectionBox) -> Tuple[str, str]:
    """Tracked boxes are coloured by track, others by class."""
    return _color(box.class_id if box.track_id is None else box.track_id)


def _line_width(image: Any, line_width: Optional[int]) -> int:
    return line_width if line_width is not None else max(2, round(sum(image.size) / 2 * 0.003))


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


def _write(
    draw: Any, font: Any, text: str, colors: Tuple[str, str], line: int, place: Callable[[float, float], Tuple[float, float]],
) -> float:
    """Writes ``text`` on a filled box, whose corner ``place`` picks by its size. Returns where the box ends below."""
    try:
        left, top, right, bottom = draw.textbbox((0, 0), text, font=font)
    except UnicodeEncodeError:  # The old built-in font knows only Latin-1.
        text = text.encode("ascii", "replace").decode("ascii")
        left, top, right, bottom = draw.textbbox((0, 0), text, font=font)
    w, h = right - left + 2 * line, bottom - top + 2 * line
    x, y = place(w, h)
    draw.rectangle((x, y, x + w, y + h), fill=colors[0])
    draw.text((x + line - left, y + line - top), text, fill=colors[1], font=font)
    return y + h


def draw_boxes(
    image: Any, boxes: Iterable[DetectionBox], *, line_width: Optional[int] = None, labels: bool = True, conf: bool = True,
    corners: Optional[Sequence[Optional[Sequence[Tuple[float, float]]]]] = None,
) -> Any:
    """Draws on ``image`` and returns it. A box with ``corners`` is drawn through those."""
    _, ImageDraw, ImageFont, _ = _pillow()
    draw, width, line = ImageDraw.Draw(image), image.width, _line_width(image, line_width)
    font, boxes = _font(ImageFont, max(12, line * 6)), list(boxes)
    # The best boxes come first, so draw them last, on top of the others.
    for box, rotated in reversed(list(zip(boxes, corners or [None] * len(boxes)))):
        colors = _box_color(box)
        x1, y1, x2, y2 = box.xyxy
        if rotated is None:
            draw.rectangle((min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)), outline=colors[0], width=line)
        else:
            # One side twice, so that the line also turns smoothly where it began.
            draw.line([*rotated, *rotated[:2]], fill=colors[0], width=line, joint="curve")
            highest, x1 = min((y, x) for x, y in rotated)
            y1 = max(0.0, highest)
        if labels:
            # Above the box, or inside it at the top edge of the image, and never past the right edge.
            _write(draw, font, _label(box, conf), colors, line, lambda w, h: (max(0.0, min(x1, width - w)), y1 - h if y1 >= h else y1))
    return image


def _list(image: Any, entries: Iterable[Tuple[str, Tuple[str, str]]], line_width: Optional[int]) -> Any:
    """Writes texts in their colours below each other, from the upper left corner on, as far as the image goes."""
    _, ImageDraw, ImageFont, _ = _pillow()
    draw, line, below = ImageDraw.Draw(image), _line_width(image, line_width), 0.0
    font = _font(ImageFont, max(12, line * 6))
    for text, colors in entries:
        if below >= image.height:
            break
        below = _write(draw, font, text, colors, line, lambda w, h: (0.0, below)) + 1
    return image


def draw_classes(image: Any, classes: Sequence[ClassScore], *, line_width: Optional[int] = None, conf: bool = True) -> Any:
    """Lists the classes of an image in its upper left corner, the best first. Draws on ``image``."""
    return _list(image, ((f"{one.class_name} {one.conf:.2f}" if conf else one.class_name, _color(one.class_id)) for one in classes), line_width)


def percent(share: ClassShare) -> str:
    """How much of an image a class covers. What is there is never called 0%."""
    text = f"{share.fraction:.0%}"
    return text if text != "0%" else "<1%"


def draw_class_map(
    image: Any, class_map: ClassMap, shares: Sequence[ClassShare], *, line_width: Optional[int] = None, labels: bool = True, conf: bool = True,
) -> Any:
    """Tints every pixel in the colour of its class, and lists the classes in the upper left corner. Draws on ``image``."""
    Image, _, _, _ = _pillow()
    colors = Image.frombytes("P", (class_map.width, class_map.height), class_map._buffer())
    colors.putpalette([v for class_id in range(256) for v in _rgb(_map_color(class_id))])
    image.paste(Image.blend(image, colors.convert("RGB"), 0.5))
    if labels:
        _list(image, ((f"{one.class_name} {percent(one)}" if conf else one.class_name, _with_text(_map_color(one.class_id))) for one in shares), line_width)
    return image


def draw_depth(
    image: Any, depth: DepthMap, *, line_width: Optional[int] = None, labels: bool = True, depth_range: Optional[Tuple[float, float]] = None,
) -> Any:
    """Paints the depths over ``image``: near pixels red and far ones blue, with a key in the upper left corner.

    ``depth_range`` are the depths of the two ends of the colours, by default those of the map.
    """
    Image, _, _, _ = _pillow()
    near, far = (depth.min, depth.max) if depth_range is None else depth_range
    # What is nearer or farther gets the colour of the end. A map with one depth everywhere is all near.
    scale = -255.0 / (far - near) if far > near else 0.0
    if not (near <= far and math.isfinite(far - near) and math.isfinite(scale)):
        raise ValueError(f"depth_range is the nearest and the farthest depth, got {(near, far)!r}")
    offset = 255.5 - near * scale
    level = Image.frombytes("F", (depth.width, depth.height), depth._buffer()).point(lambda v: v * scale + offset).convert("L")
    anchors = [_rgb(color) for color in _TURBO]
    table = [round(a + (b - a) * i / 15) for low, high in zip(anchors, anchors[1:]) for i in range(15) for a, b in zip(low, high)]
    level.putpalette([*table, *anchors[-1]])
    image.paste(level.convert("RGB"))
    if labels:
        _list(image, ((f"{near:.3g}", _with_text(_TURBO[-1])), (f"{far:.3g}", _with_text(_TURBO[0]))), line_width)
    return image


def draw_masks(image: Any, boxes: Sequence[DetectionBox], masks: Sequence[InstanceMask]) -> Any:
    """Tints the pixels of each mask in the colour of its box, with a full line around them. Draws on ``image``."""
    Image, _, _, _ = _pillow()
    from PIL import ImageChops, ImageFilter

    for box, mask in reversed(list(zip(boxes, masks))):
        if not mask.area:
            continue
        size = mask.width, mask.height
        # With a margin, so that the mask also ends where its window does.
        cover = Image.new("L", (size[0] + 2, size[1] + 2))
        cover.paste(Image.frombytes("1", size, mask.bits), (1, 1))
        inside = cover.filter(ImageFilter.MinFilter(3))
        alpha = ImageChops.subtract(cover, inside.point(lambda v: 255 - _MASK_ALPHA if v else 0))
        image.paste(_box_color(box)[0], (mask.x, mask.y, mask.x + size[0], mask.y + size[1]), alpha.crop((1, 1, size[0] + 1, size[1] + 1)))
    return image


def draw_keypoints(image: Any, objects: Sequence[Sequence[Sequence[float]]], *, line_width: Optional[int] = None) -> Any:
    """Draws the limbs whose two ends are there, then the points, each in a colour of its own. Draws on ``image``."""
    _, ImageDraw, _, _ = _pillow()
    draw, line = ImageDraw.Draw(image), _line_width(image, line_width)
    for rows in reversed(objects):
        points = [(row[0], row[1]) if len(row) < 3 or row[2] >= _DRAWN_CONF else None for row in rows]
        for i, (a, b) in enumerate(_LIMBS.get(len(points), ())):
            if (start := points[a]) is not None and (end := points[b]) is not None:
                draw.line((start, end), fill=_color(i)[0], width=line)
        for i, point in enumerate(points):
            if point is not None:
                x, y, r = *point, line + 1
                draw.ellipse((x - r, y - r, x + r, y + r), fill=_color(i)[0])
    return image
