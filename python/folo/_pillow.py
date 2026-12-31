"""Borrowed pixels of Pillow images through the Arrow C data interface (Pillow 13+), using only ``ctypes``.

Pillow has had the interface since 11.2, but its versions before 13 crash the process on an image that maps a caller's
buffer or file (``Image.fromarray`` of RGBA pixels), ignore the padding of ``PILLOW_ALIGNMENT``, and 11.2.1 never frees
an exported image. Their images are copied.
"""

from __future__ import annotations

import ctypes
import sys
from typing import Any, NamedTuple, Optional

_FIRST_SAFE_MAJOR = 13


class _ArrowSchema(ctypes.Structure):
    """``struct ArrowSchema`` of the Arrow C data interface."""


class _ArrowArray(ctypes.Structure):
    """``struct ArrowArray`` of the Arrow C data interface."""


_i64, _vp, _cp = ctypes.c_int64, ctypes.c_void_p, ctypes.c_char_p
_ArrowSchema._fields_ = [
    ("format", _cp), ("name", _cp), ("metadata", _cp), ("flags", _i64), ("n_children", _i64),
    ("children", ctypes.POINTER(ctypes.POINTER(_ArrowSchema))), ("dictionary", _vp), ("release", _vp), ("private_data", _vp),
]
_ArrowArray._fields_ = [
    ("length", _i64), ("null_count", _i64), ("offset", _i64), ("n_buffers", _i64), ("n_children", _i64),
    ("buffers", ctypes.POINTER(_vp)), ("children", ctypes.POINTER(ctypes.POINTER(_ArrowArray))),
    ("dictionary", _vp), ("release", _vp), ("private_data", _vp),
]


class BorrowedPixels(NamedTuple):
    """Address of an image's packed 4-byte pixels. They stay valid while ``owner`` is referenced."""

    ptr: int
    owner: Any


# A prototype of its own: ``ctypes.pythonapi`` is shared with every other library in the process, which may set other
# argument types on the same function while this one is called.
try: _capsule_pointer: Any = ctypes.PYFUNCTYPE(_vp, ctypes.py_object, _cp)(("PyCapsule_GetPointer", ctypes.pythonapi))
except AttributeError: _capsule_pointer = None  # An interpreter without the CPython API: images are copied.


def _export_is_safe() -> bool:
    version = getattr(sys.modules.get("PIL"), "__version__", None)
    major = version.partition(".")[0] if isinstance(version, str) else ""
    return major.isdecimal() and int(major) >= _FIRST_SAFE_MAJOR


def borrow_pixels(image: Any, width: int, height: int) -> Optional[BorrowedPixels]:
    """Borrows a loaded ``RGB`` or ``RGBA`` image's own storage, or returns ``None`` when it cannot be borrowed.

    Pillow stores both modes as four bytes per pixel (the fourth byte of ``RGB`` is padding). It refuses the export
    when the rows are not one packed block: images over its 16 MiB block size, flipped, strided or aligned rows.
    """
    if _capsule_pointer is None or not _export_is_safe() or (export := getattr(image, "__arrow_c_array__", None)) is None:
        return None
    try:
        schema_capsule, array_capsule = export()
        schema = _ArrowSchema.from_address(_capsule_pointer(schema_capsule, b"arrow_schema"))
        array = _ArrowArray.from_address(_capsule_pointer(array_capsule, b"arrow_array"))
        if schema.format != b"+w:4" or schema.n_children != 1 or schema.children[0].contents.format != b"C":
            return None
        if (array.length, array.offset, array.null_count, array.n_children) != (width * height, 0, 0, 1):
            return None
        pixels = array.children[0].contents
        if (pixels.length, pixels.offset, pixels.null_count, pixels.n_buffers) != (width * height * 4, 0, 0, 2) or not pixels.buffers[1]:
            return None
        if schema.dictionary or schema.children[0].contents.dictionary or array.dictionary or pixels.dictionary:
            return None  # The buffer would hold indices, not pixels.
        return BorrowedPixels(pixels.buffers[1], (schema_capsule, array_capsule))
    except Exception:  # A refusal: the caller serializes the image.
        return None


def to_rgb(image: Any) -> Any:
    """A Pillow image of any mode in RGB.

    Pillow cuts 16-bit gray off at 255, which leaves nothing but white. Here it is scaled, as in FOLO's own decoder.
    """
    mode = str(image.mode)
    # Older versions open such a PNG with 32 bits.
    if mode.startswith("I;16") or mode == "I" and getattr(image, "format", None) == "PNG":
        # (v + 128) // 257 in whole numbers. The half keeps the rounding of the factor away from the next one.
        image = image.convert("I").point(lambda v: v * (1 / 257) + 128.5 / 257).convert("L")
    return image.convert("RGB")
