"""Borrowed pixels of Pillow images through the Arrow C data interface (Pillow 11.2+), using only ``ctypes``."""

from __future__ import annotations

import ctypes
from typing import Any, NamedTuple, Optional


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


def _capsule_pointer(capsule: Any, name: bytes) -> int:
    get = ctypes.pythonapi.PyCapsule_GetPointer
    get.argtypes, get.restype = [ctypes.py_object, _cp], _vp
    return get(capsule, name)


def borrow_pixels(image: Any, width: int, height: int) -> Optional[BorrowedPixels]:
    """Borrows a loaded ``RGB`` or ``RGBA`` image's own storage, or returns ``None`` when it cannot be borrowed.

    Pillow stores both modes as four bytes per pixel (the fourth byte of ``RGB`` is padding). It refuses the export
    when the rows are not one packed block: images over its 16 MiB block size, flipped or strided buffers.
    """
    if (export := getattr(image, "__arrow_c_array__", None)) is None:
        return None
    try:
        schema_capsule, array_capsule = export()
        schema = _ArrowSchema.from_address(_capsule_pointer(schema_capsule, b"arrow_schema"))
        array = _ArrowArray.from_address(_capsule_pointer(array_capsule, b"arrow_array"))
        if schema.format != b"+w:4" or schema.n_children != 1 or schema.children[0].contents.format != b"C":
            return None
        if (array.length, array.offset, array.n_children) != (width * height, 0, 1):
            return None
        pixels = array.children[0].contents
        if (pixels.length, pixels.offset, pixels.n_buffers) != (width * height * 4, 0, 2) or not pixels.buffers[1]:
            return None
        return BorrowedPixels(pixels.buffers[1], (schema_capsule, array_capsule))
    except Exception:  # A refusal, or an interpreter without PyCapsule access: the caller serializes the image.
        return None
