"""Zero-dependency duck-typed image source normalization (paths, raw buffers, NumPy, PIL)."""

from __future__ import annotations

import ctypes
import os
import sys
from dataclasses import dataclass
from pathlib import PurePath
from typing import Any, NamedTuple, Optional, Tuple, Union

from ._ffi import CFoloImageView, _MAX_U32, _decode_fspath, _is_strict_int
from ._pillow import borrow_pixels, to_rgb
from .errors import FoloError, FoloStatus, _status_error
from .types import ImageInput

# Added to the bytes per pixel, it says that blue comes first (``FOLO_PIXEL_BGR24`` and ``FOLO_PIXEL_BGRA32``).
_BLUE_FIRST = 0x100


@dataclass(frozen=True)
class FileImageSource:
    """Normalized on-disk image path."""
    path: str


def _pack_rows(src: Union[bytes, bytearray, memoryview], height: int, row_bytes: int, stride: int) -> bytearray:
    if stride == row_bytes: return bytearray(src[: height * row_bytes])
    out = bytearray(height * row_bytes)
    for y in range(height): out[y * row_bytes : (y + 1) * row_bytes] = src[y * stride : y * stride + row_bytes]
    return out


class MemoryImageSource(NamedTuple):
    """Normalized in-memory HWC ``uint8`` image buffer with pointer and keepalive. ``bgr``: blue comes first, not red."""

    ptr: int; data_len: int; width: int; height: int; channels: int; stride_bytes: int; keepalive: Any; bgr: bool = False

    def to_c_view(self) -> CFoloImageView:
        """The native library's view of the same memory. It reads every channel order in place."""
        return CFoloImageView(
            self.ptr, self.data_len, self.width, self.height, self.channels | (_BLUE_FIRST if self.bgr else 0), self.stride_bytes,
        )

    def to_tight_rgb_bytes(self) -> Tuple[bytes, int, int]:
        """Copies the image into tightly packed RGB ``bytes``, without its alpha and padding."""
        width, height, count = self.width, self.height, self.channels
        raw: Any = ctypes.string_at(self.ptr, self.data_len)
        if self.stride_bytes not in (0, width * count): raw = _pack_rows(raw, height, width * count, self.stride_bytes)
        elif len(raw) > height * width * count: raw = raw[: height * width * count]
        if count == 3 and not self.bgr: return bytes(raw), width, height
        out = bytearray(height * width * 3)
        for to, at in enumerate((2, 1, 0) if self.bgr else (0, 1, 2)): out[to::3] = raw[at::count]
        return bytes(out), width, height


NormalizedSource = Union[FileImageSource, MemoryImageSource]


def _invalid_image(msg: str) -> FoloError: return _status_error(FoloStatus.INVALID_IMAGE, msg)


def _validate_dims(width: Any, height: Any, channels: Any, stride_bytes: Any) -> Tuple[int, int, int, int]:
    if not (type(width) is type(height) is type(channels) is type(stride_bytes) is int):
        for label, val in (("width", width), ("height", height), ("channels", channels), ("stride_bytes", stride_bytes)):
            if not _is_strict_int(val): raise _invalid_image(f"image {label} must be an int, got {type(val).__name__}")
    if width <= 0 or height <= 0: raise _invalid_image(f"image dimensions must be positive, got {width}x{height}")
    if width > _MAX_U32 or height > _MAX_U32: raise _invalid_image(f"image dimensions exceed uint32 max: {width}x{height}")
    if channels not in (3, 4): raise _invalid_image(f"image channels must be 3 (RGB) or 4 (RGBA), got {channels}")
    if stride_bytes < 0: raise _invalid_image(f"stride_bytes must be >= 0, got {stride_bytes}")
    if stride_bytes and stride_bytes < (row_bytes := width * channels):
        raise _invalid_image(f"stride_bytes ({stride_bytes}) is smaller than width * channels ({row_bytes})")
    return width, height, channels, stride_bytes


def _check_buffer_len(actual_len: int, width: int, height: int, channels: int, stride_bytes: int, *, bgr: bool = False) -> Tuple[int, int]:
    row_bytes = width * channels; stride = stride_bytes or row_bytes; required = (height - 1) * stride + row_bytes
    if stride_bytes == 0 and actual_len != height * row_bytes:
        raise _invalid_image(f"tight image buffer length mismatch: expected {height * row_bytes} bytes, got {actual_len}")
    if actual_len < required:
        raise _invalid_image(f"image buffer length ({actual_len}) is smaller than required ({required} bytes)" if bgr else f"strided image buffer too short: expected >= {required} bytes, got {actual_len}")
    return row_bytes, stride


def _loaded(module: str, attr: str) -> Any:
    """An optional extra's ``attr`` when the caller already imported the module. The SDK never imports one itself."""
    return getattr(sys.modules.get(module), attr, None)


def _pack_view(view: memoryview, width: int, height: int, channels: int, stride_bytes: int) -> Tuple[bytes, int]:
    """The bytes that a stepped ``view`` shows, and their row stride, which is another one without the skipped bytes."""
    raw = view.tobytes()
    if stride_bytes > 0 and view.ndim >= 2 and view.shape is not None and view.shape[0] == height and len(raw) % height == 0:
        row_bytes, packed = width * channels, len(raw) // height
        if packed >= row_bytes:
            stride_bytes = 0 if packed == row_bytes else packed
    return raw, stride_bytes


def _buffer_to_memory_source(
    buf: Union[bytes, bytearray, memoryview], width: int, height: int, channels: int, stride_bytes: int, bgr: bool, borrow: bool = True,
) -> MemoryImageSource:
    width, height, channels, stride_bytes = _validate_dims(width, height, channels, stride_bytes)
    if not isinstance(buf, (bytes, bytearray, memoryview)):
        raise _invalid_image(f"raw image buffer must be bytes, bytearray, or memoryview, got {type(buf).__name__}")

    if isinstance(buf, memoryview) and not buf.c_contiguous:
        buf, stride_bytes = _pack_view(buf, width, height, channels, stride_bytes)

    if isinstance(buf, memoryview): buf = buf.cast("B")
    row_bytes, _ = _check_buffer_len(len(buf), width, height, channels, stride_bytes, bgr=bgr)
    if not borrow: buf = bytes(buf)
    actual_len = len(buf)
    if height == 1: actual_len, stride_bytes = row_bytes, 0  # One row may declare any stride, also one too large for C.
    if isinstance(buf, memoryview) and buf.readonly:
        # ctypes cannot take the address of a read-only view; NumPy can.
        if (frombuffer := _loaded("numpy", "frombuffer")) is not None:
            view = frombuffer(buf, dtype="u1")
            return MemoryImageSource(view.__array_interface__["data"][0], actual_len, width, height, channels, stride_bytes, view, bgr)
        buf = buf.tobytes()
    if isinstance(buf, bytes):
        ptr = ctypes.cast(buf, ctypes.c_void_p).value
        assert ptr is not None
        keepalive: Any = buf
    else:
        arr = (ctypes.c_uint8 * actual_len).from_buffer(buf)
        ptr, keepalive = ctypes.addressof(arr), (buf, arr)
    return MemoryImageSource(ptr, actual_len, width, height, channels, stride_bytes, keepalive, bgr)


def _serializes_itself(source: Any) -> bool:
    """Whether an array type has a ``tobytes()`` of its own, as masked arrays do to fill what is masked."""
    ndarray = _loaded("numpy", "ndarray")
    return isinstance(ndarray, type) and isinstance(source, ndarray) and type(source).tobytes is not ndarray.tobytes


def _base_holds(source: Any, start: int, end: int) -> bool:
    """Whether ``source`` is a view of a NumPy array that holds the bytes from ``start`` up to ``end``.

    Another type can have any ``base``, also one that does not stay alive, and a C extension can give a NumPy array one
    that it is not a view of.
    """
    ndarray = _loaded("numpy", "ndarray")
    if type(source) is not ndarray or type(owner := source.base) is not ndarray or owner.size == 0: return False
    low = high = owner.__array_interface__["data"][0]
    for size, step in zip(owner.shape, owner.strides):
        if step < 0: low += (size - 1) * step
        else: high += (size - 1) * step
    return low <= start and end <= high + owner.itemsize


def _color_view(source: Any, ptr: int, width: int, height: int, strides: Tuple[int, int, int]) -> Optional[Tuple[int, int, bool]]:
    """What a view of three colors shows of pixels that the library reads in place: their address, their bytes per pixel
    and whether the view turns the colors around. ``img[..., ::-1]`` does, and ``rgba[..., :3]`` skips the alpha.
    """
    row, step, color = strides
    if not (_is_strict_int(step) and _is_strict_int(color)) or step not in (3, 4) or color not in (1, -1) or row < width * step: return None
    start = ptr if color == 1 else ptr - 2
    if start <= 0: return None
    # The view does not show the fourth byte of its last pixel, so it may lie outside of the memory.
    if step == 4 and not _base_holds(source, start, start + (height - 1) * row + width * 4): return None
    return start, step, color == -1


def _normalize_array_interface(source: Any, *, bgr: bool, borrow: bool = True) -> MemoryImageSource:
    """NumPy-like array adapter, without a copy when the ``uint8`` pixels are packed or have a row stride.

    The result can have another order of the colors than ``bgr`` says, or an alpha channel that ``source`` leaves out.
    """
    iface = source.__array_interface__
    shape, typestr = iface.get("shape"), str(iface.get("typestr", ""))
    if not isinstance(shape, tuple) or len(shape) != 3: raise _invalid_image(f"array image must have 3 dimensions (H, W, C), got shape {shape!r}")
    if typestr not in ("|u1", "<u1", ">u1", "u1"): raise _invalid_image(f"array image dtype must be uint8 (typestr '|u1'), got {typestr!r}")
    height, width, channels = shape
    width, height, channels, _ = _validate_dims(width, height, channels, 0)
    strides, data_info, offset, row_bytes = iface.get("strides"), iface.get("data"), iface.get("offset", 0), width * channels
    valid_ptr: Optional[int] = (
        data_info[0] + offset
        if isinstance(data_info, tuple) and data_info and _is_strict_int(data_info[0]) and data_info[0] > 0 and _is_strict_int(offset) and offset >= 0 else None
    )
    row_stride: Optional[int] = None
    if valid_ptr is not None and not _serializes_itself(source):
        if strides is None: row_stride = row_bytes
        elif isinstance(strides, tuple) and len(strides) == 3 and _is_strict_int(strides[0]):
            if strides[2] == 1 and strides[1] == channels and strides[0] >= row_bytes: row_stride = strides[0]
            elif channels == 3 and (view := _color_view(source, valid_ptr, width, height, strides)) is not None:
                valid_ptr, channels, turned = view
                row_stride, row_bytes, bgr = strides[0], width * channels, bgr != turned

    if valid_ptr is not None and row_stride is not None:
        size, stride = (height - 1) * row_stride + row_bytes, 0 if row_stride == row_bytes else row_stride
        if borrow: return MemoryImageSource(valid_ptr, size, width, height, channels, stride, (source, iface), bgr)
        return _buffer_to_memory_source(ctypes.string_at(valid_ptr, size), width, height, channels, stride, bgr)
    if hasattr(source, "tobytes"): return _buffer_to_memory_source(source.tobytes(), width, height, channels, 0, bgr=bgr)
    raise _invalid_image("non-contiguous array does not support tobytes()")


def _is_pil_image(source: Any) -> bool:
    mode, size = getattr(source, "mode", None), getattr(source, "size", None)
    return (
        isinstance(mode, str) and isinstance(size, tuple) and len(size) == 2
        and callable(getattr(source, "convert", None)) and callable(getattr(source, "tobytes", None))
    )


def _has_pillow_pixels(source: Any) -> bool:
    """Whether ``source`` is a Pillow image whose ``tobytes()`` is Pillow's own, so its storage is what that returns."""
    image_type = _loaded("PIL.Image", "Image")
    return isinstance(image_type, type) and isinstance(source, image_type) and getattr(source.tobytes, "__func__", None) is image_type.tobytes


def _normalize_pillow(source: Any, *, bgr: bool, borrow: bool) -> MemoryImageSource:
    """Borrows a Pillow image's pixels when allowed and its storage is one packed block, else serializes them."""
    # First of all: loading can change the mode and size (a TIFF with an orientation), and it reports decode errors.
    if _has_pillow_pixels(source): source.load()
    mode = str(source.mode)
    img, channels = source if mode in ("RGB", "RGBA") else to_rgb(source), 4 if mode == "RGBA" else 3
    if not _has_pillow_pixels(img): return _buffer_to_memory_source(img.tobytes(), *img.size, channels, 0, bgr=bgr)
    width, height, _, _ = _validate_dims(*img.size, channels, 0)
    if borrow and (pixels := borrow_pixels(img, width, height)) is not None:
        return MemoryImageSource(pixels.ptr, width * height * 4, width, height, 4, 0, (img, pixels.owner), bgr)
    return _buffer_to_memory_source(img.tobytes(), width, height, channels, 0, bgr=bgr)


def runs_no_user_code(source: Any) -> bool:
    """Whether :func:`normalize_source` of ``source`` calls only the SDK, NumPy and Pillow, by its type.

    Anything else, such as an object with its own ``tobytes()``, could change an image borrowed before it.
    """
    kind = type(source)
    if kind in (tuple, ImageInput) or isinstance(source, (str, PurePath)) or kind is _loaded("numpy", "ndarray"): return True
    return str(kind.__module__).partition(".")[0] == "PIL" and _has_pillow_pixels(source)


def normalize_source(source: Any, *, bgr: bool = False, borrow: bool = True) -> NormalizedSource:
    """Normalizes any supported Python image source into a :class:`FileImageSource` or :class:`MemoryImageSource`.

    The pixels are borrowed where their layout allows it, with ``bgr=True`` as well. ``borrow=False`` copies them, for a
    caller that runs more of the user's code before it uses the result: a capture loop reads every frame into one array,
    and ``PIL.ImageSequence`` decodes every frame of a file into one image's storage.
    """
    if type(source) is _loaded("numpy", "ndarray"): return _normalize_array_interface(source, bgr=bgr, borrow=borrow)
    if isinstance(source, (str, os.PathLike)):
        if bgr: raise _invalid_image("bgr=True only applies to in-memory image buffers, not file paths")
        return FileImageSource(path=_decode_fspath(source, name="source", status=FoloStatus.INVALID_IMAGE, prefix="image path"))
    if isinstance(source, ImageInput):
        if not isinstance(source.bgr, bool): raise _invalid_image(f"ImageInput.bgr must be a bool, got {type(source.bgr).__name__}")
        return _buffer_to_memory_source(source.data, source.width, source.height, source.channels, source.stride_bytes, bgr=(source.bgr or bgr), borrow=borrow)
    if isinstance(source, tuple) and 3 <= len(source) <= 5:
        return _buffer_to_memory_source(source[0], source[1], source[2], source[3] if len(source) >= 4 else 3, source[4] if len(source) == 5 else 0, bgr=bgr, borrow=borrow)
    # Check Pillow BEFORE __array_interface__ so non-RGB modes convert cleanly.
    if _is_pil_image(source): return _normalize_pillow(source, bgr=bgr, borrow=borrow)
    if hasattr(source, "__array_interface__"): return _normalize_array_interface(source, bgr=bgr, borrow=borrow)
    if isinstance(source, (bytes, bytearray, memoryview)):
        raise _invalid_image("raw byte buffers require explicit dimensions: pass folo.ImageInput(data, width, height, channels=3) or a tuple (data, width, height)")
    raise _invalid_image(
        f"unsupported image source type {type(source).__name__!r}; expected str/Path, "
        "numpy.ndarray (HWC uint8), PIL.Image.Image, folo.ImageInput, or (buffer, width, height)"
    )
