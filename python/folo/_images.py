"""Zero-dependency duck-typed image source normalization (paths, raw buffers, NumPy, PIL)."""

from __future__ import annotations

import ctypes
import os
from dataclasses import dataclass
from typing import Any, Optional, Tuple, Union

from ._ffi import CFoloImageView, _MAX_U32, _is_strict_int
from .errors import FoloError, FoloStatus, _status_error
from .types import ImageInput


@dataclass(frozen=True)
class FileImageSource:
    """Normalized on-disk image path."""

    path: str


@dataclass(frozen=True)
class MemoryImageSource:
    """Normalized in-memory HWC ``uint8`` RGB/RGBA image buffer with pointer and keepalive."""

    ptr: int
    data_len: int
    width: int
    height: int
    channels: int
    stride_bytes: int
    keepalive: Any

    def to_c_view(self) -> CFoloImageView:
        return CFoloImageView(self.ptr, self.data_len, self.width, self.height, self.channels, self.stride_bytes)

    def to_tight_rgb_bytes(self) -> Tuple[bytes, int, int]:
        """Returns tightly packed RGB ``bytes`` (stripping alpha or padding if needed)."""
        row_rgb = self.width * 3
        tight_len = self.height * row_rgb
        raw = ctypes.string_at(self.ptr, self.data_len)
        if self.channels == 3 and (self.stride_bytes == 0 or self.stride_bytes == row_rgb):
            return (raw[:tight_len], self.width, self.height)

        stride = self.stride_bytes if self.stride_bytes > 0 else self.width * self.channels
        out = bytearray(self.width * self.height * 3)
        if self.channels == 3:
            for y in range(self.height):
                src_off = y * stride
                dst_off = y * row_rgb
                out[dst_off : dst_off + row_rgb] = raw[src_off : src_off + row_rgb]
        else:
            row_rgba = self.width * 4
            for y in range(self.height):
                row = memoryview(raw)[y * stride : y * stride + row_rgba]
                dst_off = y * row_rgb
                out[dst_off : dst_off + row_rgb : 3] = row[0::4]
                out[dst_off + 1 : dst_off + row_rgb : 3] = row[1::4]
                out[dst_off + 2 : dst_off + row_rgb : 3] = row[2::4]
        return (bytes(out), self.width, self.height)


NormalizedSource = Union[FileImageSource, MemoryImageSource]


def _invalid_image(msg: str) -> FoloError:
    return _status_error(FoloStatus.INVALID_IMAGE, msg)


def _validate_dims(width: Any, height: Any, channels: Any, stride_bytes: Any) -> Tuple[int, int, int, int]:
    for label, val in (("width", width), ("height", height), ("channels", channels), ("stride_bytes", stride_bytes)):
        if not _is_strict_int(val):
            raise _invalid_image(f"image {label} must be an int, got {type(val).__name__}")
    if width <= 0 or height <= 0:
        raise _invalid_image(f"image dimensions must be positive, got {width}x{height}")
    if width > _MAX_U32 or height > _MAX_U32:
        raise _invalid_image(f"image dimensions exceed uint32 max: {width}x{height}")
    if channels not in (3, 4):
        raise _invalid_image(f"image channels must be 3 (RGB) or 4 (RGBA), got {channels}")
    if stride_bytes < 0:
        raise _invalid_image(f"stride_bytes must be >= 0, got {stride_bytes}")
    row_bytes = width * channels
    if stride_bytes != 0 and stride_bytes < row_bytes:
        raise _invalid_image(f"stride_bytes ({stride_bytes}) is smaller than width * channels ({row_bytes})")
    return (width, height, channels, stride_bytes)


def _check_buffer_len(
    actual_len: int, width: int, height: int, channels: int, stride_bytes: int, *, bgr: bool = False
) -> Tuple[int, int]:
    row_bytes = width * channels
    stride = stride_bytes or row_bytes
    required = (height - 1) * stride + row_bytes
    if stride_bytes == 0 and actual_len != height * row_bytes:
        raise _invalid_image(f"tight image buffer length mismatch: expected {height * row_bytes} bytes, got {actual_len}")
    if actual_len < required:
        if not bgr:
            raise _invalid_image(f"strided image buffer too short: expected >= {required} bytes, got {actual_len}")
        raise _invalid_image(f"image buffer length ({actual_len}) is smaller than required ({required} bytes)")
    return row_bytes, stride


def _swap_bgr_bytes(
    raw: Union[bytes, bytearray, memoryview],
    width: int,
    height: int,
    channels: int,
    stride_bytes: int,
) -> bytearray:
    """Swaps channel 0 and channel 2 (BGR/BGRA -> RGB/RGBA) into a tightly packed buffer."""
    with memoryview(raw) as base, base.cast("B") as mv:
        row_bytes, stride = _check_buffer_len(len(mv), width, height, channels, stride_bytes, bgr=True)
        if stride == row_bytes:
            out = bytearray(mv[: height * row_bytes])
        else:
            out = bytearray(height * row_bytes)
            for y in range(height):
                start = y * row_bytes
                out[start : start + row_bytes] = mv[y * stride : y * stride + row_bytes]
    # Once packed, swap red and blue across the whole image. Green and alpha stay in place.
    out[::channels], out[2::channels] = out[2::channels], out[::channels]
    return out


def _buffer_to_memory_source(
    buf: Union[bytes, bytearray, memoryview],
    width: int,
    height: int,
    channels: int,
    stride_bytes: int,
    bgr: bool,
) -> MemoryImageSource:
    width, height, channels, stride_bytes = _validate_dims(width, height, channels, stride_bytes)
    if not isinstance(buf, (bytes, bytearray, memoryview)):
        raise _invalid_image(
            f"raw image buffer must be bytes, bytearray, or memoryview, got {type(buf).__name__}"
        )

    if isinstance(buf, memoryview) and not buf.c_contiguous:
        raw_bytes = buf.tobytes()
        # Packing a multi-dimensional view removes inter-row gaps while preserving any per-row
        # padding columns in the view's trailing dimensions, so derive the packed row stride from
        # the copied byte width when an explicit stride was supplied.
        if stride_bytes > 0 and buf.ndim >= 2 and buf.shape[0] == height and len(raw_bytes) % height == 0:
            row_bytes = width * channels
            packed_row_bytes = len(raw_bytes) // height
            if packed_row_bytes >= row_bytes:
                stride_bytes = 0 if packed_row_bytes == row_bytes else packed_row_bytes
        buf = raw_bytes

    if bgr:
        buf = _swap_bgr_bytes(buf, width, height, channels, stride_bytes)
        stride_bytes = 0
    else:
        if isinstance(buf, memoryview):
            buf = buf.cast("B")
        _check_buffer_len(len(buf), width, height, channels, stride_bytes)

    actual_len = len(buf)

    # A read-only slice may have a non-zero offset. Materialize it once, after length checks.
    if isinstance(buf, memoryview) and buf.readonly:
        buf = buf.tobytes()
    if isinstance(buf, bytes):
        ptr = ctypes.cast(buf, ctypes.c_void_p).value
        assert ptr is not None
        keepalive: Any = buf
    else:
        arr = (ctypes.c_uint8 * actual_len).from_buffer(buf)
        ptr = ctypes.addressof(arr)
        keepalive = (buf, arr)
    return MemoryImageSource(ptr, actual_len, width, height, channels, stride_bytes, keepalive)


def _normalize_array_interface(source: Any, *, bgr: bool) -> MemoryImageSource:
    """Zero-copy (when C-contiguous or row-strided RGB/RGBA uint8) NumPy-like array adapter."""
    iface = source.__array_interface__
    shape = iface.get("shape")
    typestr = str(iface.get("typestr", ""))
    if not isinstance(shape, tuple) or len(shape) != 3:
        raise _invalid_image(
            f"array image must have 3 dimensions (H, W, C), got shape {shape!r}"
        )
    if typestr not in ("|u1", "<u1", ">u1", "u1"):
        raise _invalid_image(
            f"array image dtype must be uint8 (typestr '|u1'), got {typestr!r}"
        )

    height, width, channels = shape
    width, height, channels, _ = _validate_dims(width, height, channels, 0)
    strides = iface.get("strides")
    data_info = iface.get("data")
    offset = iface.get("offset", 0)
    row_bytes = width * channels

    valid_ptr: Optional[int] = None
    if (
        isinstance(data_info, tuple)
        and data_info
        and _is_strict_int(data_info[0])
        and data_info[0] > 0
        and _is_strict_int(offset)
        and offset >= 0
    ):
        valid_ptr = data_info[0] + offset

    row_stride: Optional[int] = None
    if valid_ptr is not None:
        if strides is None:
            row_stride = row_bytes
        elif (
            isinstance(strides, tuple)
            and len(strides) == 3
            and strides[2] == 1
            and strides[1] == channels
            and _is_strict_int(strides[0])
            and strides[0] >= row_bytes
        ):
            row_stride = strides[0]

    # A packed BGRA array can use the same swap as raw buffers, avoiding an
    # advanced-indexing copy followed by another copy into C order. Skip masked
    # arrays so fill-value semantics match strided layouts.
    if (
        bgr
        and channels == 4
        and valid_ptr is not None
        and strides is None
        and offset == 0
        and not hasattr(source, "mask")
        and not hasattr(source, "_mask")
    ):
        try:
            pixels = memoryview(source)
        except (TypeError, ValueError, BufferError):
            pass  # Duck arrays may only implement __array_interface__.
        else:
            with pixels:
                if pixels.c_contiguous and pixels.itemsize == 1 and pixels.shape == shape:
                    return _buffer_to_memory_source(pixels, width, height, channels, 0, bgr=True)

    view = None
    if valid_ptr is not None and row_stride is not None:
        stride_arg = 0 if row_stride == row_bytes else row_stride
        data_len = (height - 1) * row_stride + row_bytes
        view = MemoryImageSource(
            valid_ptr, data_len, width, height, channels, stride_arg, keepalive=(source, iface)
        )
        if not bgr:
            return view

    # Non-contiguous or BGR array: materialize C-order bytes cleanly without importing numpy.
    if bgr:
        try:
            order = [2, 1, 0] if channels == 3 else [2, 1, 0, 3]
            swapped_arr = source[..., order]
            raw = swapped_arr.tobytes()
            return _buffer_to_memory_source(raw, width, height, channels, 0, bgr=False)
        except Exception:
            pass
    if hasattr(source, "tobytes"):
        raw = source.tobytes()
        return _buffer_to_memory_source(raw, width, height, channels, 0, bgr=bgr)
    if bgr and view is not None:
        raw = ctypes.string_at(view.ptr, view.data_len)
        return _buffer_to_memory_source(raw, width, height, channels, view.stride_bytes, bgr=True)
    raise _invalid_image("non-contiguous array does not support tobytes()")


def _is_pil_image(source: Any) -> bool:
    """Detects ``PIL.Image.Image`` (or compatible duck-typed image) without importing Pillow."""
    mode = getattr(source, "mode", None)
    size = getattr(source, "size", None)
    return (
        isinstance(mode, str)
        and isinstance(size, tuple)
        and len(size) == 2
        and callable(getattr(source, "convert", None))
        and callable(getattr(source, "tobytes", None))
    )


def _normalize_pil_image(source: Any, *, bgr: bool) -> MemoryImageSource:
    """Duck-typed PIL.Image.Image adapter requiring no Pillow import."""
    mode = str(source.mode)
    img = source if mode in ("RGB", "RGBA") else source.convert("RGB")
    width, height = img.size
    return _buffer_to_memory_source(img.tobytes(), width, height, 4 if mode == "RGBA" else 3, 0, bgr=bgr)


def normalize_source(source: Any, *, bgr: bool = False) -> NormalizedSource:
    """Normalizes any supported Python image source into a :class:`FileImageSource` or :class:`MemoryImageSource`.

    Supported inputs:
    - ``str | os.PathLike``: path to an image file on disk.
    - :class:`folo.ImageInput`: raw HWC ``uint8`` buffer with explicit dimensions.
    - ``(buffer, width, height[, channels[, stride_bytes]])`` tuple shorthand.
    - ``PIL.Image.Image`` (or any duck-typed object with ``.size``, ``.mode``, ``.convert``, ``.tobytes``).
    - ``numpy.ndarray`` (or any object exposing ``__array_interface__``): HWC ``uint8`` RGB/RGBA (zero-copy when C-contiguous or row-strided).
    """
    if isinstance(source, (str, os.PathLike)):
        if bgr:
            raise _invalid_image("bgr=True only applies to in-memory image buffers, not file paths")
        path = os.fspath(source)
        if isinstance(path, bytes):
            try:
                path = path.decode("utf-8")
            except UnicodeDecodeError as exc:
                raise _invalid_image(f"image path bytes are not valid UTF-8: {exc}") from exc
        return FileImageSource(path=path)

    if isinstance(source, ImageInput):
        if not isinstance(source.bgr, bool):
            raise _invalid_image(f"ImageInput.bgr must be a bool, got {type(source.bgr).__name__}")
        return _buffer_to_memory_source(
            source.data,
            source.width,
            source.height,
            source.channels,
            source.stride_bytes,
            bgr=(source.bgr or bgr),
        )

    if isinstance(source, tuple) and 3 <= len(source) <= 5:
        buf = source[0]
        width = source[1]
        height = source[2]
        channels = source[3] if len(source) >= 4 else 3
        stride_bytes = source[4] if len(source) == 5 else 0
        return _buffer_to_memory_source(buf, width, height, channels, stride_bytes, bgr=bgr)

    # Check Pillow images BEFORE __array_interface__: real PIL.Image.Image exposes
    # __array_interface__ and would otherwise fail on L/P/1/LA modes or pass CMYK/HSV/YCbCr raw.
    if _is_pil_image(source):
        return _normalize_pil_image(source, bgr=bgr)

    if hasattr(source, "__array_interface__"):
        return _normalize_array_interface(source, bgr=bgr)

    if isinstance(source, (bytes, bytearray, memoryview)):
        raise _invalid_image(
            "raw byte buffers require explicit dimensions: pass folo.ImageInput(data, width, height, channels=3) "
            "or a tuple (data, width, height)"
        )

    raise _invalid_image(
        f"unsupported image source type {type(source).__name__!r}; expected str/Path, "
        "numpy.ndarray (HWC uint8), PIL.Image.Image, folo.ImageInput, or (buffer, width, height)"
    )
