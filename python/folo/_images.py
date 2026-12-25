"""Zero-dependency duck-typed image source normalization (paths, raw buffers, NumPy, PIL)."""

from __future__ import annotations

import ctypes
import os
from dataclasses import dataclass
from typing import Any, Optional, Tuple, Union

from ._ffi import CFoloImageView
from .errors import FoloInvalidImageError, FoloStatus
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
        return CFoloImageView(
            data=self.ptr,
            data_len=self.data_len,
            width=self.width,
            height=self.height,
            channels=self.channels,
            stride_bytes=self.stride_bytes,
        )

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


def _invalid_image(msg: str) -> FoloInvalidImageError:
    return FoloInvalidImageError(msg, status=FoloStatus.INVALID_IMAGE, code="invalid_image")


_MAX_U32 = 0xFFFFFFFF


def _validate_dims(width: Any, height: Any, channels: Any, stride_bytes: Any) -> Tuple[int, int, int, int]:
    for label, val in (
        ("width", width),
        ("height", height),
        ("channels", channels),
        ("stride_bytes", stride_bytes),
    ):
        if isinstance(val, bool) or not isinstance(val, int):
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
        raise _invalid_image(
            f"stride_bytes ({stride_bytes}) is smaller than width * channels ({row_bytes})"
        )
    return (width, height, channels, stride_bytes)


def _swap_bgr_bytes(
    raw: Union[bytes, bytearray, memoryview],
    width: int,
    height: int,
    channels: int,
    stride_bytes: int,
) -> bytes:
    """Swaps channel 0 and channel 2 (BGR/BGRA -> RGB/RGBA) into a tightly packed ``bytes`` buffer."""
    row_bytes = width * channels
    stride = stride_bytes if stride_bytes > 0 else row_bytes
    required = (height - 1) * stride + row_bytes
    if isinstance(raw, memoryview) and not raw.c_contiguous:
        raw = raw.tobytes()
    mv = memoryview(raw).cast("B")
    if stride_bytes == 0 and len(mv) != height * row_bytes:
        raise _invalid_image(
            f"tight image buffer length mismatch: expected {height * row_bytes} bytes, got {len(mv)}"
        )
    if len(mv) < required:
        raise _invalid_image(
            f"image buffer length ({len(mv)}) is smaller than required ({required} bytes)"
        )
    out = bytearray(height * row_bytes)
    if stride == row_bytes:
        src = mv[: height * row_bytes]
        out[0::channels] = src[2::channels]
        out[1::channels] = src[1::channels]
        out[2::channels] = src[0::channels]
        if channels == 4:
            out[3::4] = src[3::4]
    else:
        for y in range(height):
            row = mv[y * stride : y * stride + row_bytes]
            dst_off = y * row_bytes
            out[dst_off : dst_off + row_bytes : channels] = row[2::channels]
            out[dst_off + 1 : dst_off + row_bytes : channels] = row[1::channels]
            out[dst_off + 2 : dst_off + row_bytes : channels] = row[0::channels]
            if channels == 4:
                out[dst_off + 3 : dst_off + row_bytes : 4] = row[3::4]
    return bytes(out)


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
        next_stride = stride_bytes
        if stride_bytes > 0 and buf.ndim >= 2 and buf.shape[0] == height and len(raw_bytes) % height == 0:
            row_bytes = width * channels
            packed_row_bytes = len(raw_bytes) // height
            if packed_row_bytes == row_bytes:
                next_stride = 0
            elif packed_row_bytes > row_bytes:
                next_stride = packed_row_bytes
        return _buffer_to_memory_source(raw_bytes, width, height, channels, next_stride, bgr=bgr)

    if bgr:
        swapped = _swap_bgr_bytes(buf, width, height, channels, stride_bytes)
        ptr = ctypes.cast(swapped, ctypes.c_void_p).value
        assert ptr is not None
        return MemoryImageSource(
            ptr=ptr,
            data_len=len(swapped),
            width=width,
            height=height,
            channels=channels,
            stride_bytes=0,
            keepalive=swapped,
        )

    row_bytes = width * channels
    eff_stride = stride_bytes if stride_bytes > 0 else row_bytes
    min_len = (height - 1) * eff_stride + row_bytes

    if isinstance(buf, bytes):
        actual_len = len(buf)
        if stride_bytes == 0 and actual_len != height * row_bytes:
            raise _invalid_image(
                f"tight image buffer length mismatch: expected {height * row_bytes} bytes, got {actual_len}"
            )
        if actual_len < min_len:
            raise _invalid_image(f"strided image buffer too short: expected >= {min_len} bytes, got {actual_len}")
        ptr = ctypes.cast(buf, ctypes.c_void_p).value
        assert ptr is not None
        return MemoryImageSource(
            ptr=ptr,
            data_len=actual_len,
            width=width,
            height=height,
            channels=channels,
            stride_bytes=stride_bytes,
            keepalive=buf,
        )

    if isinstance(buf, bytearray):
        actual_len = len(buf)
        if stride_bytes == 0 and actual_len != height * row_bytes:
            raise _invalid_image(
                f"tight image buffer length mismatch: expected {height * row_bytes} bytes, got {actual_len}"
            )
        if actual_len < min_len:
            raise _invalid_image(f"strided image buffer too short: expected >= {min_len} bytes, got {actual_len}")
        arr = (ctypes.c_uint8 * actual_len).from_buffer(buf)
        return MemoryImageSource(
            ptr=ctypes.addressof(arr),
            data_len=actual_len,
            width=width,
            height=height,
            channels=channels,
            stride_bytes=stride_bytes,
            keepalive=(buf, arr),
        )

    # Contiguous memoryview (non-contiguous views were packed above)
    mv_b = buf.cast("B")
    actual_len = len(mv_b)
    if stride_bytes == 0 and actual_len != height * row_bytes:
        raise _invalid_image(
            f"tight image buffer length mismatch: expected {height * row_bytes} bytes, got {actual_len}"
        )
    if actual_len < min_len:
        raise _invalid_image(f"strided image buffer too short: expected >= {min_len} bytes, got {actual_len}")
    if not mv_b.readonly:
        arr = (ctypes.c_uint8 * actual_len).from_buffer(mv_b)
        return MemoryImageSource(
            ptr=ctypes.addressof(arr),
            data_len=actual_len,
            width=width,
            height=height,
            channels=channels,
            stride_bytes=stride_bytes,
            keepalive=(mv_b, arr),
        )
    # Read-only memoryview (may be a non-zero slice offset): materialize once safely.
    raw_bytes = mv_b.tobytes()
    ptr = ctypes.cast(raw_bytes, ctypes.c_void_p).value
    assert ptr is not None
    return MemoryImageSource(
        ptr=ptr,
        data_len=len(raw_bytes),
        width=width,
        height=height,
        channels=channels,
        stride_bytes=stride_bytes,
        keepalive=raw_bytes,
    )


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
        and isinstance(data_info[0], int)
        and not isinstance(data_info[0], bool)
        and data_info[0] > 0
        and isinstance(offset, int)
        and not isinstance(offset, bool)
        and offset >= 0
    ):
        valid_ptr = data_info[0] + offset

    if valid_ptr is not None:
        if strides is None:
            data_len = height * row_bytes
            if not bgr:
                return MemoryImageSource(
                    ptr=valid_ptr,
                    data_len=data_len,
                    width=width,
                    height=height,
                    channels=channels,
                    stride_bytes=0,
                    keepalive=(source, iface),
                )
        elif (
            isinstance(strides, tuple)
            and len(strides) == 3
            and strides[2] == 1
            and strides[1] == channels
            and isinstance(strides[0], int)
            and not isinstance(strides[0], bool)
            and strides[0] >= row_bytes
        ):
            row_stride = strides[0]
            stride_arg = 0 if row_stride == row_bytes else row_stride
            data_len = (height - 1) * row_stride + row_bytes
            if not bgr:
                return MemoryImageSource(
                    ptr=valid_ptr,
                    data_len=data_len,
                    width=width,
                    height=height,
                    channels=channels,
                    stride_bytes=stride_arg,
                    keepalive=(source, iface),
                )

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
    if bgr and valid_ptr is not None:
        if strides is None:
            raw = ctypes.string_at(valid_ptr, height * row_bytes)
            return _buffer_to_memory_source(raw, width, height, channels, 0, bgr=True)
        if (
            isinstance(strides, tuple)
            and len(strides) == 3
            and strides[2] == 1
            and strides[1] == channels
            and isinstance(strides[0], int)
            and not isinstance(strides[0], bool)
            and strides[0] >= row_bytes
        ):
            row_stride = strides[0]
            stride_arg = 0 if row_stride == row_bytes else row_stride
            data_len = (height - 1) * row_stride + row_bytes
            raw = ctypes.string_at(valid_ptr, data_len)
            return _buffer_to_memory_source(raw, width, height, channels, stride_arg, bgr=True)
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
    if mode == "RGB":
        img = source
        channels = 3
    elif mode == "RGBA":
        img = source
        channels = 4
    else:
        img = source.convert("RGB")
        channels = 3

    width, height = img.size
    raw = img.tobytes()
    return _buffer_to_memory_source(raw, width, height, channels, 0, bgr=bgr)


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


def normalize_optional_profile_source(
    source: Optional[Any], *, bgr: bool = False
) -> Optional[NormalizedSource]:
    """Normalizes an optional probe image for :meth:`folo.Detector.profile`."""
    if source is None:
        return None
    return normalize_source(source, bgr=bgr)
