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

# Pixel bytes swapped per step of the NumPy BGR copy: small enough for the source and destination to stay in L2.
_SWAP_BLOCK_BYTES = 128 << 10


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
    """Normalized in-memory HWC ``uint8`` RGB/RGBA image buffer with pointer and keepalive."""

    ptr: int; data_len: int; width: int; height: int; channels: int; stride_bytes: int; keepalive: Any

    def to_c_view(self) -> CFoloImageView:
        return CFoloImageView(self.ptr, self.data_len, self.width, self.height, self.channels, self.stride_bytes)

    def to_tight_rgb_bytes(self) -> Tuple[bytes, int, int]:
        """Returns tightly packed RGB ``bytes`` (stripping alpha or padding if needed)."""
        row_rgb, raw = self.width * 3, ctypes.string_at(self.ptr, self.data_len)
        if self.channels == 3 and self.stride_bytes in (0, row_rgb): return raw[: self.height * row_rgb], self.width, self.height
        stride = self.stride_bytes or self.width * self.channels
        if self.channels == 3: return bytes(_pack_rows(raw, self.height, row_rgb, stride)), self.width, self.height
        out, row_rgba, mv = bytearray(self.height * row_rgb), self.width * 4, memoryview(raw)
        if stride == row_rgba:
            for c in range(3): out[c::3] = mv[c : self.height * stride : 4]
            return bytes(out), self.width, self.height
        for y in range(self.height):
            row, dst = mv[y * stride : y * stride + row_rgba], y * row_rgb
            for c in range(3): out[dst + c : dst + row_rgb : 3] = row[c::4]
        return bytes(out), self.width, self.height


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


def _swap_with_cv2(np: Any, source: Any) -> Any:
    """OpenCV's packed copy of ``source`` with red and blue swapped, or ``None`` unless it returned exactly that."""
    if (cv2 := sys.modules.get("cv2")) is None: return None
    try:  # An incomplete or mocked module may lack any of these or answer with anything.
        rgb = cv2.cvtColor(source, cv2.COLOR_BGR2RGB if source.shape[2] == 3 else cv2.COLOR_BGRA2RGBA)
        if type(rgb) is np.ndarray and rgb.shape == source.shape and rgb.dtype == np.uint8 and rgb.flags.c_contiguous:
            return None if np.may_share_memory(rgb, source) else rgb
    except Exception: pass
    return None


def _swap_ndarray(source: Any) -> Any:
    """Copies a plain HWC ``uint8`` BGR/BGRA ndarray into a packed RGB/RGBA one."""
    np, (height, width, channels), strides = sys.modules["numpy"], source.shape, source.strides
    if strides[2] == 1 and strides[1] == channels and strides[0] >= width * channels and (rgb := _swap_with_cv2(np, source)) is not None:
        return rgb
    rgb = np.empty(source.shape, dtype=np.uint8)
    # Whole rows, then red and blue over them, a few rows at a time so all three copies of a block stay in cache.
    rows = max(1, _SWAP_BLOCK_BYTES // (width * channels))
    for top in range(0, height, rows):
        dst, src = rgb[top : top + rows], source[top : top + rows]
        dst[...] = src
        dst[..., 0] = src[..., 2]
        dst[..., 2] = src[..., 0]
    return rgb


def _swap_bgr_bytes(raw: Union[bytes, bytearray, memoryview], width: int, height: int, channels: int, stride_bytes: int) -> Any:
    """Swaps channel 0 and channel 2 (BGR/BGRA -> RGB/RGBA) into a tightly packed ``bytearray`` or ndarray."""
    with memoryview(raw) as base, base.cast("B") as mv:
        row_bytes, stride = _check_buffer_len(len(mv), width, height, channels, stride_bytes, bgr=True)
        if (ndarray := _loaded("numpy", "ndarray")) is not None:
            # One row may declare any stride, also one too large for NumPy.
            return _swap_ndarray(ndarray((height, width, channels), dtype="u1", buffer=mv, strides=(row_bytes if height == 1 else stride, channels, 1)))
        out = _pack_rows(mv, height, row_bytes, stride)
    out[::channels], out[2::channels] = out[2::channels], out[::channels]
    return out


def _packed_ndarray_source(array: Any) -> MemoryImageSource:
    height, width, channels = array.shape
    return MemoryImageSource(array.__array_interface__["data"][0], array.nbytes, width, height, channels, 0, array)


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

    if bgr:
        buf, stride_bytes = _swap_bgr_bytes(buf, width, height, channels, stride_bytes), 0
        if not isinstance(buf, bytearray): return _packed_ndarray_source(buf)
    else:
        if isinstance(buf, memoryview): buf = buf.cast("B")
        _check_buffer_len(len(buf), width, height, channels, stride_bytes)
    actual_len = len(buf)
    if isinstance(buf, memoryview) and buf.readonly:
        # ctypes cannot take the address of a read-only view; NumPy can.
        if borrow and (frombuffer := _loaded("numpy", "frombuffer")) is not None:
            view = frombuffer(buf, dtype="u1")
            return MemoryImageSource(view.__array_interface__["data"][0], actual_len, width, height, channels, stride_bytes, view)
        buf = buf.tobytes()
    if isinstance(buf, bytes):
        ptr = ctypes.cast(buf, ctypes.c_void_p).value
        assert ptr is not None
        keepalive: Any = buf
    else:
        arr = (ctypes.c_uint8 * actual_len).from_buffer(buf)
        ptr, keepalive = ctypes.addressof(arr), (buf, arr)
    return MemoryImageSource(ptr, actual_len, width, height, channels, stride_bytes, keepalive)


def _normalize_array_interface(source: Any, *, bgr: bool) -> MemoryImageSource:
    """Zero-copy (when C-contiguous or row-strided RGB/RGBA uint8) NumPy-like array adapter."""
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
    if valid_ptr is not None:
        if strides is None: row_stride = row_bytes
        elif isinstance(strides, tuple) and len(strides) == 3 and strides[2] == 1 and strides[1] == channels and _is_strict_int(strides[0]) and strides[0] >= row_bytes:
            row_stride = strides[0]

    # Only plain ndarrays: subclasses (especially masked arrays) can customize indexing and tobytes().
    if bgr and type(source) is _loaded("numpy", "ndarray"): return _packed_ndarray_source(_swap_ndarray(source))

    # Packed BGRA arrays can swap directly on the buffer; skip masked arrays so fill_value semantics match.
    if bgr and channels == 4 and valid_ptr is not None and strides is None and offset == 0 and not hasattr(source, "mask") and not hasattr(source, "_mask"):
        try: pixels = memoryview(source)
        except (TypeError, ValueError, BufferError): pass
        else:
            with pixels:
                if pixels.c_contiguous and pixels.itemsize == 1 and pixels.shape == shape:
                    return _buffer_to_memory_source(pixels, width, height, channels, 0, bgr=True)

    view = None
    if valid_ptr is not None and row_stride is not None:
        view = MemoryImageSource(valid_ptr, (height - 1) * row_stride + row_bytes, width, height, channels, 0 if row_stride == row_bytes else row_stride, (source, iface))
        if not bgr: return view
    if bgr:
        try: return _buffer_to_memory_source(source[..., [2, 1, 0] if channels == 3 else [2, 1, 0, 3]].tobytes(), width, height, channels, 0, bgr=False)
        except Exception: pass
    if hasattr(source, "tobytes"): return _buffer_to_memory_source(source.tobytes(), width, height, channels, 0, bgr=bgr)
    if bgr and view is not None: return _buffer_to_memory_source(ctypes.string_at(view.ptr, view.data_len), width, height, channels, view.stride_bytes, bgr=True)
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
    if bgr: return _buffer_to_memory_source(img.tobytes("raw", "BGRA" if channels == 4 else "BGR"), width, height, channels, 0, bgr=False)
    if borrow and (pixels := borrow_pixels(img, width, height)) is not None:
        return MemoryImageSource(pixels.ptr, width * height * 4, width, height, 4, 0, (img, pixels.owner))
    return _buffer_to_memory_source(img.tobytes(), width, height, channels, 0, bgr=False)


def runs_no_user_code(source: Any) -> bool:
    """Whether :func:`normalize_source` of ``source`` calls only the SDK, NumPy and Pillow, by its type.

    Anything else, such as an object with its own ``tobytes()``, could change an image borrowed before it.
    """
    kind = type(source)
    if kind in (tuple, ImageInput) or isinstance(source, (str, PurePath)) or kind is _loaded("numpy", "ndarray"): return True
    return str(kind.__module__).partition(".")[0] == "PIL" and _has_pillow_pixels(source)


def normalize_source(source: Any, *, bgr: bool = False, borrow: bool = True) -> NormalizedSource:
    """Normalizes any supported Python image source into a :class:`FileImageSource` or :class:`MemoryImageSource`.

    ``borrow=False`` copies Pillow images and read-only buffers, for a caller that runs more of the user's code before
    it uses the result: ``PIL.ImageSequence`` decodes every frame of a file into one image's storage.
    """
    if type(source) is _loaded("numpy", "ndarray"): return _normalize_array_interface(source, bgr=bgr)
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
    if hasattr(source, "__array_interface__"): return _normalize_array_interface(source, bgr=bgr)
    if isinstance(source, (bytes, bytearray, memoryview)):
        raise _invalid_image("raw byte buffers require explicit dimensions: pass folo.ImageInput(data, width, height, channels=3) or a tuple (data, width, height)")
    raise _invalid_image(
        f"unsupported image source type {type(source).__name__!r}; expected str/Path, "
        "numpy.ndarray (HWC uint8), PIL.Image.Image, folo.ImageInput, or (buffer, width, height)"
    )
