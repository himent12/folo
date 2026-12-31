"""One value for every pixel of an image: the classes of semantic segmentation and the distances of depth models."""

from __future__ import annotations

import ctypes
import struct
from contextlib import suppress
from dataclasses import dataclass
from numbers import Real
from operator import index
from pathlib import Path
from typing import Any, Callable, ClassVar, Dict, Tuple, Union

from ._ffi import PathLike
from .errors import FoloMissingToolError


class NativeResult:
    """Owns a result struct of the native library, and frees it when nothing uses its memory any more."""

    __slots__ = ("_result", "_free")

    def __init__(self, result: Any, free: Callable[[Any], None]) -> None:
        self._result, self._free = result, free

    def __del__(self) -> None:
        if self._result:  # It stays NULL when the call fails.
            self._free(self._result)

    def view(self, address: int, size: int) -> memoryview:
        """Read-only bytes of the result, not a copy. They keep it alive, and so does everything made from them."""
        memory = (ctypes.c_ubyte * size).from_address(address)
        memory._owner = self  # type: ignore[attr-defined]
        return memoryview(memory).toreadonly().cast("B")


@dataclass(frozen=True, init=False, repr=False, eq=False)
class _PixelMap:
    """The values of an image's pixels, row after row, in the memory that they came in."""

    width: int
    height: int
    _data: Union[bytes, memoryview]
    #: The type of a value for ``memoryview``, and its bytes.
    _format: ClassVar[str]
    _size: ClassVar[int]

    def __init__(self, width: int, height: int, data: Union[bytes, bytearray, memoryview]) -> None:
        width, height = index(width), index(height)
        # What can still change is copied. A view of a native result cannot: `NativeResult.view` is the only one.
        if not (isinstance(data, memoryview) and isinstance(getattr(data.obj, "_owner", None), NativeResult)):
            data = bytes(data)
        if width < 1 or height < 1 or len(data) != width * height * self._size:
            raise ValueError(f"{len(data)} bytes are not the values of {width}x{height} pixels")
        vars(self).update(width=width, height=height, _data=data)

    @property
    def pixels(self) -> memoryview:
        """The values as a table that needs no other package: ``pixels[y, x]``. Read-only, and not a copy."""
        return memoryview(self._data).cast(self._format, (self.height, self.width))  # type: ignore[call-overload,no-any-return]

    @property
    def shape(self) -> Tuple[int, int]:
        """``(height, width)``, as for the arrays of NumPy."""
        return self.height, self.width

    def numpy(self) -> Any:
        """The values as a ``(height, width)`` array. Read-only, and not a copy: take ``.copy()`` to change it. Needs NumPy."""
        try:
            import numpy
        except ImportError as exc:
            raise FoloMissingToolError(f"{type(self).__name__}.numpy() needs NumPy: pip install numpy") from exc
        return numpy.frombuffer(self._data, self._format).reshape(self.shape)

    def __getstate__(self) -> Dict[str, Any]:
        return {**vars(self), "_data": bytes(self._data)}  # A copy, or one for another process, gets bytes of its own.

    def __eq__(self, other: object) -> bool:
        return self.__getstate__() == other.__getstate__() if isinstance(other, type(self)) else NotImplemented

    def __hash__(self) -> int:
        return hash(tuple(self.__getstate__().values()))  # Of bytes, because a view of native memory has no hash.

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self.width}x{self.height})"

    def _save_png(self, path: PathLike, image: Any) -> str:
        target = Path(path)
        if target.suffix.lower() != ".png":  # A JPEG changes the values, and FOLO's datasets only look for PNGs.
            raise ValueError(f"{target} must end in .png: other formats do not keep the values")
        target.parent.mkdir(parents=True, exist_ok=True)
        image.save(target, "PNG")
        return str(target)


class ClassMap(_PixelMap):
    """The class id of every pixel, as ``uint8``."""

    _format, _size = "B", 1

    def save(self, path: PathLike) -> str:
        """Writes a gray PNG whose values are the class ids, and returns the path. Needs Pillow.

        That is a mask as datasets for semantic segmentation have it. It looks almost black: for a picture to look at,
        use :meth:`folo.Results.save`.
        """
        from ._draw import _pillow

        Image, *_ = _pillow("ClassMap.save()")
        return self._save_png(path, Image.frombytes("L", (self.width, self.height), self._data))


@dataclass(frozen=True, init=False, repr=False, eq=False)
class DepthMap(_PixelMap):
    """How far away every pixel is, as ``float32``, in the unit of the model's training data: metres for metric data."""

    #: The nearest and the farthest pixel, and the mean of all.
    min: float
    max: float
    mean: float
    _format, _size = "f", 4

    def __init__(self, width: int, height: int, data: Union[bytes, bytearray, memoryview], *, min: float, max: float, mean: float) -> None:
        super().__init__(width, height, data)
        vars(self).update(min=min, max=max, mean=mean)

    def __repr__(self) -> str:
        return f"DepthMap({self.width}x{self.height}, {self.min:.3g} to {self.max:.3g})"

    def save(self, path: PathLike, *, scale: float = 1000.0) -> str:
        """Writes a gray PNG with 16 bits and ``scale`` steps per metre, and returns the path. Needs Pillow.

        That is a depth map as datasets have it: with 1000 the values are millimetres, and KITTI uses 256. The largest
        value is 65535, so 1000 reaches 65.5 metres. A farther pixel is an error. A measured pixel is at least 1. One whose
        value is not a finite number above 0 becomes 0, which means that nothing was measured there.
        """
        from ._draw import _pillow

        # The numbers of NumPy are `Real` too. All is computed as FOLO's own encoder does it, in 32 bits.
        steps_per_metre = 0.0
        if isinstance(scale, Real) and not isinstance(scale, bool):
            with suppress(OverflowError):  # A whole number can be too large for a float.
                steps_per_metre = ctypes.c_float(float(scale)).value
        if not 0.0 < steps_per_metre < float("inf"):
            raise ValueError(f"scale must be a number above 0, got {scale!r}")
        Image, *_ = _pillow("DepthMap.save()")
        size, zero = (self.width, self.height), [255] + [0] * 255
        # As an integer, the bits of a float are above 0 when it is, and in the same order. A minus sign makes them negative. The
        # exponent is above the 23 lowest bits: 255 stands for infinity and NaN.
        depths, bits, unmeasured = Image.frombytes("F", size, self._data), Image.frombytes("I", size, self._data), None
        least, most = bits.getextrema()
        if 0 < least and most < 255 << 23:
            nearest, farthest = struct.unpack("2f", struct.pack("2i", least, most))
        else:  # No depth of a model is like that, so the slow masks are rarely needed.
            unmeasured = bits.convert("L").point(zero)
            unmeasured.paste(255, mask=bits.point(lambda value: value * 2.0**-23).convert("L").point([0] * 255 + [255]))
            depths.paste(0.0, mask=unmeasured)
            nearest, farthest = depths.getextrema()
        del bits  # As large as the map.
        if ctypes.c_float(farthest * steps_per_metre).value >= 65535.5:
            raise ValueError(f"a depth of {farthest:.6g} does not fit into 16 bits with scale={float(scale):g}: use a smaller one")
        # In two steps, because the product is rounded to 32 bits before the 0.5 is added.
        steps = depths.point(lambda depth: depth * steps_per_metre).point(lambda step: step + 0.5).convert("I")
        if nearest * steps_per_metre < 1.0:
            steps.paste(1, mask=steps.convert("L").point(zero))
            if unmeasured is not None:
                steps.paste(0, mask=unmeasured)
        return self._save_png(path, steps.convert("I;16"))


__all__ = ("ClassMap", "DepthMap")
