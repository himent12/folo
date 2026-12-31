"""One value for every pixel of an image: the classes of semantic segmentation and the distances of depth models."""

from __future__ import annotations

from pathlib import Path
from typing import Any, ClassVar, Tuple, Union

from ._ffi import PathLike
from .errors import FoloMissingToolError


class _PixelMap:
    """The values of an image's pixels, row after row, in the memory that they came in."""

    __slots__ = ("width", "height", "_data")
    #: The type of a value for ``memoryview``, and its bytes.
    _format: ClassVar[str]
    _size: ClassVar[int]

    def __init__(self, width: int, height: int, data: Union[bytes, bytearray, memoryview]) -> None:
        self.width, self.height, self._data = width, height, bytes(data)  # No copy of what is `bytes` already.
        if len(self._data) != width * height * self._size or not self._data:
            raise ValueError(f"{len(self._data)} bytes are not the values of {width}x{height} pixels")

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

    def _key(self) -> Tuple[Any, ...]:
        return self.width, self.height, self._data

    def __eq__(self, other: object) -> bool:
        return self._key() == other._key() if isinstance(other, type(self)) else NotImplemented

    def __hash__(self) -> int:
        return hash(self._key())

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

    __slots__ = ()
    _format, _size = "B", 1

    def save(self, path: PathLike) -> str:
        """Writes a gray PNG whose values are the class ids, and returns the path. Needs Pillow.

        That is a mask as datasets for semantic segmentation have it. It looks almost black: for a picture to look at,
        use :meth:`folo.Results.save`.
        """
        from ._draw import _pillow

        Image, *_ = _pillow("ClassMap.save()")
        return self._save_png(path, Image.frombytes("L", (self.width, self.height), self._data))


class DepthMap(_PixelMap):
    """How far away every pixel is, as ``float32``, in the unit of the model's training data: metres for metric data."""

    __slots__ = ("min", "max", "mean")
    _format, _size = "f", 4

    def __init__(self, width: int, height: int, data: Union[bytes, bytearray, memoryview], *, min: float, max: float, mean: float) -> None:
        super().__init__(width, height, data)
        #: The nearest and the farthest pixel, and the mean of all.
        self.min, self.max, self.mean = min, max, mean

    def _key(self) -> Tuple[Any, ...]:
        return (*super()._key(), self.min, self.max, self.mean)

    def __repr__(self) -> str:
        return f"DepthMap({self.width}x{self.height}, {self.min:.3g} to {self.max:.3g})"

    def save(self, path: PathLike, *, scale: float = 1000.0) -> str:
        """Writes a gray PNG with 16 bits and ``scale`` steps per metre, and returns the path. Needs Pillow.

        That is a depth map as datasets have it: with 1000 the values are millimetres, and KITTI uses 256. The largest
        value is 65535, so 1000 reaches 65.5 metres. A farther pixel is an error.
        """
        from ._draw import _pillow

        if not (isinstance(scale, (int, float)) and 0.0 < scale < float("inf")):
            raise ValueError(f"scale must be a number above 0, got {scale!r}")
        if self.max * scale + 0.5 >= 65536.0:
            raise ValueError(f"a depth of {self.max:.6g} does not fit into 16 bits with scale={scale:g}: use a smaller one")
        Image, *_ = _pillow("DepthMap.save()")
        steps = Image.frombytes("F", (self.width, self.height), self._data).point(lambda depth: depth * scale + 0.5).convert("I")
        if self.min * scale < 0.5:  # A value of 0 would say that nothing was measured there.
            steps.paste(1, mask=steps.convert("L").point([255] + [0] * 255))
        return self._save_png(path, steps.convert("I;16"))


__all__ = ("ClassMap", "DepthMap")
