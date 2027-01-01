"""Turns the ``source`` of :meth:`folo.Folo.predict` into single images: folders, lists, arrays and iterators."""

from __future__ import annotations

import ctypes
import os
import threading
from dataclasses import replace
from itertools import count
from pathlib import Path, PurePath
from typing import Any, Iterable, Iterator, List, NamedTuple, Optional, Set, Tuple

from ._images import _is_pil_image, _normalize_array_interface, _pack_view, _validate_dims
from .errors import FoloInvalidImageError, FoloStatus
from .types import ImageInput

# The same files as `folo predict FOLDER` (folo_data::IMAGE_EXTENSIONS).
IMAGE_SUFFIXES = frozenset((".jpg", ".jpeg", ".png", ".bmp", ".webp"))
VIDEO_SUFFIXES = frozenset((".mp4", ".mkv", ".mov", ".webm", ".avi", ".m4v"))


class Item(NamedTuple):
    """One image to run: what to hand to the detector, its path if it has one, and the name of its saved copy."""

    source: Any
    path: Optional[str] = None
    relative: Optional[PurePath] = None


class Sources(NamedTuple):
    """The images of one call. ``single``: the caller passed one image, so one result is returned, not a list."""

    items: Iterable[Item]
    single: bool
    #: The items come from the caller's iterator, which may reuse one image for every frame.
    lazy: bool = False


def _bad(message: str) -> FoloInvalidImageError:
    return FoloInvalidImageError(message, status=FoloStatus.INVALID_IMAGE, code="invalid_image")


def _is_buffer_tuple(source: Any) -> bool:
    """Whether a tuple is one raw image, ``(buffer, width, height[, channels[, stride]])``, not a tuple of images."""
    return (
        isinstance(source, tuple) and 3 <= len(source) <= 5
        and isinstance(source[0], (bytes, bytearray, memoryview)) and all(isinstance(n, int) for n in source[1:])
    )


def _walk(root: Path, folder: Path, ancestors: Set[str]) -> Iterator[Item]:
    """Every image below ``folder`` in name order, as ``folo predict`` visits them. Links back to a parent are skipped."""
    for name in sorted(os.listdir(folder)):
        path = folder / name
        if path.is_dir():
            real = os.path.realpath(path)
            if real not in ancestors:
                yield from _walk(root, path, ancestors | {real})
        elif path.suffix.lower() in IMAGE_SUFFIXES:
            yield Item(str(path), str(path), path.relative_to(root))


def _from_path(source: Any) -> List[Item]:
    text = os.fsdecode(source)
    path = Path(text)
    if "://" in text or (path.suffix.lower() in VIDEO_SUFFIXES and not path.is_dir()):
        # The text is left out: a stream URL may hold a password.
        raise _bad("a video or stream cannot be mixed with images: pass it as the only source")
    if not path.is_dir():
        return [Item(text, text, PurePath(path.name))]
    if not (found := list(_walk(path, path, {os.path.realpath(path)}))):
        raise _bad(f"no images found in {text} (supported: {', '.join(sorted(IMAGE_SUFFIXES))})")
    return found


def _expand(source: Any) -> Iterator[Item]:
    if isinstance(source, (str, os.PathLike)):
        yield from _from_path(source)
    else:
        yield Item(source)


def _frame_count(source: Any) -> Optional[int]:
    """The number of images in an ``(N, H, W, C)`` array, or ``None`` for anything else."""
    shape = getattr(source, "shape", None) if hasattr(source, "__array_interface__") else None
    return int(shape[0]) if isinstance(shape, tuple) and len(shape) == 4 else None


def expand_sources(source: Any) -> Sources:
    """Splits ``source`` into images. Paths are looked up now, so a missing folder fails before anything runs."""
    if isinstance(source, (str, os.PathLike)):
        is_folder = Path(os.fsdecode(source)).is_dir()
        return Sources(_from_path(source), single=not is_folder)
    if (count := _frame_count(source)) is not None:
        return Sources([Item(source[i]) for i in range(count)], single=False)
    if (
        isinstance(source, (ImageInput, bytes, bytearray, memoryview)) or _is_buffer_tuple(source)
        or _is_pil_image(source) or hasattr(source, "__array_interface__")
    ):
        return Sources([Item(source)], single=True)
    if isinstance(source, (list, tuple)):
        return Sources([item for one in source for item in _expand(one)], single=False)
    if hasattr(source, "__iter__") and not isinstance(source, (dict, set, frozenset)):
        return Sources((item for one in source for item in _expand(one)), single=False, lazy=True)
    return Sources([Item(source)], single=True)  # The detector says what it accepts.


def _own_bytes(data: Any, width: int, height: int, channels: int = 3, stride_bytes: int = 0) -> Tuple[Any, int]:
    """A copy of a raw image's buffer, and the row stride that goes with the copy."""
    if isinstance(data, memoryview) and not data.c_contiguous:
        return _pack_view(data, *_validate_dims(width, height, channels, stride_bytes))
    return bytes(data) if isinstance(data, (bytearray, memoryview)) else data, stride_bytes


def own_frame(item: Item) -> Item:
    """Copies the pixels of a frame that is kept past the next one, because an iterator may reuse one buffer for all."""
    source = item.source
    if _is_pil_image(source) or (hasattr(source, "__array_interface__") and callable(getattr(source, "copy", None))):
        return item._replace(source=source.copy())
    if isinstance(source, ImageInput):
        data, stride = _own_bytes(source.data, source.width, source.height, source.channels, source.stride_bytes)
        return item._replace(source=replace(source, data=data, stride_bytes=stride))
    if _is_buffer_tuple(source):
        data, stride = _own_bytes(*source)
        return item._replace(source=(data, *source[1:4], *((stride,) if len(source) == 5 else ())))
    if hasattr(source, "__array_interface__"):  # An array type of someone else's that cannot copy itself.
        view = _normalize_array_interface(source, bgr=False)
        if view.bgr:  # ``bgr`` of the call will say what the array shows, not how its memory is laid out.
            return item._replace(source=ImageInput(*view.to_tight_rgb_bytes()))
        return item._replace(source=ImageInput(ctypes.string_at(view.ptr, view.data_len), view.width, view.height, view.channels, view.stride_bytes))
    return item


class SaveNames:
    """Picks the file each annotated image is saved to, so that no two images share one and no input is replaced."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder
        self._taken: Set[str] = set()
        self._frames = 0
        self._lock = threading.Lock()

    def _names(self, item: Item, suffix: Optional[str]) -> Iterator[PurePath]:
        if item.relative is None:
            while True:
                self._frames += 1
                yield PurePath(f"image_{self._frames - 1:06d}.jpg")
        # PNG stays PNG; everything else becomes JPEG, like `folo predict --save`.
        name = item.relative.with_suffix(suffix or (".png" if item.relative.suffix.lower() == ".png" else ".jpg"))
        yield name
        for copy in count(2):
            yield name.with_name(f"{name.stem}_{copy}{name.suffix}")

    def next(self, item: Item, inputs: Set[str], suffix: Optional[str] = None, *, fresh: bool = False) -> Path:
        """The file for ``item``. A frame, or any item with ``fresh``, never gets the name of a file that exists.

        That is for iterators, which may still hand out that very file, and for recordings that cannot be made again.
        """
        fresh = fresh or item.relative is None
        with self._lock:
            for name in self._names(item, suffix):
                target = self.folder / name
                key = _file_key(target)
                if key in self._taken or fresh and (key in inputs or os.path.lexists(target)):
                    continue
                if key in inputs:
                    raise ValueError(f"saving would replace the input {target}: pass another save_dir")
                self._taken.add(key)
                return target
        raise AssertionError("names never run out")


def _file_key(path: Any) -> str:
    return os.path.normcase(os.path.realpath(path)).lower()


def input_keys(items: Iterable[Item]) -> Set[str]:
    """The files that :class:`SaveNames` must not write to."""
    return {_file_key(item.path) for item in items if item.path is not None}


def fresh_dir(parent: Path, name: str) -> Path:
    """``parent/name``, or ``name-2``, ``name-3``... when taken: creates and returns a folder that did not exist."""
    number = 1
    while True:
        folder = parent / (name if number == 1 else f"{name}-{number}")
        try:
            folder.mkdir(parents=True)
            return folder
        except FileExistsError:
            number += 1


__all__: Tuple[str, ...] = ("Item", "Sources", "SaveNames", "expand_sources", "fresh_dir", "input_keys", "own_frame")
