"""Turns what users pass as weights into a file: a path, or a published name in the weight cache."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Dict, Optional, Tuple

from ._cli import run_cli
from ._ffi import PathLike, _decode_fspath
from .errors import FoloCliError, FoloInvalidWeightsError, FoloIoError, FoloStatus

_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9-]*")
_ARCHITECTURE = re.compile(r"folo2?-[nsmlx]")
_MAX_HEADER_BYTES = 100_000_000  # docs/FORMAT.md


def weights_dir() -> Path:
    """The folder ``folo weights pull`` downloads to: ``FOLO_WEIGHTS_DIR``, else ``weights`` in FOLO's home folder."""
    if folder := os.environ.get("FOLO_WEIGHTS_DIR"):
        return Path(folder)
    if (home := os.environ.get("FOLO_HOME")) is not None:
        return Path(home) / "weights"
    user = os.environ.get("USERPROFILE") or os.environ.get("HOME")
    return (Path(user) / ".folo" if user else Path(".folo")) / "weights"


def exported_format(path: Path) -> Optional[str]:
    """The export format that ``path`` looks like, of those that :mod:`folo.runtimes` can run, or None for weights."""
    suffix = path.suffix.lower()
    if suffix == ".onnx":
        return "onnx"
    if suffix == ".engine":
        return "tensorrt"
    # Whatever the folder is called: it is the network in it that counts.
    return "openvino" if suffix == ".xml" or path.is_dir() and any(path.glob("*.xml")) else None


def engine_card(engine: Path) -> Path:
    """Where the export of a TensorRT engine puts what the engine does not say, such as the class names."""
    return engine.with_name(f"{engine.stem}.metadata.json")


def is_architecture(name: str) -> bool:
    """Whether ``name`` is an architecture that ``folo train --model`` can train from scratch."""
    return _ARCHITECTURE.fullmatch(name) is not None


def resolve_weights(weights: PathLike, *, auto_download: bool = False, cli: Optional[PathLike] = None) -> Path:
    """The ``.folo`` file that ``weights`` names. An existing file wins over a published name.

    ``folo-n`` and ``folo-n.folo`` both mean the published model, unless a file of that name exists here.
    """
    text = _decode_fspath(weights, name="weights")
    path = Path(text)
    if path.is_file():
        return path
    name = text[: -len(".folo")] if text.endswith(".folo") else text
    if _NAME.fullmatch(name) is None:
        what = "is a folder, not a .folo weights file" if path.is_dir() else "does not exist"
        raise FoloIoError(f"weights {text} {what}", status=FoloStatus.IO, code="io_error")
    cached = weights_dir() / f"{name}.folo"
    if cached.is_file():
        return cached
    if auto_download:
        try:
            return Path(str(run_cli(["weights", "pull", name], cli=cli)[-1]["path"]))
        except FoloCliError as exc:
            if exc.code == "weights_not_found" and is_architecture(name):
                raise FoloCliError(
                    f"no pretrained weights are published as `{name}`", code=exc.code, exit_code=exc.exit_code,
                    hint=f"`folo weights list` shows the published names; Folo({name!r}, pretrained=False) trains it from scratch",
                ) from exc
            raise
    raise FoloIoError(
        f"weights `{text}` are neither a file here nor downloaded ({cached} does not exist). For published weights, run "
        f"`folo weights pull {name}` or pass auto_download=True", status=FoloStatus.IO, code="weights_not_found",
    )


def read_metadata(path: Path) -> Dict[str, str]:
    """The ``folo.*`` metadata at the start of a ``.folo`` file (docs/FORMAT.md), without reading its tensors."""
    try:
        with open(path, "rb") as file:
            length = int.from_bytes(file.read(8), "little")
            header = json.loads(file.read(length)) if 0 < length <= _MAX_HEADER_BYTES else None
    except OSError as exc:
        raise FoloIoError(f"cannot read {path}: {exc}", status=FoloStatus.IO, code="io_error") from exc
    except ValueError:
        header = None
    metadata = header.get("__metadata__") if isinstance(header, dict) else None
    if not isinstance(metadata, dict) or "folo.format" not in metadata:
        raise FoloInvalidWeightsError(
            f"{path} is not a .folo weights file", status=FoloStatus.INVALID_WEIGHTS, code="invalid_weights",
        )
    return metadata


def class_names(path: Path) -> Tuple[str, ...]:
    """The class names stored in a ``.folo`` file, by class id."""
    metadata = read_metadata(path)
    if (names := metadata.get("folo.classes")) is None:  # Files of other tasks have them in their config.
        return tuple(str(name) for name in json.loads(metadata.get("folo.config", "{}")).get("classes", ()))
    return tuple(str(name) for name in json.loads(names))
