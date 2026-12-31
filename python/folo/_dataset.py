"""The labels of a dataset split, read by the ``folo`` program, so that every format it knows gives the same boxes here."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Optional, Tuple

from ._cli import run_cli
from ._ffi import PathLike
from .errors import _invalid_config

SPLITS = ("train", "val", "test")


class Labeled(NamedTuple):
    """One image with its labels: corners in image pixels, and class ids."""

    path: str
    boxes: List[Tuple[float, float, float, float]]
    classes: List[int]


class Split(NamedTuple):
    """The images of one split, and the class names of the dataset."""

    names: Tuple[str, ...]
    images: List[Labeled]


def load_split(data: PathLike, split: str = "val", *, cli: Optional[PathLike] = None) -> Split:
    """Reads the labels of ``data``, which is anything that ``folo val --data`` takes. No image is copied."""
    if split not in SPLITS:
        raise _invalid_config(f"split must be train, val or test, got {split!r}")
    # Resolved, because the image paths in the file are relative to its folder and step out of it with `..`.
    with tempfile.TemporaryDirectory(prefix="folo-labels-") as folder:
        out = Path(folder).resolve() / "coco"
        args = ["dataset", "export", os.path.abspath(os.fsdecode(data)), "--out", str(out), "--split", split, "--images", "reference"]
        record = run_cli(args, cli=cli)[-1]
        written = [part for part in record.get("exported_splits") or () if part["split"] == split and part["images"]]
        if not written:
            raise _invalid_config(f"the dataset has no {split} images")
        path = Path(written[0]["annotation_file"])
        content = json.loads(path.read_text(encoding="utf-8"))
        return _parse(content, path.parent)


def _parse(content: Dict[str, Any], folder: Path) -> Split:
    # The program numbers the categories in the order of the class names.
    ids = {category["id"]: i for i, category in enumerate(content["categories"])}
    images = {
        image["id"]: Labeled(os.path.normpath(folder / image["file_name"]), [], []) for image in content["images"]
    }
    for label in content["annotations"]:
        x, y, w, h = label["bbox"]
        images[label["image_id"]].boxes.append((x, y, x + w, y + h))
        images[label["image_id"]].classes.append(ids[label["category_id"]])
    return Split(tuple(str(category["name"]) for category in content["categories"]), list(images.values()))


__all__ = ("Labeled", "Split", "load_split")
