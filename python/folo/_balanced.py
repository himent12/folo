"""``preset="balanced"`` for a model that another runtime ran: FOLO's library chooses the boxes, by the rules of ``.folo`` weights.

An exported graph gives finished boxes. How sure the network was of each side stays inside it, so scores follow dfl-loop where
weights use dfl-rank. ``folo_postprocess`` in ``crates/folo-ffi`` has the details.
"""

from __future__ import annotations

import ctypes
import json
from dataclasses import replace
from typing import Any, Dict, Mapping, NamedTuple, Optional, Sequence, Tuple

import numpy as np

from ._ffi import CFoloPrediction, FoloLib, _options, encode_options_json
from ._select import Detections
from .types import EffectiveInference

#: The classes that the rules for COCO were fitted on, as in ``crates/folo-vision/src/preset/coco.rs``.
COCO_CLASSES: Tuple[str, ...] = tuple((
    "person, bicycle, car, motorcycle, airplane, bus, train, truck, boat, traffic light, fire hydrant, stop sign, parking "
    "meter, bench, bird, cat, dog, horse, sheep, cow, elephant, bear, zebra, giraffe, backpack, umbrella, handbag, tie, "
    "suitcase, frisbee, skis, snowboard, sports ball, kite, baseball bat, baseball glove, skateboard, surfboard, tennis racket, "
    "bottle, wine glass, cup, fork, knife, spoon, bowl, banana, apple, sandwich, orange, broccoli, carrot, hot dog, pizza, "
    "donut, cake, chair, couch, potted plant, bed, dining table, toilet, tv, laptop, mouse, remote, keyboard, cell phone, "
    "microwave, oven, toaster, sink, refrigerator, book, clock, vase, scissors, teddy bear, hair drier, toothbrush"
).split(", "))

_BOX = np.dtype([("corners", np.float32, 4), ("score", np.float32), ("class", np.uint32)])


class Fit(NamedTuple):
    """What an exported file says about the training of its model, which decides how ``balanced`` runs."""

    #: How many bins each side of a box is predicted with, or None when the file does not say.
    reg_max: Optional[int] = None
    #: Whether the file has the ``folo.coco_fit`` mark.
    coco_fit: bool = False
    iou_head: bool = False

    @classmethod
    def read(cls, metadata: Mapping[str, str]) -> Fit:
        """From the metadata of an ONNX file, which OpenVINO copies. Raises ``ValueError`` or ``TypeError`` for a broken one."""
        config = json.loads(metadata.get("folo.config", "null")) or {}
        bins = metadata.get("folo.onnx.reg_max", config.get("reg_max"))
        iou_head = bool(config.get("iou_head")) or metadata.get("folo.onnx.iou_head") == "true"
        return cls(int(bins) if bins is not None else None, metadata.get("folo.coco_fit") == "true", iou_head)

    def profile(self, head: str, classes: Sequence[str], strides: Sequence[int]) -> str:
        """The ``checkpoint_profile`` of weights like these, or ``exported`` when the file does not say enough."""
        if head == "o2o":
            return "o2o"
        if self.reg_max is None:
            return "exported"
        if self.reg_max < 2:
            return "non_standard"
        if self.iou_head:
            return "iou_head"
        known = tuple(name.strip().lower() for name in classes) == COCO_CLASSES
        fits = self.coco_fit and known and self.reg_max == 16 and tuple(strides) == (8, 16, 32)
        return "coco_o2m" if fits else "custom_o2m"


class Balanced:
    """Chooses the boxes of every image of one call."""

    def __init__(self, lib: FoloLib, fit: Fit, arch: str, classes: Sequence[str], strides: Sequence[int], **options: Any) -> None:
        self._lib = lib
        self._model = encode_options_json({"arch": arch, "classes": list(classes), "strides": list(strides), **fit._asdict()})
        self._options = encode_options_json({"preset": "balanced", **_options(**options)})
        self._effective: Dict[str, Any] = {}

    def choose(self, rows: Any, size: Tuple[int, int]) -> Detections:
        """The final boxes from ``rows`` of ``x1 y1 x2 y2`` and the scores of every class on a ``(height, width)`` canvas."""
        rows = np.require(rows, np.float32, ("C", "A"))
        out = ctypes.POINTER(CFoloPrediction)()
        code = self._lib.folo_postprocess(rows.ctypes.data, rows.size, size[1], size[0], self._model, self._options, ctypes.byref(out))
        try:
            found = self._lib._checked_result(code, out, "box selection")
            count = found.num_detections
            boxes = np.frombuffer(ctypes.string_at(found.detections, count * _BOX.itemsize) if count else b"", _BOX)
            if not self._effective:  # The same for every image.
                self._effective = json.loads(found.json)["effective"]
        finally:
            if out:
                self._lib.folo_prediction_free(out)
        return Detections(boxes["corners"].copy(), boxes["score"].copy(), boxes["class"].astype(np.intp))

    def ran(self, *names: str) -> Dict[str, Any]:
        """These settings as the library used them. Call it after :meth:`choose`."""
        return {name: self._effective[name] for name in names}

    def describe(self, effective: EffectiveInference) -> EffectiveInference:
        """``effective`` with what the library decided."""
        ran = self.ran("preset", "checkpoint_profile", "fusion", "fusion_iou", "score", "iou", "notes")
        return replace(effective, **{**ran, "notes": tuple(ran["notes"])})


__all__ = ("COCO_CLASSES", "Balanced", "Fit")
