"""Detection accuracy as ``folo val`` measures it (docs/METRICS.md), in NumPy, for models that run outside the program."""

from __future__ import annotations

from typing import Any, Dict, List, NamedTuple, Optional, Sequence, Tuple

import numpy as np

from ._select import Detections

IOU_THRESHOLDS = np.linspace(0.5, 0.95, 10)
_RECALLS = np.linspace(0.0, 1.0, 101)
_CONFIDENCES = (np.arange(1001, dtype=np.float32) / np.float32(1000)).astype(np.float32)
_MAX_PER_CLASS = 100  # COCO's `maxDets`.


class _Class(NamedTuple):
    """The measures of one class that has labels. The curves have one value per confidence."""

    ap: Any
    precision: Any
    recall: Any
    f1: Any


def _overlaps(boxes: Any, truths: Any) -> Any:
    """The IoU of every box with every truth, ``(boxes, truths)``."""
    a, b = boxes.astype(np.float64)[:, None], truths.astype(np.float64)[None]
    size = np.minimum(a[..., 2:], b[..., 2:]) - np.maximum(a[..., :2], b[..., :2])
    both = np.where((size > 0).all(axis=2), size.prod(axis=2), 0.0)
    union = (a[..., 2:] - a[..., :2]).prod(axis=2) + (b[..., 2:] - b[..., :2]).prod(axis=2) - both
    # Without an overlap the union may be zero.
    return np.where(both > 0, np.minimum(both / np.where(union > 0, union, 1.0), 1.0), 0.0)


def _match(overlaps: Any) -> Any:
    """Which boxes, best score first, find a truth at each IoU threshold. A truth is found once per threshold."""
    found = np.zeros((len(overlaps), len(IOU_THRESHOLDS)), bool)
    taken = np.zeros((overlaps.shape[1], len(IOU_THRESHOLDS)), bool)
    for i in np.flatnonzero(overlaps.max(axis=1, initial=0.0) >= IOU_THRESHOLDS[0]):
        near = np.flatnonzero(overlaps[i] >= IOU_THRESHOLDS[0])
        values = overlaps[i, near, None]
        free = np.where((values >= IOU_THRESHOLDS) & ~taken[near], values, -1.0)
        # Of equal overlaps the later truth wins, as in COCO's own evaluation.
        best = len(near) - 1 - free[::-1].argmax(axis=0)
        hit = free[best, np.arange(len(IOU_THRESHOLDS))] >= 0
        taken[near[best[hit]], hit] = True
        found[i] = hit
    return found


def _average_precision(found: Any, truths: int) -> Any:
    """The AP at each IoU threshold: precision over 101 recall points, from boxes sorted by score."""
    hits = found.cumsum(axis=0)
    precision = hits / (np.arange(1, len(found) + 1)[:, None] + np.finfo(np.float64).eps)
    envelope = np.maximum.accumulate(precision[::-1], axis=0)[::-1]
    result = np.zeros(found.shape[1])
    for t in range(found.shape[1]):
        at = np.searchsorted(hits[:, t] / truths, _RECALLS, side="left")
        result[t] = envelope[at[at < len(found)], t].sum() / len(_RECALLS)
    return result


def _last_max(values: Any) -> int:
    return len(values) - 1 - int(np.argmax(values[::-1]))


class Evaluator:
    """Collects the boxes of one image after another, then gives the metrics of all of them."""

    def __init__(self, classes: int) -> None:
        self.images = 0
        self._scores: List[List[Any]] = [[] for _ in range(classes)]
        self._found: List[List[Any]] = [[] for _ in range(classes)]
        self._truths = np.zeros(classes, np.int64)

    def add(self, detections: Detections, truths: Any, classes: Any) -> None:
        """Adds an image: its detections, and its labels as boxes ``(N, 4)`` in the same pixels with their class ids."""
        self.images += 1
        self._truths += np.bincount(classes, minlength=len(self._truths))
        order = np.argsort(-detections.scores, kind="stable")
        for c in np.unique(detections.classes):
            members = order[detections.classes[order] == c][:_MAX_PER_CLASS]
            self._scores[c].append(detections.scores[members])
            self._found[c].append(_match(_overlaps(detections.boxes[members], truths[classes == c])))

    def _measure(self, c: int) -> _Class:
        truths = int(self._truths[c])
        zeros = np.zeros(len(_CONFIDENCES))
        if not self._scores[c]:
            return _Class(np.zeros(len(IOU_THRESHOLDS)), zeros, zeros, zeros)
        scores, found = np.concatenate(self._scores[c]), np.concatenate(self._found[c])
        order = np.argsort(-scores, kind="stable")
        scores, found = scores[order], found[order]
        over = np.searchsorted(-scores, -_CONFIDENCES, side="right")
        hits = np.concatenate(([0], found[:, 0].cumsum()))[over]
        precision, recall = hits / np.maximum(over, 1), hits / truths
        both = precision + recall
        return _Class(
            _average_precision(found, truths), precision, recall, 2 * precision * recall / np.where(both > 0, both, 1.0),
        )

    def record(self, names: Sequence[str]) -> Dict[str, Any]:
        """The metrics under the names that ``folo val --json`` gives them."""
        measured = {c: self._measure(c) for c in np.flatnonzero(self._truths).tolist()}
        best, mean = _summary(measured)
        per_class = [
            {
                "class": c, "name": names[c], "map50": float(m.ap[0]), "map50_95": float(m.ap.mean()),
                "precision": float(m.precision[best]), "recall": float(m.recall[best]),
            }
            for c, m in measured.items()
        ]
        points = []
        for c, m in measured.items():
            at = _last_max(m.f1)
            points.append({
                "class": c, "name": names[c], **_operating_point(m, at), "truths": int(self._truths[c]),
                "preds": sum(map(len, self._scores[c])),
            })
        shared = _operating_point(mean, best) if mean is not None else {"best_conf": 0.0, "best_f1": 0.0, "precision": 0.0, "recall": 0.0}
        return {
            "images": self.images, "boxes": int(self._truths.sum()),
            "map50": float(mean.ap[0]) if mean is not None else 0.0,
            "map50_95": float(mean.ap.mean()) if mean is not None else 0.0,
            "precision": shared["precision"], "recall": shared["recall"], "best_f1_conf": shared["best_conf"],
            "thresholds": {
                "global": shared, "per_class": points,
                "macro_f1": sum(p["best_f1"] for p in points) / len(points) if points else 0.0,
            },
            "per_class": per_class,
        }


def _summary(measured: Dict[int, _Class]) -> Tuple[int, Optional[_Class]]:
    """The confidence with the best F1 over all classes, as an index, and the mean of the classes."""
    if not measured:
        return 0, None
    mean = _Class(*(np.mean(values, axis=0) for values in zip(*measured.values())))
    return _last_max(mean.f1), mean


def _operating_point(measures: _Class, at: int) -> Dict[str, float]:
    return {
        "best_conf": float(_CONFIDENCES[at]), "best_f1": float(measures.f1[at]),
        "precision": float(measures.precision[at]), "recall": float(measures.recall[at]),
    }


__all__ = ("Evaluator", "IOU_THRESHOLDS")
