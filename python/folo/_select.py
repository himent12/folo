"""From the output of an exported detector to its final boxes, in NumPy, with the rules of FOLO's own ``fast`` preset.

They are those of ``crates/folo-vision`` (``nms``, ``decode``): keep scores over ``conf``, then greedy suppression per class,
or the best rows for a one-to-one head.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any, List, NamedTuple, Optional, Sequence, Tuple

import numpy as np

MAX_CANDIDATES = 30_000


class Rules(NamedTuple):
    """How boxes are chosen. ``conf`` is one number, or one per class."""

    conf: Any
    iou: float
    max_det: int
    multi_label: bool = False
    inclusive: bool = False

    def passes(self, scores: Any, classes: Any) -> Any:
        """Which scores are over the threshold of their class. Both are 32-bit, as in the native library."""
        limit = np.asarray(self.conf, np.float32)
        limit = limit if limit.ndim == 0 else limit[classes]
        return scores >= limit if self.inclusive else scores > limit


class Detections(NamedTuple):
    """Boxes ``(N, 4)`` in canvas pixels with their scores and class ids, best first."""

    boxes: Any
    scores: Any
    classes: Any


def _usable(scores: Any) -> Tuple[Any, Any]:
    """The scores, and the best one of each row. One that is no number, from a broken graph, does not hide the others."""
    best = scores.max(axis=1, initial=-np.inf)
    if np.isnan(best).any():
        scores = np.where(np.isnan(scores), np.float32(-np.inf), scores)
        best = scores.max(axis=1, initial=-np.inf)
    return scores, best


def _pick(scores: Any, best: Any, rules: Rules) -> Tuple[Any, Any]:
    """The row and class of every candidate, in the order of the rows."""
    count = scores.shape[1]
    if rules.multi_label:
        return np.nonzero(rules.passes(scores, np.broadcast_to(np.arange(count), scores.shape)))
    # Only rows that can pass are searched for their best class.
    lowest = np.float32(np.min(rules.conf))
    rows = np.flatnonzero(best >= lowest)
    classes = scores[rows].argmax(axis=1) if count else rows
    keep = rules.passes(scores[rows, classes], classes)
    return rows[keep], classes[keep]


def _suppress(boxes: Any, limit: float, most: int) -> Any:
    """Greedy suppression of one class. ``boxes`` are sorted by score. Returns the positions that stay."""
    x1, y1, x2, y2 = boxes.T
    areas = np.maximum(x2 - x1, 0) * np.maximum(y2 - y1, 0)
    kept: List[Any] = []
    alive = np.arange(len(boxes))
    threshold, zero = np.float32(limit), np.float32(0)
    while alive.size and len(kept) < most:
        best, rest = alive[0], alive[1:]
        kept.append(best)
        width = np.maximum(np.minimum(x2[best], x2[rest]) - np.maximum(x1[best], x1[rest]), zero)
        height = np.maximum(np.minimum(y2[best], y2[rest]) - np.maximum(y1[best], y1[rest]), zero)
        both = width * height
        union = areas[best] + areas[rest] - both
        # Written without a division, which an empty box would make 0 / 0.
        with np.errstate(divide="ignore", invalid="ignore"):
            overlap = np.where(union > 0, both / union, zero)
        alive = rest[~(overlap > threshold)]
    return np.array(kept, np.intp)


def suppress(boxes: Any, scores: Any, rules: Rules) -> Detections:
    """The final boxes of one image from decoded ``boxes`` ``(A, 4)`` and ``scores`` ``(A, classes)``."""
    scores, best = _usable(scores)
    rows, classes = _pick(scores, best, rules)
    values = scores[rows, classes]
    if len(rows) > MAX_CANDIDATES:
        most = np.sort(np.argsort(-values, kind="stable")[:MAX_CANDIDATES])
        rows, classes, values = rows[most], classes[most], values[most]
    order = np.argsort(-values, kind="stable")
    rows, classes, values = rows[order], classes[order], values[order]
    corners = boxes[rows]
    keep = [
        members[_suppress(corners[members], rules.iou, rules.max_det)]
        for c in np.unique(classes) for members in (np.flatnonzero(classes == c),)
    ]
    chosen = np.sort(np.concatenate(keep))[: rules.max_det] if keep else np.empty(0, np.intp)
    return Detections(corners[chosen], values[chosen], classes[chosen])


def take_best(boxes: Any, scores: Any, rules: Rules) -> Detections:
    """The final boxes of a one-to-one head from its decoded outputs: the best places, without suppression."""
    most = min(rules.max_det, len(boxes))
    scores, best = _usable(scores)
    rows = np.argsort(-best, kind="stable")[:most]
    if rules.multi_label:
        places, classes = np.divmod(np.argsort(-scores[rows].ravel(), kind="stable")[:most], max(1, scores.shape[1]))
        rows = rows[places]
    else:
        classes = scores[rows].argmax(axis=1) if scores.shape[1] else rows[:0]
    values = scores[rows[: len(classes)], classes]
    keep = np.flatnonzero(rules.passes(values, classes))
    return Detections(boxes[rows[keep]], values[keep], classes[keep])


def take_rows(rows: Any, rules: Rules) -> Detections:
    """The final boxes of a one-to-one head, whose graph gives ``x1 y1 x2 y2 score class`` rows already.

    The graph picks the best pairs of place and class. It does not say which rows are from one place, but those have the very
    same corners and different classes. So for one label per box, only the best class counts for each set of corners.
    """
    scores, classes = rows[:, 4].astype(np.float32), rows[:, 5].astype(np.intp)
    keep = np.argsort(-scores, kind="stable")
    if not rules.multi_label and len(keep):
        _, first, group = np.unique(rows[keep, :4], axis=0, return_index=True, return_inverse=True)
        keep = keep[classes[keep] == classes[keep][first[group.reshape(-1)]]]
    # Last, as in `take_best`: a box whose best class is under its threshold does not become one of its second class.
    keep = keep[: rules.max_det]
    keep = keep[rules.passes(scores[keep], classes[keep])]
    return Detections(rows[keep, :4].astype(np.float32), scores[keep], classes[keep])


@lru_cache(maxsize=16)
def _anchors(height: int, width: int, strides: Tuple[int, ...]) -> Tuple[Any, Any]:
    """The centre of every anchor in canvas pixels, and its stride."""
    points, scales = [], []
    for stride in strides:
        h, w = -(-height // stride), -(-width // stride)
        y, x = np.mgrid[0:h, 0:w].astype(np.float32) + 0.5
        points.append(np.stack((x.ravel(), y.ravel()), axis=1) * stride)
        scales.append(np.full((h * w, 1), stride, np.float32))
    return np.concatenate(points), np.concatenate(scales)


def _sigmoid(x: Any) -> Any:
    return 1 / (1 + np.exp(-np.clip(x, -88, 88)))


#: How much the localization score of a model counts in its scores, as in ``crates/folo-vision/src/model/v2/iou.rs``.
IOU_ALPHA = 0.5


def decode(
    sides: Any, logits: Any, quality: Optional[Any], size: Tuple[int, int], strides: Sequence[int], margin: int = 0,
) -> Tuple[Any, Any]:
    """Boxes ``(B, A, 4)`` and scores ``(B, A, classes)`` from the raw head outputs of a ``(height, width)`` canvas.

    ``sides`` is ``(B, 4 * bins, A)``: how far each side of a box is from its anchor, as a distribution over bins.
    ``quality`` is the localization score that some models have. Others were trained on boxes that are ``margin`` pixels larger
    on every side, which comes off again here.
    """
    points, scale = _anchors(*size, tuple(strides))
    batch, channels, count = sides.shape
    bins = sides.reshape(batch, 4, channels // 4, count).astype(np.float32)
    weights = np.exp(bins - bins.max(axis=2, keepdims=True))
    steps = np.arange(channels // 4, dtype=np.float32)[None, None, :, None]
    away = ((weights * steps).sum(axis=2) / weights.sum(axis=2)).transpose(0, 2, 1) * scale
    low, high = points - away[..., :2], points + away[..., 2:]
    if margin:  # At least half a pixel of a small box stays.
        inset = np.clip((high - low - np.float32(0.5)) * np.float32(0.5), 0, np.float32(margin))
        low, high = low + inset, high - inset
    boxes = np.concatenate((low, high), axis=2)
    scores = _sigmoid(logits.astype(np.float32)).transpose(0, 2, 1)
    if quality is not None:
        quality = _sigmoid(quality.astype(np.float32)).reshape(batch, count, 1)
        scores = np.sqrt(scores * quality)  # That is scores ** (1 - IOU_ALPHA) * quality ** IOU_ALPHA.
    return boxes, scores


__all__ = ("IOU_ALPHA", "Detections", "Rules", "decode", "suppress", "take_best", "take_rows")
