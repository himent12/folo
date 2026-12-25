"""Multi-model Weighted Boxes Fusion (WBF) ensemble for COCO JSON and `folo predict` JSONL.

Implements exact Weighted Boxes Fusion (Solovyev et al., 2021) across `M >= 1`
teacher prediction files in either:
- COCO results JSON (`[{"image_id": int, "category_id": int, "bbox": [x, y, w, h],
  "score": float}, ...]`), or
- `folo predict --json` JSONL (`{"event": "prediction", "file": ..., "image": {"width": W,
  "height": H}, "boxes": [{"class": c, "name": ..., "x1": ..., "y1": ..., "x2": ...,
  "y2": ..., "score": ...}]}`).

Features:
- Pure Python core + optional NumPy vectorized IoU fast path (zero ML library deps).
- Configurable per-model positive weights, IoU clustering threshold, low-score box
  skip threshold, confidence aggregation (`avg`, `max`, `box_and_model_avg`), and
  minimum distinct participating model count (`--min-models`).
- Strict input validation rejecting non-finite coordinates/scores, non-positive
  box widths/heights, and out-of-range scores.
- Optional fail-closed `val2017` leakage guard reusing `make_pseudo_dataset.py`.
- Deterministic sorted COCO JSON or JSONL output written atomically.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time
from typing import Any, Sequence

try:
    import numpy as _np
except ImportError:  # pragma: no cover - optional fast path
    _np = None

try:
    from make_pseudo_dataset import load_forbidden_set
except ImportError:  # pragma: no cover - package import fallback
    from bench.distill.make_pseudo_dataset import load_forbidden_set

try:
    import wbf_jsonl as _wbf_jsonl
except ImportError:  # pragma: no cover - package import fallback
    from bench.distill import wbf_jsonl as _wbf_jsonl

INPUT_FORMATS = _wbf_jsonl.INPUT_FORMATS
detect_input_format = _wbf_jsonl.detect_input_format
resolve_input_format = _wbf_jsonl.resolve_input_format
load_jsonl_predictions = _wbf_jsonl.load_jsonl_predictions
write_jsonl_atomic = _wbf_jsonl.write_jsonl_atomic

CONF_TYPES = ("avg", "max", "box_and_model_avg")
_NUMPY_GROUP_THRESHOLD = 24


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _to_finite_float(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a finite number, got {value!r}")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{label} must be finite, got {value!r}")
    return out


def parse_weights(raw: str | None, num_models: int) -> list[float]:
    """Parse optional comma-separated `--weights` string into positive finite floats."""
    if num_models < 1:
        raise ValueError(f"At least 1 model input is required, got {num_models}")
    if raw is None:
        return [1.0] * num_models
    parts = [p.strip() for p in raw.split(",")]
    if len(parts) != num_models or any(not p for p in parts):
        raise ValueError(
            f"--weights must supply {num_models} comma-separated positive numbers, got {raw!r}"
        )
    weights: list[float] = []
    for idx, token in enumerate(parts):
        try:
            val = float(token)
        except ValueError as exc:
            raise ValueError(f"Invalid weight at index {idx}: {token!r}") from exc
        if not math.isfinite(val) or val <= 0.0:
            raise ValueError(f"Weight at index {idx} must be finite and > 0, got {val!r}")
        weights.append(val)
    return weights


def validate_weights(weights: Sequence[float] | None, num_models: int) -> list[float]:
    """Validate per-model weights (defaulting to uniform 1.0)."""
    if num_models < 1:
        raise ValueError(f"At least 1 model input is required, got {num_models}")
    if weights is None:
        return [1.0] * num_models
    if len(weights) != num_models:
        raise ValueError(f"Expected {num_models} model weights, got {len(weights)}")
    out: list[float] = []
    for idx, w in enumerate(weights):
        val = _to_finite_float(w, f"weight[{idx}]")
        if val <= 0.0:
            raise ValueError(f"weight[{idx}] must be > 0, got {val}")
        out.append(val)
    return out


def load_coco_results(path: Path) -> list[dict[str, Any]]:
    """Load a standard COCO results JSON list from disk."""
    raw = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(raw, list):
        raise ValueError(f"COCO results file {path} must contain a JSON list")
    return raw


def write_json_atomic(path: Path, payload: Any) -> None:
    """Write JSON atomically (temp file in target directory + os.replace)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(payload, separators=(",", ":"), allow_nan=False) + "\n"
    fd, tmp_name = tempfile.mkstemp(
        dir=str(path.parent),
        prefix=f".{path.name}.",
        suffix=".tmp",
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(serialized)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        try:
            tmp_path.unlink()
        except OSError:
            pass
        raise


def _cluster_final_score(
    *,
    conf_type: str,
    sum_ws: float,
    sum_w: float,
    max_ws: float,
    num_boxes: int,
    num_models: int,
    models: set[int],
    weights: list[float],
    total_weight: float,
    max_weight: float,
) -> float:
    """Compute final fused cluster confidence per WBF `conf_type`.

    - `avg`: `(sum(w_i * s_i) / num_boxes) * min(num_models, num_boxes) / sum(all_weights)`.
      Matches Solovyev et al.'s WBF box-count correction so > `num_models` boxes in
      a cluster cannot inflate confidence beyond the mean weighted score.
    - `max`: `max(w_i * s_i) / max(all_weights)`, preserving per-model weights.
    - `box_and_model_avg`: `(sum(w_i * s_i) / sum(w_i)) * (sum(distinct_model_weights) / sum(all_weights))`,
      averaging per-box score while weighting consensus strictly by distinct models.
    """
    if conf_type == "avg":
        raw = (sum_ws / num_boxes) * min(num_models, num_boxes) / total_weight
    elif conf_type == "max":
        raw = max_ws / max_weight
    elif conf_type == "box_and_model_avg":
        distinct_weight = sum(weights[m] for m in models)
        raw = (sum_ws / sum_w) * (distinct_weight / total_weight)
    else:  # pragma: no cover - validated upfront
        raise ValueError(f"Unsupported conf_type: {conf_type!r}")
    if raw < 0.0:
        return 0.0
    if raw > 1.0:
        return 1.0
    return raw


def _fuse_group_python(
    candidates: list[tuple[float, float, int, float, float, float, float, float, int]],
    iou_thr: float,
) -> list[tuple[float, float, float, float, float, float, float, int, set[int]]]:
    """Pure-Python WBF clustering for one (image_id, category_id) group.

    Returns per-cluster tuples:
    `(cx1, cy1, cx2, cy2, sum_ws, sum_w, max_ws, num_boxes, models)`.
    """
    # Parallel lists keep the hot inner loop free of per-cluster attribute lookups.
    c_x1: list[float] = []
    c_y1: list[float] = []
    c_x2: list[float] = []
    c_y2: list[float] = []
    c_area: list[float] = []
    c_sum_ws: list[float] = []
    c_sum_w: list[float] = []
    c_sum_ws_x1: list[float] = []
    c_sum_ws_y1: list[float] = []
    c_sum_ws_x2: list[float] = []
    c_sum_ws_y2: list[float] = []
    c_sum_w_x1: list[float] = []
    c_sum_w_y1: list[float] = []
    c_sum_w_x2: list[float] = []
    c_sum_w_y2: list[float] = []
    c_max_ws: list[float] = []
    c_count: list[int] = []
    c_models: list[set[int]] = []

    for ws, _score, model_idx, x1, y1, x2, y2, weight, _orig_idx in candidates:
        area = (x2 - x1) * (y2 - y1)
        best_idx = -1
        best_iou = -1.0

        for idx in range(len(c_x1)):
            ix1 = x1 if x1 > c_x1[idx] else c_x1[idx]
            iy1 = y1 if y1 > c_y1[idx] else c_y1[idx]
            ix2 = x2 if x2 < c_x2[idx] else c_x2[idx]
            iy2 = y2 if y2 < c_y2[idx] else c_y2[idx]
            iw = ix2 - ix1
            if iw <= 0.0:
                continue
            ih = iy2 - iy1
            if ih <= 0.0:
                continue
            inter = iw * ih
            union = area + c_area[idx] - inter
            iou = (inter / union) if union > 0.0 else 0.0
            # Strict `>` breaks exact IoU ties deterministically in favor of
            # the earliest-created (highest-seed-score) cluster.
            if iou >= iou_thr and iou > best_iou:
                best_iou = iou
                best_idx = idx

        if best_idx < 0:
            c_x1.append(x1)
            c_y1.append(y1)
            c_x2.append(x2)
            c_y2.append(y2)
            c_area.append(area)
            c_sum_ws.append(ws)
            c_sum_w.append(weight)
            c_sum_ws_x1.append(ws * x1)
            c_sum_ws_y1.append(ws * y1)
            c_sum_ws_x2.append(ws * x2)
            c_sum_ws_y2.append(ws * y2)
            c_sum_w_x1.append(weight * x1)
            c_sum_w_y1.append(weight * y1)
            c_sum_w_x2.append(weight * x2)
            c_sum_w_y2.append(weight * y2)
            c_max_ws.append(ws)
            c_count.append(1)
            c_models.append({model_idx})
        else:
            new_ws = c_sum_ws[best_idx] + ws
            new_w = c_sum_w[best_idx] + weight
            sws_x1 = c_sum_ws_x1[best_idx] + ws * x1
            sws_y1 = c_sum_ws_y1[best_idx] + ws * y1
            sws_x2 = c_sum_ws_x2[best_idx] + ws * x2
            sws_y2 = c_sum_ws_y2[best_idx] + ws * y2
            sw_x1 = c_sum_w_x1[best_idx] + weight * x1
            sw_y1 = c_sum_w_y1[best_idx] + weight * y1
            sw_x2 = c_sum_w_x2[best_idx] + weight * x2
            sw_y2 = c_sum_w_y2[best_idx] + weight * y2

            c_sum_ws[best_idx] = new_ws
            c_sum_w[best_idx] = new_w
            c_sum_ws_x1[best_idx] = sws_x1
            c_sum_ws_y1[best_idx] = sws_y1
            c_sum_ws_x2[best_idx] = sws_x2
            c_sum_ws_y2[best_idx] = sws_y2
            c_sum_w_x1[best_idx] = sw_x1
            c_sum_w_y1[best_idx] = sw_y1
            c_sum_w_x2[best_idx] = sw_x2
            c_sum_w_y2[best_idx] = sw_y2
            if ws > c_max_ws[best_idx]:
                c_max_ws[best_idx] = ws
            c_count[best_idx] += 1
            c_models[best_idx].add(model_idx)

            if new_ws > 0.0:
                nx1 = sws_x1 / new_ws
                ny1 = sws_y1 / new_ws
                nx2 = sws_x2 / new_ws
                ny2 = sws_y2 / new_ws
            else:
                nx1 = sw_x1 / new_w
                ny1 = sw_y1 / new_w
                nx2 = sw_x2 / new_w
                ny2 = sw_y2 / new_w

            c_x1[best_idx] = nx1
            c_y1[best_idx] = ny1
            c_x2[best_idx] = nx2
            c_y2[best_idx] = ny2
            c_area[best_idx] = (nx2 - nx1) * (ny2 - ny1)

    return [
        (
            c_x1[i],
            c_y1[i],
            c_x2[i],
            c_y2[i],
            c_sum_ws[i],
            c_sum_w[i],
            c_max_ws[i],
            c_count[i],
            c_models[i],
        )
        for i in range(len(c_x1))
    ]


def _fuse_group_numpy(
    candidates: list[tuple[float, float, int, float, float, float, float, float, int]],
    iou_thr: float,
) -> list[tuple[float, float, float, float, float, float, float, int, set[int]]]:
    """NumPy-accelerated WBF clustering matching `_fuse_group_python` in float64."""
    assert _np is not None
    n = len(candidates)
    c_x1 = _np.empty(n, dtype=_np.float64)
    c_y1 = _np.empty(n, dtype=_np.float64)
    c_x2 = _np.empty(n, dtype=_np.float64)
    c_y2 = _np.empty(n, dtype=_np.float64)
    c_area = _np.empty(n, dtype=_np.float64)

    c_sum_ws: list[float] = []
    c_sum_w: list[float] = []
    c_sum_ws_x1: list[float] = []
    c_sum_ws_y1: list[float] = []
    c_sum_ws_x2: list[float] = []
    c_sum_ws_y2: list[float] = []
    c_sum_w_x1: list[float] = []
    c_sum_w_y1: list[float] = []
    c_sum_w_x2: list[float] = []
    c_sum_w_y2: list[float] = []
    c_max_ws: list[float] = []
    c_count: list[int] = []
    c_models: list[set[int]] = []
    n_clusters = 0

    for ws, _score, model_idx, x1, y1, x2, y2, weight, _orig_idx in candidates:
        area = (x2 - x1) * (y2 - y1)
        best_idx = -1

        if n_clusters > 0:
            ix1 = _np.maximum(x1, c_x1[:n_clusters])
            iy1 = _np.maximum(y1, c_y1[:n_clusters])
            ix2 = _np.minimum(x2, c_x2[:n_clusters])
            iy2 = _np.minimum(y2, c_y2[:n_clusters])
            iw = _np.maximum(0.0, ix2 - ix1)
            ih = _np.maximum(0.0, iy2 - iy1)
            inter = iw * ih
            union = area + c_area[:n_clusters] - inter
            ious = _np.divide(inter, union, out=_np.zeros_like(inter), where=union > 0.0)
            # `argmax` returns the smallest index on exact ties, matching `_fuse_group_python`.
            cand_idx = int(_np.argmax(ious))
            if float(ious[cand_idx]) >= iou_thr:
                best_idx = cand_idx

        if best_idx < 0:
            c_x1[n_clusters] = x1
            c_y1[n_clusters] = y1
            c_x2[n_clusters] = x2
            c_y2[n_clusters] = y2
            c_area[n_clusters] = area
            n_clusters += 1
            c_sum_ws.append(ws)
            c_sum_w.append(weight)
            c_sum_ws_x1.append(ws * x1)
            c_sum_ws_y1.append(ws * y1)
            c_sum_ws_x2.append(ws * x2)
            c_sum_ws_y2.append(ws * y2)
            c_sum_w_x1.append(weight * x1)
            c_sum_w_y1.append(weight * y1)
            c_sum_w_x2.append(weight * x2)
            c_sum_w_y2.append(weight * y2)
            c_max_ws.append(ws)
            c_count.append(1)
            c_models.append({model_idx})
        else:
            new_ws = c_sum_ws[best_idx] + ws
            new_w = c_sum_w[best_idx] + weight
            sws_x1 = c_sum_ws_x1[best_idx] + ws * x1
            sws_y1 = c_sum_ws_y1[best_idx] + ws * y1
            sws_x2 = c_sum_ws_x2[best_idx] + ws * x2
            sws_y2 = c_sum_ws_y2[best_idx] + ws * y2
            sw_x1 = c_sum_w_x1[best_idx] + weight * x1
            sw_y1 = c_sum_w_y1[best_idx] + weight * y1
            sw_x2 = c_sum_w_x2[best_idx] + weight * x2
            sw_y2 = c_sum_w_y2[best_idx] + weight * y2

            c_sum_ws[best_idx] = new_ws
            c_sum_w[best_idx] = new_w
            c_sum_ws_x1[best_idx] = sws_x1
            c_sum_ws_y1[best_idx] = sws_y1
            c_sum_ws_x2[best_idx] = sws_x2
            c_sum_ws_y2[best_idx] = sws_y2
            c_sum_w_x1[best_idx] = sw_x1
            c_sum_w_y1[best_idx] = sw_y1
            c_sum_w_x2[best_idx] = sw_x2
            c_sum_w_y2[best_idx] = sw_y2
            if ws > c_max_ws[best_idx]:
                c_max_ws[best_idx] = ws
            c_count[best_idx] += 1
            c_models[best_idx].add(model_idx)

            if new_ws > 0.0:
                nx1 = sws_x1 / new_ws
                ny1 = sws_y1 / new_ws
                nx2 = sws_x2 / new_ws
                ny2 = sws_y2 / new_ws
            else:
                nx1 = sw_x1 / new_w
                ny1 = sw_y1 / new_w
                nx2 = sw_x2 / new_w
                ny2 = sw_y2 / new_w

            c_x1[best_idx] = nx1
            c_y1[best_idx] = ny1
            c_x2[best_idx] = nx2
            c_y2[best_idx] = ny2
            c_area[best_idx] = (nx2 - nx1) * (ny2 - ny1)

    return [
        (
            float(c_x1[i]),
            float(c_y1[i]),
            float(c_x2[i]),
            float(c_y2[i]),
            c_sum_ws[i],
            c_sum_w[i],
            c_max_ws[i],
            c_count[i],
            c_models[i],
        )
        for i in range(n_clusters)
    ]


@dataclass(frozen=True)
class _WbfParams:
    num_models: int
    weights: list[float]
    total_weight: float
    max_weight: float
    iou_thr: float
    skip_box_thr: float
    conf_type: str
    min_models: int
    val_guard_requested: bool
    val_ids: set[int]
    val_stems: set[str]


def _fuse_grouped_candidates(
    grouped: dict[tuple[Any, int], list[tuple[float, float, int, float, float, float, float, float, int]]],
    params: _WbfParams,
    *,
    use_numpy: bool | None,
) -> tuple[list[tuple[Any, int, float, float, float, float, float]], dict[str, Any]]:
    """Run exact WBF clustering over `(image_key, class_id)` candidate groups."""
    fused_items: list[tuple[Any, int, float, float, float, float, float]] = []
    total_clusters = multi_model_clusters = dropped_min_models = 0
    consensus_boxes = full_consensus_boxes = total_distinct_models_sum = 0
    used_numpy = False

    for img_key, cls_id in sorted(grouped):
        candidates = grouped[(img_key, cls_id)]
        candidates.sort(key=lambda c: (-c[0], -c[1], c[2], c[3], c[4], c[5], c[6], c[8]))
        run_numpy = (
            use_numpy is True
            or (use_numpy is None and _np is not None and len(candidates) >= _NUMPY_GROUP_THRESHOLD)
        )
        if run_numpy:
            used_numpy = True
            clusters = _fuse_group_numpy(candidates, params.iou_thr)
        else:
            clusters = _fuse_group_python(candidates, params.iou_thr)

        for cx1, cy1, cx2, cy2, sum_ws, sum_w, max_ws, num_boxes, models in clusters:
            total_clusters += 1
            n_distinct = len(models)
            if n_distinct >= 2:
                multi_model_clusters += 1
            if n_distinct < params.min_models:
                dropped_min_models += 1
                continue
            final_score = _cluster_final_score(
                conf_type=params.conf_type, sum_ws=sum_ws, sum_w=sum_w, max_ws=max_ws,
                num_boxes=num_boxes, num_models=params.num_models, models=models,
                weights=params.weights, total_weight=params.total_weight, max_weight=params.max_weight,
            )
            if n_distinct >= 2:
                consensus_boxes += 1
            if n_distinct == params.num_models:
                full_consensus_boxes += 1
            total_distinct_models_sum += n_distinct
            fused_items.append((img_key, cls_id, cx1, cy1, cx2, cy2, final_score))

    stats = {
        "total_clusters": total_clusters,
        "multi_model_clusters": multi_model_clusters,
        "dropped_min_models": dropped_min_models,
        "consensus_boxes": consensus_boxes,
        "full_consensus_boxes": full_consensus_boxes,
        "total_distinct_models_sum": total_distinct_models_sum,
        "used_numpy": used_numpy,
    }
    return fused_items, stats


def _validate_wbf_params(
    *, num_models: int, weights: Sequence[float] | None, iou_thr: float, skip_box_thr: float,
    conf_type: str, min_models: int, val_annotations: Path | None, val_images_dir: Path | None,
    forbidden_ids_path: Path | None, exclude_val: bool, use_numpy: bool | None,
) -> _WbfParams:
    """Validate shared WBF hyperparameters and load optional fail-closed val2017 guard."""
    model_weights = validate_weights(weights, num_models)
    total_weight, max_weight = sum(model_weights), max(model_weights)
    if not math.isfinite(total_weight) or total_weight <= 0.0:
        raise ValueError(f"Sum of model weights must be finite and > 0, got {total_weight}")
    iou_thr_f = _to_finite_float(iou_thr, "iou_thr")
    if not (0.0 < iou_thr_f <= 1.0):
        raise ValueError(f"--iou-thr must be finite in (0, 1], got {iou_thr_f}")
    skip_thr_f = _to_finite_float(skip_box_thr, "skip_box_thr")
    if not (0.0 <= skip_thr_f <= 1.0):
        raise ValueError(f"--skip-box-thr must be finite in [0, 1], got {skip_thr_f}")
    if conf_type not in CONF_TYPES:
        raise ValueError(f"--conf-type must be one of {CONF_TYPES}, got {conf_type!r}")
    if not _is_strict_int(min_models) or min_models < 1 or min_models > num_models:
        raise ValueError(f"--min-models must be an integer in [1, {num_models}], got {min_models!r}")
    if use_numpy is True and _np is None:
        raise RuntimeError("NumPy fast path requested (use_numpy=True) but numpy is not installed")

    val_guard_requested = any(p is not None for p in (val_annotations, val_images_dir, forbidden_ids_path))
    if exclude_val and not val_guard_requested:
        raise ValueError("--exclude-val requires --val-annotations, --val-images-dir, or --forbidden-ids")
    val_ids: set[int] = set()
    val_stems: set[str] = set()
    if val_guard_requested:
        val_ids, val_stems = load_forbidden_set(val_annotations, val_images_dir, forbidden_ids_path)
        if not (val_ids or val_stems):
            raise ValueError("Validation leakage guard is empty: provided validation reference contained no images")
    return _WbfParams(
        num_models=num_models, weights=model_weights, total_weight=total_weight, max_weight=max_weight,
        iou_thr=iou_thr_f, skip_box_thr=skip_thr_f, conf_type=conf_type, min_models=min_models,
        val_guard_requested=val_guard_requested, val_ids=val_ids, val_stems=val_stems,
    )


def _build_summary(
    *,
    fmt: str,
    params: _WbfParams,
    stats: dict[str, Any],
    input_boxes_per_model: list[int],
    kept_boxes_per_model: list[int],
    skipped_low_score: int,
    fused_count: int,
    images_out: int,
    val_overlap_images: int,
    val_overlap_boxes: int,
    elapsed: float,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    total_clusters = stats["total_clusters"]
    multi_model_clusters = stats["multi_model_clusters"]
    consensus_boxes = stats["consensus_boxes"]
    consensus_rate = (multi_model_clusters / total_clusters) if total_clusters > 0 else 0.0
    fused_consensus_rate = (consensus_boxes / fused_count) if fused_count > 0 else 0.0
    mean_models_per_box = (
        stats["total_distinct_models_sum"] / fused_count if fused_count > 0 else 0.0
    )
    summary: dict[str, Any] = {
        "format": fmt,
        "num_models": params.num_models,
        "weights": params.weights,
        "iou_thr": params.iou_thr,
        "skip_box_thr": params.skip_box_thr,
        "conf_type": params.conf_type,
        "min_models": params.min_models,
        "backend": "numpy" if stats["used_numpy"] else "python",
        "input_boxes_per_model": input_boxes_per_model,
        "kept_boxes_per_model": kept_boxes_per_model,
        "total_input_boxes": sum(input_boxes_per_model),
        "total_kept_input_boxes": sum(kept_boxes_per_model),
        "skipped_low_score_boxes": skipped_low_score,
        "total_clusters": total_clusters,
        "multi_model_clusters": multi_model_clusters,
        "dropped_min_models": stats["dropped_min_models"],
        "fused_boxes": fused_count,
        "images": images_out,
        "consensus_boxes": consensus_boxes,
        "full_consensus_boxes": stats["full_consensus_boxes"],
        "consensus_rate": round(consensus_rate, 6),
        "fused_consensus_rate": round(fused_consensus_rate, 6),
        "mean_models_per_box": round(mean_models_per_box, 6),
        "val_guard_enabled": params.val_guard_requested,
        "val_guard_entries": len(params.val_ids) + len(params.val_stems),
        "val_overlap_images": val_overlap_images,
        "val_overlap_boxes": val_overlap_boxes,
        "elapsed_seconds": round(elapsed, 4),
        "output": None,
    }
    if extra:
        summary.update(extra)
    return summary


def fuse_detections(
    model_detections: Sequence[Sequence[dict[str, Any]]],
    *,
    weights: Sequence[float] | None = None,
    iou_thr: float = 0.55,
    skip_box_thr: float = 0.05,
    conf_type: str = "avg",
    min_models: int = 1,
    val_annotations: Path | None = None,
    val_images_dir: Path | None = None,
    forbidden_ids_path: Path | None = None,
    exclude_val: bool = False,
    use_numpy: bool | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run exact multi-model Weighted Boxes Fusion over COCO detection lists."""
    t0 = time.monotonic()
    params = _validate_wbf_params(
        num_models=len(model_detections),
        weights=weights,
        iou_thr=iou_thr,
        skip_box_thr=skip_box_thr,
        conf_type=conf_type,
        min_models=min_models,
        val_annotations=val_annotations,
        val_images_dir=val_images_dir,
        forbidden_ids_path=forbidden_ids_path,
        exclude_val=exclude_val,
        use_numpy=use_numpy,
    )

    grouped: dict[
        tuple[int, int],
        list[tuple[float, float, int, float, float, float, float, float, int]],
    ] = defaultdict(list)

    input_boxes_per_model: list[int] = []
    kept_boxes_per_model: list[int] = []
    skipped_low_score = 0
    val_overlap_image_ids: set[int] = set()
    val_overlap_boxes = 0

    for model_idx, dets in enumerate(model_detections):
        weight = params.weights[model_idx]
        input_boxes_per_model.append(len(dets))
        kept_here = 0

        for det_idx, d in enumerate(dets):
            if not isinstance(d, dict):
                raise ValueError(
                    f"Model {model_idx} detection[{det_idx}] must be a dict, got {type(d).__name__}"
                )
            for key in ("image_id", "category_id", "bbox", "score"):
                if key not in d:
                    raise ValueError(
                        f"Model {model_idx} detection[{det_idx}] missing required key {key!r}"
                    )

            raw_img_id = d["image_id"]
            if not _is_strict_int(raw_img_id):
                raise ValueError(
                    f"Model {model_idx} detection[{det_idx}] image_id must be an int, got {raw_img_id!r}"
                )
            raw_cat_id = d["category_id"]
            if not _is_strict_int(raw_cat_id):
                raise ValueError(
                    f"Model {model_idx} detection[{det_idx}] category_id must be an int, got {raw_cat_id!r}"
                )

            score = _to_finite_float(d["score"], f"model[{model_idx}].det[{det_idx}].score")
            if score < 0.0 or score > 1.0:
                raise ValueError(
                    f"Model {model_idx} detection[{det_idx}] score must be in [0, 1], got {score}"
                )

            bbox = d["bbox"]
            if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
                raise ValueError(
                    f"Model {model_idx} detection[{det_idx}] bbox must be a 4-element list [x,y,w,h], got {bbox!r}"
                )
            x = _to_finite_float(bbox[0], f"model[{model_idx}].det[{det_idx}].bbox[0]")
            y = _to_finite_float(bbox[1], f"model[{model_idx}].det[{det_idx}].bbox[1]")
            bw = _to_finite_float(bbox[2], f"model[{model_idx}].det[{det_idx}].bbox[2]")
            bh = _to_finite_float(bbox[3], f"model[{model_idx}].det[{det_idx}].bbox[3]")
            if bw <= 0.0 or bh <= 0.0:
                raise ValueError(
                    f"Model {model_idx} detection[{det_idx}] bbox width and height must be > 0, got ({bw}, {bh})"
                )
            x2 = x + bw
            y2 = y + bh
            if not (math.isfinite(x2) and math.isfinite(y2) and math.isfinite(bw * bh)):
                raise ValueError(
                    f"Model {model_idx} detection[{det_idx}] bbox corners or area overflow float64: {bbox!r}"
                )
            if x2 <= x or y2 <= y:
                raise ValueError(
                    f"Model {model_idx} detection[{det_idx}] bbox width/height absorbed in float64: {bbox!r}"
                )

            if params.val_guard_requested:
                is_val = (
                    raw_img_id in params.val_ids
                    or str(raw_img_id) in params.val_stems
                    or (raw_img_id >= 0 and f"{raw_img_id:012d}" in params.val_stems)
                )
                if is_val:
                    val_overlap_image_ids.add(raw_img_id)
                    val_overlap_boxes += 1
                    continue

            if score < params.skip_box_thr:
                skipped_low_score += 1
                continue

            grouped[(raw_img_id, raw_cat_id)].append(
                (weight * score, score, model_idx, x, y, x2, y2, weight, det_idx)
            )
            kept_here += 1

        kept_boxes_per_model.append(kept_here)

    if val_overlap_image_ids and not exclude_val:
        sample = ", ".join(str(i) for i in sorted(val_overlap_image_ids)[:5])
        raise ValueError(
            f"val2017 leakage detected: {len(val_overlap_image_ids)} image(s) "
            f"({val_overlap_boxes} box(es)) overlap with validation set (e.g. image_id {sample}). "
            f"Remove them or pass --exclude-val."
        )

    fused_items, stats = _fuse_grouped_candidates(grouped, params, use_numpy=use_numpy)
    fused: list[dict[str, Any]] = [
        {
            "image_id": img_id,
            "category_id": cat_id,
            "bbox": [cx1, cy1, cx2 - cx1, cy2 - cy1],
            "score": final_score,
        }
        for img_id, cat_id, cx1, cy1, cx2, cy2, final_score in fused_items
    ]
    fused.sort(
        key=lambda d: (
            d["image_id"], -d["score"], d["category_id"],
            d["bbox"][0], d["bbox"][1], d["bbox"][2], d["bbox"][3],
        )
    )

    summary = _build_summary(
        fmt="coco",
        params=params,
        stats=stats,
        input_boxes_per_model=input_boxes_per_model,
        kept_boxes_per_model=kept_boxes_per_model,
        skipped_low_score=skipped_low_score,
        fused_count=len(fused),
        images_out=len({d["image_id"] for d in fused}),
        val_overlap_images=len(val_overlap_image_ids),
        val_overlap_boxes=val_overlap_boxes,
        elapsed=time.monotonic() - t0,
    )
    return fused, summary


def fuse_jsonl_records(
    model_records: Sequence[Sequence[dict[str, Any]]],
    **kwargs: Any,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run exact multi-model WBF over `folo predict --json` JSONL prediction records."""
    return _wbf_jsonl.fuse_jsonl_records(model_records, _core=sys.modules[__name__], **kwargs)


def fuse_jsonl_files(inputs: Sequence[Path], output: Path, **kwargs: Any) -> dict[str, Any]:
    """Load `folo predict --json` JSONL files, run WBF, and atomically write fused JSONL."""
    return _wbf_jsonl.fuse_jsonl_files(inputs, output, _core=sys.modules[__name__], **kwargs)


def fuse_files(
    inputs: Sequence[Path],
    output: Path,
    *,
    input_format: str = "auto",
    weights: Sequence[float] | None = None,
    iou_thr: float = 0.55,
    skip_box_thr: float = 0.05,
    conf_type: str = "avg",
    min_models: int = 1,
    val_annotations: Path | None = None,
    val_images_dir: Path | None = None,
    forbidden_ids_path: Path | None = None,
    exclude_val: bool = False,
    use_numpy: bool | None = None,
) -> dict[str, Any]:
    """Load COCO JSON or `folo predict --json` JSONL files, run WBF, and write output atomically."""
    t0 = time.monotonic()
    resolved_fmt = resolve_input_format(inputs, input_format)
    opts: dict[str, Any] = dict(
        weights=weights, iou_thr=iou_thr, skip_box_thr=skip_box_thr, conf_type=conf_type,
        min_models=min_models, val_annotations=val_annotations, val_images_dir=val_images_dir,
        forbidden_ids_path=forbidden_ids_path, exclude_val=exclude_val, use_numpy=use_numpy,
    )
    if resolved_fmt == "jsonl":
        return fuse_jsonl_files(inputs, output, **opts)
    model_dets = [load_coco_results(p) for p in inputs]
    fused, summary = fuse_detections(model_dets, **opts)
    write_json_atomic(output, fused)
    summary["output"] = str(output)
    summary["elapsed_seconds"] = round(time.monotonic() - t0, 4)
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs", type=Path, nargs="+", required=True, help="one or more (typically 2+) COCO JSON or `folo predict --json` JSONL files")
    p.add_argument("--input-format", choices=INPUT_FORMATS, default="auto", help="input/output format: auto, coco, or jsonl (default: auto)")
    p.add_argument("--weights", type=str, default=None, help="optional comma-separated positive finite model weights (default: uniform 1.0)")
    p.add_argument("--iou-thr", type=float, default=0.55, help="IoU threshold in (0, 1] for clustering boxes (default: 0.55)")
    p.add_argument("--skip-box-thr", type=float, default=0.05, help="drop input boxes with score < skip-box-thr before clustering (default: 0.05)")
    p.add_argument("--conf-type", choices=CONF_TYPES, default="avg", help="cluster confidence rule: avg, max, or box_and_model_avg (default: avg)")
    p.add_argument("--min-models", type=int, default=1, help="minimum distinct models required per fused box (default: 1; >=2 drops single-model hallucinations)")
    p.add_argument("--output", type=Path, required=True, help="destination path for atomically written fused COCO JSON or JSONL output")
    p.add_argument("--val-annotations", type=Path, default=None, help="optional COCO instances_val2017.json for fail-closed validation leakage guard")
    p.add_argument("--val-images-dir", type=Path, default=None, help="optional val2017 images directory for fail-closed validation leakage guard")
    p.add_argument("--forbidden-ids", type=Path, default=None, help="optional text/JSON blocklist of forbidden image IDs or filenames")
    p.add_argument("--exclude-val", action="store_true", help="drop detections overlapping with the validation guard instead of failing closed")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    a = parse_args(argv)
    weights = parse_weights(a.weights, len(a.inputs))
    summary = fuse_files(
        inputs=a.inputs, output=a.output, input_format=a.input_format, weights=weights,
        iou_thr=a.iou_thr, skip_box_thr=a.skip_box_thr, conf_type=a.conf_type,
        min_models=a.min_models, val_annotations=a.val_annotations,
        val_images_dir=a.val_images_dir, forbidden_ids_path=a.forbidden_ids,
        exclude_val=a.exclude_val,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
