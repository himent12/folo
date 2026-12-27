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

import argparse, json, math, sys, time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

_HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(p) for p in (_HERE, _HERE.parent) if str(p) not in sys.path]

from _common import cli, is_strict_int as _is_strict_int, to_finite_float as _to_finite_float, write_jsonl_atomic  # noqa: E402
from _shared import (  # noqa: E402
    INPUT_FORMATS, detect_input_format, is_forbidden_coco_id, load_forbidden_set,
    load_jsonl_predictions, raise_val_leakage, require_dict_keys, resolve_input_format, box_number,
)
import wbf_jsonl as _wbf_jsonl  # noqa: E402

try:
    import numpy as _np
except ImportError:  # pragma: no cover - optional fast path
    _np = None

CONF_TYPES = ("avg", "max", "box_and_model_avg")
_NUMPY_GROUP_THRESHOLD = 24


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


def parse_weights(raw: str | None, num_models: int) -> list[float]:
    """Parse optional comma-separated `--weights` string into positive finite floats."""
    if num_models < 1:
        raise ValueError(f"At least 1 model input is required, got {num_models}")
    if raw is None:
        return [1.0] * num_models
    parts = [p.strip() for p in raw.split(",")]
    if len(parts) != num_models or any(not p for p in parts):
        raise ValueError(f"--weights must supply {num_models} comma-separated positive numbers, got {raw!r}")
    vals: list[float] = []
    for idx, tok in enumerate(parts):
        try:
            val = float(tok)
        except ValueError as exc:
            raise ValueError(f"Invalid weight at index {idx}: {tok!r}") from exc
        if not math.isfinite(val) or val <= 0.0:
            raise ValueError(f"Weight at index {idx} must be finite and > 0, got {val!r}")
        vals.append(val)
    return vals


def load_coco_results(path: Path) -> list[dict[str, Any]]:
    """Load a standard COCO results JSON list from disk."""
    raw = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(raw, list):
        raise ValueError(f"COCO results file {path} must contain a JSON list")
    return raw


def write_json_atomic(path: Path, payload: Any) -> None:
    """Write the complete COCO array as one atomic, newline-terminated JSON value."""
    write_jsonl_atomic(path, [payload])


def _cluster_final_score(
    *, conf_type: str, sum_ws: float, sum_w: float, max_ws: float, num_boxes: int,
    num_models: int, models: set[int], weights: list[float], total_weight: float, max_weight: float,
) -> float:
    """Compute final fused cluster confidence per WBF `conf_type`."""
    if conf_type == "avg":
        raw = (sum_ws / num_boxes) * min(num_models, num_boxes) / total_weight
    elif conf_type == "max":
        raw = max_ws / max_weight
    elif conf_type == "box_and_model_avg":
        raw = (sum_ws / sum_w) * (sum(weights[m] for m in models) / total_weight)
    else:  # pragma: no cover - validated upfront
        raise ValueError(f"Unsupported conf_type: {conf_type!r}")
    return 0.0 if raw < 0.0 else (1.0 if raw > 1.0 else raw)


def _fuse_group(
    candidates: list[tuple[float, float, int, float, float, float, float, float, int]],
    iou_thr: float,
    *,
    use_numpy: bool,
) -> list[tuple[float, float, float, float, float, float, float, int, set[int]]]:
    """Unified pure-Python / NumPy-accelerated WBF clustering for one `(image, class)` group."""
    if use_numpy:
        assert _np is not None
        n = len(candidates)
        c_x1, c_y1, c_x2, c_y2, c_area = (_np.empty(n, dtype=_np.float64) for _ in range(5))
    else:
        c_x1, c_y1, c_x2, c_y2, c_area = [], [], [], [], []
    # Per-cluster accumulators: [sum_ws, sum_w, sws_x1..y2, sw_x1..y2, max_ws, count, models]
    acc: list[list[Any]] = []
    n_clusters = 0

    for ws, _score, model_idx, x1, y1, x2, y2, weight, _orig_idx in candidates:
        area = (x2 - x1) * (y2 - y1)
        best_idx = -1
        if n_clusters > 0:
            if use_numpy:
                ix1, iy1 = _np.maximum(x1, c_x1[:n_clusters]), _np.maximum(y1, c_y1[:n_clusters])
                ix2, iy2 = _np.minimum(x2, c_x2[:n_clusters]), _np.minimum(y2, c_y2[:n_clusters])
                inter = _np.maximum(0.0, ix2 - ix1) * _np.maximum(0.0, iy2 - iy1)
                union = area + c_area[:n_clusters] - inter
                ious = _np.divide(inter, union, out=_np.zeros_like(inter), where=union > 0.0)
                cand_idx = int(_np.argmax(ious))
                if float(ious[cand_idx]) >= iou_thr:
                    best_idx = cand_idx
            else:
                best_iou = -1.0
                for idx in range(n_clusters):
                    iw = (x2 if x2 < c_x2[idx] else c_x2[idx]) - (x1 if x1 > c_x1[idx] else c_x1[idx])
                    if iw <= 0.0:
                        continue
                    ih = (y2 if y2 < c_y2[idx] else c_y2[idx]) - (y1 if y1 > c_y1[idx] else c_y1[idx])
                    if ih <= 0.0:
                        continue
                    inter = iw * ih
                    union = area + c_area[idx] - inter
                    iou = (inter / union) if union > 0.0 else 0.0
                    if iou >= iou_thr and iou > best_iou:
                        best_iou, best_idx = iou, idx

        if best_idx < 0:
            if use_numpy:
                c_x1[n_clusters], c_y1[n_clusters], c_x2[n_clusters], c_y2[n_clusters], c_area[n_clusters] = x1, y1, x2, y2, area
            else:
                c_x1.append(x1); c_y1.append(y1); c_x2.append(x2); c_y2.append(y2); c_area.append(area)
            acc.append([ws, weight, ws * x1, ws * y1, ws * x2, ws * y2, weight * x1, weight * y1, weight * x2, weight * y2, ws, 1, {model_idx}])
            n_clusters += 1
        else:
            st = acc[best_idx]
            new_ws = st[0] = st[0] + ws
            new_w = st[1] = st[1] + weight
            st[2] += ws * x1; st[3] += ws * y1; st[4] += ws * x2; st[5] += ws * y2
            st[6] += weight * x1; st[7] += weight * y1; st[8] += weight * x2; st[9] += weight * y2
            if ws > st[10]:
                st[10] = ws
            st[11] += 1
            st[12].add(model_idx)
            off, denom = (2, new_ws) if new_ws > 0.0 else (6, new_w)
            nx1, ny1, nx2, ny2 = st[off] / denom, st[off + 1] / denom, st[off + 2] / denom, st[off + 3] / denom
            c_x1[best_idx], c_y1[best_idx], c_x2[best_idx], c_y2[best_idx] = nx1, ny1, nx2, ny2
            c_area[best_idx] = (nx2 - nx1) * (ny2 - ny1)

    return [(float(c_x1[i]), float(c_y1[i]), float(c_x2[i]), float(c_y2[i]), st[0], st[1], st[10], st[11], st[12])
            for i, st in enumerate(acc)]


def _fuse_group_python(candidates, iou_thr: float):
    """Pure-Python WBF clustering for one `(image_id, category_id)` group."""
    return _fuse_group(candidates, iou_thr, use_numpy=False)


def _fuse_group_numpy(candidates, iou_thr: float):
    """NumPy-accelerated WBF clustering matching `_fuse_group_python` in float64."""
    return _fuse_group(candidates, iou_thr, use_numpy=True)


@dataclass(frozen=True)
class _WbfParams:
    num_models: int; weights: list[float]; total_weight: float; max_weight: float
    iou_thr: float; skip_box_thr: float; conf_type: str; min_models: int
    val_guard_requested: bool; val_ids: set[int]; val_stems: set[str]


def _fuse_grouped_candidates(grouped, params: _WbfParams, *, use_numpy: bool | None):
    """Run exact WBF clustering over `(image_key, class_id)` candidate groups."""
    fused_items: list[tuple[Any, int, float, float, float, float, float]] = []
    total_clusters = multi_model_clusters = dropped_min_models = 0
    consensus_boxes = full_consensus_boxes = total_distinct_models_sum = 0
    used_numpy = False

    for img_key, cls_id in sorted(grouped):
        candidates = grouped[(img_key, cls_id)]
        candidates.sort(key=lambda c: (-c[0], -c[1], c[2], c[3], c[4], c[5], c[6], c[8]))
        run_numpy = use_numpy is True or (use_numpy is None and _np is not None and len(candidates) >= _NUMPY_GROUP_THRESHOLD)
        used_numpy = used_numpy or run_numpy
        for cx1, cy1, cx2, cy2, sum_ws, sum_w, max_ws, num_boxes, models in _fuse_group(candidates, params.iou_thr, use_numpy=run_numpy):
            total_clusters += 1
            n_distinct = len(models)
            multi_model_clusters += int(n_distinct >= 2)
            if n_distinct < params.min_models:
                dropped_min_models += 1
                continue
            final_score = _cluster_final_score(
                conf_type=params.conf_type, sum_ws=sum_ws, sum_w=sum_w, max_ws=max_ws,
                num_boxes=num_boxes, num_models=params.num_models, models=models,
                weights=params.weights, total_weight=params.total_weight, max_weight=params.max_weight,
            )
            consensus_boxes += int(n_distinct >= 2)
            full_consensus_boxes += int(n_distinct == params.num_models)
            total_distinct_models_sum += n_distinct
            fused_items.append((img_key, cls_id, cx1, cy1, cx2, cy2, final_score))

    return fused_items, {
        "total_clusters": total_clusters, "multi_model_clusters": multi_model_clusters,
        "dropped_min_models": dropped_min_models, "consensus_boxes": consensus_boxes,
        "full_consensus_boxes": full_consensus_boxes, "total_distinct_models_sum": total_distinct_models_sum,
        "used_numpy": used_numpy,
    }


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
    if not _is_strict_int(min_models) or not (1 <= min_models <= num_models):
        raise ValueError(f"--min-models must be an integer in [1, {num_models}], got {min_models!r}")
    if use_numpy is True and _np is None:
        raise RuntimeError("NumPy fast path requested (use_numpy=True) but numpy is not installed")
    val_guard_requested = any(p is not None for p in (val_annotations, val_images_dir, forbidden_ids_path))
    if exclude_val and not val_guard_requested:
        raise ValueError("--exclude-val requires --val-annotations, --val-images-dir, or --forbidden-ids")
    val_ids, val_stems = load_forbidden_set(val_annotations, val_images_dir, forbidden_ids_path) if val_guard_requested else (set(), set())
    if val_guard_requested and not (val_ids or val_stems):
        raise ValueError("Validation leakage guard is empty: provided validation reference contained no images")
    return _WbfParams(num_models, model_weights, total_weight, max_weight, iou_thr_f, skip_thr_f,
                      conf_type, min_models, val_guard_requested, val_ids, val_stems)


def _build_summary(
    *, fmt: str, params: _WbfParams, stats: dict[str, Any], input_boxes_per_model: list[int],
    kept_boxes_per_model: list[int], skipped_low_score: int, fused_count: int, images_out: int,
    val_overlap_images: int, val_overlap_boxes: int, elapsed: float, extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    tc, mmc, cb = stats["total_clusters"], stats["multi_model_clusters"], stats["consensus_boxes"]
    summary: dict[str, Any] = {
        "format": fmt, "num_models": params.num_models, "weights": params.weights,
        "iou_thr": params.iou_thr, "skip_box_thr": params.skip_box_thr, "conf_type": params.conf_type,
        "min_models": params.min_models, "backend": "numpy" if stats["used_numpy"] else "python",
        "input_boxes_per_model": input_boxes_per_model, "kept_boxes_per_model": kept_boxes_per_model,
        "total_input_boxes": sum(input_boxes_per_model), "total_kept_input_boxes": sum(kept_boxes_per_model),
        "skipped_low_score_boxes": skipped_low_score, "total_clusters": tc, "multi_model_clusters": mmc,
        "dropped_min_models": stats["dropped_min_models"], "fused_boxes": fused_count, "images": images_out,
        "consensus_boxes": cb, "full_consensus_boxes": stats["full_consensus_boxes"],
        "consensus_rate": round(mmc / tc if tc > 0 else 0.0, 6),
        "fused_consensus_rate": round(cb / fused_count if fused_count > 0 else 0.0, 6),
        "mean_models_per_box": round(stats["total_distinct_models_sum"] / fused_count if fused_count > 0 else 0.0, 6),
        "val_guard_enabled": params.val_guard_requested, "val_guard_entries": len(params.val_ids) + len(params.val_stems),
        "val_overlap_images": val_overlap_images, "val_overlap_boxes": val_overlap_boxes,
        "elapsed_seconds": round(elapsed, 4), "output": None,
    }
    if extra:
        summary.update(extra)
    return summary


def fuse_detections(
    model_detections: Sequence[Sequence[dict[str, Any]]],
    *, weights: Sequence[float] | None = None, iou_thr: float = 0.55, skip_box_thr: float = 0.05,
    conf_type: str = "avg", min_models: int = 1, val_annotations: Path | None = None,
    val_images_dir: Path | None = None, forbidden_ids_path: Path | None = None,
    exclude_val: bool = False, use_numpy: bool | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run exact multi-model Weighted Boxes Fusion over COCO detection lists."""
    t0 = time.monotonic()
    params = _validate_wbf_params(
        num_models=len(model_detections), weights=weights, iou_thr=iou_thr, skip_box_thr=skip_box_thr,
        conf_type=conf_type, min_models=min_models, val_annotations=val_annotations,
        val_images_dir=val_images_dir, forbidden_ids_path=forbidden_ids_path,
        exclude_val=exclude_val, use_numpy=use_numpy,
    )
    grouped: dict[tuple[int, int], list] = defaultdict(list)
    input_boxes_per_model, kept_boxes_per_model, skipped_low_score = [], [], 0
    val_overlap_image_ids: set[int] = set()
    val_overlap_boxes = 0

    for model_idx, dets in enumerate(model_detections):
        weight, kept_here = params.weights[model_idx], 0
        input_boxes_per_model.append(len(dets))
        for det_idx, d in enumerate(dets):
            lbl = f"Model {model_idx} detection[{det_idx}]"
            require_dict_keys(d, ("image_id", "category_id", "bbox", "score"), lbl)
            raw_img_id, raw_cat_id = d["image_id"], d["category_id"]
            if not _is_strict_int(raw_img_id):
                raise ValueError(f"{lbl} image_id must be an int, got {raw_img_id!r}")
            if not _is_strict_int(raw_cat_id):
                raise ValueError(f"{lbl} category_id must be an int, got {raw_cat_id!r}")
            score = box_number(d["score"], "score", model_idx, det_idx)
            if not 0.0 <= score <= 1.0:
                raise ValueError(f"{lbl} score must be in [0, 1], got {score}")
            bbox = d["bbox"]
            if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
                raise ValueError(f"{lbl} bbox must be a 4-element list [x,y,w,h], got {bbox!r}")
            x = box_number(bbox[0], "bbox[0]", model_idx, det_idx)
            y = box_number(bbox[1], "bbox[1]", model_idx, det_idx)
            bw = box_number(bbox[2], "bbox[2]", model_idx, det_idx)
            bh = box_number(bbox[3], "bbox[3]", model_idx, det_idx)
            if bw <= 0.0 or bh <= 0.0:
                raise ValueError(f"{lbl} bbox width and height must be > 0, got ({bw}, {bh})")
            x2, y2 = x + bw, y + bh
            if not (math.isfinite(x2) and math.isfinite(y2) and math.isfinite(bw * bh)):
                raise ValueError(f"{lbl} bbox corners or area overflow float64: {bbox!r}")
            if x2 <= x or y2 <= y:
                raise ValueError(f"{lbl} bbox width/height absorbed in float64: {bbox!r}")
            if params.val_guard_requested and is_forbidden_coco_id(raw_img_id, params.val_ids, params.val_stems):
                val_overlap_image_ids.add(raw_img_id); val_overlap_boxes += 1; continue
            if score < params.skip_box_thr:
                skipped_low_score += 1; continue
            grouped[(raw_img_id, raw_cat_id)].append((weight * score, score, model_idx, x, y, x2, y2, weight, det_idx))
            kept_here += 1
        kept_boxes_per_model.append(kept_here)

    if val_overlap_image_ids and not exclude_val:
        sample = ", ".join(str(i) for i in sorted(val_overlap_image_ids)[:5])
        raise_val_leakage(len(val_overlap_image_ids), f"image_id {sample}", val_overlap_boxes)

    fused_items, stats = _fuse_grouped_candidates(grouped, params, use_numpy=use_numpy)
    fused = [{"image_id": img_id, "category_id": cat_id, "bbox": [cx1, cy1, cx2 - cx1, cy2 - cy1], "score": final_score}
             for img_id, cat_id, cx1, cy1, cx2, cy2, final_score in fused_items]
    fused.sort(key=lambda d: (d["image_id"], -d["score"], d["category_id"], *d["bbox"]))
    summary = _build_summary(
        fmt="coco", params=params, stats=stats, input_boxes_per_model=input_boxes_per_model,
        kept_boxes_per_model=kept_boxes_per_model, skipped_low_score=skipped_low_score,
        fused_count=len(fused), images_out=len({d["image_id"] for d in fused}),
        val_overlap_images=len(val_overlap_image_ids), val_overlap_boxes=val_overlap_boxes,
        elapsed=time.monotonic() - t0,
    )
    return fused, summary


def fuse_jsonl_records(model_records: Sequence[Sequence[dict[str, Any]]], **kwargs: Any) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run exact multi-model WBF over `folo predict --json` JSONL prediction records."""
    return _wbf_jsonl.fuse_jsonl_records(model_records, _core=sys.modules[__name__], **kwargs)


def fuse_jsonl_files(inputs: Sequence[Path], output: Path, **kwargs: Any) -> dict[str, Any]:
    """Load `folo predict --json` JSONL files, run WBF, and atomically write fused JSONL."""
    return _wbf_jsonl.fuse_jsonl_files(inputs, output, _core=sys.modules[__name__], **kwargs)


def fuse_files(
    inputs: Sequence[Path], output: Path, *, input_format: str = "auto",
    weights: Sequence[float] | None = None, iou_thr: float = 0.55, skip_box_thr: float = 0.05,
    conf_type: str = "avg", min_models: int = 1, val_annotations: Path | None = None,
    val_images_dir: Path | None = None, forbidden_ids_path: Path | None = None,
    exclude_val: bool = False, use_numpy: bool | None = None,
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
    fused, summary = fuse_detections([load_coco_results(p) for p in inputs], **opts)
    write_json_atomic(output, fused)
    summary["output"], summary["elapsed_seconds"] = str(output), round(time.monotonic() - t0, 4)
    return summary


_CLI_SPEC = (
    ("--inputs", {"type": Path, "nargs": "+", "required": True, "help": "one or more (typically 2+) COCO JSON or `folo predict --json` JSONL files"}),
    ("--input-format", {"choices": INPUT_FORMATS, "default": "auto", "help": "input/output format: auto, coco, or jsonl (default: auto)"}),
    ("--weights", {"type": str, "default": None, "help": "optional comma-separated positive finite model weights (default: uniform 1.0)"}),
    ("--iou-thr", {"type": float, "default": 0.55, "help": "IoU threshold in (0, 1] for clustering boxes (default: 0.55)"}),
    ("--skip-box-thr", {"type": float, "default": 0.05, "help": "drop input boxes with score < skip-box-thr before clustering (default: 0.05)"}),
    ("--conf-type", {"choices": CONF_TYPES, "default": "avg", "help": "cluster confidence rule: avg, max, or box_and_model_avg (default: avg)"}),
    ("--min-models", {"type": int, "default": 1, "help": "minimum distinct models required per fused box (default: 1; >=2 drops single-model hallucinations)"}),
    ("--output", {"type": Path, "required": True, "help": "destination path for atomically written fused COCO JSON or JSONL output"}),
    ("--val-annotations", {"type": Path, "default": None, "help": 'optional COCO instances_val2017.json for fail-closed validation leakage guard'}),
    ("--val-images-dir", {"type": Path, "default": None, "help": 'optional val2017 images directory for fail-closed validation leakage guard'}),
    ("--forbidden-ids", {"type": Path, "default": None, "help": 'optional text/JSON blocklist of forbidden image IDs or filenames'}),
    ("--exclude-val", {"action": 'store_true', "help": 'drop detections overlapping with the validation guard instead of failing closed'}),
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    return cli(_CLI_SPEC, __doc__, argv)


def main(argv: list[str] | None = None) -> int:
    a = parse_args(argv)
    summary = fuse_files(
        inputs=a.inputs, output=a.output, input_format=a.input_format, weights=parse_weights(a.weights, len(a.inputs)),
        iou_thr=a.iou_thr, skip_box_thr=a.skip_box_thr, conf_type=a.conf_type, min_models=a.min_models,
        val_annotations=a.val_annotations, val_images_dir=a.val_images_dir,
        forbidden_ids_path=a.forbidden_ids, exclude_val=a.exclude_val,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
