"""JSONL parsing, validation, leakage checks, and atomic writing for WBF ensembling.

Supports `folo predict --json` JSONL streams (`{"event": "prediction", "file": ...,
"image": {"width": W, "height": H}, "boxes": [...]}`) directly in `wbf_ensemble.py`,
reusing its exact WBF clustering core (`_fuse_grouped_candidates`) for bit-exact
mathematical parity with COCO results JSON fusion.
"""

from __future__ import annotations

import math, sys, time
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

_HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(p) for p in (_HERE, _HERE.parent) if str(p) not in sys.path]

from _common import is_strict_int as _is_strict_int, to_finite_float as _to_finite_float, write_jsonl_atomic  # noqa: E402,F401
from _shared import (  # noqa: E402,F401
    INPUT_FORMATS, KNOWN_NON_PREDICTION_EVENTS, detect_input_format, extract_basename as _extract_basename,
    has_val2017_component as _has_val2017_component, is_forbidden_jsonl_image as _is_forbidden_jsonl_image,
    load_jsonl_predictions, raise_val_leakage, require_dict_keys, resolve_input_format,
    box_number,
)


def _load_wbf_core() -> Any:
    import wbf_ensemble as core
    return core


def fuse_jsonl_records(
    model_records: Sequence[Sequence[dict[str, Any]]],
    *, weights: Sequence[float] | None = None, iou_thr: float = 0.55, skip_box_thr: float = 0.05,
    conf_type: str = "avg", min_models: int = 1, val_annotations: Path | None = None,
    val_images_dir: Path | None = None, forbidden_ids_path: Path | None = None,
    exclude_val: bool = False, use_numpy: bool | None = None, _core: Any = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run exact multi-model Weighted Boxes Fusion over `folo predict --json` JSONL records."""
    t0 = time.monotonic()
    core = _core if _core is not None else _load_wbf_core()
    params = core._validate_wbf_params(
        num_models=len(model_records), weights=weights, iou_thr=iou_thr, skip_box_thr=skip_box_thr,
        conf_type=conf_type, min_models=min_models, val_annotations=val_annotations,
        val_images_dir=val_images_dir, forbidden_ids_path=forbidden_ids_path,
        exclude_val=exclude_val, use_numpy=use_numpy,
    )
    image_meta: dict[str, dict[str, Any]] = {}
    class_names: dict[int, str] = {}
    validated_per_model: list[list[tuple[str, list[tuple[int, float, float, float, float, float]]]]] = []
    input_boxes_per_model: list[int] = []
    leaked_keys: set[str] = set()
    leaked_samples: dict[str, str] = {}

    for model_idx, records in enumerate(model_records):
        seen_in_model: dict[str, str] = {}
        model_validated: list[tuple[str, list[tuple[int, float, float, float, float, float]]]] = []
        model_box_count = 0

        for rec_idx, rec in enumerate(records):
            rlbl = f"Model {model_idx} record[{rec_idx}]"
            if not isinstance(rec, dict):
                raise ValueError(f"{rlbl} must be a dict, got {type(rec).__name__}")
            ev = rec.get("event")
            if isinstance(ev, str) and ev in KNOWN_NON_PREDICTION_EVENTS:
                continue
            if ev is not None and ev != "prediction":
                raise ValueError(f"{rlbl} has unsupported event {ev!r}")
            require_dict_keys(rec, ("file", "image", "boxes"), rlbl)

            file_str = rec["file"]
            basename = _extract_basename(file_str, f"model[{model_idx}].record[{rec_idx}].file")
            canonical_key = basename.lower()
            if canonical_key in seen_in_model:
                raise ValueError(f"Model {model_idx} has conflicting/duplicate image basename {basename!r}: {seen_in_model[canonical_key]!r} vs {file_str!r}")
            seen_in_model[canonical_key] = file_str

            im_meta = rec["image"]
            if not isinstance(im_meta, dict) or "width" not in im_meta or "height" not in im_meta:
                raise ValueError(f"{rlbl} image must be a dict with 'width' and 'height'")
            width, height = im_meta["width"], im_meta["height"]
            if not _is_strict_int(width) or not _is_strict_int(height) or width <= 0 or height <= 0:
                raise ValueError(f"{rlbl} image dimensions must be positive integers, got ({width!r}, {height!r})")

            meta = image_meta.get(canonical_key)
            if meta is None:
                image_meta[canonical_key] = {"file": file_str, "basename": basename, "raw_files": {file_str},
                                             "width": width, "height": height, "first_model": model_idx}
            else:
                if meta["width"] != width or meta["height"] != height:
                    raise ValueError(f"Mismatched image dimensions for {basename!r}: model {meta['first_model']} has {meta['width']}x{meta['height']}, model {model_idx} has {width}x{height}")
                meta["raw_files"].add(file_str)

            raw_boxes = rec["boxes"]
            if not isinstance(raw_boxes, list):
                raise ValueError(f"{rlbl} boxes must be a list, got {type(raw_boxes).__name__}")

            parsed_boxes: list[tuple[int, float, float, float, float, float]] = []
            for box_idx, b in enumerate(raw_boxes):
                blbl = f"{rlbl} box[{box_idx}]"
                require_dict_keys(b, ("class", "x1", "y1", "x2", "y2", "score"), blbl)
                cls_id = b["class"]
                if not _is_strict_int(cls_id) or cls_id < 0:
                    raise ValueError(f"{blbl} class must be a non-negative int, got {cls_id!r}")
                if (raw_name := b.get("name")) is not None:
                    if not isinstance(raw_name, str) or not raw_name.strip():
                        raise ValueError(f"{blbl} name must be a non-empty string, got {raw_name!r}")
                    if (prev_name := class_names.get(cls_id)) is not None and prev_name != raw_name:
                        raise ValueError(f"Conflicting class name for class {cls_id}: {prev_name!r} vs {raw_name!r}")
                    class_names[cls_id] = raw_name
                score = box_number(b["score"], "score", model_idx, rec_idx, box_idx)
                if not 0.0 <= score <= 1.0:
                    raise ValueError(f"{blbl} score must be in [0, 1], got {score}")
                x1 = box_number(b["x1"], "x1", model_idx, rec_idx, box_idx)
                y1 = box_number(b["y1"], "y1", model_idx, rec_idx, box_idx)
                x2 = box_number(b["x2"], "x2", model_idx, rec_idx, box_idx)
                y2 = box_number(b["y2"], "y2", model_idx, rec_idx, box_idx)
                if x2 < x1 or y2 < y1:
                    raise ValueError(f"{blbl} must satisfy x2 >= x1 and y2 >= y1, got ({x1}, {y1}, {x2}, {y2})")
                bw, bh = x2 - x1, y2 - y1
                if not (math.isfinite(bw) and math.isfinite(bh) and math.isfinite(bw * bh)):
                    raise ValueError(f"{blbl} box dimensions or area overflow float64: ({x1}, {y1}, {x2}, {y2})")
                parsed_boxes.append((cls_id, x1, y1, x2, y2, score))

            model_box_count += len(parsed_boxes)
            if params.val_guard_requested and _is_forbidden_jsonl_image(file_str, basename, params.val_ids, params.val_stems):
                leaked_keys.add(canonical_key)
                leaked_samples.setdefault(canonical_key, basename)
            model_validated.append((canonical_key, parsed_boxes))

        input_boxes_per_model.append(model_box_count)
        validated_per_model.append(model_validated)

    if leaked_keys and not exclude_val:
        leaked_boxes = sum(len(bs) for mrecs in validated_per_model for key, bs in mrecs if key in leaked_keys)
        raise_val_leakage(len(leaked_keys), ", ".join(leaked_samples[k] for k in sorted(leaked_keys)[:5]), leaked_boxes)

    grouped: dict[tuple[str, int], list] = defaultdict(list)
    kept_boxes_per_model: list[int] = []
    skipped_low_score = skipped_zero_area = val_overlap_boxes = 0

    for model_idx, model_recs in enumerate(validated_per_model):
        weight, kept_here, orig_idx = params.weights[model_idx], 0, 0
        for canonical_key, parsed_boxes in model_recs:
            if canonical_key in leaked_keys:
                val_overlap_boxes += len(parsed_boxes); orig_idx += len(parsed_boxes); continue
            for cls_id, x1, y1, x2, y2, score in parsed_boxes:
                orig_idx += 1
                if x2 == x1 or y2 == y1:
                    skipped_zero_area += 1; continue
                if score < params.skip_box_thr:
                    skipped_low_score += 1; continue
                grouped[(canonical_key, cls_id)].append((weight * score, score, model_idx, x1, y1, x2, y2, weight, orig_idx - 1))
                kept_here += 1
        kept_boxes_per_model.append(kept_here)

    fused_items, stats = core._fuse_grouped_candidates(grouped, params, use_numpy=use_numpy)
    boxes_by_key: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for canonical_key, cls_id, cx1, cy1, cx2, cy2, final_score in fused_items:
        box_out: dict[str, Any] = {"class": cls_id, **({"name": class_names[cls_id]} if cls_id in class_names else {}),
                                   "x1": cx1, "y1": cy1, "x2": cx2, "y2": cy2, "score": final_score}
        boxes_by_key[canonical_key].append(box_out)

    fused_records, images_with_boxes = [], 0
    for canonical_key in sorted(image_meta):
        if canonical_key in leaked_keys:
            continue
        meta = image_meta[canonical_key]
        emitted_file = meta["file"] if len(meta["raw_files"]) == 1 else meta["basename"]
        img_boxes = boxes_by_key.get(canonical_key, [])
        img_boxes.sort(key=lambda b: (-b["score"], b["class"], b["x1"], b["y1"], b["x2"] - b["x1"], b["y2"] - b["y1"]))
        images_with_boxes += bool(img_boxes)
        fused_records.append({"event": "prediction", "file": emitted_file,
                              "image": {"width": meta["width"], "height": meta["height"]}, "boxes": img_boxes})

    images_out = len(fused_records)
    summary = core._build_summary(
        fmt="jsonl", params=params, stats=stats, input_boxes_per_model=input_boxes_per_model,
        kept_boxes_per_model=kept_boxes_per_model, skipped_low_score=skipped_low_score,
        fused_count=len(fused_items), images_out=images_out, val_overlap_images=len(leaked_keys),
        val_overlap_boxes=val_overlap_boxes, elapsed=time.monotonic() - t0,
        extra={"images_with_boxes": images_with_boxes, "empty_images": images_out - images_with_boxes,
               "skipped_zero_area_boxes": skipped_zero_area},
    )
    return fused_records, summary


def fuse_jsonl_files(
    inputs: Sequence[Path], output: Path, *, weights: Sequence[float] | None = None,
    iou_thr: float = 0.55, skip_box_thr: float = 0.05, conf_type: str = "avg", min_models: int = 1,
    val_annotations: Path | None = None, val_images_dir: Path | None = None,
    forbidden_ids_path: Path | None = None, exclude_val: bool = False,
    use_numpy: bool | None = None, _core: Any = None,
) -> dict[str, Any]:
    """Load `folo predict --json` JSONL files, run WBF, and atomically write fused JSONL."""
    t0 = time.monotonic()
    if not inputs:
        raise ValueError("--inputs requires at least one prediction JSONL file")
    fused_records, summary = fuse_jsonl_records(
        [load_jsonl_predictions(p) for p in inputs], weights=weights, iou_thr=iou_thr,
        skip_box_thr=skip_box_thr, conf_type=conf_type, min_models=min_models,
        val_annotations=val_annotations, val_images_dir=val_images_dir,
        forbidden_ids_path=forbidden_ids_path, exclude_val=exclude_val,
        use_numpy=use_numpy, _core=_core,
    )
    write_jsonl_atomic(output, fused_records)
    summary["output"], summary["elapsed_seconds"] = str(output), round(time.monotonic() - t0, 4)
    return summary
