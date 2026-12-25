"""JSONL parsing, validation, leakage checks, and atomic writing for WBF ensembling.

Supports `folo predict --json` JSONL streams (`{"event": "prediction", "file": ...,
"image": {"width": W, "height": H}, "boxes": [...]}`) directly in `wbf_ensemble.py`,
reusing its exact WBF clustering core (`_fuse_grouped_candidates`) for bit-exact
mathematical parity with COCO results JSON fusion.
"""

from __future__ import annotations

from collections import defaultdict
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import tempfile
import time
from typing import Any, Sequence

INPUT_FORMATS = ("auto", "coco", "jsonl")
KNOWN_NON_PREDICTION_EVENTS = frozenset({"done", "error", "profile"})
_PATH_SPLIT_RE = re.compile(r"[/\\]+")


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _to_finite_float(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a finite number, got {value!r}")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{label} must be finite, got {value!r}")
    return out


def _load_wbf_core() -> Any:
    try:
        import wbf_ensemble as core
    except ImportError:  # pragma: no cover - package import fallback
        from bench.distill import wbf_ensemble as core
    return core


def _split_path_parts(raw: str) -> list[str]:
    return [part for part in _PATH_SPLIT_RE.split(raw) if part]


def _extract_basename(file_str: Any, label: str) -> str:
    if not isinstance(file_str, str) or not file_str.strip():
        raise ValueError(f"{label} must be a non-empty string, got {file_str!r}")
    if file_str.endswith(("/", "\\")):
        raise ValueError(f"{label} must point to an image file, not a directory: {file_str!r}")
    parts = _split_path_parts(file_str)
    if not parts or not parts[-1].strip() or parts[-1] in (".", ".."):
        raise ValueError(f"{label} has no valid image filename: {file_str!r}")
    return parts[-1]


def _has_val2017_component(file_str: str) -> bool:
    return any(part.lower() == "val2017" for part in _split_path_parts(file_str))


def _is_forbidden_jsonl_image(
    file_str: str,
    basename: str,
    val_ids: set[int],
    val_stems: set[str],
) -> bool:
    base_lower = basename.lower()
    stem_lower = PurePosixPath(base_lower).stem
    num_id = int(stem_lower) if (stem_lower.isascii() and stem_lower.isdigit()) else None
    if stem_lower in val_stems or base_lower in val_stems:
        return True
    if num_id is not None and (
        num_id in val_ids
        or str(num_id) in val_stems
        or f"{num_id:012d}" in val_stems
    ):
        return True
    return _has_val2017_component(file_str)


def detect_input_format(path: Path) -> str:
    """Inspect a prediction file and classify it as `'coco'` or `'jsonl'`."""
    with path.open("r", encoding="utf-8-sig") as handle:
        for line in handle:
            s = line.strip()
            if not s:
                continue
            if s.startswith("["):
                return "coco"
            if s.startswith("{"):
                try:
                    obj = json.loads(s)
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"Unrecognized or malformed prediction file {path}: {exc}"
                    ) from exc
                if isinstance(obj, dict):
                    ev = obj.get("event")
                    if isinstance(ev, str) and (
                        ev == "prediction" or ev in KNOWN_NON_PREDICTION_EVENTS
                    ):
                        return "jsonl"
                    if ev is None and "file" in obj and "image" in obj and "boxes" in obj:
                        return "jsonl"
            raise ValueError(
                f"Unrecognized prediction file format in {path}: "
                f"expected COCO results JSON list or `folo predict --json` JSONL"
            )
    if path.suffix.lower() == ".jsonl":
        return "jsonl"
    raise ValueError(
        f"Cannot auto-detect format of empty file {path}; "
        f"pass --input-format explicitly or write '[]' for empty COCO results"
    )


def resolve_input_format(inputs: Sequence[Path], input_format: str = "auto") -> str:
    """Resolve `'auto'`, `'coco'`, or `'jsonl'` across input files, rejecting mixed formats."""
    if input_format not in INPUT_FORMATS:
        raise ValueError(
            f"--input-format must be one of {INPUT_FORMATS}, got {input_format!r}"
        )
    if not inputs:
        raise ValueError("--inputs requires at least one prediction file")
    if input_format != "auto":
        return input_format

    by_fmt: dict[str, list[str]] = defaultdict(list)
    for path in inputs:
        by_fmt[detect_input_format(path)].append(str(path))
    if len(by_fmt) > 1:
        raise ValueError(
            "Mixed input formats detected across --inputs "
            f"(coco: {by_fmt['coco']}, jsonl: {by_fmt['jsonl']}); "
            "all inputs must use the same format"
        )
    return next(iter(by_fmt))


def load_jsonl_predictions(path: Path) -> list[dict[str, Any]]:
    """Load `folo predict --json` prediction records from a JSONL file."""
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8-sig") as handle:
        for line_no, line in enumerate(handle, start=1):
            s = line.strip()
            if not s:
                continue
            try:
                obj = json.loads(s)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON in {path}:{line_no}: {exc}") from exc
            if not isinstance(obj, dict):
                raise ValueError(
                    f"JSONL record at {path}:{line_no} must be a JSON object, got {type(obj).__name__}"
                )
            ev = obj.get("event")
            if isinstance(ev, str) and ev in KNOWN_NON_PREDICTION_EVENTS:
                continue
            if ev is not None and ev != "prediction":
                raise ValueError(f"Unsupported JSONL event {ev!r} at {path}:{line_no}")
            records.append(obj)
    return records


def write_jsonl_atomic(path: Path, records: Sequence[dict[str, Any]]) -> None:
    """Write newline-delimited JSON records atomically (temp file in parent + fsync + os.replace)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(path.parent),
        prefix=f".{path.name}.",
        suffix=".tmp",
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            for rec in records:
                handle.write(json.dumps(rec, separators=(",", ":"), allow_nan=False) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        try:
            tmp_path.unlink()
        except OSError:
            pass
        raise


def fuse_jsonl_records(
    model_records: Sequence[Sequence[dict[str, Any]]],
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
    _core: Any = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run exact multi-model Weighted Boxes Fusion over `folo predict --json` JSONL records.

    Emits one `{"event": "prediction", "file": ..., "image": {"width": W, "height": H},
    "boxes": [...]}` record per non-excluded image in deterministic sorted order (including
    images with zero surviving boxes so downstream `make_pseudo_dataset.py` tracks
    `dropped_empty` accurately).
    """
    t0 = time.monotonic()
    core = _core if _core is not None else _load_wbf_core()
    params = core._validate_wbf_params(
        num_models=len(model_records),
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
            if not isinstance(rec, dict):
                raise ValueError(
                    f"Model {model_idx} record[{rec_idx}] must be a dict, got {type(rec).__name__}"
                )
            ev = rec.get("event")
            if isinstance(ev, str) and ev in KNOWN_NON_PREDICTION_EVENTS:
                continue
            if ev is not None and ev != "prediction":
                raise ValueError(f"Model {model_idx} record[{rec_idx}] has unsupported event {ev!r}")

            for key in ("file", "image", "boxes"):
                if key not in rec:
                    raise ValueError(
                        f"Model {model_idx} record[{rec_idx}] missing required key {key!r}"
                    )

            file_str = rec["file"]
            basename = _extract_basename(file_str, f"model[{model_idx}].record[{rec_idx}].file")
            canonical_key = basename.lower()
            if canonical_key in seen_in_model:
                raise ValueError(
                    f"Model {model_idx} has conflicting/duplicate image basename {basename!r}: "
                    f"{seen_in_model[canonical_key]!r} vs {file_str!r}"
                )
            seen_in_model[canonical_key] = file_str

            im_meta = rec["image"]
            if not isinstance(im_meta, dict) or "width" not in im_meta or "height" not in im_meta:
                raise ValueError(
                    f"Model {model_idx} record[{rec_idx}] image must be a dict with 'width' and 'height'"
                )
            width = im_meta["width"]
            height = im_meta["height"]
            if not _is_strict_int(width) or not _is_strict_int(height) or width <= 0 or height <= 0:
                raise ValueError(
                    f"Model {model_idx} record[{rec_idx}] image dimensions must be positive integers, "
                    f"got ({width!r}, {height!r})"
                )

            meta = image_meta.get(canonical_key)
            if meta is None:
                image_meta[canonical_key] = {
                    "file": file_str,
                    "basename": basename,
                    "raw_files": {file_str},
                    "width": width,
                    "height": height,
                    "first_model": model_idx,
                }
            else:
                if meta["width"] != width or meta["height"] != height:
                    raise ValueError(
                        f"Mismatched image dimensions for {basename!r}: "
                        f"model {meta['first_model']} has {meta['width']}x{meta['height']}, "
                        f"model {model_idx} has {width}x{height}"
                    )
                meta["raw_files"].add(file_str)

            raw_boxes = rec["boxes"]
            if not isinstance(raw_boxes, list):
                raise ValueError(
                    f"Model {model_idx} record[{rec_idx}] boxes must be a list, got {type(raw_boxes).__name__}"
                )

            parsed_boxes: list[tuple[int, float, float, float, float, float]] = []
            for box_idx, b in enumerate(raw_boxes):
                if not isinstance(b, dict):
                    raise ValueError(
                        f"Model {model_idx} record[{rec_idx}] box[{box_idx}] must be a dict, "
                        f"got {type(b).__name__}"
                    )
                for key in ("class", "x1", "y1", "x2", "y2", "score"):
                    if key not in b:
                        raise ValueError(
                            f"Model {model_idx} record[{rec_idx}] box[{box_idx}] missing required key {key!r}"
                        )
                cls_id = b["class"]
                if not _is_strict_int(cls_id) or cls_id < 0:
                    raise ValueError(
                        f"Model {model_idx} record[{rec_idx}] box[{box_idx}] class must be a non-negative int, "
                        f"got {cls_id!r}"
                    )
                if "name" in b and b["name"] is not None:
                    raw_name = b["name"]
                    if not isinstance(raw_name, str) or not raw_name.strip():
                        raise ValueError(
                            f"Model {model_idx} record[{rec_idx}] box[{box_idx}] name must be a non-empty string, "
                            f"got {raw_name!r}"
                        )
                    prev_name = class_names.get(cls_id)
                    if prev_name is not None and prev_name != raw_name:
                        raise ValueError(
                            f"Conflicting class name for class {cls_id}: {prev_name!r} vs {raw_name!r}"
                        )
                    class_names[cls_id] = raw_name

                prefix = f"model[{model_idx}].record[{rec_idx}].box[{box_idx}]"
                score = _to_finite_float(b["score"], f"{prefix}.score")
                if score < 0.0 or score > 1.0:
                    raise ValueError(
                        f"Model {model_idx} record[{rec_idx}] box[{box_idx}] score must be in [0, 1], got {score}"
                    )
                x1 = _to_finite_float(b["x1"], f"{prefix}.x1")
                y1 = _to_finite_float(b["y1"], f"{prefix}.y1")
                x2 = _to_finite_float(b["x2"], f"{prefix}.x2")
                y2 = _to_finite_float(b["y2"], f"{prefix}.y2")
                if x2 < x1 or y2 < y1:
                    raise ValueError(
                        f"Model {model_idx} record[{rec_idx}] box[{box_idx}] must satisfy x2 >= x1 and y2 >= y1, "
                        f"got ({x1}, {y1}, {x2}, {y2})"
                    )
                bw = x2 - x1
                bh = y2 - y1
                if not (math.isfinite(bw) and math.isfinite(bh) and math.isfinite(bw * bh)):
                    raise ValueError(
                        f"Model {model_idx} record[{rec_idx}] box[{box_idx}] box dimensions or area overflow float64: "
                        f"({x1}, {y1}, {x2}, {y2})"
                    )
                parsed_boxes.append((cls_id, x1, y1, x2, y2, score))

            model_box_count += len(parsed_boxes)
            if params.val_guard_requested and _is_forbidden_jsonl_image(
                file_str, basename, params.val_ids, params.val_stems
            ):
                leaked_keys.add(canonical_key)
                leaked_samples.setdefault(canonical_key, basename)
            model_validated.append((canonical_key, parsed_boxes))

        input_boxes_per_model.append(model_box_count)
        validated_per_model.append(model_validated)

    if leaked_keys and not exclude_val:
        leaked_boxes_count = sum(
            len(boxes)
            for model_recs in validated_per_model
            for key, boxes in model_recs
            if key in leaked_keys
        )
        sample = ", ".join(leaked_samples[k] for k in sorted(leaked_keys)[:5])
        raise ValueError(
            f"val2017 leakage detected: {len(leaked_keys)} image(s) "
            f"({leaked_boxes_count} box(es)) overlap with validation set (e.g. {sample}). "
            f"Remove them or pass --exclude-val."
        )

    grouped: dict[
        tuple[str, int],
        list[tuple[float, float, int, float, float, float, float, float, int]],
    ] = defaultdict(list)
    kept_boxes_per_model: list[int] = []
    skipped_low_score = 0
    skipped_zero_area = 0
    val_overlap_boxes = 0

    for model_idx, model_recs in enumerate(validated_per_model):
        weight = params.weights[model_idx]
        kept_here = 0
        orig_idx = 0
        for canonical_key, parsed_boxes in model_recs:
            if canonical_key in leaked_keys:
                val_overlap_boxes += len(parsed_boxes)
                orig_idx += len(parsed_boxes)
                continue
            for cls_id, x1, y1, x2, y2, score in parsed_boxes:
                if x2 == x1 or y2 == y1:
                    skipped_zero_area += 1
                    orig_idx += 1
                    continue
                if score < params.skip_box_thr:
                    skipped_low_score += 1
                    orig_idx += 1
                    continue
                grouped[(canonical_key, cls_id)].append(
                    (weight * score, score, model_idx, x1, y1, x2, y2, weight, orig_idx)
                )
                kept_here += 1
                orig_idx += 1
        kept_boxes_per_model.append(kept_here)

    fused_items, stats = core._fuse_grouped_candidates(grouped, params, use_numpy=use_numpy)

    boxes_by_key: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for canonical_key, cls_id, cx1, cy1, cx2, cy2, final_score in fused_items:
        box_out: dict[str, Any] = {"class": cls_id}
        if cls_id in class_names:
            box_out["name"] = class_names[cls_id]
        box_out["x1"] = cx1
        box_out["y1"] = cy1
        box_out["x2"] = cx2
        box_out["y2"] = cy2
        box_out["score"] = final_score
        boxes_by_key[canonical_key].append(box_out)

    fused_records: list[dict[str, Any]] = []
    images_with_boxes = 0
    for canonical_key in sorted(image_meta):
        if canonical_key in leaked_keys:
            continue
        meta = image_meta[canonical_key]
        emitted_file = meta["file"] if len(meta["raw_files"]) == 1 else meta["basename"]
        img_boxes = boxes_by_key.get(canonical_key, [])
        img_boxes.sort(
            key=lambda b: (
                -b["score"],
                b["class"],
                b["x1"],
                b["y1"],
                b["x2"] - b["x1"],
                b["y2"] - b["y1"],
            )
        )
        if img_boxes:
            images_with_boxes += 1
        fused_records.append(
            {
                "event": "prediction",
                "file": emitted_file,
                "image": {"width": meta["width"], "height": meta["height"]},
                "boxes": img_boxes,
            }
        )

    images_out = len(fused_records)
    summary = core._build_summary(
        fmt="jsonl",
        params=params,
        stats=stats,
        input_boxes_per_model=input_boxes_per_model,
        kept_boxes_per_model=kept_boxes_per_model,
        skipped_low_score=skipped_low_score,
        fused_count=len(fused_items),
        images_out=images_out,
        val_overlap_images=len(leaked_keys),
        val_overlap_boxes=val_overlap_boxes,
        elapsed=time.monotonic() - t0,
        extra={
            "images_with_boxes": images_with_boxes,
            "empty_images": images_out - images_with_boxes,
            "skipped_zero_area_boxes": skipped_zero_area,
        },
    )
    return fused_records, summary


def fuse_jsonl_files(
    inputs: Sequence[Path],
    output: Path,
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
    _core: Any = None,
) -> dict[str, Any]:
    """Load `folo predict --json` JSONL files, run WBF, and atomically write fused JSONL."""
    t0 = time.monotonic()
    if not inputs:
        raise ValueError("--inputs requires at least one prediction JSONL file")
    model_records = [load_jsonl_predictions(p) for p in inputs]
    fused_records, summary = fuse_jsonl_records(
        model_records,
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
        _core=_core,
    )
    write_jsonl_atomic(output, fused_records)
    summary["output"] = str(output)
    summary["elapsed_seconds"] = round(time.monotonic() - t0, 4)
    return summary
