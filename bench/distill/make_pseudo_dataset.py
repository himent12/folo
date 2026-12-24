"""Build a clean YOLO or COCO semi-supervised training split from teacher pseudo-labels + real train2017.

Supports both:
- `folo predict --json` JSONL streams (`{"event": "prediction", "file": ..., "image": ..., "boxes": [...]}`)
- COCO results JSON (`[{"image_id": ..., "category_id": ..., "bbox": [x,y,w,h], "score": ...}]`), paired with
  `--unlabeled-info` (e.g. `image_info_unlabeled2017.json`) and `--train-annotations` or `--categories`.

Guarantees zero `val2017` leakage via `--val-annotations`, `--val-images-dir`, and/or `--forbidden-ids`
(fail-closed by default, requiring at least one non-empty validation reference unless `--allow-no-val-guard`
is explicitly passed; pass `--exclude-val` to drop overlapping unlabeled images instead of aborting).
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import math
import os
from pathlib import Path
import shutil
import sys
from typing import Any

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def _stem_int(name: str) -> int | None:
    stem = Path(name).stem
    if stem.isdigit():
        return int(stem)
    return None


def _norm_stem(path_or_name: str) -> str:
    return Path(path_or_name).stem.lower()


def _has_val2017_component(path_or_name: str | Path) -> bool:
    return any(part.lower() == "val2017" for part in Path(path_or_name).parts)


def load_forbidden_set(
    val_annotations: Path | None = None,
    val_images_dir: Path | None = None,
    forbidden_ids_path: Path | None = None,
) -> tuple[set[int], set[str]]:
    """Collect forbidden image IDs and lowercase filename stems from val2017 / blocklists."""
    ids: set[int] = set()
    stems: set[str] = set()

    if val_annotations is not None:
        data = json.loads(val_annotations.read_text(encoding="utf-8"))
        for im in data.get("images", []):
            if "id" in im and im["id"] is not None:
                ids.add(int(im["id"]))
            if "file_name" in im and im["file_name"]:
                fn = str(im["file_name"])
                stems.add(_norm_stem(fn))
                sid = _stem_int(fn)
                if sid is not None:
                    ids.add(sid)

    if val_images_dir is not None:
        if not val_images_dir.is_dir():
            raise FileNotFoundError(f"--val-images-dir does not exist or is not a directory: {val_images_dir}")
        for p in val_images_dir.rglob("*"):
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
                stems.add(p.stem.lower())
                sid = _stem_int(p.name)
                if sid is not None:
                    ids.add(sid)

    if forbidden_ids_path is not None:
        text = forbidden_ids_path.read_text(encoding="utf-8").strip()
        if text.startswith("[") or text.startswith("{"):
            raw = json.loads(text)
            items = raw.get("images", raw) if isinstance(raw, dict) else raw
            for item in items:
                if isinstance(item, dict):
                    if "id" in item and item["id"] is not None:
                        ids.add(int(item["id"]))
                    if "file_name" in item and item["file_name"]:
                        fn = str(item["file_name"])
                        stems.add(_norm_stem(fn))
                        sid = _stem_int(fn)
                        if sid is not None:
                            ids.add(sid)
                elif isinstance(item, int):
                    ids.add(item)
                else:
                    s = str(item).strip()
                    if s:
                        stems.add(_norm_stem(s))
                        sid = _stem_int(s)
                        if sid is not None:
                            ids.add(sid)
        else:
            for line in text.splitlines():
                s = line.strip()
                if not s or s.startswith("#"):
                    continue
                stems.add(_norm_stem(s))
                sid = _stem_int(s)
                if sid is not None:
                    ids.add(sid)

    return ids, stems


def load_per_class_conf(
    path: Path | None,
    class_names: list[str] | None = None,
) -> dict[int, float]:
    """Load per-class confidence thresholds from `folo val --save-thresholds` or a `{class: conf}` map."""
    if path is None:
        return {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    name_to_idx = {n: i for i, n in enumerate(class_names or [])}
    out: dict[int, float] = {}

    def _check_conf(val: float, key: object) -> float:
        if not math.isfinite(val) or not (0.0 <= val <= 1.0):
            raise ValueError(f"Per-class threshold for {key!r} must be finite in [0, 1], got {val}")
        return val

    if isinstance(raw, dict) and isinstance(raw.get("per_class"), list):
        for entry in raw["per_class"]:
            cls_id = int(entry["class"])
            conf = _check_conf(float(entry.get("best_conf", entry.get("conf"))), cls_id)
            out[cls_id] = conf
        return out

    if isinstance(raw, dict):
        for k, v in raw.items():
            if k in ("global", "version", "classes", "calibration_settings"):
                continue
            conf = _check_conf(float(v["best_conf"] if isinstance(v, dict) else v), k)
            if str(k).isdigit():
                out[int(k)] = conf
            elif k in name_to_idx:
                out[name_to_idx[k]] = conf
            else:
                raise ValueError(f"Unknown class key {k!r} in {path}")
        return out

    raise ValueError(f"Unsupported per-class threshold JSON in {path}")


def _link_or_copy(src: Path, dst: Path, mode: str) -> None:
    if mode == "none":
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        return
    src_abs = src.resolve()
    if mode == "copy":
        shutil.copy2(src_abs, dst)
        return
    if mode == "hardlink":
        os.link(src_abs, dst)
        return
    if mode == "symlink":
        os.symlink(src_abs, dst)
        return
    if mode == "auto":
        for fn in (os.link, os.symlink, shutil.copy2):
            try:
                fn(src_abs, dst)
                return
            except OSError:
                continue
        raise OSError(f"Failed to link or copy {src_abs} -> {dst}")
    raise ValueError(f"Unsupported link mode: {mode}")


def _extract_categories(
    train_data: dict[str, Any] | None,
    categories_path: Path | None,
    predictions_classes: dict[int, str],
) -> tuple[list[dict[str, Any]], dict[int, int], dict[int, int]]:
    """Return (coco_categories, coco_cat_id -> 0-based class, 0-based class -> coco_cat_id)."""
    source_cats: list[dict[str, Any]] | None = None
    if train_data is not None and train_data.get("categories"):
        source_cats = sorted(train_data["categories"], key=lambda c: int(c["id"]))
    elif categories_path is not None:
        raw = json.loads(categories_path.read_text(encoding="utf-8"))
        cats = raw["categories"] if isinstance(raw, dict) else raw
        source_cats = sorted(cats, key=lambda c: int(c["id"]))

    if source_cats is not None:
        coco_to_idx = {int(c["id"]): i for i, c in enumerate(source_cats)}
        idx_to_coco = {i: int(c["id"]) for i, c in enumerate(source_cats)}
        return source_cats, coco_to_idx, idx_to_coco

    if not predictions_classes:
        return [], {}, {}
    max_cls = max(predictions_classes)
    cats = [
        {"id": i + 1, "name": predictions_classes.get(i, str(i)), "supercategory": "object"}
        for i in range(max_cls + 1)
    ]
    coco_to_idx = {i + 1: i for i in range(max_cls + 1)}
    idx_to_coco = {i: i + 1 for i in range(max_cls + 1)}
    return cats, coco_to_idx, idx_to_coco


def _detect_prediction_format(path: Path) -> str:
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            if s.startswith("["):
                return "coco"
            obj = json.loads(s)
            if isinstance(obj, dict) and ("event" in obj or "boxes" in obj):
                return "jsonl"
            raise ValueError(f"Unrecognized prediction file format in {path}")
    return "jsonl"


def load_predictions(
    prediction_paths: list[Path],
    unlabeled_info: Path | None,
    unlabeled_dir: Path | None,
    coco_to_idx: dict[int, int],
) -> tuple[list[dict[str, Any]], dict[int, str]]:
    """Load predictions into normalized records: {image_id, file_name, path, width, height, boxes}."""
    info_by_id: dict[int, dict[str, Any]] = {}
    if unlabeled_info is not None:
        info = json.loads(unlabeled_info.read_text(encoding="utf-8"))
        for im in info.get("images", []):
            info_by_id[int(im["id"])] = im

    records_by_key: dict[str, dict[str, Any]] = {}
    seen_stems: dict[str, str] = {}
    seen_classes: dict[int, str] = {}
    coco_grouped: dict[int, list[dict[str, Any]]] = defaultdict(list)
    saw_coco_file = False

    def _register_record(key: str, rec: dict[str, Any]) -> None:
        stem = _norm_stem(rec["file_name"])
        if key in records_by_key:
            prev = records_by_key[key]["path"]
            raise ValueError(
                f"Duplicate prediction basename {rec['file_name']!r}: {prev} vs {rec['path']}"
            )
        if stem in seen_stems:
            raise ValueError(
                f"Prediction stem collision {stem!r}: {seen_stems[stem]!r} vs {rec['file_name']!r}"
            )
        seen_stems[stem] = rec["file_name"]
        records_by_key[key] = rec

    for pred_path in prediction_paths:
        fmt = _detect_prediction_format(pred_path)
        if fmt == "jsonl":
            with pred_path.open("r", encoding="utf-8") as f:
                for line in f:
                    s = line.strip()
                    if not s:
                        continue
                    obj = json.loads(s)
                    if obj.get("event") not in (None, "prediction"):
                        continue
                    file_str = str(obj["file"])
                    im_meta = obj["image"]
                    w, h = int(im_meta["width"]), int(im_meta["height"])
                    if w <= 0 or h <= 0:
                        raise ValueError(f"Invalid image dimensions ({w}x{h}) for {file_str!r} in {pred_path}")
                    file_path = Path(file_str)
                    if not file_path.is_absolute() and unlabeled_dir is not None:
                        cand = unlabeled_dir / file_path.name
                        if cand.exists():
                            file_path = cand
                    img_id = _stem_int(file_path.name)
                    boxes = []
                    for b in obj.get("boxes", []):
                        cls_id = int(b["class"])
                        if "name" in b:
                            seen_classes[cls_id] = str(b["name"])
                        boxes.append(
                            {
                                "class": cls_id,
                                "x1": float(b["x1"]),
                                "y1": float(b["y1"]),
                                "x2": float(b["x2"]),
                                "y2": float(b["y2"]),
                                "score": float(b["score"]),
                            }
                        )
                    _register_record(
                        file_path.name.lower(),
                        {
                            "image_id": img_id,
                            "file_name": file_path.name,
                            "path": file_path,
                            "width": w,
                            "height": h,
                            "boxes": boxes,
                        },
                    )
        else:
            saw_coco_file = True
            if not coco_to_idx:
                raise ValueError(
                    f"COCO predictions input {pred_path} requires --train-annotations or --categories "
                    f"to map COCO category_id values unambiguously"
                )
            dets = json.loads(pred_path.read_text(encoding="utf-8"))
            if not isinstance(dets, list):
                raise ValueError(f"COCO predictions file {pred_path} must be a JSON list")
            for d in dets:
                cat_id = int(d["category_id"])
                if cat_id not in coco_to_idx:
                    raise ValueError(f"Unknown COCO category_id={cat_id} in {pred_path}")
                coco_grouped[int(d["image_id"])].append(d)

    if saw_coco_file:
        all_ids = sorted(set(info_by_id.keys()) | set(coco_grouped.keys()))
        for img_id in all_ids:
            im = info_by_id.get(img_id)
            if im is None:
                raise ValueError(
                    f"COCO prediction references image_id={img_id} missing from --unlabeled-info"
                )
            fn = str(im["file_name"])
            w, h = int(im["width"]), int(im["height"])
            if w <= 0 or h <= 0:
                raise ValueError(f"Invalid image dimensions ({w}x{h}) for COCO image_id={img_id}")
            file_path = (unlabeled_dir / fn) if unlabeled_dir is not None else Path(fn)
            boxes = []
            for d in coco_grouped.get(img_id, []):
                cls_id = coco_to_idx[int(d["category_id"])]
                x, y, bw, bh = [float(v) for v in d["bbox"]]
                boxes.append(
                    {
                        "class": cls_id,
                        "x1": x,
                        "y1": y,
                        "x2": x + bw,
                        "y2": y + bh,
                        "score": float(d["score"]),
                    }
                )
            base_name = Path(fn).name
            _register_record(
                base_name.lower(),
                {
                    "image_id": img_id,
                    "file_name": base_name,
                    "path": file_path,
                    "width": w,
                    "height": h,
                    "boxes": boxes,
                },
            )

    records = [records_by_key[k] for k in sorted(records_by_key)]
    return records, seen_classes


def filter_boxes(
    boxes: list[dict[str, Any]],
    width: int,
    height: int,
    min_conf: float,
    per_class_conf: dict[int, float],
    class_topk: int | None,
    max_det_per_image: int | None,
    min_box_px: float,
) -> list[dict[str, Any]]:
    """Apply finite/range guards, confidence threshold, clipping, class-aware top-k, and per-image cap."""
    if width <= 0 or height <= 0:
        raise ValueError(f"Image dimensions must be positive, got {width}x{height}")
    by_class: dict[int, list[dict[str, Any]]] = defaultdict(list)
    fw, fh = float(width), float(height)

    for b in boxes:
        cls_id = int(b["class"])
        score = float(b["score"])
        raw_x1, raw_y1, raw_x2, raw_y2 = float(b["x1"]), float(b["y1"]), float(b["x2"]), float(b["y2"])
        if not all(math.isfinite(v) for v in (score, raw_x1, raw_y1, raw_x2, raw_y2)):
            continue
        if score < 0.0 or score > 1.0:
            continue
        thresh = per_class_conf.get(cls_id, min_conf)
        if score < thresh:
            continue
        x1 = max(0.0, min(fw, raw_x1))
        y1 = max(0.0, min(fh, raw_y1))
        x2 = max(0.0, min(fw, raw_x2))
        y2 = max(0.0, min(fh, raw_y2))
        bw, bh = x2 - x1, y2 - y1
        if bw <= 0.0 or bh <= 0.0 or bw < min_box_px or bh < min_box_px:
            continue
        by_class[cls_id].append(
            {"class": cls_id, "x1": x1, "y1": y1, "x2": x2, "y2": y2, "score": score}
        )

    kept: list[dict[str, Any]] = []
    for cls_id in sorted(by_class):
        cls_boxes = sorted(by_class[cls_id], key=lambda item: item["score"], reverse=True)
        if class_topk is not None:
            cls_boxes = cls_boxes[:class_topk]
        kept.extend(cls_boxes)

    kept.sort(key=lambda item: (-item["score"], item["class"]))
    if max_det_per_image is not None:
        kept = kept[:max_det_per_image]
    return kept


def _format_yolo_line(box: dict[str, Any], width: int, height: int) -> str:
    """Format a strictly 5-column YOLO label (`class cx cy w h`) compatible with `folo-data`."""
    fw, fh = float(width), float(height)
    bw = (box["x2"] - box["x1"]) / fw
    bh = (box["y2"] - box["y1"]) / fh
    cx = (box["x1"] + box["x2"]) * 0.5 / fw
    cy = (box["y1"] + box["y2"]) * 0.5 / fh
    return f"{box['class']} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}"


def _prepare_output_dir(output_dir: Path, overwrite: bool) -> None:
    if output_dir.exists():
        if not output_dir.is_dir():
            raise ValueError(f"--output exists and is not a directory: {output_dir}")
        has_entries = any(output_dir.iterdir())
        if has_entries and not overwrite:
            raise ValueError(
                f"--output directory {output_dir} is not empty; choose a fresh folder or pass --overwrite"
            )
        if has_entries and overwrite:
            for sub in ("images", "labels", "annotations"):
                p = output_dir / sub
                if p.is_dir():
                    shutil.rmtree(p)
            for fn in ("data.yaml", "soft_scores.jsonl", "pseudo_summary.json"):
                p = output_dir / fn
                if p.exists():
                    p.unlink()


def build_dataset(
    *,
    predictions: list[Path],
    output_dir: Path,
    fmt: str = "yolo",
    min_conf: float = 0.45,
    per_class_conf_path: Path | None = None,
    class_topk: int | None = None,
    max_det_per_image: int | None = 100,
    min_box_px: float = 2.0,
    keep_empty: bool = False,
    soft_scores: bool = False,
    unlabeled_info: Path | None = None,
    unlabeled_dir: Path | None = None,
    train_annotations: Path | None = None,
    train_images_dir: Path | None = None,
    categories_path: Path | None = None,
    val_annotations: Path | None = None,
    val_images_dir: Path | None = None,
    forbidden_ids_path: Path | None = None,
    exclude_val: bool = False,
    allow_no_val_guard: bool = False,
    overwrite: bool = False,
    link_mode: str = "auto",
) -> dict[str, Any]:
    """Convert teacher predictions (+ optional real train2017) into a clean YOLO or COCO split."""
    if fmt not in ("yolo", "coco"):
        raise ValueError(f"Unsupported format {fmt!r}; expected 'yolo' or 'coco'")
    if not math.isfinite(min_conf) or not (0.0 <= min_conf <= 1.0):
        raise ValueError(f"--min-conf must be finite in [0, 1], got {min_conf}")
    if not math.isfinite(min_box_px) or min_box_px <= 0.0:
        raise ValueError(f"--min-box-px must be finite and > 0, got {min_box_px}")
    if class_topk is not None and class_topk < 1:
        raise ValueError(f"--class-topk must be >= 1, got {class_topk}")
    if max_det_per_image is not None and max_det_per_image < 1:
        raise ValueError(f"--max-det-per-image must be >= 1, got {max_det_per_image}")

    train_data = (
        json.loads(train_annotations.read_text(encoding="utf-8"))
        if train_annotations is not None
        else None
    )
    val_ids, val_stems = load_forbidden_set(val_annotations, val_images_dir, forbidden_ids_path)
    if not allow_no_val_guard and not (val_ids or val_stems):
        raise ValueError(
            "Validation leakage guard is empty: supply --val-annotations, --val-images-dir, or "
            "--forbidden-ids (or pass --allow-no-val-guard explicitly)"
        )

    prelim_cats, coco_to_idx, idx_to_coco = _extract_categories(train_data, categories_path, {})
    records, pred_classes = load_predictions(predictions, unlabeled_info, unlabeled_dir, coco_to_idx)
    if not prelim_cats:
        prelim_cats, coco_to_idx, idx_to_coco = _extract_categories(
            train_data, categories_path, pred_classes
        )
    class_names = [str(c["name"]) for c in prelim_cats]
    per_class_conf = load_per_class_conf(per_class_conf_path, class_names)

    # Real train2017 IDs/stems + val2017 leakage check on real train split.
    real_ids: set[int] = set()
    real_stems: set[str] = set()
    real_image_entries: list[tuple[dict[str, Any], Path | None]] = []
    if train_data is not None:
        if link_mode != "none" and train_images_dir is None:
            raise ValueError("--train-annotations with link_mode != 'none' requires --train-images-dir")
        for im in sorted(train_data.get("images", []), key=lambda x: int(x["id"])):
            img_id = int(im["id"])
            fn_raw = str(im["file_name"])
            fn = Path(fn_raw).name
            stem = _norm_stem(fn)
            w, h = int(im["width"]), int(im["height"])
            if w <= 0 or h <= 0:
                raise ValueError(f"Invalid train image dimensions ({w}x{h}) for image_id={img_id}")
            if (img_id in val_ids) or (stem in val_stems) or _has_val2017_component(fn_raw):
                raise ValueError(
                    f"val2017 leakage detected in --train-annotations: image_id={img_id} ({fn_raw})"
                )
            src: Path | None = None
            if train_images_dir is not None and link_mode != "none":
                cand = train_images_dir / fn_raw
                if not cand.exists():
                    cand = train_images_dir / fn
                if not cand.exists():
                    raise FileNotFoundError(f"Missing real train image: {cand}")
                if _has_val2017_component(cand):
                    raise ValueError(f"val2017 path component detected in train image: {cand}")
                src = cand
            real_ids.add(img_id)
            real_stems.add(stem)
            real_image_entries.append((im, src))

    # Enforce zero val2017 leakage on unlabeled predictions BEFORE writing anything.
    val_overlaps: list[str] = []
    filtered_records: list[tuple[dict[str, Any], list[dict[str, Any]]]] = []
    train_overlap_skipped = 0
    dropped_empty = 0

    for rec in records:
        stem = _norm_stem(rec["file_name"])
        img_id = rec["image_id"]
        is_val = (
            (img_id is not None and img_id in val_ids)
            or (stem in val_stems)
            or _has_val2017_component(rec["path"])
        )
        if is_val:
            val_overlaps.append(rec["file_name"])
            continue
        is_real_train = (img_id is not None and img_id in real_ids) or (stem in real_stems)
        if is_real_train:
            train_overlap_skipped += 1
            continue
        kept = filter_boxes(
            rec["boxes"],
            rec["width"],
            rec["height"],
            min_conf=min_conf,
            per_class_conf=per_class_conf,
            class_topk=class_topk,
            max_det_per_image=max_det_per_image,
            min_box_px=min_box_px,
        )
        if not kept and not keep_empty:
            dropped_empty += 1
            continue
        if fmt == "coco":
            for b in kept:
                if b["class"] not in idx_to_coco:
                    raise ValueError(
                        f"Class id {b['class']} in {rec['file_name']} is missing from COCO categories mapping"
                    )
        if link_mode != "none" and not rec["path"].is_file():
            raise FileNotFoundError(f"Missing unlabeled source image: {rec['path']}")
        filtered_records.append((rec, kept))

    if val_overlaps and not exclude_val:
        sample = ", ".join(val_overlaps[:5])
        raise ValueError(
            f"val2017 leakage detected: {len(val_overlaps)} unlabeled image(s) overlap with validation set "
            f"(e.g. {sample}). Remove them or pass --exclude-val."
        )

    _prepare_output_dir(output_dir, overwrite=overwrite)
    output_dir.mkdir(parents=True, exist_ok=True)
    images_out = output_dir / "images" / "train"
    labels_out = output_dir / "labels" / "train"
    if fmt == "yolo":
        images_out.mkdir(parents=True, exist_ok=True)
        labels_out.mkdir(parents=True, exist_ok=True)
    else:
        (output_dir / "annotations").mkdir(parents=True, exist_ok=True)
        if link_mode != "none":
            images_out.mkdir(parents=True, exist_ok=True)

    coco_images: list[dict[str, Any]] = []
    coco_annotations: list[dict[str, Any]] = []
    soft_score_records: list[dict[str, Any]] = []
    next_ann_id = 1
    next_img_id = 1
    real_images = 0
    real_boxes = 0

    # 1. Emit real train2017 split if provided.
    if train_data is not None:
        anns_by_img: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for ann in train_data.get("annotations", []):
            anns_by_img[int(ann["image_id"])].append(ann)

        for im, src in real_image_entries:
            img_id = int(im["id"])
            next_img_id = max(next_img_id, img_id + 1)
            fn = Path(str(im["file_name"])).name
            w, h = int(im["width"]), int(im["height"])
            real_images += 1
            if src is not None and link_mode != "none":
                _link_or_copy(src, images_out / fn, link_mode)

            if fmt == "coco":
                coco_images.append(
                    {"id": img_id, "file_name": fn, "width": w, "height": h, "is_pseudo": False}
                )
            yolo_lines: list[str] = []
            real_scores: list[float] = []
            for ann in anns_by_img.get(img_id, []):
                if int(ann.get("iscrowd", 0)) != 0 and fmt == "yolo":
                    continue
                cat_id = int(ann["category_id"])
                if cat_id not in coco_to_idx:
                    continue
                cls_id = coco_to_idx[cat_id]
                x, y, bw, bh = [float(v) for v in ann["bbox"]]
                if not all(math.isfinite(v) for v in (x, y, bw, bh)) or bw <= 0.0 or bh <= 0.0:
                    continue
                real_boxes += 1
                if fmt == "yolo":
                    box = {"class": cls_id, "x1": x, "y1": y, "x2": x + bw, "y2": y + bh, "score": 1.0}
                    yolo_lines.append(_format_yolo_line(box, w, h))
                    real_scores.append(1.0)
                else:
                    out_ann = {
                        "id": next_ann_id,
                        "image_id": img_id,
                        "category_id": cat_id,
                        "bbox": [round(x, 3), round(y, 3), round(bw, 3), round(bh, 3)],
                        "area": round(bw * bh, 3),
                        "iscrowd": int(ann.get("iscrowd", 0)),
                        "is_pseudo": False,
                    }
                    if soft_scores:
                        out_ann["score"] = 1.0
                    coco_annotations.append(out_ann)
                    next_ann_id += 1
            if fmt == "yolo":
                lbl_path = labels_out / f"{Path(fn).stem}.txt"
                lbl_path.write_text(
                    ("\n".join(yolo_lines) + "\n") if yolo_lines else "",
                    encoding="utf-8",
                )
                if soft_scores:
                    soft_score_records.append({"file": fn, "is_pseudo": False, "scores": real_scores})

    # 2. Emit filtered pseudo-labeled images.
    used_img_ids = {int(im["id"]) for im in coco_images}
    pseudo_images = 0
    pseudo_boxes = 0
    per_class_pseudo: Counter[int] = Counter()

    for rec, kept in filtered_records:
        w, h = rec["width"], rec["height"]
        pseudo_images += 1
        fn = rec["file_name"]
        src_path: Path = rec["path"]
        if link_mode != "none":
            _link_or_copy(src_path, images_out / fn, link_mode)

        img_id = rec["image_id"]
        if img_id is None or img_id in used_img_ids:
            while next_img_id in used_img_ids or next_img_id in val_ids:
                next_img_id += 1
            img_id = next_img_id
            next_img_id += 1
        used_img_ids.add(img_id)

        if fmt == "yolo":
            lines = [_format_yolo_line(b, w, h) for b in kept]
            lbl_path = labels_out / f"{Path(fn).stem}.txt"
            lbl_path.write_text(("\n".join(lines) + "\n") if lines else "", encoding="utf-8")
            if soft_scores:
                soft_score_records.append(
                    {"file": fn, "is_pseudo": True, "scores": [round(b["score"], 6) for b in kept]}
                )
        else:
            coco_images.append(
                {"id": img_id, "file_name": fn, "width": w, "height": h, "is_pseudo": True}
            )
            for b in kept:
                bw = b["x2"] - b["x1"]
                bh = b["y2"] - b["y1"]
                cat_id = idx_to_coco[b["class"]]
                ann: dict[str, Any] = {
                    "id": next_ann_id,
                    "image_id": img_id,
                    "category_id": cat_id,
                    "bbox": [round(b["x1"], 3), round(b["y1"], 3), round(bw, 3), round(bh, 3)],
                    "area": round(bw * bh, 3),
                    "iscrowd": 0,
                    "is_pseudo": True,
                }
                if soft_scores:
                    ann["score"] = round(b["score"], 6)
                coco_annotations.append(ann)
                next_ann_id += 1

        pseudo_boxes += len(kept)
        for b in kept:
            per_class_pseudo[b["class"]] += 1

    soft_scores_path: str | None = None
    if fmt == "yolo":
        names_block = "\n".join(f"  {i}: {json.dumps(name)}" for i, name in enumerate(class_names))
        yaml_text = (
            f"path: .\n"
            f"train: images/train\n"
            f"val: images/val\n"
            f"names:\n{names_block}\n"
        )
        (output_dir / "data.yaml").write_text(yaml_text, encoding="utf-8", newline="\n")
        if soft_scores:
            sidecar = output_dir / "soft_scores.jsonl"
            sidecar.write_text(
                "\n".join(json.dumps(r, separators=(",", ":")) for r in soft_score_records)
                + ("\n" if soft_score_records else ""),
                encoding="utf-8",
                newline="\n",
            )
            soft_scores_path = str(sidecar)
    else:
        coco_doc = {
            "info": {"description": "FOLO semi-supervised pseudo-label dataset"},
            "categories": prelim_cats,
            "images": coco_images,
            "annotations": coco_annotations,
        }
        (output_dir / "annotations" / "instances_train.json").write_text(
            json.dumps(coco_doc, separators=(",", ":")),
            encoding="utf-8",
            newline="\n",
        )

    summary = {
        "format": fmt,
        "output": str(output_dir),
        "min_conf": min_conf,
        "class_topk": class_topk,
        "max_det_per_image": max_det_per_image,
        "soft_scores": soft_scores,
        "soft_scores_sidecar": soft_scores_path,
        "real_images": real_images,
        "real_boxes": real_boxes,
        "pseudo_images": pseudo_images,
        "pseudo_boxes": pseudo_boxes,
        "total_images": real_images + pseudo_images,
        "total_boxes": real_boxes + pseudo_boxes,
        "dropped_empty": dropped_empty,
        "train_overlap_skipped": train_overlap_skipped,
        "val_guard_entries": len(val_ids) + len(val_stems),
        "val_overlap_found": len(val_overlaps),
        "per_class_pseudo_boxes": {str(k): int(v) for k, v in sorted(per_class_pseudo.items())},
    }
    (output_dir / "pseudo_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--predictions",
        type=Path,
        nargs="+",
        required=True,
        help="one or more `folo predict --json` JSONL files or COCO results JSON files",
    )
    p.add_argument("--output", type=Path, required=True, help="destination dataset root directory")
    p.add_argument("--format", choices=("yolo", "coco"), default="yolo", help="output dataset format")
    p.add_argument("--min-conf", type=float, default=0.45, help="minimum box confidence in [0, 1]")
    p.add_argument(
        "--per-class-conf",
        type=Path,
        default=None,
        help="optional per-class threshold JSON (`folo val --save-thresholds` or `{class: conf}`)",
    )
    p.add_argument(
        "--class-topk",
        type=int,
        default=None,
        help="keep at most top-K boxes per class per image after confidence filtering",
    )
    p.add_argument(
        "--max-det-per-image",
        type=int,
        default=100,
        help="maximum total boxes per pseudo-labeled image (default: 100)",
    )
    p.add_argument(
        "--min-box-px",
        type=float,
        default=2.0,
        help="minimum box width and height in pixels (> 0, default: 2.0)",
    )
    p.add_argument(
        "--keep-empty",
        action="store_true",
        help="keep unlabeled images with zero surviving boxes as negative samples",
    )
    p.add_argument(
        "--soft-scores",
        action="store_true",
        help="write YOLO confidence scores to soft_scores.jsonl sidecar (keeping 5-col .txt) or COCO `score` field",
    )
    p.add_argument(
        "--unlabeled-info",
        type=Path,
        default=None,
        help="COCO image_info JSON (e.g. image_info_unlabeled2017.json) for COCO results input",
    )
    p.add_argument(
        "--unlabeled-dir",
        type=Path,
        default=None,
        help="folder containing unlabeled JPEGs (e.g. COCO unlabeled2017/)",
    )
    p.add_argument(
        "--train-annotations",
        type=Path,
        default=None,
        help="optional COCO instances_train2017.json to merge with pseudo-labeled images",
    )
    p.add_argument(
        "--train-images-dir",
        type=Path,
        default=None,
        help="folder containing real train2017 JPEGs (paired with --train-annotations)",
    )
    p.add_argument(
        "--categories",
        type=Path,
        default=None,
        help="optional JSON with COCO categories list when --train-annotations is omitted",
    )
    p.add_argument(
        "--val-annotations",
        type=Path,
        default=None,
        help="COCO instances_val2017.json for mandatory zero-leakage validation check",
    )
    p.add_argument(
        "--val-images-dir",
        type=Path,
        default=None,
        help="folder of validation images for zero-leakage check",
    )
    p.add_argument(
        "--forbidden-ids",
        type=Path,
        default=None,
        help="optional text/JSON file of forbidden image IDs or filenames",
    )
    p.add_argument(
        "--exclude-val",
        action="store_true",
        help="drop any unlabeled images overlapping with val instead of aborting",
    )
    p.add_argument(
        "--allow-no-val-guard",
        action="store_true",
        help="explicitly bypass the requirement for at least one non-empty validation leakage reference",
    )
    p.add_argument(
        "--overwrite",
        action="store_true",
        help="clear and replace generated output inside a non-empty --output directory",
    )
    p.add_argument(
        "--link-mode",
        choices=("auto", "hardlink", "symlink", "copy", "none"),
        default="auto",
        help="how to place images into output/images/train (default: auto = hardlink -> symlink -> copy)",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    a = parse_args(argv)
    summary = build_dataset(
        predictions=a.predictions,
        output_dir=a.output,
        fmt=a.format,
        min_conf=a.min_conf,
        per_class_conf_path=a.per_class_conf,
        class_topk=a.class_topk,
        max_det_per_image=a.max_det_per_image,
        min_box_px=a.min_box_px,
        keep_empty=a.keep_empty,
        soft_scores=a.soft_scores,
        unlabeled_info=a.unlabeled_info,
        unlabeled_dir=a.unlabeled_dir,
        train_annotations=a.train_annotations,
        train_images_dir=a.train_images_dir,
        categories_path=a.categories,
        val_annotations=a.val_annotations,
        val_images_dir=a.val_images_dir,
        forbidden_ids_path=a.forbidden_ids,
        exclude_val=a.exclude_val,
        allow_no_val_guard=a.allow_no_val_guard,
        overwrite=a.overwrite,
        link_mode=a.link_mode,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
