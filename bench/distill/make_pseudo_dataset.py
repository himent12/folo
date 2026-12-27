"""Build a clean YOLO or COCO semi-supervised training split from teacher pseudo-labels + real train2017.

Supports both:
- `folo predict --json` JSONL streams (`{"event": "prediction", "file": ..., "image": ..., "boxes": [...]}`)
- COCO results JSON (`[{"image_id": ..., "category_id": ..., "bbox": [x,y,w,h], "score": ...}]`), paired with
  `--unlabeled-info` (e.g. `image_info_unlabeled2017.json`) and `--train-annotations` or `--categories`.

Checks IDs, stems and paths via `--val-annotations`, `--val-images-dir`, and/or `--forbidden-ids`,
with optional byte or decoded RGB checks via `--forbidden-content-dir`
(fail-closed by default, requiring at least one non-empty validation reference unless `--allow-no-val-guard`
is explicitly passed; pass `--exclude-val` to drop overlapping unlabeled images instead of aborting).
"""

from __future__ import annotations

import argparse, hashlib, json, math, shutil, stat, sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

_HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(p) for p in (_HERE, _HERE.parent) if str(p) not in sys.path]

from _common import (  # noqa: E402
    IMAGE_EXTS, cli, coco_categories_map, format_yolo_line, link_or_copy, read_json, sha256_file, write_json,
)
from _shared import (  # noqa: E402,F401
    export_arg, has_val2017_component as _has_val2017_component,
    load_forbidden_set, norm_stem as _norm_stem, raise_val_leakage, stem_int as _stem_int,
)


def _pillow():
    try:
        from PIL import Image, ImageOps
    except ImportError as exc:
        raise ValueError("--forbidden-content-mode rgb requires Pillow (pip install Pillow)") from exc

    return Image, ImageOps


def _rgb_key(path: Path) -> str:
    """Fingerprint upright RGB pixels including shape, independent of encoded file size."""
    Image, ImageOps = _pillow()
    with Image.open(path) as image:
        if image.format == "JPEG" and image.getexif().get(274, 1) != 1:
            image = ImageOps.exif_transpose(image)
        rgb = image if image.mode == "RGB" else image.convert("RGB")
        return f"{rgb.width}x{rgb.height}:{hashlib.sha256(rgb.tobytes()).hexdigest()}"


def _holdout_images(root: Path):
    """Traverse nested directories without silently skipping unreadable entries or looping on links."""
    pending, seen = [root], set()
    while pending:
        directory = pending.pop()
        resolved = directory.resolve(strict=True)
        if resolved in seen:
            continue
        seen.add(resolved)
        for path in sorted(directory.iterdir()):
            mode = path.stat().st_mode
            if stat.S_ISDIR(mode):
                pending.append(path)
            elif path.suffix.lower() in IMAGE_EXTS:
                if not stat.S_ISREG(mode):
                    raise ValueError(f"Expected a regular holdout image: {path}")
                yield path


def content_sources(directories: list[Path] | None, mode: str | None) -> list[Path]:
    """Validate the requested holdouts without hashing or decoding them during prediction preflight."""
    if mode is not None and not directories:
        raise ValueError("--forbidden-content-mode requires --forbidden-content-dir")
    if mode not in (None, "bytes", "rgb"):
        raise ValueError(f"Unknown --forbidden-content-mode: {mode}")
    if mode == "rgb":
        _pillow()
    images = []
    for directory in directories or ():
        before = len(images)
        images.extend(_holdout_images(directory))
        if len(images) == before:
            raise ValueError(f"--forbidden-content-dir contains no supported images: {directory}")
    return images


def require_train_images(directory: Path | None) -> None:
    """Require a real training directory before checking image content."""
    if directory is None:
        raise ValueError("--train-annotations requires --train-images-dir for linking or content checks")
    if not directory.is_dir():
        raise FileNotFoundError(f"Missing --train-images-dir: {directory}")


def _source_path(root: Path, path: Path, *, jsonl: bool = False) -> Path:
    """Resolve image-root paths and the working-directory paths emitted by folo predict."""
    if path.is_absolute() or len(path.parts) <= 1:
        return root / path
    resolved = root.resolve()
    # With --source .., predict already wrote ../a.jpg. Prepending the root again
    # would check ../../a.jpg, which may be a different file with the same name.
    if jsonl and (path.parts[0] == ".." or not Path.cwd().resolve().is_relative_to(resolved)):
        if path.parent.resolve().is_relative_to(resolved):
            return path
    candidate = root / path
    if ".." not in path.parts and not candidate.exists():
        # A moved dataset may have a different parent, e.g. old/coco/train2017/shard/a.jpg.
        for index, part in enumerate(path.parts[:-1]):
            if part in (root.name, resolved.name):
                return root.joinpath(*path.parts[index + 1:])
    return candidate


def _source_is_file(path: Path) -> bool:
    # Windows may collapse missing/.. before stat, silently checking a sibling.
    if ".." in path.parts and any(p.name == ".." and not p.parent.is_dir() for p in path.parents):
        return False
    return path.is_file()


def load_per_class_conf(path: Path | None, class_names: list[str] | None = None) -> dict[int, float]:
    """Load per-class confidence thresholds from `folo val --save-thresholds` or a `{class: conf}` map."""
    if path is None:
        return {}
    raw = read_json(path)
    name_to_idx = {n: i for i, n in enumerate(class_names or [])}
    out: dict[int, float] = {}

    def _check(val: float, key: object) -> float:
        if not math.isfinite(val) or not (0.0 <= val <= 1.0):
            raise ValueError(f"Per-class threshold for {key!r} must be finite in [0, 1], got {val}")
        return val

    if isinstance(raw, dict) and isinstance(raw.get("per_class"), list):
        for entry in raw["per_class"]:
            cls_id = int(entry["class"])
            out[cls_id] = _check(float(entry.get("best_conf", entry.get("conf"))), cls_id)
        return out
    if isinstance(raw, dict):
        for k, v in raw.items():
            if k in ("global", "version", "classes", "calibration_settings"):
                continue
            conf = _check(float(v["best_conf"] if isinstance(v, dict) else v), k)
            if str(k).isdigit():
                out[int(k)] = conf
            elif k in name_to_idx:
                out[name_to_idx[k]] = conf
            else:
                raise ValueError(f"Unknown class key {k!r} in {path}")
        return out
    raise ValueError(f"Unsupported per-class threshold JSON in {path}")


def _link_or_copy(src: Path, dst: Path, mode: str) -> None:
    link_or_copy(src, dst, copy_meta=True, mode=mode, allow_symlink=True)


def _extract_categories(
    train_data: dict[str, Any] | None, categories_path: Path | None, predictions_classes: dict[int, str],
) -> tuple[list[dict[str, Any]], dict[int, int], dict[int, int]]:
    """Return `(coco_categories, coco_cat_id -> 0-based class, 0-based class -> coco_cat_id)`."""
    if train_data is not None and train_data.get("categories"):
        return coco_categories_map(train_data["categories"], numeric=True)
    if categories_path is not None:
        raw = read_json(categories_path)
        return coco_categories_map(raw["categories"] if isinstance(raw, dict) else raw, numeric=True)
    if not predictions_classes:
        return [], {}, {}
    cats = [{"id": i + 1, "name": predictions_classes.get(i, str(i)), "supercategory": "object"}
            for i in range(max(predictions_classes) + 1)]
    return coco_categories_map(cats, numeric=True)


def _detect_prediction_format(path: Path) -> str:
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not (s := line.strip()):
                continue
            if s.startswith("["):
                return "coco"
            obj = json.loads(s)
            if isinstance(obj, dict) and ("event" in obj or "boxes" in obj):
                return "jsonl"
            raise ValueError(f"Unrecognized prediction file format in {path}")
    return "jsonl"


def load_predictions(
    prediction_paths: list[Path], unlabeled_info: Path | None,
    unlabeled_dir: Path | None, coco_to_idx: dict[int, int], *, check_content: bool = False,
) -> tuple[list[dict[str, Any]], dict[int, str]]:
    """Load predictions into normalized records: `{image_id, file_name, path, width, height, boxes}`."""
    info_by_id = {int(im["id"]): im for im in (read_json(unlabeled_info).get("images", []) if unlabeled_info else ())}
    records_by_key: dict[str, dict[str, Any]] = {}
    seen_stems: dict[str, str] = {}
    seen_classes: dict[int, str] = {}
    coco_grouped: dict[int, list[dict[str, Any]]] = defaultdict(list)
    saw_coco_file = False

    def _register(raw_name: str, path: Path, image_id: int | None, width: int, height: int, boxes: list[dict[str, Any]]) -> None:
        if check_content and not _source_is_file(path):
            raise FileNotFoundError(f"Missing unlabeled source image: {path}")
        name = path.name
        key, stem = name.lower(), _norm_stem(name)
        if key in records_by_key:
            raise ValueError(f"Duplicate prediction basename {name!r}: {records_by_key[key]['path']} vs {path}")
        if stem in seen_stems:
            raise ValueError(f"Prediction stem collision {stem!r}: {seen_stems[stem]!r} vs {name!r}")
        seen_stems[stem] = name
        records_by_key[key] = {
            "image_id": image_id, "file_name": name, "path": path, "width": width, "height": height, "boxes": boxes,
            "val_path": _has_val2017_component(path) or (check_content and _has_val2017_component(raw_name)),
        }

    for pred_path in prediction_paths:
        if _detect_prediction_format(pred_path) == "jsonl":
            with pred_path.open("r", encoding="utf-8") as f:
                for line in f:
                    if not (s := line.strip()):
                        continue
                    obj = json.loads(s)
                    if obj.get("event") not in (None, "prediction"):
                        continue
                    file_str, im_meta = str(obj["file"]), obj["image"]
                    w, h = int(im_meta["width"]), int(im_meta["height"])
                    if w <= 0 or h <= 0:
                        raise ValueError(f"Invalid image dimensions ({w}x{h}) for {file_str!r} in {pred_path}")
                    file_path = Path(file_str)
                    if not file_path.is_absolute() and unlabeled_dir is not None:
                        if check_content:
                            file_path = _source_path(unlabeled_dir, file_path, jsonl=True)
                        elif (cand := unlabeled_dir / file_path.name).exists():
                            file_path = cand
                    boxes = []
                    for b in obj.get("boxes", []):
                        cls_id = int(b["class"])
                        if "name" in b:
                            seen_classes[cls_id] = str(b["name"])
                        boxes.append({"class": cls_id, "x1": float(b["x1"]), "y1": float(b["y1"]),
                                      "x2": float(b["x2"]), "y2": float(b["y2"]), "score": float(b["score"])})
                    _register(file_str, file_path, _stem_int(file_path.name), w, h, boxes)
        else:
            saw_coco_file = True
            if not coco_to_idx:
                raise ValueError(f"COCO predictions input {pred_path} requires --train-annotations or --categories to map COCO category_id values unambiguously")
            dets = read_json(pred_path)
            if not isinstance(dets, list):
                raise ValueError(f"COCO predictions file {pred_path} must be a JSON list")
            for d in dets:
                cat_id = int(d["category_id"])
                if cat_id not in coco_to_idx:
                    raise ValueError(f"Unknown COCO category_id={cat_id} in {pred_path}")
                coco_grouped[int(d["image_id"])].append(d)

    if saw_coco_file:
        for img_id in sorted(set(info_by_id) | set(coco_grouped)):
            if (im := info_by_id.get(img_id)) is None:
                raise ValueError(f"COCO prediction references image_id={img_id} missing from --unlabeled-info")
            fn, w, h = str(im["file_name"]), int(im["width"]), int(im["height"])
            if w <= 0 or h <= 0:
                raise ValueError(f"Invalid image dimensions ({w}x{h}) for COCO image_id={img_id}")
            boxes = []
            for d in coco_grouped.get(img_id, []):
                x, y, bw, bh = (float(v) for v in d["bbox"])
                boxes.append({"class": coco_to_idx[int(d["category_id"])], "x1": x, "y1": y,
                              "x2": x + bw, "y2": y + bh, "score": float(d["score"])})
            if check_content and unlabeled_dir is None and not Path(fn).is_absolute():
                raise ValueError("Content checks for relative COCO filenames require --unlabeled-dir")
            path = Path(fn)
            if unlabeled_dir is not None:
                path = _source_path(unlabeled_dir, path) if check_content else unlabeled_dir / path
            _register(fn, path, img_id, w, h, boxes)

    return [records_by_key[k] for k in sorted(records_by_key)], seen_classes


def filter_boxes(
    boxes: list[dict[str, Any]], width: int, height: int, min_conf: float,
    per_class_conf: dict[int, float], class_topk: int | None,
    max_det_per_image: int | None, min_box_px: float,
) -> list[dict[str, Any]]:
    """Apply finite/range guards, confidence threshold, clipping, class-aware top-k, and per-image cap."""
    if width <= 0 or height <= 0:
        raise ValueError(f"Image dimensions must be positive, got {width}x{height}")
    by_class: dict[int, list[dict[str, Any]]] = defaultdict(list)
    fw, fh = float(width), float(height)
    for b in boxes:
        cls_id, score = int(b["class"]), float(b["score"])
        rx1, ry1, rx2, ry2 = float(b["x1"]), float(b["y1"]), float(b["x2"]), float(b["y2"])
        if not all(math.isfinite(v) for v in (score, rx1, ry1, rx2, ry2)) or not (0.0 <= score <= 1.0):
            continue
        if score < per_class_conf.get(cls_id, min_conf):
            continue
        x1, y1, x2, y2 = max(0.0, min(fw, rx1)), max(0.0, min(fh, ry1)), max(0.0, min(fw, rx2)), max(0.0, min(fh, ry2))
        if (x2 - x1) < min_box_px or (y2 - y1) < min_box_px or x2 <= x1 or y2 <= y1:
            continue
        by_class[cls_id].append({"class": cls_id, "x1": x1, "y1": y1, "x2": x2, "y2": y2, "score": score})

    kept: list[dict[str, Any]] = []
    for cls_id in sorted(by_class):
        cls_boxes = sorted(by_class[cls_id], key=lambda item: item["score"], reverse=True)
        kept.extend(cls_boxes[:class_topk] if class_topk is not None else cls_boxes)
    kept.sort(key=lambda item: (-item["score"], item["class"]))
    return kept[:max_det_per_image] if max_det_per_image is not None else kept


def _format_yolo_line(box: dict[str, Any], width: int, height: int) -> str:
    return format_yolo_line(box["class"], box["x1"], box["y1"], box["x2"], box["y2"], width, height)


def _prepare_output_dir(output_dir: Path, overwrite: bool) -> None:
    if not output_dir.exists():
        return
    if not output_dir.is_dir():
        raise ValueError(f"--output exists and is not a directory: {output_dir}")
    if any(output_dir.iterdir()):
        if not overwrite:
            raise ValueError(f"--output directory {output_dir} is not empty; choose a fresh folder or pass --overwrite")
        for sub in ("images", "labels", "annotations"):
            if (p := output_dir / sub).is_dir():
                shutil.rmtree(p)
        for fn in ("data.yaml", "soft_scores.jsonl", "pseudo_summary.json"):
            (output_dir / fn).unlink(missing_ok=True)


def build_dataset(
    *, predictions: list[Path], output_dir: Path, fmt: str = "yolo", min_conf: float = 0.45,
    per_class_conf_path: Path | None = None, class_topk: int | None = None,
    max_det_per_image: int | None = 100, min_box_px: float = 2.0, keep_empty: bool = False,
    soft_scores: bool = False, unlabeled_info: Path | None = None, unlabeled_dir: Path | None = None,
    train_annotations: Path | None = None, train_images_dir: Path | None = None,
    categories_path: Path | None = None, val_annotations: Path | None = None,
    val_images_dir: Path | None = None, forbidden_ids_path: Path | None = None,
    forbidden_content_dirs: list[Path] | None = None, forbidden_content_mode: str | None = None,
    exclude_val: bool = False, allow_no_val_guard: bool = False, overwrite: bool = False,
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

    train_data = read_json(train_annotations) if train_annotations is not None else None
    val_ids, val_stems = load_forbidden_set(val_annotations, val_images_dir, forbidden_ids_path)
    sources = content_sources(forbidden_content_dirs, forbidden_content_mode)
    fingerprint = _rgb_key if forbidden_content_mode == "rgb" else sha256_file
    holdouts: dict[str, Path] = {}
    for path in sources:
        holdouts.setdefault(fingerprint(path), path)

    if not allow_no_val_guard and not (val_ids or val_stems or holdouts):
        raise ValueError(
            "Validation leakage guard is empty: supply --val-annotations, --val-images-dir, "
            "--forbidden-ids, or --forbidden-content-dir (or pass --allow-no-val-guard explicitly)"
        )

    if holdouts and unlabeled_dir is not None and not unlabeled_dir.is_dir():
        raise FileNotFoundError(f"Missing --unlabeled-dir: {unlabeled_dir}")
    prelim_cats, coco_to_idx, idx_to_coco = _extract_categories(train_data, categories_path, {})
    records, pred_classes = load_predictions(predictions, unlabeled_info, unlabeled_dir, coco_to_idx,
                                             check_content=bool(holdouts))
    if not prelim_cats:
        prelim_cats, coco_to_idx, idx_to_coco = _extract_categories(train_data, categories_path, pred_classes)
    class_names = [str(c["name"]) for c in prelim_cats]
    per_class_conf = load_per_class_conf(per_class_conf_path, class_names)

    real_ids: set[int] = set()
    real_stems: set[str] = set()
    real_image_entries: list[tuple[dict[str, Any], Path | None]] = []
    if train_data is not None:
        need_source = link_mode != "none" or bool(holdouts)
        if holdouts:
            require_train_images(train_images_dir)
        elif need_source and train_images_dir is None:
            raise ValueError("--train-annotations requires --train-images-dir for linking")
        for im in sorted(train_data.get("images", []), key=lambda x: int(x["id"])):
            img_id, fn_raw, w, h = int(im["id"]), str(im["file_name"]), int(im["width"]), int(im["height"])
            fn, stem = Path(fn_raw).name, _norm_stem(Path(fn_raw).name)
            if w <= 0 or h <= 0:
                raise ValueError(f"Invalid train image dimensions ({w}x{h}) for image_id={img_id}")
            if (img_id in val_ids) or (stem in val_stems) or _has_val2017_component(fn_raw):
                raise ValueError(f"val2017 leakage detected in --train-annotations: image_id={img_id} ({fn_raw})")
            src: Path | None = None
            if train_images_dir is not None and need_source:
                if holdouts:
                    cand = _source_path(train_images_dir, Path(fn_raw))
                else:
                    cand = train_images_dir / fn_raw
                    if not cand.exists():
                        cand = train_images_dir / fn
                if not (_source_is_file(cand) if holdouts else cand.is_file()):
                    raise FileNotFoundError(f"Missing real train image: {cand}")
                if _has_val2017_component(cand):
                    raise ValueError(f"val2017 path component detected in train image: {cand}")
                if holdouts and (match := holdouts.get(fingerprint(cand))):
                    raise ValueError(f"Holdout content in real training data: {cand} matches {match}")
                src = cand
            real_ids.add(img_id); real_stems.add(stem); real_image_entries.append((im, src))

    val_overlaps: list[str] = []
    content_overlaps = []
    filtered_records: list[tuple[dict[str, Any], list[dict[str, Any]]]] = []
    train_overlap_skipped = dropped_empty = 0
    for rec in records:
        stem, img_id = _norm_stem(rec["file_name"]), rec["image_id"]
        if (img_id is not None and img_id in val_ids) or (stem in val_stems) or rec["val_path"]:
            val_overlaps.append(rec["file_name"]); continue
        if (img_id is not None and img_id in real_ids) or (stem in real_stems):
            train_overlap_skipped += 1; continue
        if holdouts and (match := holdouts.get(fingerprint(rec["path"]))):
            val_overlaps.append(f"{rec['file_name']} matches {match}")
            content_overlaps.append({"file": rec["file_name"], "matched": str(match)})
            continue
        kept = filter_boxes(rec["boxes"], rec["width"], rec["height"], min_conf, per_class_conf, class_topk, max_det_per_image, min_box_px)
        if not kept and not keep_empty:
            dropped_empty += 1; continue
        if fmt == "coco":
            for b in kept:
                if b["class"] not in idx_to_coco:
                    raise ValueError(f"Class id {b['class']} in {rec['file_name']} is missing from COCO categories mapping")
        if not holdouts and link_mode != "none" and not rec["path"].is_file():
            raise FileNotFoundError(f"Missing unlabeled source image: {rec['path']}")
        filtered_records.append((rec, kept))

    if val_overlaps and not exclude_val:
        raise_val_leakage(len(val_overlaps), ", ".join(val_overlaps[:5]))

    _prepare_output_dir(output_dir, overwrite=overwrite)
    images_out, labels_out = output_dir / "images" / "train", output_dir / "labels" / "train"
    if fmt == "yolo":
        images_out.mkdir(parents=True, exist_ok=True); labels_out.mkdir(parents=True, exist_ok=True)
    else:
        (output_dir / "annotations").mkdir(parents=True, exist_ok=True)
        if link_mode != "none":
            images_out.mkdir(parents=True, exist_ok=True)

    coco_images: list[dict[str, Any]] = []
    coco_annotations: list[dict[str, Any]] = []
    soft_score_records: list[dict[str, Any]] = []
    next_img_id, real_images, real_boxes = 1, 0, 0

    def append_coco_box(image_id, category_id, x, y, bw, bh, crowd, is_pseudo, score):
        ann = {"id": len(coco_annotations) + 1, "image_id": image_id, "category_id": category_id,
               "bbox": [round(x, 3), round(y, 3), round(bw, 3), round(bh, 3)],
               "area": round(bw * bh, 3), "iscrowd": crowd, "is_pseudo": is_pseudo}
        if soft_scores:
            ann["score"] = round(score, 6) if is_pseudo else score
        coco_annotations.append(ann)

    def write_yolo_labels(name, lines, is_pseudo, scores):
        (labels_out / f"{Path(name).stem}.txt").write_text(("\n".join(lines) + "\n") if lines else "", encoding="utf-8")
        if soft_scores:
            soft_score_records.append({"file": name, "is_pseudo": is_pseudo, "scores": scores})

    if train_data is not None:
        anns_by_img: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for ann in train_data.get("annotations", []):
            anns_by_img[int(ann["image_id"])].append(ann)
        for im, src in real_image_entries:
            img_id, fn, w, h = int(im["id"]), Path(str(im["file_name"])).name, int(im["width"]), int(im["height"])
            next_img_id, real_images = max(next_img_id, img_id + 1), real_images + 1
            if src is not None and link_mode != "none":
                _link_or_copy(src, images_out / fn, link_mode)
            if fmt == "coco":
                coco_images.append({"id": img_id, "file_name": fn, "width": w, "height": h, "is_pseudo": False})
            yolo_lines, real_scores = [], []
            for ann in anns_by_img.get(img_id, []):
                if (int(ann.get("iscrowd", 0)) != 0 and fmt == "yolo") or (cat_id := int(ann["category_id"])) not in coco_to_idx:
                    continue
                x, y, bw, bh = (float(v) for v in ann["bbox"])
                if not all(math.isfinite(v) for v in (x, y, bw, bh)) or bw <= 0.0 or bh <= 0.0:
                    continue
                real_boxes += 1
                if fmt == "yolo":
                    yolo_lines.append(format_yolo_line(coco_to_idx[cat_id], x, y, x + bw, y + bh, w, h))
                    real_scores.append(1.0)
                else:
                    append_coco_box(img_id, cat_id, x, y, bw, bh, int(ann.get("iscrowd", 0)), False, 1.0)
            if fmt == "yolo":
                write_yolo_labels(fn, yolo_lines, False, real_scores)

    used_img_ids = {int(im["id"]) for im in coco_images}
    pseudo_images = pseudo_boxes = 0
    per_class_pseudo: Counter[int] = Counter()
    for rec, kept in filtered_records:
        w, h, fn = rec["width"], rec["height"], rec["file_name"]
        pseudo_images += 1
        if link_mode != "none":
            _link_or_copy(rec["path"], images_out / fn, link_mode)
        img_id = rec["image_id"]
        if img_id is None or img_id in used_img_ids:
            while next_img_id in used_img_ids or next_img_id in val_ids:
                next_img_id += 1
            img_id, next_img_id = next_img_id, next_img_id + 1
        used_img_ids.add(img_id)
        if fmt == "yolo":
            write_yolo_labels(fn, [_format_yolo_line(b, w, h) for b in kept], True,
                              [round(b["score"], 6) for b in kept] if soft_scores else None)
        else:
            coco_images.append({"id": img_id, "file_name": fn, "width": w, "height": h, "is_pseudo": True})
            for b in kept:
                append_coco_box(img_id, idx_to_coco[b["class"]], b["x1"], b["y1"], b["x2"] - b["x1"], b["y2"] - b["y1"], 0, True, b["score"])
        pseudo_boxes += len(kept)
        for b in kept:
            per_class_pseudo[b["class"]] += 1

    soft_scores_path: str | None = None
    if fmt == "yolo":
        names_block = "\n".join(f"  {i}: {json.dumps(name)}" for i, name in enumerate(class_names))
        (output_dir / "data.yaml").write_text(f"path: .\ntrain: images/train\nval: images/val\nnames:\n{names_block}\n", encoding="utf-8", newline="\n")
        if soft_scores:
            sidecar = output_dir / "soft_scores.jsonl"
            sidecar.write_text("\n".join(json.dumps(r, separators=(",", ":")) for r in soft_score_records) + ("\n" if soft_score_records else ""),
                               encoding="utf-8", newline="\n")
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
        "format": fmt, "output": str(output_dir), "min_conf": min_conf, "class_topk": class_topk,
        "max_det_per_image": max_det_per_image, "soft_scores": soft_scores, "soft_scores_sidecar": soft_scores_path,
        "real_images": real_images, "real_boxes": real_boxes, "pseudo_images": pseudo_images, "pseudo_boxes": pseudo_boxes,
        "total_images": real_images + pseudo_images, "total_boxes": real_boxes + pseudo_boxes,
        "dropped_empty": dropped_empty, "train_overlap_skipped": train_overlap_skipped,
        "val_guard_entries": len(val_ids) + len(val_stems) + len(holdouts), "val_overlap_found": len(val_overlaps),
        "per_class_pseudo_boxes": {str(k): int(v) for k, v in sorted(per_class_pseudo.items())},
    }
    if holdouts:
        summary.update(
            val_content_guard_mode=forbidden_content_mode or "bytes", val_content_guard_images=len(sources),
            val_content_overlap_found=len(content_overlaps), val_content_overlaps=content_overlaps,
        )
    write_json(output_dir / "pseudo_summary.json", summary, indent=2, trailing_nl=True)
    return summary


def non_empty_path(raw: str) -> Path:
    """Reject blank CLI paths before Path turns them into the current directory."""
    if not raw or not raw.strip():
        raise argparse.ArgumentTypeError("path must not be empty")
    return Path(raw)


CONTENT_ARGS = (
    ("--forbidden-content-dir", {"type": non_empty_path, "action": "extend", "nargs": "+",
                                "help": "holdout image directories to compare by content (repeatable)"}),
    ("--forbidden-content-mode", {"choices": ("bytes", "rgb"),
                                 "help": "match encoded bytes (default) or decoded RGB pixels (requires Pillow)"}),
)


_CLI_SPEC = (
    ("--predictions", {"type": Path, "nargs": "+", "required": True, "help": "one or more `folo predict --json` JSONL files or COCO results JSON files"}),
    ("--output", {"type": Path, "required": True, "help": "destination dataset root directory"}),
    export_arg("--format", 'output dataset format'),
    export_arg("--min-conf", 'minimum box confidence in [0, 1]'),
    export_arg("--per-class-conf", 'optional per-class threshold JSON (`folo val --save-thresholds` or `{class: conf}`)'),
    export_arg("--class-topk", 'keep at most top-K boxes per class per image after confidence filtering'),
    export_arg("--max-det-per-image", 'maximum total boxes per pseudo-labeled image (default: 100)'),
    ("--min-box-px", {"type": float, "default": 2.0, "help": "minimum box width and height in pixels (> 0, default: 2.0)"}),
    ("--keep-empty", {"action": "store_true", "help": "keep unlabeled images with zero surviving boxes as negative samples"}),
    export_arg("--soft-scores", 'write YOLO confidence scores to soft_scores.jsonl sidecar (keeping 5-col .txt) or COCO `score` field'),
    ("--unlabeled-info", {"type": Path, "default": None, "help": "COCO image_info JSON (e.g. image_info_unlabeled2017.json) for COCO results input"}),
    ("--unlabeled-dir", {"type": Path, "default": None, "help": "folder containing unlabeled JPEGs (e.g. COCO unlabeled2017/)"}),
    export_arg("--train-annotations", 'optional COCO instances_train2017.json to merge with pseudo-labeled images'),
    export_arg("--train-images-dir", 'folder containing real train2017 JPEGs (paired with --train-annotations)'),
    ("--categories", {"type": Path, "default": None, "help": "optional JSON with COCO categories list when --train-annotations is omitted"}),
    export_arg("--val-annotations", 'COCO instances_val2017.json for mandatory zero-leakage validation check'),
    export_arg("--val-images-dir", 'folder of validation images for zero-leakage check'),
    ("--forbidden-ids", {"type": Path, "default": None, "help": "optional text/JSON file of forbidden image IDs or filenames"}),
    *CONTENT_ARGS,
    export_arg("--exclude-val", 'drop any unlabeled images overlapping with val instead of aborting'),
    export_arg("--allow-no-val-guard", 'explicitly bypass the requirement for at least one non-empty validation leakage reference'),
    export_arg("--overwrite", 'clear and replace generated output inside a non-empty --output directory'),
    export_arg("--link-mode", 'how to place images into output/images/train (default: auto = hardlink -> symlink -> copy)'),
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    return cli(_CLI_SPEC, __doc__, argv)


def dataset_options(args: argparse.Namespace) -> dict[str, Any]:
    """Map the export options shared with pseudo_label.py to build_dataset keywords."""
    return dict(
        fmt=args.format, min_conf=args.min_conf, per_class_conf_path=args.per_class_conf,
        class_topk=args.class_topk, max_det_per_image=args.max_det_per_image, soft_scores=args.soft_scores,
        train_annotations=args.train_annotations, train_images_dir=args.train_images_dir,
        val_annotations=args.val_annotations, val_images_dir=args.val_images_dir,
        forbidden_content_dirs=args.forbidden_content_dir, forbidden_content_mode=args.forbidden_content_mode,
        exclude_val=args.exclude_val, allow_no_val_guard=args.allow_no_val_guard,
        overwrite=args.overwrite, link_mode=args.link_mode,
    )


def main(argv: list[str] | None = None) -> int:
    a = parse_args(argv)
    summary = build_dataset(
        predictions=a.predictions, output_dir=a.output, min_box_px=a.min_box_px, keep_empty=a.keep_empty,
        unlabeled_info=a.unlabeled_info, unlabeled_dir=a.unlabeled_dir, categories_path=a.categories,
        forbidden_ids_path=a.forbidden_ids, **dataset_options(a),
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
