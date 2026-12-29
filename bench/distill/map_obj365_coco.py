"""Merge mapped Objects365 ground truth and FOLO JSONL teachers into a scored COCO-80 split."""

from __future__ import annotations

import argparse
import json
import sqlite3
import tempfile
from collections import Counter
from contextlib import closing
from pathlib import Path

from teacher_data import (
    COCO_CATEGORIES, COCO_IDS, COCO_NAMES, Holdouts, add_source_args, checked_id, rows, source_images,
)
from _common import _write_atomic, is_strict_int, to_finite_float
from _shared import extract_basename
from wbf_ensemble import fuse_jsonl_records


# Objects365 v1/v2 spellings and unambiguous subclasses, audited against the two MMDetection
# inventories linked in README.md. Never infer an ID from the position of a category in either list.
# Do not turn e.g. Traffic Sign, Stuffed Toy, Wallet/Purse, Dessert or Skating and Skiing shoes
# into stop signs, teddy bears, handbags, cakes or skis. The teacher can supply those missing labels.
ALIASES = {
    "handbag/satchel": "handbag", "moniter/tv": "tv", "monitor/tv": "tv",
    "dinning table": "dining table", "bowl/basin": "bowl", "orange/tangerine": "orange",
    "tangerine": "orange", "hair dryer": "hair drier", "skiboard": "skis",
    "sailboat": "boat", "ship": "boat", "polar bear": "bear",
    "suv": "car", "van": "car", "sports car": "car", "race car": "car", "formula 1": "car",
    "pickup truck": "truck", "heavy truck": "truck", "fire truck": "truck",
    **dict.fromkeys(("wild bird", "duck", "pigeon", "goose", "chicken", "penguin", "swan",
                     "parrot", "eagle"), "bird"),
    **dict.fromkeys(("soccer", "baseball", "basketball", "american football", "volleyball",
                     "tennis", "tennis ball", "golf ball"), "sports ball"),
}


def category_map(categories):
    """Map source ID to sparse COCO ID, keeping unmapped IDs explicit for reference checks."""
    names = {}
    for cat in categories:
        cid = checked_id(cat.get("id"))
        if cid in names or not isinstance(cat.get("name"), str) or not cat["name"].strip():
            raise ValueError(f"duplicate or invalid source category {cat}")
        names[cid] = " ".join(cat["name"].casefold().split())
    aliases = ALIASES if "suitcase" in names.values() else {**ALIASES, "luggage": "suitcase"}
    result = {}
    for cid, raw in names.items():
        name = aliases.get(raw, raw)
        result[cid] = COCO_IDS[COCO_NAMES.index(name)] if name in COCO_NAMES else None
    if not any(result.values()):
        raise ValueError("no recognized Objects365 categories")
    return result


def clipped_box(coords, width, height, *, xywh=False):
    x, y, x2, y2 = (to_finite_float(v, "bbox") for v in coords)
    if xywh:
        x2, y2 = x + x2, y + y2
    x, y = max(0., x), max(0., y)
    w, h = min(width, x2) - x, min(height, y2) - y
    if w <= 0 or h <= 0:
        return None
    return [x, y, w, h]


def merged_boxes(im, human, predictions, min_score, min_active, stats):
    """Human annotations own each represented class across the image, including disjoint boxes."""
    boxes = []
    covered = set()
    for cid, bbox in human:
        if bbox is None:
            stats["dropped_degenerate"] += 1
            continue
        boxes.append((cid, bbox, 1., False))
        covered.add(cid)
    for box in predictions:
        cls = checked_id(box["class"])
        if cls >= 80 or box.get("name", COCO_NAMES[cls]) != COCO_NAMES[cls]:
            raise ValueError(f"invalid COCO class/name {box}")
        score = to_finite_float(box["score"], "score")
        if not 0 <= score <= 1:
            raise ValueError(f"invalid score {score}")
        bbox = clipped_box([box[k] for k in ("x1", "y1", "x2", "y2")], im["width"], im["height"])
        if bbox is None:
            stats["dropped_degenerate"] += 1
        elif score >= min_score and COCO_IDS[cls] not in covered:
            boxes.append((COCO_IDS[cls], bbox, score, True))
    return boxes if any(score >= min_active for _, _, score, _ in boxes) else []


def index_sources(db, args, guard, stats):
    # The entire index is temporary. Keep schema and rows in one uncommitted transaction.
    db.executescript("""
        BEGIN;
        CREATE TABLE images (id INTEGER PRIMARY KEY, name TEXT UNIQUE, file TEXT, w INTEGER, h INTEGER);
        CREATE TABLE human (image INTEGER, category INTEGER, bbox TEXT);
        CREATE TABLE teachers (image INTEGER, model INTEGER, record TEXT, PRIMARY KEY(image, model));
        CREATE TABLE kept (image INTEGER PRIMARY KEY);
    """)
    excluded = set()
    for key, _, im in source_images(args, guard, excluded, stats):
        db.execute("INSERT INTO images VALUES (?,?,?,?,?)",
                   (im["id"], key, im["file_name"], im["width"], im["height"]))
    categories = category_map(rows(args.annotations, "categories"))
    for ann in rows(args.annotations, "annotations"):
        iid = checked_id(ann["image_id"])
        if iid in excluded or ann.get("iscrowd") or ann.get("ignore"):
            continue
        source_id = checked_id(ann["category_id"])
        if source_id not in categories:
            raise ValueError(f"unknown category ID {source_id}")
        cid = categories[source_id]
        if cid is not None:
            db.execute("INSERT INTO human VALUES (?,?,?)", (iid, cid, json.dumps(ann["bbox"])))
    db.execute("CREATE INDEX by_image ON human(image)")
    if db.execute("SELECT 1 FROM human WHERE image NOT IN (SELECT id FROM images) LIMIT 1").fetchone():
        raise ValueError("unknown ground-truth image ID")

    for model, path in enumerate(args.predictions):
        with path.open(encoding="utf-8-sig") as stream:
            for line in stream:
                if not line.strip():
                    continue
                rec = json.loads(line)
                if rec.get("event") in ("done", "profile"):
                    continue
                if rec.get("event", "prediction") != "prediction":
                    raise ValueError(f"unexpected prediction event in {path}")
                name = rec["file"]
                if guard.blocked(name):
                    raise ValueError(f"holdout leakage in {path}: {name}")
                key = extract_basename(name, "prediction").casefold()
                image = db.execute("SELECT id,w,h FROM images WHERE name=?", (key,)).fetchone()
                if image is None:
                    raise ValueError(f"unknown or excluded prediction: {name}")
                iid, w, h = image
                for supplied in (rec.get("image_id", iid), rec["image"].get("id", iid)):
                    if checked_id(supplied) != iid:
                        raise ValueError(f"prediction image ID mismatch: {name}")
                if any(not is_strict_int(rec["image"][k]) or rec["image"][k] != dim
                       for k, dim in (("width", w), ("height", h))):
                    raise ValueError(f"dimension mismatch: {name}")
                if not isinstance(rec["boxes"], list):
                    raise ValueError(f"invalid predictions: {name}")
                for box in rec["boxes"]:
                    cls = checked_id(box["class"])
                    if cls >= 80 or box.get("name", COCO_NAMES[cls]) != COCO_NAMES[cls]:
                        raise ValueError(f"invalid COCO class/name in {path}: {box}")
                try:
                    db.execute("INSERT INTO teachers VALUES (?,?,?)", (iid, model, line))
                except sqlite3.IntegrityError as exc:
                    raise ValueError(f"duplicate prediction: {name}") from exc


def write_split(out, db, args, stats):
    def dump(obj):
        return json.dumps(obj, separators=(",", ":"), allow_nan=False)
    out.write('{"categories":' + dump(COCO_CATEGORIES) + ',"annotations":[')
    number = 0
    for iid, name, w, h in db.execute("SELECT id,file,w,h FROM images ORDER BY id"):
        human = [(cid, clipped_box(json.loads(raw), w, h, xywh=True)) for cid, raw in
                 db.execute("SELECT category,bbox FROM human WHERE image=? ORDER BY rowid", (iid,))]
        records = [json.loads(r) for r, in db.execute(
            "SELECT record FROM teachers WHERE image=? ORDER BY model", (iid,))]
        if len(records) != len(args.predictions):
            raise ValueError(f"missing teacher record for image {iid} (use boxes=[] for no detections)")
        if len(records) > 1:
            # The inventory joins by casefold(), while WBF groups by lower().
            for record in records:
                record["file"] = name
            fused, _ = fuse_jsonl_records([[r] for r in records], min_models=args.min_models,
                                          iou_thr=args.iou, conf_type="box_and_model_avg")
            if len(fused) > 1:
                raise ValueError(f"unexpected multiple fused records for image {iid}")
            records = fused
        boxes = merged_boxes(dict(width=w, height=h), human, records[0]["boxes"] if records else [],
                             args.min_score, args.pseudo_ignore_below, stats)
        if not boxes:
            stats["dropped_no_active"] += 1
            continue
        db.execute("INSERT INTO kept VALUES (?)", (iid,))
        for cid, bbox, score, pseudo in boxes:
            if number:
                out.write(",")
            number += 1
            stats["pseudo" if pseudo else "human"] += 1
            stats["ignore"] += score < args.pseudo_ignore_below
            out.write(dump(dict(id=number, image_id=iid, category_id=cid, bbox=bbox, area=bbox[2]*bbox[3],
                                iscrowd=0, score=score, is_pseudo=pseudo)))
    if not number:
        raise ValueError("no active human or pseudo labels")
    out.write('],"images":[')
    for iid, name, w, h in db.execute("SELECT id,file,w,h FROM images JOIN kept ON id=image ORDER BY id"):
        if stats["images"]:
            out.write(",")
        stats["images"] += 1
        out.write(dump(dict(id=iid, file_name=name, width=w, height=h)))
    out.write("]}\n")


def run(args):
    paths = {p.resolve() for p in args.predictions}
    if len(paths) != len(args.predictions) or args.output.resolve() in paths:
        raise ValueError("use distinct prediction and output paths")
    if not 0.15 <= args.min_score <= 1 or not 0 <= args.pseudo_ignore_below < 1:
        raise ValueError("require min-score in [0.15, 1] and pseudo-ignore-below in [0, 1)")
    if not 1 <= args.min_models <= max(1, len(args.predictions)) or not 0 < args.iou <= 1:
        raise ValueError("invalid consensus count or IoU")
    guard = Holdouts(args)
    stats = Counter()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        with closing(sqlite3.connect(Path(tmp) / "join.db")) as db:
            index_sources(db, args, guard, stats)
            _write_atomic(args.output, lambda out: write_split(out, db, args, stats),
                          fsync=True, chmod=None, replace=None, pass_str=False)
    return stats


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_source_args(parser)
    parser.add_argument("--predictions", type=Path, nargs="+", default=[])
    parser.add_argument("--min-models", type=int, default=1)
    parser.add_argument("--iou", type=float, default=0.55)
    parser.add_argument("--min-score", type=float, default=0.15)
    parser.add_argument("--pseudo-ignore-below", type=float, default=0.30)
    print(json.dumps(run(parser.parse_args(argv))))


if __name__ == "__main__":
    main()
