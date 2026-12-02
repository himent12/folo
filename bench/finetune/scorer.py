"""Common pycocotools scorer for both tools: COCO detections JSON against dataset ground truth."""

from __future__ import annotations

import contextlib
import importlib
import io
import json
from pathlib import Path
import sys

NEEDS = ("numpy", "pycocotools.coco", "pycocotools.cocoeval")


def missing() -> str | None:
    for mod in NEEDS:
        try:
            importlib.import_module(mod)
        except Exception as e:
            return f"{mod}: {type(e).__name__}: {e}"
    return None


def require() -> None:
    if why := missing():
        raise SystemExit(
            f"the scorer needs numpy and pycocotools, which this Python ({sys.executable}) cannot import ({why}): "
            "pip install numpy pycocotools, or run with a Python that has them. Nothing was started."
        )


def check_detections(gt: dict, dets: list[dict]) -> None:
    image_ids, cat_ids = {im["id"] for im in gt["images"]}, {c["id"] for c in gt["categories"]}
    if bad_img := ({d["image_id"] for d in dets} - image_ids):
        raise ValueError(f"{len(bad_img)} detection image ids are not in the ground truth, e.g. {sorted(bad_img, key=str)[:5]}")
    if bad_cat := ({d["category_id"] for d in dets} - cat_ids):
        raise ValueError(f"detection category ids {sorted(bad_cat)} are not in the ground truth {sorted(cat_ids)}")
    for d in dets:
        if len(d["bbox"]) != 4:
            raise ValueError(f"malformed bbox {d['bbox']} (want [x, y, w, h])")


def degenerate_to_empty(dets: list[dict]) -> tuple[list[dict], int]:
    out, n = [], 0
    for d in dets:
        x, y, w, h = d["bbox"]
        if w < 0 or h < 0:
            d, n = {**d, "bbox": [x, y, max(0.0, w), max(0.0, h)]}, n + 1
        out.append(d)
    return out, n


def ultralytics_to_gt(records: list[dict], gt: dict, class_map: list[int]) -> list[dict]:
    by_name = {im["file_name"]: im["id"] for im in gt["images"]}
    if len(by_name) != len(gt["images"]):
        raise ValueError("ground truth file names are not unique")
    cats, cls_of, out = [c["id"] for c in gt["categories"]], {cid: i for i, cid in enumerate(class_map)}, []
    for r in records:
        name = r.get("file_name")
        if name is None or name not in by_name:
            raise ValueError(f"detection of {name!r} (image_id {r.get('image_id')!r}) matches no ground-truth image")
        c = cls_of.get(r["category_id"])
        if c is None or c >= len(cats):
            raise ValueError(f"category_id {r['category_id']} is not in the validator's class map")
        out.append({"image_id": by_name[name], "category_id": cats[c], "bbox": list(r["bbox"]), "score": r["score"]})
    return out


def score(gt: dict, dets: list[dict]) -> dict:
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    check_detections(gt, dets)
    dets, inverted = degenerate_to_empty(dets)
    gt = {"info": {}, "licenses": [], **gt}
    keys = ["ap", "ap50", "ap75", "ap_small", "ap_medium", "ap_large", "ar1", "ar10", "ar100", "ar_small", "ar_medium", "ar_large"]
    base = {
        "images": len(gt["images"]), "truths": len(gt["annotations"]), "detections": len(dets),
        "images_without_detections": len({im["id"] for im in gt["images"]} - {d["image_id"] for d in dets}),
        "inverted_boxes": inverted,
    }
    if not dets:
        return {**{k: 0.0 for k in keys}, **base}
    with contextlib.redirect_stdout(io.StringIO()):
        coco_gt = COCO()
        coco_gt.dataset = gt
        coco_gt.createIndex()
        ev = COCOeval(coco_gt, coco_gt.loadRes([dict(d) for d in dets]), "bbox")
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
    return {**{k: (float(v) if v >= 0 else None) for k, v in zip(keys, ev.stats)}, **base}


def main(argv: list[str]) -> None:
    print(json.dumps(score(json.loads(Path(argv[0]).read_text()), json.loads(Path(argv[1]).read_text())), indent=2))


if __name__ == "__main__":
    main(sys.argv[1:])
