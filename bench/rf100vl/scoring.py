"""Score one dataset's detections with pycocotools at 500 boxes, and explain what costs AP.

python bench/rf100vl/scoring.py test/_annotations.coco.json predictions.json
"""

from __future__ import annotations

import contextlib, importlib.util, io, json, math, sys
from collections import Counter
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(p) for p in (_HERE, _HERE.parent) if str(p) not in sys.path]

from _common import cli, load_coco_quiet, read_json  # noqa: E402


def _sibling(alias: str, path: Path):
    """Import a script of another bench folder without putting its folder (and its common names) on sys.path."""
    spec = importlib.util.spec_from_file_location(alias, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_finetune = _sibling("rf100vl_finetune_scorer", _HERE.parent / "finetune" / "scorer.py")
missing, require = _finetune.missing, _finetune.require

CAP, COCO_CAP = 500, 100
AREAS = ("all", "small", "medium", "large")


def _truth(gt: dict) -> dict:
    """`gt` with what pycocotools needs. Annotation ids are renumbered from 1 because it reads id 0 as "no match"."""
    anns = [{**a, "id": i, "iscrowd": a.get("iscrowd", 0), "area": a.get("area", a["bbox"][2] * a["bbox"][3])} for i, a in enumerate(gt["annotations"], 1)]
    return {"info": {}, "licenses": [], **gt, "annotations": anns}


def _check(gt: dict, dets: list[dict]) -> list[dict]:
    _finetune.check_detections(gt, dets)
    if bad := next((d for d in dets if not all(map(math.isfinite, (*d["bbox"], d["score"])))), None):
        raise ValueError(f"a detection has a value that is not finite: {bad}")
    per_image = Counter(d["image_id"] for d in dets)
    if per_image and max(per_image.values()) > CAP:
        raise ValueError(f"an image has {max(per_image.values())} detections; the protocol allows {CAP}")
    return _finetune.degenerate_to_empty(dets)[0]


def _coco_eval(coco, dets: list[dict], caps: list[int], areas: int):
    from pycocotools.cocoeval import COCOeval
    with contextlib.redirect_stdout(io.StringIO()):
        if dets:
            found = coco.loadRes([dict(d) for d in dets])
        else:  # loadRes refuses an empty list
            found = load_coco_quiet({**coco.dataset, "annotations": []})
        ev = COCOeval(coco, found, "bbox")
        ev.params.maxDets = caps
        ev.params.areaRng, ev.params.areaRngLbl = ev.params.areaRng[:areas], ev.params.areaRngLbl[:areas]
        ev.evaluate(); ev.accumulate()
    return ev


def _mean(a) -> float | None:
    """Mean over the classes that have objects; COCOeval marks the others with -1."""
    a = a[a > -1]
    return float(a.mean()) if a.size else None


def _metrics(ev, cap: int) -> dict:
    # COCOeval.summarize() has 100 boxes built in for AP, so the arrays are read directly.
    m = ev.params.maxDets.index(cap)
    precision, recall = ev.eval["precision"][..., m], ev.eval["recall"][..., m]
    out = {"ap": _mean(precision[:, :, :, 0]), "ap50": _mean(precision[0, :, :, 0]), "ap75": _mean(precision[5, :, :, 0])}
    out |= {f"ap_{name}": _mean(precision[:, :, :, a]) for a, name in enumerate(AREAS) if a and a < precision.shape[3]}
    return {**out, "ar": _mean(recall[:, :, 0]), "recall50": _mean(recall[0, :, 0])}


def best_per_image(dets: list[dict], n: int) -> list[dict]:
    """The `n` highest scores of each image over all classes."""
    by: dict = {}
    for d in dets:
        by.setdefault(d["image_id"], []).append(d)
    return [d for rows in by.values() for d in sorted(rows, key=lambda d: -d["score"])[:n]]


def score(gt: dict, dets: list[dict], *, imgsz: int = 640) -> dict:
    """AP at both caps, recall, per-class AP and the error breakdown. All values are fractions of 1."""
    import errors
    gt = _truth(gt)
    dets = _check(gt, dets)
    coco = load_coco_quiet(gt)
    ev = _coco_eval(coco, dets, [1, 10, COCO_CAP, CAP], len(AREAS))
    full, coco100 = _metrics(ev, CAP), _metrics(ev, COCO_CAP)
    per_image = Counter(d["image_id"] for d in dets)
    kept = best_per_image(dets, COCO_CAP)
    image100 = full if len(kept) == len(dets) else _metrics(_coco_eval(coco, kept, [1, 10, COCO_CAP], 1), COCO_CAP)
    precision = ev.eval["precision"][:, :, :, 0, -1]
    names, truths = {c["id"]: c["name"] for c in gt["categories"]}, Counter(a["category_id"] for a in gt["annotations"])
    return {
        "images": len(gt["images"]), "boxes": len(gt["annotations"]), "detections": len(dets),
        "images_at_cap": sum(n >= CAP for n in per_image.values()),
        "metrics": full, "coco100": coco100, "image100": {k: image100[k] for k in ("ap", "ap50")},
        "ap_by_iou": [_mean(p) for p in precision],
        "classes": [{"name": names[c], "boxes": truths[c], "ap": _mean(precision[:, :, k]), "ap50": _mean(precision[0, :, k])} for k, c in enumerate(ev.params.catIds)],
        **errors.breakdown(ev, gt, imgsz=imgsz),
    }


def main(argv: list[str] | None = None) -> int:
    args = cli([("truth", {"type": Path}), ("predictions", {"type": Path}), ("--imgsz", {"type": int, "default": 640})], __doc__, argv, raw=True)
    require()
    print(json.dumps(score(read_json(args.truth), read_json(args.predictions), imgsz=args.imgsz), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
