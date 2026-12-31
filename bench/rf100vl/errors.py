"""What costs a detector its AP50: wrong class, loose boxes, duplicates, background or missed objects.

The method follows TIDE (Bolya et al., 2020): name the error behind every false positive, undo one kind of error
at a time and measure how much AP50 rises. The gains do not add up to 1 - AP50 because errors hide each other.
"""

from __future__ import annotations

from collections import Counter

import numpy as np

HIT, NEAR = 0.5, 0.1
KINDS = ("class", "loose", "both", "duplicate", "background", "missed")
# Side of an object in pixels after its image is scaled to the network input.
SIDES = (("under 16 px", 0, 16), ("16-32 px", 16, 32), ("32-96 px", 32, 96), ("96 px and up", 96, float("inf")))
CONFUSION_CONF = 0.25


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU of every [x, y, w, h] box of `a` with every box of `b`."""
    a1, b1 = a[:, None, :2], b[None, :, :2]
    side = np.clip(np.minimum(a1 + a[:, None, 2:], b1 + b[None, :, 2:]) - np.maximum(a1, b1), 0, None)
    inter = side[..., 0] * side[..., 1]
    union = (a[:, 2] * a[:, 3])[:, None] + (b[:, 2] * b[:, 3])[None] - inter
    return np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)


def average_precision(scores: np.ndarray, hits: np.ndarray, positives: int) -> float | None:
    """COCO's 101-point AP. None for a class without objects."""
    if positives <= 0:
        return None
    if not len(scores):
        return 0.0
    hits = hits[np.argsort(-scores, kind="mergesort")]
    tp = np.cumsum(hits, dtype=float)
    precision = tp / (np.arange(1, len(hits) + 1) + np.spacing(1))
    precision = np.maximum.accumulate(precision[::-1])[::-1]
    at = np.searchsorted(tp / positives, np.linspace(0, 1, 101), side="left")
    return float(np.where(at < len(hits), precision[np.minimum(at, len(hits) - 1)], 0).mean())


def _collect(ev, gt: dict):
    """All counted detections by image and then by their order in the file, and all counted truths, with their matches."""
    images, cats = ev.params.imgIds, ev.params.catIds
    stride, areas = len(images), len(ev.params.areaRng)
    box_of = {i: a["bbox"] for i, a in ev.cocoDt.anns.items()}
    image_index, cat_index = {i: n for n, i in enumerate(images)}, {c: k for k, c in enumerate(cats)}
    crowd = np.array([bool(a["iscrowd"]) for a in gt["annotations"]], dtype=bool)
    truth = {
        "image": np.array([image_index[a["image_id"]] for a in gt["annotations"]], dtype=int),
        "cat": np.array([cat_index[a["category_id"]] for a in gt["annotations"]], dtype=int),
        "box": np.array([a["bbox"] for a in gt["annotations"]], dtype=float).reshape(-1, 4),
        "at": np.zeros((len(ev.params.iouThrs), len(gt["annotations"])), dtype=bool),
    }
    image, cat, box, value, hit, number = [], [], [], [], [], []
    for k in range(len(cats)):
        for i in range(stride):
            row = ev.evalImgs[k * areas * stride + i]
            if row is None:
                continue
            if row["gtIds"]:  # annotation ids are 1.. in file order, see scoring._truth
                truth["at"][:, np.asarray(row["gtIds"], dtype=int) - 1] = np.asarray(row["gtMatches"]) > 0
            if not row["dtIds"]:
                continue
            for d, score, match, ignored in zip(row["dtIds"], row["dtScores"], row["dtMatches"][0], row["dtIgnore"][0]):
                if not ignored:
                    image.append(i); cat.append(k); box.append(box_of[d]); value.append(score); hit.append(match > 0); number.append(d)
    det = {"image": np.array(image, dtype=int), "cat": np.array(cat, dtype=int), "box": np.array(box, dtype=float).reshape(-1, 4),
           "score": np.array(value, dtype=float), "hit": np.array(hit, dtype=bool)}
    # COCOeval breaks ties in score by this order. It must not depend on the class, which _repair changes.
    order = np.lexsort((np.array(number, dtype=int), det["image"]))
    det = {k: v[order] for k, v in det.items()}
    truth = {k: v[..., ~crowd] if k == "at" else v[~crowd] for k, v in truth.items()}
    return det, truth


def _by_image(image: np.ndarray, images: int) -> list[np.ndarray]:
    """The row numbers of each image."""
    order = np.argsort(image, kind="stable")
    return np.split(order, np.searchsorted(image[order], np.arange(1, images)))


def _classify(det: dict, truth: dict, images: int):
    """The error kind of each false positive (-1 for a hit), the truth it points at, and which truths any box covers."""
    kind, target = np.full(len(det["score"]), -1), np.full(len(det["score"]), -1)
    covered = np.zeros(len(truth["cat"]), dtype=bool)
    for ds, ts in zip(_by_image(det["image"], images), _by_image(truth["image"], images)):
        if not len(ds):
            continue
        wrong = ~det["hit"][ds]
        if not len(ts):
            kind[ds[wrong]] = KINDS.index("background"); continue
        iou = iou_matrix(det["box"][ds], truth["box"][ts])
        covered[ts] = iou.max(axis=0) >= HIT
        same = det["cat"][ds][:, None] == truth["cat"][ts][None]
        own, other = np.where(same, iou, -1.0), np.where(same, -1.0, iou)
        own_best, other_best = own.max(axis=1), other.max(axis=1)
        # A hit on an object of its own class can only be a repeat: the matcher would have used a free object.
        found = np.select([own_best >= HIT, other_best >= HIT, own_best >= NEAR, other_best >= NEAR],
                          [KINDS.index(k) for k in ("duplicate", "class", "loose", "both")], KINDS.index("background"))
        kind[ds] = np.where(wrong, found, -1)
        points = np.select([found == KINDS.index("class"), found == KINDS.index("loose")], [other.argmax(axis=1), own.argmax(axis=1)], -1)
        target[ds] = np.where(wrong & (points >= 0), ts[points], -1)
    return kind, target, covered


def _repair(which: int, det: dict, truth: dict, kind: np.ndarray, target: np.ndarray):
    """Turn errors of one kind into hits. Each missed object can be recovered once, by its best-scored box; the rest go."""
    keep, hit, cat = kind != which, det["hit"].copy(), det["cat"].copy()
    taken = truth["at"][0].copy()
    rows = np.flatnonzero(kind == which)
    for d in rows[np.argsort(-det["score"][rows], kind="stable")]:
        t = target[d]
        if t >= 0 and not taken[t]:
            taken[t] = keep[d] = hit[d] = True
            cat[d] = truth["cat"][t]
    return keep, hit, cat


def breakdown(ev, gt: dict, *, imgsz: int = 640) -> dict:
    """Explain an evaluated COCOeval whose first area range is `all` and whose first IoU threshold is 0.5."""
    det, truth = _collect(ev, gt)
    kind, target, covered = _classify(det, truth, len(ev.params.imgIds))
    found, n_cats = truth["at"][0], len(ev.params.catIds)
    positives = np.bincount(truth["cat"], minlength=n_cats)

    def ap50(keep, hit, cat, positives=positives, complete=np.zeros(n_cats, dtype=bool)):
        rows = [np.flatnonzero(keep & (cat == k)) for k in range(n_cats)]
        values = [1.0 if complete[k] else average_precision(det["score"][r], hit[r], int(positives[k])) for k, r in enumerate(rows)]
        values = [v for v in values if v is not None]
        return float(np.mean(values)) if values else 0.0

    everything = np.ones(len(kind), dtype=bool)
    base = ap50(everything, det["hit"], det["cat"])
    reference = ev.eval["precision"][0, :, :, 0, -1]
    reference = float(reference[reference > -1].mean()) if (reference > -1).any() else 0.0
    if abs(base - reference) > 1e-9:
        raise RuntimeError(f"the error breakdown computes AP50 {base}, pycocotools {reference}")
    if (found & ~covered).any():
        raise RuntimeError(f"pycocotools matched {int((found & ~covered).sum())} objects that no box covers by this module's IoU")

    gain = {k: ap50(*_repair(i, det, truth, kind, target)) - base for i, k in enumerate(KINDS[:2])}
    gain |= {k: ap50(kind != i, det["hit"], det["cat"]) - base for i, k in enumerate(KINDS[:5]) if i >= 2}
    pointed = np.zeros(len(found), dtype=bool)
    pointed[target[target >= 0]] = True
    lost = ~found & ~pointed
    left = positives - np.bincount(truth["cat"][lost], minlength=n_cats)
    gain["missed"] = ap50(everything, det["hit"], det["cat"], left, (positives > 0) & (left == 0)) - base
    counts = Counter(KINDS[k] for k in kind[kind >= 0].tolist())
    names = {k: c["name"] for k, c in enumerate(ev.cocoGt.loadCats(ev.params.catIds))}
    mixed = Counter((names[truth["cat"][target[d]]], names[det["cat"][d]]) for d in np.flatnonzero((kind == 0) & (det["score"] >= CONFUSION_CONF)))
    side_of = {im["id"]: imgsz / max(im["width"], im["height"]) for im in gt["images"]}
    side = np.sqrt(truth["box"][:, 2] * truth["box"][:, 3]) * np.array([side_of[i] for i in ev.params.imgIds])[truth["image"]]
    sizes = []
    for name, lo, hi in SIDES:
        rows = (side >= lo) & (side < hi)
        sizes.append({"side": name, "boxes": int(rows.sum()), "found50": int(found[rows].sum()), "found75": int(truth["at"][5, rows].sum()), "covered50": int(covered[rows].sum())})
    return {
        "errors": {"ap50_gain": gain, "count": {**{k: counts.get(k, 0) for k in KINDS[:5]}, "missed": int(lost.sum())}},
        "covered50": float(covered.mean()) if len(covered) else None,
        "confusions": [{"truth": t, "predicted": p, "count": n} for (t, p), n in sorted(mixed.items(), key=lambda r: (-r[1], r[0]))[:5]],
        "input_sizes": sizes,
    }
