"""Generate seeded pycocotools reference fixtures for FOLO's keypoint (OKS) and mask AP.

Needs pycocotools and numpy. Run from the repository root: python -I bench/parity/task_reference.py
"""

import contextlib
import io
import json
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(p) for p in Path(__file__).resolve().parents[:2]]

from _common import load_coco_quiet  # noqa: E402

OUT_DIR = Path(__file__).resolve().parents[2] / "crates/folo-vision/tests/fixtures/coco_tasks"
NUM_CLASSES = 2
WIDTH, HEIGHT = 48, 40


def snap(v, q=0.25):
    """Coordinates are multiples of a power of two, so that both sides see identical inputs."""
    return (np.round(np.asarray(v) / q) * q).tolist()


def score(rng, lo, hi):
    return round(float(rng.uniform(lo, hi)), 2)


def pose_image(rng, index):
    truths, preds = [], []
    for _ in range(int(rng.integers(0, 6))):
        w, h = rng.uniform(20, 160, 2)
        x, y = rng.uniform(0, 400, 2)
        bbox = snap([x, y, w, h])
        points = np.stack([rng.uniform(x, x + w, 17), rng.uniform(y, y + h, 17)], 1)
        seen = rng.choice([0, 1, 2], 17, p=[0.3, 0.2, 0.5])
        kind = rng.random()
        if kind < 0.15:  # Nothing labelled: COCO ignores it and measures distances from its box.
            seen[:] = 0
        crowd = int(kind > 0.92)
        cls = int(rng.integers(NUM_CLASSES))
        keypoints = [[*snap(p), int(v)] if v else [0.0, 0.0, 0] for p, v in zip(points, seen)]
        area = float(snap(w * h * rng.uniform(0.3, 0.8)))
        truths.append({"class": cls, "bbox": bbox, "area": area, "keypoints": keypoints, "crowd": crowd})
        for _ in range(int(rng.choice([0, 1, 2, 3], p=[0.1, 0.6, 0.2, 0.1]))):
            noise = rng.normal(0, rng.uniform(0.01, 0.12) * np.sqrt(w * h), (17, 2))
            wrong = rng.random() < 0.1
            preds.append({
                "class": int(rng.integers(NUM_CLASSES)) if wrong else cls,
                "score": score(rng, 0.2, 1.0),
                "keypoints": snap(points + noise),
            })
    # The first image has more detections than COCO's limit of 20.
    for _ in range(45 if index == 0 else int(rng.integers(0, 4))):
        points = rng.uniform(0, 500, (17, 2))
        preds.append({"class": int(rng.integers(NUM_CLASSES)), "score": score(rng, 0.0, 0.7), "keypoints": snap(points)})
    return {"truths": truths, "preds": preds}


def blob(rng, center, radii):
    """An ellipse with a wavy edge."""
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH] + 0.5
    dx, dy = (xs - center[0]) / radii[0], (ys - center[1]) / radii[1]
    wave = 1 + 0.25 * np.sin(int(rng.integers(2, 6)) * np.arctan2(dy, dx) + rng.uniform(0, 6))
    return np.hypot(dx, dy) < wave


def runs(mask):
    """Row-major run lengths, starting with the pixels that are off."""
    flat = mask.reshape(-1).astype(int)
    edges = np.flatnonzero(np.diff(flat, prepend=0))
    return np.diff(np.concatenate([[0], edges, [flat.size]])).tolist()


def mask_image(rng, index):
    truths, preds = [], []
    for _ in range(int(rng.integers(0, 5))):
        center, radii = rng.uniform([4, 4], [WIDTH - 4, HEIGHT - 4]), rng.uniform(2, 14, 2)
        mask, cls = blob(rng, center, radii), int(rng.integers(NUM_CLASSES))
        if not mask.any():
            continue
        truths.append({"class": cls, "mask": mask})
        for _ in range(int(rng.choice([0, 1, 2], p=[0.15, 0.65, 0.2]))):
            near = blob(rng, center + rng.normal(0, 1.0, 2), radii * rng.uniform(0.8, 1.2, 2))
            keep = mask if rng.random() < 0.2 else near
            preds.append({"class": cls, "score": score(rng, 0.2, 1.0), "mask": keep})
    for _ in range(int(rng.integers(0, 3))):
        far = blob(rng, rng.uniform([0, 0], [WIDTH, HEIGHT]), rng.uniform(1, 10, 2))
        preds.append({"class": int(rng.integers(NUM_CLASSES)), "score": score(rng, 0.0, 0.6), "mask": far})
    return {"truths": truths, "preds": preds}


def report(evaluator):
    precision = evaluator.eval["precision"][:, :, :, 0, -1]  # threshold, recall, class
    recall = evaluator.eval["recall"][:, :, 0, -1]
    return {
        "map_per_iou": precision.mean(axis=(1, 2)).tolist(),
        "map50_95": float(precision.mean()),
        "recall": float(recall.mean()),
        "per_class": precision.mean(axis=1).T.tolist(),
    }


def evaluate(images, kind, truth_fields, pred_fields):
    from pycocotools.cocoeval import COCOeval

    annotations, results = [], []
    for i, image in enumerate(images):
        for t in image["truths"]:
            shared = {"id": len(annotations) + 1, "image_id": i + 1, "category_id": t["class"] + 1}
            annotations.append({**shared, "iscrowd": t.get("crowd", 0), **truth_fields(t)})
        for p in image["preds"]:
            results.append({"image_id": i + 1, "category_id": p["class"] + 1, "score": p["score"], **pred_fields(p)})
    gt = load_coco_quiet({
        "info": {},
        "images": [{"id": i + 1, "width": 640, "height": 640} for i in range(len(images))],
        "categories": [{"id": c + 1, "name": str(c)} for c in range(NUM_CLASSES)],
        "annotations": annotations,
    })
    with contextlib.redirect_stdout(io.StringIO()):
        evaluator = COCOeval(gt, gt.loadRes(results), kind)
        evaluator.evaluate()
        evaluator.accumulate()
    return evaluator


def write(name, header, images):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = ",\n".join(json.dumps(i, separators=(",", ":")) for i in images)
    head = json.dumps(header, separators=(",", ":"))[:-1]
    (OUT_DIR / f"{name}.json").write_text(f'{head},"images":[\n{rows}\n]}}\n', encoding="utf-8", newline="\n")


def main():
    rng = np.random.default_rng(7)
    images = [pose_image(rng, i) for i in range(16)]
    ev = evaluate(
        images,
        "keypoints",
        lambda t: {
            "bbox": t["bbox"],
            "area": t["area"],
            "keypoints": sum(t["keypoints"], []),
            "num_keypoints": sum(k[2] > 0 for k in t["keypoints"]),
        },
        lambda p: {"keypoints": [v for k in p["keypoints"] for v in (*k, 1.0)]},
    )
    # COCOeval's OKS of the best 20 detections of a class, in order of score.
    for i, image in enumerate(images):
        image["oks"] = [np.asarray(ev.ious[i + 1, c + 1]).tolist() for c in range(NUM_CLASSES)]
    write("keypoints", {"classes": NUM_CLASSES, "coco": report(ev)}, images)

    from pycocotools import mask as mask_utils

    rng = np.random.default_rng(8)
    images = [mask_image(rng, i) for i in range(16)]

    def rle(m):
        code = mask_utils.encode(np.asfortranarray(m["mask"].astype(np.uint8)))
        return {"segmentation": code, "area": float(m["mask"].sum())}

    ev = evaluate(images, "segm", lambda t: {**rle(t), "bbox": [0, 0, 1, 1]}, lambda p: {"segmentation": rle(p)["segmentation"]})
    for m in (m for i in images for m in i["truths"] + i["preds"]):
        m["mask"] = runs(m["mask"])
    write("masks", {"classes": NUM_CLASSES, "size": [WIDTH, HEIGHT], "coco": report(ev)}, images)


if __name__ == "__main__":
    main()
