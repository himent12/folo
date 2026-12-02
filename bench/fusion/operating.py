"""User-facing operating point (`folo predict` at conf 0.25) with and without box fusion."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import numpy as np

sys.path[:0] = [str(p) for p in (Path(__file__).resolve().parent, Path(__file__).resolve().parents[1]) if str(p) not in sys.path]

from _common import load_coco_truths, load_json_arg, write_json  # noqa: E402
from dump import Dump  # noqa: E402
from post import postprocess  # noqa: E402

_D = _CFGS = None


def _init(dump_path, cfgs):
    global _D, _CFGS
    _D, _CFGS = Dump(dump_path), cfgs


def _post(i):
    im = _D.image(i)
    return im.file, [postprocess(im, c) for c in _CFGS]


def iou_xyxy(a, b, crowd=None):
    a, b = a.astype(np.float64), b.astype(np.float64)
    inter = (
        np.clip(np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0]), 0, None)
        * np.clip(np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1]), 0, None)
    )
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    union = area_a[:, None] + ((b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]))[None, :] - inter
    if crowd is not None:
        union = np.where(crowd[None, :], np.broadcast_to(area_a[:, None], union.shape), union)
    return np.where(union > 0, inter / np.where(union > 0, union, 1), 0.0)


def match(boxes, scores, classes, gt_boxes, gt_classes, gt_crowd):
    n = len(scores)
    best, ignore = np.zeros(n), np.zeros(n, dtype=bool)
    for c in np.unique(classes):
        d = np.nonzero(classes == c)[0]
        d = d[np.argsort(-scores[d], kind="stable")]
        g = np.nonzero(gt_classes == c)[0]
        if len(g) == 0:
            continue
        crowd = gt_crowd[g]
        iou, used = iou_xyxy(boxes[d], gt_boxes[g], crowd), np.zeros(len(g), dtype=bool)
        for r, k in enumerate(d):
            cand = np.where(~used & ~crowd, iou[r], -1.0)
            j = int(np.argmax(cand)) if len(cand) else -1
            if j >= 0 and cand[j] >= 0.5:
                used[j], best[k] = True, cand[j]
            elif crowd.any() and np.max(np.where(crowd, iou[r], 0.0)) >= 0.5:
                ignore[k] = True
    return best, ignore


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", required=True)
    ap.add_argument("--gt", required=True)
    ap.add_argument("--configs", required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out")
    a = ap.parse_args()
    cfgs = load_json_arg(a.configs)
    gt, id_of, truths = load_coco_truths(a.gt, include_crowd=True)
    n_truth = sum(1 for an in gt["annotations"] if not an["iscrowd"])
    with ProcessPoolExecutor(a.workers, initializer=_init, initargs=(a.dump, cfgs)) as ex:
        results = list(ex.map(_post, range(len(Dump(a.dump))), chunksize=16))
    rows = []
    for k, c in enumerate(cfgs):
        n = tp = tp75 = ign = 0
        ious = []
        for file, outs in results:
            boxes, scores, classes = outs[k]
            t = np.array(truths.get(id_of[file], []), dtype=np.float64).reshape(-1, 6)
            best, ignore = match(boxes, scores, classes, t[:, :4], t[:, 4].astype(np.int64), t[:, 5] > 0)
            n += len(scores)
            ign += int(ignore.sum())
            tp += int((best >= 0.5).sum())
            tp75 += int((best >= 0.75).sum())
            ious.extend(best[best >= 0.5].tolist())
        scored = n - ign
        row = {
            "name": c["name"], "detections": n, "crowd_matched": ign, "tp50": tp,
            "precision50": tp / max(scored, 1), "precision75": tp75 / max(scored, 1), "recall50": tp / n_truth,
            "mean_iou_tp": float(np.mean(ious)) if ious else 0.0,
        }
        rows.append(row)
        print(f"{c['name']:<12} dets {n:7d}  P50 {row['precision50']:.4f}  P75 {row['precision75']:.4f}  "
              f"R50 {row['recall50']:.4f}  mean IoU of TPs {row['mean_iou_tp']:.4f}")
    if a.out:
        write_json(a.out, rows, indent=1)


if __name__ == "__main__":
    main()
