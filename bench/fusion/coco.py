"""pycocotools scoring of post-processed dumps, and match records for paired bootstrapping."""

import sys
from pathlib import Path
import numpy as np

sys.path[:0] = [p for p in (str(Path(__file__).resolve().parents[1]),) if p not in sys.path]
from _common import load_coco_quiet, run_cocoeval_quiet  # noqa: E402


class Truth:
    def __init__(self, ann_file):
        self.coco = load_coco_quiet(ann_file)
        self.cat_ids = sorted(self.coco.getCatIds())
        self.id_of_file = {im["file_name"]: im["id"] for im in self.coco.dataset["images"]}
        self.img_ids = sorted(self.coco.getImgIds())


def detections_array(truth, files, results):
    rows, cats = [], np.array(truth.cat_ids, dtype=np.float64)
    for file, (boxes, scores, classes) in zip(files, results):
        if not len(scores): continue
        b, r = boxes.astype(np.float64), np.empty((len(scores), 7))
        r[:, 0], r[:, 1], r[:, 2] = truth.id_of_file[file], b[:, 0], b[:, 1]
        r[:, 3], r[:, 4], r[:, 5], r[:, 6] = b[:, 2] - b[:, 0], b[:, 3] - b[:, 1], scores.astype(np.float64), cats[classes]
        rows.append(r)
    return np.concatenate(rows) if rows else np.zeros((0, 7))


def evaluate(truth, dets, quiet=True): return run_cocoeval_quiet(truth.coco, dets, quiet=quiet)
def eval_results(truth, files, results, quiet=True): return evaluate(truth, detections_array(truth, files, results), quiet=quiet)


def _blocks(scores, imgs, tp, ig):
    """Where each block of sorted records starts, or None if every record is its own block.

    A block of several records is an image's run of equal scores that holds both a hit and a false alarm at some IoU
    threshold. Only there does AP depend on how the copies of a resampled image are ordered.
    """
    new = np.ones(len(scores), dtype=bool); new[1:] = (scores[1:] != scores[:-1]) | (imgs[1:] != imgs[:-1])
    if new.all(): return None
    runs = np.flatnonzero(new); hit, miss = (np.logical_or.reduceat(m & ~ig, runs, axis=1) for m in (tp, ~tp))
    mixed = (hit & miss).any(axis=0)
    return np.flatnonzero(new | ~np.repeat(mixed, np.diff(runs, append=len(new)))) if mixed.any() else None


def _repeat_blocks(blocks, w):
    """Record order and weights that repeat each block of several records as a whole, once per copy of its image."""
    size = np.diff(blocks, append=len(w))
    times = np.where(size > 1, w[blocks], w[blocks] > 0).astype(np.intp, casting="same_kind")  # any integer type
    start, size = np.repeat(blocks, times), np.repeat(size, times)
    order = np.arange(size.sum()) + np.repeat(start - (np.cumsum(size) - size), size)
    return order, np.where(np.repeat(size, size) > 1, 1, w[order])


def match_records(ev):
    """Per-category match records for area 'all' and maxDet 100, for paired image bootstrapping."""
    p = ev.params; n_img, n_area, md = len(p.imgIds), len(p.areaRng), p.maxDets[-1]
    img_pos, recs = {i: k for k, i in enumerate(p.imgIds)}, []
    for ci in range(len(p.catIds)):
        scores, imgs, tp, ig, npig = [], [], [], [], np.zeros(n_img, dtype=np.int64)
        for i in range(n_img):
            if (e := ev.evalImgs[ci * n_area * n_img + i]) is None: continue
            s = np.asarray(e["dtScores"][:md])
            scores.append(s); imgs.append(np.full(len(s), i, dtype=np.int64))
            tp.append(np.asarray(e["dtMatches"])[:, :md] != 0); ig.append(np.asarray(e["dtIgnore"])[:, :md].astype(bool))
            npig[i] = int(np.count_nonzero(np.asarray(e["gtIgnore"]) == 0))
        if not scores: recs.append(None); continue
        scores = np.concatenate(scores); order = np.argsort(-scores, kind="mergesort")
        imgs, tp, ig = np.concatenate(imgs)[order], np.concatenate(tp, axis=1)[:, order], np.concatenate(ig, axis=1)[:, order]
        recs.append({"imgs": imgs, "tp": tp, "ig": ig, "npig": npig, "blocks": _blocks(scores[order], imgs, tp, ig)})
    return recs, img_pos


def ap_from_records(recs, weights, rec_thrs):
    """COCO AP when image k is drawn `weights[k]` (an integer) times, or -1 without eligible ground truth.

    Equals COCOeval on a set with that many copies of each image, ordered by original image id.
    """
    aps = []
    for r in recs:
        if r is None or (npig := float((r["npig"] * weights).sum())) == 0: continue
        w, tp, ig = weights[r["imgs"]], r["tp"], r["ig"]
        if r.get("blocks") is not None: order, w = _repeat_blocks(r["blocks"], w); tp, ig = tp[:, order], ig[:, order]
        w = w.astype(np.float64)
        tp_sum = np.cumsum(np.logical_and(tp, ~ig) * w, axis=1)[:, w > 0]
        fp_sum = np.cumsum(np.logical_and(~tp, ~ig) * w, axis=1)[:, w > 0]
        T, nd = tp_sum.shape; prec_all = np.zeros((T, len(rec_thrs)))
        if nd:
            rc, pr = tp_sum / npig, np.maximum.accumulate((tp_sum / (fp_sum + tp_sum + np.spacing(1)))[:, ::-1], axis=1)[:, ::-1]
            for t in range(T):
                inds = np.searchsorted(rc[t], rec_thrs, side="left"); valid = inds < nd; prec_all[t, valid] = pr[t, inds[valid]]
        aps.append(prec_all.mean())
    return float(np.mean(aps)) if aps else -1.0
