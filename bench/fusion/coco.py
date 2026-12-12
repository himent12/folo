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
        if len(scores) == 0:
            continue
        b, r = boxes.astype(np.float64), np.empty((len(scores), 7))
        r[:, 0], r[:, 1], r[:, 2] = truth.id_of_file[file], b[:, 0], b[:, 1]
        r[:, 3], r[:, 4], r[:, 5], r[:, 6] = b[:, 2] - b[:, 0], b[:, 3] - b[:, 1], scores.astype(np.float64), cats[classes]
        rows.append(r)
    return np.concatenate(rows) if rows else np.zeros((0, 7))


def evaluate(truth, dets, quiet=True):
    return run_cocoeval_quiet(truth.coco, dets, quiet=quiet)


def eval_results(truth, files, results, quiet=True):
    return evaluate(truth, detections_array(truth, files, results), quiet=quiet)


def match_records(ev):
    """Per-category match records for area 'all' and maxDet 100, for paired image bootstrapping."""
    p = ev.params
    n_img, n_area, md = len(p.imgIds), len(p.areaRng), p.maxDets[-1]
    img_pos, recs = {i: k for k, i in enumerate(p.imgIds)}, []
    for ci in range(len(p.catIds)):
        scores, imgs, tp, ig, npig = [], [], [], [], np.zeros(n_img, dtype=np.int64)
        for i in range(n_img):
            if (e := ev.evalImgs[ci * n_area * n_img + i]) is None:
                continue
            s = np.asarray(e["dtScores"][:md])
            scores.append(s); imgs.append(np.full(len(s), i, dtype=np.int64))
            tp.append(np.asarray(e["dtMatches"])[:, :md] != 0); ig.append(np.asarray(e["dtIgnore"])[:, :md].astype(bool))
            npig[i] = int(np.count_nonzero(np.asarray(e["gtIgnore"]) == 0))
        if not scores:
            recs.append(None); continue
        order = np.argsort(-np.concatenate(scores), kind="mergesort")
        recs.append({"imgs": np.concatenate(imgs)[order], "tp": np.concatenate(tp, axis=1)[:, order],
                     "ig": np.concatenate(ig, axis=1)[:, order], "npig": npig})
    return recs, img_pos


def ap_from_records(recs, weights, rec_thrs):
    aps = []
    for r in recs:
        if r is None or (npig := float((r["npig"] * weights).sum())) == 0:
            continue
        w = weights[r["imgs"]].astype(np.float64)
        tp_sum = np.cumsum(np.logical_and(r["tp"], ~r["ig"]) * w, axis=1)[:, w > 0]
        fp_sum = np.cumsum(np.logical_and(~r["tp"], ~r["ig"]) * w, axis=1)[:, w > 0]
        T, nd = tp_sum.shape
        prec_all = np.zeros((T, len(rec_thrs)))
        if nd:
            rc = tp_sum / npig
            pr = np.maximum.accumulate((tp_sum / (fp_sum + tp_sum + np.spacing(1)))[:, ::-1], axis=1)[:, ::-1]
            for t in range(T):
                inds = np.searchsorted(rc[t], rec_thrs, side="left")
                valid = inds < nd
                prec_all[t, valid] = pr[t, inds[valid]]
        aps.append(prec_all.mean())
    return float(np.mean(aps)) if aps else -1.0
