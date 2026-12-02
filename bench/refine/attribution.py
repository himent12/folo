"""Attribute AP changes across matched/unmatched subsets, score bands, and IoU bands."""

import argparse
import os
from pathlib import Path
import sys

import numpy as np

sys.path[:0] = [str(p) for p in (Path(__file__).resolve().parent, Path(__file__).resolve().parents[1], Path(__file__).resolve().parents[1] / "fusion") if str(p) not in sys.path]

from _common import fmt_ap_line  # noqa: E402
import coco  # noqa: E402
from data import FeatureDump  # noqa: E402
from evaluate import detections  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dump")
    ap.add_argument("gt")
    ap.add_argument("refined")
    ap.add_argument("--only", nargs="+", help="score only these variants")
    a = ap.parse_args()
    d, truth = FeatureDump(a.dump, os.path.join(a.dump, "boxes.npz")), coco.Truth(a.gt)
    files, box, ref, m = [m["file"] for m in d.images], np.asarray(d.t["box"]), np.load(a.refined), np.asarray(d.t["gt_iou"]) >= 0.3
    w, h = np.maximum(box[:, 2] - box[:, 0], 1), np.maximum(box[:, 3] - box[:, 1], 1)
    rel = (np.abs(ref - box) / np.stack([w, h, w, h], 1)).max(1)
    print(f"boxes {len(box)}, matched {m.sum()}; relative move: matched median {np.median(rel[m]):.4f} "
          f"p99 {np.percentile(rel[m], 99):.4f}; unmatched median {np.median(rel[~m]):.4f} p99 {np.percentile(rel[~m], 99):.4f}")
    inv = (ref[:, 2] <= ref[:, 0]) | (ref[:, 3] <= ref[:, 1])
    print(f"inverted or empty refined boxes: {inv.sum()} ({inv[m].sum()} matched)")
    variants = {"Bstar": box, "all": ref, "matched-only": np.where(m[:, None], ref, box), "unmatched-only": np.where(m[:, None], box, ref)}
    sc, gi = np.asarray(d.t["score"]), np.asarray(d.t["gt_iou"])
    for lo, hi in ((0, 0.05), (0.05, 0.25), (0.25, 1.01)):
        variants[f"score[{lo},{hi})"] = np.where(((sc >= lo) & (sc < hi))[:, None], ref, box)
    for lo, hi in ((0.3, 0.6), (0.6, 0.8), (0.8, 1.01)):
        variants[f"gt_iou[{lo},{hi})"] = np.where(((gi >= lo) & (gi < hi))[:, None], ref, box)
    import torch
    from refiner import box_iou

    gt = np.asarray(d.t["gt"])
    better = m & (box_iou(torch.from_numpy(ref), torch.from_numpy(gt)).numpy() > box_iou(torch.from_numpy(box), torch.from_numpy(gt)).numpy())
    variants["oracle-gate"] = np.where(better[:, None], ref, box)
    if a.only:
        variants = {k: v for k, v in variants.items() if k in a.only}
    for name, b in variants.items():
        s = coco.evaluate(truth, coco.detections_array(truth, files, detections(d, b.astype(np.float32)))).stats
        print(fmt_ap_line(name, s, width=16), flush=True)


if __name__ == "__main__":
    main()
