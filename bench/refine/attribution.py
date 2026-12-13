"""Attribute AP changes across matched/unmatched subsets, score bands, and IoU bands."""

import os, sys
from pathlib import Path
import numpy as np

sys.path[:0] = [str(p) for p in (Path(__file__).resolve().parent, Path(__file__).resolve().parents[1], Path(__file__).resolve().parents[1] / "fusion") if str(p) not in sys.path]
from _common import cli  # noqa: E402
from data import FeatureDump  # noqa: E402
from evaluate import score_variants  # noqa: E402


def main():
    a = cli(("dump", "gt", "refined", ("--only", {"nargs": "+", "help": "score only these variants"})))
    d = FeatureDump(a.dump, os.path.join(a.dump, "boxes.npz"))
    box, ref, gi, sc = np.asarray(d.t["box"]), np.load(a.refined), np.asarray(d.t["gt_iou"]), np.asarray(d.t["score"])
    m = gi >= 0.3
    w, h = np.maximum(box[:, 2] - box[:, 0], 1), np.maximum(box[:, 3] - box[:, 1], 1)
    rel = (np.abs(ref - box) / np.stack([w, h, w, h], 1)).max(1)
    print(f"boxes {len(box)}, matched {m.sum()}; relative move: matched median {np.median(rel[m]):.4f} "
          f"p99 {np.percentile(rel[m], 99):.4f}; unmatched median {np.median(rel[~m]):.4f} p99 {np.percentile(rel[~m], 99):.4f}")
    inv = (ref[:, 2] <= ref[:, 0]) | (ref[:, 3] <= ref[:, 1])
    print(f"inverted or empty refined boxes: {inv.sum()} ({inv[m].sum()} matched)")
    import torch
    from refiner import box_iou
    gt = np.asarray(d.t["gt"])
    better = m & (box_iou(torch.from_numpy(ref), torch.from_numpy(gt)).numpy() > box_iou(torch.from_numpy(box), torch.from_numpy(gt)).numpy())
    variants = {
        "Bstar": box, "all": ref, "matched-only": np.where(m[:, None], ref, box), "unmatched-only": np.where(m[:, None], box, ref),
        **{f"score[{lo},{hi})": np.where(((sc >= lo) & (sc < hi))[:, None], ref, box) for lo, hi in ((0, 0.05), (0.05, 0.25), (0.25, 1.01))},
        **{f"gt_iou[{lo},{hi})": np.where(((gi >= lo) & (gi < hi))[:, None], ref, box) for lo, hi in ((0.3, 0.6), (0.6, 0.8), (0.8, 1.01))},
        "oracle-gate": np.where(better[:, None], ref, box),
    }
    score_variants(d, a.gt, {k: v for k, v in variants.items() if not a.only or k in a.only}, width=16)


if __name__ == "__main__":
    main()
