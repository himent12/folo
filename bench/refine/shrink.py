"""COCO AP of B* + lambda * (refined - B*) from saved refined boxes (CPU only)."""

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
    ap.add_argument("--lam", type=float, nargs="+", default=[0.25, 0.5, 0.75])
    a = ap.parse_args()
    d, truth = FeatureDump(a.dump, os.path.join(a.dump, "boxes.npz")), coco.Truth(a.gt)
    files, box, ref = [m["file"] for m in d.images], np.asarray(d.t["box"]), np.load(a.refined)
    for lam in a.lam:
        b = (box + lam * (ref - box)).astype(np.float32)
        s = coco.evaluate(truth, coco.detections_array(truth, files, detections(d, b))).stats
        print(fmt_ap_line(f"lambda {lam:<5}", s), flush=True)


if __name__ == "__main__":
    main()
