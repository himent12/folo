"""Confidence gates (z-threshold and James-Stein shrinkage) on saved per-side refiner distributions."""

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

N = np.array([-1.0, -1.0, 1.0, 1.0], dtype=np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dump")
    ap.add_argument("gt")
    ap.add_argument("refined")
    ap.add_argument("--z", type=float, nargs="*", default=[0.5, 1.0, 1.5])
    ap.add_argument("--js", type=float, nargs="*", default=[1.0, 2.0])
    a = ap.parse_args()
    d, truth = FeatureDump(a.dump, os.path.join(a.dump, "boxes.npz")), coco.Truth(a.gt)
    files, box, z = [m["file"] for m in d.images], np.asarray(d.t["box"]), np.load(a.refined[:-4] + "-dist.npz")
    s, mu, sd = z["scale"], z["mean"], z["std"]
    ratio = np.abs(mu) / np.maximum(sd, 1e-6)
    print(f"|E|/std quantiles 10/50/90%: {np.percentile(ratio, [10, 50, 90]).round(3)}")
    variants = {
        **{f"z{c}": np.where(ratio > c, mu, 0.0) for c in a.z},
        **{f"js{c}": mu * np.maximum(0.0, 1 - c * sd ** 2 / np.maximum(mu ** 2, 1e-12)) for c in a.js},
    }
    for name, r in variants.items():
        st = coco.evaluate(truth, coco.detections_array(truth, files, detections(d, (box + N * s * r).astype(np.float32)))).stats
        print(fmt_ap_line(f"{name:<8} sides moved {(r != 0).mean():.3f} ", st), flush=True)


if __name__ == "__main__":
    main()
