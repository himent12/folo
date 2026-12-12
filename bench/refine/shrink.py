"""COCO AP of B* + lambda * (refined - B*) from saved refined boxes (CPU only)."""

import os, sys
from pathlib import Path
import numpy as np

sys.path[:0] = [str(p) for p in (Path(__file__).resolve().parent, Path(__file__).resolve().parents[1], Path(__file__).resolve().parents[1] / "fusion") if str(p) not in sys.path]
from _common import cli  # noqa: E402
from data import FeatureDump  # noqa: E402
from evaluate import score_variants  # noqa: E402


def main():
    a = cli(("dump", "gt", "refined", ("--lam", {"type": float, "nargs": "+", "default": [0.25, 0.5, 0.75]})))
    d = FeatureDump(a.dump, os.path.join(a.dump, "boxes.npz"))
    box, ref = np.asarray(d.t["box"]), np.load(a.refined)
    score_variants(d, a.gt, {f"lambda {lam:<5}": box + lam * (ref - box) for lam in a.lam})


if __name__ == "__main__":
    main()
