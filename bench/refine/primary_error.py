"""Edge error closed on each truth's primary box (primary.py), by COCO size, for saved refined boxes."""

import os
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import coco_sizes, table  # noqa: E402


def main():
    t = table(os.path.join(sys.argv[1], "boxes.npz"))
    m = np.asarray(t["primary"])
    gt, size = np.asarray(t["gt"])[m], coco_sizes(t, m)
    e0 = np.abs(np.asarray(t["box"])[m] - gt)
    print(f"{m.sum()} primary boxes; B* mean |edge error| px: all {e0.mean():.3f}, "
          + ", ".join(f"{z} {e0[size == z].mean():.3f}" for z in "SML"))
    for spec in sys.argv[2:]:
        name, path = spec.split("=")
        e1 = np.abs(np.load(path)[m] - gt)
        dz = e1 - e0
        print(f"{name:<14} closed: all {1 - e1.mean() / e0.mean():+.4f}, "
              + ", ".join(f"{z} {1 - e1[size == z].mean() / e0[size == z].mean():+.4f}" for z in "SML"))
        print(f"{'':<14} edges closer / farther / median change px: "
              + ", ".join(f"{z} {(dz[size == z] < -0.1).mean():.3f} / {(dz[size == z] > 0.1).mean():.3f} / {np.median(dz[size == z]):+.3f}" for z in "SML"))


if __name__ == "__main__":
    main()
