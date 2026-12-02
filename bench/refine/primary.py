"""Mark each truth's primary (highest-scoring matched) box in `<dump>/boxes.npy.d/primary.npy`."""

import os
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import table  # noqa: E402


def main():
    for d in sys.argv[1:]:
        t = table(os.path.join(d, "boxes.npz"))
        ok, sc = np.asarray(t["gt_iou"]) >= 0.5, np.asarray(t["score"])
        rows = np.nonzero(ok)[0]
        key = np.concatenate([np.asarray(t["img"])[rows, None].astype(np.float64), np.asarray(t["gt"])[rows].astype(np.float64)], axis=1)
        order = np.lexsort((rows, -sc[rows].astype(np.float64)))
        _, first = np.unique(key[order], axis=0, return_index=True)
        prim = np.zeros(len(sc), dtype=bool)
        prim[rows[order[first]]] = True
        np.save(os.path.join(d, "boxes.npy.d", "primary.npy"), prim)
        print(f"{os.path.basename(d)}: {prim.sum()} primary boxes of {ok.sum()} at IoU >= 0.5")


if __name__ == "__main__":
    main()
