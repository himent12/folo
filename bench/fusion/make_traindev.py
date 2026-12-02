"""Write a fixed, seeded train-dev subset of COCO train2017 (<out>/<name>.txt and instances_<name>.json)."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path[:0] = [p for p in (str(Path(__file__).resolve().parents[1]),) if p not in sys.path]

from _common import write_coco_subset  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("coco")
    ap.add_argument("out")
    ap.add_argument("--n", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--name", default="traindev")
    ap.add_argument("--exclude", help="a list file whose images must not be picked (for a second list)")
    a = ap.parse_args()
    gt = json.loads(Path(a.coco, "annotations", "instances_train2017.json").read_text(encoding="utf-8"))
    images = sorted(gt["images"], key=lambda im: im["id"])
    if a.exclude:
        skip = {l.strip() for l in Path(a.exclude).read_text(encoding="utf-8").splitlines() if l.strip()}
        images = [im for im in images if im["file_name"] not in skip]
    chosen = [images[i] for i in sorted(np.random.default_rng(a.seed).choice(len(images), size=a.n, replace=False))]
    sub = write_coco_subset(gt, chosen, a.out, a.name)
    print(f"{len(chosen)} images, {len(sub['annotations'])} annotations")


if __name__ == "__main__":
    main()
