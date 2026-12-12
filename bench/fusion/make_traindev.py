"""Write a fixed, seeded train-dev subset of COCO train2017 (<out>/<name>.txt and instances_<name>.json)."""

import sys
from pathlib import Path
import numpy as np

sys.path[:0] = [p for p in (str(Path(__file__).resolve().parents[1]),) if p not in sys.path]
from _common import cli, read_json, write_coco_subset  # noqa: E402


def main():
    a = cli(("coco", "out", ("--n", {"type": int, "default": 5000}), ("--seed", {"type": int, "default": 0}),
             ("--name", {"default": "traindev"}), ("--exclude", {"help": "a list file whose images must not be picked (for a second list)"})))
    gt = read_json(Path(a.coco, "annotations", "instances_train2017.json"))
    images = sorted(gt["images"], key=lambda im: im["id"])
    if a.exclude:
        skip = {l.strip() for l in Path(a.exclude).read_text(encoding="utf-8").splitlines() if l.strip()}
        images = [im for im in images if im["file_name"] not in skip]
    chosen = [images[i] for i in sorted(np.random.default_rng(a.seed).choice(len(images), size=a.n, replace=False))]
    sub = write_coco_subset(gt, chosen, a.out, a.name)
    print(f"{len(chosen)} images, {len(sub['annotations'])} annotations")


if __name__ == "__main__":
    main()
