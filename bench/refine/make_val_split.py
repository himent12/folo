"""Split COCO val2017 into valA (first --n-a image ids) and valB (the rest)."""

import argparse
import json
from pathlib import Path
import sys

sys.path[:0] = [p for p in (str(Path(__file__).resolve().parents[1]),) if p not in sys.path]

from _common import write_coco_subset  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("coco")
    ap.add_argument("out")
    ap.add_argument("--n-a", type=int, default=1000)
    a = ap.parse_args()
    gt = json.loads(Path(a.coco, "annotations", "instances_val2017.json").read_text(encoding="utf-8"))
    images = sorted(gt["images"], key=lambda im: im["id"])
    for name, chosen in (("valA", images[:a.n_a]), ("valB", images[a.n_a:])):
        sub = write_coco_subset(gt, chosen, a.out, name)
        print(f"{name}: {len(chosen)} images, {len(sub['annotations'])} annotations")


if __name__ == "__main__":
    main()
