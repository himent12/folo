"""Split COCO val2017 into valA (first --n-a image ids) and valB (the rest)."""

import sys
from pathlib import Path

sys.path[:0] = [p for p in (str(Path(__file__).resolve().parents[1]),) if p not in sys.path]
from _common import cli, read_json, write_coco_subset  # noqa: E402


def main():
    a = cli(("coco", "out", ("--n-a", {"type": int, "default": 1000})))
    gt = read_json(Path(a.coco, "annotations", "instances_val2017.json"))
    images = sorted(gt["images"], key=lambda im: im["id"])
    for name, chosen in (("valA", images[:a.n_a]), ("valB", images[a.n_a:])):
        print(f"{name}: {len(chosen)} images, {len(write_coco_subset(gt, chosen, a.out, name)['annotations'])} annotations")


if __name__ == "__main__":
    main()
