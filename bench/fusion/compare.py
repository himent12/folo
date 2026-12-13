"""Compare two COCO results files detection by detection."""

import sys
from collections import defaultdict
from pathlib import Path

sys.path[:0] = [p for p in (str(Path(__file__).resolve().parents[1]),) if p not in sys.path]
from _common import read_json  # noqa: E402


def load(path):
    dets, by = read_json(path), defaultdict(list)
    for d in dets:
        by[d["image_id"]].append((d["category_id"], d["score"], tuple(d["bbox"])))
    for v in by.values():
        v.sort()
    return dets, by


def main():
    (a, ba), (b, bb) = load(sys.argv[1]), load(sys.argv[2])
    print(f"{len(a)} vs {len(b)} detections, {len(ba)} vs {len(bb)} images")
    diff_img, max_box = 0, 0.0
    for img in set(ba) | set(bb):
        x, y = ba.get(img, []), bb.get(img, [])
        if len(x) != len(y) or any(p[:2] != q[:2] for p, q in zip(x, y)):
            diff_img += 1
        else:
            max_box = max(max_box, *(abs(u - v) for p, q in zip(x, y) for u, v in zip(p[2], q[2])))
    print(f"images whose (class, score) lists differ: {diff_img}; largest box difference elsewhere: {max_box}")


if __name__ == "__main__":
    main()
