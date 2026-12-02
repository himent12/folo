"""Write crates/folo-vision/tests/fixtures/fusion/dfl.json for the Rust DFL fusion reference test."""

import argparse
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

sys.path[:0] = [str(p) for p in (Path(__file__).resolve().parent, Path(__file__).resolve().parents[1]) if str(p) not in sys.path]

from _common import write_json  # noqa: E402
from dump import Dump  # noqa: E402
from post import F32, batched_nms, fuse  # noqa: E402

CFG = {"conf": 0.02, "iou": 0.65, "max_det": 1000,
       "fuse": {"kind": "var", "tau": 0.75, "a": 1.0, "b": 1.0, "eps": 0.1, "excess": True}}


def reduced(im, conf):
    keep = im.pair_score > F32(conf)
    used = np.unique(im.pair_anchor[keep])
    pos = {int(a): k for k, a in enumerate(used)}
    return SimpleNamespace(
        point=im.point[used], stride=im.stride[used],
        box_net=np.round(im.box_net[used].astype(np.float64), 2).astype(F32),
        logits=np.round(im.logits[used].astype(np.float64), 3).astype(F32),
        pair_anchor=np.array([pos[int(a)] for a in im.pair_anchor[keep]], dtype=np.int64),
        pair_class=im.pair_class[keep], pair_score=im.pair_score[keep],
    )


def expected(r, cfg):
    ca, cc, cs = r.pair_anchor, r.pair_class, r.pair_score
    kept = batched_nms(r.box_net[ca], cs, cc, cfg["iou"], cfg["max_det"])
    return fuse(r, r.box_net, kept, ca, cc, cs, cfg["fuse"]), cs[kept], cc[kept], kept


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", required=True)
    ap.add_argument("--images", type=int, nargs="+", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    d, images = Dump(args.dump), []
    for i in args.images:
        r = reduced(d.image(i), CFG["conf"])
        net, scores, classes, kept = expected(r, CFG)
        moved = int(np.count_nonzero(np.any(net != r.box_net[r.pair_anchor[kept]], axis=1)))
        print(f"image {i} ({d.images[i]['file']}): {len(r.stride)} anchors, {len(r.pair_score)} pairs, {len(kept)} kept, {moved} moved")
        images.append({
            "file": d.images[i]["file"],
            "anchors": [[float(p[0]), float(p[1]), float(s)] for p, s in zip(r.point, r.stride)],
            "boxes": [[round(float(v), 2) for v in b] for b in r.box_net],
            "logits": [[round(float(v), 3) for v in row.reshape(-1)] for row in r.logits],
            "pairs": [[int(a), int(c), float(s)] for a, c, s in zip(r.pair_anchor, r.pair_class, r.pair_score)],
            "expected": [[float(v) for v in b] + [float(s), int(c)] for b, s, c in zip(net, scores, classes)],
        })
    out = {"generator": "bench/fusion/make_fixture.py", "dump": d.header["model"], "reg_max": d.reg_max,
           "num_classes": d.num_classes, "cfg": CFG, "images": images}
    write_json(args.out, out, separators=(",", ":"), trailing_nl=True)


if __name__ == "__main__":
    main()
