"""Box/score swap between folo-s (teacher) and folo-n v3 (student) on val2017 dumps."""

import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace
import numpy as np

sys.path[:0] = [str(p) for p in (Path(__file__).resolve().parents[1], Path(__file__).resolve().parents[1] / "fusion") if str(p) not in sys.path]
from _common import chunks, fmt_ap_line  # noqa: E402
import coco  # noqa: E402
from dump import Dump  # noqa: E402
from post import postprocess  # noqa: E402

S = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("FOLO_STUDENT_DUMP", "runs-bench/dumps/folo-n-val")
T = sys.argv[2] if len(sys.argv) > 2 else os.environ.get("FOLO_TEACHER_DUMP", "runs-bench/dumps/folo-s-val")
GT = sys.argv[3] if len(sys.argv) > 3 else os.environ.get("FOLO_COCO_VAL_GT", "datasets/coco/annotations/instances_val2017.json")
CFG, KEYS = {}, ("s", "t", "sT", "sH", "tS")
_s = _t = None


def clone(im):
    return SimpleNamespace(**{k: getattr(im, k) for k in ("ratio", "pad", "orig", "level", "pair_anchor", "pair_class", "pair_score", "logits", "file")},
                           box_net=im.box_net.copy(), box_orig=im.box_orig.copy())


def _init():
    global _s, _t
    _s, _t = Dump(S), Dump(T)


def _work(r):
    out, cov = {k: [] for k in KEYS}, np.zeros(6)
    for i in range(*r):
        a, b = _s.image(i), _t.image(i)
        assert a.file == b.file
        common, ia, ib = np.intersect1d(a.anchor, b.anchor, return_indices=True)
        out["s"].append(postprocess(a, CFG)); out["t"].append(postprocess(b, CFG))
        for key, src, dst_i, net_v, orig_v in (
            ("sT", a, ia, b.box_net[ib], b.box_orig[ib]),
            ("sH", a, ia, 0.5 * (a.box_net[ia] + b.box_net[ib]), 0.5 * (a.box_orig[ia] + b.box_orig[ib])),
            ("tS", b, ib, a.box_net[ia], a.box_orig[ia]),
        ):
            x = clone(src)
            x.box_net[dst_i], x.box_orig[dst_i] = net_v, orig_v
            out[key].append(postprocess(x, CFG))
        ms, mt = np.zeros(len(a.anchor), bool), np.zeros(len(b.anchor), bool)
        ms[ia] = mt[ib] = True
        cov += [a.pair_score.sum(), a.pair_score[ms[a.pair_anchor]].sum(), b.pair_score.sum(),
                b.pair_score[mt[b.pair_anchor]].sum(), len(a.anchor), len(common)]
    return out, cov


def main():
    d = Dump(S); files, res, cov = [m["file"] for m in d.images], {k: [] for k in KEYS}, np.zeros(6)
    with ProcessPoolExecutor(10, initializer=_init) as ex:
        for part, c in ex.map(_work, chunks(len(d), 125)):
            cov += c
            for k in KEYS: res[k].extend(part[k])
    print(f"coverage: student pair-score mass at shared anchors {cov[1] / cov[0]:.3f}, teacher {cov[3] / cov[2]:.3f}, student anchors shared {cov[5] / cov[4]:.3f}")
    truth = coco.Truth(GT)
    for k in KEYS: print(fmt_ap_line(k, coco.eval_results(truth, files, res[k]).stats, width=3), flush=True)


if __name__ == "__main__":
    main()
