"""Part 3 oracles on a candidate dump against a post-processing configuration (report only)."""

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

sys.path[:0] = [str(p) for p in (Path(__file__).resolve().parent, Path(__file__).resolve().parents[1]) if str(p) not in sys.path]
from _common import chunks, cli, fmt_ap_line, load_coco_truths, load_json_arg, write_json  # noqa: E402
import coco  # noqa: E402
from dump import Dump  # noqa: E402
from post import iou_matrix, postprocess  # noqa: E402

KEYS = ("base", "cluster", "box25", "box50", "box100", "cls")
_d = _gt = None


def _init(dump_path, gt_path):
    global _d, _gt
    _d, _gt = Dump(dump_path), load_coco_truths(gt_path)[1:]


def _work(args):
    cfg, lo, hi = args
    id_of, by = _gt
    out, tau = {"recall": np.zeros(5), **{k: [] for k in KEYS}}, np.float32((cfg.get("fuse") or {}).get("tau", cfg.get("iou", 0.7)))
    for i in range(lo, hi):
        im = _d.image(i)
        t = np.array(by.get(id_of[im.file], []), dtype=np.float64).reshape(-1, 5)
        tb, tc, cand = t[:, :4].astype(np.float32), t[:, 4].astype(np.int64), im.box_orig[im.pair_anchor]
        if len(tb):
            iou = iou_matrix(tb, cand) if len(cand) else np.zeros((len(tb), 0), np.float32)
            same = tc[:, None] == im.pair_class[None, :]
            best_same = np.where(same, iou, 0).max(axis=1) if iou.shape[1] else np.zeros(len(tb))
            best_any = iou.max(axis=1) if iou.shape[1] else np.zeros(len(tb))
            out["recall"] += [len(tb), (best_same >= 0.5).sum(), (best_same >= 0.75).sum(), (best_any >= 0.5).sum(), (best_any >= 0.75).sum()]
        boxes, scores, classes = postprocess(im, cfg)
        out["base"].append((boxes, scores, classes))
        if len(boxes) == 0 or len(tb) == 0:
            for k in KEYS[1:]:
                out[k].append((boxes, scores, classes))
            continue
        kt, same = iou_matrix(boxes, tb), classes[:, None] == tc[None, :]
        kt_same = np.where(same, kt, -1)
        gi = kt_same.argmax(axis=1)
        gmax, cb = kt_same[np.arange(len(boxes)), gi], boxes.copy()
        for k in range(len(boxes)):
            if gmax[k] <= 0:
                continue
            mb = cand[np.nonzero(im.pair_class == classes[k])[0]]
            if (inc := iou_matrix(boxes[k:k + 1], mb)[0] >= tau).any():
                mb = mb[inc]
                mt = iou_matrix(mb, tb[gi[k]:gi[k] + 1])[:, 0]
                if mt[j := mt.argmax()] > gmax[k]:
                    cb[k] = mb[j]
        out["cluster"].append((cb, scores, classes))
        m = gmax >= 0.3
        for frac, key in ((0.25, "box25"), (0.5, "box50"), (1.0, "box100")):
            bb = boxes.copy(); bb[m] = boxes[m] + np.float32(frac) * (tb[gi[m]] - boxes[m])
            out[key].append((bb, scores, classes))
        other = np.where(~same, kt, -1)
        oi = other.argmax(axis=1)
        omax, cc = other[np.arange(len(boxes)), oi], classes.copy()
        flip = (omax >= 0.5) & (omax > gmax)
        cc[flip] = tc[oi[flip]]
        out["cls"].append((boxes, scores, cc))
    return out


def main():
    a = cli((("--dump", {"required": True}), ("--gt", {"required": True}), ("--cfg", {"required": True}),
             ("--workers", {"type": int, "default": 8}), "--out"))
    cfg, d = load_json_arg(a.cfg), Dump(a.dump)
    files, res, rec = [m["file"] for m in d.images], {k: [] for k in KEYS}, np.zeros(5)
    with ProcessPoolExecutor(a.workers, initializer=_init, initargs=(a.dump, a.gt)) as ex:
        for part in ex.map(_work, [(cfg, lo, hi) for lo, hi in chunks(len(d), 125)]):
            rec += part["recall"]
            for k in KEYS:
                res[k].extend(part[k])
    truth = coco.Truth(a.gt)
    print(f"(a) recall ceiling over {int(rec[0])} non-crowd truths: same class IoU>=0.5 {rec[1] / rec[0]:.4f}, "
          f">=0.75 {rec[2] / rec[0]:.4f}; any class >=0.5 {rec[3] / rec[0]:.4f}, >=0.75 {rec[4] / rec[0]:.4f}")
    rows = {"recall": (rec / rec[0]).tolist()}
    for k in KEYS:
        rows[k] = s = [float(x) for x in coco.eval_results(truth, files, res[k]).stats]
        print(fmt_ap_line(k, s, width=8), flush=True)
    if a.out:
        write_json(a.out, {"cfg": cfg, "rows": rows}, indent=1)


if __name__ == "__main__":
    main()
