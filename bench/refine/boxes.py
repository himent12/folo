"""Build lane refine's box tables (B* post-process + DFL/cluster features + matched GT) from a candidate dump."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(p) for p in (ROOT, ROOT / "fusion") if str(p) not in sys.path]

from _common import chunks, load_coco_truths  # noqa: E402
from dump import Dump  # noqa: E402
import post  # noqa: E402

BSTAR = {"iou": 0.65, "max_det": 1000, "fuse": {"kind": "var", "tau": 0.75, "a": 1.0, "b": 1.0, "eps": 0.1, "excess": True}}
EPS = 0.1
_dump = _gt = None


def _init(path, gt):
    global _dump, _gt
    _dump, _gt = Dump(path), gt


def bstar_kept(im):
    ca, cc, cs = im.pair_anchor, im.pair_class, im.pair_score
    ok = cs > np.float32(0.001)
    ca, cc, cs = ca[ok], cc[ok], cs[ok]
    if len(cs) > 30000:
        top = np.sort(np.lexsort((cc, ca, -cs.astype(np.float64)))[:30000])
        ca, cc, cs = ca[top], cc[top], cs[top]
    return ca, cc, cs, post.batched_nms(im.box_net[ca], cs, cc, BSTAR["iou"], BSTAR["max_det"])


def side_moments(logits):
    p, mean, var = post.side_stats(logits)
    fr = mean - np.floor(mean)
    return p, np.maximum(var - fr * (1 - fr), 0.0)


def table(im, truths):
    ca, cc, cs, kept = bstar_kept(im)
    fused = post.fuse(im, im.box_net, kept, ca, cc, cs, BSTAR["fuse"])
    k, ka = len(kept), ca[kept]
    p, ex = side_moments(im.logits)
    stride = im.stride.astype(np.float64)
    prec = 1.0 / ((stride ** 2)[:, None] * (ex + EPS))
    out = {
        "cls": cc[kept].astype(np.int16), "score": cs[kept].astype(np.float32), "anchor": im.anchor[ka].astype(np.int32),
        "level": im.level[ka].astype(np.int8), "stride": im.stride[ka].astype(np.float32),
        "box": fused.astype(np.float32), "box_kept": im.box_net[ka].astype(np.float32),
        "probs": p[ka].astype(np.float16), "sigma": (stride[ka][:, None] * np.sqrt(ex[ka] + EPS)).astype(np.float32),
    }
    sig_f, spread, members, tau = np.zeros((k, 4)), np.zeros((k, 4)), np.zeros(k, dtype=np.int32), np.float32(BSTAR["fuse"]["tau"])
    for c in np.unique(cc[kept]):
        kk, mem = np.nonzero(cc[kept] == c)[0], np.nonzero(cc == c)[0]
        inside = post.iou_matrix(im.box_net[ca[kept[kk]]], im.box_net[ca[mem]]) >= tau
        s = np.where(inside, cs[mem][None, :].astype(np.float64), 0.0)
        w = s[:, :, None] * prec[ca[mem]][None, :, :]
        sw = w.sum(axis=1)
        sig_f[kk] = 1.0 / np.sqrt(np.maximum(sw / np.maximum(s.sum(axis=1), 1e-12)[:, None], 1e-12))
        d = im.box_net[ca[mem]].astype(np.float64)[None, :, :] - fused[kk].astype(np.float64)[:, None, :]
        spread[kk] = np.sqrt((w * d * d).sum(axis=1) / np.maximum(sw, 1e-12))
        members[kk] = inside.sum(axis=1)
    out["sigma_fused"], out["spread"], out["members"] = sig_f.astype(np.float32), spread.astype(np.float32), members
    gt, gt_iou = np.full((k, 4), -1.0, dtype=np.float32), np.zeros(k, dtype=np.float32)
    tc, tb = truths
    for c in np.unique(out["cls"]):
        kk, tt = np.nonzero(out["cls"] == c)[0], np.nonzero(tc == c)[0]
        if len(tt) == 0:
            continue
        iou = post.iou_matrix(out["box"][kk], tb[tt])
        j = iou.argmax(axis=1)
        gt[kk], gt_iou[kk] = tb[tt[j]], iou[np.arange(len(kk)), j]
    out["gt"], out["gt_iou"] = gt, gt_iou
    return out


def view_region(m, size=640.0):
    ratio, pad, orig = m["ratio"], m["pad"], m["orig"]
    x1, y1, x2, y2 = pad[0], pad[1], pad[0] + orig[0] * ratio[0], pad[1] + orig[1] * ratio[1]
    if "zoom" in m:
        z = m["zoom"]
        if m["flip"]:
            x1, x2 = size - x2, size - x1
        x1, x2 = z * (x1 - size / 2) + size / 2, z * (x2 - size / 2) + size / 2
        y1, y2 = z * (y1 - size / 2) + size / 2, z * (y2 - size / 2) + size / 2
    return [max(x1, 0.0), max(y1, 0.0), min(x2, size), min(y2, size)]


def truths_of(m, gt):
    if "targets" in m:
        t = np.array(m["targets"], dtype=np.float32).reshape(-1, 5)
        v, b = view_region(m), t[:, 1:5].copy()
        b[:, [0, 2]], b[:, [1, 3]] = b[:, [0, 2]].clip(v[0], v[2]), b[:, [1, 3]].clip(v[1], v[3])
        area = lambda x: np.maximum(x[:, 2] - x[:, 0], 0) * np.maximum(x[:, 3] - x[:, 1], 0)
        keep = (area(b) >= 0.2 * area(t[:, 1:5])) & (b[:, 2] - b[:, 0] >= 2) & (b[:, 3] - b[:, 1] >= 2)
        return t[keep, 0].astype(np.int64), b[keep]
    if gt is None:
        return np.zeros(0, dtype=np.int64), np.zeros((0, 4), dtype=np.float32)
    rx, ry = m["ratio"]
    px, py = m["pad"]
    id_of, by = gt
    rows = by.get(id_of.get(m["file"]), [])
    if not rows:
        return np.zeros(0, dtype=np.int64), np.zeros((0, 4), dtype=np.float32)
    cls = [r[4] for r in rows]
    boxes = [[r[0] * rx + px, r[1] * ry + py, r[2] * rx + px, r[3] * ry + py] for r in rows]
    return np.array(cls, dtype=np.int64), np.array(boxes, dtype=np.float32).reshape(-1, 4)


def _work(rng):
    rows = []
    for i in range(*rng):
        t = table(_dump.image(i), truths_of(_dump.images[i], _gt))
        t["img"] = np.full(len(t["cls"]), i, dtype=np.int32)
        rows.append(t)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", required=True)
    ap.add_argument("--gt")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    gt, d = (load_coco_truths(a.gt)[1:] if a.gt else None), Dump(a.dump)
    n, ch, parts = len(d), chunks(len(d), 100), []
    with ProcessPoolExecutor(a.workers, initializer=_init, initargs=(a.dump, gt)) as ex:
        for k, rows in enumerate(ex.map(_work, ch)):
            parts.extend(rows)
            if k % 20 == 0:
                print(f"{ch[k][1]} / {n} images", flush=True)
    cols = {key: np.concatenate([p[key] for p in parts]) for key in parts[0]}
    counts = np.array([len(p["cls"]) for p in parts], dtype=np.int64)
    cols.update(
        img_count=counts, img_start=np.concatenate([[0], np.cumsum(counts)[:-1]]).astype(np.int64),
        ratio=np.array([m["ratio"] for m in d.images], dtype=np.float32),
        pad=np.array([m["pad"] for m in d.images], dtype=np.float32),
        orig=np.array([m["orig"] for m in d.images], dtype=np.float32),
        valid=np.array([view_region(m) for m in d.images], dtype=np.float32),
    )
    np.savez(a.out, **cols)
    print(f"{n} images, {len(cols['cls'])} boxes, {(cols['gt_iou'] >= 0.3).sum()} with a truth at IoU >= 0.3")


if __name__ == "__main__":
    main()
