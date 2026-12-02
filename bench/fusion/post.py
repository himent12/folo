"""FOLO's post-process on a candidate dump (dump.py) and fusion ladder variants."""

import numpy as np

from dump import unmap

F32 = np.float32


def _areas(b):
    return np.maximum(b[:, 2] - b[:, 0], F32(0)) * np.maximum(b[:, 3] - b[:, 1], F32(0))


def iou_one(b, area_b, c, area_c):
    """IoU of box b with boxes c, f32, matching nms_sorted / box_iou."""
    w = np.maximum(np.minimum(b[2], c[:, 2]) - np.maximum(b[0], c[:, 0]), F32(0))
    h = np.maximum(np.minimum(b[3], c[:, 3]) - np.maximum(b[1], c[:, 1]), F32(0))
    inter = w * h
    union = area_b + area_c - inter
    out = np.zeros(len(c), dtype=F32)
    pos = union > 0
    out[pos] = inter[pos] / union[pos]
    return out


def iou_matrix(a, b):
    w = np.maximum(np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0]), F32(0))
    h = np.maximum(np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1]), F32(0))
    inter = w * h
    union = _areas(a)[:, None] + _areas(b)[None, :] - inter
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(union > 0, inter / union, F32(0)).astype(F32)


def score_order(scores):
    """Descending score, ties by ascending position."""
    return np.lexsort((np.arange(len(scores)), -scores.astype(np.float64)))


def nms_sorted(boxes, thr, limit):
    n = len(boxes)
    if n == 0 or limit == 0:
        return []
    area, sup, thr, keep = _areas(boxes), np.zeros(n, dtype=bool), F32(thr), []
    for i in range(n):
        if sup[i]:
            continue
        keep.append(i)
        if len(keep) == limit:
            break
        if i + 1 < n:
            sup[i + 1:] |= iou_one(boxes[i], area[i], boxes[i + 1:], area[i + 1:]) > thr
    return keep


def _topk_idx_scores(idx_all, sc_all, max_det):
    idx, sc = np.array(idx_all, dtype=np.int64), np.array(sc_all, dtype=np.float64)
    o = np.lexsort((idx, -sc))[:max_det]
    return idx[o], sc[o].astype(F32)


def batched_nms(boxes, scores, classes, thr, max_det):
    if len(boxes) == 0:
        return np.zeros(0, dtype=np.int64)
    order, kept = score_order(scores), []
    oc = classes[order]
    for c in np.unique(oc):
        ids = order[oc == c]
        kept.extend(ids[nms_sorted(boxes[ids], thr, max_det)].tolist())
    kept = np.array(kept, dtype=np.int64)
    kept = kept[score_order(scores[kept])]
    return kept[np.lexsort((kept, -scores[kept].astype(np.float64)))][:max_det]


def soft_nms(boxes, scores, classes, sigma, conf, max_det):
    idx_all, sc_all = [], []
    for c in np.unique(classes):
        ids = np.nonzero(classes == c)[0]
        s, b = scores[ids].astype(np.float64).copy(), boxes[ids]
        area, alive = _areas(b), np.ones(len(ids), dtype=bool)
        while alive.any():
            cand = np.nonzero(alive)[0]
            j = cand[np.argmax(s[cand])]
            idx_all.append(ids[j])
            sc_all.append(s[j])
            alive[j] = False
            rest = np.nonzero(alive)[0]
            if len(rest) == 0:
                break
            iou = iou_one(b[j], area[j], b[rest], area[rest]).astype(np.float64)
            s[rest] *= np.exp(-(iou * iou) / sigma)
            alive[rest[s[rest] <= conf]] = False
    return _topk_idx_scores(idx_all, sc_all, max_det)


def matrix_nms(boxes, scores, classes, sigma, kernel, conf, max_det):
    idx_all, sc_all = [], []
    for c in np.unique(classes):
        ids = np.nonzero(classes == c)[0]
        ids = ids[score_order(scores[ids])]
        b = boxes[ids]
        iou = np.triu(iou_matrix(b, b).astype(np.float64), k=1)
        comp = iou.max(axis=0)
        decay = np.exp(-sigma * (iou ** 2 - comp[:, None] ** 2)) if kernel == "gaussian" else (1 - iou) / (1 - comp[:, None])
        decay = np.minimum(np.where(np.triu(np.ones_like(iou, dtype=bool), k=1), decay, np.inf).min(axis=0), 1.0)
        s = scores[ids].astype(np.float64) * decay
        ok = s > conf
        idx_all.extend(ids[ok].tolist())
        sc_all.extend(s[ok].tolist())
    return _topk_idx_scores(idx_all, sc_all, max_det)


def side_stats(logits, T=1.0):
    """Per anchor and side: probabilities (n, 4, R), expectation and variance in bins."""
    z = logits.astype(np.float64) / T
    p = np.exp(z - z.max(axis=2, keepdims=True))
    p /= p.sum(axis=2, keepdims=True)
    k = np.arange(logits.shape[2], dtype=np.float64)
    mean = (p * k).sum(axis=2)
    return p, mean, np.maximum((p * k * k).sum(axis=2) - mean * mean, 0.0)


def window_expectation(logits, w):
    p, _, _ = side_stats(logits)
    k = np.arange(logits.shape[2])
    q = np.where(np.abs(k[None, None, :] - p.argmax(axis=2)[:, :, None]) <= w, p, 0.0)
    return ((q / q.sum(axis=2, keepdims=True)) * k).sum(axis=2)


def boxes_from_dist(im, d):
    d, s, px, py = d.astype(F32), im.stride, im.point[:, 0], im.point[:, 1]
    return np.stack([(px - d[:, 0]) * s, (py - d[:, 1]) * s, (px + d[:, 2]) * s, (py + d[:, 3]) * s], axis=1)


def fuse(im, box_net, kept, cand_anchor, cand_class, cand_score, f):
    kind, tau, a, sigma = f["kind"], F32(f.get("tau", 0.7)), f.get("a", 1.0), f.get("sigma")
    out = box_net[cand_anchor[kept]].copy()
    if kind in ("var", "lattice") or f.get("censor_c") or f.get("censor_thr") is not None:
        p, mean, var = side_stats(im.logits)
    for c in np.unique(cand_class[kept]):
        kk, mem = np.nonzero(cand_class[kept] == c)[0], np.nonzero(cand_class == c)[0]
        ka, ma = cand_anchor[kept[kk]], cand_anchor[mem]
        iou = iou_matrix(box_net[ka], box_net[ma]).astype(np.float64)
        inside = iou >= tau
        if f.get("levels", "all") == "same":
            inside &= im.level[ka][:, None] == im.level[ma][None, :]
        base = np.where(inside, cand_score[mem][None, :].astype(np.float64) ** a, 0.0)
        if sigma:
            base = base * np.exp(-((1 - iou) ** 2) / sigma)
        if kind == "lattice":
            for r, k in enumerate(kk):
                out[k] = _lattice(im, p, ka[r], ma, base[r])
            continue
        w = np.repeat(base[:, :, None], 4, axis=2)
        if kind == "var":
            v = var[ma]
            if f.get("excess"):
                fr = mean[ma] - np.floor(mean[ma])
                v = np.maximum(v - fr * (1 - fr), 0.0)
            v = (im.stride[ma].astype(np.float64) ** 2)[:, None] * (v + f.get("eps", 0.01))
            w = w / (v[None, :, :] ** f.get("b", 1.0))
        if f.get("censor_c") or f.get("censor_thr") is not None:
            pend = np.maximum(p[ma][:, :, -1], p[ma][:, :, 0])
            if f.get("censor_c"):
                w = w * ((1 - pend) ** f["censor_c"])[None, :, :]
            if f.get("censor_thr") is not None:
                w = w * (pend <= f["censor_thr"])[None, :, :]
        sw = w.sum(axis=1)
        fused = np.einsum("kme,me->ke", w, box_net[ma].astype(np.float64)) / np.where(sw > 0, sw, 1.0)
        out[kk] = np.where(sw <= 0, box_net[ka].astype(np.float64), fused).astype(F32)
    return out


def _lattice(im, p, k_anchor, ma, base):
    sel = base > 0
    ma, w = ma[sel], base[sel]
    w = w / w.sum()
    R, sk = p.shape[2], float(im.stride[k_anchor])
    ak, res = im.point[k_anchor].astype(np.float64) * sk, np.empty(4)
    for e in range(4):
        axis, sign = e % 2, -1.0 if e < 2 else 1.0
        lo, hi = 0.0, R - 1.0
        for m in ma:
            sm = float(im.stride[m])
            am = float(im.point[m][axis]) * sm
            j0, j1 = sign * (am - ak[axis]) / sk, sign * (am + sign * (R - 1) * sm - ak[axis]) / sk
            lo, hi = min(lo, j0, j1), max(hi, j0, j1)
        pos = ak[axis] + sign * np.arange(np.floor(lo), np.ceil(hi) + 1) * sk
        logq = np.zeros(len(pos))
        for m, wm in zip(ma, w):
            sm = float(im.stride[m])
            mpos = float(im.point[m][axis]) * sm + sign * np.arange(R) * sm
            o = np.argsort(mpos)
            logq += wm * np.log(np.maximum(np.interp(pos, mpos[o], p[m, e][o], left=0.0, right=0.0), 1e-12))
        q = np.exp(logq - logq.max())
        res[e] = ((q / q.sum()) * pos).sum()
    return res.astype(F32)


def postprocess(im, cfg):
    conf, iou, max_det, max_cand = cfg.get("conf", 0.001), cfg.get("iou", 0.7), cfg.get("max_det", 300), cfg.get("max_cand", 30000)
    box_net, box_orig = im.box_net, im.box_orig
    T, win = cfg.get("dfl_T", 1.0), cfg.get("dfl_window")
    if T != 1.0 or win:
        d = window_expectation(im.logits, win) if win else side_stats(im.logits, T)[1]
        box_net, box_orig = boxes_from_dist(im, d), None

    ca, cc, cs = im.pair_anchor, im.pair_class, im.pair_score
    if cfg.get("single_label"):
        order = np.lexsort((cc, -cs.astype(np.float64), ca))
        first = np.ones(len(order), dtype=bool)
        first[1:] = ca[order][1:] != ca[order][:-1]
        sel = np.sort(order[first])
        ca, cc, cs = ca[sel], cc[sel], cs[sel]
    if off := cfg.get("level_offset"):
        lg = np.log(cs.astype(np.float64)) - np.log1p(-cs.astype(np.float64)) + np.asarray(off, dtype=np.float64)[im.level[ca]]
        cs = (1.0 / (1.0 + np.exp(-lg))).astype(F32)
    ok = cs > F32(conf)
    ca, cc, cs = ca[ok], cc[ok], cs[ok]
    if len(cs) > max_cand:
        top = np.sort(np.lexsort((cc, ca, -cs.astype(np.float64)))[:max_cand])
        ca, cc, cs = ca[top], cc[top], cs[top]
    boxes, kind = box_net[ca], cfg.get("nms", "hard")
    if kind == "hard":
        kept, scores = batched_nms(boxes, cs, cc, iou, max_det), None
        scores = cs[kept]
    elif kind == "soft":
        kept, scores = soft_nms(boxes, cs, cc, cfg.get("soft_sigma", 0.5), conf, max_det)
    elif kind == "matrix":
        kept, scores = matrix_nms(boxes, cs, cc, cfg.get("matrix_sigma", 2.0), cfg.get("matrix_kernel", "gaussian"), conf, max_det)
    else:
        raise ValueError(kind)
    if f := cfg.get("fuse"):
        orig = unmap(fuse(im, box_net, kept, ca, cc, cs, f), im.ratio, im.pad, im.orig)
    elif box_orig is None:
        orig = unmap(boxes[kept], im.ratio, im.pad, im.orig)
    else:
        orig = box_orig[ca[kept]]
    return orig, scores.astype(F32), cc[kept]
