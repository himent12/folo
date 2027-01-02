"""Compare folo-s and folo-n localization on the same objects (CPU only, existing dumps)."""

import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(p) for p in (ROOT, ROOT / "fusion") if str(p) not in sys.path]
from _common import chunks, fmt_ap_line, load_coco_truths  # noqa: E402
import coco  # noqa: E402
from dump import Dump  # noqa: E402
from post import iou_matrix, postprocess  # noqa: E402

DN = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("FOLO_N_DUMP", "runs-bench/dumps/folo-n-val")
DS = sys.argv[2] if len(sys.argv) > 2 else os.environ.get("FOLO_S_DUMP", "runs-bench/dumps/folo-s-val")
GT = sys.argv[3] if len(sys.argv) > 3 else os.environ.get("FOLO_COCO_VAL_GT", "datasets/coco/annotations/instances_val2017.json")
CFG, _g = {"conf": 0.001, "iou": 0.7, "max_det": 300}, None


def _init():
    global _g
    _, id_of, by = load_coco_truths(GT, include_area=True)
    dn, ds = Dump(DN), Dump(DS)
    _g = (id_of, by, dn, ds, {m["file"]: i for i, m in enumerate(ds.images)})


def prim(boxes, scores, classes, tb, tc):
    T = len(tb)
    out, io = -np.ones(T, np.int64), np.zeros(T)
    if len(boxes) and T:
        m = iou_matrix(tb, boxes)
        sc = np.where((tc[:, None] == classes[None, :]) & (m >= 0.5), scores[None, :], -1.0)
        j = sc.argmax(1)
        has = sc[np.arange(T), j] > 0
        out[has], io[has] = j[has], m[np.arange(T), j][has]
    return out, io


def _work(r):
    id_of, by, dn, ds, sidx = _g
    rows, files, res = [], [], {k: [] for k in ("n", "s", "n_sbox", "s_nbox", "n_sscore", "s_nscore")}
    for i in range(*r):
        a = dn.image(i); b = ds.image(sidx[a.file]); files.append(a.file)
        t = np.array(by.get(id_of[a.file], []), dtype=np.float64).reshape(-1, 6)
        tb, tc, ta = t[:, :4].astype(np.float32), t[:, 4].astype(np.int64), t[:, 5]
        (nb, ns, nc), (sb, ss, sc) = postprocess(a, CFG), postprocess(b, CFG)
        (pn, ion), (ps, ios) = prim(nb, ns, nc, tb, tc), prim(sb, ss, sc, tb, tc)
        nb2, sb2, ns2, ss2 = nb.copy(), sb.copy(), ns.copy(), ss.copy()
        for g in range(len(tb)):
            en = np.abs(nb[pn[g]] - tb[g]) if pn[g] >= 0 else np.full(4, np.nan)
            es = np.abs(sb[ps[g]] - tb[g]) if ps[g] >= 0 else np.full(4, np.nan)
            side = np.sqrt(max((tb[g, 2] - tb[g, 0]) * (tb[g, 3] - tb[g, 1]), 1e-6))
            rows.append((ta[g], side, pn[g] >= 0, ps[g] >= 0, ion[g], ios[g], np.mean(en), np.mean(es),
                         ns[pn[g]] if pn[g] >= 0 else 0, ss[ps[g]] if ps[g] >= 0 else 0, np.median(en), np.median(es)))
            if pn[g] >= 0 and ps[g] >= 0:
                nb2[pn[g]], sb2[ps[g]], ns2[pn[g]], ss2[ps[g]] = sb[ps[g]], nb[pn[g]], ss[ps[g]], ns[pn[g]]
        for k, v in zip(res, ((nb, ns, nc), (sb, ss, sc), (nb2, ns, nc), (sb2, ss, sc), (nb, ns2, nc), (sb, ss2, sc))):
            res[k].append(v)
    return rows, res, files


def main():
    rows, res, files = [], {}, []
    with ProcessPoolExecutor(10, initializer=_init) as ex:
        for r, rs, f in ex.map(_work, chunks(len(Dump(DN)), 125)):
            rows += r; files += f
            for k, v in rs.items(): res.setdefault(k, []).extend(v)
    R = np.array(rows, dtype=np.float64); np.save("nvs_rows.npy", R); truth = coco.Truth(GT)
    for k, v in res.items(): print(fmt_ap_line(k, coco.eval_results(truth, files, v).stats, width=9), flush=True)
    area, hn, hs = R[:, 0], R[:, 2] > 0, R[:, 3] > 0
    for name, m in (("S", area < 32**2), ("M", (area >= 32**2) & (area < 96**2)), ("L", area >= 96**2), ("all", area > 0)):
        b = R[m & hn & hs]
        print(f"{name}: truths {m.sum()} n-found {(m&hn).mean()/m.mean():.3f} s-found {(m&hs).mean()/m.mean():.3f} both {len(b)} "
              f"only-n {(m&hn&~hs).sum()} only-s {(m&~hn&hs).sum()} | on both: IoU n {b[:,4].mean():.4f} s {b[:,5].mean():.4f} "
              f"IoU>=.75 n {(b[:,4]>=.75).mean():.3f} s {(b[:,5]>=.75).mean():.3f} IoU>=.9 n {(b[:,4]>=.9).mean():.3f} s {(b[:,5]>=.9).mean():.3f} "
              f"| mean|edge| n {b[:,6].mean():.2f} s {b[:,7].mean():.2f} median n {np.median(b[:,6]):.2f} s {np.median(b[:,7]):.2f} "
              f"rel(edge/side) n {np.median(b[:,6]/b[:,1]):.4f} s {np.median(b[:,7]/b[:,1]):.4f} "
              f"| score n {b[:,8].mean():.3f} s {b[:,9].mean():.3f} median n {np.median(b[:,8]):.3f} s {np.median(b[:,9]):.3f} "
              f"| s closer {(b[:,7]<b[:,6]).mean():.3f}")


if __name__ == "__main__":
    main()
