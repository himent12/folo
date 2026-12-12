"""Share of candidate sides whose DFL distribution puts > --thr mass on bin 0 or the last bin."""

import sys
from pathlib import Path
import numpy as np

sys.path[:0] = [str(p) for p in (Path(__file__).resolve().parent, Path(__file__).resolve().parents[1]) if str(p) not in sys.path]
from _common import cli  # noqa: E402
from dump import Dump  # noqa: E402
from post import side_stats  # noqa: E402


def main():
    a = cli((("--dump", {"required": True}), ("--conf", {"type": float, "default": 0.05}),
             ("--thr", {"type": float, "nargs": "+", "default": [0.3, 0.5]}),
             ("--images", {"type": int, "default": 0, "help": "first N images only (0: all)"})))
    d = Dump(a.dump)
    n, sides = len(d) if a.images == 0 else min(a.images, len(d)), {}
    for i in range(n):
        im = d.image(i)
        best = np.zeros(len(im.anchor), dtype=np.float32)
        np.maximum.at(best, im.pair_anchor, im.pair_score)
        if not (sel := best > np.float32(a.conf)).any():
            continue
        p, _, _ = side_stats(im.logits[sel])
        b = im.box_orig[sel].astype(np.float64)
        area = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
        size, lv = np.where(area < 32 ** 2, 0, np.where(area < 96 ** 2, 1, 2)), im.level[sel]
        for l in np.unique(lv):
            for s in range(3):
                if not (m := (lv == l) & (size == s)).any():
                    continue
                e = sides.setdefault((int(l), s), [0, np.zeros(len(a.thr)), np.zeros(len(a.thr))])
                e[0] += 4 * int(m.sum())
                for k, t in enumerate(a.thr):
                    e[1][k] += np.count_nonzero(p[m][:, :, -1] > t); e[2][k] += np.count_nonzero(p[m][:, :, 0] > t)
    names = ("small", "medium", "large")
    print(f"{n} images, candidates above conf {a.conf}\nlevel size      sides     " + "  ".join(f"last>{t:<4} first>{t:<4}" for t in a.thr))
    fmt = lambda c, f, nr: "  ".join(f"{f[k] / c:9.4f} {nr[k] / c:10.4f}" for k in range(len(a.thr)))
    for (l, s), (c, far, near) in sorted(sides.items()):
        print(f"P{l + 3:<4} {names[s]:<8} {c:9d}  {fmt(c, far, near)}")
    tot, far, near = (sum(v[k] for v in sides.values()) for k in range(3))
    print(f"all            {tot:9d}  {fmt(tot, far, near)}")


if __name__ == "__main__":
    main()
