"""Paired bootstrap over images of AP between configurations from run.py --records pickles."""

import os, pickle, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

sys.path[:0] = [str(p) for p in (Path(__file__).resolve().parent, Path(__file__).resolve().parents[1]) if str(p) not in sys.path]
from _common import cli  # noqa: E402
import coco  # noqa: E402

REC_THRS, _sets = np.linspace(0.0, 1.00, 101, endpoint=True), None


def _load(records, names):
    sets, img_pos, old = [], None, []
    for n in names:
        with open(os.path.join(records, f"{n}.pkl"), "rb") as f: recs, positions = pickle.load(f)
        if img_pos not in (None, positions): sys.exit(f"{n}: these records are for other images than those of {names[0]}")
        img_pos = positions; sets.append(recs)
        if any(r is not None and "blocks" not in r for r in recs): old.append(n)
    return sets, len(img_pos), old


def _init(records, names):
    global _sets; _sets = _load(records, names)[0]


def _aps(weights): return [coco.ap_from_records(r, weights, REC_THRS) for r in _sets]


def main():
    a = cli(("records", "base", ("names", {"nargs": "+"}), ("--n", {"type": int, "default": 1000}),
             ("--seed", {"type": int, "default": 0}), ("--workers", {"type": int, "default": 8}),
             ("--pair", {"action": "append", "default": [], "help": "A:B, also report B - A"})))
    names = [a.base] + a.names; sets, n_img, old = _load(a.records, names)
    if old:
        why = f"{', '.join(old)}: saved before records marked equal scores inside an image"
        if len(old) < len(names):  # two ways to order ties would show a difference between identical predictions
            sys.exit(f"{why}, so they cannot be compared with newer records. Save them again with run.py --records.")
        print(f"warning: {why}, so the intervals may be off. Save them again with run.py --records for exact ones.", file=sys.stderr)
    full = [coco.ap_from_records(r, np.ones(n_img, dtype=np.int64), REC_THRS) for r in sets]; del sets
    rng = np.random.default_rng(a.seed)
    weights = [np.bincount(rng.integers(0, n_img, n_img), minlength=n_img) for _ in range(a.n)]
    with ProcessPoolExecutor(a.workers, initializer=_init, initargs=(a.records, names)) as ex:
        boot = np.array(list(ex.map(_aps, weights, chunksize=8)))
    col = {n: k for k, n in enumerate(names)}

    def show(x, y, label):
        d = boot[:, col[y]] - boot[:, col[x]]; lo, hi = np.percentile(d, [2.5, 97.5])
        print(f"{label:<32} AP {full[col[y]]:.4f}  diff {full[col[y]] - full[col[x]]:+.4f}  95% [{lo:+.4f}, {hi:+.4f}]  "
              f"P(diff<=0) {float((d <= 0).mean()):.3f}  ({a.n} paired image resamples)")

    print(f"{a.base:<32} AP {full[0]:.4f}")
    for n in a.names: show(a.base, n, n)
    for p in a.pair: x, y = p.split(":"); show(x, y, f"{y} - {x}")


if __name__ == "__main__":
    main()
