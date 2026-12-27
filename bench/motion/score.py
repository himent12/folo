"""Score motion feedback against paired uncorrected and color-only forecasts."""

import argparse, csv, json
from pathlib import Path
import numpy as np

DRAWS, STARTS, OPTIONS = 10_000, ("raw", "rawmean", "zero"), ("raw", "color", "motion")
_WORLD_KEYS = ("psnr", "step1", "ssim", "temporal", "moving_sse", "moving", "reward", "n_rewards", "brier_sum", "n_done")
_CAM_KEYS = ("psnr", "copy_db", "mae", "temporal_mae", "moving_sse", "moving_channels")


def rows(paths, key):
    out = {}
    for path in paths:
        with Path(path).open(encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                if (k := key(r)) in out: raise ValueError(f"duplicate key {k} in {path}")
                out[k] = r
    if not out: raise ValueError("empty input")
    return out


def world(files):
    data = rows(files, lambda r: (int(r["seed"]), r["mode"]))
    seeds = sorted({s for s, _ in data})
    if len(data) != len(seeds) * 9:
        raise ValueError("need all three noise policies and three corrections for every trial")
    block = np.array([[[[float(data[s, init + sfx][k]) for k in _WORLD_KEYS] for sfx in ("", "-f", "-m")] for s in seeds] for init in STARTS])
    if not np.all(block[..., [5, 7, 9]] == block[:, :, 0:1, :][..., [5, 7, 9]]):
        raise ValueError("mismatched targets across methods")
    return block


def camera(files):
    color, motion = (rows([f], lambda r: (int(r["seed"]), int(r["j"]), r["feedback"])) for f in files)
    if color.keys() != motion.keys(): raise ValueError("mismatched camera inputs")
    windows = sorted({s for s, _, _ in color})
    if len(color) != len(windows) * 12: raise ValueError("expected six leads and two methods per window")
    seq = lambda recs, s, flag: np.array([[float(recs[s, j, flag][k]) for k in _CAM_KEYS] for j in range(6)])
    results = []
    for s in windows:
        ref, anchor = seq(motion, s, "false"), seq(color, s, "false")
        if not np.allclose(ref, anchor, atol=1e-7, rtol=1e-6): raise ValueError(f"raw control differs between runs at seed {s}")
        out = []
        for a in (ref, seq(color, s, "true"), seq(motion, s, "true")):
            if not np.array_equal(ref[:, [1, 5]], a[:, [1, 5]]): raise ValueError("mismatched camera targets")
            out.append([a[:, 0].mean(), a[0, 0], a[:, 2].mean(), a[:, 3].mean(), a[:, 4].sum(), a[:, 5].sum(), *a[:, 0]])
        results.append(out)
    return np.array(results)[None, ...]


def stats(rows, is_world):
    avg = rows.mean(axis=0).T
    ratio = lambda i: np.divide(avg[i], avg[i + 1], out=np.zeros(3), where=avg[i + 1] > 0)
    result = dict(zip(("psnr_db", "first_db", "ssim" if is_world else "mae", "temporal_mae"), avg[:4]))
    if (avg[5] > 0).all() and (avg[4] > 0).all(): result["moving_db"] = -10 * np.log10(ratio(4) / 4)
    if is_world:
        if (avg[7] > 0).all(): result["reward_mae"] = ratio(6)
        if (avg[9] > 0).all(): result["done_brier"] = ratio(8)
    else:
        result.update({f"lead_{i + 1}": v for i, v in enumerate(avg[6:])})
    return result


def report(parts, is_world):
    rng, groups, lengths = np.random.default_rng(126016), {n: stats(a, is_world) for n, a in parts.items()}, np.array([len(a) for a in parts.values()])
    total = ({k: np.mean([x[k] for x in groups.values()], axis=0) for k in sorted(set.intersection(*(set(z) for z in groups.values())))}
             if is_world else stats(np.concatenate(list(parts.values())), False))
    deltas = [a[:, 2, 0, None] - a[:, :2, 0] for a in parts.values()]
    if is_world:
        samples = np.mean([d[rng.integers(len(d), size=(DRAWS, len(d)))].mean(1) for d in deltas], axis=0)
    else:
        ids = rng.integers(len(lengths), size=(DRAWS, len(lengths)))
        samples = np.array([d.sum(0) for d in deltas])[ids].sum(1) / lengths[ids].sum(1)[:, None]
    ci, wins = np.quantile(samples, [0.025, 0.975], axis=0), (np.concatenate(deltas) > 0).sum(axis=0)
    return {
        "order": OPTIONS, "counts": dict(zip(parts, lengths.tolist())),
        "groups": {k: {m: v.tolist() for m, v in g.items()} for k, g in groups.items()},
        "mean": {k: v.tolist() for k, v in total.items()},
        "motion_psnr": {f"vs_{base}": {"delta": total["psnr_db"][2] - total["psnr_db"][i], "ci95": ci[:, i].tolist(), "wins": int(wins[i])}
                        for i, base in enumerate(OPTIONS[:2])},
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    opts = p.add_mutually_exclusive_group(required=True)
    opts.add_argument("--game", action="append", nargs="+", help="NAME FILE.csv [FILE.csv ...]")
    opts.add_argument("--clip", action="append", nargs=3, metavar=("NAME", "COLOR", "MOTION"))
    args, data = p.parse_args(), {}
    for name, *paths in args.game or args.clip:
        if name in data: raise ValueError(f"duplicate group {name}")
        if not np.isfinite(a := world(paths) if args.game else camera(paths)).all(): raise ValueError("nonfinite measurements")
        data[name] = a
    print(json.dumps({s: report({k: v[i] for k, v in data.items()}, bool(args.game)) for i, s in enumerate(STARTS if args.game else ["camera"])}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
