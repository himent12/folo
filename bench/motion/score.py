"""Score motion feedback against paired uncorrected and color-only forecasts."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

DRAWS = 10_000
STARTS = ("raw", "rawmean", "zero")
OPTIONS = ("raw", "color", "motion")


def rows(paths, key):
    out = {}
    for path in paths:
        with Path(path).open(encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                k = key(r)
                if k in out:
                    raise ValueError(f"duplicate key {k} in {path}")
                out[k] = r
    if not out:
        raise ValueError("empty input")
    return out


def world(files):
    data = rows(files, lambda r: (int(r["seed"]), r["mode"]))
    seeds = sorted({s for s, m in data})
    if len(data) != len(seeds) * 9:
        raise ValueError("need all three noise policies and three corrections for every trial")

    def one(r):
        return [
            float(r[k])
            for k in (
                "psnr",
                "step1",
                "ssim",
                "temporal",
                "moving_sse",
                "moving",
                "reward",
                "n_rewards",
                "brier_sum",
                "n_done",
            )
        ]

    block = np.array(
        [
            [[one(data[s, init + suffix]) for suffix in ("", "-f", "-m")] for s in seeds]
            for init in STARTS
        ]
    )
    if not np.all(block[..., [5, 7, 9]] == block[:, :, 0:1, :][..., [5, 7, 9]]):
        raise ValueError("mismatched targets across methods")
    return block


def camera(files):
    def load(f):
        return rows([f], lambda r: (int(r["seed"]), int(r["j"]), r["feedback"]))

    color, motion = map(load, files)
    if color.keys() != motion.keys():
        raise ValueError("mismatched camera inputs")
    windows = sorted({s for s, j, k in color})
    if len(color) != len(windows) * 12:
        raise ValueError("expected six leads and two methods per window")

    def sequence(records, s, flag):
        keys = ("psnr", "copy_db", "mae", "temporal_mae", "moving_sse", "moving_channels")
        return np.array([[float(records[s, j, flag][k]) for k in keys] for j in range(6)])

    results = []
    for s in windows:
        ref = sequence(motion, s, "false")
        anchor = sequence(color, s, "false")
        if not np.allclose(ref, anchor, atol=1e-7, rtol=1e-6):
            raise ValueError(f"raw control differs between runs at seed {s}")
        out = []
        for a in (ref, sequence(color, s, "true"), sequence(motion, s, "true")):
            if not np.array_equal(ref[:, [1, 5]], a[:, [1, 5]]):
                raise ValueError("mismatched camera targets")
            out.append(
                [
                    a[:, 0].mean(),
                    a[0, 0],
                    a[:, 2].mean(),
                    a[:, 3].mean(),
                    a[:, 4].sum(),
                    a[:, 5].sum(),
                    *a[:, 0],
                ]
            )
        results.append(out)
    return np.array(results)[None, ...]


def stats(rows, is_world):
    avg = rows.mean(axis=0).T

    def ratio(i):
        return np.divide(avg[i], avg[i + 1], out=np.zeros(3), where=avg[i + 1] > 0)

    keys = ("psnr_db", "first_db", "ssim" if is_world else "mae", "temporal_mae")
    result = dict(zip(keys, avg[:4]))
    if (avg[5] > 0).all() and (avg[4] > 0).all():
        result["moving_db"] = -10 * np.log10(ratio(4) / 4)
    if is_world:
        if (avg[7] > 0).all():
            result["reward_mae"] = ratio(6)
        if (avg[9] > 0).all():
            result["done_brier"] = ratio(8)
    else:
        result.update({f"lead_{i + 1}": v for i, v in enumerate(avg[6:])})
    return result


def report(parts, is_world):
    rng = np.random.default_rng(126016)
    groups = {name: stats(a, is_world) for name, a in parts.items()}
    lengths = np.array([len(a) for a in parts.values()])
    if is_world:
        common = set.intersection(*(set(z) for z in groups.values()))
        total = {k: np.mean([x[k] for x in groups.values()], axis=0) for k in sorted(common)}
    else:
        total = stats(np.concatenate(list(parts.values())), False)
    # Draw once per trial or per clip. Reuse each draw for all methods.
    deltas = [a[:, 2, 0, None] - a[:, :2, 0] for a in parts.values()]
    if is_world:
        samples = np.mean(
            [d[rng.integers(len(d), size=(DRAWS, len(d)))].mean(1) for d in deltas], axis=0
        )
    else:
        ids = rng.integers(len(lengths), size=(DRAWS, len(lengths)))
        sums = np.array([d.sum(0) for d in deltas])
        samples = sums[ids].sum(1) / lengths[ids].sum(1)[:, None]
    ci = np.quantile(samples, [0.025, 0.975], axis=0)
    wins = (np.concatenate(deltas) > 0).sum(axis=0)
    return {
        "order": OPTIONS,
        "counts": dict(zip(parts, lengths.tolist())),
        "groups": {k: {m: v.tolist() for m, v in g.items()} for k, g in groups.items()},
        "mean": {k: v.tolist() for k, v in total.items()},
        "motion_psnr": {
            f"vs_{base}": {
                "delta": total["psnr_db"][2] - total["psnr_db"][i],
                "ci95": ci[:, i].tolist(),
                "wins": int(wins[i]),
            }
            for i, base in enumerate(OPTIONS[:2])
        },
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    opts = p.add_mutually_exclusive_group(required=True)
    opts.add_argument("--game", action="append", nargs="+", help="NAME FILE.csv [FILE.csv ...]")
    opts.add_argument("--clip", action="append", nargs=3, metavar=("NAME", "COLOR", "MOTION"))
    args = p.parse_args()
    data = {}
    for name, *paths in args.game or args.clip:
        if name in data:
            raise ValueError(f"duplicate group {name}")
        a = world(paths) if args.game else camera(paths)
        if not np.isfinite(a).all():
            raise ValueError("nonfinite measurements")
        data[name] = a
    output = {
        start: report({k: v[i] for k, v in data.items()}, bool(args.game))
        for i, start in enumerate(STARTS if args.game else ["camera"])
    }
    print(json.dumps(output, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
