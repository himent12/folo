"""Summarize matched FOLO_BENCH_CONTROLS CSVs from the World feedback benchmark.

Supply one --game NAME FILE.csv [FILE.csv ...] group per simulator.
Each reset contributes one 16-step window, evaluated with all five methods.
"""

import argparse, csv, sys
from pathlib import Path
import numpy as np

_HERE = str(Path(__file__).resolve().parent)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from _common import read_text_auto  # noqa: E402

MODES, BOOTSTRAPS = ("raw", "rawmean", "indraw", "zero", "two"), 10_000
COLUMNS = ("step1", "psnr", "ssim", "moving_sse", "moving", "temporal", "reward",
           "n_rewards", "n_done", "done", "hits", "positives", "brier_sum")


def load(files):
    """Match by integer seed even if a file was sorted or saved by PowerShell."""
    samples = {}
    for path in map(Path, files):
        rows = csv.reader(read_text_auto(path).splitlines())
        if next(rows, []) != ["mode", "seed", *COLUMNS]:
            raise ValueError(f"{path}: expected the forecast controls header")
        first = len(samples)
        for mode, seed, *row in rows:
            key = int(seed)
            if key < 0 or key >= 2**64 or mode not in MODES or len(row) != len(COLUMNS):
                raise ValueError(f"{path}: invalid row at {seed}, {mode}")
            entry = samples.setdefault(key, {})
            if mode in entry: raise ValueError(f"{path}: repeated prediction at {seed}, {mode}")
            entry[mode] = [float(x) for x in row]
        if len(samples) == first or any(s.keys() != set(MODES) for s in samples.values()):
            raise ValueError(f"{path}: missing a complete set of paired forecasts")
    x = np.array([[s[m] for s in samples.values()] for m in MODES], dtype=np.float64)
    if not np.isfinite(x).all() or np.any(x[..., 3:] < 0): raise ValueError("invalid error or count")
    counts = x[..., [4, 7, 8, 9, 10, 11]]
    if np.any(counts != np.floor(counts)) or np.any(counts[..., 1:] > 16) or np.any(counts[..., 0] > 16 * 64 * 64 * 3):
        raise ValueError("invalid 16-step window counts")
    if np.any(x[..., [4, 7, 8, 11]] != x[:1, :, [4, 7, 8, 11]]): raise ValueError("methods disagree on reference counts")
    if (np.any(x[..., 9] > x[..., 8]) or np.any(x[..., 11] > x[..., 8]) or np.any(x[..., 10] > np.minimum(x[..., 9], x[..., 11]))
            or np.any(x[..., 9] + x[..., 11] - x[..., 10] > x[..., 8]) or np.any(x[..., 12] > x[..., 8])):
        raise ValueError("impossible terminal counts or errors")
    return x


def score(x):
    """Average complete windows and pool moving pixels before converting to dB."""
    n, sums = x.shape[1], x.sum(axis=1)
    ratio = lambda a, b: np.divide(sums[:, a], sums[:, b], out=np.full(len(x), np.nan), where=sums[:, b] > 0)
    return np.stack([sums[:, 0] / n, sums[:, 1] / n, sums[:, 2] / n, -10 * np.log10(np.maximum(ratio(3, 4) / 4, 1e-12)),
                     sums[:, 5] / n, ratio(6, 7), ratio(12, 8)], axis=1)


def report(name, stats, draws, wins, n, done):
    bounds = np.quantile(draws[1:2] - draws, [0.025, 0.975], axis=1)
    for i, mode in enumerate(MODES):
        values = [*stats[i], stats[1, 1] - stats[i, 1], *bounds[:, i]]
        print(name, mode, *("NA" if np.isnan(v) else f"{v:.8f}" for v in values), wins[i], n, *done[i], sep=",")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--game", action="append", nargs="+", required=True, metavar="ARG")
    args, groups = parser.parse_args(), {}
    for name, *files in args.game:
        if not files or name in groups or name == "macro" or not name.isidentifier():
            parser.error("supply a unique simulator name and one or more CSVs per --game")
        groups[name] = load(files)
    print("game,mode,first,psnr,ssim,moving_db,temporal_mae,reward_mae,brier,pair_minus_mode_db,lower,upper,wins,windows,decisions,predicted,hits,positives")
    rng, results = np.random.default_rng(2316), []
    for name, x in sorted(groups.items()):
        n, values, draws = x.shape[1], x[:, :, 1], np.empty((len(MODES), BOOTSTRAPS))
        for start in range(0, BOOTSTRAPS, 250):
            slots = draws[:, start:start + 250]
            slots[:] = values[:, rng.integers(n, size=(slots.shape[1], n))].mean(axis=-1)
        item = (score(x), draws, (values[1:2] > values).sum(axis=1), n, x[:, :, [8, 9, 10, 11]].sum(axis=1).astype(int))
        report(name, *item); results.append(item)
    metrics, replicas, wins, sizes, totals = zip(*results)
    report("macro", np.mean(metrics, axis=0), np.mean(replicas, axis=0), np.sum(wins, axis=0), sum(sizes), np.sum(totals, axis=0))


if __name__ == "__main__":
    main()
