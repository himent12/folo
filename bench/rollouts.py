"""Pair the feedback and color_feedback bench CSVs by file, rollout and frame.

Run python bench/rollouts.py FILE.csv [MORE.csv ...] with Python 3 and NumPy.
Pool only sources from the same experiment, e.g. several clips of the same horizon,
resolution, model and solver settings.
"""

import argparse, csv, sys
from pathlib import Path
import numpy as np

_HERE = str(Path(__file__).resolve().parent)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from _common import read_text_auto  # noqa: E402


def read(path):
    rows = csv.DictReader(read_text_auto(path).splitlines())
    camera = "j" in (rows.fieldnames or [])
    by_seed = {}
    for row in rows:
        seed = int(row.pop("seed"))
        key = (int(row.pop("j", 0)), row.pop("feedback"))
        entries = by_seed.setdefault(seed, {})
        if key in entries or key[1] not in ("false", "true"):
            raise ValueError(f"{path}: duplicate or invalid mode at {seed}, {key}")
        entries[key] = {k: float(v) for k, v in row.items()}

    if not by_seed:
        raise ValueError(f"{path}: no observations")
    steps = len(next(iter(by_seed.values()))) // 2
    order = [(j, on) for j in range(steps) for on in ("false", "true")]
    runs = []
    for seed, entries in sorted(by_seed.items()):
        if not steps or entries.keys() != set(order):
            raise ValueError(f"{path}: missing or unmatched frames at {seed}")
        runs.append([entries[k] for k in order])
    return camera, steps, runs


def report(paths):
    sets = [read(path) for path in paths]
    camera, steps, _ = sets[0]
    if len({p.resolve() for p in paths}) != len(paths) or any(s[:2] != (camera, steps) for s in sets):
        raise ValueError("use distinct files of one kind and horizon")
    runs = [run for _, _, group in sets for run in group]
    n = len(runs)

    def values(name):
        a = np.array([[r[name] for r in run] for run in runs]).reshape(n, steps, 2)
        if not np.isfinite(a).all():
            raise ValueError(f"nonfinite {name}")
        return a

    scores = values("psnr" if camera else "mean_db")
    display = values("corrected_db")
    for name in ["copy_db", "moving_channels"] + ([] if camera else ["rewards"]):
        a = values(name)
        if np.any(a[:, :, 0] != a[:, :, 1]):
            raise ValueError(f"unmatched control: {name}")
    if np.any(scores[:, :, 1] != display[:, :, 1]):
        raise ValueError("feedback must display the corrected prediction")

    # Keep whole windows together. Reuse the same bootstrap weights for both modes.
    rng = np.random.default_rng(2316)
    weights = np.empty((4001, n), dtype=float)
    weights[0] = 1
    for row in weights[1:]:
        row[:] = np.bincount(rng.integers(n, size=n), minlength=n)
    weights /= n

    def mean(a):
        return weights @ a.mean(axis=1)

    def show(label, pairs):
        off, on = pairs[0]
        delta = pairs[:, 1] - pairs[:, 0]
        low, high = np.percentile(delta[1:], [2.5, 97.5])
        print(f"{label:<22} {off:11.6f} {on:11.6f} {delta[0]:+11.6f} [{low:+.6f}, {high:+.6f}]")

    wins = np.sum(scores[:, :, 1].mean(axis=1) > scores[:, :, 0].mean(axis=1))
    print(f"{n} paired rollouts, {wins} with higher mean PSNR under feedback")
    print(f"{'Metric':<22} {'Reference':>11} {'Feedback':>11} {'Change':>11}  95% paired interval")
    show("Mean PSNR (dB)", mean(scores))
    show("vs display only (dB)", mean(display))
    copy = values("copy_db")
    copy[:, :, 1] = scores[:, :, 1]
    show("vs copy (dB)", mean(copy))
    if camera:
        show("First PSNR (dB)", mean(scores[:, :1]))
        show("Last PSNR (dB)", mean(scores[:, -1:]))
        show("RGB MAE", mean(values("mae")))
    else:
        show("First PSNR (dB)", mean(values("first_db")))
        show("SSIM", mean(values("ssim")))
        counts = mean(values("rewards"))
        if np.all(counts > 0):
            show("Reward MAE", mean(values("reward_abs")) / counts)
    show("Temporal MAE", mean(values("temporal_mae")))
    active = mean(values("moving_channels"))
    if np.all(active > 0):
        mse = mean(values("moving_sse")) / active
        show("Moving PSNR (dB)", -10 * np.log10(np.maximum(mse / 4, 1e-12)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", nargs="+", type=Path)
    report(parser.parse_args().csv)
