"""Confidence gates (z-threshold and James-Stein shrinkage) on saved per-side refiner distributions."""

import os, sys
from pathlib import Path
import numpy as np

sys.path[:0] = [str(p) for p in (Path(__file__).resolve().parent, Path(__file__).resolve().parents[1], Path(__file__).resolve().parents[1] / "fusion") if str(p) not in sys.path]
from _common import cli  # noqa: E402
from data import FeatureDump  # noqa: E402
from evaluate import score_variants  # noqa: E402

N = np.array([-1.0, -1.0, 1.0, 1.0], dtype=np.float32)


def main():
    a = cli(("dump", "gt", "refined", ("--z", {"type": float, "nargs": "*", "default": [0.5, 1.0, 1.5]}), ("--js", {"type": float, "nargs": "*", "default": [1.0, 2.0]})))
    d = FeatureDump(a.dump, os.path.join(a.dump, "boxes.npz"))
    box, z = np.asarray(d.t["box"]), np.load(a.refined[:-4] + "-dist.npz")
    s, mu, sd = z["scale"], z["mean"], z["std"]
    ratio = np.abs(mu) / np.maximum(sd, 1e-6)
    print(f"|E|/std quantiles 10/50/90%: {np.percentile(ratio, [10, 50, 90]).round(3)}")
    raw = {**{f"z{c}": np.where(ratio > c, mu, 0.0) for c in a.z}, **{f"js{c}": mu * np.maximum(0.0, 1 - c * sd ** 2 / np.maximum(mu ** 2, 1e-12)) for c in a.js}}
    score_variants(d, a.gt, {f"{k:<8} sides moved {(r != 0).mean():.3f} ": box + N * s * r for k, r in raw.items()})


if __name__ == "__main__":
    main()
