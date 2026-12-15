"""Fit and compress the optional DFL-Rank readout with NumPy. See docs/notes/rank-decoder.md."""

import argparse
import os
from pathlib import Path

# Fix BLAS scheduling before importing NumPy for reproducible small matrix products.
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np

# Inputs appear in RankInput.features order. Clip normalized values at three
# units so unusually large clusters cannot dominate the correction.
CENTER = np.array([
    .35, .35, -1., 0., 1., 1., .2, 1., 1.5, 0., .05, 0., .18, .1, .02,
    .2, .25, .1, .1, .05, .1, .12, .1, .1, .1,
], dtype="f")
GAIN = np.array([
    3., 3., .45, 1.25, 1.25, 2., 3., 2., 1.75, 1.5, 18., 3., 4., 6., 22.,
    3., 3., 4., 4., 5., 4., 3., 4., 4., 5.,
], dtype="f")
# Match the retained count near confidence .25 on the development images.
LOGIT_OFFSET = 1.036


def train(rows, steps=7200):
    """Predict the TP bits at .50, .75 and the fraction across all ten IoUs."""
    width, batch, reg = 32, 2048, .00008
    rng = np.random.default_rng(2316)
    normalized = np.ascontiguousarray(((rows[:, 3:] - CENTER) * GAIN).clip(-3., 3.))
    labels = rows[:, :3].copy()
    baseline = rows[:, 5:6].copy()  # logit of the frozen four-pass loop
    a = (rng.normal(size=(len(GAIN) + 1, width)) * .25).astype("f")
    b = np.zeros((width + 1, 3), dtype="f")
    b[-1] = [-.1, -.9, -.9]
    params = [a, b]
    first = [np.zeros_like(p) for p in params]
    second = [np.zeros_like(p) for p in params]

    for step in range(steps):
        pick = rng.integers(len(rows), size=batch)
        x, y, z = normalized[pick], labels[pick], baseline[pick]
        h = x @ a[:-1] + a[-1]
        gate = 1. / (1. + np.exp(-h.clip(-30, 30)))
        act = h * gate
        pred = z + act @ b[:-1] + b[-1]
        # Mean binary cross-entropy gradient with three shared logits.
        d = (1. / (1. + np.exp(-pred.clip(-40, 40))) - y) / batch
        dh = (d @ b[:-1].T) * (gate + act * (1. - gate))
        grads = [
            np.vstack([x.T @ dh, dh.sum(0)]) + reg * a,
            np.vstack([act.T @ d, d.sum(0)]) + reg * b,
        ]
        lr = .015 if step < steps * .7 else .004
        for p, m, v, g in zip(params, first, second, grads):
            m *= .9
            m += .1 * g
            v *= .999
            v += .001 * g * g
            p -= lr * np.sqrt(1. - .999 ** (step + 1)) / (1. - .9 ** (step + 1)) * m / (np.sqrt(v) + 1e-7)
    return a, b


def literal(x):
    # Round the fitted weights to six decimal places, then emit each f32
    # with the shortest decimal representation that round-trips in Rust.
    return np.format_float_positional(np.float32(f"{x:.6f}"), unique=True, trim="0")


def matrix(values):
    return ",\n".join(
        "    " + ", ".join(literal(x) for x in values[j:j + 8]) for j in range(0, len(values), 8)
    )


def vector(name, values):
    return (f"#[rustfmt::skip]\npub(super) const {name}: [f32; {len(values)}] = [\n"
            f"{matrix(values)},\n];\n")


def compress(a, heads):
    """Combine logits and keep the twelve units with the largest curvature bounds."""
    b = heads @ np.array([.125, .125, .75], dtype="f")
    ranked = np.argsort(-(np.abs(b[:-1]) * np.sum(a * a, axis=0)), kind="stable")
    keep, fold = ranked[:12], ranked[12:]
    # SiLU(t) = t/2 + t*tanh(t/2)/2. Approximate the weak units by their
    # linear term, including their biases, with error at most t*t/4 each.
    linear = (a[:, fold] @ b[fold]) * .5
    shift = float(b[-1] + linear[-1]) + LOGIT_OFFSET
    s = "//! Weights for the optional DFL rank readout. See bench/fusion/train_rank.py.\n\n"
    s += vector("CENTER", CENTER) + vector("GAIN", GAIN)
    s += vector("BIAS", a[-1, keep]) + vector("OUTPUT", b[keep]) + vector("LINEAR", linear[:-1])
    s += f"pub(super) const SHIFT: f32 = {literal(shift)};\n\n"
    s += "#[rustfmt::skip]\npub(super) const INPUT: [[f32; 12]; 25] = [\n"
    for row in a[:-1, keep]:
        s += "    [\n" + "\n".join("    " + line for line in matrix(row).splitlines()) + ",\n    ],\n"
    return s + "];\n"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("rows", type=Path, help="little-endian rows from export_rank_training_rows")
    p.add_argument("output", type=Path, help="destination weights.rs")
    args = p.parse_args()
    rows = np.memmap(args.rows, mode="r", dtype="<f4").reshape(-1, 28)
    if not np.isfinite(rows).all() or np.any((rows[:, :3] < 0.) | (rows[:, :3] > 1.)):
        raise ValueError("Invalid feature or target in training data")
    print(f"Fitting on {len(rows):,} rows", flush=True)
    args.output.write_text(compress(*train(rows)), encoding="utf8", newline="\n")


if __name__ == "__main__":
    main()
