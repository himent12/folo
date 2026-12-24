"""Fit and compress the optional DFL-Rank readout with NumPy. See docs/notes/rank-decoder.md."""

import argparse
import json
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
# Optional extra features appended when FOLO_RANK_WITH_IOU=1 (v2_iou_head models):
# [kept_iou_logit, cluster_mean_iou_logit].
IOU_CENTER = np.array([0., 0.], dtype="f")
IOU_GAIN = np.array([.45, .45], dtype="f")
# Match the retained count near confidence .25 on the development images.
LOGIT_OFFSET = 1.036


def feature_stats(with_iou=False):
    if not with_iou:
        return CENTER, GAIN
    return np.concatenate([CENTER, IOU_CENTER]), np.concatenate([GAIN, IOU_GAIN])


def train(rows, steps=7200, batch=2048, seed=2316, center=CENTER, gain=GAIN):
    """Predict the TP bits at .50, .75 and the fraction across all ten IoUs."""
    width, reg = 32, .00008
    if rows.shape[1] != 3 + len(gain):
        raise ValueError(f"Expected {3 + len(gain)} columns, got {rows.shape[1]}")
    rng = np.random.default_rng(seed)
    normalized = np.ascontiguousarray(((rows[:, 3:] - center) * gain).clip(-3., 3.))
    labels = rows[:, :3].copy()
    baseline = rows[:, 5:6].copy()  # logit of the frozen four-pass loop
    a = (rng.normal(size=(len(gain) + 1, width)) * .25).astype("f")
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


def compress_arrays(a, heads, center=CENTER, gain=GAIN):
    """Combine logits and keep the twelve units with the largest curvature bounds."""
    b = heads @ np.array([.125, .125, .75], dtype="f")
    ranked = np.argsort(-(np.abs(b[:-1]) * np.sum(a * a, axis=0)), kind="stable")
    keep, fold = ranked[:12], ranked[12:]
    # SiLU(t) = t/2 + t*tanh(t/2)/2. Approximate the weak units by their
    # linear term, including their biases, with error at most t*t/4 each.
    linear = (a[:, fold] @ b[fold]) * .5
    shift = float(b[-1] + linear[-1]) + LOGIT_OFFSET
    return {
        "center": center,
        "gain": gain,
        "bias": a[-1, keep],
        "output": b[keep],
        "linear": linear[:-1],
        "shift": shift,
        "input": a[:-1, keep],
    }


def compress(a, heads, center=CENTER, gain=GAIN, *, as_table=False):
    """Emit Rust weights: legacy 25-feature `weights.rs` constants or a `RankTable<N>` module."""
    t = compress_arrays(a, heads, center=center, gain=gain)
    n_features = len(center)
    if as_table or n_features != len(CENTER):
        def field(name, values):
            return f"    {name}: [\n" + "\n".join("    " + line for line in matrix(values).splitlines()) + ",\n    ],\n"

        s = "//! IoU-aware DFL rank readout table (`RankTable<27>`). See bench/fusion/train_rank.py --with-iou.\n\n"
        s += f"#[rustfmt::skip]\npub(super) const TABLE: super::RankTable<{n_features}> = super::RankTable {{\n"
        s += field("center", t["center"])
        s += field("gain", t["gain"])
        s += field("bias", t["bias"])
        s += field("output", t["output"])
        s += field("linear", t["linear"])
        s += f"    shift: {literal(t['shift'])},\n"
        s += "    input: [\n"
        for row in t["input"]:
            s += "        [\n" + "\n".join("        " + line for line in matrix(row).splitlines()) + ",\n        ],\n"
        return s + "    ],\n};\n"

    s = "//! Weights for the optional DFL rank readout. See bench/fusion/train_rank.py.\n\n"
    s += vector("CENTER", t["center"]) + vector("GAIN", t["gain"])
    s += vector("BIAS", t["bias"]) + vector("OUTPUT", t["output"]) + vector("LINEAR", t["linear"])
    s += f"pub(super) const SHIFT: f32 = {literal(t['shift'])};\n\n"
    s += f"#[rustfmt::skip]\npub(super) const INPUT: [[f32; 12]; {n_features}] = [\n"
    for row in t["input"]:
        s += "    [\n" + "\n".join("    " + line for line in matrix(row).splitlines()) + ",\n    ],\n"
    return s + "];\n"


def compress_json(a, heads, center=CENTER, gain=GAIN):
    """Serialize compressed readout weights as JSON (for offline analysis or custom loaders)."""
    t = compress_arrays(a, heads, center=center, gain=gain)
    return json.dumps(
        {
            "num_features": len(center),
            "center": [float(np.float32(f"{x:.6f}")) for x in t["center"]],
            "gain": [float(np.float32(f"{x:.6f}")) for x in t["gain"]],
            "bias": [float(np.float32(f"{x:.6f}")) for x in t["bias"]],
            "output": [float(np.float32(f"{x:.6f}")) for x in t["output"]],
            "linear": [float(np.float32(f"{x:.6f}")) for x in t["linear"]],
            "shift": float(np.float32(f"{t['shift']:.6f}")),
            "input": [[float(np.float32(f"{x:.6f}")) for x in row] for row in t["input"]],
        },
        indent=2,
    ) + "\n"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("rows", type=Path, help="little-endian rows from export_rank_training_rows")
    p.add_argument(
        "output",
        type=Path,
        help="destination weights.rs (25 features), weights_iou.rs (`RankTable<27>` with --with-iou), or .json",
    )
    p.add_argument(
        "--with-iou",
        action="store_true",
        help="read 30-column rows (27 features including iou_logit and cluster_mean_iou_logit) and emit a `RankTable<27>` module (or JSON)",
    )
    p.add_argument(
        "--json",
        action="store_true",
        help="emit runtime JSON format (`LoadedRankTable::from_file`) regardless of output file extension",
    )
    p.add_argument("--steps", type=int, default=7200, help="Adam training steps (default: 7200)")
    p.add_argument("--batch", type=int, default=2048, help="mini-batch size (default: 2048)")
    p.add_argument("--seed", type=int, default=2316, help="RNG seed (default: 2316)")
    args = p.parse_args()
    if args.with_iou and args.output.name == "weights.rs":
        raise ValueError(
            "--with-iou emits a `RankTable<27>` module incompatible with the 25-feature `weights.rs`; "
            "write to a dedicated file such as `weights_iou.rs` or `.json`"
        )
    center, gain = feature_stats(args.with_iou)
    cols = 3 + len(center)
    nbytes = args.rows.stat().st_size
    if nbytes == 0 or nbytes % (cols * 4) != 0:
        raise ValueError(
            f"{args.rows} size ({nbytes} bytes) is not a positive multiple of {cols * 4} bytes ({cols} f32 cols)"
        )
    rows = np.memmap(args.rows, mode="r", dtype="<f4").reshape(-1, cols)
    if not np.isfinite(rows).all() or np.any((rows[:, :3] < 0.) | (rows[:, :3] > 1.)):
        raise ValueError("Invalid feature or target in training data")
    print(f"Fitting on {len(rows):,} rows ({len(center)} features)", flush=True)
    weights = train(rows, steps=args.steps, batch=args.batch, seed=args.seed, center=center, gain=gain)
    if args.json or args.output.suffix.lower() == ".json":
        text = compress_json(*weights, center=center, gain=gain)
    else:
        text = compress(*weights, center=center, gain=gain, as_table=args.with_iou)
    args.output.write_text(text, encoding="utf8", newline="\n")


if __name__ == "__main__":
    main()
