"""Fit and compress the optional DFL-Rank readout with NumPy. See docs/notes/rank-decoder.md."""

import json, sys
from pathlib import Path

_BENCH = str(Path(__file__).resolve().parents[1])
if _BENCH not in sys.path:
    sys.path.insert(0, _BENCH)

from _common import cli, set_single_thread_blas  # noqa: E402

set_single_thread_blas()
import numpy as np  # noqa: E402

CENTER = np.array([
    .35, .35, -1., 0., 1., 1., .2, 1., 1.5, 0., .05, 0., .18, .1, .02,
    .2, .25, .1, .1, .05, .1, .12, .1, .1, .1,
], dtype="f")
GAIN = np.array([
    3., 3., .45, 1.25, 1.25, 2., 3., 2., 1.75, 1.5, 18., 3., 4., 6., 22.,
    3., 3., 4., 4., 5., 4., 3., 4., 4., 5.,
], dtype="f")
IOU_CENTER, IOU_GAIN, LOGIT_OFFSET = np.array([0., 0.], dtype="f"), np.array([.45, .45], dtype="f"), 1.036
_VECTOR_FIELDS = ("center", "gain", "bias", "output", "linear")


def feature_stats(with_iou=False):
    return (np.concatenate([CENTER, IOU_CENTER]), np.concatenate([GAIN, IOU_GAIN])) if with_iou else (CENTER, GAIN)


def train(rows, steps=7200, batch=2048, seed=2316, center=CENTER, gain=GAIN):
    """Predict the TP bits at .50, .75 and the fraction across all ten IoUs."""
    width, reg = 32, .00008
    if rows.shape[1] != 3 + len(gain):
        raise ValueError(f"Expected {3 + len(gain)} columns, got {rows.shape[1]}")
    rng = np.random.default_rng(seed)
    normalized = np.ascontiguousarray(((rows[:, 3:] - center) * gain).clip(-3., 3.))
    labels, baseline = rows[:, :3].copy(), rows[:, 5:6].copy()
    a = (rng.normal(size=(len(gain) + 1, width)) * .25).astype("f")
    b = np.zeros((width + 1, 3), dtype="f"); b[-1] = [-.1, -.9, -.9]
    params = [a, b]
    first, second = [np.zeros_like(p) for p in params], [np.zeros_like(p) for p in params]

    for step in range(steps):
        pick = rng.integers(len(rows), size=batch)
        x, y, z = normalized[pick], labels[pick], baseline[pick]
        h = x @ a[:-1] + a[-1]
        gate = 1. / (1. + np.exp(-h.clip(-30, 30)))
        act = h * gate
        pred = z + act @ b[:-1] + b[-1]
        d = (1. / (1. + np.exp(-pred.clip(-40, 40))) - y) / batch
        dh = (d @ b[:-1].T) * (gate + act * (1. - gate))
        grads = [np.vstack([x.T @ dh, dh.sum(0)]) + reg * a, np.vstack([act.T @ d, d.sum(0)]) + reg * b]
        lr = .015 if step < steps * .7 else .004
        for p, m, v, g in zip(params, first, second, grads):
            m *= .9; m += .1 * g; v *= .999; v += .001 * g * g
            p -= lr * np.sqrt(1. - .999 ** (step + 1)) / (1. - .9 ** (step + 1)) * m / (np.sqrt(v) + 1e-7)
    return a, b


def _rounded(x): return np.float32(f"{x:.6f}")
def literal(x): return np.format_float_positional(_rounded(x), unique=True, trim="0")
def matrix(values): return ",\n".join("    " + ", ".join(literal(x) for x in values[j:j + 8]) for j in range(0, len(values), 8))
def vector(name, values): return f"#[rustfmt::skip]\npub(super) const {name}: [f32; {len(values)}] = [\n{matrix(values)},\n];\n"


def compress_arrays(a, heads, center=CENTER, gain=GAIN):
    """Combine logits and keep the twelve units with the largest curvature bounds."""
    b = heads @ np.array([.125, .125, .75], dtype="f")
    ranked = np.argsort(-(np.abs(b[:-1]) * np.sum(a * a, axis=0)), kind="stable")
    keep, fold = ranked[:12], ranked[12:]
    linear = (a[:, fold] @ b[fold]) * .5
    return {"center": center, "gain": gain, "bias": a[-1, keep], "output": b[keep],
            "linear": linear[:-1], "shift": float(b[-1] + linear[-1]) + LOGIT_OFFSET, "input": a[:-1, keep]}


def compress(a, heads, center=CENTER, gain=GAIN, *, as_table=False):
    """Emit Rust weights: legacy 25-feature `weights.rs` constants or a `RankTable<N>` module."""
    t, n_features = compress_arrays(a, heads, center=center, gain=gain), len(center)
    indent = lambda s, pad: "\n".join(pad + line for line in s.splitlines())
    if as_table or n_features != len(CENTER):
        fields = "".join(f"    {k}: [\n{indent(matrix(t[k]), '    ')},\n    ],\n" for k in _VECTOR_FIELDS)
        rows = "".join(f"        [\n{indent(matrix(r), '        ')},\n        ],\n" for r in t["input"])
        return (f"//! IoU-aware DFL rank readout table (`RankTable<27>`). See bench/fusion/train_rank.py --with-iou.\n\n"
                f"#[rustfmt::skip]\npub(super) const TABLE: super::RankTable<{n_features}> = super::RankTable {{\n"
                f"{fields}    shift: {literal(t['shift'])},\n    input: [\n{rows}    ],\n}};\n")
    vecs = "".join(vector(k.upper(), t[k]) for k in _VECTOR_FIELDS)
    rows = "".join(f"    [\n{indent(matrix(r), '    ')},\n    ],\n" for r in t["input"])
    return (f"//! Weights for the optional DFL rank readout. See bench/fusion/train_rank.py.\n\n{vecs}"
            f"pub(super) const SHIFT: f32 = {literal(t['shift'])};\n\n"
            f"#[rustfmt::skip]\npub(super) const INPUT: [[f32; 12]; {n_features}] = [\n{rows}];\n")


def compress_json(a, heads, center=CENTER, gain=GAIN):
    """Serialize compressed readout weights as JSON (for offline analysis or custom loaders)."""
    t = compress_arrays(a, heads, center=center, gain=gain)
    vals = lambda row: [float(_rounded(x)) for x in row]
    doc = {"num_features": len(center), **{k: vals(t[k]) for k in _VECTOR_FIELDS},
           "shift": float(_rounded(t["shift"])), "input": [vals(r) for r in t["input"]]}
    return json.dumps(doc, indent=2) + "\n"


_CLI_SPEC = (
    ("rows", {"type": Path, "help": "little-endian rows from export_rank_training_rows"}),
    ("output", {"type": Path, "help": "destination weights.rs (25 features), weights_iou.rs (`RankTable<27>` with --with-iou), or .json"}),
    ("--with-iou", {"action": "store_true", "help": "read 30-column rows (27 features including iou_logit and cluster_mean_iou_logit) and emit a `RankTable<27>` module (or JSON)"}),
    ("--json", {"action": "store_true", "help": "emit runtime JSON format (`LoadedRankTable::from_file`) regardless of output file extension"}),
    ("--steps", {"type": int, "default": 7200, "help": "Adam training steps (default: 7200)"}),
    ("--batch", {"type": int, "default": 2048, "help": "mini-batch size (default: 2048)"}),
    ("--seed", {"type": int, "default": 2316, "help": "RNG seed (default: 2316)"}),
)


def main():
    args = cli(_CLI_SPEC, __doc__)
    if args.with_iou and args.output.name == "weights.rs":
        raise ValueError("--with-iou emits a `RankTable<27>` module incompatible with the 25-feature `weights.rs`; write to a dedicated file such as `weights_iou.rs` or `.json`")
    center, gain = feature_stats(args.with_iou)
    cols, nbytes = 3 + len(center), args.rows.stat().st_size
    if nbytes == 0 or nbytes % (cols * 4) != 0:
        raise ValueError(f"{args.rows} size ({nbytes} bytes) is not a positive multiple of {cols * 4} bytes ({cols} f32 cols)")
    rows = np.memmap(args.rows, mode="r", dtype="<f4").reshape(-1, cols)
    if not np.isfinite(rows).all() or np.any((rows[:, :3] < 0.) | (rows[:, :3] > 1.)):
        raise ValueError("Invalid feature or target in training data")
    print(f"Fitting on {len(rows):,} rows ({len(center)} features)", flush=True)
    weights = train(rows, steps=args.steps, batch=args.batch, seed=args.seed, center=center, gain=gain)
    text = compress_json(*weights, center=center, gain=gain) if (args.json or args.output.suffix.lower() == ".json") else compress(*weights, center=center, gain=gain, as_table=args.with_iou)
    args.output.write_text(text, encoding="utf8", newline="\n")


if __name__ == "__main__":
    main()
