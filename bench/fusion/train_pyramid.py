"""Regenerate the optional four-view refinement. See docs/notes/pyramid-readout.md."""

import argparse
import hashlib
import os
from pathlib import Path
import random

# Fix the BLAS schedule before importing NumPy.
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np

# Four training lists and one disjoint audit list, in that order. LF-terminated.
LIST_HASHES = (
    "565c14dfa61b60090e5b2e604ce2caa6f5751b27bc9a93786abda9df9c4cc7de",
    "beeb9fceff4266e02dc2d32b339d6e17c852080b2b1c27b4a0d120c4957273eb",
    "585b31c24c2f9d04c7a5af903f20aaf9c5977f6701ee7a018e22a7dd0b438c95",
    "2215afb45e0228432046d1742775399d67ea4b830cf8785a86a19aa58237ec45",
    "c160c9dfa4d46eb7dc0b30a952601f3510fff769ac89d177b433c67988c6555b",
)


def select(coco, out):
    """Exclude the DFL-Rank and development examples before drawing groups."""
    pool = sorted(p.name for p in (coco / "train2017").glob("*.jpg"))
    if len(pool) != 118287:
        raise ValueError("expected all 118287 COCO train2017 JPEGs")
    for seed, n in ((0, 5000), (2316, 16384)):
        exclude = np.random.default_rng(seed).choice(len(pool), size=n, replace=False)
        pool = sorted(set(pool) - {pool[i] for i in exclude})
    names = random.Random(118301).sample(pool, 5 * 4096)
    out.mkdir(parents=True, exist_ok=True)
    for i, expected in enumerate(LIST_HASHES):
        block = sorted(names[i * 4096:(i + 1) * 4096])
        data = ("\n".join(block) + "\n").encode()
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f"unexpected split for list {i}, check filenames and RNG versions")
        path = out / f"views-{i}.txt"
        with path.open("xb") as f:
            f.write(data)
        print(path, expected)


def sigmoid(x):
    return 1 / (1 + np.exp(-x.clip(-45., 45.)))


def logit(x):
    return np.log(x.clip(1e-6, 1)) - np.log((1 - x).clip(1e-6, 1))


def quality(a):
    """50 inputs in the order of Input::quality. Missing members have zero score."""
    v = a[:, 11:39].reshape(-1, 4, 7)
    sc, iou, rank = v[:, :, :3].transpose(2, 0, 1)
    present = (sc > 0).astype("f")
    n = present.sum(1)

    def avg(x):
        return (present * x).sum(1) / n

    def std(x):
        tmp = x - avg(x)[:, None]
        return np.sqrt(avg(tmp * tmp))

    dx = v[:, :, 3:]
    pos = a[:, 41:45].clip(-.5, 1.)
    prior, sw, sh = a[:, 8:11].T
    lg = logit(sc) * present
    scmax = sc.max(1)
    scmin = np.where(present, sc, 1).min(1)
    overlap = np.where(present, iou, 1).min(1)
    edge = np.abs(dx).max(2)
    change = dx[:, :, :2] + dx[:, :, 2:]
    center = np.abs(dx[:, :, :2] - dx[:, :, 2:]).sum(2)
    sizes = np.abs(change).sum(2)
    order = np.log(np.array([576, 640, 832, 1152], dtype="f"))
    order -= order.mean()
    slope = avg(sc * order) - avg(sc) * avg(order)
    # The Rust exporter also includes 22 frozen competition features.
    inputs = [
        prior, logit(prior), (sw + sh) * .5, np.abs(sw - sh), np.maximum(sw, sh), np.minimum(sw, sh),
        n, scmax, scmin, avg(sc), std(sc), avg(iou), overlap, avg(rank), avg(lg), std(lg),
        logit(scmax), avg(order), slope, avg(center), avg(sizes), edge.max(1), avg(change.sum(2)),
        a[:, 39], a[:, 40], pos.min(1), np.abs(pos).min(1), (pos < .015625).sum(1), a[:, 45:],
    ]
    return np.column_stack(inputs).astype("f")


def edges(a):
    """31 inputs per side. The four sides train the same regressor."""
    v = a[:, 11:39].reshape(-1, 4, 7)
    scores, ious, rank = v[:, :, :3].transpose(2, 0, 1)
    dx = v[:, :, 3:].transpose(0, 2, 1)
    n = (scores > 0).astype("f").sum(1, keepdims=True)
    length = np.tile(a[:, 9:11], (1, 2))
    other = length[:, [1, 0, 3, 2]]
    opp = dx[:, [2, 3, 0, 1]]
    adjacent = dx[:, [1, 0, 1, 0]] + dx[:, [3, 2, 3, 2]]
    spread = np.sqrt((dx * dx).sum(2) / n)
    mean = dx.sum(2) / n
    obj = np.column_stack([a[:, 8], n[:, 0] * .25, scores, ious, rank * .25])
    extra = [length, other, 10 * mean, 10 * spread, 10 * mean[:, [2, 3, 0, 1]]]
    parts = [
        np.broadcast_to(obj[:, None, :], (len(obj), 4, obj.shape[1])),
        np.stack(extra, axis=-1), 10 * dx, 10 * opp, 5 * adjacent,
    ]
    return np.concatenate(parts, axis=-1).reshape(len(a) * 4, -1).astype("f")


def targets(a):
    mask = a[:, 1].astype(np.int32)
    fraction = np.zeros(len(mask), np.float32)
    for k in range(10):
        fraction += ((mask >> k) & 1) * .1
    return np.column_stack((fraction, mask & 1, (mask >> 5) & 1, a[:, 2])).astype("f")


def chunks(a):
    for i in range(0, len(a), 32768):
        yield a[i:i + 32768]


def standardize(x):
    # F64 statistics without a second full copy of x.
    first = np.zeros(x.shape[1], np.float64)
    second = np.zeros_like(first)
    for s in chunks(x):
        y = s.astype(np.float64)
        first += y.sum(0)
        second += (y * y).sum(0)
    mean = first / len(x)
    var = np.maximum(0., second / len(x) - mean * mean)
    mean = mean.astype("f")
    gain = (1 / np.maximum(.04, np.sqrt(var))).astype("f")
    x -= mean
    x *= gain
    np.clip(x, -4., 4., out=x)
    return mean, gain


def optimize(x, y, z, is_edge):
    """Fit 16 SiLU units with AdamW. The score head learns a residual on z."""
    rng = np.random.default_rng(96283)
    lr0, batch, epochs = (.004, 768, 18) if is_edge else (.006, 3072, 10)
    if len(x) < batch:
        raise ValueError("insufficient training records")

    def draw(a, b):
        return rng.standard_normal((a, b), dtype="f") / np.float32(np.sqrt(a))

    params = [
        draw(x.shape[1], 16), np.zeros(16, "f"),
        draw(16, y.shape[1]) * (.03 if is_edge else .05), np.zeros(y.shape[1], "f"),
    ]
    first = [np.zeros_like(p) for p in params]
    second = [np.zeros_like(p) for p in params]
    count = 0
    for epoch in range(epochs):
        idx = rng.permutation(len(x))
        lr = np.float32(lr0 * (.15 + .85 * (1 + np.cos(np.pi * (epoch + .5) / epochs)) / 2))
        for j in range(0, len(x) - batch + 1, batch):
            q = idx[j:j + batch]
            count += 1
            w, b, p, c = params
            s = x[q]
            h = s @ w + b
            t = sigmoid(h)
            a = h * t
            pred = a @ p + c
            if is_edge:
                dy = pred - y[q]
                dz = dy / (np.sqrt(dy * dy + .18 ** 2) * batch)
            else:
                dz = (sigmoid(pred + z[q]) - y[q]) / np.float32(batch)
            dh = (dz @ p.T) * (t + a * (1 - t))
            grads = [s.T @ dh, dh.sum(0), a.T @ dz, dz.sum(0)]
            for par, g, m, v in zip(params, grads, first, second):
                m *= .9
                m += .1 * g
                v *= .99
                v += .01 * g * g
                m_hat = m / np.float32(1 - .9 ** count)
                v_hat = v / np.float32(1 - .99 ** count)
                par -= lr * (m_hat / (np.sqrt(v_hat) + 1e-7) + .005 * par)
        print("epoch", epoch + 1, "of", epochs, flush=True)
    return params


def train(directory, is_edge):
    rows = []
    # Columns 0..7 are the image index within the shard, TP mask, IoU,
    # crowd inclusion flag and four outward edge targets. Never read list 4.
    for j in range(4):
        path = directory / f"rows-{j}.bin"
        a = np.memmap(path, mode="r", dtype="<f4").reshape(-1, 67)
        if not np.isfinite(a).all() or a[0, 0] != 0 or a[-1, 0] != 4095 or np.any(np.diff(a[:, 0]) < 0):
            raise ValueError(f"invalid or incomplete shard {path}")
        use = a[:, 3] > 0
        if is_edge:
            use &= a[:, 2] >= .5
        rows.append(a[use])
    data = np.concatenate(rows)
    del rows
    y = data[:, 4:8].reshape(-1, 1).copy() * 20. if is_edge else targets(data)
    z = None if is_edge else logit(data[:, 8:9])
    x = np.empty((len(data) * 4, 31) if is_edge else (len(data), 50), dtype="f")
    start = 0
    for block in chunks(data):
        v = edges(block) if is_edge else quality(block)
        x[start:start + len(v)] = v
        start += len(v)
    del data
    print("edge" if is_edge else "score", "training matrix", x.shape, flush=True)
    stats = standardize(x)
    params = optimize(x, y, z, is_edge)
    if not all(np.isfinite(p).all() for p in [*stats, *params]):
        raise ValueError("non-finite parameters")
    return (*stats, *params)


def emit(score, edge):
    """Keep only the mean-quality output and the shared edge output."""
    def literal(v):
        t = str(np.float32(v))
        return t if "." in t or "e" in t else t + ".0"

    def format_rows(x, width, spaces):
        return [
            " " * spaces + ", ".join(map(literal, x[i:i + width])) + ","
            for i in range(0, len(x), width)
        ]

    def rows(name, params):
        mean, gain, w, b, p, c = params
        out = ["#[rustfmt::skip]", f"pub(super) static {name}: Readout<{len(mean)}> = Readout {{"]
        for k, x in [("center", mean), ("gain", gain)]:
            out.extend([f"    {k}: [", *format_rows(x, 6, 8), "    ],"])
        out.append("    projection: [")
        for v in w:
            out.extend(["        [", *format_rows(v, 5, 12), "        ],"])
        out.append("    ],")
        for k, x in [("bias", b), ("response", p[:, 0])]:
            out.extend([f"    {k}: [", *format_rows(x, 6, 8), "    ],"])
        out.extend([f"    intercept: {literal(c[0])},", "};"])
        return "\n".join(out)

    header = """// Generated by bench/fusion/train_pyramid.py on COCO train2017.
// Training split and feature contract in docs/notes/pyramid-readout.md.
#![allow(clippy::excessive_precision)]

use super::Readout;

"""
    return header + rows("SCORE", score) + "\n\n" + rows("EDGE", edge) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    lists = commands.add_parser("select", help="select disjoint lists of COCO training images")
    lists.add_argument("coco", type=Path)
    lists.add_argument("directory", type=Path)
    fit = commands.add_parser("fit", help="fit the two readouts from four native exports")
    fit.add_argument("directory", type=Path)
    fit.add_argument("output", type=Path, help="new Rust file to compare with weights.rs")
    args = parser.parse_args()
    if args.command == "select":
        select(args.coco, args.directory)
    else:
        if args.output.exists():
            parser.error("output file already exists")
        score, edge = train(args.directory, False), train(args.directory, True)
        with args.output.open("x", encoding="utf-8", newline="\n") as f:
            f.write(emit(score, edge))


if __name__ == "__main__":
    main()
