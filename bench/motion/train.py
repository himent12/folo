"""Fit a 3×3 temporal RGB readout from pre-recorded frozen trajectories."""

import argparse, hashlib, sys
from pathlib import Path

_BENCH = str(Path(__file__).resolve().parents[1])
if _BENCH not in sys.path:
    sys.path.insert(0, _BENCH)

from _common import set_single_thread_blas  # noqa: E402

set_single_thread_blas()
import numpy as np  # noqa: E402

GAMES = ("arena", "breakout", "pong", "shooter")
load = lambda root, name: np.memmap(root / f"stencil-{name}.bin", dtype="<f4", mode="r").reshape(-1, 70)


def select(root, rng, cap, lead):
    parts = []
    for game in GAMES:
        sub = []
        for seed in range(4):
            d = load(root, f"{seed}-{game}")
            ids = np.flatnonzero((d[:, 67] < lead) & (d[:, 68] % 48 < 40))
            sub.append(d[rng.choice(ids, min(cap // 4, len(ids)), replace=False)])
        parts.append(np.concatenate(sub))
    for k in ("court", "widefit"):
        d = np.concatenate([load(root, f"{k}-{clip}-{mode}") for clip in (0, 150, 300) for mode in ("raw", "mean", "zero")])
        ids = np.flatnonzero(d[:, 67] < lead)
        parts.append(d[rng.choice(ids, min(cap, len(ids)), replace=False)])
    return parts


def fit(root):
    lead, power, huber, stat, motion, cam_motion, tv, anchor, colour = 7, 0.88, 0.1, 0.70, 1.8, 3.0, 0.85, 0.5, 0.0
    ac, alpha, cap, dim, steps, smooth, reg, seed, abs_time, abs_rgb, batch = 1.5, 1.0, 520000, 16, 7600, 0.25, 0.0015, 18731, 7.0, 1.5, 2048
    rng = np.random.default_rng(seed)
    parts = select(root, rng, cap, lead)
    sizes, x = [len(d) for d in parts], np.concatenate(parts); del parts
    w = (x[:, 66] ** stat / (0.000025 + x[:, 65]) ** power) * (1.0 + x[:, 69] * (motion - 1.0 + cam_motion * (np.arange(len(x)) >= sum(sizes[:4]))))
    ptr = 0
    for i, n in enumerate(sizes):
        ww = w[ptr : ptr + n]; ww *= (ac if i == 0 else (alpha if i >= 4 else 1.0)) / (ww.sum() / cap); ptr += n
    x[:, 65] = w / w.mean() * 800
    mt = (np.expm1(x[:, 7]) / 64.0) ** 2
    blend = np.clip(anchor * mt / (mt + 0.0064) + colour * (0.0016 / (0.0016 + mt)), 0.0, 0.96)[:, None]
    target = x[:, 56:59] - x[:, 59:62]
    x[:, 56:59] += blend * (x[:, 59:62] - x[:, 56:59]); x[:, 56:59] -= x[:, 59:62]; x[:, 59:62] = target
    x[:, 69] = np.arange(len(x)) >= sum(sizes[:4])
    mu, sd = x[::4, :32].mean(axis=0, dtype=np.float64).astype("f"), np.maximum(x[::4, :32].std(axis=0, dtype=np.float64), 0.16).astype("f")
    x[:, :32] = (x[:, :32] - mu) / sd
    weights, projection, bias, offset = rng.normal(0, 0.18, size=(32, dim)).astype("f"), rng.normal(0, 0.021, size=(dim, 8)).astype("f"), np.zeros(dim, "f"), np.zeros(8, "f")
    params = [weights, bias, projection, offset]
    moments, variance = [p * 0 for p in params], [p * 0 for p in params]
    for i in range(1, steps + 1):
        d = x[rng.integers(len(x), size=batch)]
        hidden = d[:, :32] @ weights + bias; sig = 1.0 / (1.0 + np.exp(-np.clip(hidden, -32.0, 32.0))); act = hidden * sig
        coeff, basis = act @ projection + offset, d[:, 32:56].reshape(batch, 8, 3)
        shift = np.einsum("ikc,ik->ic", basis, coeff); err = shift - d[:, 56:59]; tmp = err - d[:, 62:65]
        der = (err / np.sqrt(1.0 + np.mean(err * err, axis=1, keepdims=True) / (huber * huber))
               + tv * tmp / np.sqrt(1.0 + np.mean(tmp * tmp, axis=1, keepdims=True) / (0.025**2)))
        if abs_rgb + abs_time:
            for weight, origin in ((abs_rgb, -d[:, 59:62]), (abs_time, -d[:, 59:62] - d[:, 62:65])):
                delta = shift + origin; der += weight * d[:, 69:70] * delta / np.sqrt(1.0 + (delta / 0.012) ** 2)
        if smooth > 0: der += smooth * shift
        der *= d[:, 65:66]
        dc = (np.einsum("ikc,ic->ik", basis, der) + reg * coeff) / batch
        dh = (dc @ projection.T) * sig * (1.0 + hidden * (1.0 - sig))
        lr = (0.00015 + 0.004 * (1.0 + np.cos(np.pi * i / steps)) * 0.5) * np.sqrt(1.0 - 0.998**i) / (1.0 - 0.9**i)
        for g, p, m, v in zip((d[:, :32].T @ dh, dh.sum(0), act.T @ dc, dc.sum(0)), params, moments, variance):
            m += 0.1 * (g - m); v += 0.002 * (g * g - v); p -= lr * m / (1.0e-7 + np.sqrt(v))
    bias -= (mu / sd) @ weights; weights /= sd[:, None]
    assert all(np.isfinite(p).all() for p in params)
    return params


def render(params):
    vec = lambda row: "[" + ", ".join(str(v) for v in row) + "]"
    array = lambda name, mat: f"#[rustfmt::skip]\npub(super) const {name}: [[f32; {mat.shape[1]}]; {mat.shape[0]}] = [\n" + "".join("    " + vec(r) + ",\n" for r in mat) + "];\n"
    bias = lambda name, data: f"#[rustfmt::skip]\npub(super) const {name}: [f32; {len(data)}] = {vec(data)};\n"
    w, b, p, q = params
    return "//! Fixed RGB correction weights. Regenerate with bench/motion/train.py.\n\n" + array("INPUT", w) + bias("HIDDEN", b) + array("OUTPUT", p) + bias("OFFSET", q)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("rows", type=Path, help="directory with the 34 stencil files")
    p.add_argument("output", type=Path, help="new Rust file to write")
    args = p.parse_args()
    params = fit(args.rows)
    floats = np.concatenate([x.ravel() for x in params]).astype("<f4"); assert floats.size == 664
    text = render(params).encode("utf-8")
    with args.output.open("xb") as f: f.write(text)
    print("F32 SHA-256", hashlib.sha256(floats.tobytes()).hexdigest())
    print("Rust SHA-256", hashlib.sha256(text).hexdigest())


if __name__ == "__main__":
    main()
