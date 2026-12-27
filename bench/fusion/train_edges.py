"""Recreate the single-pass RGB edge adjustment. See docs/notes/box-edges.md."""

from __future__ import annotations

import argparse, hashlib, json, random, sys, time
from pathlib import Path
import numpy as np

_BENCH = str(Path(__file__).resolve().parents[1])
if _BENCH not in sys.path:
    sys.path.insert(0, _BENCH)

from _common import add_args  # noqa: E402

# NumPy also supports a slower CPU-only refit. The published matrices use CUDA.
xp = np
width = 136


def _excluded_ids(images, exclude):
    """Resolve extra filename lists against the full split, including existing holdouts."""
    by_name = {im["file_name"]: im["id"] for im in images}
    if len(by_name) != len(images):
        raise ValueError("duplicate filename in train2017 annotations")
    blocked = set()
    for path in exclude:
        names = Path(path).read_text(encoding="utf-8-sig").splitlines()
        names = {name.strip() for name in names if name.strip()}
        if not names:
            raise ValueError(f"{path}: empty exclusion list")
        unknown = names - by_name.keys()
        if unknown:
            raise ValueError(f"{path}: unknown train2017 filename {min(unknown)!r}")
        blocked.update(by_name[name] for name in names)
    return blocked


def select_ids(order, images, exclude, count):
    """Take the first eligible images in the seeded order, refilling any held-out slots."""
    blocked = _excluded_ids(images, exclude) if exclude else set()
    eligible = [i for i in order if i not in blocked] if blocked else order
    if len(eligible) < count:
        raise ValueError(f"need {count} images after exclusions, only {len(eligible)} remain")
    return sorted(eligible[:count])


def split(coco, output, exclude=()):
    truth = json.loads((Path(coco) / "annotations" / "instances_train2017.json").read_bytes())
    pool = sorted(x["id"] for x in truth["images"])
    assert len(pool) == 118287 and len(set(pool)) == len(pool)
    for seed, n in ((0, 5000), (2316, 16384)):
        chosen = np.array(pool)[np.random.default_rng(seed).choice(len(pool), size=n, replace=False)]
        pool = sorted(set(pool) - set(chosen))
    pool = sorted(set(pool) - set(random.Random(118301).sample(pool, 20480)))
    # Preserve the published prefix, including its digest check, before applying extra holdouts.
    order = random.Random(2316208).sample(pool, len(pool))
    names = "".join(f"{i:012}.jpg\n" for i in sorted(order[:16384])).encode("ascii")
    if hashlib.sha256(names).hexdigest() != "944f144a5ea7540d55d38f13ecd4c60b42b61ba2a6f2784c69f8cd97ad25b634":
        raise ValueError("unexpected reference split for COCO train2017")
    ids = select_ids(order, truth["images"], exclude, 16384)
    classes = {c: j for j, c in enumerate(sorted(x["id"] for x in truth["categories"]))}
    assert len(classes) == 80
    data = {i: [] for i in ids}
    for ann in truth["annotations"]:
        if ann["image_id"] in data:
            data[ann["image_id"]].append([classes[ann["category_id"]], ann["bbox"], bool(ann["iscrowd"])])
    with (output / "truth.json").open("x", encoding="utf-8") as f:
        json.dump(data, f, separators=(",", ":"))
    print("selected", len(data), "images")


def host(x): return x if xp is np else xp.asnumpy(x)
def load(p): return np.memmap(p, "<f4", mode="r").reshape(-1, 8 + width)
def prep(d, center, gain): return xp.clip((d[:, 8:] - center) * gain, -4.0, 4.0)
def sig(x): return 1.0 / (1.0 + xp.exp(-xp.clip(x, -40.0, 40.0)))


def cross(a):
    n, w = a.shape
    b = a.reshape(-1, 4, w)
    opposite = b[:, [2, 3, 0, 1], :]
    adjacent = (b + opposite)[:, [1, 0, 1, 0], :] * 0.5
    return xp.concatenate((b, opposite, adjacent), axis=-1).reshape(n, 3 * w)


def adjoint(g):
    own, opp, adj = xp.split(g.reshape(len(g) // 4, 4, -1), 3, -1)
    return (own + opp[:, [2, 3, 0, 1], :] + (adj[:, [1, 0, 1, 0], :] + adj[:, [3, 2, 3, 2], :]) * 0.5).reshape(len(g), -1)


def network(params, x, train=False):
    W, b, U, c, P, f = params
    z = x @ W + b; s = sig(z); a = z * s
    linked = cross(a)
    t = linked @ U + c; r = sig(t); h = t * r
    d = h @ P + f
    return (d, (x, s, a, linked, r, h)) if train else d


def loss(p, data, center, gain, measure=False):
    out, (x, s, a, linked, r, h) = network(p, prep(data, center, gain), True)
    W, b, U, c, P, f = p
    prob, scale, off = data[:, 3:4], data[:, 19:20].clip(0.25, 2.0), data[:, 6:7] * 20.0
    shape, diff = 0.19 / scale, out[:, 0:1] - off
    opp = diff.reshape(-1, 4)[:, [2, 3, 0, 1]].reshape(-1, 1)
    huber = lambda u: u / xp.sqrt(u * u + shape * shape)
    loc = huber(diff) + 0.16 * huber(diff + opp) + 0.08 * huber(diff - opp)
    quality = sig(out[:, 1:2]) - xp.exp(-xp.abs(off) * scale)
    near = sig(out[:, 2:3]) - xp.clip(1.0 - xp.abs(off) * 0.5 * scale, 0.0, 1.0)
    shrink = sig(out[:, 3:4]) - (xp.abs(off) > 0.5 / scale).astype(xp.float32)
    rows = (0.5 + 0.85 * prob) * xp.sqrt(scale)
    grad = xp.concatenate([loc, 0.45 * quality, 0.35 * near, 0.18 * shrink], axis=1) * rows / len(data)
    u = (grad @ P.T) * (r + h * (1 - r))
    v = adjoint(u @ U.T) * (s + a * (1 - s))
    if measure:
        print("loc", float(xp.abs(diff).mean()), "obj", float(xp.abs(quality).mean()), "step", float(out[:, 2].mean()), flush=True)
    return [x.T @ v, v.sum(0), linked.T @ u, u.sum(0), h.T @ grad, grad.sum(0)]


def filter_boxes(d, max_area_frac=None, max_box_side=None, imgsz=640.0):
    """Filter whole 4-side box groups by normalized area fraction and/or max side length in canvas px."""
    if max_area_frac is None and max_box_side is None:
        return d
    if d.shape[0] % 4 != 0:
        raise ValueError(f"Expected row count divisible by 4, got {d.shape[0]}")
    side0 = d[::4]
    box_w, box_h = np.exp(side0[:, 12].astype("f8")), np.exp(side0[:, 13].astype("f8"))
    keep = np.ones(len(side0), dtype=bool)
    if max_area_frac is not None:
        if not (0.0 < max_area_frac <= 1.0):
            raise ValueError(f"--max-area-frac must be in (0, 1], got {max_area_frac}")
        if imgsz <= 0.0:
            raise ValueError(f"--imgsz must be > 0, got {imgsz}")
        keep &= (box_w * box_h) / float(imgsz * imgsz) <= max_area_frac
    if max_box_side is not None:
        if max_box_side <= 0.0:
            raise ValueError(f"--max-box-side must be > 0, got {max_box_side}")
        keep &= np.maximum(box_w, box_h) <= max_box_side
    if not keep.any():
        raise ValueError("All edge training boxes were filtered out by box-size guards")
    if (kept := int(keep.sum())) < len(side0):
        print(f"Box-size guard kept {kept:,}/{len(side0):,} boxes ({100.0 * kept / len(side0):.1f}%)", flush=True)
    return np.ascontiguousarray(d.reshape(-1, 4, d.shape[1])[keep].reshape(-1, d.shape[1]))


def fit(source, outname, steps, seed, batch, H, D, lr, *, stop_step=3600, max_area_frac=None, max_box_side=None, imgsz=640.0):
    if steps < 1:
        raise ValueError(f"--steps must be >= 1, got {steps}")
    if stop_step < 1:
        raise ValueError(f"--stop-step must be >= 1, got {stop_step}")
    if batch < 4 or batch % 4 != 0:
        raise ValueError(f"--batch must be a multiple of 4 >= 4, got {batch}")
    start = time.monotonic()
    d = load(source)
    assert d.shape[0] % 4 == 0 and (d[:, 5] >= 0.45).all() and np.all(d[:, 4].reshape(-1, 4) == np.arange(4)[None, :])
    d = filter_boxes(d, max_area_frac=max_area_frac, max_box_side=max_box_side, imgsz=imgsz)
    sample = d[::5, 8:].astype("d")
    center, gain = xp.asarray(sample.mean(0).astype("f")), xp.asarray((1 / np.maximum(0.025, sample.std(0))).astype("f"))
    del sample
    data = xp.empty((len(d), d.shape[1]), dtype="f2")
    for i in range(0, len(d), 65536):
        window = d[i : i + 65536]
        data[i : i + len(window)] = xp.asarray(window).clip(-60000, 60000).astype("f2")
    rng = np.random.default_rng(seed)
    rand = lambda i, o, r: xp.asarray((rng.standard_normal((i, o)) * r / (i**0.5)).astype("f"))
    zeros = lambda n: xp.zeros(n, "f")
    p = [rand(width, H, 1.1), zeros(H), rand(3 * H, D, 1.2), zeros(D), rand(D, 4, 0.1), zeros(4)]
    m, v, b1, b2 = [xp.zeros_like(a) for a in p], [xp.zeros_like(a) for a in p], 0.9, 0.992
    print("TRAIN", d.shape, seed, steps, H, D, batch, lr, sum(a.size for a in p), flush=True)

    for t in range(1, min(stop_step, steps) + 1):
        ind = (xp.asarray(rng.integers(len(data) // 4, size=(batch // 4, 1), dtype="i")) * 4 + xp.arange(4)[None, :]).ravel()
        verbose = t % 500 == 0 or t in (1, 100, steps)
        grad = loss(p, data[ind].astype("f"), center, gain, verbose)
        rate = lr * min(1.0, t / 100) * (0.10 + 0.90 * min(1.0, (steps - t) / (0.5 * steps)))
        alpha = rate * (1.0 - b2**t) ** 0.5 / (1.0 - b1**t)
        for i, (a, g) in enumerate(zip(p, grad)):
            m[i] *= b1; m[i] += (1 - b1) * g
            v[i] *= b2; v[i] += (1 - b2) * g * g
            a *= 1.0 - rate * 0.08; a -= alpha * m[i] / (xp.sqrt(v[i]) + 1e-7)
        if verbose:
            print("iter", t, "time", time.monotonic() - start, flush=True)
    np.savez(outname, *map(host, p), center=host(center), gain=host(gain))


def quantize_model(model):
    """Load an edge.npz checkpoint and symmetrically int8-quantize SIDE and BOX weights."""
    state = np.load(model)
    W, b, U, c, P, f = [state[f"arr_{i}"].astype("<f4") for i in range(6)]
    center, gain = state["center"].astype("<f4"), state["gain"].astype("<f4")
    if center.shape != (136,) or gain.shape != (136,):
        raise ValueError(f"Expected center/gain shape (136,), got {center.shape} and {gain.shape}")
    if (W.shape, b.shape, U.shape, c.shape, P.shape) != ((136, 48), (48,), (144, 24), (24,), (24, 4)):
        raise ValueError(f"Unexpected edge network shapes: {(W.shape, b.shape, U.shape, c.shape, P.shape)}")
    if f.ndim != 1 or len(f) < 1:
        raise ValueError(f"Expected 1-D offset vector, got shape {f.shape}")
    for name, arr in (("center", center), ("gain", gain), ("W", W), ("b", b), ("U", U), ("c", c), ("P", P), ("f", f)):
        if not np.isfinite(arr).all():
            raise ValueError(f"Non-finite values in `{name}`")
    if not np.all(gain != 0):
        raise ValueError("`gain` entries must all be non-zero")

    def quantize(name, weight):
        s = np.max(np.abs(weight), axis=0) / np.float32(127)
        if s.dtype != np.float32 or not np.isfinite(s).all() or not np.all(s > 0):
            raise ValueError(f"Quantization scale for `{name}` must be finite float32 > 0")
        return np.rint(weight / s).clip(-127, 127).astype(np.int8), s

    side, side_scale = quantize("side", W)
    box, box_scale = quantize("box", U)
    return {"center": center, "gain": gain, "side": side, "side_scale": side_scale, "side_bias": b,
            "box": box, "box_scale": box_scale, "box_bias": c, "out": P[:, 0].astype("<f4"), "offset": f[:1].astype("<f4")}


def _write_table(output, buf, q, size_label):
    out_path = Path(output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(buf)
    print("parameters", sum(a.size for a in q.values()), "stored bytes", sum(a.nbytes for a in q.values()),
          size_label, len(buf), "digest", hashlib.sha256(buf).hexdigest(), flush=True)


def emit(model, output):
    q = quantize_model(model)
    lines = ["//! Fitted RGB box-edge coefficients. Regenerate via the training script.", ""]
    for key, x in q.items():
        name = key.upper()
        assert np.isfinite(x).all()
        if x.ndim == 2:
            assert x.dtype == np.int8
            lines.extend(["#[rustfmt::skip]", f"pub(super) static {name}: [[i8; {x.shape[1]}]; {len(x)}] = ["])
            lines.extend("    [" + ", ".join(map(str, row)) + "]," for row in x)
        else:
            assert x.ndim == 1 and x.dtype == np.float32
            lines.extend(["#[rustfmt::skip]", f"pub(super) const {name}: [f32; {len(x)}] = ["])
            lines.extend("    " + ", ".join(map(str, x[i : i + 6])) + "," for i in range(0, len(x), 6))
        lines.extend(["];", ""])
    _write_table(output, "\n".join(lines).encode(), q, "source bytes")


def emit_json(model, output):
    """Export an edge.npz checkpoint to the runtime Box-Edges v1 JSON schema (`LoadedEdgeTable`)."""
    q = quantize_model(model)
    doc = {"version": 1, **{k: (float(v[0]) if k == "offset" else v.tolist()) for k, v in q.items()}}
    _write_table(output, (json.dumps(doc, separators=(",", ":")) + "\n").encode("utf-8"), q, "json bytes")
    return doc


_FIT_ARGS = (
    ("--cpu", {"action": "store_true"}),
    ("--max-area-frac", {"type": float, "default": None, "help": "drop training boxes whose canvas area exceeds this fraction of imgsz^2 in (0, 1]"}),
    ("--max-box-side", {"type": float, "default": None, "help": "drop training boxes whose max(width, height) in canvas pixels exceeds this limit"}),
    ("--imgsz", {"type": float, "default": 640.0, "help": "canvas side in pixels for --max-area-frac (default: 640)"}),
    ("--steps", {"type": int, "default": 5500, "help": "LR schedule horizon in steps (default: 5500)"}),
    ("--stop-step", {"type": int, "default": 3600, "help": "stop training after this many steps (default: 3600)"}),
    ("--batch", {"type": int, "default": 1536, "help": "mini-batch row count, multiple of 4 (default: 1536)"}),
    ("--seed", {"type": int, "default": 2316, "help": "RNG seed (default: 2316)"}),
)
_EXPORT_ARGS = (
    ("--json", {"action": "store_true", "help": "emit runtime Box-Edges v1 JSON (`LoadedEdgeTable::from_json_file`) instead of `weights.rs`"}),
    (("-o", "--output"), {"type": Path, "default": None, "help": "destination file path (default: `<directory>/weights.rs`, or `<directory>/edges.json` with `--json`; `.json` suffix also selects JSON)"}),
)


def main():
    global xp
    p = argparse.ArgumentParser(description=__doc__)
    cmd = p.add_subparsers(dest="action", required=True)
    s, f, e = cmd.add_parser("split"), cmd.add_parser("fit"), cmd.add_parser("export")
    s.add_argument("coco", type=Path)
    s.add_argument(
        "--exclude", type=Path, action="append", default=[],
        help="hold out extra train2017 filenames, one per line (repeat for multiple lists)",
    )
    add_args(f, _FIT_ARGS)
    for c in (f, e):
        add_args(c, _EXPORT_ARGS)
    for c in (s, f, e):
        c.add_argument("directory", type=Path)
    a = p.parse_args()
    root = a.directory
    root.mkdir(parents=True, exist_ok=True)
    if a.action == "split":
        split(a.coco, root, a.exclude)
        return
    if a.action == "fit":
        if not a.cpu:
            import cupy as xp
        fit(root / "edges.f32", root / "edge.npz", a.steps, a.seed, a.batch, 48, 24, 0.0025,
            stop_step=a.stop_step, max_area_frac=a.max_area_frac, max_box_side=a.max_box_side, imgsz=a.imgsz)
    use_json = a.json or (a.output is not None and a.output.suffix.lower() == ".json")
    dest = a.output if a.output is not None else root / ("edges.json" if use_json else "weights.rs")
    (emit_json if use_json else emit)(root / "edge.npz", dest)


if __name__ == "__main__":
    main()
