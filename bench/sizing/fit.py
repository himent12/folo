"""Refit the two single-pass selectors on COCO train2017. See docs/notes/auto-size.md."""

import argparse, hashlib, io, random, shutil, subprocess, sys
from contextlib import redirect_stdout
from pathlib import Path

_BENCH = str(Path(__file__).resolve().parents[1])
if _BENCH not in sys.path:
    sys.path.insert(0, _BENCH)

import numpy as np, orjson
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from _common import sha256_file  # noqa: E402

SIZES = {"n": (448, 544, 640, 800, 960), "s": (320, 384, 448, 512, 640)}
SPLITS = {
    "fit": "07594076b3edd63edb0a3f8313700074be7656cd0e42f4fb690f920e522e93d3",
    "dev": "1e4d3b33a3f9d464bf9cebf785a3d3285987026ff9e970de5298e0a730e9d05d",
    "check": "87fe19c0cc59a2366fa1a93459ed3960bb0b3e1fd2facfe93ab3efcd9d022828",
}
MODELS = {
    "n": "73b7c21f36fa60ce7c5c2ca5b4f499dcd2e4d398db707c22a8a957bb7ba0d385",
    "s": "d54060c466e0f9c6ed534ec66b25c3f80d08e35bfb96f2a32c965043292214c4",
}


def split(ids):
    """Reserve development and check images outside earlier readout subsets."""
    pool = ids
    for seed, size in ((0, 5000), (2316, 16384)):
        pool = sorted(set(pool).difference(np.random.default_rng(seed).choice(pool, size, replace=False)))
    for seed, size in ((118301, 20480), (2316208, 49152)):
        pool = sorted(set(pool).difference(random.Random(seed).sample(pool, size)))
    reserved = random.Random(1197124).sample(pool, 6144)
    rest = sorted(set(ids).difference(reserved))
    return {"fit": sorted(random.Random(1197125).sample(rest, 65536)), "dev": sorted(reserved[:3072]), "check": sorted(reserved[3072:])}


def checked_names(folder):
    raw = (folder / "names.txt").read_bytes()
    if hashlib.sha256(raw).hexdigest() != SPLITS[folder.name]:
        raise ValueError(f"{folder} has the wrong image list")
    return raw.decode().splitlines()


def prepare(data, work):
    """Use only train2017. The development labels are named for the CLI's val split."""
    gt = orjson.loads((data / "annotations/instances_train2017.json").read_bytes())
    images, cats = {i["id"]: i for i in gt["images"]}, sorted(i["id"] for i in gt["categories"])
    labels = {c: j for j, c in enumerate(cats)}
    work.mkdir(parents=True)
    (work / "categories.txt").write_text(" ".join(map(str, cats)))
    for part, ids in split(sorted(images)).items():
        folder = work / part; folder.mkdir()
        (folder / "names.txt").write_bytes("".join(f"{i:012}.jpg\n" for i in ids).encode())
        names, keys = checked_names(folder), {i: j for j, i in enumerate(ids)}
        annotations = [a for a in gt["annotations"] if a["image_id"] in keys]
        if part == "fit":
            objects = [(keys[i], labels[a["category_id"]], r * (w * h)**0.5, r * min(w, h), r * np.sqrt(a["area"]))
                       for a in annotations for i, (w, h) in ((a["image_id"], a["bbox"][2:]),)
                       if not a["iscrowd"] and min(w, h) > 0 for r in (640 / max(images[i]["width"], images[i]["height"]),)]
            np.save(folder / "objects.npy", np.array(objects, dtype=np.float32))
        elif part == "dev":
            for sub in ("val2017", "annotations", "outputs"): (folder / sub).mkdir()
            for name in names: shutil.copyfile(data / "train2017" / name, folder / "val2017" / name)
            (folder / "annotations/instances_val2017.json").write_bytes(
                orjson.dumps(dict(images=[images[i] for i in ids], annotations=annotations, categories=gt["categories"])))


def small_predictions(cli, model, work):
    """Collect the same square, batch-four CPU predictions used to fit Small."""
    if sha256_file(model) != MODELS["s"]:
        raise ValueError("expected the published Small checkpoint")
    dev = work / "dev"; checked_names(dev)
    for side in SIZES["s"]:
        subprocess.run([cli, "val", "--model", model, "--data", dev, "--imgsz", str(side), "--batch", "4", "--workers", "2",
                        "--max-det", "300", "--conf", "0.001", "--device", "cpu", "--json", "--coco", "--save-json",
                        dev / "outputs" / f"folo-s-{side}-edges-f32.json", "--score", "dfl-rank", "--fusion", "sebf", "--iou", "0.78", "--refine-edges"], check=True)


def signals(folder):
    x = np.fromfile(folder / "measurements.f32", dtype="<f").reshape(len(checked_names(folder)), 124)
    if not np.isfinite(x).all():
        raise ValueError("nonfinite descriptor")
    return x


def targets(folder, n):
    objects = np.load(folder / "objects.npy")
    ids, classes = objects[:, :2].astype("i").T
    frequency, cuts = np.bincount(classes, minlength=80).astype("f"), np.array([12, 20, 32, 48, 72, 112, 176, 272], dtype="f")

    def histogram(side, values):
        h = np.zeros((n, 9), np.float32)
        np.add.at(h, (ids, np.searchsorted(cuts, side)), values)
        return h.clip(0, 6)

    size = np.sqrt(objects[:, 2] * (objects[:, 2] + objects[:, 3]) * 0.5)
    count, gain = histogram(size, 1), np.clip((frequency.mean() / np.maximum(1, frequency))**0.6, 0.125, 3)
    return np.concatenate([count, histogram(size, gain[classes]), np.minimum(count, 1.0), histogram(objects[:, 4], 1)], axis=1)


def forward(x, params):
    w, b, u, v = params
    z = x @ w + b; a = (1.0 + np.exp(-z.clip(-40, 40)))**-1; h = z * a
    return np.exp((h @ u + v).clip(-10, 3)), h, a


def train(folder):
    """Weighted Poisson regression. Keep the best of 18 holdout evaluations."""
    rng, raw, batch = np.random.default_rng(726904), signals(folder), 512
    y = targets(folder, len(raw))
    mu, inv = raw[:-4096].mean(0, dtype=np.float64).astype("f"), 1.0 / np.maximum(raw[:-4096].std(0, dtype=np.float64).astype("f"), 0.0002)
    data = ((raw - mu) * inv).clip(-4, 4)
    x, holdout, y, valid = data[:-4096], data[-4096:], y[:-4096], y[-4096:]
    rand = lambda i, j: rng.normal(0, np.sqrt(1.0 / i), (i, j)).astype("f")
    base = y.mean(0, dtype=np.float64).astype("f")
    params = [rand(124, 48), np.zeros(48, "f"), rand(48, 36) * 0.2, np.log(base + 0.0005)]
    mult, moments, best = np.minimum(2.0, np.sqrt(base.mean() / (base + 0.01))), [(np.zeros_like(v), np.zeros_like(v)) for v in params], None
    for k in range(1, 3601):
        i = rng.integers(0, len(x), size=batch); xb = x[i]
        pred, h, a = forward(xb, params)
        dy = mult * (pred - y[i]) / batch
        dz, lr = (dy @ params[2].T) * (a + h * (1.0 - a)), 0.0001 + 0.0016 * (1 + np.cos(np.pi * k / 3600))
        for (m, n), p, g in zip(moments, params, (xb.T @ dz, dz.sum(0), h.T @ dy, dy.sum(0))):
            m *= 0.9; m += 0.1 * g; n *= 0.999; n += 0.001 * g * g
            p -= lr * (m / (1 - 0.9**k)) / (np.sqrt(n / (1 - 0.999**k)) + 1e-7)
            if p.ndim == 2: p *= 1.0 - 0.05 * lr
        if k % 200 == 0:
            v, _, _ = forward(holdout, params)
            skill = np.mean((base - v + valid * (np.log(v) - np.log(base))) * mult)
            if best is None or skill > best[0]: best = (skill, k, [p.copy() for p in params])
    print("selected step", best[1])
    return [mu, inv, *best[2]]


def class_matches(gt, ids, cat, rows):
    """Per-image, per-class flags, including crowd exclusions at all ten thresholds."""
    with redirect_stdout(io.StringIO()):
        e = COCOeval(gt, gt.loadRes(rows), "bbox")
        e.params.catIds, e.params.areaRng, e.params.areaRngLbl, e.params.maxDets = [cat], e.params.areaRng[:1], ["all"], [100]
        e.evaluate()
    assert list(e.params.imgIds) == ids
    truth, ix, scores, tp, ignore = np.zeros(len(ids), dtype="i"), [], [], [], []
    for j, result in enumerate(e.evalImgs):
        if result is None: continue
        values = result["dtScores"]; scores.extend(values); ix.extend([j] * len(values))
        tp.append(result["dtMatches"]); ignore.append(result["dtIgnore"])
        truth[j] = len(result["gtIgnore"]) - int(result["gtIgnore"].sum())
    valid = ~np.concatenate(ignore, 1).astype(bool)
    correct, bits = (np.concatenate(tp, 1) != 0) & valid, 1 << np.arange(10, dtype=np.int32)
    return truth, (np.array(ix, "i"), np.array(scores), (bits @ correct) + 1024 * (bits @ valid))


def marginal(folder, name):
    """First-order change in class precision-recall area around the pooled ranking."""
    gt = COCO(str(folder / "annotations/instances_val2017.json"))
    ids, cats, sizes = sorted(gt.getImgIds()), sorted(gt.getCatIds()), SIZES[name]
    assert ids == [int(i.split(".")[0]) for i in checked_names(folder)]
    truth, parts = np.zeros((len(cats), len(ids)), dtype="i"), [[] for _ in cats]
    for si, side in enumerate(sizes):
        by_class = {c: [] for c in cats}
        for row in orjson.loads((folder / "outputs" / f"folo-{name}-{side}-edges-f32.json").read_bytes()):
            by_class[row["category_id"]].append(row)
        for c, cat in enumerate(cats):
            counts, matched = class_matches(gt, ids, cat, by_class.pop(cat))
            if si: np.testing.assert_array_equal(truth[c], counts)
            truth[c] = counts; parts[c].append(matched)
        print("matched", name, side, flush=True)

    suffix, gains, n = lambda v: np.cumsum(v[::-1])[::-1], [], len(sizes)
    for records in parts:
        ix, score, mask = map(np.concatenate, zip(*records))
        size = np.repeat(np.arange(n), [len(p[0]) for p in records])
        order = np.lexsort((ix, -score))
        ix, mask, size, delta = ix[order], mask[order], size[order], np.zeros(len(score))
        for t in range(10):
            valid, tp = (mask >> (10 + t)) & 1, (mask >> t) & 1
            den = np.cumsum(valid).clip(min=1); p = np.cumsum(tp) / den
            delta += tp * (p + suffix(tp / den)) - valid * suffix(p * tp / den)
        gains.append(np.bincount(ix * n + size, delta, minlength=len(ids) * n).reshape(-1, n))
    return truth, np.stack(gains)


def readout(name, features, truth, gains):
    """Ridge regression on the per-image benefit, then price pixels on development data."""
    sizes, reg = np.array(SIZES[name]), 2.0 if name == "n" else 0.1
    u = np.einsum("k,kij->ij", 1.0 / (truth.sum(1, dtype="i") + 250), gains)
    u -= u.mean(1, keepdims=True)
    center, inv = features.mean(0), 1.0 / features.std(0).clip(0.005)
    x = (features - center) * inv; a = x.T @ x
    w = np.linalg.solve(a + len(x) * reg * np.eye(len(a)), x.T @ u) * inv[:, None]
    bias = u.mean(0) - center @ w; z = features @ w + bias
    lo, area = -100.0 * np.max(np.abs(z)), sizes**2 / 640.0**2; hi = -lo
    for _ in range(28):
        level = (lo + hi) * 0.5
        if np.sqrt(np.mean(sizes[(z - level * area).argmax(1)]**2)) > sizes[2]: lo = level
        else: hi = level
    return w, bias - level * area


def write(out, name, array):
    values = np.asarray(array, dtype=np.float32).ravel()
    assert np.isfinite(values).all()
    out.write(f"#[rustfmt::skip]\npub(super) {'static' if name == 'W' else 'const'} {name}: [f32; {values.size}] = [\n")
    for start in range(0, len(values), 12):
        out.write("    " + ", ".join(str(x) for x in values[start:start + 12]) + ",\n")
    out.write("];\n")


def fit(root):
    dev = root / "dev"
    mu, inv, *params = train(root / "fit")
    counts, h, _ = forward(((signals(dev) - mu) * inv).clip(-4, 4), params)
    counts, arrays = counts.astype(np.float64), dict(zip(("MU", "INV", "W", "B", "U", "V"), [mu, inv, *params]))
    for name in ("s", "n"):
        w, b = readout(name, counts[:, :9] if name == "s" else np.concatenate([counts, h], axis=1), *marginal(dev, name))
        arrays[name.upper() + "A"], arrays[name.upper() + "B"] = w, b
    path = root / "weights.rs"
    with path.open("w", encoding="utf8", newline="\n") as out:
        out.write("//! Fitted image-size selector. See the single-pass sizing note for the training recipe.\n\n")
        for key, values in arrays.items(): write(out, key, values)
    print(path, sha256_file(path))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    jobs = parser.add_subparsers(required=True)
    prep, small, refit = jobs.add_parser("prepare"), jobs.add_parser("small"), jobs.add_parser("fit")
    prep.add_argument("data", type=Path); prep.set_defaults(run=lambda a: prepare(a.data, a.work))
    small.add_argument("cli", type=Path); small.add_argument("model", type=Path); small.set_defaults(run=lambda a: small_predictions(a.cli, a.model, a.work))
    refit.set_defaults(run=lambda a: fit(a.work))
    for stage in (prep, small, refit): stage.add_argument("work", type=Path)
    args = parser.parse_args(); args.run(args)
