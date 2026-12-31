"""Parity check of `folo export --format onnx` against FOLO's forward pass (docs/CLI.md, export).

Usage: python bench/parity/onnx_check.py MANIFEST.json [--bench N]
Validates each ONNX model (`onnx.checker.check_model`), compares outputs under `|a-b| <= tol * max(|a|, |b|, 1)`
(or row-wise matching with optional `"pool"` for `"match": "rows"`: box numbers, then score and class), and prints `{"ok": bool, "versions": ..., "cases": [...]}`.
"""

import argparse, json, os, statistics, sys, time
import numpy as np


def load(base, spec):
    return np.fromfile(os.path.join(base, spec["file"]), dtype="<f4").reshape(spec["shape"])


def rel_err(a, b):
    return np.abs(a - b) / np.maximum(np.maximum(np.abs(a), np.abs(b)), 1.0)


def box_err(pool, row):
    """Largest relative error of the box numbers of `row` against each row of `pool`.

    The centre of a rotated box `cx, cy, w, h, angle` comes from turning the distances to its sides, so its rounding
    error grows with the size of the box, also where the centre is near zero."""
    err = rel_err(pool, row)
    if len(row) == 5:
        size = np.maximum(np.maximum(pool[:, 2:4].max(axis=1), row[2:4].max()), 1.0)
        err[:, :2] = np.minimum(err[:, :2], np.abs(pool[:, :2] - row[:2]) / size[:, None])
    return err.max(axis=1)


def compare(got, want, tol, mean_tol):
    got, want = got.astype(np.float64), want.astype(np.float64)
    if got.shape != want.shape:
        return {"ok": False, "why": f"shape {list(got.shape)} != {list(want.shape)}"}
    if not np.all(np.isfinite(got)):
        return {"ok": False, "why": "non-finite ONNX output"}
    err = rel_err(got, want)
    i = int(np.argmax(err))
    worst, mean = float(err.flat[i]), float(np.mean(err))
    return {"ok": bool(worst <= tol and (mean_tol is None or mean <= mean_tol)),
            "max_rel_err": worst, "mean_rel_err": mean, "at": i, "onnx": float(got.flat[i]), "folo": float(want.flat[i])}


def match_rows(rows, pool, tol, score_tol=None):
    s_tol = tol if score_tol is None else score_tol
    used, pairs, missing, worst = np.zeros(len(pool), dtype=bool), [], [], 0.0
    for i, row in enumerate(rows):
        cand = np.flatnonzero((~used) & (pool[:, -1] == row[-1]) & (rel_err(pool[:, -2], row[-2]) <= s_tol))
        if good := [(e, j) for e, j in zip(box_err(pool[cand, :-2], row[:-2]).tolist(), cand) if e <= tol]:
            e, j = min(good)
            used[j] = True; pairs.append((i, j)); worst = max(worst, e)
        else:
            missing.append(i)
    return pairs, missing, worst


def compare_rows(got, want, tol, pool=None, score_tol=None):
    s_tol = tol if score_tol is None else score_tol
    got, want = got.astype(np.float64), want.astype(np.float64)
    pool = want if pool is None else pool.astype(np.float64)
    if got.shape != want.shape or got.ndim != 3 or got.shape[2] not in (6, 7) or pool.shape[::2] != want.shape[::2]:
        return {"ok": False, "why": f"shape {list(got.shape)} != {list(want.shape)} (or not [B, K, 6 or 7])"}
    if not np.all(np.isfinite(got)):
        return {"ok": False, "why": "non-finite ONNX output"}
    worst_score = float(np.max(rel_err(got[..., -2], want[..., -2]), initial=0.0))
    worst_box, problems, boundary = 0.0, [], 0
    for b in range(want.shape[0]):
        g, w, p = got[b], want[b], pool[b]
        _, foreign, e1 = match_rows(g, p, tol, s_tol)
        problems += [["onnx row not in the FOLO pool", b, int(i), g[i].tolist()] for i in foreign]
        _, missing, e2 = match_rows(w, g, tol, s_tol)
        last = w[-1, -2] if len(w) else 0.0
        for i in missing:
            if rel_err(w[i, -2], last) <= s_tol and len(p) > len(w):
                boundary += 1
            else:
                problems.append(["folo row missing from the onnx output", b, int(i), w[i].tolist()])
        worst_box = max(worst_box, e1, e2)
    return {"ok": bool(worst_score <= s_tol and not problems), "max_rel_err_score": worst_score,
            "max_rel_err_box": worst_box, "boundary_rows": boundary, "problems": problems[:5]}


def check_case(base, case, bench):
    import onnx, onnxruntime as ort

    path = os.path.join(base, case["model"])
    onnx.checker.check_model(onnx.load(path), full_check=True)
    so = ort.SessionOptions(); so.log_severity_level = 3
    sess = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
    in_name, out_names = sess.get_inputs()[0].name, [o.name for o in sess.get_outputs()]
    dtype = np.float16 if case["dtype"] == "float16" else np.float32
    result, ok = {"name": case["name"], "outputs": out_names, "runs": []}, True
    for inp, expected in zip(case["inputs"], case["expected"]):
        x = load(base, inp).astype(dtype)
        outs = dict(zip(out_names, sess.run(None, {in_name: x})))
        if set(outs) != set(expected):
            result["runs"].append({"ok": False, "why": f"outputs {sorted(outs)} != {sorted(expected)}"}); ok = False; continue
        run = {"shape": list(x.shape)}
        for name, spec in expected.items():
            c = (compare_rows(outs[name], load(base, spec), case["tolerance"], load(base, spec["pool"]) if "pool" in spec else None, case.get("score_tolerance"))
                 if spec.get("match") == "rows" else compare(outs[name], load(base, spec), case["tolerance"], case.get("mean_tolerance")))
            run[name] = c; ok = ok and c["ok"]
        result["runs"].append(run)
    if bench:
        x = load(base, case["inputs"][0]).astype(dtype)
        for _ in range(5):
            sess.run(None, {in_name: x})
        times = []
        for _ in range(bench):
            t = time.perf_counter(); sess.run(None, {in_name: x}); times.append((time.perf_counter() - t) * 1e3)
        result["latency_ms"] = {"median": statistics.median(times), "min": min(times), "runs": bench}
    result["ok"] = ok
    return result


def main():
    import onnx, onnxruntime as ort

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("manifest")
    ap.add_argument("--bench", type=int, default=0, help="time N onnxruntime CPU runs per case")
    args = ap.parse_args()
    base = os.path.dirname(os.path.abspath(args.manifest))
    with open(args.manifest, encoding="utf-8") as f:
        manifest = json.load(f)
    cases = []
    for case in manifest["cases"]:
        try:
            cases.append(check_case(base, case, args.bench))
        except Exception as e:
            cases.append({"name": case["name"], "ok": False, "why": f"{type(e).__name__}: {e}"})
    ok = all(c["ok"] for c in cases)
    print(json.dumps({"ok": ok, "versions": {"onnx": onnx.__version__, "onnxruntime": ort.__version__, "numpy": np.__version__}, "cases": cases}))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
