"""Score post-processing configurations on a candidate dump."""

import os, pickle, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path[:0] = [str(p) for p in (Path(__file__).resolve().parent, Path(__file__).resolve().parents[1]) if str(p) not in sys.path]
from _common import STAT_NAMES, chunks, cli, fmt_ap_line, load_json_arg, write_json  # noqa: E402
import coco  # noqa: E402
from dump import Dump  # noqa: E402
from post import postprocess  # noqa: E402

_dump, _truths = None, {}


def _init(path):
    global _dump
    _dump = Dump(path)


def _work(args):
    cfgs, lo, hi = args
    return [[postprocess(_dump.image(i), cfg) for i in range(lo, hi)] for cfg in cfgs]


def run(dump_path, gt, cfgs, workers=8, chunk=125):
    d = Dump(dump_path)
    files, per_cfg = [m["file"] for m in d.images], [[] for _ in cfgs]
    with ProcessPoolExecutor(workers, initializer=_init, initargs=(dump_path,)) as ex:
        for part in ex.map(_work, [(cfgs, lo, hi) for lo, hi in chunks(len(d), chunk)]):
            for k, r in enumerate(part):
                per_cfg[k].extend(r)
    return files, per_cfg


def _eval(args):
    gt, dets, want = args
    ev = coco.evaluate(_truths.setdefault(gt, coco.Truth(gt)), dets)
    return [float(x) for x in ev.stats], (coco.match_records(ev) if want else None)


def main():
    a = cli((("--dump", {"required": True}), ("--gt", {"required": True}), ("--configs", {"required": True}), "--out",
             ("--workers", {"type": int, "default": 8}), ("--eval-workers", {"type": int, "default": 6}), "--records", "--save-json"))
    cfgs, t0, truth = load_json_arg(a.configs), time.time(), coco.Truth(a.gt)
    files, per_cfg = run(a.dump, truth, cfgs, a.workers)
    t_post = time.time() - t0
    all_dets = [coco.detections_array(truth, files, res) for res in per_cfg]
    del per_cfg
    if a.save_json:
        write_json(a.save_json, [{"image_id": int(r[0]), "category_id": int(r[6]), "bbox": [r[1], r[2], r[3], r[4]], "score": r[5]} for r in all_dets[0]])
    jobs = [(a.gt, d, bool(a.records)) for d in all_dets]
    with ProcessPoolExecutor(max(1, min(a.eval_workers, len(jobs)))) as ex:
        evals = list(ex.map(_eval, jobs))
    rows = []
    for cfg, dets, (st, recs) in zip(cfgs, all_dets, evals):
        stats = dict(zip(STAT_NAMES, st))
        row = {"name": cfg.get("name", ""), "cfg": cfg, "stats": stats, "detections": int(len(dets))}
        rows.append(row)
        print(fmt_ap_line(row["name"], stats, width=40, suffix=f" AR100 {stats['AR100']:.4f}"), flush=True)
        if a.records:
            os.makedirs(a.records, exist_ok=True)
            with open(os.path.join(a.records, f"{row['name']}.pkl"), "wb") as f:
                pickle.dump(recs, f)
    print(f"post-process {t_post:.0f} s, total {time.time() - t0:.0f} s", flush=True)
    if a.out:
        write_json(a.out, {"dump": a.dump, "gt": a.gt, "rows": rows}, indent=1)


if __name__ == "__main__":
    main()
