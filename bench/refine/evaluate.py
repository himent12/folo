"""Score a trained refiner (or B* alone) on a feature dump: COCO AP, bootstrap records, edge diagnostics."""

import os, pickle, sys
from pathlib import Path
import numpy as np, torch

sys.path[:0] = [str(p) for p in (Path(__file__).resolve().parent, Path(__file__).resolve().parents[1], Path(__file__).resolve().parents[1] / "fusion") if str(p) not in sys.path]
from _common import STAT_NAMES, cli, fmt_ap_line, write_json  # noqa: E402
import coco  # noqa: E402
from data import FeatureDump, coco_sizes, loader, to_device  # noqa: E402
from dump import unmap  # noqa: E402
from refiner import box_iou  # noqa: E402
from stem import Stem  # noqa: E402
from train import WEIGHTS, fine_inputs, load_model  # noqa: E402


@torch.no_grad()
def refine_all(dump, model, dev, batch=16, workers=6):
    n = len(dump.t["cls"])
    out, scale, mean, std = (np.zeros((n, 4), dtype=np.float32) for _ in range(4))
    qual = np.full(n, np.nan, dtype=np.float32)
    model.eval(); stem = Stem(WEIGHTS).to(dev)
    for _, pyr, rows, inp in loader(dump, list(range(dump.n)), batch, None, workers):
        b = to_device(rows, dev)
        if b["box"].shape[0] == 0:
            continue
        pyr = [torch.as_tensor(p).to(dev) for p in pyr]
        logits, s, q = model(model.project(pyr) if model.features else None, b, fine_inputs(model, stem, inp, dev))
        r, p = np.asarray(rows["row"]), logits.float().softmax(-1)
        m1 = (p * model.bins).sum(-1)
        out[r], scale[r], mean[r] = model.refine(b["box"], logits, s).cpu().numpy(), s.cpu().numpy(), m1.cpu().numpy()
        std[r] = ((p * model.bins ** 2).sum(-1) - m1 ** 2).clamp(min=0).sqrt().cpu().numpy()
        if q is not None:
            qual[r] = torch.sigmoid(q).cpu().numpy()
    return out, scale, qual, mean, std


def detections(dump, boxes, scores=None, renms=None):
    t, res, sc_all = dump.t, [], dump.t["score"] if scores is None else scores
    for i in range(dump.n):
        s0, n = t["img_start"][i], t["img_count"][i]
        b, sc, cl = boxes[s0:s0 + n], sc_all[s0:s0 + n].astype(np.float32), t["cls"][s0:s0 + n].astype(np.int64)
        if renms is not None and n:
            import post
            k = post.batched_nms(b, sc, cl, renms, 1000)
            b, sc, cl = b[k], sc[k], cl[k]
        res.append((unmap(b, t["ratio"][i], t["pad"][i], t["orig"][i]), sc, cl))
    return res


def score_variants(dump, gt_path, variants, width=0):
    truth, files = coco.Truth(gt_path), [m["file"] for m in dump.images]
    for name, boxes in variants.items():
        print(fmt_ap_line(name, coco.eval_results(truth, files, detections(dump, boxes.astype(np.float32))).stats, width=width), flush=True)


def diagnostics(dump, before, after, scale):
    t, m = dump.t, dump.t["gt_iou"] >= 0.5
    gt, b0, b1, s = t["gt"][m], before[m], after[m], scale[m]
    e0, e1, size, lvl = np.abs(b0 - gt), np.abs(b1 - gt), coco_sizes(t, m), t["level"][m]
    iou0, iou1 = (box_iou(torch.from_numpy(x), torch.from_numpy(gt)).numpy() for x in (b0, b1))

    def row(sel):
        if sel.sum() == 0:
            return None
        a, c = e0[sel].mean(), e1[sel].mean()
        return {"boxes": int(sel.sum()), "err_px": [float(a), float(c)], "err_s": [float((e0[sel] / s[sel]).mean()), float((e1[sel] / s[sel]).mean())],
                "closed": float(1 - c / a), "iou": [float(iou0[sel].mean()), float(iou1[sel].mean())], "improved": float((iou1[sel] > iou0[sel]).mean())}

    return {"all": row(np.ones(len(gt), dtype=bool)), **{z: row(size == z) for z in "SML"}, **{f"P{l + 3}": row(lvl == l) for l in range(3)}}


def main():
    a = cli((
        ("--dump", {"required": True}), ("--boxes", {"required": True}), ("--gt", {"required": True}), ("--out", {"required": True}),
        "--records", ("--model", {"action": "append", "default": []}), ("--name", {"action": "append", "default": []}),
        ("--baseline", {"action": "store_true"}), ("--inputs", {"action": "store_true", "help": "read <dump>-in/input.bin (experiment H refiners)"}),
        ("--renms", {"type": float, "help": "NMS again after refinement at this IoU"}),
        ("--quality-gamma", {"type": float, "help": "score * q^gamma with the model's quality output"}),
        ("--save-boxes", {"help": "write the refined network boxes of the first model here (npy)"}),
    ))
    dev = torch.device("cuda")
    dump, truth = FeatureDump(a.dump, a.boxes, a.inputs), coco.Truth(a.gt)
    files, results = [m["file"] for m in dump.images], {}
    if a.baseline:
        results["Bstar"] = (detections(dump, dump.t["box"]), None)
    for k, (path, name) in enumerate(zip(a.model, a.name)):
        ref, scale, qual, mean, std = refine_all(dump, load_model(path, dev), dev)
        if k == 0 and a.save_boxes:
            np.save(a.save_boxes, ref)
            np.savez(a.save_boxes[:-4] + "-dist.npz", scale=scale, mean=mean, std=std, qual=qual)
        results[name] = (detections(dump, ref, renms=a.renms), diagnostics(dump, dump.t["box"], ref, scale))
        if a.quality_gamma is not None and not np.isnan(qual).all():
            results[name + f"-q{a.quality_gamma}"] = (detections(dump, ref, scores=dump.t["score"] * np.power(np.clip(qual, 1e-6, 1), a.quality_gamma)), None)
    rows = {}
    for name, (res, diag) in results.items():
        dets = coco.detections_array(truth, files, res)
        ev = coco.evaluate(truth, dets)
        stats = dict(zip(STAT_NAMES, [float(x) for x in ev.stats]))
        rows[name] = {"stats": stats, "detections": int(len(dets)), "diag": diag}
        print(fmt_ap_line(name, stats, width=28), flush=True)
        for k, v in (diag or {}).items():
            if v:
                print(f"    {k:<4} n {v['boxes']:>7}  err px {v['err_px'][0]:6.2f} -> {v['err_px'][1]:6.2f}  "
                      f"err/s {v['err_s'][0]:.3f} -> {v['err_s'][1]:.3f}  closed {v['closed']:+.3f}  "
                      f"IoU {v['iou'][0]:.4f} -> {v['iou'][1]:.4f}  improved {v['improved']:.3f}", flush=True)
        if a.records:
            os.makedirs(a.records, exist_ok=True)
            with open(os.path.join(a.records, f"{name}.pkl"), "wb") as f:
                pickle.dump(coco.match_records(ev), f)
    write_json(a.out, rows, indent=1)


if __name__ == "__main__":
    main()
