"""Train the box refiner on a feature dump in resumable time-budgeted chunks."""

import argparse
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

sys.path[:0] = [str(p) for p in (Path(__file__).resolve().parent, Path(__file__).resolve().parents[1]) if str(p) not in sys.path]

from _common import write_json  # noqa: E402
from data import FeatureDump, to_device  # noqa: E402
from refiner import Geometry, Refiner, ciou, dfl_loss, fine_tables  # noqa: E402
from stem import Stem  # noqa: E402

WEIGHTS = "D:/folo-data/runs-hill3/fusion/land-n-v2/weights/best.folo"
NORMAL = torch.tensor([-1.0, -1.0, 1.0, 1.0])


def build(cfg):
    return Refiner(
        channels=cfg["channels"], d=cfg["d"], hidden=cfg["hidden"], layers=cfg["layers"],
        geometry=Geometry(**cfg["geometry"]), features=cfg["features"], shared=cfg["shared"],
        quality=cfg.get("quality", False), fine=cfg.get("fine"), strip_px=cfg.get("strip_px"),
    )


def load_model(path, dev):
    st = torch.load(path, map_location=dev)
    model = build(st["config"]).to(dev)
    model.load_state_dict(st["model"])
    return model


def fine_inputs(model, stem, inp, dev):
    return None if model.fine is None else fine_tables(stem(torch.as_tensor(inp).to(dev)))


def losses(model, proj, b, cfg, fine=None):
    logits, s, q = model(proj, b, fine)
    l_dfl = dfl_loss(logits, (b["gt"] - b["box"]) * NORMAL.to(s.device) / s).mean(-1)
    c, iou = ciou(model.refine(b["box"], logits, s), b["gt"])
    l_iou = 1 - c
    w = b["score"] ** cfg.get("score_power", 0.0)
    loss = (w * (l_dfl + cfg["w_iou"] * l_iou)).sum() / w.sum()
    if q is not None:
        loss = loss + cfg.get("w_q", 1.0) * torch.nn.functional.binary_cross_entropy_with_logits(q, iou.detach().clamp(0, 1))
    return loss, l_dfl.mean().item(), l_iou.mean().item()


_TRAIN_ARGS = (
    ("--run", {"required": True}), ("--dump", {"action": "append"}), ("--boxes", {"action": "append"}),
    ("--budget-min", {"type": float, "default": 18}), ("--epochs", {"type": int, "default": 6}),
    ("--img-batch", {"type": int, "default": 16}), ("--lr", {"type": float, "default": 1e-3}),
    ("--wd", {"type": float, "default": 1e-4}), ("--min-iou", {"type": float, "default": 0.3}),
    ("--primary", {"action": "store_true", "help": "train on each truth's top-scoring box only"}),
    ("--w-iou", {"type": float, "default": 1.0}), ("--score-power", {"type": float, "default": 0.0}),
    ("--d", {"type": int, "default": 64}), ("--hidden", {"type": int, "default": 256}), ("--layers", {"type": int, "default": 2}),
    ("--kappa", {"type": float, "default": 1.5}), ("--alpha", {"type": float, "default": 0.04}),
    ("--fixed", {"type": float}), ("--levels", {"default": "closest"}), ("--sigma", {"default": "kept"}),
    ("--no-features", {"action": "store_true"}), ("--four-heads", {"action": "store_true"}),
    ("--quality", {"action": "store_true"}), ("--fine", {"choices": ["h1", "h2"]}),
    ("--strip-px", {"type": float}), ("--max-images", {"type": int}),
    ("--seed", {"type": int, "default": 0}), ("--workers", {"type": int, "default": 6}),
)


def main():
    ap = argparse.ArgumentParser()
    for flag, kw in _TRAIN_ARGS:
        ap.add_argument(flag, **kw)
    a = ap.parse_args()
    os.makedirs(a.run, exist_ok=True)
    if os.path.exists(os.path.join(a.run, "done")):
        print("done already")
        return
    cfg_path = os.path.join(a.run, "config.json")
    if os.path.exists(cfg_path):
        cfg = json.loads(Path(cfg_path).read_text(encoding="utf-8"))
    else:
        cfg = {
            "dumps": a.dump, "boxes": a.boxes, "epochs": a.epochs, "img_batch": a.img_batch, "lr": a.lr, "wd": a.wd,
            "min_iou": "primary" if a.primary else a.min_iou, "w_iou": a.w_iou, "score_power": a.score_power, "d": a.d,
            "hidden": a.hidden, "layers": a.layers, "features": not a.no_features, "shared": not a.four_heads,
            "quality": a.quality, "fine": a.fine, "strip_px": a.strip_px, "max_images": a.max_images, "seed": a.seed,
            "geometry": {"kappa": a.kappa, "alpha": a.alpha, "fixed": a.fixed, "levels": a.levels, "sigma": a.sigma},
        }
        write_json(cfg_path, cfg, indent=1)
    dev = torch.device("cuda")
    dumps = [FeatureDump(d, b, cfg.get("fine") is not None) for d, b in zip(cfg["dumps"], cfg["boxes"])]
    cfg["channels"] = list(dumps[0].channels)
    model, stem = build(cfg).to(dev), Stem(WEIGHTS).to(dev)
    params = list(model.parameters())
    opt = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=cfg["wd"])
    lists = [list(range(min(d.n, cfg["max_images"] or d.n))) for d in dumps]
    bpe = sum((len(l) + cfg["img_batch"] - 1) // cfg["img_batch"] for l in lists)
    total, warm = bpe * cfg["epochs"], min(300, (bpe * cfg["epochs"]) // 20)
    lr_at = lambda st: cfg["lr"] * (st + 1) / warm if st < warm else cfg["lr"] * 0.5 * (1 + math.cos(math.pi * (st - warm) / max(total - warm, 1)))

    step, ckpt = 0, os.path.join(a.run, "ckpt.pt")
    if os.path.exists(ckpt):
        st = torch.load(ckpt, map_location=dev)
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        step = st["step"]
        print(f"resumed at step {step} / {total}", flush=True)
    t0, stop = time.time(), False
    log = open(os.path.join(a.run, "log.jsonl"), "a", encoding="utf-8", newline="\n")
    model.train()
    while step < total and not stop:
        epoch = step // bpe
        rng = np.random.default_rng(cfg["seed"] * 1000 + epoch)
        plan = [(k, perm[i:i + cfg["img_batch"]]) for k, l in enumerate(lists) for perm in (rng.permutation(l),) for i in range(0, len(perm), cfg["img_batch"])]
        plan = [plan[i] for i in rng.permutation(len(plan))]
        acc = []
        for _, pyr, rows, inp in iter_batches(dumps, plan[step - epoch * bpe:], cfg["min_iou"], a.workers):
            for g in opt.param_groups:
                g["lr"] = lr_at(step)
            b = to_device(rows, dev)
            if b["box"].shape[0] == 0:
                step += 1
                continue
            pyr = [torch.as_tensor(p).to(dev, non_blocking=True) for p in pyr]
            loss, ld, li = losses(model, model.project(pyr) if model.features else None, b, cfg, fine_inputs(model, stem, inp, dev))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 10.0)
            opt.step()
            acc.append((loss.item(), ld, li, b["box"].shape[0]))
            step += 1
            if step % 1000 == 0:
                save(model, opt, step, cfg, ckpt)
            if step % 100 == 0:
                m = np.array(acc)
                rec = {"step": step, "total": total, "epoch": step / bpe, "loss": float(m[:, 0].mean()),
                       "dfl": float(m[:, 1].mean()), "ciou": float(m[:, 2].mean()), "boxes": float(m[:, 3].mean()),
                       "lr": lr_at(step), "min": (time.time() - t0) / 60}
                log.write(json.dumps(rec) + "\n")
                log.flush()
                print(json.dumps(rec), flush=True)
                acc = []
            if (time.time() - t0) / 60 > a.budget_min or step >= total or step % bpe == 0:
                stop = (time.time() - t0) / 60 > a.budget_min
                break
    save(model, opt, step, cfg, ckpt)
    if step >= total:
        torch.save({"model": model.state_dict(), "config": cfg}, os.path.join(a.run, "refiner.pt"))
        open(os.path.join(a.run, "done"), "w").close()
        print(f"finished: {step} steps", flush=True)
    else:
        print(f"chunk end at step {step} / {total} ({(time.time() - t0) / 60:.1f} min)", flush=True)


def save(model, opt, step, cfg, ckpt):
    torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step, "config": cfg}, ckpt + ".tmp")
    os.replace(ckpt + ".tmp", ckpt)


class _Plan(torch.utils.data.Dataset):
    def __init__(self, dumps, plan, min_iou):
        self.dumps, self.plan, self.min_iou = dumps, plan, min_iou

    def __len__(self):
        return len(self.plan)

    def __getitem__(self, k):
        d, idx = self.plan[k]
        dm = self.dumps[d]
        return idx, dm.pyramid(idx), dm.rows(idx, self.min_iou), dm.inputs(idx)


def iter_batches(dumps, plan, min_iou, workers):
    return torch.utils.data.DataLoader(_Plan(dumps, plan, min_iou), batch_size=None, shuffle=False,
                                       num_workers=workers, prefetch_factor=4 if workers else None)


if __name__ == "__main__":
    main()
