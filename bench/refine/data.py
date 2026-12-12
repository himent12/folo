"""Reading a feature dump (`candidate_dump --features`) and its box table (`boxes.py`) in image batches."""

import os, sys
from pathlib import Path
import numpy as np, torch

sys.path[:0] = [p for p in (str(Path(__file__).resolve().parents[1]),) if p not in sys.path]
from _common import read_json, read_jsonl  # noqa: E402

LEVELS = ((80, 80), (40, 40), (20, 20))
FIELDS = ("box", "sigma", "sigma_fused", "score", "level", "probs", "spread", "members", "gt", "gt_iou", "cls")


def table(boxes_npz):
    """Memory-mapped box table unpacked once into `<boxes_npz[:-4]>.npy.d`."""
    folder = boxes_npz[:-4] + ".npy.d"
    if not os.path.exists(os.path.join(folder, "complete")):
        os.makedirs(folder, exist_ok=True)
        z = np.load(boxes_npz)
        for k in z.files:
            np.save(os.path.join(folder, k + ".npy"), z[k])
        open(os.path.join(folder, "complete"), "w").close()
    return {f[:-4]: np.load(os.path.join(folder, f), mmap_mode="r") for f in os.listdir(folder) if f.endswith(".npy")}


def img_of_row(t):
    return np.repeat(np.arange(len(t["img_count"])), np.asarray(t["img_count"]))


def coco_sizes(t, mask):
    """COCO size bucket ('S', 'M', 'L') for rows selected by `mask` in box table `t`."""
    gt, r = np.asarray(t["gt"])[mask], np.asarray(t["ratio"])[img_of_row(t)[mask]]
    area = (gt[:, 2] - gt[:, 0]) * (gt[:, 3] - gt[:, 1]) / (r[:, 0] * r[:, 1])
    return np.where(area < 32 ** 2, "S", np.where(area < 96 ** 2, "M", "L"))


class FeatureDump:
    """Pickles as its paths (for spawned DataLoader workers) and reopens memory maps."""

    def __getstate__(self): return {"args": self.args}
    def __setstate__(self, st): self.__init__(*st["args"])

    def __init__(self, dump_dir, boxes_npz, inputs=False):
        self.args = (dump_dir, boxes_npz, inputs)
        self.inp = np.memmap(os.path.join(dump_dir + "-in", "input.bin"), dtype=np.uint8, mode="r").reshape(-1, 3, 640, 640) if inputs else None
        self.header = read_json(Path(dump_dir, "dump.json"))
        self.n = self.header["images"]
        raw = np.memmap(os.path.join(dump_dir, "feats.bin"), dtype="<f2", mode="r")
        self.per = raw.size // self.n
        c = self.per // 11200
        assert self.per * self.n == raw.size and c * 11200 == self.per, self.per
        self.channels, self.feats, self.t = (c, 2 * c, 4 * c), raw.reshape(self.n, self.per), table(boxes_npz)
        assert len(self.t["img_count"]) == self.n
        self.images = read_jsonl(os.path.join(dump_dir, "images.jsonl"))

    def inputs(self, idx):
        return np.zeros((0,), dtype=np.uint8) if self.inp is None else np.stack([np.asarray(self.inp[i]) for i in idx])

    def pyramid(self, idx):
        x, out, o = np.stack([np.asarray(self.feats[i]) for i in idx]), [], 0
        for c, (h, w) in zip(self.channels, LEVELS):
            out.append(x[:, o:o + c * h * w].reshape(len(idx), c, h, w)); o += c * h * w
        return out

    def rows(self, idx, min_iou=None):
        t, sel, img = self.t, [], []
        for k, i in enumerate(idx):
            s0, n = t["img_start"][i], t["img_count"][i]
            r = np.arange(s0, s0 + n)
            r = r[t["primary"][r]] if min_iou == "primary" else (r[t["gt_iou"][r] >= min_iou] if min_iou is not None else r)
            sel.append(r); img.append(np.full(len(r), k, dtype=np.int64))
        sel = np.concatenate(sel) if sel else np.zeros(0, dtype=np.int64)
        out = {f: np.asarray(t[f][sel]) for f in FIELDS}
        out["img"] = np.concatenate(img)
        out["valid"], out["row"] = t["valid"][np.asarray(idx)[out["img"]]], sel
        return out


def to_device(rows, dev):
    return {k: torch.as_tensor(v).to(dev).to(torch.int64 if k in ("img", "level", "members", "cls", "row") else torch.float32)
            for k, v in rows.items()}


class _Plan(torch.utils.data.Dataset):
    def __init__(self, dumps, plan, min_iou): self.dumps, self.plan, self.min_iou = dumps, plan, min_iou
    def __len__(self): return len(self.plan)

    def __getitem__(self, k):
        d, idx = self.plan[k]
        dm = self.dumps[d]
        return idx, dm.pyramid(idx), dm.rows(idx, self.min_iou), dm.inputs(idx)


def plan_loader(dumps, plan, min_iou=None, workers=6):
    return torch.utils.data.DataLoader(_Plan(dumps, plan, min_iou), batch_size=None, shuffle=False,
                                       num_workers=workers, prefetch_factor=4 if workers else None)


def loader(dump, order, batch, min_iou=None, workers=6, start=0):
    return plan_loader([dump], [(0, order[k:k + batch]) for k in range(start * batch, len(order), batch)], min_iou, workers)
