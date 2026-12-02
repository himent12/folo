"""Check a feature dump against the detector's own box head (MODEL.md §6.1)."""

import argparse
import json
import os
from pathlib import Path
import struct
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path[:0] = [str(p) for p in (Path(__file__).resolve().parent, Path(__file__).resolve().parents[1] / "fusion") if str(p) not in sys.path]

from dump import Dump  # noqa: E402
from post import side_stats  # noqa: E402

DT = {"F32": np.float32, "F16": np.float16}


def read_folo(path, prefix):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        head, base = json.loads(f.read(n)), 8 + n
        src = "ema." + prefix if any(k.startswith("ema." + prefix) for k in head) else prefix
        out = {}
        for k, v in head.items():
            if k != "__metadata__" and k.startswith(src):
                a, b = v["data_offsets"]
                f.seek(base + a)
                out[prefix + k[len(src):]] = torch.from_numpy(np.frombuffer(f.read(b - a), dtype=DT[v["dtype"]]).reshape(v["shape"]).copy())
    return out


def conv(w, p):
    k = w[p + ".conv.weight"].float()
    if p + ".conv.bias" in w:
        return k, w[p + ".conv.bias"].float()
    g, b = w[p + ".bn.weight"].float(), w[p + ".bn.bias"].float()
    m, v = w[p + ".bn.running_mean"].float(), w[p + ".bn.running_var"].float()
    t = g / torch.sqrt(v + 1e-3)
    return k * t[:, None, None, None], b - m * t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("weights")
    ap.add_argument("dump")
    ap.add_argument("--images", type=int, nargs="+", default=[0, 1, 2])
    a = ap.parse_args()
    w, d = read_folo(a.weights, "head.box."), Dump(a.dump)
    raw = np.memmap(os.path.join(a.dump, "feats.bin"), dtype="<f2", mode="r")
    per = raw.size // len(d)
    c = per // 11200
    sizes, worst = [(c, 80, 80), (2 * c, 40, 40), (4 * c, 20, 20)], 0.0
    for i in a.images:
        x, im, o = torch.from_numpy(np.asarray(raw[i * per:(i + 1) * per]).astype(np.float32)), d.image(i), 0
        for l, (ch, h, wd) in enumerate(sizes):
            f = x[o:o + ch * h * wd].reshape(1, ch, h, wd)
            o += ch * h * wd
            p = f"head.box.p{l + 3}."
            y = F.silu(F.conv2d(f, *conv(w, p + "conv0"), padding=1))
            y = F.silu(F.conv2d(y, *conv(w, p + "conv1"), padding=1))
            y = F.conv2d(y, w[p + "out.weight"].float(), w[p + "out.bias"].float())[0]
            sel = im.level == l
            if not sel.any():
                continue
            local = im.anchor[sel] - d.level_start[l]
            got = y.reshape(y.shape[0], -1)[:, torch.from_numpy(local)].T.reshape(-1, 4, d.reg_max).numpy()
            want = im.logits[sel]
            err = np.abs(got - want).max()
            dd = np.abs(side_stats(got)[1] - side_stats(want)[1])
            worst = max(worst, dd.mean())
            print(f"image {i} P{l + 3}: {sel.sum()} anchors, max |diff| {err:.4f} (relative {err / np.abs(want).max():.2e}), "
                  f"mean |diff| {np.abs(got - want).mean():.4f}; decoded distance diff in bins: mean {dd.mean():.4f} max {dd.max():.4f}")
    print(f"worst mean decoded difference {worst:.4f} bins:", "ok" if worst < 0.1 else "MISMATCH")


if __name__ == "__main__":
    main()
