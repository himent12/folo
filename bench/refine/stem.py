"""Detector stem (Conv 3->16 s2, Conv 16->32 s2, BN folded, SiLU) in PyTorch for experiment H."""

import os
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path[:0] = [str(p) for p in (Path(__file__).resolve().parent, Path(__file__).resolve().parents[1]) if str(p) not in sys.path]

from _common import read_jsonl  # noqa: E402
from check_features import conv, read_folo  # noqa: E402


class Stem(torch.nn.Module):
    def __init__(self, weights):
        super().__init__()
        w = read_folo(weights, "backbone.")
        for name, key in (("c0", "backbone.stem"), ("c1", "backbone.down2")):
            k, b = conv(w, key)
            self.register_buffer(name + "_w", k)
            self.register_buffer(name + "_b", b)

    @torch.no_grad()
    def forward(self, u8):
        x = u8.float() / 255.0
        y0 = F.silu(F.conv2d(x, self.c0_w, self.c0_b, stride=2, padding=1))
        return x, y0, F.silu(F.conv2d(y0, self.c1_w, self.c1_b, stride=2, padding=1))


def main():
    weights, dump = sys.argv[1], sys.argv[2]
    stem, n = Stem(weights), len(read_jsonl(os.path.join(dump, "images.jsonl")))
    inp = np.fromfile(os.path.join(dump, "input.bin"), dtype=np.uint8).reshape(n, 3, 640, 640)
    ref = np.fromfile(os.path.join(dump, "stem.bin"), dtype="<f4").reshape(n, -1)
    worst = 0.0
    for i in range(n):
        _, y0, y1 = stem(torch.from_numpy(inp[i:i + 1].copy()))
        d = np.abs(torch.cat([y0.flatten(), y1.flatten()]).numpy() - ref[i])
        worst = max(worst, d.max())
        print(f"image {i}: layer 0+1 max |diff| {d.max():.2e}, mean {d.mean():.2e}, max |value| {np.abs(ref[i]).max():.2f}")
    print(f"worst {worst:.2e}:", "ok" if worst < 1e-3 else "MISMATCH")


if __name__ == "__main__":
    main()
