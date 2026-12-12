"""IoU change by true-IoU band across dumps to distinguish underfitting from overfitting."""

import os, sys
from pathlib import Path
import numpy as np, torch

sys.path[:0] = [str(p) for p in (Path(__file__).resolve().parent, Path(__file__).resolve().parents[1]) if str(p) not in sys.path]
from _common import cli  # noqa: E402
from data import FeatureDump, loader, to_device  # noqa: E402
from refiner import box_iou  # noqa: E402
from train import load_model  # noqa: E402


@torch.no_grad()
def main():
    a = cli(("model", ("dumps", {"nargs": "+"}), ("--n", {"type": int, "default": 2000}), ("--min-score", {"type": float, "default": 0.25})))
    dev = torch.device("cuda")
    model = load_model(a.model, dev).eval()
    for path in a.dumps:
        d, i0, i1 = FeatureDump(path, os.path.join(path, "boxes.npz")), [], []
        for _, pyr, rows, _ in loader(d, list(range(min(a.n, d.n))), 16, 0.5, 4):
            b = to_device(rows, dev)
            keep = b["score"] >= a.min_score
            if not keep.any():
                continue
            logits, s, _ = model(model.project([torch.as_tensor(p).to(dev) for p in pyr]) if model.features else None, b)
            i0.append(box_iou(b["box"][keep], b["gt"][keep]).cpu().numpy())
            i1.append(box_iou(model.refine(b["box"], logits, s)[keep], b["gt"][keep]).cpu().numpy())
        i0, i1 = np.concatenate(i0), np.concatenate(i1)
        print(f"{os.path.basename(path)}: {len(i0)} boxes (score >= {a.min_score}, IoU >= 0.5)")
        for lo, hi in ((0.5, 0.7), (0.7, 0.8), (0.8, 0.9), (0.9, 1.01)):
            sel = (i0 >= lo) & (i0 < hi)
            print(f"   IoU [{lo}, {hi}) n {sel.sum():>6}  {i0[sel].mean():.4f} -> {i1[sel].mean():.4f} ({i1[sel].mean() - i0[sel].mean():+.4f})  improved {(i1[sel] > i0[sel]).mean():.3f}")


if __name__ == "__main__":
    main()
