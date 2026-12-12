"""Boxes per image and box-size quantiles of Ultralytics' training transform on a YOLO data file."""

import json, random, sys
from pathlib import Path
import numpy as np

sys.path[:0] = [p for p in (str(Path(__file__).resolve().parents[1]),) if p not in sys.path]
from _common import cli  # noqa: E402


def main():
    a = cli((("--data", {"required": True}), ("--imgsz", {"type": int, "default": 320}), ("--samples", {"type": int, "default": 4000}), ("--no-mosaic", {"action": "store_true"})))
    from ultralytics.cfg import get_cfg
    from ultralytics.data.build import build_yolo_dataset
    from ultralytics.data.utils import check_det_dataset

    data = check_det_dataset(a.data, autodownload=False)
    ds = build_yolo_dataset(get_cfg(overrides={"imgsz": a.imgsz, "mosaic": 0.0 if a.no_mosaic else 1.0}), data["train"], 64, data, mode="train", stride=32)
    random.seed(0); np.random.seed(0)
    counts, side, ws, hs = [], [], [], []
    for _ in range(a.samples):
        b = ds[random.randrange(len(ds))]["bboxes"].numpy()
        counts.append(len(b))
        if len(b):
            w, h = b[:, 2] * a.imgsz, b[:, 3] * a.imgsz
            side.extend(np.sqrt(w * h)); ws.extend(w); hs.extend(h)
    side, ws, hs, counts = map(np.asarray, (side, ws, hs, counts))
    q = lambda v: [round(float(np.quantile(v, p, method="closest_observation")), 2) for p in (0.05, 0.25, 0.5, 0.75, 0.95)]
    print(json.dumps({"samples": a.samples, "mosaic": not a.no_mosaic, "boxes_per_image": round(float(counts.mean()), 3),
                      "empty": round(float((counts == 0).mean()), 4), "boxes": int(len(side)), "side_q05_25_50_75_95": q(side),
                      "w_q": q(ws), "h_q": q(hs), "side_lt_8_16_32": [round(float((side < t).mean()), 4) for t in (8, 16, 32)]}))


if __name__ == "__main__":
    main()
