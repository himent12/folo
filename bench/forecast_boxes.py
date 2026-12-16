"""Score TeamTrack forecasts from the color_feedback and forecast_boxes benchmarks.

Python 3.10+, duckdb, numpy and pycocotools. See docs/OMNI.md for the
two checkpoints, stride-five video recipe, sequence names and controls.
"""

import argparse
import contextlib
import io
import json
import math
from pathlib import Path

import duckdb
import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

METRICS = ("ap", "ap50", "player_ap", "ball_ap", "player_ap50", "ball_ap50")
METHODS = ("raw", "age", "fixed", "filter")


def detections(path, feedback, conf=None):
    rows = {}
    with Path(path).open(encoding="utf-8-sig") as f:
        for line in f:
            # Both dumps contain binary32 outputs. The exporter that uses
            # serde_json::Value prints more decimal places than the typed
            # replay. Recover their original precision before computing IoU.
            row = json.loads(line, parse_float=lambda s: float(np.float32(s)))
            if row["feedback"] != feedback:
                continue
            if conf is not None and row.get("box_conf", np.float32(0.001)) != conf:
                raise ValueError(f"{path}: replay with OMNI_BOX_CONF={conf}")
            key = (row["seed"], row["step"], row["frame"])
            boxes = row["detections"]
            if key in rows or min(key) < 0 or not key[1] or len(boxes) > 300:
                raise ValueError(f"{path}: invalid frame {key}")
            for box in boxes:
                if not (0.001 < box["score"] <= 1 and box["class"] in (0, 1)
                        and all(map(math.isfinite, box.values()))):
                    raise ValueError(f"{path}: invalid box at {key}")
            rows[key] = boxes
    if not rows:
        raise ValueError(f"{path}: no predictions for this mode")
    return rows


def clip(x1, y1, x2, y2, w, h):
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
    if x2 > x1 and y2 > y1:
        return [x1, y1, x2 - x1, y2 - y1]


def annotations(db, path, sequence, w, h):
    """Project the source boxes into the same native pixels as the predictions."""
    rows = db.execute(
        "SELECT frame, track_id, x, y, w, h FROM read_parquet(?) "
        "WHERE sequence = ? AND NOT ignore ORDER BY frame, track_id", [str(path), sequence]
    )
    frames = {}
    for frame, track, x, y, width, height in rows.fetchall():
        players = frames.setdefault(frame, {})
        if track in players or not 0 <= track <= 10 or (track == 10) != (height < 64):
            raise ValueError(f"{sequence}: unexpected track at frame {frame}")
        box = clip((x - 384) * w / 3072, (y - 648) * h / 720,
                   (x + width - 384) * w / 3072, (y + height - 648) * h / 720, w, h)
        players[track] = (2 if track == 10 else 1, box)
    return frames


def load(db, args):
    w, h = args.width, args.width * 3 // 10
    cases = {}
    for name, src, dest in args.clip:
        if name in cases:
            raise ValueError(f"duplicate clip {name}")
        raw = detections(src, args.feedback)
        filtered = detections(dest, args.feedback, args.conf)
        for key, boxes in raw.items():
            raw[key] = [d for d in boxes if d["score"] > args.conf
                        and d["x1"] < d["x2"] and d["y1"] < d["y2"]]
            if any(d["score"] <= args.conf for d in filtered.get(key, ())):
                raise ValueError(f"{name}: replay with OMNI_BOX_CONF={args.conf}")
        if raw.keys() != filtered.keys():
            raise ValueError(f"{name}: raw and filtered frames differ")
        for key, boxes in raw.items():
            if key[1] == 1 and boxes != filtered[key]:
                raise ValueError(f"{name}: first step changed at {key}")
        gt = annotations(db, args.annotations, name, w, h)
        if not gt:
            raise ValueError(f"{name}: no labels")
        length = args.horizon + 3
        # stride five, three context frames, up to 180 sampled frames per clip
        windows = min(180, (max(gt) + 5) // 5) // length
        frames = []
        for i in range(windows):
            for j in range(1, args.horizon + 1):
                frame = i * length + 2 + j
                key = (8100 + i, j, frame)
                labels = gt[frame * 5]
                if len(labels) != 11 or key not in raw:
                    raise ValueError(f"{name}: missing data at {key}")
                frames.append((j, list(labels.values()), raw[key], filtered[key]))
        if len(frames) != len(raw):
            raise ValueError(f"{name}: unexpected horizon or number of windows")
        cases[name] = frames
    return cases


def predictions(method, j, original, adjusted, w, h, conf=0.001):
    for d in adjusted if method == "filter" else original:
        score = d["score"]
        x1, y1, x2, y2 = (d[k] for k in ("x1", "y1", "x2", "y2"))
        if j > 1 and method in ("age", "fixed"):
            score *= math.exp(-0.08 * (j - 1))
            if method == "fixed":
                dx, dy = 0.05 * (x2 - x1), 0.05 * (y2 - y1)
                x1, x2, y1, y2 = x1 - dx, x2 + dx, y1 - dy, y2 + dy
        box = clip(x1, y1, x2, y2, w, h)
        if box and score > conf:
            yield {"category_id": d["class"] + 1, "bbox": box, "score": score}


def score(frames, w, conf, methods=METHODS):
    h = w * 3 // 10
    cats = [{"id": 1, "name": "player"}, {"id": 2, "name": "ball"}]
    images, labels = [], []
    rows = {m: [] for m in methods}
    for i, (j, objects, raw, adjusted) in enumerate(frames, 1):
        images.append({"id": i, "width": w, "height": h})
        for cat, box in objects:
            if box:
                labels.append({"id": len(labels) + 1, "image_id": i, "category_id": cat,
                               "bbox": box, "area": box[2] * box[3], "iscrowd": 0})
        for method in methods:
            rows[method].extend(dict(image_id=i, **d)
                                for d in predictions(method, j, raw, adjusted, w, h, conf))

    def metric(dt):
        gt = COCO()
        gt.dataset = {"images": images, "annotations": labels, "categories": cats, "info": {}}
        gt.createIndex()
        if dt:
            pred = gt.loadRes(dt)
        else:
            pred = COCO()
            pred.dataset = {**gt.dataset, "annotations": []}
            pred.createIndex()
        evaluator = COCOeval(gt, pred, "bbox")
        evaluator.params.areaRng = [[0, 1e10]]
        evaluator.params.areaRngLbl = ["all"]
        evaluator.params.maxDets = [100]
        evaluator.evaluate()
        evaluator.accumulate()
        p = evaluator.eval["precision"][:, :, :, 0, 0]
        if (p < 0).any():
            raise ValueError("both classes must have ground truth")
        values = (p.mean(), p[0].mean(), *p.mean(axis=(0, 1)), *p[0].mean(axis=0))
        results = {k: float(v * 100) for k, v in zip(METRICS, values)}
        # Also report the player operating point at this threshold and IoU 0.50.
        players = [im for im in evaluator.evalImgs if im and im["category_id"] == 1]
        gt_count = sum(np.count_nonzero(~im["gtIgnore"].astype(bool)) for im in players)
        count = sum(np.count_nonzero(~im["dtIgnore"][0]) for im in players)
        tp = sum(np.count_nonzero((im["dtMatches"][0] > 0) & ~im["dtIgnore"][0]) for im in players)
        count, gt_count, tp = int(count), int(gt_count), int(tp)
        results.update(player_predictions=count, players=gt_count, player_matches50=tp,
                       player_precision50=tp / count if count else None,
                       player_recall50=tp / gt_count, player_f1_50=2 * tp / (count + gt_count))
        return results

    with contextlib.redirect_stdout(io.StringIO()):
        return {"frames": len(images), **{m: metric(rows[m]) for m in methods}}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--annotations", type=Path, required=True)
    p.add_argument("--width", type=int, choices=(320, 640), required=True)
    p.add_argument("--horizon", type=int, choices=(6, 24), default=6)
    p.add_argument("--feedback", action="store_true")
    p.add_argument("--conf", type=np.float32, default=np.float32(0.001),
                   help="same as OMNI_BOX_CONF in the forecast_boxes replay (default 0.001)")
    p.add_argument("--clip", nargs=3, action="append", required=True,
                   metavar=("NAME", "RAW_JSONL", "FILTERED_JSONL"))
    p.add_argument("--breakdown", action="store_true", help="also score each lead and clip")
    args = p.parse_args()
    if not np.float32(0.001) <= args.conf <= 1:
        p.error("--conf must be in [0.001, 1]")
    with duckdb.connect(config={"threads": "1"}) as db:
        clips = load(db, args)
    start = 2 if args.horizon == 6 else 7
    rows = [r for frames in clips.values() for r in frames if r[0] >= start]
    result = {"pooled": score(rows, args.width, float(args.conf))}
    if args.breakdown:
        detailed = ("raw", "fixed", "filter")
        result["leads"] = {j: score([r for r in rows if r[0] == j], args.width, float(args.conf), detailed)
                           for j in range(start, args.horizon + 1)}
        result["clips"] = {name: score([r for r in group if r[0] >= start], args.width, float(args.conf), detailed)
                           for name, group in clips.items()}
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
