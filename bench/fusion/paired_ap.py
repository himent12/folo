"""Compare original and candidate COCO bbox results with a paired whole-image bootstrap."""

import argparse
import contextlib
import io
import json
import math
import sys
from pathlib import Path

import numpy as np
from pycocotools.cocoeval import COCOeval

FUSION_DIR = Path(__file__).resolve().parent
sys.path[:0] = [str(FUSION_DIR), str(FUSION_DIR.parent)]
import coco  # noqa: E402
from _common import is_strict_int, load_coco_quiet, to_finite_float  # noqa: E402

REC_THRS = np.linspace(0, 1, 101)


def _number(token):
    value = float(token)
    if not math.isfinite(value):
        raise ValueError(f"expected a finite JSON number, got {token}")
    return value


def _object(pairs):
    row = dict(pairs)
    if len(row) != len(pairs):
        raise ValueError("duplicate JSON object key")
    return row


def _read(path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f, parse_constant=_number, parse_float=_number, object_pairs_hook=_object)
    except ValueError as exc:
        raise ValueError(f"{path}: {exc}") from exc


def _rows(rows, label):
    if not isinstance(rows, list):
        raise ValueError(f"{label} must be an array of objects")
    for i, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError(f"{label}[{i}] must be an object")
        yield row, f"{label}[{i}]"


def _id(row, key, label):
    value = row.get(key)
    if not is_strict_int(value) or not 0 <= value < 2**63:
        raise ValueError(f"{label}.{key} must be a nonnegative int64, got {value!r}")
    return value


def _ids(rows, label):
    ids = set()
    for row, where in _rows(rows, label):
        key = _id(row, "id", where)
        if key in ids:
            raise ValueError(f"{where} duplicates id {key}")
        ids.add(key)
    if not ids:
        raise ValueError(f"{label} must be nonempty")
    return ids


def _check_box(row, label, images, categories):
    for key, known in (("image_id", images), ("category_id", categories)):
        value = _id(row, key, label)
        if value not in known:
            raise ValueError(f"{label} has unknown {key} {value}")
    box = row.get("bbox")
    if not isinstance(box, list) or len(box) != 4:
        raise ValueError(f"{label}.bbox must be [x, y, width, height]")
    x, y, w, h = [to_finite_float(v, f"{label}.bbox[{i}]") for i, v in enumerate(box)]
    # Clipping to the image can leave a zero-width or zero-height prediction.
    if w < 0 or h < 0 or not all(map(math.isfinite, (x + w, y + h, w * h))):
        raise ValueError(f"{label}.bbox needs nonnegative dimensions and finite bounds and area")


def _ground_truth(path):
    data = _read(path)
    if not isinstance(data, dict):
        raise ValueError(f"{path} must be a COCO instances object")
    images = _ids(data.get("images"), f"{path}: images")
    categories = _ids(data.get("categories"), f"{path}: categories")
    annotations = data.get("annotations")
    # COCOeval uses zero as the unmatched sentinel and indexes annotations by id.
    if 0 in _ids(annotations, f"{path}: annotations"):
        raise ValueError(f"{path}: annotation ids must be positive")
    for row, label in _rows(annotations, f"{path}: annotations"):
        _check_box(row, label, images, categories)
        if min(row["bbox"][2:]) <= 0 or to_finite_float(row.get("area"), f"{label}.area") <= 0:
            raise ValueError(f"{label} needs positive width, height and area")
        if not is_strict_int(row.get("iscrowd")) or row["iscrowd"] not in (0, 1):
            raise ValueError(f"{label}.iscrowd must be 0 or 1")
    data.setdefault("info", {})
    return load_coco_quiet(data)


def _score(gt, path, positions):
    """Keep only compact match records and the full-sample result between arms."""
    rows = _read(path)
    for row, label in _rows(rows, str(path)):
        _check_box(row, label, gt.imgs, gt.cats)
        if not 0 <= to_finite_float(row.get("score"), f"{label}.score") <= 1:
            raise ValueError(f"{label}.score must be in [0, 1]")
        if "caption" in row:
            raise ValueError(f"{label} contains a caption, expected bbox results")

    with contextlib.redirect_stdout(io.StringIO()):
        # loadRes inspects the first detection, so construct the empty index directly.
        dt = gt.loadRes(rows) if rows else load_coco_quiet({
            "images": gt.dataset["images"], "categories": gt.dataset["categories"], "annotations": [],
        })
        ev = COCOeval(gt, dt, "bbox")
        ev.evaluate()
        ev.accumulate()
        ev.summarize()

    records, img_pos = coco.match_records(ev)
    if img_pos != positions:
        raise ValueError(f"{path}: COCOeval image order differs from sorted ground-truth ids")
    ap = float(ev.stats[0])
    if not 0 <= ap <= 1:
        raise ValueError(f"{path}: undefined COCO AP, need at least one eligible non-crowd annotation")
    reproduced = coco.ap_from_records(records, np.ones(len(positions), dtype=np.int64), REC_THRS)
    if not math.isclose(reproduced, ap, rel_tol=0, abs_tol=1e-12):
        raise ValueError(f"{path}: match records give AP {reproduced}, COCOeval gives {ap}")
    return records, {"path": str(path), "detections": len(rows), "ap_points": 100 * ap}


def compare(instances, original, candidate, *, draws=300, seed=2316):
    """Return COCO AP and a percentile interval for candidate minus original in AP points."""
    if draws < 1 or seed < 0:
        raise ValueError("--draws must be positive and --seed must be nonnegative")
    gt = _ground_truth(instances)
    positions = {key: i for i, key in enumerate(sorted(gt.imgs))}
    base, base_stats = _score(gt, original, positions)
    trial, trial_stats = _score(gt, candidate, positions)
    del gt

    rng = np.random.default_rng(seed)
    n = len(positions)
    deltas = []
    for _ in range(draws):
        weights = np.bincount(rng.integers(0, n, n), minlength=n)
        a = coco.ap_from_records(base, weights, REC_THRS)
        b = coco.ap_from_records(trial, weights, REC_THRS)
        if a == b == -1:  # No eligible ground truth in this draw.
            continue
        if not (0 <= a <= 1 and 0 <= b <= 1):
            raise ValueError(f"invalid paired resample APs: {a}, {b}")
        deltas.append(100 * (b - a))
    if not deltas:
        raise ValueError("no bootstrap draws contained eligible ground truth, increase --draws")
    return {
        "instances": str(instances), "images": n, "original": base_stats, "candidate": trial_stats,
        "delta_ap_points": trial_stats["ap_points"] - base_stats["ap_points"],
        "delta_ci95_ap_points": np.percentile(deltas, [2.5, 97.5]).tolist(),
        "draws": draws, "valid_draws": len(deltas), "seed": seed,
    }


def main():
    """Write one JSON report to stdout, keeping diagnostics on stderr."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("instances", help="COCO instances JSON for the evaluated split")
    parser.add_argument("original", help="original folo val --save-json result")
    parser.add_argument("candidate", help="candidate folo val --save-json result")
    parser.add_argument("--draws", type=int, default=300, help="paired image resamples")
    parser.add_argument("--seed", type=int, default=2316, help="NumPy generator seed")
    try:
        print(json.dumps(compare(**vars(parser.parse_args())), allow_nan=False))
    except (OSError, ValueError, OverflowError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
