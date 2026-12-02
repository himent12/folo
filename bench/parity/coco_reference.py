"""Generate seeded pycocotools + Ultralytics reference fixtures for FOLO's COCO parity tests."""

import contextlib
import io
import json
import os
from pathlib import Path
import sys

import numpy as np
from pycocotools.coco import COCO

sys.path[:0] = [str(p) for p in (Path(__file__).resolve().parent, Path(__file__).resolve().parents[1]) if str(p) not in sys.path]

from _common import run_cocoeval_quiet  # noqa: E402
from ultralytics_port import ULTRALYTICS_VERSION, run_ultralytics  # noqa: E402

OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "crates", "folo-vision", "tests", "fixtures", "coco")
OUT_DIR_FULL = os.path.join(os.path.dirname(OUT_DIR), "coco_full")
STAT_NAMES = ["AP", "AP50", "AP75", "APs", "APm", "APl", "AR1", "AR10", "AR100", "ARs", "ARm", "ARl"]
NEEDS_COCO_COMPATIBLE = {"outside_area_range"}


class Gen:
    """Seeded RNG helpers snapping coordinates to power-of-two multiples of `q`."""

    def __init__(self, seed, q=0.25):
        self.rng, self.q = np.random.default_rng(seed), q

    def snap(self, v):
        return float(np.round(v / self.q) * self.q)

    def box(self, size, lo, hi):
        w, h = np.exp(self.rng.uniform(np.log(lo), np.log(hi), 2))
        x, y = self.rng.uniform(0, max(size - w, 0)), self.rng.uniform(0, max(size - h, 0))
        return self.fix([x, y, x + w, y + h])

    def fix(self, b):
        x1, y1, x2, y2 = (self.snap(v) for v in b)
        return [x1, y1, max(x2, x1 + self.q), max(y2, y1 + self.q)]

    def jitter(self, b, frac):
        w, h = b[2] - b[0], b[3] - b[1]
        d = self.rng.uniform(-frac, frac, 4) * np.array([w, h, w, h])
        return self.fix([b[0] + d[0], b[1] + d[1], b[2] + d[2], b[3] + d[3]])

    def score(self, lo=0.001, hi=1.0):
        return round(float(self.rng.uniform(lo, hi)), 3)


def detector(g, truths, nc, *, size=640, p_detect=0.85, jitter=0.15, p_dup=0.1, p_wrong=0.05, n_fp=(0, 6),
             lo=8, hi=300, score_tp=(0.3, 1.0), score_fp=(0.001, 0.6)):
    preds = []
    for t in truths:
        if g.rng.random() < p_detect:
            c = t[4] if g.rng.random() >= p_wrong else int(g.rng.integers(nc))
            preds.append(g.jitter(t[:4], jitter) + [g.score(*score_tp), c])
            if g.rng.random() < p_dup:
                preds.append(g.jitter(t[:4], jitter * 2) + [g.score(*score_fp), c])
    preds += [g.box(size, lo, hi) + [g.score(*score_fp), int(g.rng.integers(nc))] for _ in range(int(g.rng.integers(n_fp[0], n_fp[1] + 1)))]
    g.rng.shuffle(preds)
    return preds


def random_truths(g, nc, n, *, size=640, lo=8, hi=300, classes=None):
    classes = list(range(nc)) if classes is None else classes
    return [g.box(size, lo, hi) + [int(g.rng.choice(classes))] for _ in range(n)]


def _img(truths, preds):
    return {"truths": truths, "preds": preds}


def _gen(seed, n, fn, q=0.25):
    g = Gen(seed, q)
    return [fn(g, i) for i in range(n)]


def generic(seed, nc, n_images, *, gts=(0, 8), q=0.25, size=640, lo=8, hi=300, **det):
    def one(g, _):
        t = random_truths(g, nc, int(g.rng.integers(gts[0], gts[1] + 1)), size=size, lo=lo, hi=hi)
        return _img(t, detector(g, t, nc, size=size, lo=lo, hi=hi, **det))
    return _gen(seed, n_images, one, q)


def sc_exact_duplicates(seed):
    def one(g, _):
        truths, preds = random_truths(g, 2, int(g.rng.integers(1, 5))), []
        for t in truths:
            b, s = g.jitter(t[:4], 0.2), g.score(0.1, 1.0)
            preds += [b + [s, t[4]] for _ in range(int(g.rng.integers(1, 4)))]
        preds += [g.box(640, 8, 200) + [g.score(), int(g.rng.integers(2))] for _ in range(2)]
        g.rng.shuffle(preds)
        return _img(truths, preds)
    return _gen(seed, 25, one)


def sc_score_ties(seed, levels):
    def one(g, _):
        truths = random_truths(g, 3, int(g.rng.integers(0, 7)))
        preds = detector(g, truths, 3, n_fp=(0, 5))
        for p in preds:
            p[4] = float(g.rng.choice(levels))
        return _img(truths, preds)
    return _gen(seed, 40, one)


def sc_over_max_dets(seed):
    def one(g, _):
        truths = random_truths(g, 2, 25, lo=10, hi=120)
        preds = [g.jitter(t[:4], 0.1) + [g.score(0.05, 1.0), t[4]] for t in truths]
        preds += [g.box(640, 5, 80) + [g.score(0.05, 1.0), 0] for _ in range(int(g.rng.integers(130, 181)))]
        g.rng.shuffle(preds)
        return _img(truths, preds)
    return _gen(seed, 4, one)


def sc_max_dets_tie_cut(seed):
    def one(g, _):
        truths = random_truths(g, 1, 40, lo=10, hi=100)
        preds = [g.box(640, 5, 60) + [0.5, 0] for _ in range(110)] + [g.jitter(t[:4], 0.1) + [0.5, 0] for t in truths]
        g.rng.shuffle(preds)
        return _img(truths, preds)
    return _gen(seed, 3, one)


def sc_iou_boundaries(seed):
    def one(g, i):
        ox, oy = 200.0 * (i % 3), 200.0 * (i // 3 % 3)
        w = float(g.rng.choice([45, 50, 55, 60, 65, 70, 75, 80, 85, 90, 95, 100]))
        preds = [[ox, oy, ox + w, oy + 100.0, g.score(0.2, 1.0), 0]]
        if g.rng.random() < 0.4:
            preds.append([ox, oy, ox + 100.0, oy + float(g.rng.choice([50, 75, 95])), g.score(0.2, 1.0), 0])
        return _img([[ox, oy, ox + 100.0, oy + 100.0, 0]], preds)
    return _gen(seed, 30, one)


def sc_crowded(seed):
    def one(g, _):
        cx, cy = g.rng.uniform(100, 500, 2)
        truths = []
        for _ in range(int(g.rng.integers(3, 9))):
            w, h = g.rng.uniform(30, 80, 2)
            dx, dy = g.rng.uniform(-25, 25, 2)
            truths.append(g.fix([cx + dx - w / 2, cy + dy - h / 2, cx + dx + w / 2, cy + dy + h / 2]) + [0])
        return _img(truths, detector(g, truths, 1, jitter=0.25, p_dup=0.3, n_fp=(0, 3)))
    return _gen(seed, 25, one)


def sc_degenerate(seed):
    def one(g, _):
        truths = random_truths(g, 2, int(g.rng.integers(1, 5)))
        if g.rng.random() < 0.4:
            b = g.box(640, 8, 100)
            truths.append([b[0], b[1], b[0], b[3], int(g.rng.integers(2))])
        preds = detector(g, truths, 2)
        for _ in range(int(g.rng.integers(0, 3))):
            b = g.box(640, 8, 100)
            preds.append([b[0], b[1], b[2], b[1], g.score(), int(g.rng.integers(2))])
        return _img(truths, preds)
    return _gen(seed, 25, one)


def sc_outside_area_range(seed):
    def one(g, _):
        size = 400000
        truths = ([g.box(size, 50, 1000) + [int(g.rng.integers(2))] for _ in range(int(g.rng.integers(1, 4)))]
                  + [g.box(size, 60000, 200000) + [int(g.rng.integers(2))] for _ in range(int(g.rng.integers(0, 3)))])
        preds = detector(g, truths, 2, size=size, lo=50, hi=200000, n_fp=(0, 3))
        for _ in range(int(g.rng.integers(0, 3))):
            b = g.box(size, 50, 1000)
            preds.append(([b[2], b[1], b[0], b[3]] if g.rng.random() < 0.5 else [b[2], b[3], b[0], b[1]]) + [g.score(), int(g.rng.integers(2))])
        return _img(truths, preds)
    reg, ign, big = [0, 0, 99990, 100000], [0, 0, 100000, 100001], [0, 0, 100000, 100000]
    return _gen(seed, 20, one, q=1.0) + [
        _img([reg + [0], ign + [0]], [big + [0.7, 0], big + [0.6, 0]]),
        _img([ign + [1], reg + [1]], [big + [0.95, 1], big + [0.3, 1], big + [0.2, 1]]),
    ]


SCENARIOS = [
    ("single_class", "1 class, 40 images, jittered hits, duplicates and background FPs", lambda: generic(101, 1, 40)),
    ("five_classes", "5 classes, 60 images, typical detector output", lambda: generic(102, 5, 60)),
    ("eighty_classes", "80 classes (COCO-sized), 60 sparse images: many classes with few truths", lambda: generic(103, 80, 60, gts=(1, 6), p_wrong=0.1)),
    ("low_conf_tail", "3 classes, 60 images, a long tail of conf 0.001-0.05 predictions like NmsConfig::val()", lambda: generic(104, 3, 60, n_fp=(5, 20), score_fp=(0.001, 0.05))),
    ("empty_gt_images", "half the images have no truths (their predictions are all FPs)",
     lambda: _gen(105, 40, lambda g, i: _img(t := (random_truths(g, 3, int(g.rng.integers(1, 6))) if i % 2 == 0 else []), detector(g, t, 3, n_fp=(1, 5))))),
    ("empty_pred_images", "every third image has truths and no predictions",
     lambda: _gen(106, 45, lambda g, i: _img(t := random_truths(g, 3, int(g.rng.integers(1, 6))), [] if i % 3 == 0 else detector(g, t, 3)))),
    ("duplicates", "every hit has 1-4 near-duplicates at random scores",
     lambda: _gen(107, 30, lambda g, _: _img(ts := random_truths(g, 2, int(g.rng.integers(1, 6))),
                                             [g.jitter(t[:4], 0.12) + [g.score(0.2, 1.0), t[4]] for t in ts for _ in range(int(g.rng.integers(1, 5)))]))),
    ("exact_duplicates", "identical boxes with identical scores within an image", lambda: sc_exact_duplicates(108)),
    ("tiny_boxes", "sides 0.0625-4 px on a 1/16 px grid", lambda: generic(109, 2, 40, q=1 / 16, size=64, lo=0.0625, hi=4, jitter=0.2)),
    ("huge_boxes", "sides 2,000-90,000 px (area up to 8.1e9, inside COCO's 1e10 'all' range)", lambda: generic(110, 2, 40, q=1.0, size=100000, lo=2000, hi=90000)),
    ("mixed_scales", "sides 1-600 px, small / medium / large all present", lambda: generic(111, 4, 50, lo=1, hi=600)),
    ("ties_three_levels", "scores drawn from {0.1, 0.5, 0.9}: ties within and across images", lambda: sc_score_ties(112, [0.1, 0.5, 0.9])),
    ("ties_single_level", "every score is 0.5: ranking is pure image / input order", lambda: sc_score_ties(113, [0.5])),
    ("class_without_preds", "class 2 has truths but no predictions (AP 0, in the mean)",
     lambda: _gen(114, 30, lambda g, _: _img(t := random_truths(g, 3, int(g.rng.integers(1, 6))), [p for p in detector(g, t, 3, p_wrong=0) if p[5] != 2]))),
    ("class_without_truths", "classes 3, 4 are predicted but never annotated (excluded from the mean)",
     lambda: _gen(115, 30, lambda g, _: _img(t := random_truths(g, 5, int(g.rng.integers(1, 6)), classes=[0, 1, 2]), detector(g, t, 5, n_fp=(1, 6))))),
    ("over_max_dets", "130-180 predictions per image: the top-100 cap drops low-scored TPs", lambda: sc_over_max_dets(116)),
    ("max_dets_tie_cut", "135-150 predictions per image all at score 0.5: the cap cuts through a tie", lambda: sc_max_dets_tie_cut(117)),
    ("iou_boundaries", "IoUs exactly 0.45, 0.50, ..., 1.00 (on the thresholds)", lambda: sc_iou_boundaries(118)),
    ("crowded", "heavily overlapping truths; greedy matching choices matter", lambda: sc_crowded(119)),
    ("perfect", "predictions equal the truths (AP 1)",
     lambda: _gen(120, 20, lambda g, _: _img(ts := random_truths(g, 4, int(g.rng.integers(0, 6))), [t[:4] + [g.score(0.5, 1.0), t[4]] for t in ts]))),
    ("all_wrong", "right place wrong class, or right class wrong place (AP 0)",
     lambda: _gen(121, 20, lambda g, _: _img(ts := random_truths(g, 3, int(g.rng.integers(1, 5))),
                                             [p for t in ts for p in (t[:4] + [g.score(), (t[4] + 1) % 3], [t[0] + 640, t[1], t[2] + 640, t[3], g.score(), t[4]])]))),
    ("degenerate_boxes", "zero-width / zero-height truths and predictions (area 0)", lambda: sc_degenerate(122)),
    ("no_truths_at_all", "no truths anywhere (pycocotools: all -1)", lambda: _gen(123, 10, lambda g, _: _img([], detector(g, [], 2, n_fp=(0, 4))))),
    ("outside_area_range", "boxes with area > 1e10 and inverted predictions: needs coco_compatible", lambda: sc_outside_area_range(124)),
]


def seg_area(g, b, lo=0.4, hi=1.0):
    return float(np.round((b[2] - b[0]) * (b[3] - b[1]) * float(g.rng.uniform(lo, hi)) * 4) / 4)


def sc_crowd_regions(seed):
    def one(g, _):
        truths = [t + [0, seg_area(g, t)] for t in random_truths(g, 3, int(g.rng.integers(0, 7)), lo=6, hi=250)]
        preds = detector(g, truths, 3, lo=6, hi=250)
        for _ in range(int(g.rng.integers(0, 3))):
            c, crowd = int(g.rng.integers(3)), g.box(640, 120, 400)
            truths.append(crowd + [c, 1, seg_area(g, crowd)])
            for _ in range(int(g.rng.integers(1, 6))):
                w, h = g.rng.uniform(10, 80, 2)
                x, y = g.rng.uniform(crowd[0], max(crowd[2] - w, crowd[0])), g.rng.uniform(crowd[1], max(crowd[3] - h, crowd[1]))
                cls = c if g.rng.random() < 0.8 else int(g.rng.integers(3))
                preds.append(g.fix([x, y, x + w, y + h]) + [g.score(), cls])
        g.rng.shuffle(truths)
        return _img(truths, preds)
    return _gen(seed, 40, one)


def sc_bucket_edges(seed):
    def one(g, _):
        truths = [t + [0, 1024.0 if (r := g.rng.random()) < 0.15 else 9216.0 if r < 0.3 else seg_area(g, t, 0.3, 1.2)]
                  for t in random_truths(g, 4, int(g.rng.integers(1, 9)), lo=4, hi=300)]
        return _img(truths, detector(g, truths, 4, lo=4, hi=300, n_fp=(0, 8)))
    return _gen(seed, 50, one)


def sc_crowd_only_class(seed):
    def one(g, _):
        truths = [t + [0, seg_area(g, t)] for t in random_truths(g, 1, int(g.rng.integers(1, 5)))]
        preds = detector(g, truths, 1)
        if g.rng.random() < 0.5:
            crowd = g.box(640, 100, 300)
            truths.append(crowd + [1, 1, seg_area(g, crowd)])
            preds.append(g.jitter(crowd, 0.1) + [g.score(), 1])
        return _img(truths, preds)
    return _gen(seed, 30, one)


SCENARIOS_FULL = [
    ("crowd_regions", "regular truths plus crowd regions that absorb detections", lambda: sc_crowd_regions(201)),
    ("bucket_edges", "annotation areas on and around the 32^2 / 96^2 bucket edges", lambda: sc_bucket_edges(202)),
    ("crowd_only_class", "a class with only crowd truths (excluded from the means)", lambda: sc_crowd_only_class(203)),
]


def run_cocoeval(images, nc):
    gt = {
        "images": [{"id": i + 1, "width": 1, "height": 1} for i in range(len(images))],
        "categories": [{"id": k + 1, "name": str(k)} for k in range(nc)],
        "annotations": [],
    }
    dets = []
    for i, im in enumerate(images):
        for t in im["truths"]:
            w, h = t[2] - t[0], t[3] - t[1]
            crowd, area = (t[5], t[6]) if len(t) > 5 else (0, w * h)
            gt["annotations"].append({
                "id": len(gt["annotations"]) + 1, "image_id": i + 1, "category_id": t[4] + 1,
                "bbox": [t[0], t[1], w, h], "area": area, "iscrowd": crowd,
            })
        for p in im["preds"]:
            dets.append({"image_id": i + 1, "category_id": p[5] + 1, "bbox": [p[0], p[1], p[2] - p[0], p[3] - p[1]], "score": p[4]})
    assert dets, "loadRes needs at least one detection"
    with contextlib.redirect_stdout(io.StringIO()):
        coco_gt = COCO()
        coco_gt.dataset = gt
        coco_gt.createIndex()
    ev = run_cocoeval_quiet(coco_gt, dets)
    prec = ev.eval["precision"][:, :, :, 0, 2]
    mean_valid = lambda a: float(np.mean(a[a > -1])) if (a > -1).any() else -1.0
    per_class = [
        {"class": k, "ap": [mean_valid(prec[t, :, k]) for t in range(prec.shape[0])],
         "ap50_95": mean_valid(prec[:, :, k]), "ap50": mean_valid(prec[0, :, k])}
        for k in range(nc) if (prec[:, :, k] > -1).any()
    ]
    return {
        "stats": [float(s) for s in ev.stats], "map50_95": mean_valid(prec), "map50": mean_valid(prec[0]),
        "map_per_iou": [mean_valid(prec[t]) for t in range(prec.shape[0])], "per_class": per_class,
    }


def num(v):
    return str(int(v)) if float(v).is_integer() else repr(float(v))


def write_fixture(path, fx):
    images = fx.pop("images")
    head = json.dumps(fx, indent=1)
    fmt_list = lambda seq: ",".join("[" + ",".join(num(v) for v in b) + "]" for b in seq)
    lines = ['{"truths":[' + fmt_list(im["truths"]) + '],"preds":[' + fmt_list(im["preds"]) + "]}" for im in images]
    with open(path, "w", newline="\n") as f:
        f.write(head[:-2] + ',\n "images": [\n  ' + ",\n  ".join(lines) + "\n ]\n}\n")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    rows, total = [], 0
    for name, desc, make in SCENARIOS:
        images = make()
        nc = 1 + max([b[4] for im in images for b in im["truths"]] + [b[5] for im in images for b in im["preds"]])
        coco, ul, ul_legacy = run_cocoeval(images, nc), run_ultralytics(images), run_ultralytics(images, legacy=True)
        fx = {
            "name": name, "description": desc, "num_classes": nc, "coco_compatible_only": name in NEEDS_COCO_COMPATIBLE,
            "coco": {"stat_names": STAT_NAMES, **coco},
            "ultralytics": ul and {"version": ULTRALYTICS_VERSION, **ul}, "ultralytics_legacy": ul_legacy, "images": images,
        }
        path = os.path.join(OUT_DIR, name + ".json")
        write_fixture(path, fx)
        size = os.path.getsize(path)
        total += size
        rows.append((name, len(images), nc, sum(len(im["truths"]) for im in images), sum(len(im["preds"]) for im in images),
                     coco["map50_95"], coco["map50"], *(u[k] if u else None for u in (ul, ul_legacy) for k in ("map50_95", "map50")), size))
    print(f"{'scenario':22} {'imgs':>4} {'nc':>3} {'gts':>5} {'preds':>5} {'AP':>8} {'AP50':>8} {'UL AP':>8} "
          f"{'UL AP50':>8} {'old AP':>8} {'old AP50':>8} {'bytes':>7}")
    fmt = lambda v: f"{v:8.4f}" if v is not None else "       -"
    for r in rows:
        print(f"{r[0]:22} {r[1]:4} {r[2]:3} {r[3]:5} {r[4]:5} " + " ".join(fmt(v) for v in r[5:11]) + f" {r[11]:7}")
    print(f"total {total} bytes in {len(rows)} fixtures", file=sys.stderr)

    os.makedirs(OUT_DIR_FULL, exist_ok=True)
    for name, desc, make in SCENARIOS_FULL:
        images = make()
        nc = 1 + max([b[4] for im in images for b in im["truths"]] + [b[5] for im in images for b in im["preds"]])
        coco = run_cocoeval(images, nc)
        write_fixture(os.path.join(OUT_DIR_FULL, name + ".json"),
                      {"name": name, "description": desc, "num_classes": nc, "coco": {"stat_names": STAT_NAMES, **coco}, "images": images})
        print(f"{name:22} " + " ".join(f"{v:.4f}" for v in coco["stats"]))


if __name__ == "__main__":
    main()
