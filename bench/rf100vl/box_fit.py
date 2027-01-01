"""How tightly boxes fit: the AP lost to their position, size and order, and how much of the error two variants share.

python bench/rf100vl/box_fit.py --data datasets/rf100-vl --results runs-bench/rf100vl --variants n,s --datasets probe12

Reads the saved boxes of finished runs. It needs no GPU and changes nothing.
"""

from __future__ import annotations

import gzip, json, sys
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(p) for p in (_HERE, _HERE.parent) if str(p) not in sys.path]

import scoring  # noqa: E402
from _common import cli, md_table, read_json, write_json_atomic  # noqa: E402
from errors import SIDES, average_precision, iou_matrix  # noqa: E402
from report import by_domain, interval, load_results, mean  # noqa: E402
from suite import load_suite  # noqa: E402

IOUS = np.linspace(0.5, 0.95, 10)
# Fewer objects than this say little about a dataset.
ENOUGH = 20
# Boxes of two variants that overlap this much are taken for the same find.
PARTNER = 0.55


def _groups(cat: np.ndarray, image: np.ndarray) -> dict[tuple[int, int], np.ndarray]:
    """The rows of each class in each image, in their own order."""
    order = np.lexsort((image, cat))
    cuts = np.flatnonzero(np.diff(cat[order]) | np.diff(image[order])) + 1
    return {(int(cat[r[0]]), int(image[r[0]])): r for r in np.split(order, cuts) if len(r)}


class Scene:
    """One dataset's objects and one variant's detections, matched as COCO does."""

    def __init__(self, gt: dict, dets: list[dict], imgsz: int = 640):
        gt = scoring._truth(gt)
        dets = scoring._check(gt, dets)
        if any(a["iscrowd"] for a in gt["annotations"]):
            raise ValueError("crowd boxes are not supported")
        images = sorted(gt["images"], key=lambda im: im["id"])
        image, cat = {im["id"]: i for i, im in enumerate(images)}, {c: i for i, c in enumerate(sorted(c["id"] for c in gt["categories"]))}
        self.cats, scale = len(cat), np.array([imgsz / max(im["width"], im["height"]) for im in images])

        def table(rows: list[dict]):
            return (np.array([image[r["image_id"]] for r in rows], dtype=int), np.array([cat[r["category_id"]] for r in rows], dtype=int),
                    np.array([r["bbox"] for r in rows], dtype=float).reshape(-1, 4))

        self.t_image, self.t_cat, self.t_box = table(gt["annotations"])
        self.t_scale = scale[self.t_image]
        # COCO breaks ties in score by image and then by the order in the file.
        dets = sorted(dets, key=lambda d: image[d["image_id"]])
        self.image, self.cat, self.box = table(dets)
        self.score = np.array([d["score"] for d in dets], dtype=float)
        self.objects, self.found = _groups(self.t_cat, self.t_image), _groups(self.cat, self.image)
        self.match = self.matched()
        self.ap = self.ap_by_iou(self.match)
        self.hit = np.flatnonzero(self.match[0] >= 0)

    def matched(self, box: np.ndarray | None = None, score: np.ndarray | None = None) -> np.ndarray:
        """The object each detection gets at each IoU threshold, or -1."""
        box, score = self.box if box is None else box, self.score if score is None else score
        out, level = np.full((len(IOUS), len(score)), -1), np.arange(len(IOUS))
        for key, rows in self.found.items():
            if (objects := self.objects.get(key)) is None:
                continue
            rows = rows[np.argsort(-score[rows], kind="stable")]
            iou = iou_matrix(box[rows], self.t_box[objects])
            free = np.ones((len(IOUS), len(objects)), dtype=bool)
            for r in np.flatnonzero(iou.max(axis=1) >= IOUS[0]):
                open_to = np.where(free & (iou[r] >= IOUS[:, None]), iou[r], -1.0)
                best = len(objects) - 1 - open_to[:, ::-1].argmax(axis=1)  # COCO takes the last of equal overlaps
                ok = open_to[level, best] >= 0
                out[ok, rows[r]] = objects[best[ok]]
                free[level[ok], best[ok]] = False
        return out

    def ap_by_iou(self, match: np.ndarray, score: np.ndarray | None = None) -> np.ndarray:
        """Mean AP over the classes that have objects, for each IoU threshold."""
        score, counts = self.score if score is None else score, np.bincount(self.t_cat, minlength=self.cats)
        rows = {k: np.flatnonzero(self.cat == k) for k in np.flatnonzero(counts)}
        return np.array([np.mean([average_precision(score[r], m[r] >= 0, int(counts[k])) for k, r in rows.items()]) for m in match])

    def best_ap50(self) -> float:
        """AP50 if every found object ranked above every false alarm. COCO reads recall at 101 points, so this is not the recall."""
        counts, found = (np.bincount(cat, minlength=self.cats) for cat in (self.t_cat, self.cat[self.hit]))
        return float(np.mean([average_precision(np.ones(h), np.ones(h, dtype=bool), int(n)) for n, h in zip(counts, found) if n]))

    def edges(self) -> np.ndarray:
        """For every found object: how far the left, top, right and bottom edge lie outside it, as a share of its side."""
        box, true = self.box[self.hit], self.t_box[self.match[0][self.hit]]
        low, high = true[:, :2] - box[:, :2], box[:, :2] + box[:, 2:] - true[:, :2] - true[:, 2:]
        return np.concatenate([low, high], axis=1) / np.tile(true[:, 2:], 2)

    def repaired(self, part: str) -> np.ndarray:
        """The boxes with the true centre, or the true size, for every found object."""
        box, true = self.box.copy(), self.t_box[self.match[0][self.hit]]
        old = box[self.hit]
        size = true[:, 2:] if part == "size" else old[:, 2:]
        centre = (true[:, :2] + true[:, 2:] / 2) if part == "centre" else (old[:, :2] + old[:, 2:] / 2)
        box[self.hit] = np.concatenate([centre - size / 2, size], axis=1)
        return box

    def reordered(self) -> np.ndarray:
        """Within each class, the existing scores of the IoU 0.5 matches, handed out again from the tightest box to the loosest.

        If all scores are equal, nothing changes. With mixed scores, two boxes that were tied can get different scores.
        Boxes with equal IoU keep the order of the images and of the file."""
        score, true = self.score.copy(), self.t_box[self.match[0][self.hit]]
        fit = np.array([iou_matrix(b[None], t[None])[0, 0] for b, t in zip(self.box[self.hit], true)])
        for k in np.unique(self.cat[self.hit]):
            own = self.cat[self.hit] == k
            score[self.hit[own][np.argsort(-fit[own], kind="stable")]] = np.sort(self.score[self.hit[own]])[::-1]
        return score


def _alike(a: np.ndarray, b: np.ndarray) -> float | None:
    size = float(np.sqrt((a * a).sum() * (b * b).sum()))
    return float((a * b).sum()) / size if size else None


def losses(scene: Scene) -> dict:
    """Where the AP goes. `missed`, `confidence` and `fit` add up to 1 - AP, and `centre` and `size` to `fit`."""
    ap, ap50, best = float(scene.ap.mean()), float(scene.ap[0]), scene.best_ap50()
    alone = {part: float(scene.ap_by_iou(scene.matched(scene.repaired(part))).mean()) - ap for part in ("centre", "size")}
    fit, score = ap50 - ap, scene.reordered()
    edge = scene.edges()
    objects = scene.match[0][scene.hit]
    side = np.sqrt(scene.t_box[:, 2] * scene.t_box[:, 3]) * scene.t_scale
    pixels = np.abs(edge) * np.tile(scene.t_box[objects, 2:] * scene.t_scale[objects, None], 2)
    tight = np.zeros(len(side), dtype=bool)
    tight[scene.match[5][scene.match[5] >= 0]] = True
    sizes = []
    for name, low, high in SIDES:
        here, rows = (side >= low) & (side < high), (side[objects] >= low) & (side[objects] < high)
        sizes.append({"side": name, "boxes": int(here.sum()), "found50": int(rows.sum()), "found75": int(tight[here].sum()), "edge_px": float(np.median(pixels[rows])) if rows.any() else None})
    return {
        "ap": ap, "ap50": ap50, "ap75": float(scene.ap[5]), "missed": 1 - best, "confidence": best - ap50, "fit": fit,
        # Both repairs together give AP50 at every threshold. One alone can also change which object a box gets, so the two
        # effects depend on each other. Each part gets the mean of repairing it first and last.
        "centre": (alone["centre"] + fit - alone["size"]) / 2, "size": (alone["size"] + fit - alone["centre"]) / 2,
        "order": float(scene.ap_by_iou(scene.matched(score=score), score).mean()) - ap,
        "opposite": _alike(edge[:, :2], edge[:, 2:]) if len(edge) >= ENOUGH else None, "objects": len(side), "input_sizes": sizes,
    }


def shared(a: Scene, b: Scene) -> dict:
    """How alike the edge errors of two variants are on the objects both found.

    `shared` is their cosine: 1 if they point the same way, 0 if unrelated. A few very loose boxes can dominate it, so
    `same_direction` counts edges instead (about 0.5 if unrelated). `ratio` is how large the errors of `b` are against those of `a`,
    which a cosine does not see. `shuffled` is the cosine with every object paired with another one: high if all have an offset
    in common, or by chance if there are few."""
    _, i, j = np.intersect1d(a.match[0][a.hit], b.match[0][b.hit], return_indices=True)
    if len(i) < ENOUGH:
        return {"objects": len(i), "shared": None, "same_direction": None, "ratio": None, "shuffled": None}
    x, y = a.edges()[i], b.edges()[j]
    ring, other = np.random.default_rng(0).permutation(len(y)), np.empty(len(y), dtype=int)
    other[ring] = np.roll(ring, 1)  # one random ring through all objects: none is paired with itself
    both, size = (x != 0) & (y != 0), float(np.sqrt((x * x).mean()))
    return {"objects": len(i), "shared": _alike(x, y), "same_direction": float((x[both] * y[both] > 0).mean()) if both.any() else None,
            "ratio": float(np.sqrt((y * y).mean())) / size if size else None, "shuffled": _alike(x, y[other])}


def averaged(a: Scene, b: Scene) -> dict:
    """The AP that `a` gains if its boxes, its confidence or both are averaged with those of `b`. Uses no labels.
    A box without a partner keeps its place and half its score."""
    box, other = a.box.copy(), np.zeros(len(a.score))
    for key, rows in a.found.items():
        if (theirs := b.found.get(key)) is None:
            continue
        iou = iou_matrix(a.box[rows], b.box[theirs])
        for r in np.argsort(-a.score[rows], kind="stable"):  # each box has one partner, and better boxes choose first
            if iou[r, best := int(iou[r].argmax())] < PARTNER:
                continue
            mine, partner = a.box[rows[r]], b.box[theirs[best]]
            low, high = (mine[:2] + partner[:2]) / 2, (mine[:2] + mine[2:] + partner[:2] + partner[2:]) / 2
            box[rows[r]], other[rows[r]] = np.concatenate([low, high - low]), b.score[theirs[best]]
            iou[:, best] = -1
    score, ap = (a.score + other) / 2, float(a.ap.mean())
    return {name: float(a.ap_by_iou(a.matched(bx, s), s).mean()) - ap for name, bx, s in (("boxes", box, None), ("confidence", None, score), ("both", box, score))}


def gain(a: Scene, b: Scene) -> dict:
    """The mean gain of two variants from averaging with each other. The better one mostly loses what the weaker one gains
    only because its partner is better, so this is nearer to what their differences are worth. The two need not cancel."""
    one, two = averaged(a, b), averaged(b, a)
    return {**{k: (one[k] + two[k]) / 2 for k in one}, "each": [one["both"], two["both"]]}


def load(folder: Path, row: dict, gt: dict) -> Scene:
    """The saved boxes of a finished job. They must give the AP that its result has."""
    path = folder / "predictions.json.gz"
    if not path.is_file():
        raise SystemExit(f"{path} is missing; only runs that kept their boxes can be explained")
    with gzip.open(path, "rt", encoding="utf-8") as f:
        scene = Scene(gt, json.load(f), row["identity"]["test"]["imgsz"])
    if np.abs(scene.ap - np.array(row["ap_by_iou"])).max() > 1e-9:
        raise SystemExit(f"{path} gives AP {scene.ap.mean():.6f}, its result.json {row['metrics']['ap']:.6f}; the boxes, the result or the labels were changed")
    return scene


def _points(values, *, sign: bool = False, digits: int = 1) -> str:
    value = mean(values)
    return "-" if value is None else f"{value * 100:{'+' if sign else ''}.{digits}f}"


def _with_interval(values: list[float], *, sign: bool = False) -> str:
    low, high = interval(values)
    return _points(values, sign=sign) + ("" if low is None else f" ({low * 100:.1f} to {high * 100:.1f})")


def _number(values) -> str:
    return "-" if (value := mean(values)) is None else f"{value:.2f}"


def markdown(data: dict, table: dict) -> str:
    names = data["datasets"]
    out = [f"# How tightly boxes fit\n\n{len(names)} dataset{'s' * (len(names) != 1)}. AP points; intervals resample the datasets."]
    parts, titles = ("ap", "ap50", "missed", "confidence", "fit", "centre", "size", "order"), {"ap": "AP", "ap50": "AP50"}
    out.append("## What costs AP\n\n`missed`, `confidence` and `fit` add up to 100 - AP, and `centre` and `size` to `fit`.\n\n" + md_table(
        ["variant", *(titles.get(p, p) for p in parts), "opposite edges"],
        [[v, *(_with_interval([rows[n][p] for n in names]) if p == "fit" else _points(rows[n][p] for n in names) for p in parts), _number(rows[n]["opposite"] for n in names)] for v, rows in data["losses"].items()], "l" + "r" * 9))
    lines = [[domain, v, len(some), sum(rows[n]["objects"] for n in some), *(_points(rows[n][p] for n in some) for p in ("ap", "missed", "confidence", "fit"))]
             for domain, some in by_domain(names, table).items() for v, rows in data["losses"].items()]
    out.append("## By domain\n\n" + md_table(["domain", "variant", "datasets", "objects", "AP", "missed", "confidence", "fit"], lines, "llrrrrrr"))
    lines = []
    for i, (side, *_) in enumerate(SIDES):
        for v, rows in data["losses"].items():
            some = [s for n in names if (s := rows[n]["input_sizes"][i])["boxes"] >= ENOUGH]
            lines.append([side, v, len(some), sum(s["boxes"] for s in some), *(_points(s[k] / s["boxes"] for s in some) for k in ("found50", "found75")), _number(s["edge_px"] for s in some)])
    out.append(f"## By object size at the network input\n\nDatasets with at least {ENOUGH} such objects.\n\n" + md_table(["side", "variant", "datasets", "objects", "% found at IoU 0.5", "% at 0.75", "median edge error, px"], lines, "llrrrrr"))
    if data["pairs"]:
        lines = [[p["variants"][0], p["variants"][1], sum(r["objects"] for r in p["by_dataset"].values()), *(_number(r[k] for r in p["by_dataset"].values()) for k in ("shared", "same_direction", "ratio", "shuffled")),
                  *(_with_interval([r["gain"][k] for r in p["by_dataset"].values()], sign=True) for k in ("boxes", "confidence", "both"))] for p in data["pairs"]]
        out.append("## Two variants on the same objects\n\n`shared` and `same direction` say how alike their edge errors are, `ratio` how large those of the second are against the first. The last columns are the AP from averaging the two, as the mean of both directions.\n\n"
                   + md_table(["first", "second", "objects", "shared", "same direction", "ratio", "shuffled", "boxes", "confidence", "both"], lines, "llrrrrrrrr"))
    return "\n\n".join(out) + "\n"


def main(argv: list[str] | None = None) -> int:
    args = cli([
        ("--data", {"type": Path, "required": True, "help": "folder with the datasets"}),
        ("--results", {"type": Path, "default": Path("runs-bench/rf100vl"), "help": "the --out folder of runners.py [%(default)s]"}),
        ("--variants", {"required": True, "help": "comma list; each pair is also compared"}),
        ("--datasets", {"help": "as for runners.py; default: all that every variant has finished"}),
        ("--json", {"type": Path, "help": "also write the numbers of every dataset to this file"}),
    ], __doc__, argv, raw=True)
    suite, results = load_suite(), load_results(args.results)
    variants = list(dict.fromkeys(v.strip() for v in args.variants.split(",") if v.strip()))
    if not variants or (gone := [v for v in variants if v not in results]):
        raise SystemExit(f"{args.results} has no results of {', '.join(gone)}" if variants else "--variants selects nothing")
    done = [n for n in sorted(results[variants[0]]) if all(n in results[v] for v in variants)]
    names = [d.name for d in suite.select(args.datasets)] if args.datasets else done
    if missing := [n for n in names if n not in done or n not in suite.datasets]:
        raise SystemExit(f"not finished for every variant, or not a dataset of the suite: {', '.join(missing)}")
    if not names:
        raise SystemExit("no dataset is finished for every variant")
    data = {"datasets": names, "losses": {v: {} for v in variants}, "pairs": [{"variants": [a, b], "by_dataset": {}} for i, a in enumerate(variants) for b in variants[i + 1:]]}
    for n in names:
        gt = read_json(suite.datasets[n].truth(args.data))
        scenes = {v: load(args.results / v / n, results[v][n], gt) for v in variants}
        for v, scene in scenes.items():
            data["losses"][v][n] = losses(scene)
        for pair in data["pairs"]:
            a, b = (scenes[v] for v in pair["variants"])
            pair["by_dataset"][n] = {**shared(a, b), "gain": gain(a, b)}
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        write_json_atomic(args.json, data, indent=1)
    print(markdown(data, suite.datasets))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
