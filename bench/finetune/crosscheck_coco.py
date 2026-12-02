"""Cross-check the common scorer against both tools' own COCO numbers on COCO val2017."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path[:0] = [p for p in (str(Path(__file__).resolve().parent),) if p not in sys.path]

import common  # noqa: E402
import datasets  # noqa: E402
import run_ultralytics  # noqa: E402


def lay_out(coco: Path, dest: Path, limit: int | None) -> tuple[dict, Path]:
    gt = json.loads((coco / "annotations" / "instances_val2017.json").read_text())
    images = sorted(gt["images"], key=lambda im: im["id"])[: limit or None]
    keep, cats = {im["id"] for im in images}, sorted(gt["categories"], key=lambda c: c["id"])
    cls_of = {c["id"]: i for i, c in enumerate(cats)}
    sub = {"info": gt.get("info", {}), "licenses": gt.get("licenses", []), "images": images,
           "annotations": [a for a in gt["annotations"] if a["image_id"] in keep], "categories": cats}
    for d in (dest / "images" / "val2017", dest / "labels" / "val2017", dest / "annotations"):
        d.mkdir(parents=True, exist_ok=True)
    by_img: dict[int, list] = {}
    for a in sub["annotations"]:
        by_img.setdefault(a["image_id"], []).append(a)
    for im in images:
        common.link_or_copy(coco / "val2017" / im["file_name"], dest / "images" / "val2017" / im["file_name"])
        w, h, rows = im["width"], im["height"], []
        for a in by_img.get(im["id"], []):
            if a.get("iscrowd"):
                continue
            x, y, bw, bh = a["bbox"]
            if box := datasets.clip_box((x + bw / 2) / w, (y + bh / 2) / h, bw / w, bh / h):
                rows.append((cls_of[a["category_id"]], *box))
        (dest / "labels" / "val2017" / (Path(im["file_name"]).stem + ".txt")).write_text(datasets.format_label(rows), newline="\n")
    (dest / "data.yaml").write_text("train: images/val2017\nval: images/val2017\n" + datasets.data_yaml([c["name"] for c in cats], []), newline="\n")
    gt_path = dest / "annotations" / "instances_val2017.json"
    gt_path.write_text(json.dumps(sub))
    return sub, gt_path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Cross-check the common scorer on COCO val2017")
    ap.add_argument("--coco", required=True, type=Path, help="COCO root: annotations/instances_val2017.json, val2017/")
    ap.add_argument("--work-dir", required=True, type=Path)
    ap.add_argument("--limit", type=int, default=None, help="only the first N images by id (default: all 5,000)")
    ap.add_argument("--weights", required=True, help="yolo26n.pt")
    ap.add_argument("--folo", default="folo")
    ap.add_argument("--folo-weights", default="folo-n-coco-v2")
    ap.add_argument("--device", default="0", help="Ultralytics device")
    ap.add_argument("--folo-device", default="auto")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)
    work = args.work_dir
    data = work / (f"coco-val-{args.limit}" if args.limit else "coco-val")
    gt, _ = lay_out(args.coco, data, args.limit)
    import scorer

    out: dict = {"images": len(gt["images"]), "annotations": len(gt["annotations"]), "created": common.now_iso()}
    fdet = work / "folo-detections.json"
    try:
        fval = common.run_folo_val(args.folo, args.folo_weights, data, "val", fdet, args.folo_device, ("--coco",))
    except RuntimeError as e:
        raise SystemExit(str(e)) from None
    fscore = scorer.score(gt, json.loads(fdet.read_text()))
    out["folo"] = {
        "weights": args.folo_weights, "own_coco_ap": fval["coco"]["ap"], "own_coco_ap50": fval["coco"]["ap50"],
        "own_map50_95": fval["map50_95"], "scorer": {k: fscore[k] for k in ("ap", "ap50", "ap75", "detections")},
    }
    weights = Path(args.weights).resolve()
    run_ultralytics.ensure_weights(weights, False)
    run_ultralytics.isolate_ultralytics(work / "ul", weights)
    import torch, ultralytics

    m, _, uscore = run_ultralytics.val_ultralytics(weights, data / "data.yaml", "val", 640, 16, work / "ul" / "runs", "val", args.device, gt)
    out["ultralytics"] = {
        "weights": weights.name, "version": ultralytics.__version__, "torch": torch.__version__,
        "own_map50_95": float(m.box.map), "own_map50": float(m.box.map50),
        "scorer": {k: uscore[k] for k in ("ap", "ap50", "ap75", "detections")},
    }
    print(json.dumps(out, indent=2))
    if args.out:
        common.write_json_atomic(args.out, out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
