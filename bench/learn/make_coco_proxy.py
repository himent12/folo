"""Build the COCO proxy set (docs/notes/hill/learn.md): seeded COCO 2017 subset with COCO JSON + YOLO labels."""

from __future__ import annotations

import json, os, random, sys
from multiprocessing import Pool
from pathlib import Path

sys.path[:0] = [p for p in (str(Path(__file__).resolve().parents[1]),) if p not in sys.path]
from _common import cli, link_or_copy, read_json, write_json  # noqa: E402


def shrink(job):
    src, dst, long_side = job
    import cv2
    if os.path.exists(dst):
        im = cv2.imread(dst)
        return im.shape[1], im.shape[0]
    im = cv2.imread(src, cv2.IMREAD_COLOR)
    h, w = im.shape[:2]
    if (r := long_side / max(h, w)) < 1:
        im = cv2.resize(im, (max(1, round(w * r)), max(1, round(h * r))), interpolation=cv2.INTER_AREA)
    cv2.imwrite(dst, im, [cv2.IMWRITE_JPEG_QUALITY, 95])
    return im.shape[1], im.shape[0]


def build_split(coco: Path, out: Path, tag: str, n: int, seed: int, long_side: int, workers: int):
    js = read_json(coco / "annotations" / f"instances_{tag}.json")
    images = sorted(js["images"], key=lambda im: im["id"])
    random.Random(seed).shuffle(images)
    images = images[:n]
    keep = {im["id"] for im in images}
    anns = [a for a in js["annotations"] if a["image_id"] in keep]
    cats = sorted(js["categories"], key=lambda c: c["id"])
    cls = {c["id"]: i for i, c in enumerate(cats)}
    img_dir, lbl_dir = out / "images" / tag, out / "labels" / tag
    img_dir.mkdir(parents=True, exist_ok=True); lbl_dir.mkdir(parents=True, exist_ok=True)
    scale = {}
    if long_side > 0:
        with Pool(workers) as pool:
            sizes = pool.map(shrink, [(str(coco / tag / im["file_name"]), str(img_dir / im["file_name"]), long_side) for im in images], chunksize=64)
        for im, (nw, nh) in zip(images, sizes):
            scale[im["id"]] = (nw / im["width"], nh / im["height"])
            im["width"], im["height"] = nw, nh
    else:
        for im in images:
            link_or_copy(coco / tag / im["file_name"], img_dir / im["file_name"])
            scale[im["id"]] = (1.0, 1.0)
    size, lines = {im["id"]: (im["width"], im["height"]) for im in images}, {im["id"]: [] for im in images}
    for a in anns:
        sx, sy = scale[a["image_id"]]
        x, y, w, h = a["bbox"]
        a["bbox"], a["area"] = [x * sx, y * sy, w * sx, h * sy], a["area"] * sx * sy
        if long_side > 0:
            a["segmentation"] = []
        if a.get("iscrowd", 0):
            continue
        W, H = size[a["image_id"]]
        x, y, w, h = a["bbox"]
        x1, y1, x2, y2 = max(x, 0.0), max(y, 0.0), min(x + w, W), min(y + h, H)
        if x2 > x1 and y2 > y1:
            lines[a["image_id"]].append(f"{cls[a['category_id']]} {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} {(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}")
    for im in images:
        rows, p = lines[im["id"]], lbl_dir / (Path(im["file_name"]).stem + ".txt")
        if rows:
            p.write_text("\n".join(rows) + "\n", encoding="utf-8")
        elif p.exists():
            p.unlink()
    write_json(out / "annotations" / f"instances_{tag}.json", {"info": js.get("info", {}), "licenses": js.get("licenses", []), "images": images, "annotations": anns, "categories": js["categories"]})
    present = {a["category_id"] for a in anns if not a.get("iscrowd", 0)}
    print(f"{tag}: {len(images)} images, {sum(len(v) for v in lines.values())} boxes, {len(present)} of {len(cats)} classes present")
    return [c["name"] for c in cats]


def main():
    a = cli((
        ("--coco", {"required": True, "type": Path}), ("--out", {"required": True, "type": Path}),
        ("--train", {"type": int, "default": 10000}), ("--val", {"type": int, "default": 2000}),
        ("--long-side", {"type": int, "default": 0, "help": "shrink images to this long side (0: hard-link originals)"}),
        ("--seed", {"type": int, "default": 0}), ("--workers", {"type": int, "default": 8}),
    ))
    names = build_split(a.coco, a.out, "val2017", a.val, a.seed, a.long_side, a.workers)
    build_split(a.coco, a.out, "train2017", a.train, a.seed, a.long_side, a.workers)
    yaml_path = a.out.parent / f"{a.out.name}.yaml"
    yaml_path.write_text("\n".join([f"path: {a.out.as_posix()}", "train: images/train2017", "val: images/val2017", "names:", *(f"  {i}: {json.dumps(n)}" for i, n in enumerate(names))]) + "\n", encoding="utf-8")
    print(f"wrote {yaml_path}")


if __name__ == "__main__":
    main()
