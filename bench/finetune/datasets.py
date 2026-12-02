"""Fetch, verify and lay out the fine-tuning datasets in one canonical YOLO layout + COCO ground truth."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile
import urllib.request
import xml.etree.ElementTree as ET
import zipfile

IMAGE_EXTS, SPLITS, USER_AGENT = (".jpg", ".jpeg", ".png", ".bmp", ".webp"), ("train", "val", "test"), "folo-bench-finetune/1"
ULTRALYTICS_ASSETS = "https://github.com/ultralytics/assets/releases/download/v0.0.0"
BCCD_COMMIT = "d272fb14cdff6e473fafeeeba32aba5f560e9e43"
_UL_NOTES = "hosted by Ultralytics; train / val only, so scores are on val"


@dataclass(frozen=True)
class Spec:
    name: str; title: str; domain: str; url: str; sha256: str; licence: str; licence_url: str; source: str
    kind: str; classes: tuple[str, ...]; eval_split: str; layout_sha256: str = ""; notes: str = ""; archive_root: str = ""


def _ul_spec(name: str, title: str, domain: str, sha256: str, classes: tuple[str, ...], layout_sha256: str) -> Spec:
    doc = f"https://docs.ultralytics.com/datasets/detect/{name}/"
    return Spec(name, title, domain, f"{ULTRALYTICS_ASSETS}/{name}.zip", sha256, "AGPL-3.0", doc, doc, "yolo_zip",
                classes, "val", layout_sha256, _UL_NOTES)


SPECS: dict[str, Spec] = {s.name: s for s in (
    Spec("bccd", "BCCD blood cells", "microscopy",
         f"https://github.com/Shenggan/BCCD_Dataset/archive/{BCCD_COMMIT}.zip",
         "e2ed144a0a2c6dbe351f3ddb09fb8ff2c9ad4f947bdf42b6a52dd4f38a996ba9",
         "MIT", f"https://github.com/Shenggan/BCCD_Dataset/blob/{BCCD_COMMIT}/LICENSE",
         "https://github.com/Shenggan/BCCD_Dataset", "bccd_voc", ("RBC", "WBC", "Platelets"), "test",
         "67ab1b141b038099bc75408b737638e8e1cda0812611208e76acd90e364e0d1a",
         "PASCAL VOC XML converted to YOLO; the repository's own ImageSets/Main train / val / test split",
         f"BCCD_Dataset-{BCCD_COMMIT}/BCCD"),
    _ul_spec("brain-tumor", "Brain tumor (MRI)", "medical imaging",
             "0710c520add47c5de7d0da78bc206662a0a0b4b26777b582edcb4e6f7660cb0d", ("negative", "positive"),
             "908edcb35303362c5b77b267b7d43171b9c9c989fd5741242d1ca038f183bf26"),
    _ul_spec("signature", "Signatures on documents", "documents",
             "6d7bfafd89bcfffb2fdf21f79df16e1988e30f5aa006b0a27d39b51f3bcae171", ("signature",),
             "0754c64b4ae38a405dbcdbf5c8e7ce337c9fc65407183b6768a9d107d91e7bde"),
    _ul_spec("medical-pills", "Medical pills", "industrial / product photos",
             "3a15abc491af0e91a835a01bca1e437e3818bf957aab26aba19176db6495ceb5", ("pill",),
             "696f575fc1d34c95f77ae19447594af14a756ae09e97296e1b370005a4b0c1b3"),
)}


def parse_yolo_label(text: str, nc: int) -> tuple[list[tuple[int, float, float, float, float]], dict]:
    fixes, out, seen = {"bad_rows": 0, "clipped": 0, "empty": 0, "duplicates": 0}, [], set()
    for line in text.splitlines():
        if not (parts := line.split()):
            continue
        try:
            if len(parts) != 5 or (c := int(float(parts[0]))) != float(parts[0]) or not 0 <= c < nc:
                raise ValueError
            cx, cy, w, h = (float(p) for p in parts[1:])
        except ValueError:
            fixes["bad_rows"] += 1
            continue
        if (box := clip_box(cx, cy, w, h)) is None:
            fixes["empty"] += 1
            continue
        if box != (round(cx, 6), round(cy, 6), round(w, 6), round(h, 6)):
            fixes["clipped"] += 1
        row = (c, *box)
        if row in seen:
            fixes["duplicates"] += 1
            continue
        seen.add(row)
        out.append(row)
    return out, fixes


def clip_box(cx: float, cy: float, w: float, h: float) -> tuple[float, float, float, float] | None:
    x1, y1, x2, y2 = max(0.0, cx - w / 2), max(0.0, cy - h / 2), min(1.0, cx + w / 2), min(1.0, cy + h / 2)
    if x2 <= x1 or y2 <= y1:
        return None
    box = (round((x1 + x2) / 2, 6), round((y1 + y2) / 2, 6), round(x2 - x1, 6), round(y2 - y1, 6))
    if box[2] <= 0 or box[3] <= 0:
        return None
    orig = (round(cx, 6), round(cy, 6), round(w, 6), round(h, 6))
    return orig if all(abs(a - b) <= 2e-6 for a, b in zip(box, orig)) else box


def voc_to_yolo(xmin: float, ymin: float, xmax: float, ymax: float, width: int, height: int):
    if xmax <= xmin or ymax <= ymin:
        return None
    return ((xmin + xmax) / 2 - 1) / width, ((ymin + ymax) / 2 - 1) / height, (xmax - xmin) / width, (ymax - ymin) / height


def format_label(rows) -> str:
    return "".join(f"{c} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n" for c, cx, cy, w, h in rows)


def coco_ground_truth(images: list[tuple[str, int, int, list]], classes: list[str]) -> dict:
    out = {"info": {"description": "FOLO fine-tuning benchmark ground truth, built from the YOLO labels"},
           "images": [], "annotations": [], "categories": [{"id": i + 1, "name": n} for i, n in enumerate(classes)]}
    ann_id = 1
    for img_id, (file_name, width, height, rows) in enumerate(images, start=1):
        out["images"].append({"id": img_id, "file_name": file_name, "width": width, "height": height})
        for c, cx, cy, w, h in rows:
            bw, bh = w * width, h * height
            out["annotations"].append({"id": ann_id, "image_id": img_id, "category_id": c + 1,
                                       "bbox": [(cx - w / 2) * width, (cy - h / 2) * height, bw, bh], "area": bw * bh, "iscrowd": 0})
            ann_id += 1
    return out


def data_yaml(classes: list[str], splits: list[str]) -> str:
    return "\n".join([*(f"{s}: images/{s}" for s in splits), f"nc: {len(classes)}",
                      "names: [" + ", ".join(json.dumps(c) for c in classes) + "]"]) + "\n"


def layout_digest(root: Path) -> str:
    h = hashlib.sha256()
    files = [root / "data.yaml"] + sorted(
        p for d in ("images", "labels", "annotations") for p in (root / d).rglob("*") if p.is_file() and p.suffix != ".cache"
    )
    for p in files:
        h.update(f"{p.relative_to(root).as_posix()}\0{sha256_file(p)}\n".encode())
    return h.hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url: str, dest: Path, sha256: str) -> None:
    if dest.is_file() and sha256_file(dest) == sha256:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"downloading {url}", file=sys.stderr)
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": USER_AGENT}), timeout=120) as r, open(tmp, "wb") as f:
        shutil.copyfileobj(r, f, 1 << 20)
    if (got := sha256_file(tmp)) != sha256:
        print(f"warning: {dest.name}: sha256 {got} differs from the recorded {sha256}", file=sys.stderr)
    tmp.replace(dest)


def image_size(path: Path) -> tuple[int, int]:
    from PIL import Image

    with Image.open(path) as im:
        if im.getexif().get(0x0112, 1) not in (1, None):
            raise SystemExit(f"{path}: has an EXIF orientation; re-encode it upright first")
        return im.size


def _sources_yolo(src: Path, spec: Spec):
    for split in SPLITS:
        if (d := src / "images" / split).is_dir():
            for img in sorted(p for p in d.iterdir() if p.suffix.lower() in IMAGE_EXTS):
                lab = src / "labels" / split / (img.stem + ".txt")
                yield split, img, lab.read_text() if lab.is_file() else ""


def _sources_bccd(src: Path, spec: Spec, fixes: dict):
    names = {n: i for i, n in enumerate(spec.classes)}
    for split in SPLITS:
        for stem in sorted((src / "ImageSets" / "Main" / f"{split}.txt").read_text().split()):
            img = src / "JPEGImages" / f"{stem}.jpg"
            width, height = image_size(img)
            rows = []
            for obj in ET.parse(src / "Annotations" / f"{stem}.xml").getroot().iter("object"):
                if (name := obj.findtext("name", "").strip()) not in names:
                    fixes["unknown_class"] += 1
                elif (box := voc_to_yolo(*(float(obj.find("bndbox").findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax")), width, height)) is None:
                    fixes["inverted"] += 1
                else:
                    rows.append(f"{names[name]} {box[0]:.6f} {box[1]:.6f} {box[2]:.6f} {box[3]:.6f}")
            yield split, img, "\n".join(rows)


def lay_out(spec: Spec, src: Path, dest: Path) -> dict:
    if dest.exists():
        shutil.rmtree(dest)
    classes, fixes = list(spec.classes), dict.fromkeys(("bad_rows", "clipped", "empty", "duplicates", "unknown_class", "inverted"), 0)
    per_split: dict[str, list] = {s: [] for s in SPLITS}
    for split, img, text in (_sources_bccd(src, spec, fixes) if spec.kind == "bccd_voc" else _sources_yolo(src, spec)):
        rows, f = parse_yolo_label(text, len(classes))
        for k, v in f.items():
            fixes[k] += v
        for d in (dest / "images" / split, dest / "labels" / split):
            d.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(img, dest / "images" / split / img.name)
        lbl = dest / "labels" / split / (img.stem + ".txt")
        lbl.write_text(format_label(rows), newline="\n")
        written, _ = parse_yolo_label(lbl.read_text(), len(classes))
        per_split[split].append((img.name, *image_size(img), written))
    splits = [s for s in SPLITS if per_split[s]]
    if spec.eval_split not in splits:
        raise SystemExit(f"{spec.name}: no {spec.eval_split} split")
    (dest / "data.yaml").write_text(data_yaml(classes, splits), newline="\n")
    (dest / "annotations").mkdir()
    (dest / "annotations" / f"instances_{spec.eval_split}.json").write_text(
        json.dumps(coco_ground_truth(per_split[spec.eval_split], classes)), newline="\n"
    )
    counts = {}
    for s in splits:
        items, per_class = per_split[s], [0] * len(classes)
        for _, _, _, rows in items:
            for r in rows:
                per_class[r[0]] += 1
        counts[s] = {"images": len(items), "boxes": sum(per_class), "background_images": sum(1 for it in items if not it[3]),
                     "boxes_per_class": dict(zip(classes, per_class))}
    meta = {
        "name": spec.name, "title": spec.title, "domain": spec.domain, "classes": classes, "source": spec.source,
        "url": spec.url, "archive_sha256": spec.sha256, "licence": spec.licence, "licence_url": spec.licence_url,
        "eval_split": spec.eval_split, "splits": counts,
        "image_sizes": sorted({f"{w}x{h}" for s in splits for _, w, h, _ in per_split[s]}),
        "fixes": {k: v for k, v in fixes.items() if v}, "notes": spec.notes, "layout_sha256": layout_digest(dest),
    }
    (dest / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", newline="\n")
    return meta


def verify_layout(spec: Spec, dest: Path) -> str:
    if not (dest / "data.yaml").is_file():
        raise SystemExit(f"{dest}: no dataset there (python bench/finetune/datasets.py fetch --only {spec.name})")
    got = layout_digest(dest)
    if spec.layout_sha256 and got != spec.layout_sha256:
        raise SystemExit(f"{spec.name}: the files in {dest} have layout digest {got}, not the recorded {spec.layout_sha256}: they changed since they were laid out; lay them out again (datasets.py fetch --only {spec.name})")
    return got


def fetch(spec: Spec, root: Path, check_digest: bool = True) -> dict:
    dest, meta_path = root / spec.name, root / spec.name / "meta.json"
    if meta_path.is_file() and (dest / "data.yaml").is_file() and spec.layout_sha256:
        meta = json.loads(meta_path.read_text())
        if meta.get("layout_sha256") == spec.layout_sha256:
            if layout_digest(dest) == spec.layout_sha256:
                return meta
            print(f"{spec.name}: files in {dest} changed since they were laid out: laying it out again", file=sys.stderr)
    archive = root / "_downloads" / Path(spec.url).name
    download(spec.url, archive, spec.sha256)
    with tempfile.TemporaryDirectory(dir=root, prefix=f".{spec.name}-") as tmp:
        with zipfile.ZipFile(archive) as z:
            for info in z.infolist():
                if not str((Path(tmp) / info.filename).resolve()).startswith(str(Path(tmp).resolve())):
                    raise SystemExit(f"{archive}: unsafe path {info.filename}")
            z.extractall(tmp)
        meta = lay_out(spec, Path(tmp) / spec.archive_root if spec.archive_root else Path(tmp), dest)
    if check_digest and spec.layout_sha256 and meta["layout_sha256"] != spec.layout_sha256:
        raise SystemExit(f"{spec.name}: layout digest {meta['layout_sha256']} differs from the recorded {spec.layout_sha256}: the source files changed")
    return meta


def pick(only: str | None) -> list[Spec]:
    if not only:
        return list(SPECS.values())
    names = [n.strip() for n in only.split(",") if n.strip()]
    if unknown := [n for n in names if n not in SPECS]:
        raise SystemExit(f"unknown dataset(s) {unknown}; known: {sorted(SPECS)}")
    return [SPECS[n] for n in names]


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch", help="download, verify and lay out datasets")
    f.add_argument("--root", required=True, type=Path)
    f.add_argument("--only", help="comma-separated dataset names (default: all)")
    f.add_argument("--no-digest-check", action="store_true")
    m = sub.add_parser("meta", help="collect every dataset's meta.json into one file")
    m.add_argument("--root", required=True, type=Path)
    m.add_argument("--out", required=True, type=Path)
    args = ap.parse_args(argv)
    if args.cmd == "fetch":
        args.root.mkdir(parents=True, exist_ok=True)
        for spec in pick(args.only):
            meta = fetch(spec, args.root, check_digest=not args.no_digest_check)
            print(f"{spec.name}: " + ", ".join(f"{k} {v['images']} images / {v['boxes']} boxes" for k, v in meta["splits"].items()) + f"; digest {meta['layout_sha256']}")
    else:
        args.out.write_text(json.dumps([json.loads((args.root / s.name / "meta.json").read_text()) for s in SPECS.values()], indent=2) + "\n", newline="\n")
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
