"""Carve a seeded selection split out of a dataset's train split (the `holdout` variant)."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import random
import secrets
import shutil
import sys

sys.path[:0] = [p for p in (str(Path(__file__).resolve().parent),) if p not in sys.path]

import common  # noqa: E402
import datasets  # noqa: E402

DEFAULT_FRACTION = 0.2


def holdout_names(names: list[str], dataset: str, seed: int, fraction: float) -> set[str]:
    if not 0.0 < fraction < 1.0:
        raise ValueError(f"fraction must be in (0, 1), got {fraction}")
    order = sorted(names)
    random.Random(f"{dataset}-{seed}").shuffle(order)
    return set(order[: max(1, round(len(order) * fraction))])


def folder_name(dataset: str, seed: int) -> str:
    return f"{dataset}-ho{seed}"


def split_label(seed: int, fraction: float = DEFAULT_FRACTION) -> str:
    return f"ho{seed}" if fraction == DEFAULT_FRACTION else f"ho{seed}-f{fraction!r}"


def carve(spec: datasets.Spec, src: Path, dest_root: Path, seed: int, fraction: float = DEFAULT_FRACTION) -> dict:
    source_digest = datasets.verify_layout(spec, src)
    final = dest_root / folder_name(spec.name, seed)
    if final.exists():
        try:
            meta = json.loads((final / "meta.json").read_text())
        except (OSError, json.JSONDecodeError):
            raise SystemExit(f"{final} is not a complete hold-out carve (no readable meta.json): remove it") from None
        same = (meta.get("source_layout_sha256"), meta.get("seed"), meta.get("fraction")) == (source_digest, seed, fraction)
        if same and datasets.layout_digest(final) == meta.get("layout_sha256"):
            return meta
        raise SystemExit(f"{final} holds another hold-out (or its files changed): remove it and carve it again")
    imgs = sorted(p for p in (src / "images" / "train").iterdir() if p.suffix.lower() in datasets.IMAGE_EXTS)
    ho = holdout_names([p.name for p in imgs], spec.name, seed, fraction)
    if len(ho) >= len(imgs):
        raise SystemExit(f"{spec.name}: a hold-out of {fraction} takes all {len(imgs)} train images, leaving none to train on")
    dest = dest_root / f".{folder_name(spec.name, seed)}.partial-{os.getpid()}-{secrets.token_hex(4)}"
    classes, val, n_train = list(spec.classes), [], 0
    for img in imgs:
        split = "val" if img.name in ho else "train"
        label = src / "labels" / "train" / (img.stem + ".txt")
        common.link_or_copy(img, dest / "images" / split / img.name, copy_meta=True)
        if label.is_file():
            common.link_or_copy(label, dest / "labels" / split / label.name, copy_meta=True)
        if split == "val":
            rows, _ = datasets.parse_yolo_label(label.read_text() if label.is_file() else "", len(classes))
            val.append((img.name, *datasets.image_size(img), rows))
        else:
            n_train += 1
    (dest / "data.yaml").write_text(datasets.data_yaml(classes, ["train", "val"]), newline="\n")
    gt = datasets.coco_ground_truth(val, classes)
    (dest / "annotations").mkdir(parents=True, exist_ok=True)
    (dest / "annotations" / "instances_val.json").write_text(json.dumps(gt), newline="\n")
    meta = {
        "name": folder_name(spec.name, seed), "source": spec.name, "source_layout_sha256": source_digest,
        "seed": seed, "fraction": fraction,
        "splits": {"train": {"images": n_train}, "val": {"images": len(val), "boxes": len(gt["annotations"])}},
        "holdout": sorted(ho), "layout_sha256": datasets.layout_digest(dest),
    }
    (dest / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", newline="\n")
    try:
        os.rename(dest, final)
    except OSError:
        if not final.exists():
            raise
        shutil.rmtree(dest)
        return carve(spec, src, dest_root, seed, fraction)
    return meta


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--root", required=True, type=Path, help="folder of datasets.py fetch")
    ap.add_argument("--dest", required=True, type=Path, help="where the <name>-ho<seed> folders go")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fraction", type=float, default=DEFAULT_FRACTION)
    ap.add_argument("--only", help="comma-separated dataset names (default: all)")
    args = ap.parse_args(argv)
    for spec in datasets.pick(args.only):
        m = carve(spec, args.root / spec.name, args.dest, args.seed, args.fraction)
        s = m["splits"]
        print(f"{m['name']}: train {s['train']['images']}, hold-out {s['val']['images']} images / {s['val']['boxes']} boxes; digest {m['layout_sha256']}")


if __name__ == "__main__":
    main()
