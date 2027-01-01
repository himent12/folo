"""Shared COCO vocabulary, Objects365 image inventory and fail-closed teacher holdouts."""

from __future__ import annotations

import sys
from collections import defaultdict
from itertools import takewhile
from pathlib import Path, PureWindowsPath

_HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(p) for p in (_HERE, _HERE.parent) if str(p) not in sys.path]

from _common import add_args, sha256_file  # noqa: E402
from _shared import (  # noqa: E402,F401
    IMAGE_EXTS, extract_basename, is_strict_int, read_json, require_pillow, rgb_keys, split_path_parts, stem_int,
)

# instances_val2017.json, sorted by sparse category ID. FOLO JSONL uses the dense index.
COCO_NAMES = (
    "person|bicycle|car|motorcycle|airplane|bus|train|truck|boat|traffic light|fire hydrant|"
    "stop sign|parking meter|bench|bird|cat|dog|horse|sheep|cow|elephant|bear|zebra|giraffe|"
    "backpack|umbrella|handbag|tie|suitcase|frisbee|skis|snowboard|sports ball|kite|baseball bat|"
    "baseball glove|skateboard|surfboard|tennis racket|bottle|wine glass|cup|fork|knife|spoon|bowl|"
    "banana|apple|sandwich|orange|broccoli|carrot|hot dog|pizza|donut|cake|chair|couch|potted plant|"
    "bed|dining table|toilet|tv|laptop|mouse|remote|keyboard|cell phone|microwave|oven|toaster|sink|"
    "refrigerator|book|clock|vase|scissors|teddy bear|hair drier|toothbrush"
).split("|")
COCO_IDS = [i for i in range(1, 91) if i not in {12, 26, 29, 30, 45, 66, 68, 69, 71, 83}]
COCO_CATEGORIES = [dict(id=i, name=n) for i, n in zip(COCO_IDS, COCO_NAMES, strict=True)]
VAL_COUNT, DEV_COUNT = 5000, 1024

# MMDetection's objv2_ignore_list. The prefix varies with the extraction layout.
KNOWN_MISSING_OBJ365 = {
    ("patch16", "objects365_v2_00908726.jpg"),
    ("patch6", "objects365_v1_00320532.jpg"),
    ("patch6", "objects365_v1_00320534.jpg"),
}

_SOURCE_ARGS = (
    *((f, {"required": True, "type": Path}) for f in ("--annotations", "--images-root", "--val-ann", "--dev-ann", "--output")),
    ("--exclude-holdouts", {"action": "store_true", "help": "Drop overlapping source images explicitly. Malformed manifests still abort."}),
    ("--dedup", {"choices": ("sha256", "rgb", "dhash"), "help": (
        "Compare holdout image content: exact file bytes (sha256), exact decoded raw and JPEG-oriented RGB pixels "
        "(rgb, requires Pillow; recommended for re-encoded or re-tagged copies), or 64-bit perceptual dHash (dhash, requires Pillow)."
    )}),
    ("--val-root", {"type": Path}),
    ("--dev-root", {"type": Path}),
)


def add_source_args(parser):
    return add_args(parser, _SOURCE_ARGS)


def rows(path, key):
    """Stream full Objects365 files with ijson. Small shards also work with the standard library."""
    try:
        import ijson
    except ImportError:
        if path.stat().st_size > 128 * 1024**2:
            raise ValueError("install ijson to stream large Objects365 annotations") from None
        values = read_json(path)[key]
        if not isinstance(values, list):
            raise ValueError(f"{path}: expected {key} array")
        yield from values
    else:
        with path.open("rb") as f:
            events = ijson.parse(f, use_float=True)
            for prefix, event, _ in events:
                if prefix == key and event == "start_array":
                    # Don't parse a following 30-million-row annotations array just to read images.
                    yield from ijson.items(takewhile(lambda e: e[:2] != (key, "end_array"), events), key + ".item")
                    return
        raise ValueError(f"{path}: missing {key} array")


def checked_id(value):
    if not is_strict_int(value) or value < 0:
        raise ValueError(f"invalid ID {value!r}")
    return value


def checked_coco_class(box, label: str = "box") -> int:
    cls = checked_id(box["class"])
    if cls >= len(COCO_NAMES) or box.get("name", COCO_NAMES[cls]) != COCO_NAMES[cls]:
        raise ValueError(f"invalid COCO class/name in {label}: {box}")
    return cls


def image_path(root, name):
    path = PureWindowsPath(name)
    if path.anchor or ".." in path.parts or path.suffix.lower() not in IMAGE_EXTS:
        raise ValueError(f"invalid image path {name!r}")
    file = root.joinpath(*path.parts).resolve(strict=True)
    if not file.is_relative_to(root.resolve()) or not file.is_file():
        raise ValueError(f"expected an image under {root}: {name}")
    return file


def dhash(path):
    from PIL import Image, ImageOps
    with Image.open(path) as image:
        pixels = ImageOps.exif_transpose(image).convert("L").resize((9, 8), Image.Resampling.LANCZOS).load()
        return sum((pixels[x, y] > pixels[x + 1, y]) << (8 * y + x) for y in range(8) for x in range(8))


def bands(value):
    # At most four changed bits leave at least one of five disjoint bands identical.
    for shift in range(0, 64, 13):
        yield shift, (value >> shift) & 8191


class Holdouts:
    def __init__(self, args):
        if args.output.resolve() in {p.resolve() for p in (args.annotations, args.val_ann, args.dev_ann)}:
            raise ValueError("output would replace a source or holdout manifest")
        self.ids, self.stems, self.hashes, self.rgb_hashes, self.near, self.mode = set(), set(), set(), set(), defaultdict(set), args.dedup
        if self.mode and not (args.val_root and args.dev_root):
            raise ValueError("--dedup needs both --val-root and --dev-root")
        if not self.mode and (args.val_root or args.dev_root):
            raise ValueError("holdout roots require --dedup")
        if self.mode == "rgb":
            require_pillow("--dedup rgb")
        for manifest, root, count in ((args.val_ann, args.val_root, VAL_COUNT), (args.dev_ann, args.dev_root, DEV_COUNT)):
            data = read_json(manifest)
            images = data.get("images") if isinstance(data, dict) else None
            if not isinstance(images, list) or len(images) != count:
                raise ValueError(f"{manifest}: expected {count} holdout images")
            ids, stems = set(), set()
            for im in images:
                if not isinstance(im, dict):
                    raise ValueError(f"{manifest}: invalid holdout entry")
                ids.add(checked_id(im.get("id")))
                name = extract_basename(im.get("file_name"), "holdout filename")
                if Path(name).suffix.lower() not in IMAGE_EXTS:
                    raise ValueError(f"invalid holdout filename {name!r}")
                stems.add(Path(name).stem.casefold())
                if (number := stem_int(name)) is not None:
                    self.ids.add(number)
                if self.mode:
                    file = image_path(root, im["file_name"])
                    if self.mode == "rgb":
                        self.rgb_hashes.update(rgb_keys(file, "--dedup rgb"))
                    else:
                        self.hashes.add(sha256_file(file))
                        if self.mode == "dhash":
                            value = dhash(file)
                            for key in bands(value):
                                self.near[key].add(value)
            if len(ids) != count or len(stems) != count:
                raise ValueError(f"{manifest}: duplicate holdout ID or filename")
            self.ids.update(ids); self.stems.update(stems)

    def blocked(self, name, image_id=None):
        base = extract_basename(name, "image filename")
        return (image_id in self.ids or Path(base).stem.casefold() in self.stems or stem_int(base) in self.ids
                or any(p.casefold() in {"val2017", "dev1024"} for p in split_path_parts(name)))

    def duplicate(self, file):
        if not self.mode: return False
        if self.mode == "rgb": return any(key in self.rgb_hashes for key in rgb_keys(file, "--dedup rgb"))
        if sha256_file(file) in self.hashes: return True
        if self.mode == "dhash":
            h = dhash(file)
            return any((h ^ other).bit_count() <= 4 for k in bands(h) for other in self.near.get(k, ()))
        return False


def source_images(args, guard, excluded, stats):
    """Use the annotation ID even when filenames are non-numeric. Require unique WBF keys."""
    seen, names = set(), set()
    stats["excluded"] = stats["skipped_known_missing"] = 0
    for im in rows(args.annotations, "images"):
        iid, name = checked_id(im.get("id")), im.get("file_name")
        key = extract_basename(name, "file_name").casefold()
        if iid in seen or key in names:
            raise ValueError(f"duplicate image ID or basename: {iid} {name}")
        seen.add(iid); names.add(key)
        if any(not is_strict_int(im.get(k)) or im[k] <= 0 for k in ("width", "height")):
            raise ValueError(f"invalid dimensions: {name}")
        if guard.blocked(name, iid):
            blocked = True
        else:
            try:
                file = image_path(args.images_root, name)
            except FileNotFoundError:
                if PureWindowsPath(name).parts[-2:] not in KNOWN_MISSING_OBJ365: raise
                excluded.add(iid); stats["skipped_known_missing"] += 1; continue
            blocked = guard.blocked(str(file)) or guard.duplicate(file)
        if blocked:
            if not args.exclude_holdouts:
                raise ValueError(f"holdout leakage: {iid} {name}")
            excluded.add(iid); stats["excluded"] += 1; continue
        yield key, file, dict(id=iid, file_name=PureWindowsPath(name).as_posix(), width=im["width"], height=im["height"])
    if len(seen) == len(excluded):
        raise ValueError("no eligible source images")
