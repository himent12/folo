"""Shared stdlib-only helpers for bench/distill/ (val2017 leakage guards, prediction IO, validation, CLI specs)."""

from __future__ import annotations

import hashlib, json, math, re, sys
from collections import defaultdict
from pathlib import Path, PurePosixPath
from typing import Any, Sequence

_BENCH = str(Path(__file__).resolve().parents[1])
if _BENCH not in sys.path:
    sys.path.insert(0, _BENCH)

from _common import IMAGE_EXTS, is_strict_int, read_json, to_finite_float  # noqa: E402,F401

INPUT_FORMATS = ("auto", "coco", "jsonl")
KNOWN_NON_PREDICTION_EVENTS = frozenset({"done", "error", "profile"})
_PATH_SPLIT_RE = re.compile(r"[/\\]+")


def split_path_parts(raw: str) -> list[str]:
    """Split a POSIX or Windows path string into non-empty components."""
    return [part for part in _PATH_SPLIT_RE.split(raw) if part]


def stem_int(name: str) -> int | None:
    """Parse an all-decimal filename stem as an integer, or return None."""
    return int(stem) if (stem := Path(name).stem).isdecimal() else None


def norm_stem(path_or_name: str) -> str:
    """Return the lowercased filename stem."""
    return Path(path_or_name).stem.lower()


def has_val2017_component(path_or_name: str | Path) -> bool:
    """Return True if any path component matches `val2017` (case-insensitive)."""
    return any(part.lower() == "val2017" for part in split_path_parts(str(path_or_name)))


def require_pillow(option: str) -> tuple[Any, Any]:
    """Import Pillow lazily for RGB pixel checks, raising a clear ValueError if absent."""
    try: from PIL import Image, ImageOps
    except ImportError as exc: raise ValueError(f"{option} requires Pillow (pip install Pillow)") from exc
    return Image, ImageOps


def _image_rgb_key(image: Any) -> str:
    rgb = image if image.mode == "RGB" else image.convert("RGB")
    return f"{rgb.width}x{rgb.height}:{hashlib.sha256(rgb.tobytes()).hexdigest()}"


def rgb_keys(path: Path, option: str = "RGB content check", *, oriented_only: bool = False) -> tuple[str, ...]:
    """Return deduplicated decoded RGB key(s): raw, plus JPEG EXIF-oriented when it differs."""
    Image, ImageOps = require_pillow(option)
    with Image.open(path) as image:
        if image.format == "JPEG" and image.getexif().get(274, 1) != 1:
            if oriented_only:
                return (_image_rgb_key(ImageOps.exif_transpose(image)),)
            raw, oriented = _image_rgb_key(image), _image_rgb_key(ImageOps.exif_transpose(image))
            return (raw,) if oriented == raw else (raw, oriented)
        return (_image_rgb_key(image),)


def rgb_key(path: Path, option: str = "RGB content check") -> str:
    """Return `WxH:<sha256>` of decoded RGB pixels after applying JPEG EXIF orientation."""
    return rgb_keys(path, option, oriented_only=True)[0]


def extract_basename(file_str: Any, label: str) -> str:
    """Validate and return the image filename component of `file_str`, raising ValueError if invalid."""
    if not isinstance(file_str, str) or not file_str.strip():
        raise ValueError(f"{label} must be a non-empty string, got {file_str!r}")
    if file_str.endswith(("/", "\\")):
        raise ValueError(f"{label} must point to an image file, not a directory: {file_str!r}")
    parts = split_path_parts(file_str)
    if not parts or not parts[-1].strip() or parts[-1] in (".", ".."):
        raise ValueError(f"{label} has no valid image filename: {file_str!r}")
    return parts[-1]


def load_forbidden_set(
    val_annotations: Path | None = None, val_images_dir: Path | None = None, forbidden_ids_path: Path | None = None,
) -> tuple[set[int], set[str]]:
    """Collect forbidden image IDs and lowercase filename stems from val2017 / blocklists."""
    ids: set[int] = set()
    stems: set[str] = set()

    def add_name(name: str) -> None:
        stems.add(norm_stem(name))
        if (sid := stem_int(name)) is not None: ids.add(sid)

    def add_image(im: dict[str, Any]) -> None:
        if im.get("id") is not None: ids.add(int(im["id"]))
        if fn := im.get("file_name"): add_name(str(fn))

    if val_annotations is not None:
        for im in read_json(val_annotations).get("images", []): add_image(im)
    if val_images_dir is not None:
        if not val_images_dir.is_dir():
            raise FileNotFoundError(f"--val-images-dir does not exist or is not a directory: {val_images_dir}")
        for p in val_images_dir.rglob("*"):
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS: add_name(p.name)
    if forbidden_ids_path is not None:
        text = forbidden_ids_path.read_text(encoding="utf-8").strip()
        if text.startswith(("[", "{")):
            raw = json.loads(text)
            for item in (raw.get("images", raw) if isinstance(raw, dict) else raw):
                if isinstance(item, dict): add_image(item)
                elif isinstance(item, int): ids.add(item)
                elif s := str(item).strip(): add_name(s)
        else:
            for line in text.splitlines():
                if (s := line.strip()) and not s.startswith("#"): add_name(s)
    return ids, stems


def is_forbidden_coco_id(img_id: int, val_ids: set[int], val_stems: set[str]) -> bool:
    """Return True if a COCO integer image ID overlaps the validation blocklist."""
    return img_id in val_ids or str(img_id) in val_stems or (img_id >= 0 and f"{img_id:012d}" in val_stems)


def is_forbidden_jsonl_image(file_str: str, basename: str, val_ids: set[int], val_stems: set[str]) -> bool:
    """Return True if a JSONL prediction path/basename overlaps the validation blocklist or val2017."""
    base_lower = basename.lower()
    stem_lower = PurePosixPath(base_lower).stem
    num_id = int(stem_lower) if (stem_lower.isascii() and stem_lower.isdigit()) else None
    return (stem_lower in val_stems or base_lower in val_stems
            or (num_id is not None and is_forbidden_coco_id(num_id, val_ids, val_stems))
            or has_val2017_component(file_str))


def detect_input_format(path: Path) -> str:
    """Inspect a prediction file and classify it as `'coco'` or `'jsonl'`."""
    with path.open("r", encoding="utf-8-sig") as handle:
        for line in handle:
            if not (s := line.strip()): continue
            if s.startswith("["): return "coco"
            if s.startswith("{"):
                try: obj = json.loads(s)
                except json.JSONDecodeError as exc: raise ValueError(f"Unrecognized or malformed prediction file {path}: {exc}") from exc
                if isinstance(obj, dict):
                    ev = obj.get("event")
                    if (isinstance(ev, str) and (ev == "prediction" or ev in KNOWN_NON_PREDICTION_EVENTS)) or (
                        ev is None and {"file", "image", "boxes"} <= obj.keys()
                    ):
                        return "jsonl"
            raise ValueError(f"Unrecognized prediction file format in {path}: expected COCO results JSON list or `folo predict --json` JSONL")
    if path.suffix.lower() == ".jsonl": return "jsonl"
    raise ValueError(f"Cannot auto-detect format of empty file {path}; pass --input-format explicitly or write '[]' for empty COCO results")


def resolve_input_format(inputs: Sequence[Path], input_format: str = "auto") -> str:
    """Resolve `'auto'`, `'coco'`, or `'jsonl'` across input files, rejecting mixed formats."""
    if input_format not in INPUT_FORMATS: raise ValueError(f"--input-format must be one of {INPUT_FORMATS}, got {input_format!r}")
    if not inputs: raise ValueError("--inputs requires at least one prediction file")
    if input_format != "auto": return input_format
    by_fmt: dict[str, list[str]] = defaultdict(list)
    for path in inputs: by_fmt[detect_input_format(path)].append(str(path))
    if len(by_fmt) > 1:
        raise ValueError(f"Mixed input formats detected across --inputs (coco: {by_fmt['coco']}, jsonl: {by_fmt['jsonl']}); all inputs must use the same format")
    return next(iter(by_fmt))


def load_jsonl_predictions(path: Path) -> list[dict[str, Any]]:
    """Load `folo predict --json` prediction records from a JSONL file."""
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8-sig") as handle:
        for line_no, line in enumerate(handle, start=1):
            if not (s := line.strip()): continue
            try: obj = json.loads(s)
            except json.JSONDecodeError as exc: raise ValueError(f"Invalid JSON in {path}:{line_no}: {exc}") from exc
            if not isinstance(obj, dict): raise ValueError(f"JSONL record at {path}:{line_no} must be a JSON object, got {type(obj).__name__}")
            ev = obj.get("event")
            if isinstance(ev, str) and ev in KNOWN_NON_PREDICTION_EVENTS: continue
            if ev is not None and ev != "prediction": raise ValueError(f"Unsupported JSONL event {ev!r} at {path}:{line_no}")
            records.append(obj)
    return records


def require_dict_keys(obj: Any, keys: tuple[str, ...], label: str) -> dict[str, Any]:
    """Validate `obj` is a dict containing every key in `keys`, raising ValueError otherwise."""
    if not isinstance(obj, dict): raise ValueError(f"{label} must be a dict, got {type(obj).__name__}")
    for key in keys:
        if key not in obj: raise ValueError(f"{label} missing required key {key!r}")
    return obj


def box_number(value: Any, field: str, model: int, index: int, box: int | None = None) -> float:
    """Convert a detection coordinate/score field to a finite float, raising ValueError on invalid input."""
    if type(value) is float and math.isfinite(value): return value
    if type(value) is int: return float(value)
    return to_finite_float(value, f"model[{model}].{'det[' + str(index) + ']' if box is None else f'record[{index}].box[{box}]'}.{field}")


def raise_val_leakage(n_images: int, sample: str, n_boxes: int | None = None) -> None:
    """Raise a standardized ValueError describing detected val2017 leakage."""
    what = f"{n_images} image(s) ({n_boxes} box(es))" if n_boxes is not None else f"{n_images} unlabeled image(s)"
    raise ValueError(f"val2017 leakage detected: {what} overlap with validation set (e.g. {sample}). Remove them or pass --exclude-val.")


def check_unit_float(value: Any, label: str, *, low_open: bool = False) -> float:
    """Validate a non-bool finite float in `[0, 1]` (or `(0, 1]` when `low_open=True`)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{label} must be finite in {'(0, 1]' if low_open else '[0, 1]'}, got {value!r}")
    out = float(value)
    if not (0.0 < out <= 1.0 if low_open else 0.0 <= out <= 1.0):
        raise ValueError(f"{label} must be finite in {'(0, 1]' if low_open else '[0, 1]'}, got {value!r}")
    return out


_EXPORT_OPTIONS = {
    "--format": ({"choices": ("yolo", "coco"), "default": "yolo"}, "output dataset format"),
    "--min-conf": ({"type": float, "default": 0.45}, "minimum box confidence in [0, 1]"),
    "--min-active-conf": ({"type": float, "default": None}, "optional active-box confidence threshold >= --min-conf (requires --soft-scores; drops unlabeled images without any active box unless --keep-empty, keeping boxes in [min-conf, min-active-conf) as ignore masks for loss.pseudo_ignore_below)"),
    "--per-class-conf": ({"type": Path, "default": None}, "optional per-class threshold JSON (`folo val --save-thresholds` or `{class: conf}`)"),
    "--class-topk": ({"type": int, "default": None}, "keep at most top-K boxes per class per image after confidence filtering"),
    "--max-det-per-image": ({"type": int, "default": 100}, "maximum total boxes per pseudo-labeled image (default: 100)"),
    "--soft-scores": ({"action": "store_true"}, "write YOLO confidence scores to soft_scores.jsonl sidecar (keeping 5-col .txt) or COCO `score` field"),
    "--train-annotations": ({"type": Path, "default": None}, "optional COCO instances_train2017.json to merge with pseudo-labeled images"),
    "--train-images-dir": ({"type": Path, "default": None}, "folder containing real train2017 JPEGs (paired with --train-annotations)"),
    "--val-annotations": ({"type": Path, "default": None}, "COCO instances_val2017.json for mandatory zero-leakage validation check"),
    "--val-images-dir": ({"type": Path, "default": None}, "folder of validation images for zero-leakage check"),
    "--exclude-val": ({"action": "store_true"}, "drop any unlabeled images overlapping with val instead of aborting"),
    "--allow-no-val-guard": ({"action": "store_true"}, "explicitly bypass the requirement for at least one non-empty validation leakage reference"),
    "--overwrite": ({"action": "store_true"}, "clear and replace generated output inside a non-empty --output directory"),
    "--link-mode": ({"choices": ("auto", "hardlink", "symlink", "copy", "none"), "default": "auto"}, "how to place images into output/images/train (default: auto = hardlink -> symlink -> copy)"),
}


def export_arg(flag: str, help_text: str | None = None) -> tuple[str, dict[str, Any]]:
    """Build an argparse `(flag, kwargs)` pair from shared pseudo-label export option defaults."""
    opts, default_help = _EXPORT_OPTIONS[flag]
    return flag, {**opts, "help": default_help if help_text is None else help_text}


def export_args(flags: Sequence[str] | None = None, help_overrides: dict[str, str] | None = None) -> tuple[tuple[str, dict[str, Any]], ...]:
    """Build a tuple of argparse `(flag, kwargs)` specs for the requested shared export options."""
    overrides = help_overrides or {}
    return tuple(export_arg(f, overrides.get(f)) for f in (_EXPORT_OPTIONS if flags is None else flags))
