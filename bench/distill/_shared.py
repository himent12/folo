"""Shared stdlib-only helpers for bench/distill/ (val2017 leakage guards, prediction IO, validation, CLI specs)."""

from __future__ import annotations

import json, math, re, sys
from collections import defaultdict
from pathlib import Path, PurePosixPath
from typing import Any, Sequence

_BENCH = str(Path(__file__).resolve().parents[1])
if _BENCH not in sys.path:
    sys.path.insert(0, _BENCH)

from _common import IMAGE_EXTS, is_strict_int, read_json, to_finite_float  # noqa: E402

INPUT_FORMATS = ("auto", "coco", "jsonl")
KNOWN_NON_PREDICTION_EVENTS = frozenset({"done", "error", "profile"})
_PATH_SPLIT_RE = re.compile(r"[/\\]+")


def split_path_parts(raw: str) -> list[str]:
    """Split a POSIX or Windows path string into non-empty path components."""
    return [part for part in _PATH_SPLIT_RE.split(raw) if part]


def stem_int(name: str) -> int | None:
    """Return integer image id if `Path(name).stem` consists of ASCII digits, else None."""
    stem = Path(name).stem
    return int(stem) if (stem.isascii() and stem.isdigit()) else None


def norm_stem(path_or_name: str) -> str:
    """Lowercase filename stem of `path_or_name`."""
    return Path(path_or_name).stem.lower()


def has_val2017_component(path_or_name: str | Path) -> bool:
    """Return True if any POSIX/Windows path component equals `'val2017'` (case-insensitive)."""
    return any(part.lower() == "val2017" for part in split_path_parts(str(path_or_name)))


def extract_basename(file_str: Any, label: str) -> str:
    """Validate a prediction `file` string and return its final filename component."""
    if not isinstance(file_str, str) or not file_str.strip():
        raise ValueError(f"{label} must be a non-empty string, got {file_str!r}")
    if file_str.endswith(("/", "\\")):
        raise ValueError(f"{label} must point to an image file, not a directory: {file_str!r}")
    parts = split_path_parts(file_str)
    if not parts or not parts[-1].strip() or parts[-1] in (".", ".."):
        raise ValueError(f"{label} has no valid image filename: {file_str!r}")
    return parts[-1]


def load_forbidden_set(
    val_annotations: Path | None = None,
    val_images_dir: Path | None = None,
    forbidden_ids_path: Path | None = None,
) -> tuple[set[int], set[str]]:
    """Collect forbidden image IDs and lowercase filename stems from val2017 / blocklists."""
    ids: set[int] = set()
    stems: set[str] = set()

    def add_name(name: str) -> None:
        stems.add(norm_stem(name))
        if (sid := stem_int(name)) is not None:
            ids.add(sid)

    def add_image(im: dict[str, Any]) -> None:
        if im.get("id") is not None:
            ids.add(int(im["id"]))
        if fn := im.get("file_name"):
            add_name(str(fn))

    if val_annotations is not None:
        for im in read_json(val_annotations).get("images", []):
            add_image(im)
    if val_images_dir is not None:
        if not val_images_dir.is_dir():
            raise FileNotFoundError(f"--val-images-dir does not exist or is not a directory: {val_images_dir}")
        for p in val_images_dir.rglob("*"):
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
                add_name(p.name)
    if forbidden_ids_path is not None:
        text = forbidden_ids_path.read_text(encoding="utf-8").strip()
        if text.startswith(("[", "{")):
            raw = json.loads(text)
            for item in (raw.get("images", raw) if isinstance(raw, dict) else raw):
                if isinstance(item, dict):
                    add_image(item)
                elif isinstance(item, int):
                    ids.add(item)
                elif s := str(item).strip():
                    add_name(s)
        else:
            for line in text.splitlines():
                if (s := line.strip()) and not s.startswith("#"):
                    add_name(s)
    return ids, stems


def is_forbidden_coco_id(img_id: int, val_ids: set[int], val_stems: set[str]) -> bool:
    """Return True if integer COCO `img_id` matches forbidden IDs or zero-padded stems."""
    return (
        img_id in val_ids
        or str(img_id) in val_stems
        or (img_id >= 0 and f"{img_id:012d}" in val_stems)
    )


def is_forbidden_jsonl_image(file_str: str, basename: str, val_ids: set[int], val_stems: set[str]) -> bool:
    """Return True if a JSONL prediction path/basename overlaps forbidden val2017 references."""
    base_lower = basename.lower()
    stem_lower = PurePosixPath(base_lower).stem
    num_id = int(stem_lower) if (stem_lower.isascii() and stem_lower.isdigit()) else None
    if stem_lower in val_stems or base_lower in val_stems:
        return True
    if num_id is not None and is_forbidden_coco_id(num_id, val_ids, val_stems):
        return True
    return has_val2017_component(file_str)


def detect_input_format(path: Path) -> str:
    """Inspect a prediction file and classify it as `'coco'` or `'jsonl'`."""
    with path.open("r", encoding="utf-8-sig") as handle:
        for line in handle:
            if not (s := line.strip()):
                continue
            if s.startswith("["):
                return "coco"
            if s.startswith("{"):
                try:
                    obj = json.loads(s)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Unrecognized or malformed prediction file {path}: {exc}") from exc
                if isinstance(obj, dict):
                    ev = obj.get("event")
                    if isinstance(ev, str) and (ev == "prediction" or ev in KNOWN_NON_PREDICTION_EVENTS):
                        return "jsonl"
                    if ev is None and {"file", "image", "boxes"} <= obj.keys():
                        return "jsonl"
            raise ValueError(
                f"Unrecognized prediction file format in {path}: "
                f"expected COCO results JSON list or `folo predict --json` JSONL"
            )
    if path.suffix.lower() == ".jsonl":
        return "jsonl"
    raise ValueError(
        f"Cannot auto-detect format of empty file {path}; "
        f"pass --input-format explicitly or write '[]' for empty COCO results"
    )


def resolve_input_format(inputs: Sequence[Path], input_format: str = "auto") -> str:
    """Resolve `'auto'`, `'coco'`, or `'jsonl'` across input files, rejecting mixed formats."""
    if input_format not in INPUT_FORMATS:
        raise ValueError(f"--input-format must be one of {INPUT_FORMATS}, got {input_format!r}")
    if not inputs:
        raise ValueError("--inputs requires at least one prediction file")
    if input_format != "auto":
        return input_format
    by_fmt: dict[str, list[str]] = defaultdict(list)
    for path in inputs:
        by_fmt[detect_input_format(path)].append(str(path))
    if len(by_fmt) > 1:
        raise ValueError(
            f"Mixed input formats detected across --inputs "
            f"(coco: {by_fmt['coco']}, jsonl: {by_fmt['jsonl']}); all inputs must use the same format"
        )
    return next(iter(by_fmt))


def load_jsonl_predictions(path: Path) -> list[dict[str, Any]]:
    """Load `folo predict --json` prediction records from a JSONL file."""
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8-sig") as handle:
        for line_no, line in enumerate(handle, start=1):
            if not (s := line.strip()):
                continue
            try:
                obj = json.loads(s)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON in {path}:{line_no}: {exc}") from exc
            if not isinstance(obj, dict):
                raise ValueError(f"JSONL record at {path}:{line_no} must be a JSON object, got {type(obj).__name__}")
            ev = obj.get("event")
            if isinstance(ev, str) and ev in KNOWN_NON_PREDICTION_EVENTS:
                continue
            if ev is not None and ev != "prediction":
                raise ValueError(f"Unsupported JSONL event {ev!r} at {path}:{line_no}")
            records.append(obj)
    return records


def require_dict_keys(obj: Any, keys: tuple[str, ...], label: str) -> dict[str, Any]:
    """Validate `obj` is a dict containing all `keys`."""
    if not isinstance(obj, dict):
        raise ValueError(f"{label} must be a dict, got {type(obj).__name__}")
    for key in keys:
        if key not in obj:
            raise ValueError(f"{label} missing required key {key!r}")
    return obj


def validate_score(raw: Any, label: str, err_prefix: str) -> float:
    """Validate a finite confidence score in `[0.0, 1.0]`."""
    score = to_finite_float(raw, label)
    if score < 0.0 or score > 1.0:
        raise ValueError(f"{err_prefix} score must be in [0, 1], got {score}")
    return score


def validate_dims_finite(bw: float, bh: float, err_msg: str) -> None:
    """Ensure finite box widths/heights and area without float64 overflow."""
    if not (math.isfinite(bw) and math.isfinite(bh) and math.isfinite(bw * bh)):
        raise ValueError(err_msg)


def raise_val_leakage(n_images: int, sample: str, n_boxes: int | None = None) -> None:
    """Raise a standardized fail-closed val2017 leakage error."""
    if n_boxes is not None:
        raise ValueError(
            f"val2017 leakage detected: {n_images} image(s) ({n_boxes} box(es)) overlap with "
            f"validation set (e.g. {sample}). Remove them or pass --exclude-val."
        )
    raise ValueError(
        f"val2017 leakage detected: {n_images} unlabeled image(s) overlap with validation set "
        f"(e.g. {sample}). Remove them or pass --exclude-val."
    )


VAL_GUARD_ARGS = (
    ("--val-annotations", {"type": Path, "default": None, "help": "COCO instances_val2017.json for validation leakage guard"}),
    ("--val-images-dir", {"type": Path, "default": None, "help": "folder of validation images for leakage guard"}),
    ("--forbidden-ids", {"type": Path, "default": None, "help": "optional text/JSON blocklist of forbidden image IDs or filenames"}),
    ("--exclude-val", {"action": "store_true", "help": "drop items overlapping with validation set instead of aborting"}),
)

DATASET_EXPORT_ARGS = (
    ("--format", {"choices": ("yolo", "coco"), "default": "yolo", "help": "output dataset format"}),
    ("--min-conf", {"type": float, "default": 0.45, "help": "minimum box confidence in [0, 1]"}),
    ("--per-class-conf", {"type": Path, "default": None, "help": "optional per-class threshold JSON (`folo val --save-thresholds` or `{class: conf}`)"}),
    ("--class-topk", {"type": int, "default": None, "help": "keep at most top-K boxes per class per image after confidence filtering"}),
    ("--max-det-per-image", {"type": int, "default": 100, "help": "maximum total boxes per pseudo-labeled image (default: 100)"}),
    ("--soft-scores", {"action": "store_true", "help": "write YOLO confidence scores to soft_scores.jsonl sidecar (keeping 5-col .txt) or COCO `score` field"}),
    ("--train-annotations", {"type": Path, "default": None, "help": "optional COCO instances_train2017.json to merge with pseudo-labeled images"}),
    ("--train-images-dir", {"type": Path, "default": None, "help": "folder containing real train2017 JPEGs (paired with --train-annotations)"}),
    ("--val-annotations", {"type": Path, "default": None, "help": "COCO instances_val2017.json for mandatory zero-leakage validation check"}),
    ("--val-images-dir", {"type": Path, "default": None, "help": "folder of validation images for zero-leakage check"}),
    ("--exclude-val", {"action": "store_true", "help": "drop any unlabeled images overlapping with val instead of aborting"}),
    ("--allow-no-val-guard", {"action": "store_true", "help": "explicitly bypass the requirement for at least one non-empty validation leakage reference"}),
    ("--overwrite", {"action": "store_true", "help": "clear and replace generated output inside a non-empty output directory"}),
    ("--link-mode", {"choices": ("auto", "hardlink", "symlink", "copy", "none"), "default": "auto", "help": "how to place images into output/images/train (default: auto = hardlink -> symlink -> copy)"}),
)
