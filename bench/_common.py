"""Shared stdlib-only helpers for bench/ harnesses (baselines, distill, finetune, fusion, learn, lut, motion, parity, sizing, trainer)."""

from __future__ import annotations

import argparse, contextlib, hashlib, io, json, math, os, shutil, statistics, sys, tempfile
from pathlib import Path

STAT_NAMES = ["AP", "AP50", "AP75", "AP_S", "AP_M", "AP_L", "AR1", "AR10", "AR100", "AR_S", "AR_M", "AR_L"]
IMAGE_EXTS = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"})


def add_args(ap: argparse.ArgumentParser, spec) -> argparse.ArgumentParser:
    """Register a sequence of `(flag_or_tuple, kwargs_dict)` or bare flag strings on `ap`."""
    for item in spec:
        flags, opt = (item, {}) if isinstance(item, str) else item
        ap.add_argument(*(flags if isinstance(flags, tuple) else (flags,)), **opt)
    return ap


def cli(spec, desc: str | None = None, argv: list[str] | None = None, *, raw: bool = False):
    """Build an ArgumentParser from `spec` and parse `argv`."""
    kw = {"formatter_class": argparse.RawDescriptionHelpFormatter} if raw else {}
    return add_args(argparse.ArgumentParser(description=desc, **kw), spec).parse_args(argv)


def set_single_thread_blas() -> None:
    """Pin BLAS/OpenMP thread counts to 1 before importing NumPy for reproducible fits."""
    for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[k] = "1"


def isolate_ultralytics(work_dir: Path) -> None:
    """Confine Ultralytics config, weights, datasets and runs to `work_dir` and disable telemetry/integrations."""
    assert "ultralytics" not in sys.modules, "isolate_ultralytics() must run before ultralytics is imported"
    os.environ["YOLO_CONFIG_DIR"] = str(work_dir / "ultralytics-config")
    import ultralytics.utils as uu
    from ultralytics.utils import SETTINGS

    for k, v in {
        "weights_dir": str(work_dir / "weights"), "runs_dir": str(work_dir / "runs"),
        "datasets_dir": str(work_dir / "datasets"),
        **dict.fromkeys(("sync", "clearml", "comet", "dvc", "mlflow", "raytune", "tensorboard", "wandb"), False),
    }.items():
        dict.__setitem__(SETTINGS, k, v)
    uu.WEIGHTS_DIR, uu.RUNS_DIR = work_dir / "weights", work_dir / "runs"
    try:
        from ultralytics.utils.events import events
        events.enabled = False
    except Exception:
        pass


def sha256_file(path: str | Path) -> str:
    """Compute the lowercase hex SHA-256 digest of a file using streaming reads (Python 3.10+)."""
    with Path(path).open("rb") as f:
        if hasattr(hashlib, "file_digest"):
            return hashlib.file_digest(f, "sha256").hexdigest()
        h = hashlib.sha256()
        while chunk := f.read(1 << 20):
            h.update(chunk)
        return h.hexdigest()


def is_strict_int(value) -> bool:
    """Return True iff `value` is an `int` and not a `bool`."""
    return isinstance(value, int) and not isinstance(value, bool)


def to_finite_float(value, label: str) -> float:
    """Convert a non-bool number to a finite `float`, raising `ValueError` otherwise."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a finite number, got {value!r}")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{label} must be finite, got {value!r}")
    return out


def md_table(head: list[str], rows: list[list], align: str | None = None) -> str:
    """Format a GitHub-flavored Markdown table."""
    sep = ["---:" if a == "r" else "---" for a in (align or "l" * len(head))]
    return "\n".join(
        ["| " + " | ".join(head) + " |", "|" + "|".join(sep) + "|"]
        + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    )


def replace_between_markers(doc_path: Path | str, begin: str, end: str, body: str) -> None:
    """Replace the text strictly between `begin` and `end` HTML comment markers in `doc_path`."""
    p = Path(doc_path)
    s = p.read_text(encoding="utf-8")
    a, b = s.find(begin), s.find(end)
    if a < 0 or b < a:
        raise SystemExit(f"{p}: markers {begin} / {end} not found")
    p.write_text(s[: a + len(begin)] + "\n" + body + s[b:], encoding="utf-8", newline="\n")


def read_text_auto(path: str | Path) -> str:
    """Read a text file, auto-detecting UTF-16 BOM (PowerShell redirection) vs UTF-8-SIG."""
    raw = Path(path).read_bytes()
    return raw.decode("utf-16" if raw.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8-sig")


def read_json(path: str | Path, *, encoding: str = "utf-8"):
    """Load and return a JSON document from `path`."""
    return json.loads(Path(path).read_text(encoding=encoding))


def load_json_arg(arg: str):
    """Parse `arg` as a JSON file path if it exists on disk, else as an inline JSON literal."""
    return read_json(arg) if os.path.exists(arg) else json.loads(arg)


def write_json(path: str | Path, obj, *, indent: int | None = None, separators=None, allow_nan: bool = True, trailing_nl: bool = False) -> None:
    """Write a JSON document to `path`, creating parent directories as needed."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, indent=indent, separators=separators, allow_nan=allow_nan)
        if trailing_nl:
            f.write("\n")


def write_jsonl_atomic(path: str | Path, records, *, separators=(",", ":"), allow_nan: bool = False, fsync: bool = True, replace=None) -> None:
    """Write newline-delimited JSON records atomically via a unique temp file in `path.parent`."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(p.parent), prefix=f".{p.name}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    handle = None
    try:
        handle = os.fdopen(fd, "w", encoding="utf-8", newline="\n")
        with handle:
            for rec in records:
                handle.write(json.dumps(rec, separators=separators, allow_nan=allow_nan) + "\n")
            if fsync:
                handle.flush()
                os.fsync(handle.fileno())
        (os.replace if replace is None else replace)(tmp_path, p)
    except BaseException:
        if handle is None:
            with contextlib.suppress(OSError):
                os.close(fd)
        with contextlib.suppress(OSError):
            tmp_path.unlink(missing_ok=True)
        raise


def write_json_atomic(path: str | Path, obj, *, indent: int | None = None, separators=None, allow_nan: bool = True,
                      trailing_nl: bool = False, fsync: bool = False, chmod: int | None = None, replace=None) -> None:
    """Write one JSON document atomically via a unique temp file in `path.parent`."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(p.parent), prefix=f".{p.name}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    handle = None
    try:
        handle = os.fdopen(fd, "w", encoding="utf-8", newline="\n")
        with handle:
            json.dump(obj, handle, indent=indent, separators=separators, allow_nan=allow_nan)
            if trailing_nl:
                handle.write("\n")
            if fsync:
                handle.flush()
                os.fsync(handle.fileno())
        if chmod is not None:
            os.chmod(tmp_name, chmod)
        (os.replace if replace is None else replace)(tmp_name, p)
    except BaseException:
        if handle is None:
            with contextlib.suppress(OSError):
                os.close(fd)
        with contextlib.suppress(OSError):
            tmp_path.unlink(missing_ok=True)
        raise


def read_jsonl(path: str | Path) -> list[dict]:
    """Read all non-empty JSON lines from `path`."""
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def acquire_file_lock(fh, *, ensure_byte: bool = True) -> None:
    """Acquire a non-blocking exclusive OS lock on open binary file `fh` (auto-released on crash)."""
    if os.name == "nt":
        import msvcrt

        fh.seek(0)
        if ensure_byte and os.fstat(fh.fileno()).st_size == 0:
            fh.write(b"\x00")
            fh.flush()
            fh.seek(0)
        try:
            msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as exc:
            raise BlockingIOError("file lock already held") from exc
    else:
        import fcntl

        fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)


def release_file_lock(fh) -> None:
    """Release an OS lock acquired by `acquire_file_lock` (best-effort, ignores OSError)."""
    try:
        if os.name == "nt":
            import msvcrt

            fh.seek(0)
            msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
    except OSError:
        pass


def link_or_copy(src: str | Path, dst: str | Path, *, copy_meta: bool = False, mode: str = "auto",
                 allow_symlink: bool = False) -> None:
    """Place `src` at `dst` via hardlink/symlink/copy according to `mode` (`auto`, `hardlink`, `symlink`, `copy`, `none`)."""
    if mode == "none":
        return
    dst_p = Path(dst)
    if dst_p.exists() or (allow_symlink and dst_p.is_symlink()):
        return
    dst_p.parent.mkdir(parents=True, exist_ok=True)
    copier = shutil.copy2 if copy_meta else shutil.copyfile
    src_p = Path(src).resolve() if (mode != "auto" or allow_symlink) else src
    if mode == "copy":
        copier(src_p, dst_p)
    elif mode == "hardlink":
        os.link(src_p, dst_p)
    elif mode == "symlink":
        os.symlink(src_p, dst_p)
    elif mode == "auto" and not allow_symlink:
        try:
            os.link(src_p, dst_p)
        except OSError:
            # Proxy datasets expose the final copy error, including its errno and filename.
            copier(src_p, dst_p)
    elif mode == "auto":
        for fn in (os.link, os.symlink, copier):
            try:
                fn(src_p, dst_p)
                return
            except OSError:
                continue
        raise OSError(f"Failed to link or copy {src_p} -> {dst_p}")
    else:
        raise ValueError(f"Unsupported link mode: {mode}")


def chunks(n: int, size: int) -> list[tuple[int, int]]:
    """Split `range(n)` into `(lo, hi)` slices of length at most `size`."""
    return [(lo, min(lo + size, n)) for lo in range(0, n, size)]


def fmt_ap_line(label: str, s, width: int = 0, suffix: str = "") -> str:
    """Format a compact one-line COCO AP summary."""
    vals = [s[k] for k in STAT_NAMES[:6]] if isinstance(s, dict) else s[:6]
    head = f"{label:<{width}} " if width else f"{label} "
    return f"{head}AP {vals[0]:.4f} AP50 {vals[1]:.4f} AP75 {vals[2]:.4f} S {vals[3]:.4f} M {vals[4]:.4f} L {vals[5]:.4f}{suffix}"


def format_yolo_line(cls_id: int, x1: float, y1: float, x2: float, y2: float, width: int, height: int) -> str:
    """Format one 5-column YOLO label line (`class cx cy w h`) from xyxy pixel coordinates."""
    fw, fh = float(width), float(height)
    return f"{cls_id} {(x1 + x2) * 0.5 / fw:.6f} {(y1 + y2) * 0.5 / fh:.6f} {(x2 - x1) / fw:.6f} {(y2 - y1) / fh:.6f}"


def coco_categories_map(categories: list[dict], *, numeric: bool = False):
    """Keep the source ID type and ordering unless building a numeric pseudo-label map."""
    def category_id(category):
        value = category["id"]
        return int(value) if numeric else value

    ordered = sorted(categories, key=category_id)
    by_index = {i: category_id(cat) for i, cat in enumerate(ordered)}
    return ordered, {cat: i for i, cat in by_index.items()}, by_index


def load_coco_truths(gt_path: str | Path, *, include_crowd: bool = False, include_area: bool = False):
    """Load COCO annotations indexed by image id as `(x1, y1, x2, y2, cls[, crowd][, area])` tuples."""
    g = read_json(gt_path)
    _, cls_of, _ = coco_categories_map(g["categories"])
    id_of = {im["file_name"]: im["id"] for im in g["images"]}
    by: dict[int, list] = {}
    for a in g["annotations"]:
        crowd = a.get("iscrowd", 0)
        if crowd and not include_crowd:
            continue
        x, y, w, h = a["bbox"]
        row = (x, y, x + w, y + h, cls_of[a["category_id"]])
        if include_crowd:
            row = (*row, crowd)
        if include_area:
            row = (*row, a["area"])
        by.setdefault(a["image_id"], []).append(row)
    return g, id_of, by


def write_coco_subset(gt: dict, chosen: list[dict], out_dir: str | Path, name: str) -> dict:
    """Write a COCO subset JSON and sorted filename list for `chosen` images."""
    ids = {im["id"] for im in chosen}
    sub = {"info": gt.get("info", {}), "licenses": gt.get("licenses", []), "images": chosen,
           "annotations": [an for an in gt["annotations"] if an["image_id"] in ids], "categories": gt["categories"]}
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{name}.txt").write_text("".join(im["file_name"] + "\n" for im in sorted(chosen, key=lambda im: im["file_name"])),
                                     encoding="utf-8", newline="\n")
    write_json(out / f"instances_{name}.json", sub)
    return sub


def load_coco_quiet(src):
    """Load a pycocotools `COCO` object from a file path or in-memory dict with stdout muted."""
    from pycocotools.coco import COCO

    with contextlib.redirect_stdout(io.StringIO()):
        if isinstance(src, dict):
            coco = COCO()
            coco.dataset = src
            coco.createIndex()
            return coco
        return COCO(str(src))


def run_cocoeval_quiet(coco_gt, dets, *, quiet: bool = True):
    """Run bbox `COCOeval` (evaluate + accumulate + summarize), optionally muting stdout."""
    from pycocotools.cocoeval import COCOeval

    with contextlib.redirect_stdout(io.StringIO()) if quiet else contextlib.nullcontext():
        ev = COCOeval(coco_gt, coco_gt.loadRes(dets), "bbox")
        ev.evaluate(); ev.accumulate(); ev.summarize()
    return ev


def split_passthrough(argv: list[str] | None = None) -> tuple[list[str], list[str]]:
    """Split CLI arguments at `--` into `(wrapper_args, passthrough_args)`."""
    args = list(sys.argv[1:] if argv is None else argv)
    cut = args.index("--") if "--" in args else len(args)
    return args[:cut], args[cut + 1 :]


def fmt_median_range(name: str, values: list[float], unit: str, *, best: bool = False, nd: int = 1) -> str:
    """Format `median ... range min-max (n=...)` summary text."""
    if not values:
        return f"{name}: no data"
    mid = f", best {max(values):.{nd}f}" if best else ""
    return f"{name}: median {statistics.median(values):.{nd}f} {unit}{mid}, range {min(values):.{nd}f}-{max(values):.{nd}f} (n={len(values)})"
