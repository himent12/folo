"""Shared stdlib-only helpers for bench/ harnesses (baselines, trainer, learn, fusion, refine, distill)."""

from __future__ import annotations

import argparse, contextlib, io, json, os, shutil, statistics, sys
from pathlib import Path

STAT_NAMES = ["AP", "AP50", "AP75", "AP_S", "AP_M", "AP_L", "AR1", "AR10", "AR100", "AR_S", "AR_M", "AR_L"]


def cli(spec, desc: str | None = None, argv: list[str] | None = None, *, raw: bool = False):
    kw = {"formatter_class": argparse.RawDescriptionHelpFormatter} if raw else {}
    ap = argparse.ArgumentParser(description=desc, **kw)
    for item in spec:
        flags, opt = (item, {}) if isinstance(item, str) else item
        ap.add_argument(*(flags if isinstance(flags, tuple) else (flags,)), **opt)
    return ap.parse_args(argv)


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


def md_table(head: list[str], rows: list[list], align: str | None = None) -> str:
    sep = ["---:" if a == "r" else "---" for a in (align or "l" * len(head))]
    return "\n".join(
        ["| " + " | ".join(head) + " |", "|" + "|".join(sep) + "|"]
        + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    )


def replace_between_markers(doc_path: Path | str, begin: str, end: str, body: str) -> None:
    p = Path(doc_path)
    s = p.read_text(encoding="utf-8")
    a, b = s.find(begin), s.find(end)
    if a < 0 or b < a:
        raise SystemExit(f"{p}: markers {begin} / {end} not found")
    p.write_text(s[: a + len(begin)] + "\n" + body + s[b:], encoding="utf-8", newline="\n")


def read_json(path: str | Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_json_arg(arg: str):
    return read_json(arg) if os.path.exists(arg) else json.loads(arg)


def write_json(path: str | Path, obj, *, indent: int | None = None, separators=None, trailing_nl: bool = False) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, indent=indent, separators=separators)
        if trailing_nl:
            f.write("\n")


def read_jsonl(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def link_or_copy(src: str | Path, dst: str | Path, *, copy_meta: bool = False) -> None:
    dst_p = Path(dst)
    if dst_p.exists():
        return
    dst_p.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(src, dst_p)
    except OSError:
        (shutil.copy2 if copy_meta else shutil.copyfile)(src, dst_p)


def chunks(n: int, size: int) -> list[tuple[int, int]]:
    return [(lo, min(lo + size, n)) for lo in range(0, n, size)]


def fmt_ap_line(label: str, s, width: int = 0, suffix: str = "") -> str:
    vals = [s[k] for k in STAT_NAMES[:6]] if isinstance(s, dict) else s[:6]
    head = f"{label:<{width}} " if width else f"{label} "
    return f"{head}AP {vals[0]:.4f} AP50 {vals[1]:.4f} AP75 {vals[2]:.4f} S {vals[3]:.4f} M {vals[4]:.4f} L {vals[5]:.4f}{suffix}"


def load_coco_truths(gt_path: str | Path, *, include_crowd: bool = False, include_area: bool = False):
    g = read_json(gt_path)
    cls_of = {c["id"]: i for i, c in enumerate(sorted(g["categories"], key=lambda c: c["id"]))}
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
    from pycocotools.coco import COCO

    with contextlib.redirect_stdout(io.StringIO()):
        if isinstance(src, dict):
            coco = COCO()
            coco.dataset = src
            coco.createIndex()
            return coco
        return COCO(str(src))


def run_cocoeval_quiet(coco_gt, dets, *, quiet: bool = True):
    from pycocotools.cocoeval import COCOeval

    with contextlib.redirect_stdout(io.StringIO()) if quiet else contextlib.nullcontext():
        ev = COCOeval(coco_gt, coco_gt.loadRes(dets), "bbox")
        ev.evaluate(); ev.accumulate(); ev.summarize()
    return ev


def split_passthrough(argv: list[str] | None = None) -> tuple[list[str], list[str]]:
    args = list(sys.argv[1:] if argv is None else argv)
    cut = args.index("--") if "--" in args else len(args)
    return args[:cut], args[cut + 1 :]


def fmt_median_range(name: str, values: list[float], unit: str, *, best: bool = False, nd: int = 1) -> str:
    if not values:
        return f"{name}: no data"
    mid = f", best {max(values):.{nd}f}" if best else ""
    return f"{name}: median {statistics.median(values):.{nd}f} {unit}{mid}, range {min(values):.{nd}f}-{max(values):.{nd}f} (n={len(values)})"
