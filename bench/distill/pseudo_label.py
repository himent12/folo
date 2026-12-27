"""Run high-AP batched `folo predict` over an unlabeled image folder and export a pseudo-label dataset.

Designed for large unlabeled corpora such as COCO `unlabeled2017` (123,403 JPEGs):
- Drives `folo predict --json --batch <N>` with full support for `--pyramid-sizes`, `--refine-pyramid`,
  `--tta-hflip`, `--refine-edges`, `--edge-max-area-frac`, `--fusion sebf`, `--score dfl-rank`, `--rank-table`,
  `--iou 0.78`, `--iou-alpha 0.0`, and `--iou-rank-blend`.
- Streams JSONL directly to disk with constant memory and periodic progress reporting.
- Optionally converts the resulting JSONL + real `train2017` into a clean YOLO or COCO dataset via
  `make_pseudo_dataset.py` with validation IDs, filenames and optional holdout content checks.
"""

from __future__ import annotations

import argparse, json, math, subprocess, sys, time
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(p) for p in (_HERE, _HERE.parent) if str(p) not in sys.path]

from _common import cli  # noqa: E402
from _shared import export_arg  # noqa: E402
from make_pseudo_dataset import (  # noqa: E402
    CONTENT_ARGS, build_dataset, content_sources, dataset_options, non_empty_path, require_train_images,
)


def build_predict_command(args: argparse.Namespace) -> list[str]:
    """Build the exact `folo predict` command line for batched high-AP pseudo-labeling."""
    rank_table = getattr(args, "rank_table", None)
    if rank_table is not None:
        if not str(rank_table).strip():
            raise ValueError("--rank-table path must not be empty")
        if args.score != "dfl-rank":
            raise ValueError(f"--rank-table requires --score dfl-rank, got --score {args.score!r}")

    edge_max_area_frac = getattr(args, "edge_max_area_frac", None)
    if edge_max_area_frac is not None:
        if (isinstance(edge_max_area_frac, bool) or not isinstance(edge_max_area_frac, (int, float))
                or not math.isfinite(edge_max_area_frac) or not (0.0 < float(edge_max_area_frac) <= 1.0)):
            raise ValueError(f"--edge-max-area-frac must be finite in (0, 1], got {edge_max_area_frac!r}")
        if not args.refine_edges:
            raise ValueError("--edge-max-area-frac requires --refine-edges")
        if args.pyramid_sizes:
            raise ValueError("--edge-max-area-frac conflicts with --pyramid-sizes (requires single-scale --refine-edges)")

    cmd = [
        args.folo, "predict", "--model", str(args.model), str(args.source), "--json",
        "--batch", str(args.batch), "--conf", str(args.predict_conf), "--iou", str(args.iou),
        "--max-det", str(args.max_det), "--fusion", args.fusion, "--score", args.score,
        "--iou-alpha", str(args.iou_alpha), "--device", args.device,
    ]
    if args.iou_rank_blend > 0.0:
        cmd.extend(["--iou-rank-blend", str(args.iou_rank_blend)])
    if rank_table is not None:
        cmd.extend(["--rank-table", str(rank_table)])
    if args.pyramid_sizes:
        cmd.extend(["--pyramid-sizes", args.pyramid_sizes, *(["--refine-pyramid"] if args.refine_pyramid else ())])
    elif args.imgsz is not None:
        cmd.extend(["--imgsz", str(args.imgsz)])
    if args.refine_edges and not args.pyramid_sizes:
        cmd.append("--refine-edges")
        if edge_max_area_frac is not None:
            cmd.extend(["--edge-max-area-frac", str(edge_max_area_frac)])
    for flag, attr in (("--tta-hflip", "tta_hflip"), ("--half", "half"), ("--tensor-cores", "tensor_cores")):
        if getattr(args, attr):
            cmd.append(flag)
    return cmd


def stream_predict(cmd: list[str], out_jsonl: Path, log_every: int = 1000) -> dict[str, int | float]:
    """Run `folo predict --json` and stream prediction records to `out_jsonl`."""
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_jsonl.with_suffix(out_jsonl.suffix + ".tmp")
    t0, images, boxes, errors = time.monotonic(), 0, 0, 0
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=sys.stderr, text=True, encoding="utf-8", bufsize=1)
    assert proc.stdout is not None
    try:
        with tmp.open("w", encoding="utf-8", newline="\n") as out:
            for line in proc.stdout:
                if not (s := line.strip()):
                    continue
                rec = json.loads(s)
                ev = rec.get("event")
                if ev == "prediction":
                    out.write(s + "\n")
                    images += 1; boxes += len(rec.get("boxes", []))
                    if log_every > 0 and images % log_every == 0:
                        dt = max(time.monotonic() - t0, 1e-6)
                        print(f"[pseudo_label] {images:,} images, {boxes:,} boxes ({images / dt:.1f} img/s)", file=sys.stderr, flush=True)
                elif ev == "error":
                    errors += 1; out.write(s + "\n")
        if (rc := proc.wait()) != 0:
            raise subprocess.CalledProcessError(rc, cmd)
        tmp.replace(out_jsonl)
    except Exception:
        proc.kill(); proc.wait(); tmp.unlink(missing_ok=True); raise
    return {"images": images, "boxes": boxes, "errors": errors, "seconds": round(time.monotonic() - t0, 3)}


_CLI_SPEC = (
    ("--folo", {"default": "folo", "help": "path to the `folo` binary (default: folo)"}),
    ("--model", {"type": Path, "required": True, "help": "teacher `.folo` weights"}),
    ("--source", {"type": Path, "required": True, "help": "unlabeled image folder (e.g. unlabeled2017)"}),
    ("--out-jsonl", {"type": Path, "required": True, "help": "output predictions JSONL path"}),
    ("--batch", {"type": int, "default": 16, "help": "batch size for `folo predict` (default: 16)"}),
    ("--imgsz", {"type": int, "default": None, "help": "square input size (ignored with --pyramid-sizes)"}),
    ("--pyramid-sizes", {"default": None, "help": "optional 4-view pyramid sizes, e.g. 576,640,832,1152"}),
    ("--refine-pyramid", {"action": "store_true", "help": "enable --refine-pyramid with --pyramid-sizes"}),
    ("--tta-hflip", {"action": "store_true", "help": "enable --tta-hflip (2-view single-scale or 8-view 4×2 pyramid TTA)"}),
    ("--refine-edges", {"action": "store_true", "help": "enable single-pass --refine-edges"}),
    ("--edge-max-area-frac", {"type": float, "default": None, "help": "with single-scale --refine-edges: skip RGB edge refinement for boxes above this image area fraction in (0, 1]"}),
    ("--predict-conf", {"type": float, "default": 0.20, "help": "teacher emit confidence threshold (keep <= --min-conf so you can re-filter later)"}),
    ("--iou", {"type": float, "default": 0.78, "help": "NMS IoU threshold (default: 0.78)"}),
    ("--max-det", {"type": int, "default": 300, "help": "max detections per image (default: 300)"}),
    ("--fusion", {"default": "sebf", "help": "box fusion rule (default: sebf)"}),
    ("--score", {"default": "dfl-rank", "help": "scoring rule (default: dfl-rank)"}),
    ("--iou-alpha", {"type": float, "default": 0.0, "help": "FOLO v2 IoU-head pre-NMS exponent (default: 0.0 for clean DFL-Rank scores)"}),
    ("--iou-rank-blend", {"type": float, "default": 0.0, "help": "optional post-rank IoU logit calibration blend weight in [0, 1]"}),
    ("--rank-table", {"type": non_empty_path, "default": None, "help": "optional runtime JSON DFL-Rank readout table (requires --score dfl-rank)"}),
    ("--device", {"default": "auto", "help": "device: auto, cpu, gpu, or gpu:<n>"}),
    ("--half", {"action": "store_true", "help": "run teacher inference in f16"}),
    ("--tensor-cores", {"action": "store_true", "help": "enable GPU tensor cores with --half"}),
    ("--log-every", {"type": int, "default": 1000, "help": "progress log interval in images"}),
    ("--dry-run", {"action": "store_true", "help": "print the `folo predict` command and exit"}),
    ("--dataset-out", {"type": Path, "default": None, "help": "if set, build a merged dataset here"}),
    export_arg("--format", 'dataset export format'),
    export_arg("--min-conf", 'pseudo-label confidence threshold'),
    export_arg("--per-class-conf", 'optional per-class threshold JSON'),
    export_arg("--class-topk", 'optional per-class top-K cap'),
    export_arg("--max-det-per-image", 'max boxes per pseudo-labeled image'),
    export_arg("--soft-scores", 'emit soft confidence scores in labels'),
    export_arg("--train-annotations", 'COCO instances_train2017.json'),
    export_arg("--train-images-dir", 'real train2017 images dir'),
    export_arg("--val-annotations", 'COCO instances_val2017.json'),
    export_arg("--val-images-dir", 'val2017 images dir'),
    *CONTENT_ARGS,
    export_arg("--exclude-val", 'drop val overlaps instead of aborting'),
    export_arg("--allow-no-val-guard", 'explicitly bypass the requirement for a validation leakage reference'),
    export_arg("--overwrite", 'replace generated files in a non-empty --dataset-out'),
    export_arg("--link-mode", 'image placement mode for --dataset-out'),
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    return cli(_CLI_SPEC, __doc__, argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if (args.forbidden_content_dir or args.forbidden_content_mode) and args.dataset_out is None:
        raise ValueError("Content checks require --dataset-out")
    if content_sources(args.forbidden_content_dir, args.forbidden_content_mode):
        if not args.source.is_dir():
            raise FileNotFoundError(f"Missing --source directory: {args.source}")
        if args.train_annotations is not None:
            require_train_images(args.train_images_dir)
    cmd = build_predict_command(args)
    if args.dry_run:
        print(json.dumps({"command": cmd}, indent=2))
        return 0
    out: dict[str, object] = {"predict": stream_predict(cmd, args.out_jsonl, log_every=args.log_every), "jsonl": str(args.out_jsonl)}
    if args.dataset_out is not None:
        out["dataset"] = build_dataset(predictions=[args.out_jsonl], output_dir=args.dataset_out, unlabeled_dir=args.source, **dataset_options(args))
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        sys.exit(2)
