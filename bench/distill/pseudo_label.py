"""Run high-AP batched `folo predict` over an unlabeled image folder and export a pseudo-label dataset.

Designed for large unlabeled corpora such as COCO `unlabeled2017` (123,403 JPEGs):
- Drives `folo predict --json --batch <N>` with full support for `--pyramid-sizes`, `--refine-pyramid`,
  `--tta-hflip`, `--refine-edges`, `--edge-max-area-frac`, `--fusion sebf`, `--score dfl-rank`, `--rank-table`,
  `--iou 0.78`, `--iou-alpha 0.0`, and `--iou-rank-blend`.
- Streams JSONL directly to disk with constant memory and periodic progress reporting.
- Optionally converts the resulting JSONL + real `train2017` into a clean YOLO or COCO dataset via
  `make_pseudo_dataset.py` with zero `val2017` leakage enforcement.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import subprocess
import sys
import time

try:
    from make_pseudo_dataset import build_dataset
except ImportError:  # pragma: no cover - package import fallback
    from bench.distill.make_pseudo_dataset import build_dataset


def _non_empty_path(raw: str) -> Path:
    if not raw or not raw.strip():
        raise argparse.ArgumentTypeError("path must not be empty")
    return Path(raw)


def build_predict_command(args: argparse.Namespace) -> list[str]:
    """Build the exact `folo predict` command line for batched high-AP pseudo-labeling."""
    rank_table = getattr(args, "rank_table", None)
    if rank_table is not None:
        if not str(rank_table).strip():
            raise ValueError("--rank-table path must not be empty")
        if args.score != "dfl-rank":
            raise ValueError(
                f"--rank-table requires --score dfl-rank, got --score {args.score!r}"
            )

    edge_max_area_frac = getattr(args, "edge_max_area_frac", None)
    if edge_max_area_frac is not None:
        if (
            isinstance(edge_max_area_frac, bool)
            or not isinstance(edge_max_area_frac, (int, float))
            or not math.isfinite(edge_max_area_frac)
            or not (0.0 < float(edge_max_area_frac) <= 1.0)
        ):
            raise ValueError(
                f"--edge-max-area-frac must be finite in (0, 1], got {edge_max_area_frac!r}"
            )
        if not args.refine_edges:
            raise ValueError("--edge-max-area-frac requires --refine-edges")
        if args.pyramid_sizes:
            raise ValueError(
                "--edge-max-area-frac conflicts with --pyramid-sizes (requires single-scale --refine-edges)"
            )

    cmd = [
        args.folo,
        "predict",
        "--model",
        str(args.model),
        str(args.source),
        "--json",
        "--batch",
        str(args.batch),
        "--conf",
        str(args.predict_conf),
        "--iou",
        str(args.iou),
        "--max-det",
        str(args.max_det),
        "--fusion",
        args.fusion,
        "--score",
        args.score,
        "--iou-alpha",
        str(args.iou_alpha),
        "--device",
        args.device,
    ]
    if args.iou_rank_blend > 0.0:
        cmd.extend(["--iou-rank-blend", str(args.iou_rank_blend)])
    if rank_table is not None:
        cmd.extend(["--rank-table", str(rank_table)])
    if args.pyramid_sizes:
        cmd.extend(["--pyramid-sizes", args.pyramid_sizes])
        if args.refine_pyramid:
            cmd.append("--refine-pyramid")
    elif args.imgsz is not None:
        cmd.extend(["--imgsz", str(args.imgsz)])
    if args.refine_edges and not args.pyramid_sizes:
        cmd.append("--refine-edges")
        if edge_max_area_frac is not None:
            cmd.extend(["--edge-max-area-frac", str(edge_max_area_frac)])
    if args.tta_hflip:
        cmd.append("--tta-hflip")
    if args.half:
        cmd.append("--half")
    if args.tensor_cores:
        cmd.append("--tensor-cores")
    return cmd


def stream_predict(cmd: list[str], out_jsonl: Path, log_every: int = 1000) -> dict[str, int | float]:
    """Run `folo predict --json` and stream prediction records to `out_jsonl`."""
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_jsonl.with_suffix(out_jsonl.suffix + ".tmp")
    t0 = time.monotonic()
    images = 0
    boxes = 0
    errors = 0

    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=sys.stderr,
        text=True,
        encoding="utf-8",
        bufsize=1,
    )
    assert proc.stdout is not None
    try:
        with tmp.open("w", encoding="utf-8", newline="\n") as out:
            for line in proc.stdout:
                s = line.strip()
                if not s:
                    continue
                rec = json.loads(s)
                ev = rec.get("event")
                if ev == "prediction":
                    out.write(s + "\n")
                    images += 1
                    boxes += len(rec.get("boxes", []))
                    if log_every > 0 and images % log_every == 0:
                        dt = max(time.monotonic() - t0, 1e-6)
                        print(
                            f"[pseudo_label] {images:,} images, {boxes:,} boxes "
                            f"({images / dt:.1f} img/s)",
                            file=sys.stderr,
                            flush=True,
                        )
                elif ev == "error":
                    errors += 1
                    out.write(s + "\n")
        rc = proc.wait()
        if rc != 0:
            raise subprocess.CalledProcessError(rc, cmd)
        tmp.replace(out_jsonl)
    except Exception:
        proc.kill()
        proc.wait()
        if tmp.exists():
            tmp.unlink()
        raise

    elapsed = time.monotonic() - t0
    return {"images": images, "boxes": boxes, "errors": errors, "seconds": round(elapsed, 3)}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folo", default="folo", help="path to the `folo` binary (default: folo)")
    p.add_argument("--model", type=Path, required=True, help="teacher `.folo` weights")
    p.add_argument("--source", type=Path, required=True, help="unlabeled image folder (e.g. unlabeled2017)")
    p.add_argument("--out-jsonl", type=Path, required=True, help="output predictions JSONL path")
    p.add_argument("--batch", type=int, default=16, help="batch size for `folo predict` (default: 16)")
    p.add_argument("--imgsz", type=int, default=None, help="square input size (ignored with --pyramid-sizes)")
    p.add_argument(
        "--pyramid-sizes",
        default=None,
        help="optional 4-view pyramid sizes, e.g. 576,640,832,1152",
    )
    p.add_argument("--refine-pyramid", action="store_true", help="enable --refine-pyramid with --pyramid-sizes")
    p.add_argument(
        "--tta-hflip",
        action="store_true",
        help="enable --tta-hflip (2-view single-scale or 8-view 4×2 pyramid TTA)",
    )
    p.add_argument("--refine-edges", action="store_true", help="enable single-pass --refine-edges")
    p.add_argument(
        "--edge-max-area-frac",
        type=float,
        default=None,
        help="with single-scale --refine-edges: skip RGB edge refinement for boxes above this image area fraction in (0, 1]",
    )
    p.add_argument(
        "--predict-conf",
        type=float,
        default=0.20,
        help="teacher emit confidence threshold (keep <= --min-conf so you can re-filter later)",
    )
    p.add_argument("--iou", type=float, default=0.78, help="NMS IoU threshold (default: 0.78)")
    p.add_argument("--max-det", type=int, default=300, help="max detections per image (default: 300)")
    p.add_argument("--fusion", default="sebf", help="box fusion rule (default: sebf)")
    p.add_argument("--score", default="dfl-rank", help="scoring rule (default: dfl-rank)")
    p.add_argument(
        "--iou-alpha",
        type=float,
        default=0.0,
        help="FOLO v2 IoU-head pre-NMS exponent (default: 0.0 for clean DFL-Rank scores)",
    )
    p.add_argument(
        "--iou-rank-blend",
        type=float,
        default=0.0,
        help="optional post-rank IoU logit calibration blend weight in [0, 1]",
    )
    p.add_argument(
        "--rank-table",
        type=_non_empty_path,
        default=None,
        help="optional runtime JSON DFL-Rank readout table (requires --score dfl-rank)",
    )
    p.add_argument("--device", default="auto", help="device: auto, cpu, gpu, or gpu:<n>")
    p.add_argument("--half", action="store_true", help="run teacher inference in f16")
    p.add_argument("--tensor-cores", action="store_true", help="enable GPU tensor cores with --half")
    p.add_argument("--log-every", type=int, default=1000, help="progress log interval in images")
    p.add_argument("--dry-run", action="store_true", help="print the `folo predict` command and exit")

    # Optional immediate dataset conversion step.
    p.add_argument("--dataset-out", type=Path, default=None, help="if set, build a merged dataset here")
    p.add_argument("--format", choices=("yolo", "coco"), default="yolo", help="dataset export format")
    p.add_argument("--min-conf", type=float, default=0.45, help="pseudo-label confidence threshold")
    p.add_argument("--per-class-conf", type=Path, default=None, help="optional per-class threshold JSON")
    p.add_argument("--class-topk", type=int, default=None, help="optional per-class top-K cap")
    p.add_argument("--max-det-per-image", type=int, default=100, help="max boxes per pseudo-labeled image")
    p.add_argument("--soft-scores", action="store_true", help="emit soft confidence scores in labels")
    p.add_argument("--train-annotations", type=Path, default=None, help="COCO instances_train2017.json")
    p.add_argument("--train-images-dir", type=Path, default=None, help="real train2017 images dir")
    p.add_argument("--val-annotations", type=Path, default=None, help="COCO instances_val2017.json")
    p.add_argument("--val-images-dir", type=Path, default=None, help="val2017 images dir")
    p.add_argument("--exclude-val", action="store_true", help="drop val overlaps instead of aborting")
    p.add_argument(
        "--allow-no-val-guard",
        action="store_true",
        help="explicitly bypass the requirement for a validation leakage reference",
    )
    p.add_argument("--overwrite", action="store_true", help="replace generated files in a non-empty --dataset-out")
    p.add_argument(
        "--link-mode",
        choices=("auto", "hardlink", "symlink", "copy", "none"),
        default="auto",
        help="image placement mode for --dataset-out",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cmd = build_predict_command(args)
    if args.dry_run:
        print(json.dumps({"command": cmd}, indent=2))
        return 0
    stats = stream_predict(cmd, args.out_jsonl, log_every=args.log_every)
    out: dict[str, object] = {"predict": stats, "jsonl": str(args.out_jsonl)}
    if args.dataset_out is not None:
        out["dataset"] = build_dataset(
            predictions=[args.out_jsonl],
            output_dir=args.dataset_out,
            fmt=args.format,
            min_conf=args.min_conf,
            per_class_conf_path=args.per_class_conf,
            class_topk=args.class_topk,
            max_det_per_image=args.max_det_per_image,
            soft_scores=args.soft_scores,
            unlabeled_dir=args.source,
            train_annotations=args.train_annotations,
            train_images_dir=args.train_images_dir,
            val_annotations=args.val_annotations,
            val_images_dir=args.val_images_dir,
            exclude_val=args.exclude_val,
            allow_no_val_guard=args.allow_no_val_guard,
            overwrite=args.overwrite,
            link_mode=args.link_mode,
        )
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        sys.exit(2)
