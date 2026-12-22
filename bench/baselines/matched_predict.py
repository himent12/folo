"""Time the released predictors on the same decoded COCO images, one call at a time.

Build the resident FOLO worker with cargo build --release -p folo-vision --example matched_predict.
See bench/baselines/README.md for the command and interpretation.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])]
from _common import cli, isolate_ultralytics, read_json  # noqa: E402
from bench_timing import percentile  # noqa: E402

MODELS = ("folo-n", "folo-s", "yolo26n", "yolo26s")
CASES = tuple(f"{model}/{mode}" for model in MODELS
              for mode in (("rank", "edges") if model.startswith("folo") else ("nms", "e2e")))
WARMUP = 32


def schedule():
    """Balance block positions and preceding workloads with a Williams design."""
    return [[CASES[(i + offset) % 8] for offset in (0, 1, -1, 2, -2, 3, -3, 4)] for i in range(8)]


def summarize(blocks: list[dict], count: int) -> dict:
    """Pool calls, keeping the per-round medians and box counts for auditing."""
    if count < 1 or len(blocks) != len(CASES) or any(len(b["ns"]) != count for b in blocks):
        raise ValueError("incomplete timing series")
    samples = [ns for block in blocks for ns in block["ns"]]
    if any(ns <= 0 for ns in samples):
        raise ValueError("non-positive call time")
    return {
        "calls": len(samples),
        "median_ms": statistics.median(samples) / 1e6,
        "p90_ms": percentile(samples, 0.9) / 1e6,
        "round_medians_ms": [statistics.median(b["ns"]) / 1e6 for b in blocks],
        "round_boxes": [b["boxes"] for b in blocks],
        "round_ns": [b["ns"] for b in blocks],
    }


def request(worker, **message):
    worker.stdin.write(json.dumps(message).encode() + b"\n")
    worker.stdin.flush()
    reply = worker.stdout.readline()
    if not reply:
        raise RuntimeError("FOLO worker closed its output early")
    return json.loads(reply)


def save_record(path: Path, data: dict):
    """Keep individual rounds on one line each, so the raw timings are reviewable."""
    def render(value, level):
        if isinstance(value, dict):
            items = [f"{json.dumps(k)}: {render(v, level + 1)}" for k, v in value.items()]
            left, right = "{", "}"
        elif isinstance(value, list) and value and isinstance(value[0], list):
            items = list(map(json.dumps, value))
            left, right = "[", "]"
        else:
            return json.dumps(value, allow_nan=False)
        gap = "\n" + "  " * (level + 1)
        return left + gap + ("," + gap).join(items) + "\n" + "  " * level + right

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render(data, 0) + "\n", encoding="utf-8", newline="\n")


def run(worker, weights: Path, images: list[Path], fp16: bool) -> dict:
    import numpy as np
    import torch
    import ultralytics

    started = datetime.now(timezone.utc).isoformat(timespec="seconds")

    header = request(worker, weights=str(weights), images=list(map(str, images)), fp16=fp16)
    shapes = header.pop("shapes")
    if len(shapes) != len(images):
        raise ValueError("unexpected number of images")
    # Ultralytics expects a contiguous BGR array. Both input formats are prepared before timing.
    bgr = []
    for h, w, c in shapes:
        rgb = np.frombuffer(worker.stdout.read(h * w * c), dtype=np.uint8).reshape(h, w, c)
        bgr.append(np.ascontiguousarray(rgb[:, :, ::-1]))
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_name(0) != header["adapter"]:
        raise RuntimeError("select one matching CUDA and FOLO adapter")
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    # Head selection happens before fusion. Give the two heads independent predictor instances.
    models = {case: ultralytics.YOLO(weights / (case.split("/")[0] + ".pt"))
              for case in CASES if case.startswith("yolo")}

    def measure(case, start, count):
        model, mode = case.split("/")
        if case not in models:
            block = request(worker, model=model, edges=mode == "edges", start=start, count=count)
            if block["tensor_cores"] != header["tensor_cores"]:
                raise RuntimeError("FOLO switched tensor core mode during measurement")
            return block
        yolo = models[case]
        kwargs = dict(imgsz=640, batch=1, rect=False, conf=0.25, iou=0.70, max_det=300,
                      device=0, nms=mode == "nms", quantize=16 if fp16 else None, verbose=False, save=False)
        ns, boxes = [], 0
        torch.cuda.synchronize()
        for i in range(count):
            image = bgr[(start + i) % len(bgr)]
            t0 = time.perf_counter_ns()
            result = yolo.predict(image, **kwargs)[0].boxes.data.cpu()
            torch.cuda.synchronize()
            ns.append(time.perf_counter_ns() - t0)
            boxes += len(result)
        backend = yolo.predictor.model
        if backend.end2end != (mode == "e2e") or backend.fp16 != fp16 or yolo.predictor.imgsz != [640, 640]:
            raise RuntimeError(f"unexpected inference configuration for {case}")
        if torch.backends.cudnn.allow_tf32 or torch.backends.cuda.matmul.allow_tf32:
            raise RuntimeError("TF32 unexpectedly enabled")
        return {"ns": ns, "boxes": boxes}

    for case in CASES:
        measure(case, 0, WARMUP)
    blocks = {case: [] for case in CASES}
    for r, order in enumerate(schedule()):
        print(f"Round {r + 1} of {len(CASES)}", flush=True)
        for case in order:
            blocks[case].append(measure(case, 11 * r % len(images), len(images)))
    return {
        "started_utc": started, "gpu": header, "os": platform.platform(), "python": platform.python_version(),
        "torch": torch.__version__, "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
        "ultralytics": ultralytics.__version__, "precision": "FP16" if fp16 else "FP32", "tf32": False,
        "imgsz": 640, "rect": False, "batch": 1, "conf": 0.25, "max_det": 300, "warmup_calls": WARMUP,
        "folo": {"fusion": "sebf", "score": "dfl-rank", "iou": 0.78}, "yolo_nms_iou": 0.70,
        "val2017": [int(p.stem) for p in images], "round_order": schedule(),
        "measurements": {case: summarize(values, len(images)) for case, values in blocks.items()},
    }


def main():
    args = cli([(name, dict(type=Path, required=True))
                for name in ("--worker", "--weights", "--images", "--work-dir", "--out")]
               + [("--fp16", dict(action="store_true"))], __doc__)
    files = [args.weights / (m + (".pt" if m.startswith("yolo") else ".folo")) for m in MODELS]
    ids = read_json(Path(__file__).with_name("results-colab.json"))["inputs"]["inference_val2017"]
    images = [args.images / f"{i:012d}.jpg" for i in ids]
    for path in [args.worker, *files, *images]:
        if not path.is_file():
            raise SystemExit(f"Missing input: {path}")
    digests = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    args.work_dir.mkdir(parents=True, exist_ok=True)
    os.environ.update(YOLO_AUTOINSTALL="false", YOLO_OFFLINE="true", MPLCONFIGDIR=str(args.work_dir / "mpl"))
    isolate_ultralytics(args.work_dir.resolve())
    with subprocess.Popen([args.worker.resolve()], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          env={**os.environ, "FOLO_GPU_TENSOR_CORES": "1" if args.fp16 else "0"}) as worker:
        try:
            data = run(worker, args.weights, images, args.fp16)
        finally:
            worker.stdin.close()
            worker.stdout.close()
    if worker.returncode:
        raise SystemExit(f"FOLO worker exited with {worker.returncode}")
    for case, row in data["measurements"].items():
        print(f"{case:14}  median {row['median_ms']:.3f} ms  p90 {row['p90_ms']:.3f} ms")
    save_record(args.out, {
        "sha256": digests, "worker_sha256": hashlib.sha256(args.worker.read_bytes()).hexdigest(), **data,
    })


if __name__ == "__main__":
    main()
