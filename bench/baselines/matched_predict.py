"""Time the released predictors on the same decoded COCO images, one call at a time.

Build the resident FOLO worker with cargo build --release -p folo-vision --example matched_predict.
See bench/baselines/README.md for the command and interpretation.
"""

from __future__ import annotations

import contextlib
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
from bench_timing import cpu_cores_busy, cpu_snapshot, cpu_wait_seconds, percentile, wait_for_quiet_cpu  # noqa: E402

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
    if any(type(ns) is not int or ns <= 0 for ns in samples):
        raise ValueError("invalid call time")
    if any(type(b["boxes"]) is not int or b["boxes"] < 0 for b in blocks):
        raise ValueError("invalid box count")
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


def read_rgb(stream, h, w, c):
    if any(type(v) is not int for v in (h, w, c)) or c != 3 or min(h, w) < 1:
        raise ValueError("invalid RGB image shape")
    remaining = h * w * c
    parts = []
    while remaining:
        chunk = stream.read(remaining)
        if not chunk:
            raise RuntimeError("FOLO worker closed its output during an image")
        parts.append(chunk)
        remaining -= len(chunk)
    return b"".join(parts)


def shutdown(worker):
    """Reap the child even after a broken pipe or a failed prediction."""
    for pipe in (worker.stdin, worker.stdout):
        with contextlib.suppress(OSError):
            pipe.close()
    try:
        worker.wait(timeout=10)
    except subprocess.TimeoutExpired:
        worker.kill()
        worker.wait()


def record_json(data: dict) -> str:
    """Keep individual rounds on one line each, so the raw timings are reviewable."""
    def render(value, level):
        if isinstance(value, dict) and value:
            items = [f"{json.dumps(k)}: {render(v, level + 1)}" for k, v in value.items()]
            left, right = "{", "}"
        elif isinstance(value, list) and value and isinstance(value[0], (list, dict)):
            items = [json.dumps(row, allow_nan=False) for row in value]
            left, right = "[", "]"
        else:
            return json.dumps(value, allow_nan=False)
        gap = "\n" + "  " * (level + 1)
        return left + gap + ("," + gap).join(items) + "\n" + "  " * level + right

    return render(data, 0) + "\n"


def run(worker, weights: Path, images: list[Path], target: str, wait: float, threads: int,
        monitor: list[int] | None) -> dict:
    import cv2
    import numpy as np
    import torch
    import ultralytics
    from ultralytics_bench import ContentionWatch, cpu_name, nvidia_smi, wait_for_quiet_gpu

    started = datetime.now(timezone.utc).isoformat(timespec="seconds")
    cpu, fp16 = target == "cpu", target == "fp16"
    host = cpu_name()
    header = request(worker, weights=str(weights), images=list(map(str, images)), cpu=cpu, fp16=fp16)
    shapes = header.pop("shapes")
    if len(shapes) != len(images):
        raise ValueError("unexpected number of images")
    # Ultralytics expects a contiguous BGR array. Both input formats are prepared before timing.
    bgr = []
    for h, w, c in shapes:
        rgb = np.frombuffer(read_rgb(worker.stdout, h, w, c), dtype=np.uint8).reshape(h, w, c)
        bgr.append(np.ascontiguousarray(rgb[:, :, ::-1]))
    if cpu:
        cv2.setNumThreads(threads)
        torch.set_num_threads(threads)
        if header["gpu"] is not None or header["rayon_threads"] != threads:
            raise RuntimeError("unexpected FOLO CPU execution settings")
    else:
        if torch.cuda.device_count() != 1 or torch.cuda.get_device_name(0) != header["gpu"]["adapter"]:
            raise RuntimeError("select one matching CUDA and FOLO adapter")
        if nvidia_smi(single_gpu=True).get("name") != header["gpu"]["adapter"]:
            raise RuntimeError("cannot verify one physical GPU for clock telemetry")
        if header["gpu"]["tensor_cores"] != fp16:
            raise RuntimeError("unexpected FOLO tensor-core setting")
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    # Head selection happens before fusion. Give the two heads independent predictor instances.
    models = {case: ultralytics.YOLO(weights / (case.split("/")[0] + ".pt"))
              for case in CASES if case.startswith("yolo")}

    def measure(case, start, count, warmup=False):
        model, mode = case.split("/")
        if case not in models:
            return request(worker, model=model, edges=mode == "edges", start=start, count=count)
        yolo = models[case]
        kwargs = dict(imgsz=640, batch=1, rect=False, conf=0.25, iou=0.70, max_det=300,
                      device="cpu" if cpu else 0, nms=mode == "nms", quantize=16 if fp16 else None,
                      verbose=False, save=False)
        ns, boxes = [], 0
        if not cpu:
            torch.cuda.synchronize()
        seen = []
        for i in range(count):
            image = bgr[(start + i) % len(bgr)]
            # Inspect a real non-square image after predictor initialization and before timed rounds.
            hook = None
            if warmup and i and not seen and image.shape[0] != image.shape[1]:
                hook = yolo.predictor.model.register_forward_pre_hook(
                    lambda _, args: seen.append(tuple(args[0].shape)))
            try:
                t0 = time.perf_counter_ns()
                result = yolo.predict(image, **kwargs)[0].boxes.data.cpu()
                if not cpu:
                    torch.cuda.synchronize()
                ns.append(time.perf_counter_ns() - t0)
            finally:
                if hook is not None:
                    hook.remove()
            if cpu and warmup and i == 0:
                # Ultralytics resets this to its default when initializing each predictor.
                torch.set_num_threads(threads)
            boxes += len(result)
        backend = yolo.predictor.model
        if warmup and seen != [(1, 3, 640, 640)]:
            raise RuntimeError(f"unexpected input tensor for {case}: {seen}")
        if backend.end2end != (mode == "e2e") or backend.fp16 != fp16 or yolo.predictor.args.rect:
            raise RuntimeError(f"unexpected inference configuration for {case}")
        if cpu and (torch.get_num_threads() != threads or cv2.getNumThreads() != threads):
            raise RuntimeError("PyTorch or OpenCV changed its CPU thread count")
        if torch.backends.cudnn.allow_tf32 or torch.backends.cuda.matmul.allow_tf32:
            raise RuntimeError("TF32 unexpectedly enabled")
        return {"ns": ns, "boxes": boxes}

    for case in CASES:
        measure(case, 0, WARMUP, warmup=True)
    limit = 5 if cpu else 15
    cpu_load = wait_for_quiet_cpu(wait, below_pct=limit, cpus=monitor)
    if not 0 <= cpu_load < limit:
        raise SystemExit(f"Skipped measurement. CPU load was {cpu_load}%, need less than {limit}%.")
    watch = None
    if not cpu:
        if wait_for_quiet_gpu(wait) != {}:
            raise SystemExit("Skipped measurement. Other GPU activity is high or unknown, try on a quiet host.")
        watch = ContentionWatch()
        watch.start()
    telemetry = []
    blocks = {case: [] for case in CASES}
    try:
        for r, order in enumerate(schedule()):
            print(f"Round {r + 1} of {len(CASES)}", flush=True)
            if watch:
                watch.reset()
            usage = {}
            for case in order:
                before = cpu_snapshot(worker.pid, monitor)
                blocks[case].append(measure(case, 11 * r % len(images), len(images)))
                usage[case] = cpu_cores_busy(before, cpu_snapshot(worker.pid, monitor))
            row = {"cpu_cores_busy": usage}
            if watch:
                watch.tag(row)
                row["nvidia_smi"] = nvidia_smi(single_gpu=True)
            telemetry.append(row)
    finally:
        if watch:
            watch.paused.set()
    return {
        "started_utc": started, "device": "cpu" if cpu else "gpu", **header, "cpu": host,
        "os": platform.platform(), "python": platform.python_version(), "opencv": cv2.__version__,
        "logical_cpus": os.cpu_count(), "opencv_threads": cv2.getNumThreads(),
        "torch_threads": torch.get_num_threads(), "omp_num_threads": os.getenv("OMP_NUM_THREADS"),
        "cudnn_benchmark": torch.backends.cudnn.benchmark, "cpu_load_pct_at_start": cpu_load,
        "telemetry": telemetry,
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
               + [("--target", dict(choices=("cpu", "fp16", "fp32"), required=True)),
                  ("--cpus", dict(type=str, help="comma-separated logical CPU indices available to both processes")),
                  ("--monitor-cpus", dict(type=str, help="measure contention on pinned processors and their SMT siblings")),
                  ("--threads", dict(type=int, choices=(1, 8), default=8, help="threads for each CPU predictor")),
                  ("--wait", dict(type=cpu_wait_seconds, default=120, help="seconds to wait, zero or at least 0.5"))], __doc__)
    affinity = None
    monitor = None
    if args.monitor_cpus and not args.cpus:
        raise SystemExit("--monitor-cpus requires --cpus")
    if args.cpus:
        import psutil
        affinity = sorted(int(index) for index in args.cpus.split(","))
        if (args.target != "cpu" or len(set(affinity)) != len(affinity) or len(affinity) < args.threads
                or min(affinity) < 0):
            raise SystemExit("use --target cpu and at least as many distinct logical CPUs as threads")
        if args.monitor_cpus:
            monitor = sorted(int(i) for i in args.monitor_cpus.split(","))
            if (len(set(monitor)) != len(monitor) or not set(affinity).issubset(monitor)
                    or min(monitor) < 0 or max(monitor) >= psutil.cpu_count()):
                raise SystemExit("--monitor-cpus must include all pinned processors and use valid, distinct indices")
        # Confine only the two benchmark processes, before loading either runtime.
        psutil.Process().cpu_affinity(affinity)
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
    env = {**os.environ, "FOLO_GPU_TENSOR_CORES": "1" if args.target == "fp16" else "0"}
    if args.target == "cpu":
        env["RAYON_NUM_THREADS"] = str(args.threads)
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=Path(__file__).parent, text=True).strip()
    dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=Path(__file__).parent))
    with subprocess.Popen([args.worker.resolve()], stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env) as worker:
        os.environ["FOLO_BENCH_PIDS"] = f"{os.getpid()},{worker.pid}"
        try:
            if affinity is not None:
                psutil.Process(worker.pid).cpu_affinity(affinity)
            data = run(worker, args.weights, images, args.target, args.wait, args.threads, monitor)
            if affinity is not None:
                for process in (psutil.Process(), psutil.Process(worker.pid)):
                    if sorted(process.cpu_affinity()) != affinity:
                        raise RuntimeError("benchmark CPU affinity changed")
        finally:
            shutdown(worker)
    if worker.returncode:
        raise SystemExit(f"FOLO worker exited with {worker.returncode}")
    for case, row in data["measurements"].items():
        print(f"{case:14}  median {row['median_ms']:.3f} ms  p90 {row['p90_ms']:.3f} ms")
    record = record_json({
        "revision": revision, "git_dirty": dirty, "cpu_affinity": affinity, "monitored_cpus": monitor,
        "rustc": subprocess.check_output(["rustc", "--version"], text=True).strip(),
        "sha256": digests, "worker_sha256": hashlib.sha256(args.worker.read_bytes()).hexdigest(), **data,
    })
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(record, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
