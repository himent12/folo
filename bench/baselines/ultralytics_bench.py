"""Measure the incumbent (Ultralytics YOLO26, PyTorch eager) so FOLO has numbers to beat."""

from __future__ import annotations

import argparse, json, os, platform, re, subprocess, sys, threading, time
from pathlib import Path

sys.path[:0] = [str(p) for p in (Path(__file__).resolve().parent, Path(__file__).resolve().parents[1]) if str(p) not in sys.path]

from _common import cli, isolate_ultralytics, read_json, write_json  # noqa: E402
from bench_timing import (  # noqa: E402,F401  (percentile, summarize: test_ultralytics_bench.py)
    cpu_cores_busy, cpu_snapshot, cpu_wait_seconds, percentile, summarize, summarize_training, time_cuda, time_host,
    wait_for_quiet_cpu,
)
from bench_workloads import IMGSZ, MODELS, TRAIN_MODELS, load_detection_model, make_dataset, predict_e2e, sample_images  # noqa: E402

os.environ["YOLO_AUTOINSTALL"] = "false"
BUSY_PCT, SECTIONS = 5.0, ("params", "gpu_fwd", "gpu_e2e", "cpu", "train_step", "train")


def nvidia_smi(*, single_gpu: bool = False) -> dict:
    q = "name,driver_version,memory.used,memory.total,utilization.gpu,clocks.sm,clocks.max.sm,power.draw,temperature.gpu"
    try:
        out = subprocess.run(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10).stdout.strip()
        if single_gpu and len(out.splitlines()) != 1:
            return {"error": "matched prediction requires one physical GPU"}
        return dict(zip(q.split(","), (v.strip() for v in out.splitlines()[0].split(","))))
    except Exception as e:
        return {"error": str(e)}


def our_pids() -> set[int]:
    return {4, os.getpid(), *(int(p) for p in os.environ.get("FOLO_BENCH_PIDS", "").split(",") if p)}


def proc_label(pid: int) -> str:
    try:
        import psutil
        return f"pid {pid} {psutil.Process(pid).name()}"
    except Exception:
        return f"pid {pid}"


def foreign_gpu_load(budget_s: float | None = None) -> dict[str, float] | None:
    ours, load = our_pids(), {}
    ps = r"(Get-Counter '\GPU Engine(*)\Utilization Percentage').CounterSamples | Where-Object CookedValue -gt 0.5 | ForEach-Object { $_.InstanceName + ' ' + $_.CookedValue }"
    cmd, timeout = (["powershell", "-NoProfile", "-Command", ps], 30) if sys.platform == "win32" else (["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], 10)
    if budget_s is not None:
        timeout = min(timeout, budget_s)
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.SubprocessError):
        return None
    if res.returncode != 0:
        return None
    if sys.platform == "win32":
        for line in res.stdout.splitlines():
            if (m := re.match(r"pid_(\d+)_\S+\s+([\d.,]+)$", line.strip())) and (pid := int(m.group(1))) not in ours:
                load[pid] = load.get(pid, 0.0) + float(m.group(2).replace(",", "."))
    else:
        for tok in res.stdout.split():
            if tok.strip().isdigit() and (pid := int(tok)) not in ours:
                load[pid] = 100.0
    return {proc_label(pid): round(v, 1) for pid, v in load.items() if v > BUSY_PCT}


class ContentionWatch(threading.Thread):
    def __init__(self, gap_s: float = 0.5):
        super().__init__(daemon=True)
        self.gap_s, self.lock, self.samples = gap_s, threading.Lock(), []
        self.window_start, self.paused = time.perf_counter(), threading.Event()

    def run(self) -> None:
        while True:
            if not self.paused.is_set():
                t0, load = time.perf_counter(), foreign_gpu_load()
                with self.lock:
                    self.samples.append((t0, time.perf_counter(), load))
            time.sleep(self.gap_s)

    def tag(self, row: dict) -> dict:
        now = time.perf_counter()
        with self.lock:
            hits = [load for t0, t1, load in self.samples if t1 > self.window_start and t0 < now]
            ok, peak = [h for h in hits if h is not None], {}
            for load in ok:
                for k, v in load.items():
                    peak[k] = max(peak.get(k, 0.0), v)
            row.update(other_gpu_load_pct=dict(sorted(peak.items())), contention_samples=len(ok), contention_errors=len(hits) - len(ok))
            self.samples, self.window_start = [s for s in self.samples if s[1] > now - 60], now
        return row

    def reset(self) -> None:
        with self.lock:
            self.window_start = time.perf_counter()


WATCH = ContentionWatch()


def wait_for_quiet_gpu(max_wait_s: float, max_failures: int = 3) -> dict[str, float] | None:
    """Return the last observed load. A zero wait requests just one sample."""
    t0, failures = time.perf_counter(), 0
    deadline = t0 + max_wait_s
    load = foreign_gpu_load(max_wait_s if max_wait_s > 0 else None)
    while load != {} and (remaining := deadline - time.perf_counter()) > 0:
        if load is None:
            if (failures := failures + 1) >= max_failures:
                print("[wait] GPU load unknown after repeated query failures", flush=True)
                break
            delay = 5
        else:
            failures = 0
            print(f"[wait] GPU busy: {load} (% engine use); waited {max_wait_s - remaining:.0f} s", flush=True)
            delay = 20
        time.sleep(min(delay, remaining))
        remaining = deadline - time.perf_counter()
        if remaining <= 0:
            break
        load = foreign_gpu_load(remaining)
    if load:
        print(f"[wait] GPU still busy after {time.perf_counter() - t0:.0f} s: {load}", flush=True)
    WATCH.reset()
    return load


def cpu_name() -> str:
    if sys.platform == "win32":
        try:
            if out := subprocess.run(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"],
                                     capture_output=True, text=True, timeout=20).stdout.strip():
                return out
        except Exception:
            pass
    if sys.platform.startswith("linux"):
        try:
            for line in Path("/proc/cpuinfo").read_text().splitlines():
                if line.partition(":")[0].strip() == "model name":
                    return line.partition(":")[2].strip()
        except OSError:
            pass
    return platform.processor()


def environment() -> dict:
    import cv2, numpy, psutil, torch, ultralytics

    return {
        "python": sys.version.split()[0], "torch": torch.__version__, "torch_cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(), "ultralytics": ultralytics.__version__, "numpy": numpy.__version__,
        "opencv": cv2.__version__, "os": platform.platform(), "cpu": cpu_name(), "cpu_logical": os.cpu_count(),
        "cpu_physical": psutil.cpu_count(logical=False), "torch_default_threads": torch.get_num_threads(),
        "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "nvidia_smi": nvidia_smi(), "other_gpu_load_at_start": foreign_gpu_load(),
        "tf32_defaults": {"cudnn.allow_tf32": torch.backends.cudnn.allow_tf32, "cuda.matmul.allow_tf32": torch.backends.cuda.matmul.allow_tf32},
    }


def _infer(m, x, torch):
    with torch.inference_mode():
        return m(x)


def section_params(weights_dir: Path) -> dict:
    from ultralytics import YOLO

    out = {}
    for name in MODELS:
        m = YOLO(str(weights_dir / f"{name}.pt")).model.float()
        n_l, n_p, _, gflops = m.info(verbose=True, imgsz=IMGSZ)
        m.fuse(verbose=False)
        f_l, f_p, _, f_gflops = m.info(verbose=True, imgsz=IMGSZ)
        out[name] = {"layers": n_l, "params": n_p, "gflops_640": round(gflops, 3), "fused_layers": f_l,
                     "fused_params": f_p, "fused_gflops_640": round(f_gflops, 3), "nc": len(m.names)}
        print(f"[params] {name}: {n_p:,} params, {gflops:.1f} GFLOPs (fused {f_p:,}, {f_gflops:.1f})", flush=True)
    return out


def section_gpu_fwd(weights_dir: Path, quick: bool) -> list[dict]:
    import torch

    rows = []
    for name in MODELS:
        for precision in ("fp32", "fp32-strict", "fp16"):
            half = precision == "fp16"
            m = load_detection_model(weights_dir / f"{name}.pt", "cuda", half)
            for bench_on in (False, True):
                torch.backends.cudnn.benchmark, torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32 = bench_on, precision != "fp32-strict", False
                for batch in (1, 16):
                    x = torch.rand(batch, 3, IMGSZ, IMGSZ, device="cuda", dtype=torch.half if half else torch.float)
                    iters = (100 if batch == 1 else 30) // (4 if quick else 1)
                    r = time_cuda(lambda m=m, x=x, torch=torch: _infer(m, x, torch), batch, warmup=25 if batch == 1 else 10, iters=iters, tp_iters=iters)
                    r.update(model=name, precision=precision, batch=batch, cudnn_benchmark=bench_on)
                    rows.append(WATCH.tag(r))
                    print(f"[gpu_fwd] {name} {precision:11s} b{batch:<2d} cudnn.bench={int(bench_on)}: median {r['median_ms']:.3f} ms, p90 {r['p90_ms']:.3f} ms, {r['throughput_images_per_s']:.0f} img/s", flush=True)
            del m; torch.cuda.empty_cache()
    torch.backends.cudnn.benchmark, torch.backends.cudnn.allow_tf32 = False, True
    return rows


def section_gpu_e2e(weights_dir: Path, data_dir: Path, quick: bool) -> list[dict]:
    import torch

    torch.backends.cudnn.benchmark = False
    images, rows = sample_images(data_dir, 16), []
    for name in MODELS:
        for precision in ("fp32", "fp16"):
            for batch in (1, 16):
                iters = (100 if batch == 1 else 30) // (4 if quick else 1)
                r = predict_e2e(weights_dir / f"{name}.pt", "cuda:0", precision == "fp16", batch, images, 10 if batch == 1 else 5, iters)
                r.update(model=name, precision=precision, batch=batch)
                rows.append(WATCH.tag(r))
                print(f"[gpu_e2e] {name} {precision} b{batch:<2d}: median {r['median_ms']:.3f} ms, p90 {r['p90_ms']:.3f} ms, {r['throughput_images_per_s']:.0f} img/s, ul speed {r['ultralytics_speed_ms_per_image']}", flush=True)
                torch.cuda.empty_cache()
    return rows


def section_cpu(weights_dir: Path, data_dir: Path, threads: list[int], quick: bool, max_wait_s: float) -> list[dict]:
    import torch

    images, rows, default_threads = sample_images(data_dir, 1), [], torch.get_num_threads()
    WATCH.paused.set(); time.sleep(3.0)

    def measure(fn, extra: dict) -> dict:
        load, c0 = wait_for_quiet_cpu(max_wait_s), cpu_snapshot()
        r = fn()
        r.update(cpu_cores_busy=cpu_cores_busy(c0, cpu_snapshot()), precision="fp32", batch=1, system_cpu_pct_before=load, **extra)
        rows.append(r)
        return r

    cpu_iters = {"yolo26n": 50, "yolo26s": 30, "yolo26m": 20}
    mem_fmt = "channels_last" if torch.backends.mkldnn.is_available() else "contiguous"
    for nt in threads:
        torch.set_num_threads(nt)
        for name in MODELS:
            iters = cpu_iters[name] // (4 if quick else 1)
            m, x = load_detection_model(weights_dir / f"{name}.pt", "cpu", False), torch.rand(1, 3, IMGSZ, IMGSZ)
            r = measure(lambda: time_host(lambda m=m, x=x, torch=torch: _infer(m, x, torch), 1, warmup=5, iters=iters), dict(model=name, threads=nt, kind="forward", memory_format=mem_fmt))
            print(f"[cpu] {name} fwd threads={nt}: median {r['median_ms']:.2f} ms, p90 {r['p90_ms']:.2f} ms (cpu load before {r['system_cpu_pct_before']}%)", flush=True)
            r = measure(lambda: predict_e2e(weights_dir / f"{name}.pt", "cpu", False, 1, images, 3, iters, threads=nt), dict(model=name, threads=nt, kind="e2e"))
            print(f"[cpu] {name} e2e threads={nt}: median {r['median_ms']:.2f} ms, p90 {r['p90_ms']:.2f} ms", flush=True)
    for name in MODELS:
        r = measure(lambda: predict_e2e(weights_dir / f"{name}.pt", "cpu", False, 1, images, 3, cpu_iters[name] // (4 if quick else 1), threads=None),
                    dict(model=name, kind="e2e-ultralytics-default"))
        r["threads"] = r["torch_threads_seen"][-1]
        print(f"[cpu] {name} e2e UL default ({r['torch_threads_seen']} threads): median {r['median_ms']:.2f} ms", flush=True)
    torch.set_num_threads(default_threads); WATCH.reset(); WATCH.paused.clear()
    return rows


def section_train_step(weights_dir: Path, quick: bool) -> list[dict]:
    import torch
    from ultralytics import YOLO
    from ultralytics.cfg import get_cfg

    torch.backends.cudnn.benchmark = False
    g, rows, batch = torch.Generator().manual_seed(0), [], 16
    for name in TRAIN_MODELS:
        for amp in (True, False):
            m = YOLO(str(weights_dir / f"{name}.pt")).model.float().cuda().train()
            for p in m.parameters():
                p.requires_grad_(True)
            m.args, per_img = get_cfg(), 8
            n = batch * per_img
            bboxes = torch.cat([torch.rand(n, 2, generator=g) * 0.8 + 0.1, torch.rand(n, 2, generator=g) * 0.15 + 0.03], 1).cuda()
            targets = {
                "img": torch.rand(batch, 3, IMGSZ, IMGSZ, generator=g).cuda(),
                "batch_idx": torch.arange(batch).repeat_interleave(per_img).float().cuda(),
                "cls": torch.randint(0, len(m.names), (n, 1), generator=g).float().cuda(),
                "bboxes": bboxes,
            }
            opt, scaler = torch.optim.SGD(m.parameters(), lr=1e-3, momentum=0.937, nesterov=True, weight_decay=5e-4), torch.amp.GradScaler("cuda", enabled=amp)
            torch.cuda.reset_peak_memory_stats()

            def step(m=m, opt=opt, scaler=scaler, amp=amp, targets=targets):
                with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                    loss, _ = m.loss(targets)
                scaler.scale(loss.sum()).backward(); scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)

            iters = 30 // (3 if quick else 1)
            r = time_cuda(step, batch, warmup=10, iters=iters, tp_iters=iters)
            r.update(model=name, amp=amp, batch=batch, max_memory_allocated_mib=round(torch.cuda.max_memory_allocated() / 2**20),
                     max_memory_reserved_mib=round(torch.cuda.max_memory_reserved() / 2**20))
            rows.append(WATCH.tag(r))
            print(f"[train_step] {name} amp={int(amp)}: median {r['median_ms']:.2f} ms/step, {r['throughput_images_per_s']:.0f} img/s, peak alloc {r['max_memory_allocated_mib']} MiB", flush=True)
            del m, opt, targets; torch.cuda.empty_cache()
    return rows


def train_one(weights: Path, data_yaml: Path, work_dir: Path, amp: bool, epochs: int, out_json: Path) -> None:
    import torch
    from ultralytics import YOLO

    WATCH.start(); torch.cuda.reset_peak_memory_stats()
    model, stamps, counts, epoch_wall, epoch_cpu, mem, state = YOLO(str(weights)), {}, {}, {}, {}, {}, {"pending": 0}

    def on_train_start(tr):
        orig = tr.preprocess_batch
        tr.preprocess_batch = lambda b: (state.__setitem__("pending", int(b["img"].shape[0])), orig(b))[1]

    def on_epoch_start(tr):
        torch.cuda.synchronize()
        epoch_wall[tr.epoch], epoch_cpu[tr.epoch], stamps[tr.epoch], counts[tr.epoch] = [time.perf_counter()], [cpu_snapshot()], [time.perf_counter()], []

    def on_batch_end(tr):
        torch.cuda.synchronize()
        stamps[tr.epoch].append(time.perf_counter()); counts[tr.epoch].append(state["pending"])

    def on_epoch_end(tr):
        torch.cuda.synchronize()
        epoch_wall[tr.epoch].append(time.perf_counter()); epoch_cpu[tr.epoch].append(cpu_snapshot()); state["batch_size"] = tr.batch_size
        mem.update(max_memory_allocated_mib=round(torch.cuda.max_memory_allocated() / 2**20),
                   max_memory_reserved_mib=round(torch.cuda.max_memory_reserved() / 2**20),
                   nvidia_smi_memory_used_mib=nvidia_smi().get("memory.used"))

    for ev, cb in (("on_train_start", on_train_start), ("on_train_epoch_start", on_epoch_start),
                   ("on_train_batch_end", on_batch_end), ("on_train_epoch_end", on_epoch_end)):
        model.add_callback(ev, cb)
    batch, t0 = 16, time.perf_counter()
    model.train(data=str(data_yaml), imgsz=IMGSZ, epochs=epochs, batch=batch, workers=8, amp=amp, device=0,
                optimizer="MuSGD", close_mosaic=0, val=False, plots=False, save=False,
                project=str(work_dir / "runs"), name=f"{weights.stem}-amp{int(amp)}", exist_ok=True, verbose=False, seed=0)
    total_train_call_s = round(time.perf_counter() - t0, 2)
    write_json(out_json, {
        "model": weights.stem, "amp": amp, "batch": batch, "effective_batch": state.get("batch_size", batch),
        "imgsz": IMGSZ, "workers": 8, **summarize_training(stamps, counts, epoch_wall, epoch_cpu),
        "total_train_call_s": total_train_call_s, **mem, **WATCH.tag({}),
    }, indent=2)


def section_train(weights_dir: Path, work_dir: Path, data_yaml: Path, epochs: int, max_wait_s: float, repeats: int) -> list[dict]:
    runs, rows = [(m, True) for m in TRAIN_MODELS] + [("yolo26n", False)], []
    for rep_i, (name, amp) in [(i, r) for i in range(repeats) for r in runs]:
        out = work_dir / f"train-{name}-amp{int(amp)}-r{rep_i}.json"
        out.unlink(missing_ok=True)
        cmd = [sys.executable, str(Path(__file__).resolve()), "--_train-one", str(weights_dir / f"{name}.pt"),
               "--amp", str(int(amp)), "--epochs", str(epochs), "--work-dir", str(work_dir),
               "--_data-yaml", str(data_yaml), "--_out-json", str(out)]
        cpu_load = wait_for_quiet_cpu(min(max_wait_s, 600), below_pct=20.0)
        wait_for_quiet_gpu(max_wait_s)
        print(f"[train] {name} amp={int(amp)} (cpu load before {cpu_load}%) ...", flush=True)
        subprocess.run(cmd, check=True, cwd=work_dir)
        WATCH.reset()
        r = {**read_json(out), "repeat": rep_i, "system_cpu_pct_before": cpu_load}
        rows.append(r)
        last = r["epochs"][-1]
        print(f"[train] {name} amp={int(amp)} r{rep_i}: median-batch equivalent {r['steady_images_per_s']:.0f} img/s, "
              f"last epoch {last['images_per_s']:.0f} img/s (median batch {last['median_batch_ms']:.1f} ms), "
              f"peak reserved {r.get('max_memory_reserved_mib')} MiB", flush=True)
    return rows


_CLI_ARGS = (
    ("--weights-dir", {"type": Path, "default": Path(".")}), ("--work-dir", {"type": Path, "default": Path("D:/folo-bench")}),
    ("--out", {"type": Path, "default": Path("bench/baselines/results.json")}), ("--sections", {"default": ",".join(SECTIONS)}),
    ("--cpu-threads", {"default": "", "help": "comma list, default: logical cores, physical cores, 8"}),
    ("--n-train", {"type": int, "default": 512}), ("--n-val", {"type": int, "default": 64}),
    ("--epochs", {"type": int, "default": 2}), ("--train-repeats", {"type": int, "default": 2}),
    ("--train-append", {"action": "store_true"}), ("--quick", {"action": "store_true"}),
    ("--max-wait", {"type": cpu_wait_seconds, "default": 3600, "help": "zero or at least 0.5 seconds"}), ("--amp", {"type": int, "default": 1, "help": argparse.SUPPRESS}),
    ("--_train-one", {"dest": "train_one", "type": Path, "help": argparse.SUPPRESS}),
    ("--_out-json", {"dest": "out_json", "type": Path, "help": argparse.SUPPRESS}),
    ("--_data-yaml", {"dest": "data_yaml", "type": Path, "help": argparse.SUPPRESS}),
)


def main() -> None:
    args = cli(_CLI_ARGS, __doc__, raw=True)
    work_dir = args.work_dir.resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    isolate_ultralytics(work_dir)
    seed, data_dir = 0, work_dir / f"data-{args.n_train}-{args.n_val}-seed0"
    os.environ["FOLO_BENCH_PIDS"] = ",".join(p for p in (os.environ.get("FOLO_BENCH_PIDS"), str(os.getpid())) if p)
    if args.train_one:
        train_one(args.train_one, args.data_yaml, work_dir, bool(args.amp), args.epochs, args.out_json)
        return

    import psutil, torch

    sections, weights_dir = [s.strip() for s in args.sections.split(",") if s.strip()], args.weights_dir.resolve()
    if missing := [f"{m}.pt" for m in dict.fromkeys(MODELS + TRAIN_MODELS) if not (weights_dir / f"{m}.pt").is_file()]:
        raise SystemExit(f"missing weights in {weights_dir}: {', '.join(missing)}")
    if "train" in sections and args.n_train < 16 * 8:
        raise SystemExit("--n-train must give at least 8 batches of 16 per epoch for the steady-state statistics")
    data_yaml = make_dataset(data_dir, args.n_train, args.n_val, seed)
    threads = [int(t) for t in args.cpu_threads.split(",")] if args.cpu_threads else list(dict.fromkeys([os.cpu_count(), psutil.cpu_count(logical=False), 8]))
    env = environment()
    config = {"imgsz": IMGSZ, "models": MODELS, "train_models": TRAIN_MODELS, "epochs": args.epochs, "quick": args.quick,
              "cpu_threads": threads, "synthetic_dataset": {"train": args.n_train, "val": args.n_val, "seed": seed, "classes": 3, "path": str(data_dir)}}
    results: dict = {"schema": 2, "date": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "environment": env, "config": config, "sections_meta": {}, "gpu_state": {}}
    prev: dict = {}
    if args.out.exists():
        prev = read_json(args.out)
        prev_meta = prev.get("sections_meta", {})
        for k in SECTIONS:
            if k in prev and (k not in sections or (k == "train" and args.train_append)):
                results["sections_meta"][k] = prev_meta.get(k, {"environment": prev["environment"], "config": prev["config"], "backfilled": True})
            if k in prev and k not in sections:
                results[k] = prev[k]
        results["gpu_state"] = {k: v for k, v in prev.get("gpu_state", {}).items() if k not in sections}
        if args.train_append and "train" in sections and "train" in results["sections_meta"]:
            tkey = lambda m: (m["environment"]["torch"], m["environment"]["ultralytics"], m["environment"]["gpu"], m["environment"]["cpu"],
                              m["config"]["synthetic_dataset"]["train"], m["config"]["synthetic_dataset"]["val"], m["config"].get("epochs", 2), m["config"]["quick"])
            if tkey(results["sections_meta"]["train"]) != tkey({"environment": env, "config": config}):
                raise SystemExit("--train-append: the existing train runs used a different environment or config")

    def run_train():
        prev_runs = prev.get("train", []) if args.train_append else []
        new = section_train(weights_dir, work_dir, data_yaml, args.epochs, args.max_wait, args.train_repeats)
        first = max((r["repeat"] for r in prev_runs), default=-1) + 1
        return prev_runs + [{**r, "repeat": r["repeat"] + first} for r in new]

    runners = {
        "params": lambda: section_params(weights_dir), "gpu_fwd": lambda: section_gpu_fwd(weights_dir, args.quick),
        "gpu_e2e": lambda: section_gpu_e2e(weights_dir, data_dir, args.quick),
        "cpu": lambda: section_cpu(weights_dir, data_dir, threads, args.quick, min(args.max_wait, 120)),
        "train_step": lambda: section_train_step(weights_dir, args.quick), "train": run_train,
    }
    WATCH.start()
    for s in sections:
        if s not in runners:
            raise SystemExit(f"unknown section {s!r}")
        still_busy = wait_for_quiet_gpu(args.max_wait) if s not in ("params", "cpu") else {}
        t0, before = time.perf_counter(), nvidia_smi()
        results[s] = runners[s]()
        rows = results[s] if isinstance(results[s], list) else []
        results["gpu_state"][s] = {
            "before": before, "after": nvidia_smi(), "other_gpu_load_at_start": still_busy,
            "rows_with_other_gpu_load": sum(bool(r.get("other_gpu_load_pct")) for r in rows),
            "rows_unobserved": sum(r.get("contention_samples") == 0 for r in rows),
            "section_wall_s": round(time.perf_counter() - t0, 1), "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        }
        if not (s == "train" and args.train_append and "train" in results["sections_meta"]):
            results["sections_meta"][s] = {"environment": env, "config": config}
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        write_json(args.out, results, indent=2, trailing_nl=True)
        print(f"== {s} done in {time.perf_counter() - t0:.1f} s -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
