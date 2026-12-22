"""Timing helpers of ultralytics_bench.py: latency/throughput (CUDA or host), training throughput, CPU usage."""

from __future__ import annotations

import math, statistics, time


def percentile(values: list[float], q: float) -> float:
    """The sorted value at index round(q * (n - 1)), q in [0, 1]."""
    v = sorted(values)
    return v[min(len(v) - 1, int(round(q * (len(v) - 1))))]


def summarize(ms: list[float], batch: int) -> dict:
    med = statistics.median(ms)
    return {
        "iters": len(ms), "median_ms": round(med, 4), "p90_ms": round(percentile(ms, 0.9), 4),
        "min_ms": round(min(ms), 4), "mean_ms": round(statistics.fmean(ms), 4),
        "images_per_s_at_median": round(batch * 1000.0 / med, 2),
    }


def _time_loop(fn, batch: int, warmup: int, iters: int, sync=None) -> tuple[dict, float]:
    for _ in range(warmup):
        fn()
    if sync:
        sync()
    ms, t_all = [], time.perf_counter()
    for _ in range(iters):
        if sync:
            sync()
        t0 = time.perf_counter()
        fn()
        if sync:
            sync()
        ms.append((time.perf_counter() - t0) * 1e3)
    elapsed = time.perf_counter() - t_all
    return summarize(ms, batch), elapsed


def time_cuda(fn, batch: int, warmup: int, iters: int, tp_iters: int) -> dict:
    """Latency: sync on both sides of each call. Throughput: tp_iters back to back, one final sync."""
    import torch

    sync = torch.cuda.synchronize
    res, _ = _time_loop(fn, batch, warmup, iters, sync)
    sync()
    t0 = time.perf_counter()
    for _ in range(tp_iters):
        fn()
    sync()
    return {**res, "throughput_images_per_s": round(batch * tp_iters / (time.perf_counter() - t0), 2), "throughput_iters": tp_iters}


def time_host(fn, batch: int, warmup: int, iters: int) -> dict:
    """For calls that end on the host (fn must block until its result is on the CPU)."""
    res, total = _time_loop(fn, batch, warmup, iters)
    return {**res, "throughput_images_per_s": round(batch * iters / total, 2)}


# Windows CPU counters advance in ticks. A sub-tick interval can look perfectly idle.
MIN_CPU_SAMPLE_S = 0.5


def cpu_wait_seconds(value: str | float) -> float:
    """Allow one sample without retries (zero), or a budget for at least one reliable sample."""
    seconds = float(value)
    if seconds == 0 or (math.isfinite(seconds) and seconds >= MIN_CPU_SAMPLE_S):
        return seconds
    raise ValueError("CPU wait must be zero or at least 0.5 seconds")


def wait_for_quiet_cpu(max_wait_s: float, below_pct: float = 15.0, cpus: list[int] | None = None) -> float:
    """Sample whole-host load, or the busiest monitored processor for a pinned run."""
    import psutil

    def sample(seconds):
        if cpus is None:
            return psutil.cpu_percent(interval=seconds)
        loads = psutil.cpu_percent(interval=seconds, percpu=True)
        return max(loads[i] for i in cpus)

    t0 = time.perf_counter()
    budget = cpu_wait_seconds(max_wait_s) or 1.0
    load = sample(min(1.0, budget))
    if max_wait_s <= 0:
        return load
    while load >= below_pct and (remaining := budget - (time.perf_counter() - t0)) > 0:
        if 10 <= int(budget - remaining) % 60 < 13:
            print(f"[wait] CPU busy: {load}%; waited {budget - remaining:.0f} s", flush=True)
        time.sleep(min(2, remaining))
        remaining = budget - (time.perf_counter() - t0)
        if remaining < MIN_CPU_SAMPLE_S:
            break
        load = sample(min(1.0, remaining))
    return load


def cpu_snapshot(worker_pid: int | None = None, cpus: list[int] | None = None) -> tuple[float, ...]:
    """Wall, system, benchmark and optionally monitored CPU-seconds. Exclude monitoring helpers."""
    import psutil

    t, ours, me = psutil.cpu_times(), 0.0, psutil.Process()
    children = [psutil.Process(worker_pid)] if worker_pid is not None else me.children(recursive=True)
    for p in [me, *children]:
        try:
            c = p.cpu_times()
            ours += c.user + c.system
        except psutil.Error:
            # A short-lived child of the original benchmark may have exited. Both
            # resident predictors must remain measurable throughout a matched run.
            if worker_pid is not None:
                raise

    def busy(times):
        seconds = times.user + times.system
        if worker_pid is not None:
            # Include background tasks, interrupt handling and time stolen from a virtual CPU.
            seconds += sum(getattr(times, name, 0.0) for name in ("nice", "irq", "softirq", "steal"))
        return seconds

    snapshot = (time.perf_counter(), busy(t), ours)
    if cpus is None:
        return snapshot
    per_cpu = psutil.cpu_times(percpu=True)
    return (*snapshot, sum(busy(per_cpu[i]) for i in cpus))


def cpu_cores_busy(a: tuple[float, ...], b: tuple[float, ...]) -> dict:
    wall = b[0] - a[0]
    ours = b[2] - a[2]

    def others(index):
        return round(max(0.0, (b[index] - a[index]) - ours) / wall, 2)

    result = {"ours": round(ours / wall, 2), "others": others(1)}
    if len(a) == 4:
        result["monitored_others"] = others(3)
    return result


def summarize_training(stamps: dict[int, list[float]], counts: dict[int, list[int]],
                       epoch_wall: dict[int, list[float]], epoch_cpu: dict[int, list[tuple[float, float, float]]]) -> dict:
    """Per-epoch and steady-state statistics from batch-end timestamps (s) and per-batch image counts."""
    epochs_out, all_rates, all_dts, first_epoch = [], [], [], min(stamps)
    for e in sorted(stamps):
        s, n = stamps[e], counts[e]
        if len(n) != len(s) - 1:
            raise ValueError(f"epoch {e}: {len(s) - 1} batch timestamps but {len(n)} batch sizes")
        dts = [(b - a) * 1e3 for a, b in zip(s, s[1:])]
        rates, wall = [k * 1000 / dt for k, dt in zip(n, dts)], epoch_wall[e][1] - epoch_wall[e][0]
        steady, first = slice(2, None), slice(5, None) if e == first_epoch else slice(None)
        all_rates += rates[first]; all_dts += dts[first]
        epochs_out.append({
            "epoch": e, "batches": len(dts), "images": sum(n), "wall_s": round(wall, 3),
            "images_per_s": round(sum(n) / wall, 2), "median_batch_ms": round(statistics.median(dts[steady]), 3),
            "p90_batch_ms": round(percentile(dts[steady], 0.9), 3), "images_per_s_at_median_batch": round(statistics.median(rates[steady]), 2),
            "cpu_cores_busy": cpu_cores_busy(*epoch_cpu[e]),
        })
    return {
        "epochs": epochs_out, "steady_batches": len(all_dts),
        "steady_median_batch_ms": round(statistics.median(all_dts), 3), "steady_images_per_s": round(statistics.median(all_rates), 2),
    }
