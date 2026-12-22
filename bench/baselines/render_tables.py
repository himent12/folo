"""Print the detector benchmark tables from the recorded timings."""

from __future__ import annotations

import contextlib, io, json, math, re, sys
from pathlib import Path

sys.path[:0] = [p for p in (str(Path(__file__).resolve().parents[1]),) if p not in sys.path]

from _common import md_table as table, read_json, replace_between_markers  # noqa: E402

SECTIONS = ("params", "gpu_fwd", "gpu_e2e", "cpu", "train_step", "train")
FOLO_MODEL_SIZE = {"yolo26n": ("2,624,064", "6.54"), "yolo26s": ("9,458,736", "21.59"), "yolo26m": ("20,114,672", "68.10")}


def f(x, nd=2) -> str: return f"{x:.{nd}f}"
def _emit(title: str, head: list[str], rows: list[list]) -> None: print(f"\n### {title}\n\n" + table(head, rows))


def contention_label(r: dict) -> str:
    load, errors = r.get("other_gpu_load_pct") or {}, r.get("contention_errors", 0)
    err = f" ({errors} failed queries)" if errors else ""
    if load:
        return ", ".join(f"{k} {v}%" for k, v in load.items()) + err
    if "contention_samples" not in r:
        return "none seen (legacy sampler)"
    return ("unobserved" if r["contention_samples"] == 0 else "none") + err


def headline(d: dict) -> None:
    pick = lambda rows, **kw: [r for r in rows if all(r.get(k) == v for k, v in kw.items())]
    rows = []
    for m in d["params"]:
        fwd, e2e, cpu = d.get("gpu_fwd", []), d.get("gpu_e2e", []), pick(d.get("cpu", []), model=m)
        cpu_fwd = min(pick(cpu, kind="forward"), key=lambda r: r["median_ms"])
        cpu_e2e = min([r for r in cpu if r["kind"].startswith("e2e")], key=lambda r: r["median_ms"])
        rows.append([
            m, f(pick(fwd, model=m, batch=1, precision="fp32", cudnn_benchmark=False)[0]["median_ms"]),
            f(pick(fwd, model=m, batch=1, precision="fp16", cudnn_benchmark=False)[0]["median_ms"]),
            f(min(r["median_ms"] for r in pick(fwd, model=m, batch=1))),
            f(pick(fwd, model=m, batch=16, precision="fp32", cudnn_benchmark=False)[0]["throughput_images_per_s"], 0),
            f(pick(fwd, model=m, batch=16, precision="fp16", cudnn_benchmark=False)[0]["throughput_images_per_s"], 0),
            f(pick(e2e, model=m, batch=1, precision="fp32")[0]["median_ms"]),
            f(pick(e2e, model=m, batch=16, precision="fp16")[0]["throughput_images_per_s"], 0),
            f"{f(cpu_fwd['median_ms'], 1)} ({cpu_fwd['threads']} thr)", f"{f(cpu_e2e['median_ms'], 1)} ({cpu_e2e['threads']} thr)",
        ])
    _emit("Headline (medians; img/s = throughput)", [
        "model", "GPU fwd b1 fp32 ms", "GPU fwd b1 fp16 ms", "GPU fwd b1 best ms", "GPU fwd b16 fp32 img/s",
        "GPU fwd b16 fp16 img/s", "GPU e2e b1 fp32 ms", "GPU e2e b16 fp16 img/s", "CPU fwd b1 best ms", "CPU e2e b1 best ms",
    ], rows)
    if "train" in d or "train_step" in d:
        rows = []
        for r in d.get("train_step", []):
            runs = pick(d.get("train", []), model=r["model"], amp=r["amp"])
            ips = [x["epochs"][-1]["images_per_s"] for x in runs]
            rows.append([
                r["model"], "AMP" if r["amp"] else "fp32 (TF32 convs)", f(r["throughput_images_per_s"], 0),
                f(max(ips), 0) if ips else "not run", f"{f(min(ips), 0)}-{f(max(ips), 0)} ({len(runs)} runs)" if runs else "",
                max((x["max_memory_allocated_mib"] for x in runs), default=""),
            ])
        print("\n" + table(["model", "precision", "train step img/s", "trainer last-epoch img/s, best", "trainer range", "trainer peak alloc MiB"], rows))


def section_meta(d: dict, section: str) -> tuple[dict, dict]:
    return (m["environment"], m["config"]) if (m := d.get("sections_meta", {}).get(section)) else (d["environment"], d["config"])


def env_rows(env: dict) -> list[list[str]]:
    smi = env.get("nvidia_smi", {})
    return [
        ["GPU", f"{env['gpu']} ({smi.get('memory.total', '?')} MiB), driver {smi.get('driver_version', '?')}"],
        ["CPU", f"{env['cpu']} ({env['cpu_physical']} cores / {env['cpu_logical']} threads)"], ["OS", env["os"]],
        ["Python", env["python"]], ["torch", f"{env['torch']} (CUDA {env['torch_cuda']}, cuDNN {env['cudnn']})"], ["ultralytics", env["ultralytics"]],
    ]


def main(path: str) -> None:
    render(read_json(path))


def render(d: dict) -> None:
    present = [s for s in SECTIONS if s in d]
    envs = {s: env_rows(section_meta(d, s)[0]) for s in present}
    print("### Machine\n")
    if len({json.dumps(v) for v in envs.values()}) <= 1:
        print(table(["item", "value"], [*next(iter(envs.values()), env_rows(d["environment"])), ["sections", ", ".join(present)], ["date", d["date"]]]))
    else:
        for s in present:
            print(f"\n`{s}`:\n\n" + table(["item", "value"], envs[s]))
    if "params" in d:
        headline(d)
        _emit("Model size (Ultralytics `model.info()`, 640x640)",
              ["model", "params", "GFLOPs", "fused params", "fused GFLOPs", "FOLO params", "FOLO GFLOPs"],
              [[m, f"{p['params']:,}", f(p["gflops_640"], 1), f"{p['fused_params']:,}", f(p["fused_gflops_640"], 1),
                *FOLO_MODEL_SIZE.get(m, ("", ""))] for m, p in d["params"].items()])
    if "gpu_fwd" in d:
        _emit("GPU forward pass (input already on the GPU, ms; img/s = pipelined throughput)",
              ["model", "precision", "batch", "cudnn.benchmark", "median", "p90", "img/s", "other GPU load", "FOLO median"],
              [[r["model"], r["precision"], r["batch"], "on" if r["cudnn_benchmark"] else "off", f(r["median_ms"]),
                f(r["p90_ms"]), f(r["throughput_images_per_s"], 0), contention_label(r), ""] for r in d["gpu_fwd"]])
    if "gpu_e2e" in d:
        _emit("GPU end to end (Ultralytics predictor, decoded uint8 BGR 640x640 in, boxes on the host, ms)",
              ["model", "precision", "batch", "median", "p90", "img/s", "UL pre / inf / post per img", "other GPU load", "FOLO median"],
              [[r["model"], r["precision"], r["batch"], f(r["median_ms"]), f(r["p90_ms"]), f(r["throughput_images_per_s"], 0),
                " / ".join(f(r["ultralytics_speed_ms_per_image"][k]) for k in ("preprocess", "inference", "postprocess")),
                contention_label(r), ""] for r in d["gpu_e2e"]])
    if "cpu" in d:
        _emit("CPU, fp32, batch 1 (ms)",
              ["model", "kind", "torch threads", "median", "p90", "other procs' CPU cores", "FOLO median"],
              [[r["model"], r["kind"], r["threads"], f(r["median_ms"]), f(r["p90_ms"]),
                f(r["cpu_cores_busy"]["others"], 1) if "cpu_cores_busy" in r else "n/a", ""] for r in d["cpu"]])
    if "train_step" in d:
        _emit("Training step only (fixed batch 16 on the GPU, forward + loss + backward + SGD)",
              ["model", "precision", "median ms/step", "p90", "img/s", "peak alloc MiB", "other GPU load", "FOLO img/s"],
              [[r["model"], "AMP fp16" if r["amp"] else "fp32 (TF32 convs)", f(r["median_ms"], 1), f(r["p90_ms"], 1),
                f(r["throughput_images_per_s"], 0), r["max_memory_allocated_mib"], contention_label(r), ""] for r in d["train_step"]])
    if "train" in d:
        cfg = section_meta(d, "train")[1]
        n_epochs, n_img = cfg.get("epochs", 2), cfg["synthetic_dataset"]["train"]
        _emit(f"Ultralytics trainer (synthetic {n_img}-image set, batch 16 requested, workers 8, mosaic on, {n_epochs} epochs)",
              ["model", "precision", "run", "batch used", "median-batch equivalent img/s", f"epoch-{n_epochs} img/s",
               f"epoch-{n_epochs} median batch ms", f"other procs' CPU cores (epoch {n_epochs})",
               "other GPU load", "peak alloc MiB", "peak reserved MiB"],
              [[r["model"], "AMP" if r["amp"] else "fp32 (TF32 convs)", r.get("repeat", 0), r.get("effective_batch", r["batch"]),
                f(r["steady_images_per_s"], 0) if "steady_images_per_s" in r else "",
                f(r["epochs"][-1]["images_per_s"], 0), f(r["epochs"][-1]["median_batch_ms"], 1),
                f(r["epochs"][-1]["cpu_cores_busy"]["others"], 1) if r["epochs"][-1].get("cpu_cores_busy") else "n/a",
                contention_label(r), r.get("max_memory_allocated_mib", ""), r.get("max_memory_reserved_mib", "")]
               for r in d["train"]])


def check_matched_run(run: dict) -> None:
    """Validate the published one-thread comparison before rendering any numbers."""
    from baselines.matched_predict import CASES, schedule, summarize

    protocol = {
        "imgsz": 640, "rect": False, "batch": 1, "conf": 0.25, "max_det": 300, "warmup_calls": 32,
        "folo": {"fusion": "sebf", "score": "dfl-rank", "iou": 0.78}, "yolo_nms_iou": 0.70, "tf32": False,
    }
    files = {"folo-n.folo", "folo-s.folo", "yolo26n.pt", "yolo26s.pt"}

    def number(value):
        return type(value) in (int, float) and math.isfinite(value) and value >= 0

    if run.get("git_dirty") is not False or not re.fullmatch("[0-9a-f]{40}", run.get("revision") or ""):
        raise ValueError("expected a clean, versioned benchmark checkout")
    for key, value in protocol.items():
        if type(run[key]) is not type(value) or run[key] != value:
            raise ValueError(f"published protocol disagrees on {key}")
    if set(run["sha256"]) != files or not all(
        isinstance(d, str) and re.fullmatch("[0-9a-f]{64}", d)
        for d in [run["worker_sha256"], *run["sha256"].values()]
    ):
        raise ValueError("expected SHA-256 digests for all four weights and the worker")
    colab = read_json(Path(__file__).with_name("results-colab.json"))
    packed = read_json(Path(__file__).with_name("results-blackwell.json"))
    expected = {
        "folo-n.folo": packed["folo_n_lean"]["sha256"],
        "folo-s.folo": packed["folo2_s_default"]["sha256"],
        "yolo26n.pt": colab["sha256"]["yolo26n.pt"],
        "yolo26s.pt": colab["sha256"]["yolo26s.pt"],
    }
    if run["sha256"] != expected:
        raise ValueError("weights differ from the published Blackwell or Colab checkpoints")
    if (run["device"], run["precision"], run["gpu"]) != ("cpu", "FP32", None):
        raise ValueError("expected an FP32 CPU run")
    if any(type(run[k]) is not int or run[k] != 1 for k in ("torch_threads", "rayon_threads", "opencv_threads")):
        raise ValueError("expected one thread in both predictors")
    if run["cpu"] != "Intel(R) Core(TM) i7-14700KF" or run["logical_cpus"] != 28:
        raise ValueError("unexpected processor for the published comparison")
    if run["cpu_affinity"] != [14] or run["monitored_cpus"] != [14, 15]:
        raise ValueError("expected logical CPU 14 and load measurements on both siblings")
    if run["round_order"] != schedule() or set(run["measurements"]) != set(CASES):
        raise ValueError("unexpected timing schedule")
    images = colab["inputs"]["inference_val2017"]
    if run["val2017"] != images or len(images) != 64 or len(set(images)) != 64:
        raise ValueError("expected the same 64 distinct photos in the original order")
    for case, record in run["measurements"].items():
        calls = zip(record["round_ns"], record["round_boxes"], strict=True)
        blocks = [{"ns": ns, "boxes": boxes} for ns, boxes in calls]
        if record != summarize(blocks, 64):
            raise ValueError(f"incorrect summary for {case}")
        if len(set(record["round_boxes"])) != 1 or record["round_boxes"][0] == 0:
            raise ValueError(f"inconsistent detection counts for {case}")
        medians = record["round_medians_ms"]
        if max(medians) > 1.10 * min(medians):
            raise ValueError(f"{case} round medians differ by more than 10%")
    load = run["cpu_load_pct_at_start"]
    if not number(load) or load >= 5:
        raise ValueError("CPU busy at start")
    if len(run["telemetry"]) != len(run["round_order"]):
        raise ValueError("missing round telemetry")
    for row in run["telemetry"]:
        if row["cpu_cores_busy"].keys() != run["measurements"].keys():
            raise ValueError("missing CPU load measurements")
        for usage in row["cpu_cores_busy"].values():
            if any(not number(usage.get(k)) for k in ("ours", "others", "monitored_others")):
                raise ValueError("invalid CPU load measurement")
            # Process and CPU clocks are sampled separately and have finite resolution.
            if not 0 < usage["ours"] <= 1.02:
                raise ValueError("predictor CPU time inconsistent with one pinned thread")
            if usage["monitored_others"] > 0.4:
                raise ValueError("too much background CPU use during a timed block")


def matched_table() -> str:
    """Show latency and between-round variation for each prediction mode."""
    run = read_json(Path(__file__).with_name("results-matched-cpu1.json"))
    check_matched_run(run)
    rows = []
    for size in ("n", "s"):
        for name, mode, label in (("folo-", "rank", "DFL-Rank"), ("folo-", "edges", "DFL-Rank + edges"),
                                  ("yolo26", "nms", "NMS"), ("yolo26", "e2e", "End-to-end")):
            entry = run["measurements"][f"{name}{size}/{mode}"]
            times = entry["round_medians_ms"]
            rows.append([f"`{name}{size}`", label, f(entry["median_ms"]), f(entry["p90_ms"]),
                         f"{min(times):.2f}–{max(times):.2f}", entry["round_boxes"][0]])
    return table(["Detector", "Box selection", "Median", "p90", "Round medians", "Boxes per round"],
                 rows, "llrrrr")


if __name__ == "__main__":
    args = sys.argv[1:]
    if "--matched" in args:
        body = matched_table()
        if "--update" in args:
            replace_between_markers(args[args.index("--update") + 1], "<!-- matched-predict:begin -->",
                                    "<!-- matched-predict:end -->", "\n" + body + "\n\n")
        else:
            print(body)
        sys.exit()
    src = args[0] if args and not args[0].startswith("--") else "bench/baselines/results-rtx4080s.json"
    if "--update" in args:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            main(src)
        replace_between_markers(args[args.index("--update") + 1], "<!-- tables:begin -->", "<!-- tables:end -->", buf.getvalue().strip() + "\n")
    else:
        main(src)
