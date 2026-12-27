"""Print the detector benchmark tables from the recorded timings."""

from __future__ import annotations

import contextlib, io, json, math, re, sys
from pathlib import Path

sys.path[:0] = [p for p in (str(Path(__file__).resolve().parents[1]),) if p not in sys.path]

from _common import md_table as table, read_json, replace_between_markers  # noqa: E402

SECTIONS = ("params", "gpu_fwd", "gpu_e2e", "cpu", "train_step", "train")
FOLO_MODEL_SIZE = {"yolo26n": ("2,624,064", "6.54"), "yolo26s": ("9,458,736", "21.59"), "yolo26m": ("20,114,672", "68.10")}
f = lambda x, nd=2: f"{x:.{nd}f}"
_emit = lambda title, head, rows: print(f"\n### {title}\n\n" + table(head, rows))


def contention_label(r: dict) -> str:
    load, errors = r.get("other_gpu_load_pct") or {}, r.get("contention_errors", 0)
    err = f" ({errors} failed queries)" if errors else ""
    if load: return ", ".join(f"{k} {v}%" for k, v in load.items()) + err
    return "none seen (legacy sampler)" if "contention_samples" not in r else ("unobserved" if r["contention_samples"] == 0 else "none") + err


def headline(d: dict) -> None:
    pick = lambda rows, **kw: [r for r in rows if all(r.get(k) == v for k, v in kw.items())]
    rows = []
    for m in d["params"]:
        fwd, e2e, cpu = d.get("gpu_fwd", []), d.get("gpu_e2e", []), pick(d.get("cpu", []), model=m)
        cf, ce = min(pick(cpu, kind="forward"), key=lambda r: r["median_ms"]), min([r for r in cpu if r["kind"].startswith("e2e")], key=lambda r: r["median_ms"])
        rows.append([
            m, f(pick(fwd, model=m, batch=1, precision="fp32", cudnn_benchmark=False)[0]["median_ms"]),
            f(pick(fwd, model=m, batch=1, precision="fp16", cudnn_benchmark=False)[0]["median_ms"]),
            f(min(r["median_ms"] for r in pick(fwd, model=m, batch=1))),
            f(pick(fwd, model=m, batch=16, precision="fp32", cudnn_benchmark=False)[0]["throughput_images_per_s"], 0),
            f(pick(fwd, model=m, batch=16, precision="fp16", cudnn_benchmark=False)[0]["throughput_images_per_s"], 0),
            f(pick(e2e, model=m, batch=1, precision="fp32")[0]["median_ms"]),
            f(pick(e2e, model=m, batch=16, precision="fp16")[0]["throughput_images_per_s"], 0),
            f"{f(cf['median_ms'], 1)} ({cf['threads']} thr)", f"{f(ce['median_ms'], 1)} ({ce['threads']} thr)",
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
            rows.append([r["model"], "AMP" if r["amp"] else "fp32 (TF32 convs)", f(r["throughput_images_per_s"], 0),
                         f(max(ips), 0) if ips else "not run", f"{f(min(ips), 0)}-{f(max(ips), 0)} ({len(runs)} runs)" if runs else "",
                         max((x["max_memory_allocated_mib"] for x in runs), default="")])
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
        for s in present: print(f"\n`{s}`:\n\n" + table(["item", "value"], envs[s]))
    if "params" in d:
        headline(d)
        _emit("Model size (Ultralytics `model.info()`, 640x640)",
              ["model", "params", "GFLOPs", "fused params", "fused GFLOPs", "FOLO params", "FOLO GFLOPs"],
              [[m, f"{p['params']:,}", f(p["gflops_640"], 1), f"{p['fused_params']:,}", f(p["fused_gflops_640"], 1), *FOLO_MODEL_SIZE.get(m, ("", ""))] for m, p in d["params"].items()])
    if "gpu_fwd" in d:
        _emit("GPU forward pass (input already on the GPU, ms; img/s = pipelined throughput)",
              ["model", "precision", "batch", "cudnn.benchmark", "median", "p90", "img/s", "other GPU load", "FOLO median"],
              [[r["model"], r["precision"], r["batch"], "on" if r["cudnn_benchmark"] else "off", f(r["median_ms"]), f(r["p90_ms"]), f(r["throughput_images_per_s"], 0), contention_label(r), ""] for r in d["gpu_fwd"]])
    if "gpu_e2e" in d:
        _emit("GPU end to end (Ultralytics predictor, decoded uint8 BGR 640x640 in, boxes on the host, ms)",
              ["model", "precision", "batch", "median", "p90", "img/s", "UL pre / inf / post per img", "other GPU load", "FOLO median"],
              [[r["model"], r["precision"], r["batch"], f(r["median_ms"]), f(r["p90_ms"]), f(r["throughput_images_per_s"], 0),
                " / ".join(f(r["ultralytics_speed_ms_per_image"][k]) for k in ("preprocess", "inference", "postprocess")), contention_label(r), ""] for r in d["gpu_e2e"]])
    if "cpu" in d:
        _emit("CPU, fp32, batch 1 (ms)", ["model", "kind", "torch threads", "median", "p90", "other procs' CPU cores", "FOLO median"],
              [[r["model"], r["kind"], r["threads"], f(r["median_ms"]), f(r["p90_ms"]), f(r["cpu_cores_busy"]["others"], 1) if "cpu_cores_busy" in r else "n/a", ""] for r in d["cpu"]])
    if "train_step" in d:
        _emit("Training step only (fixed batch 16 on the GPU, forward + loss + backward + SGD)",
              ["model", "precision", "median ms/step", "p90", "img/s", "peak alloc MiB", "other GPU load", "FOLO img/s"],
              [[r["model"], "AMP fp16" if r["amp"] else "fp32 (TF32 convs)", f(r["median_ms"], 1), f(r["p90_ms"], 1), f(r["throughput_images_per_s"], 0), r["max_memory_allocated_mib"], contention_label(r), ""] for r in d["train_step"]])
    if "train" in d:
        cfg = section_meta(d, "train")[1]
        n_epochs, n_img = cfg.get("epochs", 2), cfg["synthetic_dataset"]["train"]
        _emit(f"Ultralytics trainer (synthetic {n_img}-image set, batch 16 requested, workers 8, mosaic on, {n_epochs} epochs)",
              ["model", "precision", "run", "batch used", "median-batch equivalent img/s", f"epoch-{n_epochs} img/s",
               f"epoch-{n_epochs} median batch ms", f"other procs' CPU cores (epoch {n_epochs})", "other GPU load", "peak alloc MiB", "peak reserved MiB"],
              [[r["model"], "AMP" if r["amp"] else "fp32 (TF32 convs)", r.get("repeat", 0), r.get("effective_batch", r["batch"]),
                f(r["steady_images_per_s"], 0) if "steady_images_per_s" in r else "", f(r["epochs"][-1]["images_per_s"], 0),
                f(r["epochs"][-1]["median_batch_ms"], 1), f(r["epochs"][-1]["cpu_cores_busy"]["others"], 1) if r["epochs"][-1].get("cpu_cores_busy") else "n/a",
                contention_label(r), r.get("max_memory_allocated_mib", ""), r.get("max_memory_reserved_mib", "")] for r in d["train"]])


def check_matched_run(run: dict) -> None:
    """Validate the published one-thread comparison before rendering any numbers."""
    from baselines.matched_predict import CASES, schedule, summarize

    protocol = {"imgsz": 640, "rect": False, "batch": 1, "conf": 0.25, "max_det": 300, "warmup_calls": 32,
                "folo": {"fusion": "sebf", "score": "dfl-rank", "iou": 0.78}, "yolo_nms_iou": 0.70, "tf32": False}
    num = lambda v: type(v) in (int, float) and math.isfinite(v) and v >= 0
    colab, packed = read_json(Path(__file__).with_name("results-colab.json")), read_json(Path(__file__).with_name("results-blackwell.json"))
    expected = {"folo-n.folo": packed["folo_n_lean"]["sha256"], "folo-s.folo": packed["folo2_s_default"]["sha256"],
                "yolo26n.pt": colab["sha256"]["yolo26n.pt"], "yolo26s.pt": colab["sha256"]["yolo26s.pt"]}
    images = colab["inputs"]["inference_val2017"]

    def req(cond: bool, msg: str) -> None:
        if not cond: raise ValueError(msg)

    req(run.get("git_dirty") is False and bool(re.fullmatch("[0-9a-f]{40}", run.get("revision") or "")), "expected a clean, versioned benchmark checkout")
    for k, v in protocol.items():
        req(type(run[k]) is type(v) and run[k] == v, f"published protocol disagrees on {k}")
    req(set(run["sha256"]) == set(expected) and all(isinstance(d, str) and re.fullmatch("[0-9a-f]{64}", d) for d in [run["worker_sha256"], *run["sha256"].values()]),
        "expected SHA-256 digests for all four weights and the worker")
    req(run["sha256"] == expected, "weights differ from the published Blackwell or Colab checkpoints")
    req((run["device"], run["precision"], run["gpu"]) == ("cpu", "FP32", None), "expected an FP32 CPU run")
    req(all(type(run[k]) is int and run[k] == 1 for k in ("torch_threads", "rayon_threads", "opencv_threads")), "expected one thread in both predictors")
    req(run["cpu"] == "Intel(R) Core(TM) i7-14700KF" and run["logical_cpus"] == 28, "unexpected processor for the published comparison")
    req(run["cpu_affinity"] == [14] and run["monitored_cpus"] == [14, 15], "expected logical CPU 14 and load measurements on both siblings")
    req(run["round_order"] == schedule() and set(run["measurements"]) == set(CASES), "unexpected timing schedule")
    req(run["val2017"] == images and len(images) == 64 and len(set(images)) == 64, "expected the same 64 distinct photos in the original order")
    for case, rec in run["measurements"].items():
        req(rec == summarize([{"ns": ns, "boxes": b} for ns, b in zip(rec["round_ns"], rec["round_boxes"], strict=True)], 64), f"incorrect summary for {case}")
        req(len(set(rec["round_boxes"])) == 1 and rec["round_boxes"][0] != 0, f"inconsistent detection counts for {case}")
        req(max(rec["round_medians_ms"]) <= 1.10 * min(rec["round_medians_ms"]), f"{case} round medians differ by more than 10%")
    req(num(run["cpu_load_pct_at_start"]) and run["cpu_load_pct_at_start"] < 5, "CPU busy at start")
    req(len(run["telemetry"]) == len(run["round_order"]), "missing round telemetry")
    for row in run["telemetry"]:
        req(row["cpu_cores_busy"].keys() == run["measurements"].keys(), "missing CPU load measurements")
        for u in row["cpu_cores_busy"].values():
            req(all(num(u.get(k)) for k in ("ours", "others", "monitored_others")), "invalid CPU load measurement")
            req(0 < u["ours"] <= 1.02, "predictor CPU time inconsistent with one pinned thread")
            req(u["monitored_others"] <= 0.4, "too much background CPU use during a timed block")


def matched_table() -> str:
    """Show latency and between-round variation for each prediction mode."""
    run = read_json(Path(__file__).with_name("results-matched-cpu1.json"))
    check_matched_run(run)
    rows = []
    for size in ("n", "s"):
        for name, mode, label in (("folo-", "rank", "DFL-Rank"), ("folo-", "edges", "DFL-Rank + edges"), ("yolo26", "nms", "NMS"), ("yolo26", "e2e", "End-to-end")):
            e = run["measurements"][f"{name}{size}/{mode}"]
            t = e["round_medians_ms"]
            rows.append([f"`{name}{size}`", label, f(e["median_ms"]), f(e["p90_ms"]), f"{min(t):.2f}–{max(t):.2f}", e["round_boxes"][0]])
    return table(["Detector", "Box selection", "Median", "p90", "Round medians", "Boxes per round"], rows, "llrrrr")


if __name__ == "__main__":
    args = sys.argv[1:]
    if "--matched" in args:
        body = matched_table()
        if "--update" in args:
            replace_between_markers(args[args.index("--update") + 1], "<!-- matched-predict:begin -->", "<!-- matched-predict:end -->", "\n" + body + "\n\n")
        else:
            print(body)
        sys.exit()
    src = args[0] if args and not args[0].startswith("--") else "bench/baselines/results-rtx4080s.json"
    if "--update" in args:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf): main(src)
        replace_between_markers(args[args.index("--update") + 1], "<!-- tables:begin -->", "<!-- tables:end -->", buf.getvalue().strip() + "\n")
    else:
        main(src)
