"""Print the detector benchmark tables from the recorded timings."""

from __future__ import annotations

import contextlib, io, json, sys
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


def check_matched_runs(half: dict, full: dict) -> None:
    """Allow precision-specific tensor cores and timestamps, but require the same setup."""
    if (half["precision"], full["precision"]) != ("FP16", "FP32"):
        raise ValueError("expected an FP16 run followed by an FP32 run")
    for key in ("adapter", "backend", "driver"):
        if half["gpu"][key] != full["gpu"][key]:
            raise ValueError(f"matched runs disagree on GPU {key}")
    for key in ("sha256", "worker_sha256", "os", "python", "torch", "cuda", "cudnn", "ultralytics", "tf32",
                "val2017", "round_order", "imgsz", "rect", "batch", "conf", "max_det", "warmup_calls",
                "folo", "yolo_nms_iou"):
        if half[key] != full[key]:
            raise ValueError(f"matched runs disagree on {key}")


def matched_table() -> str:
    """Read both matched runs and show the same predictor settings side by side."""
    runs = [read_json(Path(__file__).with_name(f"results-matched-{p}.json")) for p in ("fp16", "fp32")]
    check_matched_runs(*runs)
    rows = []
    for size in ("n", "s"):
        for name, mode, label in (("folo-", "rank", "DFL-Rank"), ("folo-", "edges", "DFL-Rank + edges"),
                                  ("yolo26", "nms", "NMS"), ("yolo26", "e2e", "End-to-end")):
            values = [f(run["measurements"][f"{name}{size}/{mode}"][stat]) for run in runs
                      for stat in ("median_ms", "p90_ms")]
            rows.append([f"`{name}{size}`", label, *values])
    return table(["Detector", "Box selection", "FP16 median", "FP16 p90", "FP32 median", "FP32 p90"],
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
