"""Fine-tune an Ultralytics model on the benchmark datasets and score every run with the common scorer."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time
import urllib.request

sys.path[:0] = [p for p in (str(Path(__file__).resolve().parent),) if p not in sys.path]

import common  # noqa: E402
import datasets  # noqa: E402
import scorer  # noqa: E402

ASSETS_URL = "https://github.com/ultralytics/assets/releases/download/v8.4.0"
KNOWN_SHA256 = {"yolo26n.pt": "9b09cc8bf347f0fc8a5f7657480587f25db09b34bf33b0652110fb03a8ad4fef"}
os.environ["YOLO_AUTOINSTALL"] = "false"


def isolate_ultralytics(work_dir: Path, weights: Path) -> None:
    assert "ultralytics" not in sys.modules, "isolate_ultralytics() must run before ultralytics is imported"
    os.environ["YOLO_CONFIG_DIR"] = str(work_dir / "ultralytics-config")
    (work_dir / "weights").mkdir(parents=True, exist_ok=True)
    if weights.name == "yolo26n.pt" and not (work_dir / "weights" / "yolo26n.pt").is_file():
        shutil.copyfile(weights, work_dir / "weights" / "yolo26n.pt")
    import ultralytics.utils as uu
    from ultralytics.utils import SETTINGS

    overrides = {
        "weights_dir": str(work_dir / "weights"), "runs_dir": str(work_dir / "runs"),
        "datasets_dir": str(work_dir / "datasets"),
        **{k: False for k in ("sync", "clearml", "comet", "dvc", "mlflow", "raytune", "tensorboard", "wandb")},
    }
    for k, v in overrides.items():
        dict.__setitem__(SETTINGS, k, v)
    uu.WEIGHTS_DIR, uu.RUNS_DIR = work_dir / "weights", work_dir / "runs"
    try:
        from ultralytics.utils.events import events

        events.enabled = False
    except Exception:
        pass


def ensure_weights(path: Path, download: bool) -> str:
    if not path.is_file():
        if not download or not (path.name.startswith("yolo26") and path.suffix == ".pt"):
            raise SystemExit(f"{path} not found (pass --download-weights to fetch a published yolo26<size>.pt)")
        path.parent.mkdir(parents=True, exist_ok=True)
        req = urllib.request.Request(f"{ASSETS_URL}/{path.name}", headers={"User-Agent": datasets.USER_AGENT})
        with urllib.request.urlopen(req, timeout=120) as r, open(path, "wb") as f:
            shutil.copyfileobj(r, f)
    digest, want = datasets.sha256_file(path), KNOWN_SHA256.get(path.name)
    if want and digest != want:
        raise SystemExit(f"{path}: sha256 {digest} is not the published {path.name} ({want})")
    return digest


def model_name(weights: Path) -> str:
    return weights.stem


def epochs_in(results_csv: Path) -> int | None:
    return max(0, len([l for l in results_csv.read_text().splitlines() if l.strip()]) - 1) if results_csv.is_file() else None


def val_ultralytics(weights: Path, yaml: Path, split: str, imgsz: int, batch: int, project: Path, name: str, device, gt: dict):
    from ultralytics import YOLO

    captured, ev = [], YOLO(str(weights))
    ev.add_callback("on_val_end", lambda v: captured.append(v))
    m = ev.val(
        data=str(yaml), split=split, imgsz=imgsz, batch=batch, conf=0.001, max_det=300,
        save_json=True, plots=False, project=str(project), name=name, exist_ok=True, device=device,
    )
    v = captured[-1]
    dets = scorer.ultralytics_to_gt(v.jdict, gt, list(v.class_map))
    return m, dets, scorer.score(gt, dets)


def run_one(args) -> None:
    key = common.RunKey("ultralytics", model_name(Path(args.weights)), args.dataset, "pretrained", args.seed)
    spec, data_dir = datasets.SPECS[args.dataset], Path(args.data_root) / args.dataset
    yaml, gt_path = data_dir / "data.yaml", data_dir / "annotations" / f"instances_{spec.eval_split}.json"
    layout_sha, work, weights = datasets.verify_layout(spec, data_dir), Path(args.work_dir), Path(args.weights).resolve()
    weights_sha = ensure_weights(weights, False)
    isolate_ultralytics(work, weights)
    import torch, ultralytics
    from ultralytics import YOLO

    project, patience, model = work / "runs", max(100, args.epochs), YOLO(str(weights))
    t0 = time.perf_counter()
    model.train(
        data=str(yaml), epochs=args.epochs, imgsz=args.imgsz, batch=args.batch, seed=args.seed, deterministic=True,
        patience=patience, project=str(project), name=key.stem, exist_ok=True, plots=False, device=args.device,
        **({"workers": args.workers} if args.workers is not None else {}),
    )
    train_wall, run_dir = time.perf_counter() - t0, Path(model.trainer.save_dir)
    best = run_dir / "weights" / "best.pt"
    if not best.is_file():
        raise SystemExit(f"{best} was not written")
    if (now := datasets.verify_layout(spec, data_dir)) != layout_sha:
        raise SystemExit(f"{key.stem}: {data_dir} has layout {now} now, the run trained on {layout_sha}: no result written")
    gt = json.loads(gt_path.read_text())
    m, dets, metrics = val_ultralytics(best, yaml, spec.eval_split, args.imgsz, args.batch, project, key.stem + "-eval", args.device, gt)
    det_path = run_dir / f"detections-{spec.eval_split}.json"
    det_path.write_text(json.dumps(dets))
    on_gpu = torch.cuda.is_available() and str(args.device) != "cpu"
    gpu = torch.cuda.get_device_name(0) if on_gpu else f"cpu ({platform.processor() or platform.machine()})"
    rec = common.result_record(
        key, epochs_planned=args.epochs, epochs_run=epochs_in(run_dir / "results.csv"), imgsz=args.imgsz, batch=args.batch,
        weights={"name": weights.name, "sha256": weights_sha}, eval_split=spec.eval_split, metrics=metrics,
        tool_reported={"map50_95": float(m.box.map), "map50": float(m.box.map50), "source": "ultralytics val of best.pt"},
        train_wall_s=train_wall, gpu=gpu,
        versions={"ultralytics": ultralytics.__version__, "torch": torch.__version__, "cuda": torch.version.cuda,
                  "python": platform.python_version(), "dataset_layout_sha256": layout_sha},
        compute={"where": args.compute_label or platform.node(), "device": str(args.device), "concurrent_jobs": args.jobs,
                 "patience": patience, "amp": bool(getattr(model.trainer, "amp", False))},
    )
    rec["detections_file"], rec["run_dir"] = str(det_path), str(run_dir)
    common.write_json_atomic(key.result_path(Path(args.results)), rec)
    print(f"{key.stem}: AP {metrics['ap']:.4f} AP50 {metrics['ap50']:.4f} in {train_wall:.0f} s", flush=True)


def run_order(seeds: list[int], names: list[str], order: str) -> list[tuple[int, str]]:
    return [(s, n) for n in names for s in seeds] if order == "dataset" else [(s, n) for s in seeds for n in names]


_UL_ARGS = (
    ("--data-root", {"required": True, "help": "folder of datasets.py fetch"}),
    ("--work-dir", {"required": True, "help": "Ultralytics settings, weights and runs go here"}),
    ("--results", {"required": True, "help": "one result JSON per run is written here"}),
    ("--weights", {"default": "yolo26n.pt", "help": "pretrained checkpoint (default yolo26n.pt)"}),
    ("--download-weights", {"action": "store_true", "help": "fetch a published yolo26<size>.pt when missing"}),
    ("--datasets", {"default": ",".join(datasets.SPECS)}), ("--seeds", {"default": "0,1,2"}),
    ("--epochs", {"type": int, "default": 100}), ("--imgsz", {"type": int, "default": 640}), ("--batch", {"type": int, "default": 16}),
    ("--device", {"required": True, "help": "Ultralytics device: 0 (GPU) or cpu"}),
    ("--workers", {"type": int, "default": None}), ("--jobs", {"type": int, "default": 1}),
    ("--order", {"choices": ("seed", "dataset"), "default": "seed"}), ("--fetch", {"action": "store_true"}),
    ("--compute-label", {"default": None}), ("--one", {"action": "store_true", "help": argparse.SUPPRESS}),
    ("--dataset", {"help": argparse.SUPPRESS}), ("--seed", {"type": int, "help": argparse.SUPPRESS}),
)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Fine-tune Ultralytics YOLO26n on the benchmark datasets")
    for flag, kw in _UL_ARGS:
        ap.add_argument(flag, **kw)
    args = ap.parse_args(argv)
    scorer.require()
    if args.one:
        run_one(args)
        return 0
    names, seeds, weights = [s.name for s in datasets.pick(args.datasets)], common.parse_seeds(args.seeds), Path(args.weights).resolve()
    ensure_weights(weights, args.download_weights)
    if args.fetch:
        for name in names:
            datasets.fetch(datasets.SPECS[name], Path(args.data_root))
    todo = []
    for seed, name in run_order(seeds, names, args.order):
        key = common.RunKey("ultralytics", model_name(weights), name, "pretrained", seed)
        if key.result_path(Path(args.results)).is_file():
            print(f"{key.stem}: done already, skipped", flush=True)
            continue
        cmd = [sys.executable, str(Path(__file__).resolve()), "--one", "--dataset", name, "--seed", str(seed), "--weights", str(weights)]
        for opt in ("data_root", "work_dir", "results", "epochs", "imgsz", "batch", "device", "workers", "compute_label", "jobs"):
            if (val := getattr(args, opt)) is not None:
                cmd += [f"--{opt.replace('_', '-')}", str(val)]
        todo.append((key, cmd))
    failed, running, logs = [], [], Path(args.work_dir) / "logs"
    logs.mkdir(parents=True, exist_ok=True)

    def reap() -> None:
        for item in list(running):
            key, proc, log = item
            if (rc := proc.poll()) is None:
                continue
            running.remove(item)
            log.close()
            tail = (logs / f"{key.stem}.log").read_text(errors="replace").strip().splitlines()[-1:]
            print(f"{key.stem}: {'done' if rc == 0 else f'failed (exit {rc})'} {tail[0] if tail else ''}", flush=True)
            if rc != 0 or not key.result_path(Path(args.results)).is_file():
                failed.append(key.stem)

    for key, cmd in todo:
        while len(running) >= max(1, args.jobs):
            reap()
            time.sleep(2)
        print(f"{key.stem}: training ({args.jobs} at a time)", flush=True)
        log = open(logs / f"{key.stem}.log", "w")
        running.append((key, subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT), log))
    while running:
        reap()
        time.sleep(2)
    if failed:
        print(f"FAILED: {len(failed)} of {len(todo)} runs have no result: {failed} (their logs: {logs})", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
