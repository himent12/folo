"""Train Ultralytics from scratch on the proxy set and write its detections for pycocotools."""

from __future__ import annotations

import json, os, sys, time
from pathlib import Path

sys.path[:0] = [p for p in (str(Path(__file__).resolve().parents[1]),) if p not in sys.path]
from _common import cli, isolate_ultralytics, read_json, write_json  # noqa: E402

os.environ["YOLO_AUTOINSTALL"] = "false"


def parse_value(v: str):
    for cast in (int, float):
        try:
            return cast(v)
        except ValueError:
            pass
    return {"true": True, "false": False, "none": None}.get(v.lower(), v)


def main():
    a = cli((
        ("--model", {"default": "yolo11n.yaml"}), ("--data", {"required": True}), ("--epochs", {"type": int, "required": True}),
        ("--imgsz", {"type": int, "default": 640}), ("--batch", {"type": int, "default": 16}), ("--seed", {"type": int, "default": 0}),
        ("--workers", {"type": int, "default": 8}), ("--work-dir", {"type": Path, "required": True}), ("--name", {"required": True}),
        ("--resume", {"action": "store_true", "help": "continue <work-dir>/runs/<name>/weights/last.pt"}),
        ("--stop-after", {"type": int, "default": 0, "help": "stop cleanly after this many epochs (resume later)"}),
        ("--eval-only", {"action": "store_true"}), ("--set", {"nargs": "*", "default": [], "help": "extra Ultralytics overrides, key=value"}),
    ))
    a.work_dir.mkdir(parents=True, exist_ok=True)
    isolate_ultralytics(a.work_dir)
    from ultralytics import YOLO
    import yaml

    run, extra, t0 = a.work_dir / "runs" / a.name, {k: parse_value(v) for k, v in (s.split("=", 1) for s in a.set)}, time.time()
    if not a.eval_only:
        model = YOLO(str(run / "weights" / "last.pt") if a.resume else a.model)
        if a.stop_after:
            model.add_callback("on_fit_epoch_end", lambda tr: setattr(tr, "stop", True) if tr.epoch + 1 >= a.stop_after else None)
        model.train(**(dict(resume=True) if a.resume else dict(data=a.data, epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, seed=a.seed, workers=a.workers, pretrained=False, project=str(a.work_dir / "runs"), name=a.name, exist_ok=True, plots=False, device=0, **extra)))
    train_s = time.time() - t0
    r = YOLO(str(run / "weights" / "best.pt")).val(data=a.data, imgsz=a.imgsz, batch=2 * a.batch, workers=a.workers, save_json=True, plots=False, project=str(a.work_dir / "runs"), name=a.name + "-val", exist_ok=True, device=0)
    dets = read_json(Path(r.save_dir) / "predictions.json")
    cat_ids = sorted(c["id"] for c in read_json(Path(yaml.safe_load(Path(a.data).read_text())["path"]) / "annotations" / "instances_val2017.json")["categories"])
    for d in dets:
        d["category_id"] = cat_ids[d["category_id"] - 1]
    (run / "dets.json").write_text(json.dumps(dets))
    summary = {"name": a.name, "model": a.model, "train_seconds": round(train_s, 1), "ultralytics_map50_95": float(r.box.map), "ultralytics_map50": float(r.box.map50), "detections": len(dets)}
    write_json(run / "summary.json", summary, indent=1)
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
