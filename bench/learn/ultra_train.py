"""Train Ultralytics from scratch on the proxy set and write its detections for pycocotools."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path[:0] = [p for p in (str(Path(__file__).resolve().parents[1]),) if p not in sys.path]

from _common import isolate_ultralytics  # noqa: E402

os.environ["YOLO_AUTOINSTALL"] = "false"


def parse_value(v: str):
    for cast in (int, float):
        try:
            return cast(v)
        except ValueError:
            pass
    return {"true": True, "false": False, "none": None}.get(v.lower(), v)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="yolo11n.yaml")
    ap.add_argument("--data", required=True)
    ap.add_argument("--epochs", type=int, required=True)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--work-dir", type=Path, required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--resume", action="store_true", help="continue <work-dir>/runs/<name>/weights/last.pt")
    ap.add_argument("--stop-after", type=int, default=0, help="stop cleanly after this many epochs (resume later)")
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--set", nargs="*", default=[], help="extra Ultralytics overrides, key=value")
    a = ap.parse_args()
    a.work_dir.mkdir(parents=True, exist_ok=True)
    isolate_ultralytics(a.work_dir)
    from ultralytics import YOLO
    import yaml

    run = a.work_dir / "runs" / a.name
    extra = {k: parse_value(v) for k, v in (s.split("=", 1) for s in a.set)}
    t0 = time.time()
    if not a.eval_only:
        model = YOLO(str(run / "weights" / "last.pt")) if a.resume else YOLO(a.model)
        kw = dict(resume=True) if a.resume else dict(
            data=a.data, epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, seed=a.seed, workers=a.workers,
            pretrained=False, project=str(a.work_dir / "runs"), name=a.name, exist_ok=True, plots=False, device=0, **extra,
        )
        if a.stop_after:
            def stop(trainer):
                if trainer.epoch + 1 >= a.stop_after:
                    trainer.stop = True

            model.add_callback("on_fit_epoch_end", stop)
        model.train(**kw)
    train_s = time.time() - t0
    r = YOLO(str(run / "weights" / "best.pt")).val(
        data=a.data, imgsz=a.imgsz, batch=2 * a.batch, workers=a.workers, save_json=True, plots=False,
        project=str(a.work_dir / "runs"), name=a.name + "-val", exist_ok=True, device=0,
    )
    dets = json.loads((Path(r.save_dir) / "predictions.json").read_text())
    data = yaml.safe_load(Path(a.data).read_text())
    gt = json.loads((Path(data["path"]) / "annotations" / "instances_val2017.json").read_text())
    cat_ids = sorted(c["id"] for c in gt["categories"])
    for d in dets:
        d["category_id"] = cat_ids[d["category_id"] - 1]
    (run / "dets.json").write_text(json.dumps(dets))
    summary = {
        "name": a.name, "model": a.model, "train_seconds": round(train_s, 1),
        "ultralytics_map50_95": float(r.box.map), "ultralytics_map50": float(r.box.map50), "detections": len(dets),
    }
    (run / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
