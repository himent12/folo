"""Evaluate one official YOLO26 head on square COCO val2017 inputs. See README.md."""

import argparse
from collections import Counter, defaultdict
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import shutil
from tempfile import TemporaryDirectory
import time

METRICS = "AP AP50 AP75 AP_S AP_M AP_L AR1 AR10 AR100 AR_S AR_M AR_L".split()


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def square(coco, annotations, folder):
    """Preserve the JPEGs. Use a private dataset so the validator skips automatic COCO scoring."""
    gt = json.loads(annotations.read_bytes())
    categories = sorted(gt["categories"], key=lambda c: c["id"])
    ids = [c["id"] for c in categories]
    names = [c["name"] for c in categories]
    index = {category: i for i, category in enumerate(ids)}
    labels = defaultdict(list)
    for obj in gt["annotations"]:
        if not obj["iscrowd"]:
            labels[obj["image_id"]].append(obj)
    for part in ("images/val", "labels/val"):
        (folder / part).mkdir(parents=True)
    for img in gt["images"]:
        stem = f"{img['id']:012}"
        name = stem + ".jpg"
        shutil.copyfile(coco / "val2017" / name, folder / "images/val" / name)
        w, h = img["width"], img["height"]
        lines = []
        for obj in labels[img["id"]]:
            x, y, bw, bh = obj["bbox"]
            if bw > 0 and bh > 0:
                row = index[obj["category_id"]], (x + bw / 2) / w, (y + bh / 2) / h, bw / w, bh / h
                lines.append(" ".join(map(str, row)))
        (folder / "labels/val" / (stem + ".txt")).write_text("\n".join(lines), encoding="utf-8")
    # JSON is valid YAML. Preserve Unicode paths without depending on the host code page.
    path = folder / "square.yaml"
    config = dict(path=str(folder), train="images/val", val="images/val", names=names)
    path.write_text(json.dumps(config, ensure_ascii=False), encoding="utf-8")
    return path, ids, names


def opencv_version(cv2):
    """Keep the wheel build when available, also supporting headless and custom builds."""
    try:
        return importlib.metadata.version("opencv-python")
    except importlib.metadata.PackageNotFoundError:
        return cv2.__version__


def write_predictions(rows, ids, out):
    """Map one-based validator classes back to sparse COCO category IDs without rounding."""
    with out.open("x", encoding="utf-8") as stream:
        stream.write("[")
        for i, row in enumerate(rows):
            category = row["category_id"]
            if not 1 <= category <= len(ids):
                raise ValueError(f"Unexpected COCO class index {category}")
            row["category_id"] = ids[category - 1]
            if i:
                stream.write(",")
            stream.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
        stream.write("]")


def predict(weights, dataset, ids, names, nms, out):
    import cv2
    import torch
    from ultralytics import YOLO, __version__, settings
    from ultralytics.models.yolo.detect.val import DetectionValidator
    from ultralytics.utils.events import events

    events.enabled = False
    for key in ("sync", "clearml", "comet", "dvc", "mlflow", "raytune", "tensorboard", "wandb", "neptune", "hub"):
        if key in settings:
            dict.__setitem__(settings, key, False)
    cv_version = opencv_version(cv2)
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    detector = YOLO(str(weights), verbose=False)
    if [detector.names[i] for i in range(80)] != names:
        raise ValueError("The model and COCO category names differ")
    counts = Counter()

    def observe(module, inputs):
        x = inputs[0]
        key = f"{x.shape[-2]}x{x.shape[-1]}/{x.dtype}/{bool(module.end2end)}/{module.training}"
        counts[key] += x.shape[0]

    class Unrounded(DetectionValidator):
        def preprocess(self, batch):
            if self.batch_i == 0:
                counts.clear()  # Drop warmup and shape probes.
            return super().preprocess(batch)

        def pred_to_json(self, predn, pbatch):
            start = len(self.jdict)
            super().pred_to_json(predn, pbatch)
            # Keep the validator's original-image coordinates and scores at full precision.
            for item, box, score in zip(
                self.jdict[start:], predn["bboxes"].tolist(), predn["conf"].tolist(), strict=True
            ):
                x, y, x2, y2 = box
                item.update(bbox=[x, y, x2 - x, y2 - y], score=score)

    hook = detector.model.register_forward_pre_hook(observe)
    start = time.monotonic()
    result = detector.val(
        validator=Unrounded, data=str(dataset), imgsz=640, batch=16, workers=2, rect=False,
        conf=0.001, iou=0.70, max_det=300, device=0, project=str(out.parent), name="val",
        plots=False, save_json=True, verbose=False, quantize=None, nms=nms, augment=False,
    )
    hook.remove()
    if counts != {f"640x640/torch.float32/{not nms}/False": 5000}:
        raise ValueError(f"Unexpected input shape, precision, head, mode or image count: {counts}")
    rows = json.loads((Path(result.save_dir) / "predictions.json").read_bytes())
    write_predictions(rows, ids, out)
    if not rows:
        raise ValueError("No predictions to score on COCO val2017")
    return dict(
        tag=out.stem, version=__version__, torch=str(torch.__version__), nms=nms, sha256=sha256(weights),
        bytes=weights.stat().st_size, observed=counts, boxes=len(rows), wall=time.monotonic() - start,
        output_sha256=sha256(out), cv2=cv_version,
    )


def evaluate(annotations, path):
    import numpy as np
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    truth = COCO(str(annotations))
    predictions = truth.loadRes(str(path))
    if len(truth.imgs) != 5000 or any(len(items) > 300 for items in predictions.imgToAnns.values()):
        raise ValueError("Expected all 5,000 COCO images and at most 300 detections per image")
    scores = COCOeval(truth, predictions, "bbox")
    scores.evaluate()
    scores.accumulate()
    scores.summarize()
    return dict(
        inst_sha256=sha256(annotations),
        python=platform.python_version(), numpy=np.__version__, **dict(zip(METRICS, scores.stats * 100, strict=True)),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--coco", required=True, type=Path)
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--work-dir", required=True, type=Path)
    parser.add_argument("--model", required=True, choices=("yolo26n", "yolo26s"))
    parser.add_argument("--head", required=True, choices=("e2e", "nms"))
    args = parser.parse_args()
    tag = f"{args.model}-640-{args.head}-f32"
    model = (args.weights / (args.model + ".pt")).resolve()
    coco = args.coco.resolve()
    annotations = coco / "annotations/instances_val2017.json"
    bench = json.loads(Path(__file__).with_name("results-matched-cpu1.json").read_bytes())
    if sha256(model) != bench["sha256"][model.name]:
        raise ValueError("Use the official v8.4.0 weights from the matched comparison")
    if sha256(annotations) != "e8c7f7908f1d7278341fae127d0da654f102f11bd7b21d8aeefa635b8c810b6f":
        raise ValueError("Expected the COCO 2017 validation annotations")
    evaluator = importlib.metadata.version("pycocotools")
    work = args.work_dir.resolve() / tag
    work.mkdir(parents=True)
    os.environ.update(
        YOLO_CONFIG_DIR=str(work / "settings"), MPLCONFIGDIR=str(work / "mpl"), YOLO_OFFLINE="true",
        YOLO_AUTOINSTALL="false", YOLO_VERBOSE="false", YOLO_TRACKING="false",
    )
    path = work / (tag + ".json")
    with TemporaryDirectory(dir=work) as temp:
        dataset, ids, names = square(coco, annotations, Path(temp))
        run = predict(model, dataset, ids, names, args.head == "nms", path)
    run.update(evaluate(annotations, path), evaluator=evaluator)
    (work / "metrics.json").write_text(json.dumps(run, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
