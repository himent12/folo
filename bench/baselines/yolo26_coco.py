"""Evaluate one official YOLO26 head on square COCO val2017 inputs. See README.md."""

from __future__ import annotations

import importlib.metadata, json, os, platform, shutil, sys, time
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

_BENCH = str(Path(__file__).resolve().parents[1])
if _BENCH not in sys.path:
    sys.path.insert(0, _BENCH)

from _common import STAT_NAMES as METRICS, cli, coco_categories_map, sha256_file as sha256  # noqa: E402


def square(coco: Path, annotations: Path, folder: Path):
    """Preserve the JPEGs. Use a private dataset so the validator skips automatic COCO scoring."""
    gt = json.loads(annotations.read_bytes())
    categories, index, _ = coco_categories_map(gt["categories"])
    ids, names = [c["id"] for c in categories], [c["name"] for c in categories]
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
        w, h, lines = img["width"], img["height"], []
        for obj in labels[img["id"]]:
            x, y, bw, bh = obj["bbox"]
            if bw > 0 and bh > 0:
                row = index[obj["category_id"]], (x + bw / 2) / w, (y + bh / 2) / h, bw / w, bh / h
                lines.append(" ".join(map(str, row)))
        (folder / "labels/val" / (stem + ".txt")).write_text("\n".join(lines), encoding="utf-8")
    path = folder / "square.yaml"
    path.write_text(json.dumps(dict(path=str(folder), train="images/val", val="images/val", names=names), ensure_ascii=False), encoding="utf-8")
    return path, ids, names


def opencv_version(cv2) -> str:
    """Keep the wheel build when available, also supporting headless and custom builds."""
    try:
        return importlib.metadata.version("opencv-python")
    except importlib.metadata.PackageNotFoundError:
        return cv2.__version__


def write_predictions(rows, ids, out: Path) -> None:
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
    import cv2, torch
    from ultralytics import YOLO, __version__, settings
    from ultralytics.models.yolo.detect.val import DetectionValidator
    from ultralytics.utils.events import events

    events.enabled = False
    for key in ("sync", "clearml", "comet", "dvc", "mlflow", "raytune", "tensorboard", "wandb", "neptune", "hub"):
        if key in settings:
            dict.__setitem__(settings, key, False)
    cv_version = opencv_version(cv2)
    cv2.setNumThreads(1); torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    detector = YOLO(str(weights), verbose=False)
    if [detector.names[i] for i in range(80)] != names:
        raise ValueError("The model and COCO category names differ")
    counts = Counter()

    def observe(module, inputs):
        x = inputs[0]
        counts[f"{x.shape[-2]}x{x.shape[-1]}/{x.dtype}/{bool(module.end2end)}/{module.training}"] += x.shape[0]

    class Unrounded(DetectionValidator):
        def preprocess(self, batch):
            if self.batch_i == 0:
                counts.clear()
            return super().preprocess(batch)

        def pred_to_json(self, predn, pbatch):
            start = len(self.jdict)
            super().pred_to_json(predn, pbatch)
            for item, box, score in zip(self.jdict[start:], predn["bboxes"].tolist(), predn["conf"].tolist(), strict=True):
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
    return dict(tag=out.stem, version=__version__, torch=str(torch.__version__), nms=nms, sha256=sha256(weights),
                bytes=weights.stat().st_size, observed=counts, boxes=len(rows), wall=time.monotonic() - start,
                output_sha256=sha256(out), cv2=cv_version)


def evaluate(annotations, path):
    import numpy as np
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    truth = COCO(str(annotations))
    predictions = truth.loadRes(str(path))
    if len(truth.imgs) != 5000 or any(len(items) > 300 for items in predictions.imgToAnns.values()):
        raise ValueError("Expected all 5,000 COCO images and at most 300 detections per image")
    scores = COCOeval(truth, predictions, "bbox")
    scores.evaluate(); scores.accumulate(); scores.summarize()
    return dict(inst_sha256=sha256(annotations), python=platform.python_version(), numpy=np.__version__,
                **dict(zip(METRICS, scores.stats * 100, strict=True)))


def main():
    args = cli((
        ("--coco", {"required": True, "type": Path}), ("--weights", {"required": True, "type": Path}),
        ("--work-dir", {"required": True, "type": Path}), ("--model", {"required": True, "choices": ("yolo26n", "yolo26s")}),
        ("--head", {"required": True, "choices": ("e2e", "nms")}),
    ), __doc__)
    tag = f"{args.model}-640-{args.head}-f32"
    model, coco = (args.weights / (args.model + ".pt")).resolve(), args.coco.resolve()
    annotations = coco / "annotations/instances_val2017.json"
    bench = json.loads(Path(__file__).with_name("results-matched-cpu1.json").read_bytes())
    if sha256(model) != bench["sha256"][model.name]:
        raise ValueError("Use the official v8.4.0 weights from the matched comparison")
    if sha256(annotations) != "e8c7f7908f1d7278341fae127d0da654f102f11bd7b21d8aeefa635b8c810b6f":
        raise ValueError("Expected the COCO 2017 validation annotations")
    evaluator = importlib.metadata.version("pycocotools")
    work = args.work_dir.resolve() / tag
    work.mkdir(parents=True)
    os.environ.update(YOLO_CONFIG_DIR=str(work / "settings"), MPLCONFIGDIR=str(work / "mpl"), YOLO_OFFLINE="true",
                      YOLO_AUTOINSTALL="false", YOLO_VERBOSE="false", YOLO_TRACKING="false")
    path = work / (tag + ".json")
    with TemporaryDirectory(dir=work) as temp:
        dataset, ids, names = square(coco, annotations, Path(temp))
        run = predict(model, dataset, ids, names, args.head == "nms", path)
    run.update(evaluate(annotations, path), evaluator=evaluator)
    (work / "metrics.json").write_text(json.dumps(run, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
