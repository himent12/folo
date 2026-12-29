"""Run an Apache-2.0 Hugging Face detector with scale/flip TTA and emit FOLO WBF JSONL."""

from __future__ import annotations

import argparse
import json
import tempfile

from teacher_data import COCO_NAMES, Holdouts, add_source_args, source_images
from _common import is_strict_int, to_finite_float, write_jsonl_atomic
from wbf_ensemble import fuse_jsonl_records


DFINE = "ustc-community/dfine-xlarge-obj2coco"
RTDETR = "PekingU/rtdetr_v2_r101vd"
ALIASES = {"motorbike": "motorcycle", "aeroplane": "airplane", "sofa": "couch",
           "pottedplant": "potted plant", "diningtable": "dining table", "tvmonitor": "tv"}


def coco_label_map(id2label):
    """Accept dense or sparse heads, including explicit unused N/A channels."""
    mapping = {}
    for idx, label in id2label.items():
        name = label.strip().casefold()
        if name in {"n/a", "background", "__background__"}:
            continue
        name = ALIASES.get(name, name)
        if name not in COCO_NAMES or int(idx) in mapping:
            raise ValueError(f"unrecognized or duplicate detector label {idx}: {label}")
        mapping[int(idx)] = COCO_NAMES.index(name)
    if sorted(mapping.values()) != list(range(80)):
        raise ValueError("expected exactly one detector label for every COCO-80 class")
    return mapping


def load_predictor(repo, revision, device):
    """Check the model card and pin both loads to the exact revision that was checked."""
    from huggingface_hub import model_info
    info = model_info(repo, revision=revision)
    if not info.sha or not info.card_data or info.card_data.get("license") != "apache-2.0":
        raise ValueError(f"expected an Apache-2.0 model card with a resolved revision for {repo}")

    import torch
    from transformers import AutoImageProcessor, AutoModelForObjectDetection
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    options = dict(revision=info.sha, trust_remote_code=False)
    processor = AutoImageProcessor.from_pretrained(repo, **options)
    model = AutoModelForObjectDetection.from_pretrained(repo, use_safetensors=True, **options)
    labels = coco_label_map(model.config.id2label)
    model.to(device).eval()

    @torch.inference_mode()
    def predict(image, side, threshold):
        inputs = processor(images=image, size={"height": side, "width": side}, return_tensors="pt")
        if tuple(inputs["pixel_values"].shape[-2:]) != (side, side):
            raise ValueError(f"processor did not produce requested {side}x{side} input")
        outputs = model(**inputs.to(device))
        result, = processor.post_process_object_detection(
            outputs, threshold=threshold, target_sizes=[(image.height, image.width)])
        return zip(result["boxes"].tolist(), result["scores"].tolist(),
                   result["labels"].tolist(), strict=True)

    return predict, labels, info.sha


def view_boxes(detections, labels, width, height, flipped):
    """Postprocessing has already scaled xyxy to original pixels. Edges are continuous."""
    for coords, score, label in detections:
        score = to_finite_float(score, "score")
        if not 0 <= score <= 1 or not is_strict_int(label) or label not in labels:
            raise ValueError(f"invalid detection score or label: {score}, {label}")
        x1, y1, x2, y2 = (to_finite_float(v, "coordinate") for v in coords)
        if flipped:
            x1, x2 = width - x2, width - x1
        x1, x2 = max(0., x1), min(width, x2)
        y1, y2 = max(0., y1), min(height, y2)
        if x2 > x1 and y2 > y1:
            cls = labels[label]
            yield {"class": cls, "name": COCO_NAMES[cls], "score": score,
                   "x1": x1, "y1": y1, "x2": x2, "y2": y2}


def predict_image(image, im, predict, labels, sizes, flip, threshold, iou):
    from PIL import ImageOps
    if image.size != (im["width"], im["height"]):
        raise ValueError(f"image dimensions disagree with annotations: {im['file_name']}")
    variants = [image, ImageOps.mirror(image)] if flip else [image]
    views = []
    for side in sizes:
        for flipped, view in enumerate(variants):
            boxes = view_boxes(predict(view, side, threshold), labels, *image.size, flipped)
            views.append([{"event": "prediction", "file": im["file_name"],
                           "image": {"width": image.width, "height": image.height}, "boxes": list(boxes)}])
    # Fuse views within a model first so they never count as multiple independent teachers.
    records, _ = fuse_jsonl_records(views, iou_thr=iou, skip_box_thr=threshold, conf_type="box_and_model_avg")
    return dict(records[0], image_id=im["id"])


def run(args):
    from PIL import Image
    if not 0 < args.threshold <= 1 or not 0 < args.iou <= 1:
        raise ValueError("threshold and iou must be in (0, 1]")
    if len(set(args.sizes)) != len(args.sizes) or any(s <= 0 or s % 32 for s in args.sizes):
        raise ValueError("sizes must be distinct positive multiples of 32")
    guard = Holdouts(args)
    summary = dict(model=args.model, sizes=args.sizes, hflip=args.hflip, images=0, boxes=0)

    def predictions():
        for line in inventory:
            file, im = json.loads(line)
            with Image.open(file) as src:
                rec = predict_image(src.convert("RGB"), im, predictor, labels, args.sizes,
                                    args.hflip, args.threshold, args.iou)
            summary["images"] += 1
            summary["boxes"] += len(rec["boxes"])
            yield rec

    # Validate the entire split before downloading weights or opening the output stream.
    # Spool only the approved paths and metadata so a full Objects365 run stays bounded.
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryFile(mode="w+", encoding="utf-8", dir=args.output.parent) as inventory:
        for _, file, im in source_images(args, guard, set(), summary):
            inventory.write(json.dumps([str(file), im]) + "\n")
        inventory.seek(0)
        predictor, labels, summary["revision"] = load_predictor(args.model, args.revision, args.device)
        write_jsonl_atomic(args.output, predictions())
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_source_args(parser)
    parser.add_argument("--model", default=DFINE, help=f"Hub detector, e.g. {DFINE} or {RTDETR}")
    parser.add_argument("--revision")
    parser.add_argument("--device", help="torch device (default CUDA when available, else CPU)")
    parser.add_argument("--sizes", type=int, nargs="+", default=[640, 800])
    parser.add_argument("--hflip", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--threshold", type=float, default=0.05)
    parser.add_argument("--iou", type=float, default=0.55)
    print(json.dumps(run(parser.parse_args(argv))))


if __name__ == "__main__":
    main()
