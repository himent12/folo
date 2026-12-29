"""Run an Apache-2.0 Hugging Face detector with scale/flip TTA and emit FOLO WBF JSONL."""

from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, nullcontext
from itertools import chain, islice
import json
from pathlib import Path
import sqlite3
import sys
import tempfile
import time

from teacher_data import COCO_NAMES, Holdouts, add_source_args, checked_id, source_images
from _common import is_strict_int, to_finite_float, write_jsonl_atomic
from _shared import require_dict_keys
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


def _device(device, dtype):
    if device is not None and not device.startswith("cuda"):
        if dtype != "fp32":
            raise ValueError(f"--dtype {dtype} requires CUDA")
        return device

    import torch
    if not torch.cuda.is_available():
        if device is not None:
            raise ValueError(f"--device {device} requested but CUDA is unavailable")
        if dtype != "fp32":
            raise ValueError(f"--dtype {dtype} requires CUDA")
        return "cpu"
    device = device or "cuda"
    if dtype == "bf16":
        # The capability query uses the current device, including on multi-GPU hosts.
        with torch.cuda.device(device) if device != "cuda" else nullcontext():
            if not torch.cuda.is_bf16_supported():
                raise ValueError(f"--dtype bf16 is unsupported on {device}, try --dtype fp16")
    return device


def load_predictor(repo, revision, device, dtype="fp32"):
    """Return a predictor for one image or a batch, pinned to the license-checked commit."""
    device = _device(device, dtype)
    from huggingface_hub import model_info
    info = model_info(repo, revision=revision)
    if not info.sha or not info.card_data or info.card_data.get("license") != "apache-2.0":
        raise ValueError(f"expected an Apache-2.0 model card with a resolved revision for {repo}")

    import torch
    from transformers import AutoImageProcessor, AutoModelForObjectDetection
    amp = {"fp16": torch.float16, "bf16": torch.bfloat16}[dtype] if dtype != "fp32" else None
    options = dict(revision=info.sha, trust_remote_code=False)
    processor = AutoImageProcessor.from_pretrained(repo, **options)
    model = AutoModelForObjectDetection.from_pretrained(repo, use_safetensors=True, **options)
    labels = coco_label_map(model.config.id2label)
    model.to(device).eval()

    @torch.inference_mode()
    def predict(images, side, threshold):
        single = not isinstance(images, list)
        if single:
            images = [images]
        inputs = processor(images=images, size={"height": side, "width": side}, return_tensors="pt")
        if tuple(inputs["pixel_values"].shape[-2:]) != (side, side):
            raise ValueError(f"processor did not produce requested {side}x{side} input")
        inputs = inputs.to(device)
        with torch.autocast(device_type="cuda", dtype=amp) if amp else nullcontext():
            outputs = model(**inputs)
        # Transfer two whole tensors per view. Check before thresholding can hide NaNs.
        outputs.logits = outputs.logits.float().cpu()
        outputs.pred_boxes = outputs.pred_boxes.float().cpu()
        if not torch.isfinite(outputs.logits).all():
            raise ValueError("non-finite detector logits")
        if not torch.isfinite(outputs.pred_boxes).all():
            raise ValueError("non-finite detector pred_boxes")
        results = processor.post_process_object_detection(
            outputs, threshold=threshold, target_sizes=[(im.height, im.width) for im in images])
        detections = [zip(r["boxes"].tolist(), r["scores"].tolist(), r["labels"].tolist(), strict=True)
                      for r in results]
        if single:
            result, = detections
            return result
        return detections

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
    """Adapt a single-image predictor to the same TTA and fusion as the batch runner."""
    def single(images, side, threshold):
        return [predict(images[0], side, threshold)]

    return predict_batch([(image, im)], single, labels, sizes, flip, threshold, iou)[0]


def predict_batch(batch, predict, labels, sizes, flip, threshold, iou):
    """Run one forward per view, keeping each image's WBF votes independent."""
    from PIL import ImageOps
    for image, im in batch:
        if image.size != (im["width"], im["height"]):
            raise ValueError(f"image dimensions disagree with annotations: {im['file_name']}")
    images = [image for image, _ in batch]
    variants = [images]
    if flip:
        variants.append([ImageOps.mirror(image) for image in images])
    votes = [[] for _ in batch]
    for side in sizes:
        for flipped, batch_views in enumerate(variants):
            detections = predict(batch_views, side, threshold)
            for (image, im), det, views in zip(batch, detections, votes, strict=True):
                boxes = view_boxes(det, labels, *image.size, flipped)
                views.append([{"event": "prediction", "file": im["file_name"],
                               "image": {"width": image.width, "height": image.height}, "boxes": list(boxes)}])
    # Fuse views within a model first so they never count as multiple independent teachers.
    records = []
    for (_, im), views in zip(batch, votes, strict=True):
        fused, _ = fuse_jsonl_records(views, iou_thr=iou, skip_box_thr=threshold, conf_type="box_and_model_avg")
        records.append(dict(fused[0], image_id=im["id"]))
    return records


def _decode(rows):
    from PIL import Image
    batch = []
    for path, meta in rows:
        with Image.open(path) as src:
            batch.append((src.convert("RGB"), json.loads(meta)))
    return batch


def decoded_batches(rows, batch_size, workers):
    """Keep at most one upcoming batch per worker, consuming futures in submission order."""
    batches = iter(lambda: list(islice(rows, batch_size)), [])
    if not workers:
        yield from map(_decode, batches)
        return
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = deque(pool.submit(_decode, b) for b in islice(batches, workers))
        while pending:
            batch = pending.popleft().result()
            if upcoming := next(batches, None):
                pending.append(pool.submit(_decode, upcoming))
            yield batch


def _image_id(value):
    iid = checked_id(value)
    if iid >= 2**63:
        raise ValueError(f"image_id {iid} exceeds SQLite's signed 64-bit range")
    return iid


def _validate_record(rec, guard):
    require_dict_keys(rec, ("image_id", "file", "image", "boxes"), "prediction")
    iid = _image_id(rec["image_id"])
    if guard.blocked(rec["file"], iid):
        raise ValueError(f"holdout leakage in saved prediction: {iid} {rec['file']}")
    image = require_dict_keys(rec["image"], ("width", "height"), "image")
    if (rec.get("event") != "prediction" or not isinstance(rec["boxes"], list)
            or checked_id(image.get("id", iid)) != iid):
        raise ValueError(f"invalid prediction for image {iid}")
    w, h = checked_id(image["width"]), checked_id(image["height"])
    for box in rec["boxes"]:
        require_dict_keys(box, ("class", "score", "x1", "y1", "x2", "y2"), "box")
        cls = checked_id(box["class"])
        score, x1, y1, x2, y2 = (to_finite_float(box[k], k) for k in ("score", "x1", "y1", "x2", "y2"))
        # Allow rounding at the image boundary after weighted averaging.
        if (cls >= len(COCO_NAMES) or box.get("name", COCO_NAMES[cls]) != COCO_NAMES[cls]
                or not 0 <= score <= 1 or not 0 <= x1 < x2 <= w + 1e-6 or not 0 <= y1 < y2 <= h + 1e-6):
            raise ValueError(f"invalid box for image {iid}")
    return iid


def _unique_fields(pairs):
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("duplicate field in prediction")
    return fields


def _invalid_constant(value):
    raise ValueError(f"invalid JSON number {value}")


def _restore(db, guard, line, checkpoint_id=None):
    rec = json.loads(line, object_pairs_hook=_unique_fields, parse_constant=_invalid_constant)
    iid = _validate_record(rec, guard)
    row = db.execute("SELECT meta, prior FROM images WHERE id=?", (iid,)).fetchone()
    if row is None:
        raise ValueError(f"image_id {iid} is not in the approved shard")
    meta, prior = row
    im = json.loads(meta)
    if rec["file"] != im["file_name"] or any(rec["image"][k] != im[k] for k in ("width", "height")):
        raise ValueError(f"prediction metadata mismatch for image_id {iid}")
    if checkpoint_id is None:
        if prior is not None:
            raise ValueError(f"duplicate image_id {iid}")
        db.execute("UPDATE images SET prior=?, done=1 WHERE id=?", (line, iid))
    else:
        # A crash between publication and checkpoint removal can leave both copies.
        if iid != checkpoint_id or (prior is not None and json.loads(prior) != rec):
            raise ValueError(f"conflicting checkpoint for image_id {iid}")
        db.execute("UPDATE images SET done=1 WHERE id=?", (iid,))
    return 0 if prior is not None else len(rec["boxes"])


def _restore_output(db, args, guard, summary):
    if args.output.exists():
        with args.output.open(encoding="utf-8") as stream:
            for number, line in enumerate(stream, 1):
                try:
                    summary["boxes"] += _restore(db, guard, line)
                except ValueError as exc:
                    raise ValueError(f"{args.output}:{number}: {exc}") from exc
    db.commit()


def _settings(args):
    return json.dumps([str(args.images_root.resolve()), str(args.annotations.resolve()),
                       args.model, args.revision, args.sizes, args.hflip, args.threshold,
                       args.iou, args.dtype, args.num_shards, args.shard_index])


def _restore_checkpoint(db, part, args, guard, summary):
    try:
        db.execute("ATTACH DATABASE ? AS progress", (str(part.resolve()),))
        run_rows = db.execute("SELECT settings, revision FROM progress.run LIMIT 2").fetchall()
        if len(run_rows) != 1:
            raise ValueError("expected exactly one run row")
        saved, revision = run_rows[0]
        if saved != _settings(args):
            raise ValueError("settings differ from checkpoint")
        if not isinstance(revision, str) or not revision:
            raise ValueError("missing model revision")
        summary["revision"] = revision
        with closing(db.execute("SELECT id, record FROM progress.predictions")) as rows:
            for iid, line in rows:
                summary["boxes"] += _restore(db, guard, line, iid)
        db.commit()
    except (sqlite3.DatabaseError, ValueError) as exc:
        raise ValueError(f"invalid checkpoint {part}: {exc}") from exc


def _create_checkpoint(db, part, args, revision):
    db.execute("ATTACH DATABASE ? AS progress", (str(part.resolve()),))
    db.execute("BEGIN")
    db.execute("CREATE TABLE progress.run (settings TEXT, revision TEXT)")
    db.execute("INSERT INTO progress.run VALUES (?, ?)", (_settings(args), revision))
    db.execute("CREATE TABLE progress.predictions (id INTEGER PRIMARY KEY, record TEXT NOT NULL)")
    db.commit()


def _prediction_batches(db, args, summary, total):
    start = summary["images"]
    if start == total:
        return
    predictor, labels, summary["revision"] = load_predictor(
        args.model, summary["revision"] or args.revision, args.device, args.dtype)
    rows = db.execute("SELECT path, meta FROM images WHERE done=0 ORDER BY seq")
    began = time.monotonic()
    batches = decoded_batches(rows, args.batch_size, args.workers)
    with closing(rows), closing(batches):
        for batch in batches:
            records = predict_batch(batch, predictor, labels, args.sizes, args.hflip, args.threshold, args.iou)
            for rec in records:
                summary["images"] += 1
                summary["boxes"] += len(rec["boxes"])
                done = summary["images"]
                if args.progress_every and ((done - start) % args.progress_every == 0 or done == total):
                    speed = (done - start) / max(time.monotonic() - began, 1e-9)
                    print(f"{done}/{total} images  {speed:.2f} img/s  eta {(total - done) / speed:.0f}s",
                          file=sys.stderr, flush=True)
            yield records


def _publish(db, args, guard, part, summary):
    total, = db.execute("SELECT count(*) FROM images").fetchone()
    summary["revision"] = None
    if not args.resume:
        with closing(_prediction_batches(db, args, summary, total)) as batches:
            write_jsonl_atomic(args.output, chain.from_iterable(batches))
        return

    _restore_output(db, args, guard, summary)
    checkpoint = part.exists()
    if checkpoint:
        _restore_checkpoint(db, part, args, guard, summary)
    summary["images"], = db.execute("SELECT count(*) FROM images WHERE done=1").fetchone()
    with closing(_prediction_batches(db, args, summary, total)) as batches:
        for number, records in enumerate(batches, 1):
            # A failed load or first forward must not pin settings for a retry.
            if not checkpoint:
                _create_checkpoint(db, part, args, summary["revision"])
                checkpoint = True
            db.executemany("INSERT INTO progress.predictions VALUES (?, ?)",
                           ((r["image_id"], json.dumps(r, separators=(",", ":"), allow_nan=False))
                            for r in records))
            if number % args.checkpoint_every == 0 or summary["images"] == total:
                db.commit()

    # Only open the atomic writer once inference is complete. Preserve inventory order
    # even when the prior JSONL contained an arbitrary subset of the approved images.
    query = "SELECT prior FROM images ORDER BY seq"
    if checkpoint:
        query = """SELECT coalesce(prior, record) FROM images
                   LEFT JOIN progress.predictions USING (id) ORDER BY seq"""
    with closing(db.execute(query)) as rows:
        write_jsonl_atomic(args.output, (json.loads(line) for line, in rows))


def run(args):
    """Validate the complete split before inspecting output, restoring work or loading weights."""
    if not 0 < args.threshold <= 1 or not 0 < args.iou <= 1:
        raise ValueError("threshold and iou must be in (0, 1]")
    if len(set(args.sizes)) != len(args.sizes) or any(s <= 0 or s % 32 for s in args.sizes):
        raise ValueError("sizes must be distinct positive multiples of 32")
    if args.batch_size < 1 or args.workers < 0:
        raise ValueError("--batch-size must be >= 1 and --workers >= 0")
    if not 0 <= args.shard_index < args.num_shards:
        raise ValueError("require 0 <= --shard-index < --num-shards")
    if args.checkpoint_every < 1 or args.progress_every < 0:
        raise ValueError("--checkpoint-every must be >= 1 and --progress-every >= 0")
    if args.dtype != "fp32" or args.device is not None:
        _device(args.device, args.dtype)
    guard = Holdouts(args)
    summary = dict(model=args.model, sizes=args.sizes, hflip=args.hflip, images=0, boxes=0)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    part = args.output.with_name(args.output.name + ".part")
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp, closing(
            sqlite3.connect(Path(tmp) / "inventory.db")) as db:
        # Only the disposable inventory can skip syncs. The attached checkpoint keeps SQLite's defaults.
        db.execute("PRAGMA main.synchronous=OFF")
        db.execute("""CREATE TABLE images (seq INTEGER PRIMARY KEY, id INTEGER UNIQUE,
                      path TEXT, meta TEXT, prior TEXT, done INTEGER DEFAULT 0)""")
        for idx, (_, file, im) in enumerate(source_images(args, guard, set(), summary)):
            if idx % args.num_shards == args.shard_index:
                db.execute("INSERT INTO images(seq,id,path,meta) VALUES (?,?,?,?)",
                           (idx, _image_id(im["id"]), str(file), json.dumps(im)))
        db.commit()
        manifests = (args.annotations, args.val_ann, args.dev_ann)
        if part.is_symlink() or part.resolve() in {p.resolve() for p in manifests}:
            raise ValueError(f"unsafe checkpoint path: {part}")
        _publish(db, args, guard, part, summary)
    part.unlink(missing_ok=True)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_source_args(parser)
    parser.add_argument("--model", default=DFINE, help=f"Hub detector, e.g. {DFINE} or {RTDETR}")
    parser.add_argument("--revision")
    parser.add_argument("--device", help="torch device (default CUDA when available, else CPU)")
    parser.add_argument("--batch-size", type=int, default=1, help="images per forward for each TTA view")
    parser.add_argument("--dtype", choices=("fp32", "fp16", "bf16"), default="fp32",
                        help="forward precision (fp16 and bf16 require CUDA)")
    parser.add_argument("--workers", type=int, default=0, help="prefetch threads (0 decodes inline)")
    parser.add_argument("--shard-index", type=int, default=0, help="zero-based shard to process")
    parser.add_argument("--num-shards", type=int, default=1, help="partition eligible images across this many jobs")
    parser.add_argument("--resume", action="store_true", help="reuse validated output and checkpoint new work")
    parser.add_argument("--checkpoint-every", type=int, default=50, help="commit every N batches with --resume")
    parser.add_argument("--progress-every", type=int, default=0, help="report every N new images on stderr (0 off)")
    parser.add_argument("--sizes", type=int, nargs="+", default=[640, 800])
    parser.add_argument("--hflip", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--threshold", type=float, default=0.05)
    parser.add_argument("--iou", type=float, default=0.55)
    print(json.dumps(run(parser.parse_args(argv))))


if __name__ == "__main__":
    main()
