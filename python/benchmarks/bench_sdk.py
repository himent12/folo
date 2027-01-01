"""Paired before/after timings of the Python SDK's own per-frame work (needs only the standard library).

    python python/benchmarks/bench_sdk.py --baseline ../folo-main/python
    python python/benchmarks/bench_sdk.py --baseline ../folo-main/python --weights folo-n.folo --imgsz 64

Both copies of the SDK are loaded into this process and take turns, swapping who goes first, so a busy machine slows
both. The native calls are stand-ins that return a prepared result at once. ``--weights`` adds real predictions.
NumPy, Pillow and OpenCV cases run when those packages are installed; ``--without cv2`` leaves one out.
"""

from __future__ import annotations

import argparse
import ctypes
import importlib
import json
import os
import statistics
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Tuple

HERE = Path(__file__).resolve().parents[1]
WIDTH, HEIGHT = 1920, 1080
CLASSES = tuple(f"class {i}" for i in range(80))
EFFECTIVE = {
    "preset": "balanced", "task": "predict", "checkpoint_profile": "coco_o2m", "imgsz": 640, "rect": True, "conf": 0.25,
    "iou": 0.78, "max_det": 300, "multi_label": False, "head": "o2m", "fusion": "sebf", "fusion_iou": 0.78,
    "score": "dfl-rank", "nms_kind": "soft_gaussian", "nms_sigma": 0.5, "iou_alpha": 0.0, "refine_edges": False,
}


def load_sdk(root: Path) -> SimpleNamespace:
    """Imports the ``folo`` package under ``root`` beside any other copy already loaded."""
    for name in [m for m in sys.modules if m == "folo" or m.startswith("folo.")]:
        del sys.modules[name]
    sys.path.insert(0, str(root))
    try:
        folo = importlib.import_module("folo")
        parts = {name: importlib.import_module(f"folo.{name}") for name in ("_ffi", "_images", "detector", "tracker")}
    finally:
        sys.path.remove(str(root))
    assert Path(folo.__file__).resolve().parent == (root / "folo").resolve(), f"loaded {folo.__file__}, not {root}"
    return SimpleNamespace(folo=folo, ffi=parts["_ffi"], images=parts["_images"], detector=parts["detector"], tracker=parts["tracker"])


def boxes(count: int) -> List[Tuple[float, float, float, float, float, int]]:
    return [(i * 3.25, i * 2.5, i * 3.25 + 80.5, i * 2.5 + 40.25, 0.9 - i * 0.002, i % len(CLASSES)) for i in range(count)]


def stub_detector(sdk: SimpleNamespace, count: int, batch: int = 1) -> Any:
    """A detector whose native library returns ``count`` detections without running a model."""
    ffi = sdk.ffi
    dets = (ffi.CFoloDetection * max(1, count))(*(ffi.CFoloDetection(*b) for b in boxes(count)))
    report = {
        "image": "<memory>",
        "boxes": [dict(zip(("x1", "y1", "x2", "y2", "score", "class"), b), name=CLASSES[b[5]]) for b in boxes(count)],
        "timing": {"preprocess_ms": 1.0, "inference_ms": 2.0, "postprocess_ms": 0.5, "total_ms": 3.5},
        "device": "cpu", "precision": "f32", "effective": EFFECTIVE,
    }
    text = json.dumps(report, separators=(",", ":")).encode()
    pred = ffi.CFoloPrediction(
        width=WIDTH, height=HEIGHT, detections=ctypes.cast(dets, ctypes.POINTER(ffi.CFoloDetection)), num_detections=count,
        timing=ffi.CFoloTiming(1.0, 2.0, 0.5, 3.5), json=text,
    )
    items = (ffi.CFoloPrediction * batch)(*[pred] * batch)
    group = ffi.CFoloBatchPrediction(items=ctypes.cast(items, ctypes.POINTER(ffi.CFoloPrediction)), count=batch)

    def predict(*args: Any) -> int:
        args[-1]._obj.contents = pred
        return 0

    def predict_batch(*args: Any) -> int:
        args[-1]._obj.contents = group
        return 0

    lib = object.__new__(ffi.FoloLib)
    lib.folo_detector_predict_rgb = lib.folo_detector_predict_rgba = lib.folo_detector_predict_image = predict
    lib.folo_detector_predict_batch_rgb = predict_batch
    lib.folo_prediction_free = lib.folo_batch_prediction_free = lambda ptr: None
    detector = object.__new__(sdk.folo.Detector)
    ffi._NativeHandle.__init__(detector, lib, "Detector", lambda handle: None)
    detector._handle, detector._info = ctypes.c_void_p(1), SimpleNamespace(classes=CLASSES)
    detector.keepalive = (dets, pred, items, group, text)
    return detector


def stub_tracker(sdk: SimpleNamespace, count: int) -> Any:
    ffi = sdk.ffi
    tracks = (ffi.CFoloTrackedDetection * count)(*(
        ffi.CFoloTrackedDetection(track_id=i + 1, age=9, hits=8, class_id=b[5], score=b[4], x1=b[0], y1=b[1], x2=b[2], y2=b[3])
        for i, b in enumerate(boxes(count))
    ))
    report = {
        "frame_id": 9, "active_count": count, "lost_count": 1,
        "tracks": [dict(zip(("x1", "y1", "x2", "y2", "score", "class_id"), b), track_id=i + 1, age=9, hits=8) for i, b in enumerate(boxes(count))],
        "sources": list(range(count)),
    }
    found = ffi.CFoloTrackList(
        tracks=ctypes.cast(tracks, ctypes.POINTER(ffi.CFoloTrackedDetection)), count=count, frame_id=9,
        json=json.dumps(report, separators=(",", ":")).encode(),
    )

    def update(*args: Any) -> int:
        args[-1]._obj.contents = found
        return 0

    lib = object.__new__(ffi.FoloLib)
    lib.folo_tracker_update, lib.folo_track_list_free = update, lambda ptr: None
    tracker = object.__new__(sdk.folo.Tracker)
    ffi._NativeHandle.__init__(tracker, lib, "Tracker", lambda handle: None)
    tracker._handle, tracker._known_names, tracker.keepalive = ctypes.c_void_p(1), {}, (tracks, found)
    return tracker


def stub_map(sdk: SimpleNamespace, task: str, width: int, height: int) -> Any:
    """A model for semantic segmentation or depth whose native library returns a map at once."""
    ffi, pixels = sdk.ffi, width * height
    report = {
        "image": {"width": width, "height": height}, "timing": {"preprocess_ms": 1.0, "inference_ms": 2.0, "postprocess_ms": 0.5, "total_ms": 3.5},
        "device": "cpu", "precision": "f32", "effective": {"imgsz": 640},
    }
    text = json.dumps(report, separators=(",", ":")).encode()
    timing = ffi.CFoloTiming(1.0, 2.0, 0.5, 3.5)
    if task == "semseg":
        shares = (ffi.CFoloClassShare * 1)(ffi.CFoloClassShare(3, pixels, 1.0, b"class 3"))
        kind, found = sdk.folo.SemanticSegmenter, ffi.CFoloSemsegResult(width, height, (ctypes.c_uint8 * pixels)(), pixels, shares, 1, timing, text)
    else:
        kind, found = sdk.folo.DepthEstimator, ffi.CFoloDepthResult(width, height, (ctypes.c_float * pixels)(), pixels, 1.0, 1.0, 1.0, timing, text)

    def predict(*args: Any) -> int:
        args[-1]._obj.contents = found
        return 0

    lib = object.__new__(ffi.FoloLib)
    setattr(lib, f"folo_{task}_predict_image", predict)
    setattr(lib, f"folo_{task}_result_free", lambda ptr: None)
    model = object.__new__(kind)
    ffi._NativeHandle.__init__(model, lib, kind.__name__, lambda handle: None)
    model._handle, model._info = ctypes.c_void_p(1), SimpleNamespace(classes=CLASSES)
    return model


def images() -> Dict[str, Tuple[Any, bool]]:
    """Every in-memory source the SDK accepts, as ``name: (source, bgr)``."""
    pixels = os.urandom(4096) * (WIDTH * HEIGHT * 4 // 4096 + 1)
    rgb, rgba = pixels[: WIDTH * HEIGHT * 3], pixels[: WIDTH * HEIGHT * 4]
    found: Dict[str, Tuple[Any, bool]] = {
        "bytes RGB": ((rgb, WIDTH, HEIGHT), False),
        "bytes BGR": ((rgb, WIDTH, HEIGHT), True),
        "read-only memoryview RGB": ((memoryview(rgb), WIDTH, HEIGHT), False),
    }
    if (np := sys.modules.get("numpy")) is not None:
        frame, frame4 = np.frombuffer(rgb, np.uint8).reshape(HEIGHT, WIDTH, 3).copy(), np.frombuffer(rgba, np.uint8).reshape(HEIGHT, WIDTH, 4).copy()
        found.update({
            "NumPy RGB": (frame, False), "NumPy RGB crop": (frame[:, 8:-8], False), "NumPy BGR": (frame, True),
            "NumPy BGR crop": (frame[:, 8:-8], True), "NumPy BGRA": (frame4, True),
            "NumPy BGR[..., ::-1]": (frame[..., ::-1], False), "NumPy RGBA[..., :3]": (frame4[..., :3], False),
        })
    if (pil := sys.modules.get("PIL.Image")) is not None:
        image, image4 = pil.frombytes("RGB", (WIDTH, HEIGHT), rgb), pil.frombytes("RGBA", (WIDTH, HEIGHT), rgba)
        found.update({"Pillow RGB": (image, False), "Pillow RGBA": (image4, False), "Pillow RGB as BGR": (image, True)})
    return found


def rgb_of(sdk: SimpleNamespace, source: Any, bgr: bool) -> bytes:
    return sdk.images.normalize_source(source, bgr=bgr).to_tight_rgb_bytes()[0]


def calls(sdk: SimpleNamespace, args: argparse.Namespace) -> Dict[str, Callable[[], Any]]:
    found: Dict[str, Callable[[], Any]] = {}
    small = (bytes(12), 2, 2)
    for count in (0, 5, 100, 300):
        detector, tracker = stub_detector(sdk, count), stub_tracker(sdk, max(1, count))
        result = detector.predict(small)
        found[f"predict, {count} boxes"] = lambda d=detector: d.predict(small, conf=0.25)
        if count in (5, 300):
            found[f"predict + raw_json, {count} boxes"] = lambda d=detector: d.predict(small, conf=0.25).raw_json
        if count:
            found[f"track, {count} boxes"] = lambda t=tracker, r=result: t.update(r)
            points = tuple(((box.x1, box.y1, 1.0),) for box in result.boxes)
            pose = sdk.folo.PoseResult(
                result.width, result.height, result.boxes, result.timing, "cpu", "f32", result.effective, keypoints=points, kpt_shape=(1, 3),
            )
            found[f"track + keypoints, {count} poses"] = lambda t=tracker, p=pose: sdk.folo.Results(p, {}, tracks=t.update(p)).keypoints
    several = stub_detector(sdk, 5, batch=8)
    found["predict_batch of 8, 5 boxes"] = lambda: several.predict_batch([small] * 8)
    if hasattr(sdk.folo, "DepthEstimator"):
        for task, title in (("semseg", "class map"), ("depth", "depth map")):
            for width, height in ((WIDTH, HEIGHT), (2 * WIDTH, 2 * HEIGHT)):
                model = stub_map(sdk, task, width, height)
                found[f"{title}, {width}x{height}"] = lambda m=model: m.predict(small)
    sources = images()
    for name, (source, bgr) in sources.items():
        found[f"image: {name}"] = lambda s=source, b=bgr: sdk.images.normalize_source(s, bgr=b)
    if args.weights:
        detector = sdk.folo.Detector(args.weights, device=args.device, imgsz=args.imgsz)
        for name, (source, bgr) in sources.items():
            found[f"real predict: {name}"] = lambda s=source, b=bgr: detector.predict(s, bgr=b)
    return found


def seconds(call: Callable[[], Any], repeats: int) -> float:
    start = time.perf_counter()
    for _ in range(repeats):
        call()
    return (time.perf_counter() - start) / repeats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--baseline", type=Path, default=HERE, help="python/ folder of the checkout to compare with")
    parser.add_argument("--rounds", type=int, default=15)
    parser.add_argument("--only", default="", help="run cases whose name contains this text")
    parser.add_argument("--without", action="append", default=[], choices=["numpy", "PIL", "cv2"])
    parser.add_argument("--weights", help="also time real predictions with this checkpoint")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--imgsz", type=int, default=64)
    args = parser.parse_args()
    for module, root in (("numpy", "numpy"), ("PIL.Image", "PIL"), ("cv2", "cv2")):
        if root not in args.without:
            try: importlib.import_module(module)
            except ImportError: pass
    before, after = load_sdk(args.baseline.resolve()), load_sdk(HERE)
    for name, (source, bgr) in images().items():
        assert rgb_of(before, source, bgr) == rgb_of(after, source, bgr), f"pixels differ for {name}"
    old, new = calls(before, args), calls(after, args)
    print("| case | before (us) | after (us) | speedup | rounds won |\n|---|---:|---:|---:|---:|")
    for name in old:
        if args.only not in name or name not in new:
            continue
        repeats = max(1, min(2000, int(0.01 / max(1e-7, seconds(old[name], 2)))))
        pairs = []
        for i in range(args.rounds):
            first, second = (old, new) if i % 2 == 0 else (new, old)
            a, b = seconds(first[name], repeats), seconds(second[name], repeats)
            pairs.append((a, b) if i % 2 == 0 else (b, a))
        a, b = (statistics.median(side) * 1e6 for side in zip(*pairs))
        ratio, won = statistics.median(x / y for x, y in pairs), sum(y < x for x, y in pairs)
        print(f"| {name} | {a:,.1f} | {b:,.1f} | {ratio:.2f}x | {won}/{len(pairs)} |", flush=True)


if __name__ == "__main__":
    main()
