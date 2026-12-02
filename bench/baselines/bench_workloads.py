"""Workloads for ultralytics_bench.py: model loading, predictor e2e timing, and synthetic YOLO dataset."""

from __future__ import annotations

import shutil
import statistics
from pathlib import Path

from bench_timing import time_host

MODELS = ["yolo26n", "yolo26s", "yolo26m"]
TRAIN_MODELS = ["yolo26n", "yolo26s"]
IMGSZ = 640


def load_detection_model(weights: Path, device: str, half: bool):
    """Fused eval nn.Module matching Ultralytics AutoBackend (channels_last on CPU when oneDNN is available)."""
    import torch
    from ultralytics import YOLO

    m = YOLO(str(weights)).model.fuse(verbose=False).eval().to(device)
    if device == "cpu" and torch.backends.mkldnn.is_available():
        m = m.to(memory_format=torch.channels_last)
    for p in m.parameters():
        p.requires_grad_(False)
    return m.half() if half else m.float()


def sample_images(data_dir: Path, n: int):
    """Decoded 640x640 BGR uint8 images from the synthetic val set."""
    import cv2

    files = sorted((data_dir / "images" / "val").glob("*.jpg"))
    return [cv2.imread(str(files[i % len(files)])) for i in range(n)]


def predict_e2e(
    weights: Path, device: str, half: bool, batch: int, images, warmup: int, iters: int, threads: int | None = None
) -> dict:
    """Ultralytics predictor end to end: letterbox + forward + postprocess + boxes copied to host."""
    import torch
    from ultralytics import YOLO

    model, imgs, speeds, used_threads = YOLO(str(weights)), images[:batch], [], set()

    def fn():
        if threads:
            torch.set_num_threads(threads)
        res = model.predict(imgs, imgsz=IMGSZ, device=device, quantize=16 if half else None, verbose=False, batch=batch)
        for r in res:
            r.boxes.data.cpu()
        speeds.append(res[0].speed)
        used_threads.add(torch.get_num_threads())

    r = time_host(fn, batch, warmup=warmup, iters=iters)
    speeds = speeds[warmup:]
    r["torch_threads_seen"] = sorted(used_threads)
    r["ultralytics_speed_ms_per_image"] = {
        k: round(statistics.median(s[k] for s in speeds), 4) for k in ("preprocess", "inference", "postprocess")
    }
    return r


def make_dataset(data_dir: Path, n_train: int, n_val: int, seed: int = 0) -> Path:
    """Synthetic shapes on coloured noise (YOLO format). Reuses complete sets; regenerates partial ones."""
    import cv2
    import numpy as np

    yaml_path, marker = data_dir / "data.yaml", data_dir / ".complete"
    if marker.exists():
        return yaml_path
    if data_dir.exists():
        shutil.rmtree(data_dir)
    rng = np.random.default_rng(seed)
    for split, count in (("train", n_train), ("val", n_val)):
        (data_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (data_dir / "labels" / split).mkdir(parents=True, exist_ok=True)
        for i in range(count):
            img = cv2.GaussianBlur(rng.integers(0, 256, (IMGSZ, IMGSZ, 3), dtype=np.uint8), (0, 0), float(rng.uniform(0.5, 3.0)))
            lines = []
            for _ in range(int(rng.integers(1, 9))):
                cls = int(rng.integers(0, 3))
                w, h = rng.uniform(0.05, 0.35, 2) * IMGSZ
                cx, cy = rng.uniform(w / 2, IMGSZ - w / 2), rng.uniform(h / 2, IMGSZ - h / 2)
                x0, y0, x1, y1 = cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2
                color = tuple(int(c) for c in rng.integers(0, 256, 3))
                if cls == 0:
                    cv2.rectangle(img, (int(x0), int(y0)), (int(x1), int(y1)), color, -1)
                elif cls == 1:
                    cv2.ellipse(img, (int(cx), int(cy)), (int(w / 2), int(h / 2)), 0, 0, 360, color, -1)
                else:
                    cv2.fillPoly(img, [np.array([[cx, y0], [x0, y1], [x1, y1]], dtype=np.int32)], color)
                lines.append(f"{cls} {cx / IMGSZ:.6f} {cy / IMGSZ:.6f} {w / IMGSZ:.6f} {h / IMGSZ:.6f}")
            cv2.imwrite(str(data_dir / "images" / split / f"{i:05d}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 90])
            (data_dir / "labels" / split / f"{i:05d}.txt").write_text("\n".join(lines) + "\n")
    yaml_path.write_text(
        f"path: {data_dir.as_posix()}\ntrain: images/train\nval: images/val\nnames:\n  0: rectangle\n  1: ellipse\n  2: triangle\n"
    )
    marker.write_text("ok\n")
    return yaml_path
