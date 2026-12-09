#!/usr/bin/env python3
"""Download and extract daytime urban dashcam clips from `vijpandaturtle/roadscapes-video`.

Queries the HuggingFace dataset tree API, extracts 4 Hz (20 frames/clip) 640x640 teacher frames
and 192x192 FOLO-Omni training frames, and estimates discrete 5-action ego motion via phase
correlation optical flow (`Stop/Yield`, `Cruise`, `Accel`, `Steer Left`, `Steer Right`).

Requirements:
    pip install av numpy pillow
"""

import argparse
import concurrent.futures
import csv
import io
import json
import time
import urllib.request
from collections import defaultdict
from pathlib import Path

import av
import numpy as np
from PIL import Image

HF_BASE = "https://huggingface.co/datasets/vijpandaturtle/roadscapes-video"
HF_API = "https://huggingface.co/api/datasets/vijpandaturtle/roadscapes-video/tree/main"
BASE_URL = f"{HF_BASE}/resolve/main"
TARGET_HZ = 4.0
NUM_FRAMES = 20
IMG_SIZE = 192


def fetch_json(url: str):
    req = urllib.request.Request(url, headers={"User-Agent": "folo-omni-dashcam/1.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def fetch_text(url: str) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": "folo-omni-dashcam/1.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return resp.read().decode("utf-8", errors="replace")


def build_or_load_hf_index(work_dir: Path) -> dict:
    idx_path = work_dir / "hf_index.json"
    if idx_path.exists():
        return json.loads(idx_path.read_text(encoding="utf-8"))

    print("Indexing daytime sequences from vijpandaturtle/roadscapes-video...")
    train_dirs = [d["path"] for d in fetch_json(f"{HF_API}/train") if d["type"] == "directory" and "Day" in d["path"]]
    test_dirs = [d["path"] for d in fetch_json(f"{HF_API}/test") if d["type"] == "directory" and "Day" in d["path"]]
    rows = list(csv.DictReader(io.StringIO(fetch_text(f"{BASE_URL}/roadscapes_video_test.csv"))))

    train_clips = []
    for d in sorted(train_dirs):
        for it in fetch_json(f"{HF_API}/{d}"):
            if it["path"].endswith(".mp4"):
                train_clips.append({"path": it["path"], "size": it.get("size", 0)})

    test_clips = []
    for d in sorted(test_dirs):
        for it in fetch_json(f"{HF_API}/{d}"):
            if it["path"].endswith(".mp4"):
                test_clips.append({"path": it["path"], "size": it.get("size", 0)})

    hf_index = {"train_day_clips": train_clips, "test_day_clips": test_clips, "test_csv_rows": rows}
    idx_path.write_text(json.dumps(hf_index, indent=2), encoding="utf-8")
    print(f"Saved {idx_path} ({len(train_clips)} train day clips, {len(test_clips)} test day clips).")
    return hf_index


def phase_corr_shift(a: np.ndarray, b: np.ndarray):
    h, w = a.shape
    win = np.outer(np.hanning(h), np.hanning(w))
    a0 = (a - a.mean()) * win
    b0 = (b - b.mean()) * win
    cross = np.fft.rfft2(a0) * np.conj(np.fft.rfft2(b0))
    corr = np.fft.irfft2(cross / (np.abs(cross) + 1e-8), s=(h, w))
    idx = np.unravel_index(np.argmax(corr), corr.shape)
    peak = float(corr[idx])
    dy, dx = int(idx[0]), int(idx[1])
    if dy > h // 2:
        dy -= h
    if dx > w // 2:
        dx -= w
    return float(-dx), float(-dy), peak


def estimate_ego_motion(gray_frames):
    n = len(gray_frames)
    yaws = np.zeros(n, dtype=np.float32)
    fwds = np.zeros(n, dtype=np.float32)
    for i in range(n - 1):
        a, b = gray_frames[i], gray_frames[i + 1]
        dx_bg, _, p_bg = phase_corr_shift(a[22:96, 10:170], b[22:96, 10:170])
        dx_l, dy_l, p_l = phase_corr_shift(a[96:140, 8:84], b[96:140, 8:84])
        dx_r, dy_r, p_r = phase_corr_shift(a[96:140, 96:172], b[96:140, 96:172])
        dx_bg = float(np.clip(dx_bg, -18.0, 18.0)) if p_bg > 0.04 else 0.0
        dx_l = float(np.clip(dx_l, -18.0, 18.0)) if p_l > 0.03 else 0.0
        dx_r = float(np.clip(dx_r, -18.0, 18.0)) if p_r > 0.03 else 0.0
        dy_l = float(np.clip(dy_l, -14.0, 14.0)) if p_l > 0.03 else 0.0
        dy_r = float(np.clip(dy_r, -14.0, 14.0)) if p_r > 0.03 else 0.0
        yaws[i] = dx_bg
        radial = 0.5 * (dy_l + dy_r) + 0.35 * (dx_r - dx_l)
        mad = float(np.mean(np.abs(b[96:140, 16:164] - a[96:140, 16:164]))) / 255.0
        fwd = max(0.0, radial)
        if fwd < 0.3 and mad > 0.045:
            fwd = max(fwd, mad * 28.0)
        fwds[i] = fwd
    if n >= 2:
        yaws[-1], fwds[-1] = yaws[-2], fwds[-2]
    # Strictly causal backward-only smoothing so action[t] never depends on frames after t + 1.
    yaws_s = yaws.copy()
    fwds_s = fwds.copy()
    for i in range(1, n):
        yaws_s[i] = 0.25 * yaws[i - 1] + 0.75 * yaws[i]
        fwds_s[i] = 0.25 * fwds[i - 1] + 0.75 * fwds[i]

    actions, speeds_norm = [], []
    for i in range(n):
        yaw = float(yaws_s[i])
        spd = float(fwds_s[i])
        dv = spd - float(fwds_s[max(0, i - 1)])
        speeds_norm.append(round(float(np.clip(spd / 7.5, 0.0, 1.0)), 4))
        if yaw >= 2.2:
            act = 3
        elif yaw <= -2.2:
            act = 4
        elif spd < 0.75 or (dv < -0.9 and spd < 2.2):
            act = 0
        elif spd > 4.2 or dv > 0.75:
            act = 2
        else:
            act = 1
        actions.append(act)
    return actions, speeds_norm, [round(float(x), 3) for x in yaws_s]


def select_clips(hf_index: dict, max_train: int | None, val_clips: int):
    selected_train = sorted(item["path"] for item in hf_index["train_day_clips"])
    if max_train is not None:
        selected_train = selected_train[:max_train]

    csv_by_name = {}
    for r in hf_index["test_csv_rows"]:
        fn = r.get("Video File Name", "").strip()
        if fn:
            csv_by_name[fn] = {
                "action": r.get("What is the action being performed by the ego vehicle? Answer in a single sentence.", "").strip(),
                "justification": r.get("What is the justification for the current action being performed by the ego vehicle? Answer in a single sentence.", "").strip(),
                "instruction": r.get("What should be driver be doing now ? Provide me a definite action.", "").strip(),
                "surroundings": r.get("Tell me about the surroundings such as the weather type, road type, time of day and scenario in two sentences.", "").strip(),
            }

    test_candidates = []
    for item in hf_index["test_day_clips"]:
        p = item["path"]
        fn = p.split("/")[-1]
        seq = p.split("/")[1]
        meta = csv_by_name.get(fn, {})
        blob = " ".join(meta.values()).lower()
        act_s = meta.get("action", "").lower()
        is_stationary = any(w in act_s for w in ["standstill", "stationary", "stopped", "waiting"])
        has_ped = any(w in blob for w in ["pedestrian", "person", "people", "crossing", "walker"])
        has_cyc = any(w in blob for w in ["bike", "bicycle", "cyclist", "scooter", "motorcycle", "two-wheeler", "motorbike"])
        has_turn = any(w in act_s for w in ["turn", "lane", "overtak", "merge", "veer", "steer"])
        has_yield = any(w in meta.get("instruction", "").lower() for w in ["slow", "reduce", "stop", "yield", "cautious", "brake"])
        score = (
            (4 if has_ped else 0)
            + (4 if has_cyc else 0)
            + (3 if (has_ped and has_cyc) else 0)
            + (2 if has_turn else 0)
            + (1 if has_yield else 0)
            - (4 if is_stationary else 0)
        )
        test_candidates.append((score, seq, p, meta))

    by_test_seq = defaultdict(list)
    for cand in sorted(test_candidates, key=lambda x: (-x[0], x[2])):
        by_test_seq[cand[1]].append(cand)
    selected_test = []
    for seq in sorted(by_test_seq.keys()):
        for cand in by_test_seq[seq][:4]:
            selected_test.append((cand[2], cand[3]))
    return selected_train, selected_test[:val_clips]


def process_clip(work_dir: Path, split: str, clip_idx: int, rel_path: str, human_meta: dict):
    clip_id = f"{split}_{clip_idx:03d}"
    dir_640 = work_dir / "frames_640" / split / clip_id
    dir_sz = work_dir / "frames_192" / split / clip_id
    dir_640.mkdir(parents=True, exist_ok=True)
    dir_sz.mkdir(parents=True, exist_ok=True)

    url = f"{BASE_URL}/{rel_path}"
    tmp_mp4 = work_dir / f"_tmp_{clip_id}.mp4"
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "folo-omni-dashcam/1.0"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                tmp_mp4.write_bytes(resp.read())
            break
        except Exception as e:
            if attempt == 2:
                return {"error": f"{rel_path}: {e}", "clip_id": clip_id}
            time.sleep(1.5 * (attempt + 1))

    try:
        with av.open(str(tmp_mp4)) as container:
            stream = container.streams.video[0]
            fps = float(stream.average_rate or 30.0)
            raw_frames = [f.to_ndarray(format="rgb24") for f in container.decode(video=0)]
    except Exception as e:
        return {"error": f"decode {rel_path}: {e}", "clip_id": clip_id}
    finally:
        tmp_mp4.unlink(missing_ok=True)

    if len(raw_frames) < 40:
        return {"error": f"too few frames ({len(raw_frames)}) in {rel_path}", "clip_id": clip_id}

    step = fps / TARGET_HZ
    sample_idxs = [min(len(raw_frames) - 1, int(round(i * step))) for i in range(NUM_FRAMES)]
    grays = []
    for k, fi in enumerate(sample_idxs):
        arr = raw_frames[fi]
        h, w, _ = arr.shape
        side = min(h, w)
        x0, y0 = (w - side) // 2, (h - side) // 2
        img = Image.fromarray(arr[y0 : y0 + side, x0 : x0 + side])
        img.resize((640, 640), Image.Resampling.BILINEAR).save(dir_640 / f"f{k:03d}.jpg", quality=92)
        img.resize((IMG_SIZE, IMG_SIZE), Image.Resampling.LANCZOS).save(dir_sz / f"f{k:03d}.png")
        grays.append(np.array(img.resize((180, 180), Image.Resampling.BILINEAR).convert("L"), dtype=np.float32))

    actions, speeds, yaws = estimate_ego_motion(grays)
    return {
        "clip_id": clip_id,
        "split": split,
        "source_path": rel_path,
        "num_frames": NUM_FRAMES,
        "actions": actions,
        "speeds": speeds,
        "yaws": yaws,
        "human_meta": human_meta,
    }


def main():
    ap = argparse.ArgumentParser(description="Download and extract roadscapes-video daytime clips for omni-dashcam.")
    ap.add_argument("--work-dir", type=Path, default=Path("work-omni-dashcam"))
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--max-train", type=int, default=None, help="Optional cap on train clips (default: all 576)")
    ap.add_argument("--val-clips", type=int, default=32, help="Disjoint unseen daytime test clips (default: 32)")
    args = ap.parse_args()

    t0 = time.time()
    args.work_dir.mkdir(parents=True, exist_ok=True)
    hf_index = build_or_load_hf_index(args.work_dir)
    train_paths, test_items = select_clips(hf_index, args.max_train, args.val_clips)
    print(f"Downloading & extracting {len(train_paths)} train + {len(test_items)} unseen test clips ({args.workers} workers)...")

    jobs = [("train", i, p, {}) for i, p in enumerate(train_paths)] + [
        ("val", i, p, m) for i, (p, m) in enumerate(test_items)
    ]

    results = {"train": [], "val": []}
    errors = []
    done = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(process_clip, args.work_dir, sp, idx, p, m) for (sp, idx, p, m) in jobs]
        for fut in concurrent.futures.as_completed(futs):
            res = fut.result()
            done += 1
            if "error" in res:
                errors.append(res["error"])
            else:
                results[res["split"]].append(res)
            if done % 50 == 0 or done == len(jobs):
                print(f"  progress {done}/{len(jobs)} (errors={len(errors)}, elapsed={time.time() - t0:.1f}s)", flush=True)

    results["train"].sort(key=lambda x: x["clip_id"])
    results["val"].sort(key=lambda x: x["clip_id"])
    meta_out = {
        "hz": TARGET_HZ,
        "num_frames_per_clip": NUM_FRAMES,
        "action_names": ["Stop/Yield", "Cruise", "Accel", "Steer Left", "Steer Right"],
        "train": results["train"],
        "val": results["val"],
    }
    out_path = args.work_dir / "dataset_meta.json"
    out_path.write_text(json.dumps(meta_out, indent=2), encoding="utf-8")
    print(f"Done in {time.time() - t0:.1f}s -> {out_path} ({len(results['train'])} train, {len(results['val'])} val, {len(errors)} errors)")
    if not results["train"] or not results["val"]:
        raise SystemExit(f"Download produced an empty split (train={len(results['train'])}, val={len(results['val'])}, errors={len(errors)})")


if __name__ == "__main__":
    main()
