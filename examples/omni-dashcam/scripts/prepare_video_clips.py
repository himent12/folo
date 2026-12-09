#!/usr/bin/env python3
"""Extract 6 dynamic unseen real dashcam clips (5.0 s each = 30.0 s @ 20 FPS + 4 Hz model ticks)."""

import argparse
import json
import urllib.request
from pathlib import Path

import av
import numpy as np
from PIL import Image

from download_roadscapes import BASE_URL, build_or_load_hf_index, estimate_ego_motion

VIDEO_FPS = 20
FRAMES_PER_CLIP = 100
TICKS_PER_CLIP = 20  # 100 / 5 = 20 ticks @ 4 Hz


def main():
    ap = argparse.ArgumentParser(description="Prepare 6 unseen 720p clips for the 30s HUD video.")
    ap.add_argument("--work-dir", type=Path, default=Path("work-omni-dashcam"))
    args = ap.parse_args()

    args.work_dir.mkdir(parents=True, exist_ok=True)
    out_dir = args.work_dir / "video_demo"
    out_dir.mkdir(parents=True, exist_ok=True)
    idx = build_or_load_hf_index(args.work_dir)

    csv_by_name = {}
    for r in idx["test_csv_rows"]:
        fn = r.get("Video File Name", "").strip()
        if fn:
            csv_by_name[fn] = {
                "action": r.get("What is the action being performed by the ego vehicle? Answer in a single sentence.", "").strip(),
                "justification": r.get("What is the justification for the current action being performed by the ego vehicle? Answer in a single sentence.", "").strip(),
                "instruction": r.get("What should be driver be doing now ? Provide me a definite action.", "").strip(),
                "surroundings": r.get("Tell me about the surroundings such as the weather type, road type, time of day and scenario in two sentences.", "").strip(),
            }

    cands = []
    for item in idx["test_day_clips"]:
        p = item["path"]
        fn = p.split("/")[-1]
        meta = csv_by_name.get(fn, {})
        act_s = meta.get("action", "").lower()
        blob = " ".join(meta.values()).lower()
        if any(w in act_s for w in ["standstill", "stationary", "stopped", "waiting"]):
            continue
        has_ped = any(w in blob for w in ["pedestrian", "person", "people", "crossing"])
        has_cyc = any(w in blob for w in ["bike", "bicycle", "cyclist", "scooter", "motorcycle", "two-wheeler", "motorbike"])
        has_car = any(w in blob for w in ["car", "vehicle", "bus", "truck", "traffic"])
        score = (5 if has_ped else 0) + (5 if has_cyc else 0) + (2 if has_car else 0)
        boosts = {
            "Sequence_Day_11_clip27.mp4": 10,
            "Sequence_Day_17_clip25.mp4": 8,
            "Sequence_Day_11_clip7.mp4": 7,
            "Sequence_Day_11_clip22.mp4": 6,
        }
        score += boosts.get(fn, 0)
        cands.append((score, fn, p, meta))

    cands.sort(key=lambda x: (-x[0], x[1]))
    selected = []
    seq_cnt = {}
    for _, fn, p, meta in cands:
        seq = p.split("/")[1]
        if seq_cnt.get(seq, 0) >= 2 and fn not in (
            "Sequence_Day_11_clip27.mp4",
            "Sequence_Day_11_clip7.mp4",
            "Sequence_Day_11_clip22.mp4",
        ):
            continue
        seq_cnt[seq] = seq_cnt.get(seq, 0) + 1
        selected.append((fn, p, meta))
        if len(selected) == 6:
            break

    clips_info = []
    for ci, (fn, rel_path, meta) in enumerate(selected):
        cid = f"clip_{ci:02d}"
        dir_hd = out_dir / "hd_720" / cid
        dir_m = out_dir / "model_192" / cid
        dir_hd.mkdir(parents=True, exist_ok=True)
        dir_m.mkdir(parents=True, exist_ok=True)

        mp4 = out_dir / f"_tmp_{cid}.mp4"
        try:
            req = urllib.request.Request(f"{BASE_URL}/{rel_path}", headers={"User-Agent": "folo-omni-dashcam/1.0"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                mp4.write_bytes(resp.read())
            with av.open(str(mp4)) as container:
                raw_frames = [f.to_ndarray(format="rgb24") for f in container.decode(video=0)]
        finally:
            mp4.unlink(missing_ok=True)
        if not raw_frames:
            raise RuntimeError(f"decoded zero video frames from {rel_path}")

        idxs_20 = np.linspace(0, len(raw_frames) - 1, FRAMES_PER_CLIP)
        grays_4hz = []
        for k, fi_f in enumerate(idxs_20):
            arr = raw_frames[int(round(fi_f))]
            h, w, _ = arr.shape
            side = min(h, w)
            x0, y0 = (w - side) // 2, (h - side) // 2
            img = Image.fromarray(arr[y0 : y0 + side, x0 : x0 + side])
            img_hd = img.resize((720, 720), Image.Resampling.LANCZOS) if side != 720 else img
            img_hd.save(dir_hd / f"f{k:03d}.jpg", quality=93)
            if k % 5 == 0:
                img.resize((192, 192), Image.Resampling.LANCZOS).save(dir_m / f"t{k // 5:03d}.png")
                grays_4hz.append(np.array(img.resize((180, 180), Image.Resampling.BILINEAR).convert("L"), dtype=np.float32))

        actions, speeds, _ = estimate_ego_motion(grays_4hz)
        clips_info.append({
            "clip_id": cid,
            "source_file": fn,
            "source_path": rel_path,
            "video_frames": FRAMES_PER_CLIP,
            "model_ticks": TICKS_PER_CLIP,
            "actions_4hz": actions,
            "speeds_4hz": speeds,
            "human_meta": meta,
        })
        print(f"  Extracted {cid} ({fn}): {FRAMES_PER_CLIP} HD frames + {TICKS_PER_CLIP} model ticks")

    (out_dir / "clips_manifest.json").write_text(
        json.dumps({"video_fps": VIDEO_FPS, "model_hz": 4, "clips": clips_info}, indent=2),
        encoding="utf-8",
    )
    print(f"Ready: {len(clips_info)} clips = {len(clips_info) * FRAMES_PER_CLIP / VIDEO_FPS:.1f}s @ {VIDEO_FPS} FPS.")


if __name__ == "__main__":
    main()
