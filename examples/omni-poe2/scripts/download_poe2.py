#!/usr/bin/env python3
"""Download, filter, and extract real Path of Exile 2 combat clips for `examples/omni-poe2/`.

Fetches clean, zero-webcam, public PoE2 gameplay footage from Archive.org, filters for active
combat (HUD Life+Mana orbs visible, non-menu, active camera/spell motion), extracts:
  - Training & held-out validation clips (4 Hz, 20 frames = 5.0 s):
      `frames_<img_size>/<split>/<clip_id>/f000..f019.png`  (192x192 or 256x256 full-frame RGB for FOLO-Omni)
      `<frames_640_subdir>/<split>/<clip_id>/f000..f019.jpg`  (640x360 RGB for GPU entity auto-labeling;
        default `frames_640`, or `frames_640_v3` with `--v3-expanded`)
      `<meta_name>` (default `dataset_meta.json`, includes `"img_size"` and `"frames_640_subdir"`)
  - Unseen held-out HUD demo clips (20 FPS HD 1280x720 + 4 Hz `<img_size>x<img_size>` ticks):
      `<demo_subdir>/hd_720/<clip_id>/f000..f099.jpg`
      `<demo_subdir>/model_<img_size>/<clip_id>/t000..t019.png`
      `<demo_subdir>/clips_manifest.json`

Causal ground-truth signal extraction per clip:
  1. PoE2 HUD Globe Parser: reads bottom-left crimson Life Orb (`hp_pct`) and bottom-right
     sapphire Mana Orb (`mana_pct`) on every frame (works on both PC KB/M and controller HUDs).
  2. Inverse Isometric Optical Flow: since PoE2 camera tracks the center hero, background motion
     `(bg_dx, bg_dy)` is opposite hero motion `(-bg_dx, -bg_dy)`. Combined with HUD HP/Mana deltas
     and center spell luminance bursts, this yields strictly causal 8-class tactical PoE2 actions:
       0: Hold/Attack      1: Move/Kite North   2: Move/Kite South   3: Move/Kite West
       4: Move/Kite East   5: Dodge Roll        6: Skill Burst       7: Life Flask

Requirements:
    pip install av numpy pillow opencv-python-headless
    (plus `ffmpeg` on PATH for fast HTTP range-seeking of Archive.org segments)
"""

import argparse
import collections
import json
import math
import subprocess
import time
import urllib.parse
from pathlib import Path

import av
import cv2
import numpy as np
from PIL import Image

TARGET_HZ = 4.0
NUM_FRAMES = 20  # 5.0 s @ 4 Hz
VIDEO_FPS = 20
VIDEO_FRAMES = 100  # 5.0 s @ 20 FPS
IMG_SIZE = 192

ACTION_NAMES = [
    "Hold/Attack",
    "Move/Kite North",
    "Move/Kite South",
    "Move/Kite West",
    "Move/Kite East",
    "Dodge Roll",
    "Skill Burst",
    "Life Flask",
]
CLASS_NAMES = ["player", "enemy", "aoe_hazard", "projectile", "loot"]

# Clean, zero-webcam, public Path of Exile 2 gameplay sources on Archive.org.
# Each entry specifies `(source_id, split_role, scenario, title, archive_id, filename, segments)`
# where `segments` is a list of `(start_sec, duration_sec)` windows downloaded via ffmpeg HTTP range seek.
DEFAULT_SOURCES = [
    (
        "exilecon_walkthrough_train",
        "train",
        "act_walkthrough_combat",
        "PoE2 Official Gameplay Walkthrough (Monk & Sorceress)",
        "youtube-6-NcZw_Rh1Q",
        "6-NcZw_Rh1Q.webm",
        [(30, 520), (570, 520), (1120, 380)],
    ),
    (
        "presentation_bosses_train",
        "train",
        "boss_showcase_combat",
        "PoE2 Official Presentation (Perennial King & Bosses)",
        "youtube-11fUaWvWYFQ",
        "11fUaWvWYFQ.mkv",
        [(620, 420), (1150, 360), (1950, 420)],
    ),
    (
        "jerma_coop_train",
        "train",
        "act_bosses_and_packs",
        "PoE2 Clean Co-op Bosses & Pack Clearing (No Webcam)",
        "jerma-streams-path-of-exile-2-with-ster",
        "MERGEDPath of Exile Part 1-1-merged-1744448396620.mp4",
        [(1600, 420), (3600, 420), (6200, 420), (9200, 420)],
    ),
    # ---- Temporally disjoint held-out segments (40 s–70 min gap) + 1 fully unseen video (youtube-hZMpdgHb75U) ----
    (
        "witch_sgf_unseen",
        "val",
        "witch_dungeon_boss",
        "PoE2 Official Witch Gameplay (Unseen Held-Out)",
        "youtube-hZMpdgHb75U",
        "hZMpdgHb75U.mp4",
        [(15, 480)],
    ),
    (
        "exilecon_finale_unseen",
        "val",
        "act_boss_finale",
        "PoE2 Walkthrough Late Boss Arena (Unseen Held-Out)",
        "youtube-6-NcZw_Rh1Q",
        "6-NcZw_Rh1Q.webm",
        [(1540, 230)],
    ),
    (
        "jerma_late_unseen",
        "val",
        "late_act_combat",
        "PoE2 Late Act Combat & Bosses (Unseen Held-Out)",
        "jerma-streams-path-of-exile-2-with-ster",
        "MERGEDPath of Exile Part 1-1-merged-1744448396620.mp4",
        [(13800, 320)],
    ),
]

# Expanded v3 clean 100% zero-webcam Archive.org PoE2 segments (keeping identical val arenas for v2-vs-v3 comparability):
#   - youtube-hZMpdgHb75U (Witch SGF): 100% unseen validation video
#   - youtube-6-NcZw_Rh1Q (ExileCon): train ends at 1,490 s -> 50 s gap before val at 1,540..1,770 s
#   - jerma-streams-path-of-exile-2-with-ster: train ends at 12,620 s -> 1,180 s gap before val at 13,800 s
V3_EXPANDED_SOURCES = [
    (
        "exilecon_walkthrough_train",
        "train",
        "act_walkthrough_combat",
        "PoE2 Official Gameplay Walkthrough (Monk & Sorceress)",
        "youtube-6-NcZw_Rh1Q",
        "6-NcZw_Rh1Q.webm",
        [(30, 500), (540, 500), (1050, 440)],
    ),
    (
        "presentation_bosses_train",
        "train",
        "boss_showcase_combat",
        "PoE2 Official Presentation (Perennial King & Bosses)",
        "youtube-11fUaWvWYFQ",
        "11fUaWvWYFQ.mkv",
        [(300, 450), (760, 450), (1220, 450), (1680, 450), (2140, 450), (2600, 240)],
    ),
    (
        "jerma_coop_train",
        "train",
        "act_bosses_and_packs",
        "PoE2 Clean Co-op Bosses & Pack Clearing (No Webcam)",
        "jerma-streams-path-of-exile-2-with-ster",
        "MERGEDPath of Exile Part 1-1-merged-1744448396620.mp4",
        [
            (800, 520),
            (1600, 520),
            (2400, 520),
            (3200, 520),
            (4100, 520),
            (5000, 520),
            (5900, 520),
            (6800, 520),
            (7700, 520),
            (8600, 520),
            (9500, 520),
            (10400, 520),
            (11300, 520),
            (12100, 520),
        ],
    ),
    # ---- Temporally disjoint held-out segments (50 s gap on ExileCon, 1,180 s gap on Jerma) + 100% unseen video (youtube-hZMpdgHb75U) ----
    (
        "witch_sgf_unseen",
        "val",
        "witch_dungeon_boss",
        "PoE2 Official Witch Gameplay (Unseen Held-Out)",
        "youtube-hZMpdgHb75U",
        "hZMpdgHb75U.mp4",
        [(15, 480)],
    ),
    (
        "exilecon_finale_unseen",
        "val",
        "act_boss_finale",
        "PoE2 Walkthrough Late Boss Arena (Unseen Held-Out)",
        "youtube-6-NcZw_Rh1Q",
        "6-NcZw_Rh1Q.webm",
        [(1540, 230)],
    ),
    (
        "jerma_late_unseen",
        "val",
        "late_act_combat",
        "PoE2 Late Act Combat & Bosses (Unseen Held-Out)",
        "jerma-streams-path-of-exile-2-with-ster",
        "MERGEDPath of Exile Part 1-1-merged-1744448396620.mp4",
        [(13800, 450), (14600, 450)],
    ),
]


def get_sources(v3_expanded: bool = False):
    """Return the configured Archive.org PoE2 source list (`DEFAULT_SOURCES` or `V3_EXPANDED_SOURCES`)."""
    return V3_EXPANDED_SOURCES if v3_expanded else DEFAULT_SOURCES


def validate_img_size(img_size: int) -> int:
    """Validate that `--img-size` is >= 32 and divisible by 32."""
    if img_size < 32 or img_size % 32 != 0:
        raise ValueError(f"invalid --img-size {img_size}: must be >= 32 and divisible by 32")
    return img_size


def validate_single_name(flag: str, name: str, kind: str = "name") -> str:
    """Validate that a CLI file/directory name is a single relative normal path segment."""
    if (
        not name
        or name in (".", "..")
        or "/" in name
        or "\\" in name
        or ":" in name
        or "\x00" in name
        or Path(name).is_absolute()
        or len(Path(name).parts) != 1
    ):
        raise ValueError(
            f"invalid {flag} value {name!r}: expected a single relative {kind} without path separators"
        )
    return name


def resolve_frames_640_subdir(frames_640_subdir: str | None, v3_expanded: bool) -> str:
    """Resolve and validate the 640px labeling frames directory (isolating v3 from v1/v2 by default)."""
    raw = (
        frames_640_subdir
        if frames_640_subdir is not None
        else ("frames_640_v3" if v3_expanded else "frames_640")
    )
    return validate_single_name("--frames-640-subdir", raw, "directory name")


def segment_cache_path(seg_dir: Path, src_id: str, seg_idx: int, start_s: int, dur_s: int, v3_expanded: bool) -> Path:
    """Return the local cached MP4 path for a segment (namespaced for v3 so windows never collide)."""
    if v3_expanded:
        return seg_dir / f"{src_id}_v3_s{seg_idx}_{start_s}_{dur_s}.mp4"
    return seg_dir / f"{src_id}_s{seg_idx}.mp4"


def cleanup_run_segments(
    task_mp4s: list[Path],
    reused_mp4s: set[Path],
    *,
    keep_segments: bool,
    skip_existing_segments: bool = False,
) -> list[Path]:
    """Delete only newly downloaded segment MP4s belonging to this run's tasks.

    Never globs `_segments/*.mp4` (so another pipeline's cached segments stay intact) and never
    deletes pre-existing reused segments (including when `--skip-existing-segments` is set).
    """
    if keep_segments:
        return []
    _ = skip_existing_segments  # Reused segments are always preserved even when cleanup runs.
    removed: list[Path] = []
    for mp4 in dict.fromkeys(task_mp4s):
        if mp4 in reused_mp4s:
            continue
        if mp4.exists():
            mp4.unlink(missing_ok=True)
            removed.append(mp4)
    return removed


def parse_poe2_hud_orbs(rgb: np.ndarray) -> tuple[float, float, bool]:
    """Read bottom-left crimson Life Orb & bottom-right sapphire Mana Orb fill ratios in [0, 1].

    Returns `(hp_pct, mana_pct, hud_visible)`. Calibrated across both PC keyboard/mouse and
    controller PoE2 16:9 HUD layouts (avoiding the right-edge Energy Shield crescent on Life).
    """
    h, w, _ = rgb.shape
    y0, y1 = int(h * 0.835), int(h * 0.978)
    # Left-center inner column of Life Orb (avoids right-edge cyan Energy Shield)
    lx0, lx1 = int(w * 0.044), int(w * 0.068)
    # Center inner column of Mana Orb
    mx0, mx1 = int(w * 0.922), int(w * 0.952)

    life_patch = rgb[y0:y1, lx0:lx1].astype(np.float32)
    mana_patch = rgb[y0:y1, mx0:mx1].astype(np.float32)
    if life_patch.size == 0 or mana_patch.size == 0:
        return 0.0, 0.0, False

    lr, lg, lb = life_patch[:, :, 0], life_patch[:, :, 1], life_patch[:, :, 2]
    mr, mg, mb = mana_patch[:, :, 0], mana_patch[:, :, 1], mana_patch[:, :, 2]

    # Row-wise redness (Life) and blueness (Mana), tolerant of glass specular highlights
    row_red_excess = np.mean(lr - np.maximum(lg, lb), axis=1)
    row_red_val = np.mean(lr, axis=1)
    life_filled = (row_red_excess > 22.0) & (row_red_val > 60.0)

    row_blue_excess = np.mean(mb - mr, axis=1)
    row_blue_val = np.mean(mb, axis=1)
    mana_filled = (row_blue_excess > 18.0) & (row_blue_val > 60.0)

    # Rescale slightly for top glass-bezel rim (~8% of vertical span)
    hp_pct = float(np.clip(np.mean(life_filled) / 0.90, 0.0, 1.0))
    mana_pct = float(np.clip(np.mean(mana_filled) / 0.92, 0.0, 1.0))

    # Verify HUD presence: bottom quarter of Life orb or Mana orb has characteristic hue,
    # and bottom-left/bottom-right aren't flat solid title-card fills.
    n_rows = len(life_filled)
    bot = max(4, n_rows // 4)
    life_bot_ok = float(np.mean(row_red_excess[-bot:])) > 24.0 or float(np.mean(lr[-bot:])) < 55.0
    mana_bot_ok = float(np.mean(row_blue_excess[-bot:])) > 18.0
    # Reject bright full-screen crimson title cards (where center screen is pure red fog too)
    center_rgb = rgb[int(h * 0.35) : int(h * 0.65), int(w * 0.35) : int(w * 0.65)].astype(np.float32)
    center_red_flood = float(np.mean(center_rgb[:, :, 0] - np.maximum(center_rgb[:, :, 1], center_rgb[:, :, 2]))) > 55.0
    hud_visible = bool(mana_bot_ok and life_bot_ok and not center_red_flood and (hp_pct > 0.05 or mana_pct > 0.08))
    return round(hp_pct, 4), round(mana_pct, 4), hud_visible


def estimate_camera_flow(gray_a: np.ndarray, gray_b: np.ndarray) -> tuple[float, float, float]:
    """Estimate background isometric camera shift via phase correlation on mid-arena rings.

    Returns `(hero_dx, hero_dy, peak_conf)` in pixels (already inverted from background shift so
    positive `hero_dx` = hero moved East, positive `hero_dy` = hero moved South).
    """
    h, w = gray_a.shape
    # Sample 4 arena quadrants avoiding HUD (bottom 22%), boss bar (top 10%), and exact hero center
    patches = [
        (int(h * 0.14), int(h * 0.44), int(w * 0.08), int(w * 0.42)),
        (int(h * 0.14), int(h * 0.44), int(w * 0.58), int(w * 0.86)),
        (int(h * 0.48), int(h * 0.76), int(w * 0.14), int(w * 0.44)),
        (int(h * 0.48), int(h * 0.76), int(w * 0.56), int(w * 0.86)),
    ]
    dxs, dys, confs = [], [], []
    for y0, y1, x0, x1 in patches:
        pa = gray_a[y0:y1, x0:x1]
        pb = gray_b[y0:y1, x0:x1]
        if pa.size == 0 or float(np.std(pa)) < 4.0:
            continue
        win = np.outer(np.hanning(pa.shape[0]), np.hanning(pa.shape[1])).astype(np.float32)
        (sx, sy), resp = cv2.phaseCorrelate(pa * win, pb * win)
        if resp > 0.04 and abs(sx) < 28.0 and abs(sy) < 22.0:
            # Background shifts opposite to hero movement!
            dxs.append(-float(sx))
            dys.append(-float(sy))
            confs.append(float(resp))
    if not dxs:
        return 0.0, 0.0, 0.0
    return float(np.median(dxs)), float(np.median(dys)), float(np.mean(confs))


def infer_poe2_actions(
    frames_rgb: list[np.ndarray],
    hp_seq: list[float],
    mana_seq: list[float],
) -> tuple[list[int], list[float], list[float], list[float], float]:
    """Strictly causal 8-action tactical inference from HUD orbs + inverse isometric optical flow.

    Returns `(actions, flow_dx, flow_dy, flow_speed_norm, combat_activity_score)`.
    """
    n = len(frames_rgb)
    grays = [cv2.cvtColor(cv2.resize(f, (240, 135)), cv2.COLOR_RGB2GRAY).astype(np.float32) for f in frames_rgb]
    flow_dx, flow_dy, speeds, actions = [], [], [], []
    mad_sum = 0.0
    spell_sum = 0.0

    for t in range(n - 1):
        hx, hy, conf = estimate_camera_flow(grays[t], grays[t + 1])
        spd_px = math.hypot(hx, hy)
        spd_norm = float(np.clip(spd_px / 14.0, 0.0, 1.0))

        # Local combat / spell activity around hero & arena center (excluding HUD)
        a_mid = frames_rgb[t][int(frames_rgb[t].shape[0] * 0.14) : int(frames_rgb[t].shape[0] * 0.78), :]
        b_mid = frames_rgb[t + 1][int(frames_rgb[t + 1].shape[0] * 0.14) : int(frames_rgb[t + 1].shape[0] * 0.78), :]
        mad = float(np.mean(np.abs(b_mid.astype(np.float32) - a_mid.astype(np.float32)))) / 255.0
        mad_sum += mad

        # Center bright spell/cast flash energy around hero (0.32..0.68 x 0.25..0.68)
        ch0, ch1 = int(frames_rgb[t].shape[0] * 0.26), int(frames_rgb[t].shape[0] * 0.66)
        cw0, cw1 = int(frames_rgb[t].shape[1] * 0.34), int(frames_rgb[t].shape[1] * 0.66)
        cdiff = np.abs(frames_rgb[t + 1][ch0:ch1, cw0:cw1].astype(np.float32) - frames_rgb[t][ch0:ch1, cw0:cw1].astype(np.float32))
        spell_energy = float(np.mean(cdiff > 38.0))
        spell_sum += spell_energy

        hp_delta = hp_seq[t + 1] - hp_seq[t]
        mana_delta = mana_seq[t + 1] - mana_seq[t]
        prev_spd = speeds[-1] * 14.0 if speeds else 0.0

        # Priority causal rules matching PoE2 mechanics:
        # 7: Life Flask — rapid HP recovery (or sudden fill jump when injured)
        if hp_delta >= 0.055 and hp_seq[t] < 0.88:
            act = 7
        # 6: Skill Burst — sharp Mana expenditure OR intense local spell burst while holding position
        elif mana_delta <= -0.045 or (spd_px < 2.2 and spell_energy > 0.20):
            act = 6
        # 5: Dodge Roll — sudden high-velocity camera burst / dash spike!
        elif spd_px >= 9.2 or (spd_px >= 6.8 and spd_px - prev_spd >= 4.2):
            act = 5
        # 1..4: Move/Kite N/S/W/E — steady directional inverse camera flow
        elif spd_px >= 1.65:
            if abs(hx) >= abs(hy) * 1.08:
                act = 3 if hx < 0.0 else 4  # West / East
            else:
                act = 1 if hy < 0.0 else 2  # North / South
        # 0: Hold/Attack
        else:
            act = 0

        flow_dx.append(round(hx, 3))
        flow_dy.append(round(hy, 3))
        speeds.append(round(spd_norm, 4))
        actions.append(act)

    mean_mad = mad_sum / max(1, n - 1)
    mean_spell = spell_sum / max(1, n - 1)
    mean_spd = float(np.mean(speeds)) if speeds else 0.0
    hp_var = float(np.max(hp_seq) - np.min(hp_seq)) if hp_seq else 0.0
    mana_var = float(np.max(mana_seq) - np.min(mana_seq)) if mana_seq else 0.0
    # Score rewards active combat (dynamic motion, spell energy, HP/Mana fluctuations)
    combat_score = mean_mad * 8.0 + mean_spell * 4.5 + mean_spd * 1.4 + hp_var * 3.5 + mana_var * 2.5
    return actions, flow_dx, flow_dy, speeds, combat_score


def download_segment(
    archive_id: str,
    filename: str,
    start_s: int,
    dur_s: int,
    dst_mp4: Path,
    height: int = 720,
    *,
    skip_existing: bool = True,
) -> bool:
    if skip_existing and dst_mp4.exists() and dst_mp4.stat().st_size > 500_000:
        return True
    dst_mp4.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://archive.org/download/{archive_id}/{urllib.parse.quote(filename)}"
    tmp = dst_mp4.with_suffix(".tmp.mp4")
    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-ss",
        str(start_s),
        "-i",
        url,
        "-t",
        str(dur_s),
        "-an",
        "-vf",
        f"scale=-2:'min({height},ih)',fps={VIDEO_FPS}",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "23",
        str(tmp),
    ]
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=480)
    except subprocess.TimeoutExpired:
        tmp.unlink(missing_ok=True)
        print(f"  [WARN] segment timed out {archive_id}@{start_s}s", flush=True)
        return False
    if p.returncode != 0 or not tmp.exists() or tmp.stat().st_size < 200_000:
        tmp.unlink(missing_ok=True)
        print(f"  [WARN] segment failed {archive_id}@{start_s}s: {p.stderr[:160]}", flush=True)
        return False
    tmp.replace(dst_mp4)
    return True


def extract_clips_from_mp4(
    mp4_path: Path,
    source_id: str,
    split: str,
    scenario: str,
    title: str,
    stride_sec: float = 5.5,
    min_activity: float = 0.42,
):
    """Stream-scan a 20 FPS segment MP4 at 4 Hz using a bounded 20-frame sliding window.

    Returns lightweight candidate descriptors (zero RGB frame buffers retained in memory!) so peak
    host RAM stays well under 500 MiB even across 700+ v3 clips; frames are decoded in a single
    sequential pass per MP4 only for the final selected clips.
    """
    stride_ticks = max(NUM_FRAMES // 2, int(round(stride_sec * TARGET_HZ)))
    window: collections.deque[np.ndarray] = collections.deque(maxlen=NUM_FRAMES)
    accepted = []
    next_start_tick = 0
    tick_idx = 0

    with av.open(str(mp4_path)) as container:
        stream = container.streams.video[0]
        fps = float(stream.average_rate or VIDEO_FPS)
        decim = max(1, int(round(fps / TARGET_HZ)))
        for idx, frame in enumerate(container.decode(video=0)):
            if idx % decim != 0:
                continue
            arr = frame.to_ndarray(format="rgb24")
            if arr.shape[1] != 640 or arr.shape[0] != 360:
                arr = cv2.resize(arr, (640, 360), interpolation=cv2.INTER_AREA)
            window.append(arr)
            cur_tick = tick_idx
            tick_idx += 1

            if len(window) < NUM_FRAMES:
                continue
            window_start = cur_tick - NUM_FRAMES + 1
            if window_start != next_start_tick:
                continue
            next_start_tick += stride_ticks

            sub_rgb = list(window)
            hp_seq, mana_seq, hud_ok_cnt = [], [], 0
            for fr in sub_rgb:
                hp, mn, ok = parse_poe2_hud_orbs(fr)
                hp_seq.append(hp)
                mana_seq.append(mn)
                if ok:
                    hud_ok_cnt += 1

            # Require PoE2 HUD visible across at least 85% of the clip (eliminates menus/cutscenes/title cards!)
            if hud_ok_cnt < int(NUM_FRAMES * 0.85):
                continue

            actions, fdx, fdy, fspd, score = infer_poe2_actions(sub_rgb, hp_seq, mana_seq)
            if score < min_activity:
                continue

            # Reject static right-side inventory panel overlays
            h0, w0 = sub_rgb[0].shape[:2]
            right_diff = float(
                np.mean(
                    np.abs(
                        sub_rgb[0][int(h0 * 0.15) : int(h0 * 0.72), int(w0 * 0.72) :].astype(np.float32)
                        - sub_rgb[10][int(h0 * 0.15) : int(h0 * 0.72), int(w0 * 0.72) :].astype(np.float32)
                    )
                )
            )
            if right_diff < 5.5:
                continue

            accepted.append({
                "score": score,
                "source_id": source_id,
                "split": split,
                "scenario": scenario,
                "title": title,
                "mp4_path": mp4_path,
                "clip_start_idx": window_start,
                "start_sec": window_start / TARGET_HZ,
                "hp_pct": hp_seq,
                "mana_pct": mana_seq,
                "actions": actions,
                "flow_dx": fdx,
                "flow_dy": fdy,
                "flow_speed": fspd,
            })
    return accepted


def build_clip_meta(split: str, idx: int, cand: dict) -> dict:
    """Build a JSON-serializable clip metadata entry for `dataset_meta.json`."""
    return {
        "clip_id": f"{split}_{idx:03d}",
        "split": split,
        "source_id": cand["source_id"],
        "scenario": cand["scenario"],
        "title": cand["title"],
        "num_frames": NUM_FRAMES,
        "actions": cand["actions"],
        "hp_pct": cand["hp_pct"],
        "mana_pct": cand["mana_pct"],
        "flow_dx": cand["flow_dx"],
        "flow_dy": cand["flow_dy"],
        "flow_speed": cand["flow_speed"],
    }


def export_selected_dataset_clips(
    work_dir: Path,
    sel_train: list[dict],
    sel_val: list[dict],
    *,
    img_size: int = IMG_SIZE,
    frames_640_subdir: str = "frames_640",
) -> tuple[list[dict], list[dict]]:
    """Decode & write frames ONLY for selected train/val clips in a single sequential pass per MP4."""
    train_meta = [build_clip_meta("train", i, c) for i, c in enumerate(sel_train)]
    val_meta = [build_clip_meta("val", i, c) for i, c in enumerate(sel_val)]

    by_mp4: dict[Path, list[tuple[str, str, int]]] = {}
    for split, cands, metas in (("train", sel_train, train_meta), ("val", sel_val, val_meta)):
        for cand, meta in zip(cands, metas):
            mp4_path = Path(cand["mp4_path"])
            start_tick = int(cand["clip_start_idx"])
            by_mp4.setdefault(mp4_path, []).append((split, meta["clip_id"], start_tick))

    for mp4_path, clip_specs in by_mp4.items():
        tick_targets: dict[int, list[tuple[Path, Path, int, str]]] = {}
        written_counts: dict[str, int] = {}
        max_needed_tick = -1
        for split, cid, start_tick in clip_specs:
            d_model = work_dir / f"frames_{img_size}" / split / cid
            d640 = work_dir / frames_640_subdir / split / cid
            d_model.mkdir(parents=True, exist_ok=True)
            d640.mkdir(parents=True, exist_ok=True)
            written_counts[cid] = 0
            for k in range(NUM_FRAMES):
                t_idx = start_tick + k
                tick_targets.setdefault(t_idx, []).append((d_model, d640, k, cid))
            max_needed_tick = max(max_needed_tick, start_tick + NUM_FRAMES - 1)

        with av.open(str(mp4_path)) as container:
            stream = container.streams.video[0]
            fps = float(stream.average_rate or VIDEO_FPS)
            decim = max(1, int(round(fps / TARGET_HZ)))
            tick_idx = 0
            for idx, frame in enumerate(container.decode(video=0)):
                if idx % decim != 0:
                    continue
                cur_tick = tick_idx
                tick_idx += 1
                if cur_tick > max_needed_tick:
                    break
                targets = tick_targets.get(cur_tick)
                if not targets:
                    continue
                arr = frame.to_ndarray(format="rgb24")
                im = Image.fromarray(arr)
                im_model = im.resize((img_size, img_size), Image.Resampling.LANCZOS)
                im640 = im if im.size == (640, 360) else im.resize((640, 360), Image.Resampling.BILINEAR)
                for d_model, d640, k, cid in targets:
                    im_model.save(d_model / f"f{k:03d}.png")
                    im640.save(d640 / f"f{k:03d}.jpg", quality=91)
                    written_counts[cid] += 1

        incomplete = {cid: cnt for cid, cnt in written_counts.items() if cnt != NUM_FRAMES}
        if incomplete:
            raise RuntimeError(
                f"failed to export all {NUM_FRAMES} frames from `{mp4_path}`: incomplete={incomplete}"
            )

    return train_meta, val_meta


def save_hud_demo_clips(
    work_dir: Path,
    val_cands: list[dict],
    max_demo: int = 7,
    *,
    img_size: int = IMG_SIZE,
    demo_subdir: str = "video_demo",
):
    demo_dir = work_dir / demo_subdir
    demo_dir.mkdir(parents=True, exist_ok=True)
    # Pick top dramatic combat clips with diversity across unseen sources
    by_src: dict[str, list[dict]] = {}
    for c in sorted(val_cands, key=lambda x: -x["score"]):
        by_src.setdefault(c["source_id"], []).append(c)
    picked = []
    # Round-robin across unseen sources so the HUD video shows varied boss/combat arenas
    while len(picked) < max_demo:
        added = False
        for src in sorted(by_src.keys()):
            if by_src[src]:
                picked.append(by_src[src].pop(0))
                added = True
                if len(picked) >= max_demo:
                    break
        if not added:
            break

    manifest_clips = []
    for ci, cand in enumerate(picked):
        cid = f"clip_{ci:02d}"
        d_hd = demo_dir / "hd_720" / cid
        d_m = demo_dir / f"model_{img_size}" / cid
        d_hd.mkdir(parents=True, exist_ok=True)
        d_m.mkdir(parents=True, exist_ok=True)
        # Stream-slice ONLY this 5.0 s clip at 1280x720 20 FPS using ffmpeg (zero full-file RAM decode!)
        slice_mp4 = demo_dir / f"_slice_{cid}.mp4"
        try:
            subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-ss",
                    f"{cand['start_sec']:.3f}",
                    "-i",
                    str(cand["mp4_path"]),
                    "-t",
                    "5.3",
                    "-an",
                    "-vf",
                    f"scale=1280:720:flags=lanczos,fps={VIDEO_FPS}",
                    "-c:v",
                    "libx264",
                    "-preset",
                    "ultrafast",
                    "-crf",
                    "16",
                    str(slice_mp4),
                ],
                check=True,
                timeout=60,
            )
            with av.open(str(slice_mp4)) as container:
                raw_frames = [f.to_ndarray(format="rgb24") for f in container.decode(video=0)]
        finally:
            slice_mp4.unlink(missing_ok=True)
        if not raw_frames:
            continue
        if len(raw_frames) >= VIDEO_FRAMES:
            selected_frames = raw_frames[:VIDEO_FRAMES]
        else:
            idxs_20 = np.linspace(0, len(raw_frames) - 1, VIDEO_FRAMES)
            selected_frames = [raw_frames[int(round(fi_f))] for fi_f in idxs_20]
        for k, arr in enumerate(selected_frames):
            im = Image.fromarray(arr)
            im.save(d_hd / f"f{k:03d}.jpg", quality=92)
            if k % 5 == 0:
                im.resize((img_size, img_size), Image.Resampling.LANCZOS).save(d_m / f"t{k // 5:03d}.png")
        manifest_clips.append({
            "clip_id": cid,
            "source_id": cand["source_id"],
            "scenario": cand["scenario"],
            "title": cand["title"],
            "video_frames": VIDEO_FRAMES,
            "model_ticks": NUM_FRAMES,
            "actions_4hz": cand["actions"],
            "hp_4hz": cand["hp_pct"],
            "mana_4hz": cand["mana_pct"],
            "flow_speed_4hz": cand["flow_speed"],
        })
        print(
            f"  [HUD demo] {cid} ({cand['scenario']}, score={cand['score']:.2f}): 100 HD + 20 {img_size}px model frames",
            flush=True,
        )

    (demo_dir / "clips_manifest.json").write_text(
        json.dumps(
            {
                "video_fps": VIDEO_FPS,
                "model_hz": int(TARGET_HZ),
                "model_frames_subdir": f"model_{img_size}",
                "clips": manifest_clips,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def main():
    ap = argparse.ArgumentParser(description="Download and extract real Path of Exile 2 combat clips.")
    ap.add_argument("--work-dir", type=Path, default=Path("work-omni-poe2"))
    ap.add_argument(
        "--img-size",
        type=int,
        default=IMG_SIZE,
        help=f"Square model frame resolution, >= 32 and divisible by 32 (default: {IMG_SIZE})",
    )
    ap.add_argument(
        "--meta-name",
        default="dataset_meta.json",
        help="Output metadata filename under --work-dir (default: dataset_meta.json)",
    )
    ap.add_argument(
        "--demo-subdir",
        default="video_demo",
        help="Output HUD demo subdirectory under --work-dir (default: video_demo)",
    )
    ap.add_argument(
        "--frames-640-subdir",
        default=None,
        help="Output 640x360 labeling frames subdir under --work-dir (default: frames_640, or frames_640_v3 with --v3-expanded)",
    )
    ap.add_argument(
        "--v3-expanded",
        action="store_true",
        help="Use expanded clean zero-webcam v3 Archive.org PoE2 segment list (50s ExileCon gap, 1,180s Jerma gap, plus 100%% unseen Witch video)",
    )
    ap.add_argument(
        "--max-train",
        "--train-clips",
        dest="max_train",
        type=int,
        default=260,
        help="Maximum training clips (default: 260)",
    )
    ap.add_argument(
        "--max-val",
        "--val-clips",
        dest="max_val",
        type=int,
        default=32,
        help="Maximum held-out validation clips (default: 32)",
    )
    ap.add_argument("--demo-clips", type=int, default=7, help="Unseen 1280x720 HUD video clips (default: 7)")
    ap.add_argument("--keep-segments", action="store_true", help="Keep downloaded raw MP4 segments")
    ap.add_argument(
        "--skip-existing-segments",
        action="store_true",
        help="Reuse existing segments in _segments/ without re-downloading (default unless --redownload is set; reused segments are never deleted)",
    )
    ap.add_argument(
        "--redownload",
        action="store_true",
        help="Force re-downloading segments in _segments/ even if cached files already exist",
    )
    args = ap.parse_args()
    if args.redownload and args.skip_existing_segments:
        ap.error("cannot combine --redownload and --skip-existing-segments")
    try:
        img_size = validate_img_size(args.img_size)
        meta_name = validate_single_name("--meta-name", args.meta_name, "file name")
        demo_subdir = validate_single_name("--demo-subdir", args.demo_subdir, "directory name")
        frames_640_subdir = resolve_frames_640_subdir(args.frames_640_subdir, args.v3_expanded)
    except ValueError as exc:
        ap.error(str(exc))

    t0 = time.time()
    args.work_dir.mkdir(parents=True, exist_ok=True)
    seg_dir = args.work_dir / "_segments"
    seg_dir.mkdir(parents=True, exist_ok=True)

    import concurrent.futures

    sources = get_sources(args.v3_expanded)
    tasks = []
    for src_id, split, scenario, title, arch_id, fname, segs in sources:
        for si, (ss, dur) in enumerate(segs):
            mp4 = segment_cache_path(seg_dir, src_id, si, ss, dur, args.v3_expanded)
            tasks.append((src_id, split, scenario, title, arch_id, fname, si, ss, dur, mp4))

    skip_existing = not bool(args.redownload)

    def fetch_one(item):
        src_id, split, scenario, title, arch_id, fname, si, ss, dur, mp4 = item
        if skip_existing and mp4.exists() and mp4.stat().st_size > 500_000:
            print(f"Reusing existing segment {mp4.name} ({arch_id} @ {ss}s +{dur}s)...", flush=True)
            return item, True, True
        print(f"Fetching {src_id} seg {si} ({arch_id} @ {ss}s +{dur}s)...", flush=True)
        ok = download_segment(arch_id, fname, ss, dur, mp4, height=720, skip_existing=skip_existing)
        return item, ok, False

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        fetched = list(ex.map(fetch_one, tasks))

    reused_mp4s = {item[-1] for item, ok, reused in fetched if ok and reused}
    downloaded_mp4s = [item[-1] for item, ok, reused in fetched if ok and not reused]

    train_cands, val_cands = [], []
    for (src_id, split, scenario, title, arch_id, fname, si, ss, dur, mp4), ok, _reused in fetched:
        if not ok:
            continue
        cands = extract_clips_from_mp4(mp4, src_id, split, scenario, title)
        print(f"  -> {len(cands)} active-combat clips extracted from {mp4.name}", flush=True)
        if split == "train":
            train_cands.extend(cands)
        else:
            val_cands.extend(cands)

    # Sort by combat richness and cap cleanly before decoding selected clip frames
    train_cands.sort(key=lambda c: -c["score"])
    val_cands.sort(key=lambda c: -c["score"])
    sel_train = train_cands[: args.max_train]
    sel_val = val_cands[: args.max_val]

    if not sel_train or not sel_val:
        raise SystemExit(f"Empty split extracted! train={len(sel_train)} val={len(sel_val)}")

    print(
        f"\nWriting {len(sel_train)} train + {len(sel_val)} val clips "
        f"({img_size}x{img_size} -> frames_{img_size}/, 640x360 -> {frames_640_subdir}/)...",
        flush=True,
    )
    train_meta, val_meta = export_selected_dataset_clips(
        args.work_dir,
        sel_train,
        sel_val,
        img_size=img_size,
        frames_640_subdir=frames_640_subdir,
    )

    # Save dramatic unseen HD HUD demo clips BEFORE cleaning up raw segments
    if args.demo_clips > 0:
        save_hud_demo_clips(
            args.work_dir,
            val_cands,
            max_demo=args.demo_clips,
            img_size=img_size,
            demo_subdir=demo_subdir,
        )

    cleanup_run_segments(
        downloaded_mp4s,
        reused_mp4s,
        keep_segments=bool(args.keep_segments),
        skip_existing_segments=bool(args.skip_existing_segments),
    )

    act_hist = [0] * len(ACTION_NAMES)
    for m in train_meta + val_meta:
        for a in m["actions"]:
            if 0 <= a < len(ACTION_NAMES):
                act_hist[a] += 1

    meta_out = {
        "hz": TARGET_HZ,
        "num_frames_per_clip": NUM_FRAMES,
        "img_size": img_size,
        "frames_640_subdir": frames_640_subdir,
        "action_names": ACTION_NAMES,
        "class_names": CLASS_NAMES,
        "train": train_meta,
        "val": val_meta,
    }
    meta_path = args.work_dir / meta_name
    meta_path.write_text(json.dumps(meta_out, indent=2), encoding="utf-8")
    print(
        f"\nDone in {time.time() - t0:.1f}s -> {meta_path}\n"
        f"  resolution={img_size}x{img_size}, frames_640_subdir={frames_640_subdir}, "
        f"v3_expanded={args.v3_expanded}, demo_subdir={demo_subdir}\n"
        f"  train={len(train_meta)} clips ({len(train_meta)*NUM_FRAMES} frames), "
        f"val={len(val_meta)} clips ({len(val_meta)*NUM_FRAMES} frames)\n"
        f"  action histogram: {dict(zip(ACTION_NAMES, act_hist))}"
    )


if __name__ == "__main__":
    main()
