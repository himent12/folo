#!/usr/bin/env python3
"""GPU Open-Vocabulary (GroundingDINO) + PoE2 Domain-Fused Auto-Labeler (Wave 3).

Runs on Google Colab GPU (T4 / L4 / A100 / H100) or any CUDA/CPU machine to produce
FOLO `WorldBoxSidecar` files (`train_boxes.json`, `val_boxes.json`) across the 5 PoE2
combat classes:

    0: player      — center-tracked exile refined by open-vocab hero detection
    1: enemy       — GroundingDINO monsters/bosses (on gentle LAB-L CLAHE luminance copy)
                     fused with PoE2 overhead crimson HP bars, camera-compensated motion
                     clusters, and static-ruin false-positive rejection
    2: aoe_hazard  — glowing crimson/amber/violet/cyan spell blasts, laser lines & slam zones
    3: projectile  — fast-moving compact luminous bolts/orbs/arrows (compensated motion + VLM)
    4: loot        — PoE2 item-filter drop plates (dark-plate + crisp text contrast + VLM)

Wave-3 upgrades (enabled by default; disable individually via `--no-*` for ablations):
  - `--clahe`: feeds a LAB L-channel CLAHE (`clipLimit=2.2, tileGridSize=(8,8)`) RGB copy
    into GroundingDINO so dark gothic PoE2 enemies & bosses pop without blowing out spells.
  - `--filter-static-ruins`: rejects low-confidence (`score < 0.44`) GroundingDINO enemy boxes
    without an overlapping overhead HP bar (`IoU < 0.15`) that show near-zero camera-compensated
    foreground motion (`mean_diff < 9.0 and p90_diff < 24.0`), removing static pillars/statues/ruins.
  - `--temporal-smooth`: 3-frame IoU-matched (`>= 0.35`) coordinate smoothing `(0.20, 0.60, 0.20)`
    for classes `{1, 2, 3}` plus single-frame dropout bridging for classes `{1, 2}` (`score >= 0.50`).
  - `--out-labels-subdir`: writes outputs cleanly to `<work-dir>/<subdir>` (default: `labels`).
  - `--meta-name`: metadata filename under `--work-dir` (default: `dataset_meta.json`).
  - `--frames-640-subdir`: 640px frame directory under `--work-dir` (default: `meta["frames_640_subdir"]`
    or `frames_640`).

v3 High-Precision Preset (`--v3`, or toggle flags individually):
  - Defaults to `IDEA-Research/grounding-dino-base` + `--img-short-edge 640` (unless overridden).
  - `--split-prompts`: runs two focused GroundingDINO passes per batch (entities vs effects/loot).
  - `--temporal-persist`: prunes uncorroborated `comp_diff` enemy blobs and single-frame low/mid
    confidence `enemy`/`projectile` flicker (before per-class capping).
  - Automatic native `torch.bfloat16` autocast on SM >= 8.0 Ampere/Hopper GPUs with FP16 fallback on T4.

Requirements (Colab GPU):
    pip install transformers torch opencv-python-headless pillow numpy
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

_SCRIPT_DIR = str(Path(__file__).resolve().parent)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

from label_poe2_post import (  # noqa: E402
    DEFAULT_MAX_PER_CLS,
    _best_iou_match,
    box_iou,
    corroborate_enemy_candidates,
    in_hud_mask,
    nms_per_class,
    postprocess_clip_boxes,
    resolve_frames_640_subdir,
    sanitize_frame_boxes,
    select_cuda_autocast_dtype,
    temporal_persist_clip_boxes,
    temporal_smooth_clip_boxes,
    validate_subdir_name,
)

CLASS_NAMES = ["player", "enemy", "aoe_hazard", "projectile", "loot"]

# GroundingDINO dot-separated prompt groups mapped cleanly to PoE2 classes (dot-terminated per HF spec).
GDINO_PROMPT = (
    "monster . boss creature . demon . enemy . skeleton . tentacle . "
    "fire explosion . red laser . glowing magic . lightning . "
    "glowing orb . fireball . "
    "text label . floating text . "
    "knight warrior ."
)

# Focused v3 split prompts so GroundingDINO's BERT token budget doesn't dilute enemy detection.
GDINO_PROMPT_ENTITIES = (
    "monster . demon . boss creature . enemy . skeleton . spider . zombie . warrior hero ."
)
GDINO_PROMPT_EFFECTS = (
    "fire explosion . glowing spell . red beam . lightning ring . "
    "fireball . glowing orb . arrow projectile . floating text label ."
)

V2_DEFAULT_MODEL = "IDEA-Research/grounding-dino-tiny"
V3_DEFAULT_MODEL = "IDEA-Research/grounding-dino-base"
V2_DEFAULT_SHORT_EDGE = 384
V3_DEFAULT_SHORT_EDGE = 640

PROMPT_KEYWORDS = [
    (4, ("text", "label", "tag", "treasure", "chest")),
    (3, ("orb", "fireball", "arrow", "bolt", "sphere", "projectile")),
    (2, ("fire", "explosion", "laser", "magic", "spell", "lightning", "lava", "blast", "beam", "ring")),
    (0, ("knight", "warrior", "mage", "character", "hero", "person")),
    (1, ("monster", "boss", "creature", "demon", "enemy", "skeleton", "spider", "tentacle", "beast", "golem", "zombie")),
]


def label_to_class_id(phrase: str, default_class_id: int = 1) -> int:
    low = phrase.lower().strip()
    for cid, kws in PROMPT_KEYWORDS:
        if any(k in low for k in kws):
            return cid
    return default_class_id


def enhance_clahe_rgb(rgb: np.ndarray) -> np.ndarray:
    """Gentle LAB L-channel CLAHE so dark gothic PoE2 enemies pop without blowing out bright spells."""
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
    l_enh = clahe.apply(l_ch)
    return cv2.cvtColor(cv2.merge((l_enh, a_ch, b_ch)), cv2.COLOR_LAB2RGB)


def detect_enemy_hp_bars(rgb: np.ndarray) -> list[dict]:
    """Detect PoE2 crimson horizontal enemy health bars and infer enemy boxes below them."""
    h, w, _ = rgb.shape
    r = rgb[:, :, 0].astype(np.int16)
    g = rgb[:, :, 1].astype(np.int16)
    b = rgb[:, :, 2].astype(np.int16)
    red_mask = ((r > 130) & (r - g > 60) & (r - b > 60) & (g < 85) & (b < 85)).astype(np.uint8) * 255
    red_mask = cv2.morphologyEx(red_mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 1)))
    n_lbl, _, stats, _ = cv2.connectedComponentsWithStats(red_mask, connectivity=8)
    out = []
    for i in range(1, n_lbl):
        x, y, bw, bh, area = stats[i]
        cx, cy = (x + 0.5 * bw) / w, (y + 0.5 * bh) / h
        nw, nh = bw / w, bh / h
        if in_hud_mask(cx, cy):
            continue
        if abs(cx - 0.50) < 0.07 and 0.33 <= cy <= 0.44:
            continue  # Hero's own overhead bar
        aspect = bw / max(1.0, float(bh))
        fill = area / max(1.0, float(bw * bh))
        if aspect >= 2.5 and 0.020 <= nw <= 0.15 and 0.004 <= nh <= 0.026 and fill >= 0.42:
            ew = min(0.24, max(0.070, nw * 1.45))
            eh = min(0.32, max(0.12, nw * 2.0))
            ecy = min(0.84, cy + 0.50 * eh)
            out.append({"class_id": 1, "cx": cx, "cy": ecy, "w": ew, "h": eh, "score": 0.80})
    return out


def detect_aoe_hazards(hsv: np.ndarray) -> list[dict]:
    """Detect glowing crimson/amber/violet/cyan spell telegraphs, beams & ground explosions."""
    h, w, _ = hsv.shape
    H, S, V = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    warm_glow = ((H <= 24) | (H >= 158)) & (S >= 135) & (V >= 145)
    arcane_glow = ((H >= 122) & (H <= 157)) & (S >= 120) & (V >= 150)
    frost_glow = ((H >= 88) & (H <= 116)) & (S >= 140) & (V >= 185)
    mask = (warm_glow | arcane_glow | frost_glow).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    n_lbl, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    out = []
    frame_area = float(w * h)
    for i in range(1, n_lbl):
        x, y, bw, bh, area = stats[i]
        area_frac = area / frame_area
        if not (0.0030 <= area_frac <= 0.20):
            continue
        cx, cy = (x + 0.5 * bw) / w, (y + 0.5 * bh) / h
        nw, nh = bw / w, bh / h
        if in_hud_mask(cx, cy) or nw > 0.48 or nh > 0.48:
            continue
        # Exclude hero cast core if very tiny
        if math.hypot(cx - 0.50, cy - 0.46) < 0.045 and area_frac < 0.006:
            continue
        score = min(0.86, 0.50 + 2.0 * area_frac)
        out.append({"class_id": 2, "cx": cx, "cy": cy, "w": nw, "h": nh, "score": score})
    return out


def compute_compensated_diff(
    prev_gray: np.ndarray | None,
    cur_gray: np.ndarray,
) -> tuple[np.ndarray | None, float, bool]:
    """Compensate isometric camera pan via phase correlation and return `(absdiff, resp, aligned)`."""
    if prev_gray is None:
        return None, 0.0, False
    h, w = cur_gray.shape
    a_sm = cv2.resize(prev_gray, (160, 90)).astype(np.float32)
    b_sm = cv2.resize(cur_gray, (160, 90)).astype(np.float32)
    win = np.outer(np.hanning(54), np.hanning(120)).astype(np.float32)
    (sx, sy), resp = cv2.phaseCorrelate(a_sm[14:68, 20:140] * win, b_sm[14:68, 20:140] * win)
    aligned = bool(resp > 0.05 and abs(sx) < 22.0 and abs(sy) < 16.0)
    if aligned:
        M = np.float32([[1, 0, sx * (w / 160.0)], [0, 1, sy * (h / 90.0)]])
        warped = cv2.warpAffine(prev_gray, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
    else:
        warped = prev_gray
    return cv2.absdiff(cur_gray, warped), float(resp), aligned


def is_static_ruin_enemy_fp(
    box: dict,
    hp_bar_enemies: list[dict],
    comp_diff: np.ndarray | None,
    resp: float,
    aligned: bool,
) -> bool:
    """Return True if a low-confidence GroundingDINO enemy box is a static background ruin/pillar."""
    if box["class_id"] != 1 or box.get("score", 1.0) >= 0.44:
        return False
    if comp_diff is None or not aligned or resp <= 0.05:
        return False
    if any(box_iou(box, hb) >= 0.15 for hb in hp_bar_enemies):
        return False
    h, w = comp_diff.shape
    x1 = max(0, min(w - 1, int((box["cx"] - 0.5 * box["w"]) * w)))
    y1 = max(0, min(h - 1, int((box["cy"] - 0.5 * box["h"]) * h)))
    x2 = max(x1 + 1, min(w, int((box["cx"] + 0.5 * box["w"]) * w)))
    y2 = max(y1 + 1, min(h, int((box["cy"] + 0.5 * box["h"]) * h)))
    patch = comp_diff[y1:y2, x1:x2]
    if patch.size == 0:
        return False
    mean_diff = float(np.mean(patch))
    p90_diff = float(np.percentile(patch, 90))
    return mean_diff < 9.0 and p90_diff < 24.0


def detect_compensated_motion_entities(
    comp_diff: np.ndarray | None,
    resp: float,
    hsv: np.ndarray,
) -> tuple[list[dict], list[dict]]:
    """Isolate independently moving enemies & fast luminous projectiles from camera-compensated absdiff."""
    if comp_diff is None:
        return [], []
    h, w = comp_diff.shape
    S, V = hsv[:, :, 1], hsv[:, :, 2]

    # 1. Fast compact luminous projectiles
    proj_mask = ((comp_diff >= 36) & (V >= 190) & (S >= 85)).astype(np.uint8) * 255
    proj_mask = cv2.morphologyEx(proj_mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    proj_mask = cv2.dilate(proj_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)), iterations=1)
    n_p, _, stats_p, _ = cv2.connectedComponentsWithStats(proj_mask, connectivity=8)
    projectiles = []
    frame_area = float(w * h)
    for i in range(1, n_p):
        x, y, bw, bh, area = stats_p[i]
        af = area / frame_area
        if not (0.0005 <= af <= 0.0052):
            continue
        cx, cy = (x + 0.5 * bw) / w, (y + 0.5 * bh) / h
        if in_hud_mask(cx, cy) or math.hypot(cx - 0.50, cy - 0.46) < 0.070:
            continue
        projectiles.append({
            "class_id": 3,
            "cx": cx,
            "cy": cy,
            "w": float(np.clip(bw / w, 0.028, 0.095)),
            "h": float(np.clip(bh / h, 0.032, 0.105)),
            "score": 0.60,
        })

    # 2. Independently moving medium/large monsters/bosses (when camera pan aligned cleanly)
    enemies = []
    if resp > 0.10:
        mob_mask = (comp_diff >= 28).astype(np.uint8) * 255
        mob_mask = cv2.morphologyEx(mob_mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        mob_mask = cv2.morphologyEx(mob_mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
        n_m, _, stats_m, _ = cv2.connectedComponentsWithStats(mob_mask, connectivity=8)
        for i in range(1, n_m):
            x, y, bw, bh, area = stats_m[i]
            af = area / frame_area
            if not (0.0065 <= af <= 0.11):
                continue
            cx, cy = (x + 0.5 * bw) / w, (y + 0.5 * bh) / h
            nw, nh = bw / w, bh / h
            if in_hud_mask(cx, cy) or nw > 0.34 or nh > 0.38:
                continue
            if math.hypot(cx - 0.50, cy - 0.46) < 0.085 and af < 0.035:
                continue  # Skip center hero motion
            # Exclude bright pure fire/spell flashes (handled by AoE detector)
            patch_s = float(np.mean(S[y : y + bh, x : x + bw]))
            patch_v = float(np.mean(V[y : y + bh, x : x + bw]))
            if patch_s > 135.0 and patch_v > 175.0:
                continue
            enemies.append({
                "class_id": 1,
                "cx": cx,
                "cy": cy,
                "w": nw,
                "h": nh,
                "score": 0.44,
                "_source": "comp_diff",
            })

    return enemies, projectiles


def detect_loot_plates(rgb: np.ndarray) -> list[dict]:
    """Detect PoE2 rectangular dark-backed item drop plates (e.g. `LARGE SOUL CORE`, `79 GOLD`, `SCROLL OF WISDOM`)."""
    h, w, _ = rgb.shape
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    # Dark interior plates with crisp high-contrast bright text letters inside
    tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (9, 5)))
    txt_mask = (tophat >= 48).astype(np.uint8) * 255
    # Connect characters horizontally into plate banners
    merged = cv2.morphologyEx(txt_mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (11, 3)))
    n_lbl, _, stats, _ = cv2.connectedComponentsWithStats(merged, connectivity=8)
    out = []
    for i in range(1, n_lbl):
        x, y, bw, bh, area = stats[i]
        nw, nh = bw / w, bh / h
        if not (0.045 <= nw <= 0.22 and 0.016 <= nh <= 0.046):
            continue
        aspect = bw / max(1.0, float(bh))
        if not (2.1 <= aspect <= 8.5):
            continue
        cx, cy = (x + 0.5 * bw) / w, (y + 0.5 * bh) / h
        if in_hud_mask(cx, cy) or cy < 0.12 or cy > 0.78:
            continue
        # PoE2 loot plates have a dark background behind bright crisp letters (median < 60, p95 > 135)
        patch_g = gray[max(0, y - 2) : min(h, y + bh + 2), max(0, x - 3) : min(w, x + bw + 3)]
        if patch_g.size < 20:
            continue
        med = float(np.median(patch_g))
        p95 = float(np.percentile(patch_g, 95))
        if med <= 55.0 and p95 >= 125.0 and (p95 - med) >= 80.0:
            out.append({
                "class_id": 4,
                "cx": cx,
                "cy": cy,
                "w": min(0.24, nw + 0.014),
                "h": min(0.055, nh + 0.010),
                "score": 0.72,
            })
    return out


class GroundingDinoDetector:
    """Batched HuggingFace GroundingDINO open-vocabulary detector on CUDA GPU."""

    def __init__(
        self,
        model_id: str,
        device: str,
        box_thresh: float,
        text_thresh: float,
        img_short_edge: int = 384,
        split_prompts: bool = False,
    ):
        import torch
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        self.torch = torch
        self.device = f"cuda:{device}" if device.isdigit() else device
        self.box_thresh = box_thresh
        self.text_thresh = text_thresh
        self.split_prompts = split_prompts
        self.processor = AutoProcessor.from_pretrained(model_id)
        # Keep inference near native 640x360 frame size rather than upscaling 2x to 800x1333,
        # cutting VRAM by ~4x (fits easily on 15 GB T4 GPUs) and running ~3-4x faster.
        if hasattr(self.processor, "image_processor"):
            self.processor.image_processor.size = {
                "shortest_edge": img_short_edge,
                "longest_edge": int(round(img_short_edge * 16.0 / 9.0)),
            }
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id).to(self.device)
        self.model.eval()
        self.amp_dtype = select_cuda_autocast_dtype(torch, self.device)
        self.use_fp16 = self.amp_dtype == torch.float16

    def _predict_prompt_batch(
        self,
        pil_images: list[Image.Image],
        prompt: str,
        batch_size: int = 8,
        *,
        default_class_id: int = 1,
    ) -> list[list[dict]]:
        all_out = []
        for i in range(0, len(pil_images), batch_size):
            chunk = pil_images[i : i + batch_size]
            texts = [prompt] * len(chunk)
            inputs = self.processor(images=chunk, text=texts, return_tensors="pt").to(self.device)
            with self.torch.inference_mode():
                if self.amp_dtype is not None:
                    with self.torch.amp.autocast("cuda", dtype=self.amp_dtype):
                        outputs = self.model(**inputs)
                else:
                    outputs = self.model(**inputs)
                if getattr(outputs, "logits", None) is not None:
                    outputs.logits = outputs.logits.float()
                if getattr(outputs, "pred_boxes", None) is not None:
                    outputs.pred_boxes = outputs.pred_boxes.float()
            target_sizes = [(im.height, im.width) for im in chunk]
            results = self.processor.post_process_grounded_object_detection(
                outputs,
                inputs.input_ids,
                threshold=self.box_thresh,
                text_threshold=self.text_thresh,
                target_sizes=target_sizes,
            )
            for im, res in zip(chunk, results):
                w, h = float(im.width), float(im.height)
                boxes_out = []
                labels = res.get("text_labels") or res.get("labels") or []
                boxes_np = res["boxes"].detach().float().cpu().numpy()
                scores_np = res["scores"].detach().float().cpu().numpy()
                for box, sc, lbl in zip(boxes_np, scores_np, labels):
                    x1, y1, x2, y2 = float(box[0] / w), float(box[1] / h), float(box[2] / w), float(box[3] / h)
                    x1, y1, x2, y2 = max(0.0, min(1.0, x1)), max(0.0, min(1.0, y1)), max(0.0, min(1.0, x2)), max(0.0, min(1.0, y2))
                    bw, bh = x2 - x1, y2 - y1
                    cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
                    if bw < 0.02 or bh < 0.02 or in_hud_mask(cx, cy):
                        continue
                    cid = label_to_class_id(str(lbl), default_class_id=default_class_id)
                    if cid == 1 and (bw * bh > 0.18 or bw > 0.36 or bh > 0.42):
                        continue  # Drop giant background terrain / ruin false positives
                    if bw * bh > 0.28:
                        continue
                    boxes_out.append({
                        "class_id": cid,
                        "cx": cx,
                        "cy": cy,
                        "w": bw,
                        "h": bh,
                        "score": float(sc),
                        "_source": "gdino",
                    })
                all_out.append(boxes_out)
            del inputs, outputs
        return all_out

    def predict_batch(
        self,
        pil_images: list[Image.Image],
        batch_size: int = 8,
        *,
        split_prompts: bool | None = None,
    ) -> list[list[dict]]:
        use_split = self.split_prompts if split_prompts is None else split_prompts
        if not use_split:
            return self._predict_prompt_batch(pil_images, GDINO_PROMPT, batch_size=batch_size, default_class_id=1)
        ent_out = self._predict_prompt_batch(
            pil_images, GDINO_PROMPT_ENTITIES, batch_size=batch_size, default_class_id=1
        )
        fx_out = self._predict_prompt_batch(
            pil_images, GDINO_PROMPT_EFFECTS, batch_size=batch_size, default_class_id=2
        )
        return [a + b for a, b in zip(ent_out, fx_out)]


def label_clip_frames(
    frame_paths: list[Path],
    detector: GroundingDinoDetector,
    batch_size: int,
    *,
    use_clahe: bool = True,
    filter_static_ruins: bool = True,
    temporal_persist: bool = False,
    temporal_smooth: bool = True,
) -> tuple[list[list[dict]], int, int, int]:
    raw_rgbs = [np.array(Image.open(p).convert("RGB")) for p in frame_paths]
    if use_clahe:
        dino_pils = [Image.fromarray(enhance_clahe_rgb(rgb)) for rgb in raw_rgbs]
    else:
        dino_pils = [Image.fromarray(rgb) for rgb in raw_rgbs]
    vlm_batches = detector.predict_batch(dino_pils, batch_size=batch_size)

    frame_cands: list[list[dict]] = []
    prev_gray = None
    dropped_ruins = 0

    for rgb, vlm_boxes in zip(raw_rgbs, vlm_batches):
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        cur_gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        hp_bar_enemies = [{**hb, "_source": "hp_bar", "_hp_anchored": True} for hb in detect_enemy_hp_bars(rgb)]
        comp_diff, resp, aligned = compute_compensated_diff(prev_gray, cur_gray)

        cands = []
        gdino_enemies = []
        player_cand = None
        for b in vlm_boxes:
            b_tag = {**b, "_source": b.get("_source", "gdino")}
            cid = b_tag["class_id"]
            dist_hero = math.hypot(b_tag["cx"] - 0.50, b_tag["cy"] - 0.46)
            if cid == 0:
                if dist_hero <= 0.13 and b_tag["w"] <= 0.18 and b_tag["h"] <= 0.28:
                    if player_cand is None or b_tag["score"] > player_cand["score"]:
                        player_cand = b_tag
                else:
                    enemy_b = {**b_tag, "class_id": 1, "score": b_tag["score"] * 0.92}
                    if filter_static_ruins and is_static_ruin_enemy_fp(enemy_b, hp_bar_enemies, comp_diff, resp, aligned):
                        dropped_ruins += 1
                        continue
                    if any(box_iou(enemy_b, hb) >= 0.15 for hb in hp_bar_enemies):
                        enemy_b["_hp_anchored"] = True
                    gdino_enemies.append(enemy_b)
                    cands.append(enemy_b)
            else:
                if cid == 1 and dist_hero < 0.055 and b_tag["w"] * b_tag["h"] < 0.03:
                    continue
                if cid == 1 and filter_static_ruins and is_static_ruin_enemy_fp(b_tag, hp_bar_enemies, comp_diff, resp, aligned):
                    dropped_ruins += 1
                    continue
                if cid == 1:
                    if any(box_iou(b_tag, hb) >= 0.15 for hb in hp_bar_enemies):
                        b_tag["_hp_anchored"] = True
                    gdino_enemies.append(b_tag)
                cands.append(b_tag)

        if player_cand is not None:
            cands.append(player_cand)
        else:
            cands.append({"class_id": 0, "cx": 0.50, "cy": 0.46, "w": 0.072, "h": 0.135, "score": 0.90})

        cands.extend(hp_bar_enemies)
        cands.extend(detect_aoe_hazards(hsv))
        mob_mot, proj_mot = detect_compensated_motion_entities(comp_diff, resp, hsv)
        cands.extend(corroborate_enemy_candidates(gdino_enemies, mob_mot, hp_bar_enemies))
        cands.extend(proj_mot)
        cands.extend(detect_loot_plates(rgb))

        frame_cands.append(cands)
        prev_gray = cur_gray

    clip_boxes, persist_dropped, bridged_boxes = postprocess_clip_boxes(
        frame_cands,
        temporal_persist=temporal_persist,
        temporal_smooth=temporal_smooth,
    )
    return clip_boxes, dropped_ruins, persist_dropped, bridged_boxes


def render_contact_sheet(samples: list[tuple[Path, list[dict], str]], out_path: Path):
    cols = {0: (245, 198, 66), 1: (239, 68, 68), 2: (249, 115, 22), 3: (34, 211, 238), 4: (34, 197, 94)}
    tags = {0: "HERO", 1: "ENEMY", 2: "AOE", 3: "PROJ", 4: "LOOT"}
    tw, th = 480, 270
    grid = Image.new("RGB", (tw * 2, th * 4), (10, 12, 18))
    for idx, (fp, boxes, title) in enumerate(samples[:8]):
        im = Image.open(fp).convert("RGB").resize((tw, th), Image.Resampling.LANCZOS)
        d = ImageDraw.Draw(im)
        for b in boxes:
            col = cols.get(b["class_id"], (255, 255, 255))
            x1, y1 = int((b["cx"] - 0.5 * b["w"]) * tw), int((b["cy"] - 0.5 * b["h"]) * th)
            x2, y2 = int((b["cx"] + 0.5 * b["w"]) * tw), int((b["cy"] + 0.5 * b["h"]) * th)
            d.rectangle([x1, y1, x2, y2], outline=col, width=2)
            d.text((x1 + 2, max(2, y1 - 11)), tags[b["class_id"]], fill=col)
        d.rectangle([0, 0, tw, 18], fill=(10, 12, 18))
        d.text((6, 3), f"{title} ({len(boxes)} boxes)", fill=(240, 244, 250))
        grid.paste(im, ((idx % 2) * tw, (idx // 2) * th))
    grid.save(out_path, quality=92)


def resolve_labeler_config(args) -> dict:
    """Resolve v2 defaults vs `--v3` high-precision preset while honoring explicit flag overrides."""
    v3 = bool(args.v3)
    model = args.model if args.model is not None else (V3_DEFAULT_MODEL if v3 else V2_DEFAULT_MODEL)
    img_short_edge = (
        int(args.img_short_edge)
        if args.img_short_edge is not None
        else (V3_DEFAULT_SHORT_EDGE if v3 else V2_DEFAULT_SHORT_EDGE)
    )
    if img_short_edge <= 0:
        raise ValueError(f"invalid --img-short-edge {img_short_edge}: must be > 0")
    split_prompts = bool(v3) if args.split_prompts is None else bool(args.split_prompts)
    temporal_persist = bool(v3) if args.temporal_persist is None else bool(args.temporal_persist)
    return {
        "model": model,
        "img_short_edge": img_short_edge,
        "split_prompts": split_prompts,
        "temporal_persist": temporal_persist,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="GPU GroundingDINO + PoE2 domain-fused entity auto-labeler.")
    ap.add_argument("--work-dir", type=Path, default=Path("work-omni-poe2"))
    ap.add_argument("--meta-name", default="dataset_meta.json", help="Metadata filename under --work-dir (default: dataset_meta.json)")
    ap.add_argument(
        "--frames-640-subdir",
        default=None,
        help="Input 640x360 frames subdir under --work-dir (default: meta['frames_640_subdir'] or frames_640)",
    )
    ap.add_argument("--out-labels-subdir", default="labels", help="Output labels subdir under --work-dir (default: labels)")
    ap.add_argument("--v3", action="store_true", help="Enable v3 preset (grounding-dino-base, 640px, --split-prompts, --temporal-persist)")
    ap.add_argument("--model", default=None, help=f"GroundingDINO model ID (default: {V2_DEFAULT_MODEL}, or {V3_DEFAULT_MODEL} with --v3)")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--img-short-edge", type=int, default=None, help=f"Detector short-edge size (default: {V2_DEFAULT_SHORT_EDGE}, or {V3_DEFAULT_SHORT_EDGE} with --v3)")
    ap.add_argument("--box-thresh", type=float, default=0.22)
    ap.add_argument("--text-thresh", type=float, default=0.18)
    ap.add_argument(
        "--clahe",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Feed gentle LAB-L CLAHE luminance copy into GroundingDINO (default: on)",
    )
    ap.add_argument(
        "--filter-static-ruins",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Drop low-confidence static GroundingDINO enemy false positives via compensated motion (default: on)",
    )
    ap.add_argument(
        "--split-prompts",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Run two focused GroundingDINO passes per batch: entities vs hazards/projectiles/loot (default: off, on with --v3)",
    )
    ap.add_argument(
        "--temporal-persist",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Prune uncorroborated comp_diff enemy blobs and single-frame low/mid-confidence enemy/projectile flicker (default: off, on with --v3)",
    )
    ap.add_argument(
        "--temporal-smooth",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="3-frame IoU-matched box smoothing (classes 1/2/3) & dropout bridging (classes 1/2) (default: on)",
    )
    return ap


def main():
    ap = build_arg_parser()
    args = ap.parse_args()
    try:
        out_labels_subdir = validate_subdir_name("--out-labels-subdir", args.out_labels_subdir)
        meta_name = validate_subdir_name("--meta-name", args.meta_name)
        if args.frames_640_subdir is not None:
            validate_subdir_name("--frames-640-subdir", args.frames_640_subdir)
        cfg = resolve_labeler_config(args)
    except ValueError as exc:
        ap.error(str(exc))

    t0 = time.time()
    meta = json.loads((args.work_dir / meta_name).read_text(encoding="utf-8"))
    try:
        frames_640_subdir = resolve_frames_640_subdir(args.frames_640_subdir, meta)
    except ValueError as exc:
        ap.error(str(exc))
    labels_dir = args.work_dir / out_labels_subdir
    labels_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"Loading GroundingDINO `{cfg['model']}` on {args.device} "
        f"(v3={args.v3}, meta={meta_name}, frames_640={frames_640_subdir}, batch={args.batch_size}, "
        f"short_edge={cfg['img_short_edge']}, split_prompts={cfg['split_prompts']}, "
        f"temporal_persist={cfg['temporal_persist']}, clahe={args.clahe}, "
        f"filter_static_ruins={args.filter_static_ruins}, temporal_smooth={args.temporal_smooth}, "
        f"out={labels_dir})...",
        flush=True,
    )
    detector = GroundingDinoDetector(
        cfg["model"],
        args.device,
        args.box_thresh,
        args.text_thresh,
        img_short_edge=cfg["img_short_edge"],
        split_prompts=cfg["split_prompts"],
    )
    print(f"  autocast dtype: {detector.amp_dtype}", flush=True)

    preview_samples = []
    for split in ("train", "val"):
        clips = meta[split]
        episodes = {}
        cls_counts = [0] * 5
        total_frames = 0
        total_dropped_ruins = 0
        total_persist_dropped = 0
        total_bridged = 0
        for ci, clip in enumerate(clips):
            cid = clip["clip_id"]
            n = int(clip["num_frames"])
            fdir = args.work_dir / frames_640_subdir / split / cid
            fpaths = [fdir / f"f{f:03d}.jpg" for f in range(n)]
            ep_boxes, dropped_r, persist_d, bridged_b = label_clip_frames(
                fpaths,
                detector,
                args.batch_size,
                use_clahe=args.clahe,
                filter_static_ruins=args.filter_static_ruins,
                temporal_persist=cfg["temporal_persist"],
                temporal_smooth=args.temporal_smooth,
            )
            total_dropped_ruins += dropped_r
            total_persist_dropped += persist_d
            total_bridged += bridged_b
            episodes[cid] = ep_boxes
            for fboxes in ep_boxes:
                total_frames += 1
                for b in fboxes:
                    cls_counts[b["class_id"]] += 1
            if len(preview_samples) < 8 and (split == "val" or ci % max(1, len(clips) // 6) == 0):
                mid = n // 2
                preview_samples.append((fpaths[mid], ep_boxes[mid], f"{cid} ({clip.get('scenario', '')})"))
            if (ci + 1) % 25 == 0 or ci + 1 == len(clips):
                print(
                    f"  [{split}] labeled {ci + 1}/{len(clips)} clips ({total_frames} frames, {time.time() - t0:.1f}s) "
                    f"counts={dict(zip(CLASS_NAMES, cls_counts))} ruins_dropped={total_dropped_ruins} "
                    f"persist_dropped={total_persist_dropped} bridged={total_bridged}",
                    flush=True,
                )

        sidecar = {"classes": CLASS_NAMES, "episodes": episodes}
        out_json = labels_dir / f"{split}_boxes.json"
        out_json.write_text(json.dumps(sidecar), encoding="utf-8")
        print(
            f"Saved {out_json} ({len(episodes)} clips, counts={dict(zip(CLASS_NAMES, cls_counts))}, "
            f"ruins_dropped={total_dropped_ruins}, persist_dropped={total_persist_dropped}, bridged={total_bridged})",
            flush=True,
        )

    if preview_samples:
        prev_path = labels_dir / "label_preview.jpg"
        render_contact_sheet(preview_samples, prev_path)
        print(f"Saved visual QA contact sheet -> {prev_path}", flush=True)
    print(f"\nAuto-labeling complete in {time.time() - t0:.1f}s!")


if __name__ == "__main__":
    main()
