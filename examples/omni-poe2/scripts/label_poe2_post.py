"""Pure-Python post-processing, CUDA autocast selection, and validation helpers for `label_poe2_colab.py`.

Kept dependency-free (standard library only) so NMS, temporal persistence, corroboration,
smoothing, CUDA BF16 capability probing, and path validation can be imported and tested
without OpenCV, PyTorch, or GPU drivers.
"""

from __future__ import annotations

import inspect
from pathlib import Path

DEFAULT_MAX_PER_CLS: dict[int, int] = {0: 1, 1: 8, 2: 6, 3: 7, 4: 6}


def validate_subdir_name(flag: str, name: str) -> str:
    """Validate that a subdirectory/filename CLI flag is a single relative normal path segment."""
    if (
        not isinstance(name, str)
        or not name
        or name in (".", "..")
        or "/" in name
        or "\\" in name
        or ":" in name
        or "\x00" in name
        or Path(name).is_absolute()
        or len(Path(name).parts) != 1
    ):
        raise ValueError(
            f"invalid {flag} value {name!r}: expected a single relative name without path separators"
        )
    return name


def resolve_frames_640_subdir(cli_val: str | None, meta: dict) -> str:
    """Resolve and validate the 640px labeling frames subdir from CLI override or metadata JSON."""
    if cli_val is not None:
        return validate_subdir_name("--frames-640-subdir", cli_val)
    meta_val = meta.get("frames_640_subdir")
    if meta_val is None:
        return "frames_640"
    if not isinstance(meta_val, str):
        raise ValueError(
            f"invalid metadata `frames_640_subdir` value {meta_val!r}: expected a single relative directory name"
        )
    return validate_subdir_name("meta.frames_640_subdir", meta_val)


def select_cuda_autocast_dtype(torch_mod, device: str):
    """Select `torch.bfloat16` only on native Ampere/Hopper+ CUDA GPUs (SM >= 8.0), else `torch.float16`.

    Probes the exact CUDA device index specified by `device` (not blindly default GPU 0) and
    checks native hardware support (`major >= 8` plus `is_bf16_supported(including_emulation=False)`
    when supported by the installed PyTorch build) so T4 (SM 7.5) strictly uses `torch.float16`.
    """
    dev_str = f"cuda:{device}" if isinstance(device, str) and device.isdigit() else str(device)
    device_ctor = getattr(torch_mod, "device", None)
    if callable(device_ctor):
        dev = device_ctor(dev_str)
        if getattr(dev, "type", None) != "cuda":
            return None
    else:
        if not dev_str.lower().startswith("cuda"):
            return None
        dev = dev_str

    cuda_mod = getattr(torch_mod, "cuda", None)
    if cuda_mod is None:
        return torch_mod.float16

    get_cap = getattr(cuda_mod, "get_device_capability", None)
    if not callable(get_cap):
        return torch_mod.float16
    try:
        major, _minor = get_cap(dev)
    except Exception:
        return torch_mod.float16
    if int(major) < 8:
        return torch_mod.float16

    is_bf16 = getattr(cuda_mod, "is_bf16_supported", None)
    if callable(is_bf16):
        try:
            sig = inspect.signature(is_bf16)
            supports_emul_kw = "including_emulation" in sig.parameters
        except (TypeError, ValueError):
            supports_emul_kw = False
        if supports_emul_kw:
            dev_ctx = getattr(cuda_mod, "device", None)
            try:
                if callable(dev_ctx):
                    with dev_ctx(dev):
                        native_ok = bool(is_bf16(including_emulation=False))
                else:
                    native_ok = bool(is_bf16(including_emulation=False))
            except Exception:
                native_ok = False
            if not native_ok:
                return torch_mod.float16

    return torch_mod.bfloat16


def in_hud_mask(cx: float, cy: float) -> bool:
    """Return True if normalized (cx, cy) lies inside static PoE2 HUD overlays."""
    if cy >= 0.78 and (cx <= 0.28 or cx >= 0.72):
        return True  # Life Orb + flasks / Mana Orb + skill bar
    if cy >= 0.71 and (cx <= 0.16 or cx >= 0.84):
        return True  # Life/Mana numeric overlays above globes + bottom-left chat
    if cy >= 0.90:
        return True  # Bottom XP / center HUD bar
    if cy <= 0.09 and 0.24 <= cx <= 0.76:
        return True  # Top-center Boss name & HP bar
    if cy <= 0.42 and cx >= 0.77:
        return True  # Top-right minimap & quest tracker list
    if cy <= 0.15 and cx <= 0.22:
        return True  # Top-left party / buff icons
    return False


def box_iou(a: dict, b: dict) -> float:
    ax1, ay1, ax2, ay2 = (
        a["cx"] - 0.5 * a["w"],
        a["cy"] - 0.5 * a["h"],
        a["cx"] + 0.5 * a["w"],
        a["cy"] + 0.5 * a["h"],
    )
    bx1, by1, bx2, by2 = (
        b["cx"] - 0.5 * b["w"],
        b["cy"] - 0.5 * b["h"],
        b["cx"] + 0.5 * b["w"],
        b["cy"] + 0.5 * b["h"],
    )
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    return inter / max(1e-6, a["w"] * a["h"] + b["w"] * b["h"] - inter)


def nms_per_class(
    boxes: list[dict],
    iou_thresh: float = 0.45,
    max_per_cls: dict[int, int] | None = DEFAULT_MAX_PER_CLS,
) -> list[dict]:
    """Per-class greedy NMS; pass `max_per_cls=None` to deduplicate without applying per-class caps."""
    out: list[dict] = []
    for cid in range(5):
        cand = sorted([b for b in boxes if b["class_id"] == cid], key=lambda x: -x.get("score", 0.5))
        cap = max_per_cls[cid] if max_per_cls is not None else None
        kept: list[dict] = []
        for b in cand:
            if all(box_iou(b, k) < iou_thresh for k in kept):
                kept.append(b)
                if cap is not None and len(kept) >= cap:
                    break
        out.extend(kept)
    return out


def corroborate_enemy_candidates(
    gdino_enemies: list[dict],
    mob_mot: list[dict],
    hp_bar_enemies: list[dict],
    iou_thresh: float = 0.15,
) -> list[dict]:
    """Mutually corroborate overlapping GroundingDINO enemies and `comp_diff` motion blobs.

    Tags `gdino_enemies` in-place with `_motion_corroborated = True` whenever they overlap a
    `comp_diff` motion blob (`IoU >= 0.15`), and returns tagged `comp_diff` boxes with
    `_hp_anchored` and `_gdino_corroborated`. Symmetric tagging guarantees score monotonicity:
    a higher-scoring GroundingDINO box that suppresses a `0.44` motion blob is never dropped
    where a weaker GroundingDINO box would have been kept via the corroborated motion blob.
    """
    for gb in gdino_enemies:
        if any(box_iou(gb, mb) >= iou_thresh for mb in mob_mot):
            gb["_motion_corroborated"] = True

    tagged_mot: list[dict] = []
    for mb in mob_mot:
        tagged_mot.append({
            **mb,
            "_source": "comp_diff",
            "_hp_anchored": any(box_iou(mb, hb) >= iou_thresh for hb in hp_bar_enemies),
            "_gdino_corroborated": any(box_iou(mb, gb) >= iou_thresh for gb in gdino_enemies),
        })
    return tagged_mot


def _best_iou_match(
    box: dict,
    candidates: list[dict],
    iou_thresh: float = 0.35,
    min_score: float = 0.0,
) -> dict | None:
    best = None
    best_iou = iou_thresh
    cid = box["class_id"]
    for c in candidates:
        if c["class_id"] != cid or c.get("score", 0.0) < min_score:
            continue
        iou = box_iou(box, c)
        if iou >= best_iou:
            best_iou = iou
            best = c
    return best


def temporal_persist_clip_boxes(clip_boxes: list[list[dict]]) -> tuple[list[list[dict]], int]:
    """Prune single-frame flicker and uncorroborated `comp_diff` enemy blobs across a clip.

    1. Raw `comp_diff` enemy blobs (`score=0.44`, `_source == "comp_diff"`) are kept ONLY if
       corroborated by an overlapping HP bar (`_hp_anchored`) OR a GroundingDINO box (`_gdino_corroborated`,
       IoU >= 0.15) OR temporally matched (`IoU >= 0.25`) in `t-1` or `t+1`.
    2. Low/medium confidence `enemy` (`score < 0.48`) and `projectile` (`score < 0.48`) boxes
       without an HP-bar anchor or mutual GDINO/motion corroboration must have an IoU match
       (`>= 0.22`) in `t-1` or `t+1` to survive.
    """
    n = len(clip_boxes)
    if n == 0:
        return clip_boxes, 0

    dropped = 0
    # Pass 1: filter raw comp_diff enemy blobs against corroboration or neighbor match (>= 0.25).
    stage1: list[list[dict]] = []
    for t in range(n):
        prev_f = clip_boxes[t - 1] if t > 0 else []
        next_f = clip_boxes[t + 1] if t + 1 < n else []
        kept_t: list[dict] = []
        for b in clip_boxes[t]:
            if b.get("_source") == "comp_diff" and b["class_id"] == 1:
                corroborated = bool(b.get("_hp_anchored", False)) or bool(b.get("_gdino_corroborated", False))
                matched = (
                    (bool(prev_f) and _best_iou_match(b, prev_f, iou_thresh=0.25) is not None)
                    or (bool(next_f) and _best_iou_match(b, next_f, iou_thresh=0.25) is not None)
                )
                if not (corroborated or matched):
                    dropped += 1
                    continue
            kept_t.append(dict(b))
        stage1.append(kept_t)

    if n < 2:
        return stage1, dropped

    # Pass 2: require temporal match (>= 0.22) for uncorroborated low/mid-confidence enemy & projectile boxes.
    out: list[list[dict]] = []
    for t in range(n):
        prev_f = stage1[t - 1] if t > 0 else []
        next_f = stage1[t + 1] if t + 1 < n else []
        kept_t = []
        for b in stage1[t]:
            cid = b["class_id"]
            corroborated_enemy = cid == 1 and (
                bool(b.get("_hp_anchored", False))
                or (b.get("_source") == "comp_diff" and bool(b.get("_gdino_corroborated", False)))
                or bool(b.get("_motion_corroborated", False))
            )
            if cid in (1, 3) and b.get("score", 1.0) < 0.48 and not corroborated_enemy:
                matched = (
                    (bool(prev_f) and _best_iou_match(b, prev_f, iou_thresh=0.22) is not None)
                    or (bool(next_f) and _best_iou_match(b, next_f, iou_thresh=0.22) is not None)
                )
                if not matched:
                    dropped += 1
                    continue
            kept_t.append(b)
        out.append(kept_t)
    return out, dropped


def temporal_smooth_clip_boxes(clip_boxes: list[list[dict]]) -> tuple[list[list[dict]], int]:
    """3-frame temporal box persistence & coordinate smoothing within a clip for classes {1, 2, 3}.

    - Smooths IoU-matched (`>= 0.35`) box coordinates across `(t-1, t, t+1)` with weights
      `(0.20, 0.60, 0.20)` (renormalized when only one neighbor matches).
    - Bridges single-frame dropouts at `t` when `t-1` and `t+1` share an IoU-matched (`>= 0.35`)
      class `1` or `2` box with `score >= 0.50` that is missing at `t` (`0.5*(prev+next)`,
      score `0.85 * min(prev, next)`).
    """
    n = len(clip_boxes)
    if n < 2:
        return clip_boxes, 0

    out: list[list[dict]] = []
    bridged_count = 0
    for t in range(n):
        prev_f = clip_boxes[t - 1] if t > 0 else []
        cur_f = clip_boxes[t]
        next_f = clip_boxes[t + 1] if t + 1 < n else []

        smoothed_t: list[dict] = []
        for b in cur_f:
            if b["class_id"] not in (1, 2, 3):
                smoothed_t.append(dict(b))
                continue
            pm = _best_iou_match(b, prev_f, iou_thresh=0.35) if prev_f else None
            nm = _best_iou_match(b, next_f, iou_thresh=0.35) if next_f else None
            if pm is None and nm is None:
                smoothed_t.append(dict(b))
                continue
            wp = 0.20 if pm is not None else 0.0
            wc = 0.60
            wn = 0.20 if nm is not None else 0.0
            wt = wp + wc + wn
            nb = dict(b)
            for k in ("cx", "cy", "w", "h"):
                val = wc * b[k]
                if pm is not None:
                    val += wp * pm[k]
                if nm is not None:
                    val += wn * nm[k]
                nb[k] = val / wt
            smoothed_t.append(nb)

        # Bridge single-frame dropouts for enemy (1) and aoe_hazard (2) when score >= 0.50 on t-1 and t+1.
        if 0 < t < n - 1:
            used_next: set[int] = set()
            for pb in prev_f:
                cid = pb["class_id"]
                if cid not in (1, 2) or pb.get("score", 0.0) < 0.50:
                    continue
                best_j = -1
                best_iou = 0.35
                for j, nb_cand in enumerate(next_f):
                    if j in used_next or nb_cand["class_id"] != cid or nb_cand.get("score", 0.0) < 0.50:
                        continue
                    iou = box_iou(pb, nb_cand)
                    if iou >= best_iou:
                        best_iou = iou
                        best_j = j
                if best_j < 0:
                    continue
                nb_match = next_f[best_j]
                bridged = {
                    "class_id": cid,
                    "cx": 0.5 * (pb["cx"] + nb_match["cx"]),
                    "cy": 0.5 * (pb["cy"] + nb_match["cy"]),
                    "w": 0.5 * (pb["w"] + nb_match["w"]),
                    "h": 0.5 * (pb["h"] + nb_match["h"]),
                    "score": 0.85 * min(pb.get("score", 0.5), nb_match.get("score", 0.5)),
                    "_bridged": True,
                }
                if in_hud_mask(bridged["cx"], bridged["cy"]):
                    continue
                already_present = any(
                    cb["class_id"] == cid
                    and (
                        box_iou(cb, bridged) >= 0.35
                        or box_iou(cb, pb) >= 0.35
                        or box_iou(cb, nb_match) >= 0.35
                    )
                    for cb in smoothed_t
                )
                if not already_present:
                    used_next.add(best_j)
                    smoothed_t.append(bridged)

        kept_t = nms_per_class(smoothed_t)
        for b in kept_t:
            if b.pop("_bridged", False):
                bridged_count += 1
        out.append(kept_t)
    return out, bridged_count


def sanitize_frame_boxes(boxes: list[dict]) -> list[dict]:
    sanitized = []
    for b in boxes:
        x1 = max(0.0, min(1.0, float(b["cx"]) - 0.5 * float(b["w"])))
        y1 = max(0.0, min(1.0, float(b["cy"]) - 0.5 * float(b["h"])))
        x2 = max(0.0, min(1.0, float(b["cx"]) + 0.5 * float(b["w"])))
        y2 = max(0.0, min(1.0, float(b["cy"]) + 0.5 * float(b["h"])))
        bw, bh = x2 - x1, y2 - y1
        if bw >= 0.015 and bh >= 0.015:
            bw_r = round(bw, 5)
            bh_r = round(bh, 5)
            cx_r = round(max(0.5 * bw_r, min(1.0 - 0.5 * bw_r, 0.5 * (x1 + x2))), 5)
            cy_r = round(max(0.5 * bh_r, min(1.0 - 0.5 * bh_r, 0.5 * (y1 + y2))), 5)
            sanitized.append({
                "class_id": int(b["class_id"]),
                "cx": cx_r,
                "cy": cy_r,
                "w": bw_r,
                "h": bh_r,
            })
    return sanitized


def postprocess_clip_boxes(
    frame_cands: list[list[dict]],
    *,
    temporal_persist: bool = False,
    temporal_smooth: bool = True,
) -> tuple[list[list[dict]], int, int]:
    """Run temporal persistence -> NMS & per-class cap -> smoothing -> sanitization.

    Running `temporal_persist_clip_boxes` directly on `frame_cands` before `nms_per_class`
    keeps every overlapping detector candidate's exact geometry available for cross-frame
    matching (preventing score-increase geometry shifts from breaking neighbor matches) and
    prevents single-frame uncorroborated `0.44` motion blobs from crowding out tracked boxes
    before the per-class cap is applied.
    """
    persist_dropped = 0
    if temporal_persist:
        persisted, persist_dropped = temporal_persist_clip_boxes(frame_cands)
        raw_clip_boxes = [nms_per_class(fb) for fb in persisted]
    else:
        raw_clip_boxes = [nms_per_class(cands) for cands in frame_cands]

    bridged_boxes = 0
    if temporal_smooth and len(raw_clip_boxes) >= 2:
        raw_clip_boxes, bridged_boxes = temporal_smooth_clip_boxes(raw_clip_boxes)

    clip_boxes = [sanitize_frame_boxes(fb) for fb in raw_clip_boxes]
    return clip_boxes, persist_dropped, bridged_boxes
