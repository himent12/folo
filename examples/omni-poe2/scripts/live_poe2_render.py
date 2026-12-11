#!/usr/bin/env python3
"""PIL-based 1280x720 FOLO-styled Dark Tactical HUD renderer for PoE2 Live Co-Pilot."""

from __future__ import annotations

import contextlib
import math
import sys
import textwrap
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

_SCRIPT_DIR = str(Path(__file__).resolve().parent)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

from live_poe2_capture import HUD_H, HUD_W, clamp_unit, finite_float
from live_poe2_overlay import draw_live_keybind_strip, draw_tactical_radar_pip, draw_virtual_cursor

# ---- 1280x720 Layout (aligned with FOLO design/tokens.json dark surface scale) ----
HEADER_H = 46
VIEW_X, VIEW_Y, VIEW_W, VIEW_H = 12, 56, 768, 432
CONS_X, CONS_Y, CONS_W, CONS_H = 12, 498, 768, 210
SIDE_X, SIDE_Y, SIDE_W, SIDE_H = 792, 56, 476, 652

# Surface & typography tokens from design/tokens.json (dark mode)
BG = (8, 9, 11)             # bg.app #08090B
PANEL = (14, 16, 19)        # bg.panel #0E1013
RAISED = (20, 23, 27)       # bg.raised #14171B
INSET = (5, 6, 7)           # bg.inset #050607
LINE_SUBTLE = (26, 29, 36)  # ~line.subtle
LINE = (36, 41, 50)         # ~line.default
LINE_STRONG = (54, 61, 74)  # ~line.strong

FG = (237, 239, 242)        # text.primary #EDEFF2
MUTED = (161, 167, 176)     # text.secondary #A1A7B0
DIM = (118, 125, 136)       # text.tertiary #80868F

EMERALD = (52, 211, 153)    # success.solid #34D399
EMERALD_TXT = (110, 231, 183)
AMBER = (255, 181, 71)      # warning.solid #FFB547
CRIMSON = (244, 67, 84)     # danger/enemy
CYAN = (56, 189, 248)       # projectile / rollout
BLUE = (96, 165, 250)       # mana / directional move
VIOLET = (192, 132, 252)    # skill burst / memory
GOLD = (250, 204, 85)       # hero reticle

CLS_COL = {0: GOLD, 1: CRIMSON, 2: AMBER, 3: CYAN, 4: EMERALD}
CLS_TAG = {0: "HERO", 1: "ENEMY", 2: "AOE", 3: "PROJ", 4: "LOOT"}
CLS_LEGEND = [(CRIMSON, "Enemy"), (AMBER, "AoE"), (CYAN, "Proj"), (EMERALD, "Loot")]
CLS_MIN_CONF = {0: 0.25, 1: 0.24, 2: 0.28, 3: 0.24, 4: 0.40}
CLS_PRIORITY = {1: 4, 2: 3, 3: 3, 4: 1, 0: 0}


def _repo_fonts_dir() -> Path | None:
    """Locate FOLO's bundled Geist / GeistMono TTF fonts in `<repo>/design/fonts`."""
    parents = Path(__file__).resolve().parents
    if len(parents) <= 3:
        return None
    cand = parents[3] / "design" / "fonts"
    return cand if cand.is_dir() else None


def load_font(bold: bool, mono: bool, size: int, medium: bool = False):
    """Load Geist / GeistMono from `design/fonts/` first, then OS crisp sans/mono fonts."""
    if mono:
        geist = ["GeistMono-SemiBold.ttf"] if bold else (["GeistMono-Medium.ttf"] if medium else ["GeistMono-Regular.ttf"])
        sys_names = ["consolab.ttf", "DejaVuSansMono-Bold.ttf", "LiberationMono-Bold.ttf"] if bold else [
            "consola.ttf", "DejaVuSansMono.ttf", "LiberationMono-Regular.ttf",
        ]
    else:
        geist = ["Geist-SemiBold.ttf"] if bold else (["Geist-Medium.ttf"] if medium else ["Geist-Regular.ttf"])
        sys_names = ["segoeuib.ttf", "DejaVuSans-Bold.ttf", "LiberationSans-Bold.ttf", "arialbd.ttf"] if bold else [
            "segoeui.ttf", "DejaVuSans.ttf", "LiberationSans-Regular.ttf", "arial.ttf",
        ]
    dirs: list[Path] = []
    rf = _repo_fonts_dir()
    if rf is not None:
        dirs.append(rf)
    dirs.extend([
        Path(r"C:\Windows\Fonts"),
        Path("/usr/share/fonts/truetype/dejavu"),
        Path("/usr/share/fonts/truetype/liberation"),
        Path("/System/Library/Fonts/Supplemental"),
    ])
    for d in dirs:
        if not d.is_dir():
            continue
        for n in (geist + sys_names):
            fp = d / n
            if fp.is_file():
                with contextlib.suppress(Exception):
                    return ImageFont.truetype(str(fp), size)
    try:
        return ImageFont.load_default(size=size)
    except (TypeError, ImportError, OSError):
        return ImageFont.load_default()


F_BRAND = load_font(True, False, 14)
F_HEAD = load_font(True, False, 11)
F_SUB = load_font(False, False, 12, medium=True)
F_BODY = load_font(False, False, 11)
F_BOLD = load_font(True, False, 12)
F_BANNER = load_font(True, False, 13)
F_BANNER_SUB = load_font(False, False, 12, medium=True)
F_MONOB = load_font(True, True, 11)
F_MONO = load_font(False, True, 11)
F_TINY = load_font(False, True, 10)
F_MICRO = load_font(True, False, 10)


def _is_bitmap_font(font) -> bool:
    """Return True when `font` is Pillow's legacy Latin-1 bitmap fallback (lacks Unicode glyphs)."""
    return type(font) is ImageFont.ImageFont


def _render_safe_text(txt: str, font) -> str:
    """Keep text strictly encodable for the target font while preserving intentional layout spacing."""
    s = (
        str(txt)
        .replace("\u2014", " - ")
        .replace("\u2013", " - ")
        .replace("\u2022", "\u00b7")
        .replace("\u00a0", " ")
    )
    if _is_bitmap_font(font):
        s = s.replace("\u2026", "...").replace("\u00b7", "|")
        return s.encode("ascii", "replace").decode("ascii")
    return s


def sanitize_hud_text(txt: str) -> str:
    """Normalize punctuation so no fallback font ever renders missing-glyph tofu boxes."""
    out = (
        str(txt)
        .replace("\u2014", " - ")
        .replace("\u2013", " - ")
        .replace("\u2022", "\u00b7")
        .replace("\u00a0", " ")
    )
    return " ".join(out.split())


def truncate_ellipsis(txt: str, max_chars: int) -> str:
    """Truncate text cleanly with an ellipsis instead of chopping mid-word/extension."""
    s = sanitize_hud_text(txt)
    if max_chars <= 0:
        return ""
    if len(s) <= max_chars:
        return s
    if max_chars == 1:
        return s[:1]
    return s[: max_chars - 1].rstrip(" .:-_/") + "\u2026"


def split_callout_banner(banner: str) -> tuple[str, str]:
    """Split `"ACTION — REASON"` or `"ACTION: REASON"` into `(lead, detail)` for visual hierarchy."""
    clean = sanitize_hud_text(banner)
    for sep in (" - ", " | ", ": "):
        if sep in clean:
            a, b = clean.split(sep, 1)
            return a.strip(), b.strip().rstrip("!")
    return clean.rstrip("!"), ""


def _draw_text(d: ImageDraw.ImageDraw, pos: tuple[int, int], txt: str, *, fill, font) -> None:
    d.text(pos, _render_safe_text(txt, font), fill=fill, font=font)


def text_w(draw: ImageDraw.ImageDraw, txt: str, font) -> int:
    bb = draw.textbbox((0, 0), _render_safe_text(txt, font), font=font)
    return int(bb[2] - bb[0])


def text_h(draw: ImageDraw.ImageDraw, txt: str, font) -> int:
    bb = draw.textbbox((0, 0), _render_safe_text(txt, font), font=font)
    return int(bb[3] - bb[1])


def _parse_class_id(b: dict[str, Any]) -> int | None:
    raw = b.get("class_id")
    if isinstance(raw, bool) or raw is None:
        return None
    if isinstance(raw, int):
        return raw
    if isinstance(raw, float):
        return int(raw) if math.isfinite(raw) and raw.is_integer() else None
    if isinstance(raw, str):
        try:
            return int(raw.strip())
        except ValueError:
            return None
    return None


def _parse_resolution(raw: Any) -> tuple[int, int] | None:
    """Validate a `[w, h]` resolution pair with finite positive integer dimensions."""
    if not isinstance(raw, (list, tuple)) or len(raw) < 2:
        return None
    vals: list[int] = []
    for item in (raw[0], raw[1]):
        if isinstance(item, bool) or item is None:
            return None
        if isinstance(item, int):
            v = item
        elif isinstance(item, float):
            if not (math.isfinite(item) and item.is_integer()):
                return None
            v = int(item)
        else:
            try:
                v = int(item)
            except (TypeError, ValueError, OverflowError):
                return None
        if v <= 0:
            return None
        vals.append(v)
    return vals[0], vals[1]


def _valid_norm_box(b: Any) -> bool:
    """Return True iff `b` is a dict with finite `cx, cy, w, h`, positive area (`w > 0, h > 0`), and valid `class_id`."""
    if not isinstance(b, dict) or _parse_class_id(b) is None:
        return False
    try:
        cx, cy, w, h = float(b["cx"]), float(b["cy"]), float(b["w"]), float(b["h"])
    except (KeyError, TypeError, ValueError):
        return False
    return (
        math.isfinite(cx)
        and math.isfinite(cy)
        and math.isfinite(w)
        and math.isfinite(h)
        and w > 0.0
        and h > 0.0
    )


def _box_xyxy(b: dict[str, Any], w: int, h: int) -> tuple[int, int, int, int]:
    cx = max(-2.0, min(3.0, finite_float(b.get("cx"), 0.5)))
    cy = max(-2.0, min(3.0, finite_float(b.get("cy"), 0.5)))
    bw = max(0.0, min(4.0, finite_float(b.get("w"), 0.0)))
    bh = max(0.0, min(4.0, finite_float(b.get("h"), 0.0)))
    x1, x2 = int((cx - 0.5 * bw) * w), int((cx + 0.5 * bw) * w)
    y1, y2 = int((cy - 0.5 * bh) * h), int((cy + 0.5 * bh) * h)
    return (min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2))


def _box_iou_norm(a: dict[str, Any], b: dict[str, Any]) -> float:
    acx, acy = finite_float(a.get("cx")), finite_float(a.get("cy"))
    aw, ah = max(0.0, finite_float(a.get("w"))), max(0.0, finite_float(a.get("h")))
    bcx, bcy = finite_float(b.get("cx")), finite_float(b.get("cy"))
    bw, bh = max(0.0, finite_float(b.get("w"))), max(0.0, finite_float(b.get("h")))
    if aw <= 0.0 or ah <= 0.0 or bw <= 0.0 or bh <= 0.0:
        return 0.0
    ax1, ay1, ax2, ay2 = acx - 0.5 * aw, acy - 0.5 * ah, acx + 0.5 * aw, acy + 0.5 * ah
    bx1, by1, bx2, by2 = bcx - 0.5 * bw, bcy - 0.5 * bh, bcx + 0.5 * bw, bcy + 0.5 * bh
    iw, ih = max(0.0, min(ax2, bx2) - max(ax1, bx1)), max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = iw * ih
    union = max(1e-9, aw * ah + bw * bh - inter)
    return inter / union


def _is_poe2_static_ui_fp(b: dict[str, Any]) -> bool:
    """Filter static PoE2 HUD chrome false positives (party portrait, bottom orb/flask chrome, minimap)."""
    cid = _parse_class_id(b)
    if cid is None or cid == 0:
        return False
    cx, cy = finite_float(b.get("cx")), finite_float(b.get("cy"))
    w, h = max(0.0, finite_float(b.get("w"))), max(0.0, finite_float(b.get("h")))
    sc = clamp_unit(b.get("score"), 0.0)
    x1, y1, x2, y2 = cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h
    # Top-left co-op party portrait frame (green HP bar + orange portrait border)
    if x2 <= 0.145 and y1 >= 0.08 and y2 <= 0.34:
        return True
    # Bottom Life/Mana orb bezels (left/right corners) and low-conf bottom flask/skill strip FPs
    if cy >= 0.87 and y1 >= 0.80:
        in_orb_corners = x2 <= 0.16 or x1 >= 0.84
        if in_orb_corners or (cid == 4) or sc < 0.72:
            return True
    # Top-right minimap / quest text false loot & AoE triggers
    if cid in (2, 4) and x1 >= 0.80 and y2 <= 0.32 and sc < 0.75:
        return True
    return False


def filter_display_boxes(
    boxes: list[dict[str, Any]] | None,
    *,
    max_boxes: int = 8,
    max_loot: int = 2,
    include_hero: bool = False,
    min_score: float = 0.0,
) -> list[dict[str, Any]]:
    """De-clutter raw detections for HUD display (geometry validation, UI suppression, per-class IoU dedup, cap)."""
    if not isinstance(boxes, (list, tuple)) or not boxes or max_boxes <= 0:
        return []
    floor_extra = max(0.0, finite_float(min_score, 0.0))
    cands: list[tuple[int, dict[str, Any]]] = []
    for raw in boxes:
        if not _valid_norm_box(raw):
            continue
        cid = _parse_class_id(raw)
        assert cid is not None
        if cid == 0 and not include_hero:
            continue
        sc = clamp_unit(raw.get("score"), 0.0)
        if sc < max(CLS_MIN_CONF.get(cid, 0.25), floor_extra):
            continue
        if _is_poe2_static_ui_fp(raw):
            continue
        cands.append((cid, raw))
    cands.sort(
        key=lambda item: (CLS_PRIORITY.get(item[0], 0), finite_float(item[1].get("score"))),
        reverse=True,
    )
    kept: list[tuple[int, dict[str, Any]]] = []
    loot_seen = 0
    for cid, cand in cands:
        if cid == 4 and loot_seen >= max_loot:
            continue
        # Deduplicate strictly within the same class so overlapping Enemy + AoE + Projectile stay visible.
        if any(prev_cid == cid and _box_iou_norm(cand, prev) >= 0.62 for prev_cid, prev in kept):
            continue
        kept.append((cid, cand))
        if cid == 4:
            loot_seen += 1
        if len(kept) >= max_boxes:
            break
    return [b for _cid, b in kept]


def _pill(d: ImageDraw.ImageDraw, x: int, y: int, txt: str, fill, outline, fg, font=F_TINY, h: int = 22) -> int:
    tw = text_w(d, txt, font)
    th = text_h(d, txt, font)
    w = tw + 14
    d.rounded_rectangle([x, y, x + w, y + h], radius=5, fill=fill, outline=outline, width=1)
    _draw_text(d, (x + 7, y + max(1, (h - th) // 2 - 1)), txt, fill=fg, font=font)
    return w


def place_pill(x1: int, y1: int, tw: int, placed: list[tuple[int, int, int, int]]) -> tuple[int, int]:
    ph, min_y = 17, 46
    px1 = max(6, min(VIEW_W - tw - 6, x1))
    base_y = max(min_y, min(VIEW_H - ph - 6, y1 - ph - 3))
    hit = lambda r: any(not (r[2] <= p[0] or r[0] >= p[2] or r[3] <= p[1] or r[1] >= p[3]) for p in placed)
    if not hit((px1, base_y, px1 + tw, base_y + ph)):
        placed.append((px1, base_y, px1 + tw, base_y + ph))
        return px1, base_y
    for k in range(1, 14):
        for cy in (base_y + k * 20, base_y - k * 20):
            if min_y <= cy <= VIEW_H - ph - 6 and not hit((px1, cy, px1 + tw, cy + ph)):
                placed.append((px1, cy, px1 + tw, cy + ph))
                return px1, cy
    placed.append((px1, base_y, px1 + tw, base_y + ph))
    return px1, base_y


def draw_corner_box(d: ImageDraw.ImageDraw, x1: int, y1: int, x2: int, y2: int, col, width: int = 2) -> None:
    x1, x2 = min(x1, x2), max(x1, x2)
    y1, y2 = min(y1, y2), max(y1, y2)
    cl = max(6, min(14, (x2 - x1) // 3, (y2 - y1) // 3))
    for seg in (
        [(x1, y1), (x1 + cl, y1)], [(x1, y1), (x1, y1 + cl)],
        [(x2, y1), (x2 - cl, y1)], [(x2, y1), (x2, y1 + cl)],
        [(x1, y2), (x1 + cl, y2)], [(x1, y2), (x1, y2 - cl)],
        [(x2, y2), (x2 - cl, y2)], [(x2, y2), (x2, y2 - cl)],
    ):
        d.line(seg, fill=col, width=width)


def draw_dashed_rect(d: ImageDraw.ImageDraw, x1: int, y1: int, x2: int, y2: int, col) -> None:
    x1, x2 = min(x1, x2), max(x1, x2)
    y1, y2 = min(y1, y2), max(y1, y2)
    for x in range(x1, x2, 10):
        d.line([(x, y1), (min(x + 5, x2), y1)], fill=col, width=1)
        d.line([(x, y2), (min(x + 5, x2), y2)], fill=col, width=1)
    for y in range(y1, y2, 10):
        d.line([(x1, y), (x1, min(y + 5, y2))], fill=col, width=1)
        d.line([(x2, y), (x2, min(y + 5, y2))], fill=col, width=1)


def compute_bar_display_scores(
    anim: list[float],
    exact: list[float],
    chosen_bi: int,
    valid_mask: list[bool] | None = None,
) -> list[float]:
    """Compute monotonic animation bar heights over valid branches (invalid branches never dominate)."""
    clean = [finite_float(v) for v in exact]
    if not clean:
        return []
    mask = [True] * len(clean) if valid_mask is None or len(valid_mask) != len(clean) else list(valid_mask)
    bars = list(clean) if len(anim) != len(clean) else [finite_float(a, e) for a, e in zip(anim, clean)]
    if 0 <= chosen_bi < len(bars) and mask[chosen_bi]:
        lowers = [bars[i] for i in range(len(bars)) if i != chosen_bi and mask[i] and clean[i] <= clean[chosen_bi]]
        if lowers and bars[chosen_bi] < max(lowers):
            bars[chosen_bi] = max(max(lowers), clean[chosen_bi])
    return bars


def is_hard_scene_cut(frame_a: Image.Image | None, frame_b: Image.Image | None, thresh: float = 42.0) -> bool:
    """Fast 32x18 MAD check detecting abrupt scene cuts between live capture and the last inference frame."""
    if frame_a is None or frame_b is None or frame_a is frame_b:
        return False
    a = np.asarray(frame_a.resize((32, 18), Image.Resampling.BILINEAR), dtype=np.float32)
    b = np.asarray(frame_b.resize((32, 18), Image.Resampling.BILINEAR), dtype=np.float32)
    return float(np.mean(np.abs(a - b))) > thresh


def _card(d: ImageDraw.ImageDraw, x: int, y: int, w: int, h: int, title: str = "") -> None:
    d.rounded_rectangle([x, y, x + w, y + h], radius=8, fill=PANEL, outline=LINE, width=1)
    if title:
        _draw_text(d, (x + 14, y + 10), title, fill=MUTED, font=F_HEAD)


class HudRenderer:
    """PIL-based 1280x720 FOLO Dark Tactical Co-Pilot HUD shared by GUI and headless MP4."""

    def __init__(self, ready_meta: dict[str, Any]) -> None:
        self.meta, self.frame_seq = dict(ready_meta or {}), 0
        self.reset_history()

    def _meta_val(self, tel: dict[str, Any] | None, key: str, default: Any) -> Any:
        """Read `key` from `tel` first (if present & not None), falling back to `self.meta` then `default`."""
        if tel is not None and tel.get(key) is not None:
            return tel[key]
        if self.meta.get(key) is not None:
            return self.meta[key]
        return default

    def reset_history(self) -> None:
        self.hist_hp: deque[float] = deque(maxlen=48)
        self.hist_risk: deque[float] = deque(maxlen=48)
        self.hist_val: deque[float] = deque(maxlen=48)
        self.prev_ti = -1
        self.anim_scores: list[float] = []
        self.prev_valid: list[bool] = []
        self.anim_hp, self.anim_mana, self.anim_risk = 0.85, 0.80, 0.0

    def render(
        self,
        frame_pil: Image.Image | None,
        tel: dict[str, Any] | None,
        imag_pil: Image.Image | None,
        *,
        infer_frame_pil: Image.Image | None = None,
        sync_viewport: bool = False,
        live_hz: float = 0.0,
        show_boxes: bool = True,
        show_imag: bool = True,
        paused: bool = False,
        recording: bool = False,
        fast_actor_ui: bool = False,
        mode_ui: str = "",
        control_status: str = "READ-ONLY",
        show_cursor: bool = True,
        build_note: str = "",
        item_note: str = "",
        horizon_ui: int = 2,
        status_note: str = "",
        error_msg: str | None = None,
    ) -> Image.Image:
        self.frame_seq += 1
        canvas = Image.new("RGB", (HUD_W, HUD_H), BG)
        d = ImageDraw.Draw(canvas)
        hp = clamp_unit((tel or {}).get("hp_pct", 0.85), 0.85)
        mana = clamp_unit((tel or {}).get("mana_pct", 0.80), 0.80)
        risk = max(0.0, finite_float((tel or {}).get("cur_threat_risk")))
        raw_branches = (tel or {}).get("action_branches") or []
        branches = [b for b in raw_branches if isinstance(b, dict)]
        valid_mask = [bool(b.get("valid", True)) for b in branches]
        exact_sc = [finite_float(b.get("rl_score")) for b in branches]
        tick_idx = int(finite_float((tel or {}).get("tick_idx"), -1.0))
        if tel is not None and tick_idx != self.prev_ti:
            self.prev_ti = tick_idx
            self.hist_hp.append(hp)
            self.hist_risk.append(risk)
            self.hist_val.append(finite_float(tel.get("chosen_value")))
        lerp = 0.45
        self.anim_hp = self.anim_hp * (1 - lerp) + hp * lerp
        self.anim_mana = self.anim_mana * (1 - lerp) + mana * lerp
        self.anim_risk = self.anim_risk * (1 - lerp) + risk * lerp
        if len(self.anim_scores) != len(exact_sc) or len(self.prev_valid) != len(valid_mask):
            self.anim_scores = list(exact_sc)
        else:
            self.anim_scores = [
                (e if not pv else a * (1 - lerp) + e * lerp) if v else 0.0
                for a, e, v, pv in zip(self.anim_scores, exact_sc, valid_mask, self.prev_valid)
            ]
        self.prev_valid = list(valid_mask)

        vp_frame = infer_frame_pil if (sync_viewport and infer_frame_pil is not None) else (
            frame_pil if frame_pil is not None else infer_frame_pil
        )
        scene_cut = (not sync_viewport) and is_hard_scene_cut(frame_pil, infer_frame_pil)
        cur_disp = filter_display_boxes((tel or {}).get("cur_boxes"), max_boxes=8, max_loot=2, include_hero=False)
        fut_disp = filter_display_boxes(
            (tel or {}).get("fut_boxes"), max_boxes=4, max_loot=0, include_hero=False, min_score=0.34,
        )
        self._draw_header(d, tel, live_hz, paused, recording, fast_actor_ui, mode_ui, control_status, horizon_ui, sync_viewport)
        self._draw_viewport(canvas, d, vp_frame, tel, cur_disp, fut_disp, hp, risk, show_boxes and not scene_cut, show_cursor and not scene_cut, control_status, scene_cut, status_note, error_msg)
        self._draw_console(canvas, d, tel, branches, cur_disp, hp, risk, exact_sc, valid_mask, status_note, build_note, item_note, control_status)
        self._draw_sidebar(canvas, d, tel, branches, imag_pil, cur_disp, fut_disp, hp, mana, risk, exact_sc, valid_mask, show_imag, horizon_ui)
        return canvas

    def _draw_header(self, d, tel, live_hz, paused, recording, fast_actor_ui, mode_ui, control_status, horizon_ui, sync_viewport) -> None:
        d.rectangle([0, 0, HUD_W, HEADER_H], fill=PANEL)
        d.line([(0, HEADER_H), (HUD_W, HEADER_H)], fill=LINE, width=1)
        pulse = EMERALD if (self.frame_seq // 12) % 2 == 0 else (34, 150, 108)
        d.ellipse([16, 19, 24, 27], fill=pulse)
        _draw_text(d, (32, 15), "FOLO-OMNI", fill=FG, font=F_BRAND)
        x = 32 + text_w(d, "FOLO-OMNI", F_BRAND) + 8
        _draw_text(d, (x, 16), "PoE2 Co-Pilot", fill=MUTED, font=F_SUB)
        x += text_w(d, "PoE2 Co-Pilot", F_SUB) + 12
        st_lbl = str(control_status or "READ-ONLY").upper()
        is_armed = "ARMED" in st_lbl and "DISARMED" not in st_lbl
        is_warn = any(k in st_lbl for k in ("OVERRIDE", "KILLED", "UNFOCUSED", "RETRY"))
        st_bg = (52, 18, 22) if is_armed else ((46, 30, 12) if is_warn else (14, 34, 26))
        st_bd = CRIMSON if is_armed else (AMBER if is_warn else (34, 96, 70))
        st_fg = (254, 202, 202) if is_armed else (AMBER if is_warn else EMERALD_TXT)
        x += _pill(d, x, 12, st_lbl, st_bg, st_bd, st_fg, font=F_MICRO, h=22) + 12

        res_pair = _parse_resolution((tel or {}).get("resolution")) or _parse_resolution(self.meta.get("resolution"))
        res_s = f"{res_pair[0]}x{res_pair[1]}" if res_pair is not None else ""
        mem_ch = int(finite_float(self._meta_val(tel, "memory_channels", 0)))
        spec_parts = [
            str(self._meta_val(tel, "model_arch", "folo-omni")),
            f"{finite_float(self._meta_val(tel, 'model_params', 0.0)) / 1e6:.1f}M",
            *(
                p
                for p in (res_s, str(self._meta_val(tel, "precision", "F32")), f"MEM {mem_ch}ch" if mem_ch else "")
                if p
            ),
        ]
        spec_txt = " \u00b7 ".join(spec_parts)

        det_ms = finite_float((tel or {}).get("detect_ms"))
        hz_val = max(0.0, finite_float(live_hz))
        spd = f"DET {det_ms:.1f}ms \u00b7 {hz_val:.1f} Hz"
        xr = HUD_W - 14 - (text_w(d, spd, F_MONO) + 14)
        _pill(d, xr, 12, spd, RAISED, LINE_STRONG, FG, font=F_MONO, h=22)

        eff_mode = str((tel or {}).get("mode") or mode_ui or ("fast_actor" if fast_actor_ui else "mpc")).lower()
        if eff_mode == "reflex":
            mode_lbl, m_bg, m_bd, m_fg = "REFLEX \u00b7 60Hz+", (14, 32, 46), CYAN, CYAN
        elif eff_mode == "hybrid":
            mode_lbl, m_bg, m_bd, m_fg = "HYBRID \u00b7 60Hz+", (30, 22, 50), VIOLET, VIOLET
        elif eff_mode == "fast_actor" or fast_actor_ui:
            mode_lbl, m_bg, m_bd, m_fg = "FAST-ACTOR", (42, 28, 12), AMBER, AMBER
        else:
            mode_lbl, m_bg, m_bd, m_fg = f"MPC \u00b7 h={horizon_ui}", (14, 34, 26), (44, 122, 92), EMERALD_TXT
        m_w = text_w(d, mode_lbl, F_MICRO) + 14
        xr -= m_w + 8
        _pill(d, xr, 12, mode_lbl, m_bg, m_bd, m_fg, font=F_MICRO, h=22)
        for on, lbl, bg_c, bd_c, fg_c in (
            (recording, "REC", (56, 16, 22), CRIMSON, (254, 202, 202)),
            (paused, "PAUSED", (48, 34, 12), AMBER, AMBER),
            (sync_viewport, "SYNC", (18, 30, 52), BLUE, (191, 219, 254)),
        ):
            if on:
                pw = text_w(d, lbl, F_MICRO) + 14
                xr -= pw + 6
                _pill(d, xr, 12, lbl, bg_c, bd_c, fg_c, font=F_MICRO, h=22)
        if x + text_w(d, spec_txt, F_TINY) + 14 < xr:
            _draw_text(d, (x, 17), spec_txt, fill=DIM, font=F_TINY)

    def _draw_viewport(self, canvas, d, frame_pil, tel, cur_disp, fut_disp, hp, risk, show_boxes, show_cursor, control_status, scene_cut, status_note, error_msg) -> None:
        if frame_pil is not None:
            vp = frame_pil.convert("RGBA").resize((VIEW_W, VIEW_H), Image.Resampling.BILINEAR)
        else:
            vp = Image.new("RGBA", (VIEW_W, VIEW_H), (12, 14, 19, 255))
            vd, msg = ImageDraw.Draw(vp), status_note or "Waiting for video / PoE2 window capture..."
            _draw_text(vd, ((VIEW_W - text_w(vd, msg, F_SUB)) // 2, VIEW_H // 2 - 8), msg, fill=MUTED, font=F_SUB)
        ov = Image.new("RGBA", (VIEW_W, VIEW_H), (0, 0, 0, 0))
        od = ImageDraw.Draw(ov)
        if tel is not None:
            rec_valid = bool(tel.get("recommendation_valid", True))
            # Subtle hero anchor reticle (highest-confidence nearby player box; stays centered during scene cuts)
            hx, hy = int(0.50 * VIEW_W), int(0.46 * VIEW_H)
            if not scene_cut:
                best_hero_sc = -1.0
                for b in (tel.get("cur_boxes") or []):
                    if _valid_norm_box(b) and _parse_class_id(b) == 0:
                        cx, cy = float(b["cx"]), float(b["cy"])
                        sc = clamp_unit(b.get("score"), 0.0)
                        if sc >= CLS_MIN_CONF[0] and math.hypot(cx - 0.50, cy - 0.46) < 0.16 and sc > best_hero_sc:
                            best_hero_sc = sc
                            hx, hy = int(cx * VIEW_W), int(cy * VIEW_H)
            if risk >= 0.95 or hp < 0.35:
                pulse_a = int(28 + 16 * math.sin(self.frame_seq * 0.42))
                ring_fill, ring_out, ring_w = (*CRIMSON, pulse_a), (*CRIMSON, 190), 2
            elif risk >= 0.45:
                ring_fill, ring_out, ring_w = (*AMBER, 16), (*AMBER, 145), 2
            else:
                ring_fill, ring_out, ring_w = (*EMERALD, 8), (*EMERALD, 75), 1
            od.ellipse([hx - 64, hy - 44, hx + 64, hy + 44], fill=ring_fill, outline=ring_out, width=ring_w)
            draw_corner_box(od, hx - 16, hy - 22, hx + 16, hy + 22, (*GOLD, 165), width=2)

            if show_boxes:
                for fb in fut_disp:
                    fcid = _parse_class_id(fb)
                    draw_dashed_rect(od, *_box_xyxy(fb, VIEW_W, VIEW_H), (*CLS_COL.get(fcid if fcid is not None else -1, FG), 125))
                placed: list[tuple[int, int, int, int]] = [(0, 0, VIEW_W, 44)]
                for cb in cur_disp:
                    cid = _parse_class_id(cb)
                    cid_i = cid if cid is not None else -1
                    col = CLS_COL.get(cid_i, FG)
                    x1, y1, x2, y2 = _box_xyxy(cb, VIEW_W, VIEW_H)
                    fill_a = 26 if cid_i == 2 else (14 if cid_i in (1, 3) else 8)
                    od.rectangle([x1, y1, x2, y2], fill=(*col, fill_a))
                    draw_corner_box(od, x1, y1, x2, y2, (*col, 225), width=2 if cid_i != 4 else 1)
                    lbl = f"{CLS_TAG.get(cid_i, 'OBJ')} {int(round(clamp_unit(cb.get('score')) * 100))}%"
                    tw = text_w(od, lbl, F_MICRO) + 14
                    px1, ly = place_pill(x1, y1, tw, placed)
                    od.rounded_rectangle([px1, ly, px1 + tw, ly + 17], radius=4, fill=(10, 12, 17, 215), outline=(*col, 130), width=1)
                    od.rectangle([px1 + 1, ly + 2, px1 + 4, ly + 15], fill=(*col, 240))
                    _draw_text(od, (px1 + 8, ly + 2), lbl, fill=(*FG, 245), font=F_MICRO)
            elif scene_cut:
                _pill(od, 12, 48, "SCENE CUT \u00b7 SYNCING", (14, 18, 26, 220), (*AMBER, 180), AMBER, font=F_MICRO, h=20)

            # Floating dark-glass tactical callout banner (pre-truncated before measuring so text never overflows)
            fallback_act = str(tel.get("chosen_action_name") or "HOLD").upper()
            raw_banner = str(tel.get("callout_banner") or f"RECOMMEND: {fallback_act}")
            lead, detail = split_callout_banner(raw_banner)
            lead = truncate_ellipsis(lead, 28)
            detail = truncate_ellipsis(detail, 46) if detail else ""
            aid = int(finite_float(tel.get("chosen_action_id"), 0.0))
            if not rec_valid:
                acc = AMBER
            elif aid == 7 or hp < 0.35:
                acc = CRIMSON
            elif aid == 5 or risk >= 0.85:
                acc = AMBER
            elif aid == 6:
                acc = VIOLET
            else:
                acc = EMERALD
            max_inner_w = VIEW_W - 66
            sep_txt = "  \u00b7  "
            w_lead = text_w(od, lead, F_BANNER)
            w_sep = text_w(od, sep_txt, F_BANNER_SUB) if detail else 0
            while detail and (w_lead + w_sep + text_w(od, detail, F_BANNER_SUB) > max_inner_w):
                detail = truncate_ellipsis(detail, len(detail) - 3) if len(detail) > 6 else ""
                if not detail:
                    w_sep = 0
            while w_lead > max_inner_w and len(lead) > 6:
                lead = truncate_ellipsis(lead, len(lead) - 3)
                w_lead = text_w(od, lead, F_BANNER)
            w_det = text_w(od, detail, F_BANNER_SUB) if detail else 0
            bw = min(VIEW_W - 32, w_lead + w_sep + w_det + 34)
            bx0 = (VIEW_W - bw) // 2
            od.rounded_rectangle([bx0, 10, bx0 + bw, 38], radius=7, fill=(10, 12, 17, 224), outline=(*acc, 165), width=1)
            od.rounded_rectangle([bx0 + 2, 14, bx0 + 6, 34], radius=2, fill=(*acc, 245))
            tx = bx0 + 16
            _draw_text(od, (tx, 16), lead, fill=(*acc, 255), font=F_BANNER)
            if detail:
                _draw_text(od, (tx + w_lead, 17), sep_txt, fill=(*DIM, 230), font=F_BANNER_SUB)
                _draw_text(od, (tx + w_lead + w_sep, 17), detail, fill=(*FG, 240), font=F_BANNER_SUB)
            if show_cursor and isinstance(tel.get("control"), dict):
                draw_virtual_cursor(od, tel["control"], VIEW_W, VIEW_H, _draw_text, text_w, F_MICRO)
                if not error_msg:
                    draw_live_keybind_strip(od, tel["control"], control_status, VIEW_W, VIEW_H, _draw_text, text_w, F_MICRO)
        if error_msg:
            es = f"ENGINE WARN: {truncate_ellipsis(error_msg, 84)}"
            ew = min(VIEW_W - 24, text_w(od, es, F_TINY) + 18)
            od.rounded_rectangle([12, VIEW_H - 28, 12 + ew, VIEW_H - 8], radius=4, fill=(56, 14, 20, 230), outline=(*CRIMSON, 200))
            _draw_text(od, (20, VIEW_H - 23), es, fill=(254, 202, 202, 255), font=F_TINY)
        canvas.paste(Image.alpha_composite(vp, ov).convert("RGB"), (VIEW_X, VIEW_Y))
        d.rounded_rectangle([VIEW_X, VIEW_Y, VIEW_X + VIEW_W, VIEW_Y + VIEW_H], radius=6, outline=LINE, width=1)

    def _draw_console(self, canvas, d, tel, branches, cur_disp, hp, risk, exact_sc, valid_mask, status_note, build_note="", item_note="", control_status="READ-ONLY") -> None:
        _card(d, CONS_X, CONS_Y, CONS_W, CONS_H, "TEMPORAL TELEMETRY")
        split_x = CONS_X + 356
        d.line([(split_x, CONS_Y + 12), (split_x, CONS_Y + CONS_H - 36)], fill=LINE_SUBTLE, width=1)

        # Left pane: true RGBA alpha-composited sparkline with whisper gridlines & translucent threat fill
        sx, sy, sw, sh = CONS_X + 14, CONS_Y + 32, 328, 134
        val_now = finite_float((tel or {}).get("chosen_value"))
        vx = CONS_X + 342
        for txt, col in reversed((
            (f"HP {hp * 100:.0f}%", CRIMSON),
            (f"RISK {risk:.2f}", AMBER),
            (f"V {val_now:+.2f}", CYAN),
        )):
            tw = text_w(d, txt, F_TINY)
            vx -= tw
            _draw_text(d, (vx, CONS_Y + 11), txt, fill=col, font=F_TINY)
            vx -= 10
        chart_bg = Image.new("RGBA", (sw, sh), (*INSET, 255))
        chart_ov = Image.new("RGBA", (sw, sh), (0, 0, 0, 0))
        cd = ImageDraw.Draw(chart_ov)
        for frac in (0.25, 0.50, 0.75):
            gy = int(sh - 10 - (sh - 20) * frac)
            cd.line([(6, gy), (sw - 6, gy)], fill=(255, 255, 255, 22), width=1)
        n = min(len(self.hist_hp), len(self.hist_risk), len(self.hist_val))
        if n >= 2:
            r_pts = [(8 + int((sw - 16) * i / (n - 1)), sh - 10 - int((sh - 20) * min(1.0, self.hist_risk[i] / 2.2))) for i in range(n)]
            poly = [(r_pts[0][0], sh - 8)] + r_pts + [(r_pts[-1][0], sh - 8)]
            cd.polygon(poly, fill=(*AMBER, 44))
            for series, fn, col in (
                (self.hist_hp, clamp_unit, CRIMSON),
                (self.hist_risk, lambda v: min(1.0, v / 2.2), AMBER),
                (self.hist_val, lambda v: clamp_unit((v + 2.0) / 4.0), CYAN),
            ):
                pts = [(8 + int((sw - 16) * i / (n - 1)), sh - 10 - int((sh - 20) * fn(series[i]))) for i in range(n)]
                cd.line(pts, fill=(*col, 240), width=2)
                lx, ly = pts[-1]
                cd.ellipse([lx - 3, ly - 3, lx + 3, ly + 3], fill=(*col, 255))
        canvas.paste(Image.alpha_composite(chart_bg, chart_ov).convert("RGB"), (sx, sy))
        d.rounded_rectangle([sx, sy, sx + sw, sy + sh], radius=6, outline=LINE, width=1)

        # Right pane: structured tactical readout
        tx = split_x + 16
        _draw_text(d, (tx, CONS_Y + 10), "TACTICAL ASSESSMENT", fill=MUTED, font=F_HEAD)
        if tel is not None:
            rec_valid = bool(tel.get("recommendation_valid", True))
            chosen_name = str(tel.get("chosen_action_name") or "Hold/Attack")
            chosen_id = int(finite_float(tel.get("chosen_action_id"), 0.0))
            margin_s = ""
            if rec_valid and branches:
                others = [
                    (exact_sc[i], str(branches[i].get("action_name") or f"Action {i}"))
                    for i in range(len(branches))
                    if valid_mask[i] and int(finite_float(branches[i].get("action_id"), float(i))) != chosen_id
                ]
                c_bi = next(
                    (i for i, b in enumerate(branches) if int(finite_float(b.get("action_id"), float(i))) == chosen_id),
                    -1,
                )
                if others and 0 <= c_bi < len(exact_sc) and valid_mask[c_bi]:
                    ru_sc, ru_name = max(others, key=lambda t: t[0])
                    margin_s = f"+{max(0.0, exact_sc[c_bi] - ru_sc):.2f} over {ru_name}"
            _draw_text(d, (tx, CONS_Y + 34), chosen_name, fill=EMERALD_TXT if rec_valid else AMBER, font=F_BRAND)
            if margin_s:
                mx = tx + text_w(d, chosen_name, F_BRAND) + 10
                _pill(d, mx, CONS_Y + 32, truncate_ellipsis(margin_s, 28), (14, 34, 26), (34, 96, 70), EMERALD_TXT, font=F_TINY, h=20)
            cnt = [0] * 5
            for b in cur_disp:
                cid = _parse_class_id(b)
                if cid is not None and 0 <= cid < 5:
                    cnt[cid] += 1
            seen = ", ".join(
                p for p in (
                    f"{cnt[1]} enemy" if cnt[1] == 1 else (f"{cnt[1]} enemies" if cnt[1] else ""),
                    f"{cnt[2]} AoE" if cnt[2] else "",
                    f"{cnt[3]} proj" if cnt[3] else "",
                    f"{cnt[4]} loot" if cnt[4] else "",
                ) if p
            ) or "clear arena"
            l1 = f"Tracking {seen} \u00b7 Prior {'ON' if tel.get('used_prior') else 'INIT'} \u00b7 Mode {str(tel.get('mode') or 'mpc').upper()}"
            if rec_valid:
                ctrl_tag = str(control_status or "READ-ONLY")
                l2 = f"Critic V {val_now:+.2f} \u00b7 Expected risk {finite_float(tel.get('chosen_risk')):.2f} \u00b7 {ctrl_tag}"
            else:
                l2 = "Heuristic guard active (non-finite model output suppressed)"
            if item_note:
                obs_s = item_note
            elif build_note:
                obs_s = build_note
            else:
                obs_s = f"Flow: {tel.get('observed_action') or 'N/A'} ({finite_float(tel.get('observed_flow_speed')):.2f}) \u00b7 {status_note}"
        else:
            _draw_text(d, (tx, CONS_Y + 34), "Warming up world model\u2026", fill=FG, font=F_BRAND)
            l1 = "Initializing TemporalDetectEngine + 8-Action MPC"
            l2 = status_note or "Read-only capture active \u00b7 zero OS inputs"
            obs_s = "Read-only observation mode"
        yt = CONS_Y + 62
        for txt, col in ((l1, FG), (l2, MUTED)):
            for ln in textwrap.wrap(sanitize_hud_text(txt), width=54)[:2]:
                _draw_text(d, (tx, yt), ln, fill=col, font=F_BODY)
                yt += 17
            yt += 4
        note_col = EMERALD_TXT if item_note else DIM
        note_lines = textwrap.wrap(sanitize_hud_text(obs_s), width=64)[:2]
        ny = CONS_Y + 136 if len(note_lines) > 1 else CONS_Y + 148
        for ln in note_lines:
            _draw_text(d, (tx, ny), ln, fill=note_col, font=F_TINY)
            ny += 14

        # Clean keycap strip at bottom of console
        ky = CONS_Y + CONS_H - 28
        d.line([(CONS_X + 12, ky - 6), (CONS_X + CONS_W - 12, ky - 6)], fill=LINE_SUBTLE, width=1)
        kx = CONS_X + 14
        for key, desc in (("F", "Mode"), ("H", "Horiz"), ("B", "Boxes"), ("C", "Item"), ("Space", "Reset"), ("F8", "Arm"), ("F9", "Kill"), ("R", "Rec"), ("Q", "Quit")):
            kw = text_w(d, key, F_TINY) + 10
            d.rounded_rectangle([kx, ky, kx + kw, ky + 17], radius=3, fill=RAISED, outline=LINE_STRONG, width=1)
            _draw_text(d, (kx + 5, ky + 2), key, fill=FG, font=F_TINY)
            kx += kw + 4
            _draw_text(d, (kx, ky + 2), desc, fill=DIM, font=F_TINY)
            kx += text_w(d, desc, F_TINY) + 12

    def _draw_sidebar(self, canvas, d, tel, branches, imag_pil, cur_disp, fut_disp, hp, mana, risk, exact_sc, valid_mask, show_imag, horizon_ui) -> None:
        # Card 1: Imagined Future PIP (or 60Hz Tactical Radar in Reflex/Hybrid) + structured metadata
        c1_y, c1_h = SIDE_Y, 198
        t_mode = str((tel or {}).get("mode") or "").lower()
        la = finite_float((tel or {}).get("lookahead_sec", horizon_ui * 0.25), horizon_ui * 0.25)
        if t_mode in ("reflex", "hybrid") and imag_pil is None:
            c1_title = "60Hz TACTICAL RADAR"
        elif la > 0.01:
            c1_title = f"+{la:.2g}s IMAGINED FUTURE"
        else:
            c1_title = "IMAGINED FUTURE (FAST-ACTOR)"
        _card(d, SIDE_X, c1_y, SIDE_W, c1_h, c1_title)
        sim_lbl = truncate_ellipsis(f"Sim: {(tel or {}).get('chosen_action_name') or '-'}", 22)
        _draw_text(d, (SIDE_X + SIDE_W - text_w(d, sim_lbl, F_MONOB) - 14, c1_y + 10), sim_lbl, fill=CYAN, font=F_MONOB)

        pw, ph, px, py = 264, 148, SIDE_X + 14, c1_y + 34
        if show_imag and imag_pil is not None:
            pip = imag_pil.resize((pw, ph), Image.Resampling.BICUBIC)
            pd = ImageDraw.Draw(pip)
            for fb in reversed(fut_disp):
                fcid = _parse_class_id(fb)
                pd.rectangle(_box_xyxy(fb, pw, ph), outline=CLS_COL.get(fcid if fcid is not None else -1, FG), width=2)
            canvas.paste(pip, (px, py))
        elif show_imag and t_mode in ("reflex", "hybrid"):
            tag = "HYBRID · 4Hz MEM" if t_mode == "hybrid" else "REFLEX · 60Hz+"
            draw_tactical_radar_pip(
                canvas, px, py, pw, ph, cur_disp, fut_disp,
                (tel or {}).get("control") if isinstance(tel, dict) else None,
                tag, _draw_text, F_MICRO,
            )
        else:
            d.rounded_rectangle([px, py, px + pw, py + ph], radius=5, fill=INSET)
            note = "PIP HIDDEN [I]" if not show_imag else (
                "FAST-ACTOR MODE [F]" if t_mode == "fast_actor" else "Awaiting rollout\u2026"
            )
            _draw_text(d, (px + (pw - text_w(d, note, F_TINY)) // 2, py + ph // 2 - 6), note, fill=DIM, font=F_TINY)
        d.rounded_rectangle([px, py, px + pw, py + ph], radius=5, outline=LINE_STRONG, width=1)

        mx = px + pw + 14
        mem_ch = int(finite_float(self._meta_val(tel, "memory_channels", 0)))
        rl_raw = str(self._meta_val(tel, "rl_mode", "Reward-Only MPC"))
        rl_str = truncate_ellipsis(rl_raw.replace("GeoSpatial Q-Critic", "GeoSpatial Q"), 23)
        for ry, k, v, vc in (
            (py + 2, "CRITIC", rl_str, VIOLET),
            (py + 38, "MEMORY", f"{mem_ch}ch Spatial" if mem_ch else "Stateless", FG),
            (py + 74, "ANTICIPATED", f"{len(fut_disp)} hazard{'s' if len(fut_disp) != 1 else ''}", AMBER if fut_disp else MUTED),
        ):
            _draw_text(d, (mx, ry), k, fill=DIM, font=F_TINY)
            _draw_text(d, (mx, ry + 13), v, fill=vc, font=F_MONOB)
        ly0 = py + 114
        for idx, (col, name) in enumerate(CLS_LEGEND):
            lx = mx + (idx % 2) * 82
            ly = ly0 + (idx // 2) * 18
            d.ellipse([lx, ly + 3, lx + 7, ly + 10], fill=col)
            _draw_text(d, (lx + 12, ly), name, fill=MUTED, font=F_TINY)

        # Card 2: Sleek borderless Vitals & Threat Meters
        c2_y, c2_h = c1_y + c1_h + 10, 102
        _card(d, SIDE_X, c2_y, SIDE_W, c2_h, "VITALS & THREAT")
        risk_tag, rc = (
            ("HIGH", CRIMSON) if risk >= 0.95 else (("MED", AMBER) if risk >= 0.45 else ("LOW", EMERALD))
        )
        _draw_text(d, (SIDE_X + SIDE_W - text_w(d, f"THREAT {risk_tag}", F_MICRO) - 14, c2_y + 10), f"THREAT {risk_tag}", fill=rc, font=F_MICRO)
        for mi, (ml, mv, mf, mc) in enumerate((
            ("LIFE", f"{hp * 100:.0f}%", clamp_unit(self.anim_hp), CRIMSON),
            ("MANA", f"{mana * 100:.0f}%", clamp_unit(self.anim_mana), BLUE),
            ("RISK", f"{risk:.2f}", min(1.0, max(0.0, self.anim_risk / 2.2)), rc),
        )):
            my = c2_y + 32 + mi * 22
            bx0, bx1 = SIDE_X + 64, SIDE_X + SIDE_W - 64
            _draw_text(d, (SIDE_X + 14, my), ml, fill=DIM, font=F_MONOB)
            d.rounded_rectangle([bx0, my + 3, bx1, my + 11], radius=4, fill=INSET)
            fw = max(6, int((bx1 - bx0) * max(0.02, mf)))
            d.rounded_rectangle([bx0, my + 3, bx0 + fw, my + 11], radius=4, fill=mc)
            _draw_text(d, (SIDE_X + SIDE_W - text_w(d, mv, F_MONOB) - 14, my), mv, fill=FG, font=F_MONOB)

        # Card 3: Clean Counterfactual Action Table (highlight ONLY recommended row)
        c3_y, c3_h = c2_y + c2_h + 10, SIDE_Y + SIDE_H - (c2_y + c2_h + 10)
        _card(d, SIDE_X, c3_y, SIDE_W, c3_h, "8-ACTION COUNTERFACTUALS")
        hdr_r = "SCORE    RISK"
        _draw_text(d, (SIDE_X + SIDE_W - text_w(d, hdr_r, F_TINY) - 14, c3_y + 11), hdr_r, fill=DIM, font=F_TINY)
        chosen_id = int(finite_float((tel or {}).get("chosen_action_id"), 0.0))
        rec_valid = bool((tel or {}).get("recommendation_valid", True))
        if not branches:
            _draw_text(d, (SIDE_X + 14, c3_y + 42), "Waiting for first inference tick\u2026", fill=DIM, font=F_BODY)
            return
        chosen_bi = next(
            (i for i, b in enumerate(branches) if int(finite_float(b.get("action_id"), float(i))) == chosen_id),
            0,
        )
        bars = compute_bar_display_scores(self.anim_scores, exact_sc, chosen_bi, valid_mask=valid_mask)
        valid_bars = [bars[i] for i in range(len(bars)) if valid_mask[i]]
        s_min = (min(valid_bars) - 0.15) if valid_bars else -0.15
        s_span = max(0.35, (max(valid_bars) - min(valid_bars) + 0.20) if valid_bars else 1.0)
        row_h = max(32, (c3_h - 38) // len(branches))
        for bi, br in enumerate(branches):
            ry = c3_y + 32 + bi * row_h
            is_valid = valid_mask[bi]
            br_id = int(finite_float(br.get("action_id"), float(bi)))
            is_best = br_id == chosen_id
            if is_best and rec_valid and is_valid:
                d.rounded_rectangle([SIDE_X + 8, ry, SIDE_X + SIDE_W - 8, ry + row_h - 3], radius=6, fill=(14, 34, 26), outline=(34, 96, 70), width=1)
                d.rounded_rectangle([SIDE_X + 9, ry + 5, SIDE_X + 12, ry + row_h - 8], radius=2, fill=EMERALD)
            elif is_best and not rec_valid:
                d.rounded_rectangle([SIDE_X + 8, ry, SIDE_X + SIDE_W - 8, ry + row_h - 3], radius=6, fill=(42, 26, 12), outline=AMBER, width=1)
            elif bi > 0:
                d.line([(SIDE_X + 14, ry), (SIDE_X + SIDE_W - 14, ry)], fill=LINE_SUBTLE, width=1)

            name_col = FG if (is_best and is_valid) else (MUTED if is_valid else DIM)
            nm = str(br.get("action_name") or f"Action {bi}")
            _draw_text(d, (SIDE_X + 18, ry + (row_h - 16) // 2), nm, fill=name_col, font=F_BOLD if is_best else F_BODY)

            bx0, bx1 = SIDE_X + 158, SIDE_X + SIDE_W - 118
            by = ry + (row_h - 9) // 2
            d.rounded_rectangle([bx0, by, bx1, by + 6], radius=3, fill=INSET)
            if is_valid:
                frac = max(0.06, min(1.0, finite_float((bars[bi] - s_min) / s_span, 0.06)))
                bcol = EMERALD if (is_best and rec_valid) else (AMBER if is_best else (68, 86, 114))
                d.rounded_rectangle([bx0, by, bx0 + int((bx1 - bx0) * frac), by + 6], radius=3, fill=bcol)
                sc_s = f"{exact_sc[bi]:+5.2f}"
                rk_v = finite_float(br.get("threat_risk"))
                rk_s = f"{rk_v:4.2f}"
                rk_c = CRIMSON if rk_v >= 0.45 else (AMBER if rk_v >= 0.18 else DIM)
            else:
                d.rounded_rectangle([bx0, by, bx0 + 8, by + 6], radius=3, fill=(52, 58, 68))
                sc_s, rk_s, rk_c = "  N/A", " N/A", DIM
            _draw_text(d, (bx1 + 12, ry + (row_h - 14) // 2), sc_s, fill=EMERALD_TXT if (is_best and rec_valid) else name_col, font=F_MONOB if is_best else F_MONO)
            _draw_text(d, (SIDE_X + SIDE_W - text_w(d, rk_s, F_MONO) - 14, ry + (row_h - 14) // 2), rk_s, fill=rk_c, font=F_MONO)
