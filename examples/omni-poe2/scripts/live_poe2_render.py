#!/usr/bin/env python3
"""PIL-based 1280x720 Dark Tactical Brain HUD renderer for FOLO-Omni PoE2 Live Co-Pilot."""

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

# ---- 1280x720 Dark Tactical Brain HUD Layout & Palette ----
VIEW_X, VIEW_Y, VIEW_W, VIEW_H = 12, 52, 768, 432
CONS_X, CONS_Y, CONS_W, CONS_H = 12, 494, 768, 214
SIDE_X, SIDE_Y, SIDE_W, SIDE_H = 792, 52, 476, 656
BG, CARD, CARD_ALT, BORDER = (9, 11, 18), (16, 20, 32), (22, 28, 44), (44, 54, 78)
FG, MUTED, DIM = (242, 245, 250), (148, 163, 184), (100, 116, 139)
GOLD, CRIMSON, ORANGE, CYAN = (245, 198, 66), (239, 68, 68), (249, 115, 22), (34, 211, 238)
EMERALD, BLUE, VIOLET = (34, 197, 94), (59, 130, 246), (168, 85, 247)
CLS_COL = {0: GOLD, 1: CRIMSON, 2: ORANGE, 3: CYAN, 4: EMERALD}
CLS_TAG = {0: "HERO", 1: "ENEMY", 2: "AOE", 3: "PROJ", 4: "LOOT"}
CLS_LEGEND = [(GOLD, "Hero"), (CRIMSON, "Enemy"), (ORANGE, "AoE"), (CYAN, "Proj"), (EMERALD, "Loot")]


def load_font(bold: bool, mono: bool, size: int):
    names = (
        ["consolab.ttf", "DejaVuSansMono-Bold.ttf"] if bold else ["consola.ttf", "DejaVuSansMono.ttf"]
    ) if mono else (
        ["segoeuib.ttf", "DejaVuSans-Bold.ttf", "arialbd.ttf"]
        if bold
        else ["segoeui.ttf", "DejaVuSans.ttf", "arial.ttf"]
    )
    for d in (
        Path(r"C:\Windows\Fonts"),
        Path("/usr/share/fonts/truetype/dejavu"),
        Path("/usr/share/fonts/truetype/liberation"),
        Path("/System/Library/Fonts/Supplemental"),
    ):
        for n in names:
            if (d / n).exists():
                with contextlib.suppress(Exception):
                    return ImageFont.truetype(str(d / n), size)
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


F_TITLE, F_HEAD, F_BODY = load_font(True, False, 15), load_font(True, False, 12), load_font(False, False, 11)
F_BOLD, F_BANNER = load_font(True, False, 11), load_font(True, False, 14)
F_MONOB, F_TINY, F_PILL = load_font(True, True, 11), load_font(False, True, 10), load_font(True, False, 10)


def text_w(draw: ImageDraw.ImageDraw, txt: str, font) -> int:
    bb = draw.textbbox((0, 0), txt, font=font)
    return int(bb[2] - bb[0])


def _box_xyxy(b: dict[str, Any], w: int, h: int) -> tuple[int, int, int, int]:
    return (
        int((b["cx"] - 0.5 * b["w"]) * w),
        int((b["cy"] - 0.5 * b["h"]) * h),
        int((b["cx"] + 0.5 * b["w"]) * w),
        int((b["cy"] + 0.5 * b["h"]) * h),
    )


def _pill(d: ImageDraw.ImageDraw, x: int, y: int, txt: str, fill, outline, fg, font=F_TINY, h: int = 24) -> int:
    w = text_w(d, txt, font) + 16
    d.rounded_rectangle([x, y, x + w, y + h], radius=5, fill=fill, outline=outline, width=1)
    d.text((x + 8, y + (h - 12) // 2), txt, fill=fg, font=font)
    return w


def place_pill(x1: int, y1: int, tw: int, placed: list[tuple[int, int, int, int]]) -> tuple[int, int]:
    ph, min_y = 15, 44
    px1 = max(2, min(VIEW_W - tw - 2, x1))
    base_y = max(min_y, min(VIEW_H - ph - 4, y1 - 17))
    hit = lambda r: any(not (r[2] <= p[0] or r[0] >= p[2] or r[3] <= p[1] or r[1] >= p[3]) for p in placed)
    ly = base_y
    if hit((px1, ly, px1 + tw, ly + ph)):
        for k in range(1, 12):
            for cy in (base_y + k * 18, base_y - k * 18):
                if min_y <= cy <= VIEW_H - ph - 2 and not hit((px1, cy, px1 + tw, cy + ph)):
                    placed.append((px1, cy, px1 + tw, cy + ph))
                    return px1, cy
    placed.append((px1, ly, px1 + tw, ly + ph))
    return px1, ly


def draw_corner_box(d: ImageDraw.ImageDraw, x1: int, y1: int, x2: int, y2: int, col) -> None:
    cl = max(5, min(12, (x2 - x1) // 3, (y2 - y1) // 3))
    for seg in (
        [(x1, y1), (x1 + cl, y1)], [(x1, y1), (x1, y1 + cl)],
        [(x2, y1), (x2 - cl, y1)], [(x2, y1), (x2, y1 + cl)],
        [(x1, y2), (x1 + cl, y2)], [(x1, y2), (x1, y2 - cl)],
        [(x2, y2), (x2 - cl, y2)], [(x2, y2), (x2, y2 - cl)],
    ):
        d.line(seg, fill=col, width=3)


def draw_dashed_rect(d: ImageDraw.ImageDraw, x1: int, y1: int, x2: int, y2: int, col) -> None:
    for x in range(x1, x2, 11):
        d.line([(x, y1), (min(x + 6, x2), y1)], fill=col, width=2)
        d.line([(x, y2), (min(x + 6, x2), y2)], fill=col, width=2)
    for y in range(y1, y2, 11):
        d.line([(x1, y), (x1, min(y + 6, y2))], fill=col, width=2)
        d.line([(x2, y), (x2, min(y + 6, y2))], fill=col, width=2)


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
    d.rounded_rectangle([x, y, x + w, y + h], radius=8, fill=CARD, outline=BORDER, width=1)
    if title:
        d.text((x + 12, y + 8), title, fill=FG, font=F_HEAD)


class HudRenderer:
    """PIL-based 1280x720 Dark Tactical Brain Co-Pilot HUD shared by GUI and headless MP4."""

    def __init__(self, ready_meta: dict[str, Any]) -> None:
        self.meta, self.frame_seq = ready_meta, 0
        self.reset_history()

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
        branches = (tel or {}).get("action_branches") or []
        valid_mask = [bool(b.get("valid", True)) for b in branches]
        exact_sc = [finite_float(b.get("rl_score")) for b in branches]
        if tel is not None and int(tel.get("tick_idx", -1)) != self.prev_ti:
            self.prev_ti = int(tel.get("tick_idx", -1))
            self.hist_hp.append(hp)
            self.hist_risk.append(risk)
            self.hist_val.append(finite_float(tel.get("chosen_value")))
        lerp = 0.55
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
        self._draw_header(d, tel, live_hz, paused, recording, fast_actor_ui, horizon_ui, sync_viewport)
        self._draw_viewport(canvas, d, vp_frame, tel, hp, risk, show_boxes and not scene_cut, scene_cut, status_note, error_msg)
        self._draw_console(d, tel, hp, risk, status_note)
        self._draw_sidebar(canvas, d, tel, imag_pil, hp, mana, risk, exact_sc, valid_mask, show_imag, horizon_ui)
        return canvas

    def _draw_header(self, d, tel, live_hz, paused, recording, fast_actor_ui, horizon_ui, sync_viewport) -> None:
        d.rectangle([0, 0, HUD_W, 44], fill=(12, 16, 26))
        d.line([(0, 44), (HUD_W, 44)], fill=BORDER, width=1)
        d.ellipse([12, 16, 23, 27], fill=EMERALD if (self.frame_seq // 12) % 2 == 0 else (74, 222, 128))
        title = "FOLO-OMNI LIVE CO-PILOT"
        d.text((30, 13), title, fill=FG, font=F_TITLE)
        bx = 30 + text_w(d, title, F_TITLE) + 10
        bx += _pill(d, bx, 10, "READ-ONLY · NO INPUTS", (14, 52, 34), EMERALD, (134, 239, 172)) + 8
        spd = (
            f"DET {finite_float((tel or {}).get('detect_ms')):.1f}ms · "
            f"PLAN {finite_float((tel or {}).get('plan_ms')):.1f}ms · "
            f"{max(0.0, finite_float(live_hz)):.1f} Hz"
        )
        xr = HUD_W - 12 - (text_w(d, spd, F_MONOB) + 16)
        _pill(d, xr, 10, spd, (16, 38, 52), CYAN, (165, 243, 252), font=F_MONOB)
        for on, lbl, bg_c, bd_c, fg_c in (
            (recording, "REC", (88, 18, 26), CRIMSON, (254, 202, 202)),
            (paused, "PAUSED", (72, 46, 12), GOLD, GOLD),
            (sync_viewport, "SYNC", (22, 36, 64), BLUE, (191, 219, 254)),
        ):
            if on:
                xr -= text_w(d, lbl, F_TINY) + 24
                _pill(d, xr, 10, lbl, bg_c, bd_c, fg_c)
        meta, is_fa = tel or self.meta, (tel or {}).get("mode") == "fast_actor" or fast_actor_ui
        for txt, fc, oc, tc in (
            (f"{meta.get('model_arch', 'folo-omni')} · {finite_float(meta.get('model_params'))/1e6:.1f}M · {meta.get('precision', 'F32')}", (22, 32, 52), BORDER, FG),
            (f"MEM {int(meta.get('memory_channels') or 0)}ch", (36, 22, 58), VIOLET, (233, 213, 255)),
            ("FAST-ACTOR" if is_fa else f"MPC h={horizon_ui}", (56, 32, 16) if is_fa else (18, 42, 38), ORANGE if is_fa else EMERALD, FG),
        ):
            if bx + text_w(d, txt, F_TINY) + 22 < xr:
                bx += _pill(d, bx, 11, txt, fc, oc, tc, h=22) + 6

    def _draw_viewport(self, canvas, d, frame_pil, tel, hp, risk, show_boxes, scene_cut, status_note, error_msg) -> None:
        if frame_pil is not None:
            vp = frame_pil.convert("RGBA").resize((VIEW_W, VIEW_H), Image.Resampling.BILINEAR)
        else:
            vp = Image.new("RGBA", (VIEW_W, VIEW_H), (14, 18, 28, 255))
            vd, msg = ImageDraw.Draw(vp), status_note or "Waiting for video / PoE2 window capture..."
            vd.text(((VIEW_W - text_w(vd, msg, F_TITLE)) // 2, VIEW_H // 2 - 10), msg, fill=MUTED, font=F_TITLE)
        ov = Image.new("RGBA", (VIEW_W, VIEW_H), (0, 0, 0, 0))
        od = ImageDraw.Draw(ov)
        if tel is not None:
            rec_valid = bool(tel.get("recommendation_valid", True))
            hx, hy = int(0.50 * VIEW_W), int(0.46 * VIEW_H)
            ring = (
                ((239, 68, 68, int(40 + 22 * math.sin(self.frame_seq * 0.45))), (248, 113, 113, 210), 3)
                if (risk >= 0.95 or hp < 0.35)
                else (
                    ((245, 158, 11, 24), (251, 191, 36, 170), 2)
                    if risk >= 0.45
                    else ((34, 197, 94, 14), (52, 211, 153, 110), 2)
                )
            )
            od.ellipse([hx - 86, hy - 60, hx + 86, hy + 60], fill=ring[0], outline=ring[1], width=ring[2])
            if show_boxes:
                for fb in sorted(tel.get("fut_boxes") or [], key=lambda b: -finite_float(b.get("score")))[:8]:
                    draw_dashed_rect(od, *_box_xyxy(fb, VIEW_W, VIEW_H), (*CLS_COL.get(int(fb["class_id"]), FG), 150))
                placed: list[tuple[int, int, int, int]] = [(0, 0, VIEW_W, 42)]
                for cb in sorted(tel.get("cur_boxes") or [], key=lambda b: -finite_float(b.get("score")))[:14]:
                    cid, col = int(cb["class_id"]), CLS_COL.get(int(cb["class_id"]), FG)
                    x1, y1, x2, y2 = _box_xyxy(cb, VIEW_W, VIEW_H)
                    od.rectangle([x1, y1, x2, y2], fill=(*col, 48 if cid == 2 else 22))
                    draw_corner_box(od, x1, y1, x2, y2, (*col, 245))
                    lbl = f"{CLS_TAG.get(cid, 'OBJ')} {int(round(clamp_unit(cb.get('score')) * 100))}%"
                    tw = text_w(od, lbl, F_PILL) + 10
                    px1, ly = place_pill(x1, y1, tw, placed)
                    od.rounded_rectangle([px1, ly, px1 + tw, ly + 15], radius=3, fill=(*col, 235))
                    od.text((px1 + 5, ly + 1), lbl, fill=(9, 11, 18, 255), font=F_PILL)
            elif scene_cut:
                _pill(od, 12, 46, "SCENE CUT · SYNCING BOXES", (30, 41, 59, 220), GOLD, GOLD, h=20)
            banner = str(tel.get("callout_banner") or f"RECOMMEND: {tel.get('chosen_action_name', 'HOLD').upper()}")
            aid = int(tel.get("chosen_action_id", 0))
            if not rec_valid:
                b_bg, b_fg = (120, 42, 16, 235), (254, 215, 170, 255)
            elif aid == 7 or hp < 0.35:
                b_bg, b_fg = (120, 20, 32, 230), (254, 202, 202, 255)
            elif aid == 5 or risk >= 0.85:
                b_bg, b_fg = (124, 45, 18, 230), (254, 215, 170, 255)
            elif aid == 6:
                b_bg, b_fg = (30, 58, 138, 230), (191, 219, 254, 255)
            else:
                b_bg, b_fg = (15, 45, 34, 220), (167, 243, 208, 255)
            tw_b = text_w(od, banner, F_BANNER)
            bw = min(VIEW_W - 24, tw_b + 30)
            bx0 = (VIEW_W - bw) // 2
            od.rounded_rectangle([bx0, 10, bx0 + bw, 38], radius=6, fill=b_bg, outline=b_fg, width=2)
            od.text((bx0 + (bw - tw_b) // 2, 15), banner, fill=b_fg, font=F_BANNER)
        if error_msg:
            es = f"ENGINE WARN: {error_msg[:88]}"
            od.rounded_rectangle(
                [12, VIEW_H - 28, 12 + min(VIEW_W - 24, text_w(od, es, F_TINY) + 18), VIEW_H - 8],
                radius=4, fill=(100, 20, 28, 230), outline=CRIMSON,
            )
            od.text((20, VIEW_H - 23), es, fill=(254, 202, 202, 255), font=F_TINY)
        canvas.paste(Image.alpha_composite(vp, ov).convert("RGB"), (VIEW_X, VIEW_Y))
        d.rectangle([VIEW_X, VIEW_Y, VIEW_X + VIEW_W, VIEW_Y + VIEW_H], outline=BORDER, width=1)

    def _draw_console(self, d, tel, hp, risk, status_note) -> None:
        _card(d, CONS_X, CONS_Y, CONS_W, CONS_H, "LIVE TEMPORAL TELEMETRY")
        sx0 = CONS_X + 340
        d.line([(sx0, CONS_Y + 10), (sx0, CONS_Y + CONS_H - 34)], fill=BORDER, width=1)
        sx, sy, sw, sh = CONS_X + 12, CONS_Y + 28, 316, 146
        d.rounded_rectangle([sx, sy, sx + sw, sy + sh], radius=5, fill=CARD_ALT, outline=BORDER, width=1)
        for ox, lbl, c in ((8, "HP%", CRIMSON), (40, "THREAT", ORANGE), (92, "CRITIC V", CYAN)):
            d.text((sx + ox, sy + 5), lbl, fill=c, font=F_TINY)
        n = min(len(self.hist_hp), len(self.hist_risk), len(self.hist_val))
        if n >= 2:
            for s, fn, col in (
                (self.hist_hp, clamp_unit, CRIMSON),
                (self.hist_risk, lambda v: min(1.0, v / 2.2), ORANGE),
                (self.hist_val, lambda v: clamp_unit((v + 2.0) / 4.0), CYAN),
            ):
                pts = [
                    (sx + 8 + int((sw - 16) * i / (n - 1)), sy + sh - 8 - int((sh - 28) * fn(s[i])))
                    for i in range(n)
                ]
                d.line(pts, fill=col, width=2)
        tx = sx0 + 14
        d.text((tx, CONS_Y + 8), "LIVE CO-PILOT ASSESSMENT (READ-ONLY)", fill=FG, font=F_HEAD)
        if tel is not None:
            cnt = [0] * 5
            for b in tel.get("cur_boxes") or []:
                if 0 <= int(b["class_id"]) < 5:
                    cnt[int(b["class_id"])] += 1
            seen = ", ".join(
                p for p in (
                    f"{cnt[1]} enemies" if cnt[1] else "",
                    f"{cnt[2]} AoE" if cnt[2] else "",
                    f"{cnt[3]} proj" if cnt[3] else "",
                    f"{cnt[4]} loot" if cnt[4] else "",
                ) if p
            ) or "clear arena"
            l1 = f"Tracking {seen}. Hero HP {hp*100:.0f}% · Threat {risk:.2f} · Prior {'ON' if tel.get('used_prior') else 'INIT'}."
            if bool(tel.get("recommendation_valid", True)):
                l2 = (
                    f"Recommending {tel.get('chosen_action_name', 'Hold/Attack')} "
                    f"(V={finite_float(tel.get('chosen_value')):+.2f}, Risk={finite_float(tel.get('chosen_risk')):.2f}, "
                    f"Mode={str(tel.get('mode', 'mpc')).upper()})."
                )
            else:
                l2 = f"Fallback {tel.get('chosen_action_name', 'Hold/Attack')} — non-finite model output (heuristic guard active)."
            obs_s = f"Observed flow: {tel.get('observed_action', 'N/A')} (spd {finite_float(tel.get('observed_flow_speed')):.2f}) · {status_note}"
        else:
            l1 = "Warming up FOLO-Omni TemporalDetectEngine + 8-Action Counterfactual MPC..."
            l2 = status_note or "Capture active. Zero OS inputs are ever injected."
            obs_s = "Read-only observation mode."
        yt = CONS_Y + 32
        for txt, col in ((l1, FG), (l2, (147, 197, 253))):
            for ln in textwrap.wrap(txt, width=56)[:3]:
                d.text((tx, yt), ln, fill=col, font=F_BODY)
                yt += 17
            yt += 4
        d.text((tx, CONS_Y + 156), obs_s[:64], fill=MUTED, font=F_TINY)
        hy = CONS_Y + CONS_H - 26
        d.line([(CONS_X + 10, hy - 4), (CONS_X + CONS_W - 10, hy - 4)], fill=BORDER, width=1)
        d.text(
            (CONS_X + 12, hy + 2),
            "[Q/Esc] Quit  [Space] Reset  [F] MPC/Fast  [H] Horiz 2/4  [I] PIP  [B] Boxes  [S] Sync  [P] Pause  [R] Rec",
            fill=DIM, font=F_TINY,
        )

    def _draw_sidebar(self, canvas, d, tel, imag_pil, hp, mana, risk, exact_sc, valid_mask, show_imag, horizon_ui) -> None:
        c1_y, c1_h = SIDE_Y, 196
        la = finite_float((tel or {}).get("lookahead_sec", horizon_ui * 0.25), horizon_ui * 0.25)
        _card(d, SIDE_X, c1_y, SIDE_W, c1_h, f"+{la:.2g}s IMAGINED FUTURE" if la > 0.01 else "IMAGINED FUTURE (FAST-ACTOR)")
        sim_lbl = f"Sim: {(tel or {}).get('chosen_action_name', '—')}"
        d.text((SIDE_X + SIDE_W - text_w(d, sim_lbl, F_MONOB) - 12, c1_y + 9), sim_lbl, fill=CYAN, font=F_MONOB)
        pw, ph, px, py = 248, 140, SIDE_X + 12, c1_y + 30
        if show_imag and imag_pil is not None:
            pip = imag_pil.resize((pw, ph), Image.Resampling.BILINEAR)
            pd = ImageDraw.Draw(pip)
            for fb in sorted((tel or {}).get("fut_boxes") or [], key=lambda b: -finite_float(b.get("score")))[:8]:
                pd.rectangle(_box_xyxy(fb, pw, ph), outline=CLS_COL.get(int(fb["class_id"]), FG), width=2)
            canvas.paste(pip, (px, py))
        else:
            d.rectangle([px, py, px + pw, py + ph], fill=CARD_ALT)
            note = "PIP HIDDEN [I]" if not show_imag else (
                "FAST-ACTOR MODE [F]" if (tel or {}).get("mode") == "fast_actor" else "Awaiting rollout..."
            )
            d.text((px + (pw - text_w(d, note, F_TINY)) // 2, py + ph // 2 - 6), note, fill=MUTED, font=F_TINY)
        d.rectangle([px, py, px + pw, py + ph], outline=BORDER, width=1)
        lx = px + pw + 14
        d.text((lx, py + 2), "ENTITY LEGEND", fill=MUTED, font=F_TINY)
        for idx, (col, name) in enumerate(CLS_LEGEND):
            d.rectangle([lx, py + 22 + idx * 18, lx + 10, py + 32 + idx * 18], fill=col)
            d.text((lx + 16, py + 21 + idx * 18), name, fill=FG, font=F_TINY)
        d.text((lx, py + 116), str((tel or self.meta).get("rl_mode") or "Reward-Only MPC")[:26], fill=VIOLET, font=F_TINY)
        d.text((SIDE_X + 12, c1_y + c1_h - 20), "Dashed viewport boxes = FuturePyramid anticipated hazards", fill=DIM, font=F_TINY)

        c2_y, c2_h = c1_y + c1_h + 10, 108
        _card(d, SIDE_X, c2_y, SIDE_W, c2_h, "LIFE · MANA · THREAT RISK METERS")
        rc = CRIMSON if risk >= 0.95 else (ORANGE if risk >= 0.45 else EMERALD)
        for mi, (ml, mv, mf, mc, mbg) in enumerate((
            ("LIFE ORB", f"{hp*100:4.0f}%", clamp_unit(self.anim_hp), CRIMSON, (45, 16, 20)),
            ("MANA ORB", f"{mana*100:4.0f}%", clamp_unit(self.anim_mana), BLUE, (16, 28, 56)),
            ("THREAT", f"{risk:4.2f}", min(1.0, max(0.0, self.anim_risk / 2.2)), rc, (34, 24, 18)),
        )):
            my, bx0, bx1 = c2_y + 28 + mi * 25, SIDE_X + 96, SIDE_X + SIDE_W - 64
            d.text((SIDE_X + 14, my + 2), ml, fill=MUTED, font=F_MONOB)
            d.rounded_rectangle([bx0, my + 2, bx1, my + 16], radius=4, fill=mbg, outline=mc, width=1)
            d.rounded_rectangle(
                [bx0 + 1, my + 3, bx0 + 1 + max(4, int((bx1 - bx0 - 2) * max(0.02, mf))), my + 15],
                radius=3, fill=mc,
            )
            d.text((bx1 + 8, my + 2), mv, fill=FG, font=F_MONOB)

        c3_y, c3_h = c2_y + c2_h + 10, SIDE_Y + SIDE_H - (c2_y + c2_h + 10)
        _card(d, SIDE_X, c3_y, SIDE_W, c3_h, "8-ACTION COUNTERFACTUAL SCORES")
        branches = (tel or {}).get("action_branches") or []
        chosen_id = int((tel or {}).get("chosen_action_id", 0))
        rec_valid = bool((tel or {}).get("recommendation_valid", True))
        if not branches:
            d.text((SIDE_X + 16, c3_y + 42), "Waiting for first inference tick...", fill=MUTED, font=F_BODY)
            return
        chosen_bi = next((i for i, b in enumerate(branches) if int(b["action_id"]) == chosen_id), 0)
        bars = compute_bar_display_scores(self.anim_scores, exact_sc, chosen_bi, valid_mask=valid_mask)
        valid_bars = [bars[i] for i in range(len(bars)) if valid_mask[i]]
        s_min = (min(valid_bars) - 0.15) if valid_bars else -0.15
        s_span = max(0.35, (max(valid_bars) - min(valid_bars) + 0.20) if valid_bars else 1.0)
        row_h = max(32, (c3_h - 36) // len(branches))
        for bi, br in enumerate(branches):
            ry = c3_y + 30 + bi * row_h
            is_valid = valid_mask[bi]
            is_best = int(br["action_id"]) == chosen_id
            if is_best and rec_valid and is_valid:
                card_fill, card_out = (18, 46, 33), EMERALD
            elif is_best and not rec_valid:
                card_fill, card_out = (52, 30, 16), ORANGE
            elif not is_valid:
                card_fill, card_out = (15, 18, 28), (30, 36, 52)
            else:
                card_fill, card_out = CARD_ALT, (32, 42, 62)
            d.rounded_rectangle(
                [SIDE_X + 8, ry, SIDE_X + SIDE_W - 8, ry + row_h - 4],
                radius=5 if is_best else 4, fill=card_fill, outline=card_out, width=1,
            )
            if is_best and rec_valid and is_valid:
                d.ellipse([SIDE_X + 14, ry + 6, SIDE_X + 21, ry + 13], fill=EMERALD)
                d.text((SIDE_X + 26, ry + 2), br["action_name"], fill=(187, 247, 208), font=F_BOLD)
            elif is_best and not rec_valid:
                d.ellipse([SIDE_X + 14, ry + 6, SIDE_X + 21, ry + 13], fill=ORANGE)
                d.text((SIDE_X + 26, ry + 2), f"{br['action_name']} [FALLBACK]", fill=(254, 215, 170), font=F_BOLD)
            else:
                d.text((SIDE_X + 16, ry + 2), br["action_name"], fill=MUTED if is_valid else DIM, font=F_BODY)
            if is_valid:
                st = f"Sc {exact_sc[bi]:+.2f} | Rk {finite_float(br.get('threat_risk')):.2f} | V {finite_float(br.get('terminal_value')):+.2f}"
                st_col = FG if is_best else MUTED
            else:
                st = f"Sc N/A | Rk {finite_float(br.get('threat_risk')):.2f} | V N/A"
                st_col = DIM
            d.text((SIDE_X + SIDE_W - text_w(d, st, F_TINY) - 14, ry + 3), st, fill=st_col, font=F_TINY)
            bx0, bx1 = SIDE_X + 16, SIDE_X + SIDE_W - 16
            d.rounded_rectangle([bx0, ry + row_h - 14, bx1, ry + row_h - 7], radius=3, fill=(12, 16, 26))
            if is_valid:
                frac = max(0.05, min(1.0, finite_float((bars[bi] - s_min) / s_span, 0.05)))
                bcol = EMERALD if is_best else (ORANGE if bi == 5 else (VIOLET if bi == 6 else (CRIMSON if bi == 7 else BLUE)))
                d.rounded_rectangle([bx0, ry + row_h - 14, bx0 + int((bx1 - bx0) * frac), ry + row_h - 7], radius=3, fill=bcol)
            else:
                d.rounded_rectangle([bx0, ry + row_h - 14, bx0 + 10, ry + row_h - 7], radius=3, fill=(55, 65, 81))
