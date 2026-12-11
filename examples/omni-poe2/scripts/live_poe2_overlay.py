#!/usr/bin/env python3
"""FOLO-styled 60 Hz virtual mouse cursor, live keybind strip, and build/item overlays."""

from __future__ import annotations

import math
from typing import Any, Callable

from PIL import Image, ImageDraw

EMERALD = (16, 185, 129)
EMERALD_TXT = (52, 211, 153)
AMBER = (245, 158, 11)
CRIMSON = (239, 68, 68)
BLUE = (59, 130, 246)
CYAN = (56, 189, 248)
VIOLET = (167, 139, 250)
FG = (237, 239, 242)
MUTED = (161, 167, 176)
DIM = (128, 134, 143)
LINE_STRONG = (46, 52, 64)


def _unit(v: Any, default: float) -> float:
    if isinstance(v, bool):
        return default
    try:
        f = float(v)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(f):
        return default
    return max(0.0, min(1.0, f))


def _finite(v: Any, default: float = 0.0) -> float:
    if isinstance(v, bool):
        return default
    try:
        f = float(v)
    except (TypeError, ValueError):
        return default
    return f if math.isfinite(f) else default


def draw_virtual_cursor(
    od: Any,
    ctrl: dict[str, Any],
    view_w: int,
    view_h: int,
    draw_text: Callable[..., None],
    text_w: Callable[..., int],
    font_micro: Any,
) -> None:
    """Draw smoothed 60 Hz virtual aim tether, crosshair reticle, and locked target brackets."""
    ax = int(round(_unit(ctrl.get("aim_x"), 0.5) * view_w))
    ay = int(round(_unit(ctrl.get("aim_y"), 0.46) * view_h))
    hx = int(round(_unit(ctrl.get("hero_x"), 0.5) * view_w))
    hy = int(round(_unit(ctrl.get("hero_y"), 0.46) * view_h))
    cmode = str(ctrl.get("cursor_mode") or "center_guard")

    if cmode == "target_lock":
        col, tag = CRIMSON, "AIM \u00b7 LOCK"
    elif cmode == "kite_target":
        col, tag = CYAN, "AIM \u00b7 KITE"
    elif cmode == "evade_vector":
        col, tag = AMBER, "AIM \u00b7 EVADE"
    else:
        col, tag = MUTED, "AIM \u00b7 GUARD"

    # Subtle aim tether from hero anchor to cursor target.
    dist = math.hypot(ax - hx, ay - hy)
    if dist >= 16.0:
        steps = max(4, int(dist // 14))
        for i in range(0, steps, 2):
            t0 = i / steps
            t1 = min(1.0, (i + 1) / steps)
            x0, y0 = int(hx + (ax - hx) * t0), int(hy + (ay - hy) * t0)
            x1, y1 = int(hx + (ax - hx) * t1), int(hy + (ay - hy) * t1)
            od.line([(x0, y0), (x1, y1)], fill=(*col, 145), width=2)

    # Optional locked target ring if aiming at an enemy box.
    tbox = ctrl.get("target_box")
    if isinstance(tbox, (list, tuple)) and len(tbox) == 4 and not any(isinstance(v, bool) for v in tbox):
        try:
            tcx, tcy, tw, th = (float(tbox[0]), float(tbox[1]), float(tbox[2]), float(tbox[3]))
            if all(math.isfinite(v) for v in (tcx, tcy, tw, th)) and tw > 0.0 and th > 0.0:
                # Clamp before scaling so extreme finite values (e.g. 1e308) can never overflow.
                tcx_c = max(-2.0, min(3.0, tcx))
                tcy_c = max(-2.0, min(3.0, tcy))
                tw_c = min(4.0, tw)
                th_c = min(4.0, th)
                tx0 = max(2, int((tcx_c - 0.5 * tw_c) * view_w))
                ty0 = max(2, int((tcy_c - 0.5 * th_c) * view_h))
                tx1 = min(view_w - 3, int((tcx_c + 0.5 * tw_c) * view_w))
                ty1 = min(view_h - 3, int((tcy_c + 0.5 * th_c) * view_h))
                if tx1 > tx0 and ty1 > ty0:
                    od.rounded_rectangle([tx0, ty0, tx1, ty1], radius=4, outline=(*col, 180), width=1)
        except (TypeError, ValueError, OverflowError):
            pass

    # Precision crosshair reticle at `(ax, ay)`.
    r_out, r_in = 13, 5
    od.ellipse([ax - r_out, ay - r_out, ax + r_out, ay + r_out], fill=(*col, 24), outline=(*col, 220), width=2)
    od.line([(ax - r_out - 5, ay), (ax - r_in, ay)], fill=(*col, 240), width=2)
    od.line([(ax + r_in, ay), (ax + r_out + 5, ay)], fill=(*col, 240), width=2)
    od.line([(ax, ay - r_out - 5), (ax, ay - r_in)], fill=(*col, 240), width=2)
    od.line([(ax, ay + r_in), (ax, ay + r_out + 5)], fill=(*col, 240), width=2)
    od.ellipse([ax - 2, ay - 2, ax + 2, ay + 2], fill=(255, 255, 255, 250))

    # Compact micro tag beside crosshair.
    pw = text_w(od, tag, font_micro) + 12
    px = ax + 18 if ax + 18 + pw < view_w - 8 else max(8, ax - 18 - pw)
    py = max(44, min(view_h - 46, ay - 9))
    od.rounded_rectangle([px, py, px + pw, py + 17], radius=4, fill=(10, 12, 17, 215), outline=(*col, 155), width=1)
    draw_text(od, (px + 6, py + 2), tag, fill=(*col, 250), font=font_micro)


def draw_live_keybind_strip(
    od: Any,
    ctrl: dict[str, Any] | None,
    control_status: str,
    view_w: int,
    view_h: int,
    draw_text: Callable[..., None],
    text_w: Callable[..., int],
    font_micro: Any,
) -> None:
    """Draw a compact frosted dark-glass keybind indicator strip at bottom-center of viewport."""
    buttons = (ctrl.get("buttons") if isinstance(ctrl, dict) and isinstance(ctrl.get("buttons"), dict) else {})
    btn = lambda k: buttons.get(k) is True
    caps: list[tuple[str, bool, tuple[int, int, int]]] = [
        ("W", btn("move_w"), CYAN),
        ("A", btn("move_a"), CYAN),
        ("S", btn("move_s"), CYAN),
        ("D", btn("move_d"), CYAN),
        ("LMB", btn("primary_attack"), EMERALD),
        ("RMB", btn("secondary_skill"), BLUE),
        ("Q", btn("skill_burst"), VIOLET),
        ("SPACE", btn("dodge_roll"), AMBER),
        ("1", btn("life_flask"), CRIMSON),
    ]
    st_lbl = str(control_status or "READ-ONLY").upper()
    is_armed = "ARMED" in st_lbl and "DISARMED" not in st_lbl
    is_warn = any(w in st_lbl for w in ("OVERRIDE", "KILLED", "UNFOCUSED", "RETRY"))
    st_col = EMERALD_TXT if is_armed else (AMBER if is_warn else DIM)

    cap_ws = [max(20, text_w(od, lbl, font_micro) + 12) for lbl, _, _ in caps]
    st_w = text_w(od, st_lbl, font_micro) + 14
    total_w = sum(cap_ws) + 4 * (len(caps) - 1) + 14 + st_w + 16
    x0 = max(10, (view_w - total_w) // 2)
    y0 = view_h - 32
    od.rounded_rectangle([x0, y0, x0 + total_w, y0 + 24], radius=6, fill=(10, 12, 17, 214), outline=(*LINE_STRONG, 200), width=1)

    cx = x0 + 8
    for (lbl, active, col), cw in zip(caps, cap_ws):
        fill = (*col, 72) if active else (22, 26, 34, 195)
        out = (*col, 235) if active else (46, 52, 64, 190)
        fg = (255, 255, 255, 255) if active else (*DIM, 230)
        od.rounded_rectangle([cx, y0 + 4, cx + cw, y0 + 20], radius=3, fill=fill, outline=out, width=1)
        tw = text_w(od, lbl, font_micro)
        draw_text(od, (cx + (cw - tw) // 2, y0 + 6), lbl, fill=fg, font=font_micro)
        cx += cw + 4

    cx += 6
    od.line([(cx, y0 + 5), (cx, y0 + 19)], fill=(*LINE_STRONG, 210), width=1)
    cx += 8
    st_fill = (14, 38, 28, 230) if is_armed else ((46, 30, 12, 230) if is_warn else (20, 24, 30, 215))
    od.rounded_rectangle([cx, y0 + 4, cx + st_w, y0 + 20], radius=3, fill=st_fill, outline=(*st_col, 165), width=1)
    draw_text(od, (cx + 7, y0 + 6), st_lbl, fill=(*st_col, 255), font=font_micro)


def draw_tactical_radar_pip(
    canvas: Any,
    px: int,
    py: int,
    pw: int,
    ph: int,
    cur_disp: list[dict[str, Any]],
    fut_disp: list[dict[str, Any]],
    ctrl: Any,
    mode_tag: str,
    draw_text: Callable[..., None],
    font_micro: Any,
) -> None:
    """Draw a clipped 60 Hz tactical threat/aim/evade radar inside the PIP card."""
    ctrl_d = ctrl if isinstance(ctrl, dict) else {}
    img = Image.new("RGB", (pw, ph), (10, 12, 16))
    rd = ImageDraw.Draw(img)

    # Subtle arena coordinate grid + range rings centered on hero anchor (clipped to `pw x ph`).
    hx = int(round(_unit(ctrl_d.get("hero_x"), 0.5) * pw))
    hy = int(round(_unit(ctrl_d.get("hero_y"), 0.46) * ph))
    for frac in (0.25, 0.5, 0.75):
        gx = int(round(pw * frac))
        gy = int(round(ph * frac))
        rd.line([(gx, 3), (gx, ph - 4)], fill=(20, 24, 32), width=1)
        rd.line([(3, gy), (pw - 4, gy)], fill=(20, 24, 32), width=1)
    for r in (26, 52):
        rd.ellipse([hx - r, hy - r, hx + r, hy + r], outline=(28, 34, 44), width=1)

    # Anticipated 4 Hz FuturePyramid boxes (amber outlines).
    for fb in fut_disp:
        if not isinstance(fb, dict):
            continue
        cx, cy = _unit(fb.get("cx"), 0.5), _unit(fb.get("cy"), 0.5)
        bw, bh = max(0.03, _unit(fb.get("w"), 0.06)), max(0.03, _unit(fb.get("h"), 0.06))
        x0 = max(2, int((cx - 0.5 * bw) * pw))
        y0 = max(2, int((cy - 0.5 * bh) * ph))
        x1 = min(pw - 3, int((cx + 0.5 * bw) * pw))
        y1 = min(ph - 3, int((cy + 0.5 * bh) * ph))
        if x1 > x0 and y1 > y0:
            rd.rectangle([x0, y0, x1, y1], outline=AMBER, width=1)

    # Live detected enemies / AoEs / projectiles / loot (matches HUD `CLS_COL` legend).
    cls_cols = {0: EMERALD, 1: CRIMSON, 2: AMBER, 3: CYAN, 4: EMERALD}
    for b in cur_disp:
        if not isinstance(b, dict):
            continue
        cid = b.get("class_id")
        if isinstance(cid, bool) or not isinstance(cid, int) or cid == 0:
            continue
        bx = int(round(_unit(b.get("cx"), 0.5) * pw))
        by = int(round(_unit(b.get("cy"), 0.5) * ph))
        c = cls_cols.get(cid, FG)
        rd.ellipse([bx - 3, by - 3, bx + 3, by + 3], fill=c)

    # Movement velocity vector + live aim vector from hero anchor.
    if ctrl_d:
        mdx = max(-1.0, min(1.0, _finite(ctrl_d.get("move_dx"), 0.0)))
        mdy = max(-1.0, min(1.0, _finite(ctrl_d.get("move_dy"), 0.0)))
        if math.hypot(mdx, mdy) >= 0.15:
            mx = max(5, min(pw - 6, int(round(hx + mdx * 36.0))))
            my = max(5, min(ph - 6, int(round(hy + mdy * 30.0))))
            rd.line([(hx, hy), (mx, my)], fill=EMERALD_TXT, width=2)
            rd.ellipse([mx - 2, my - 2, mx + 2, my + 2], fill=EMERALD_TXT)
        ax = int(round(_unit(ctrl_d.get("aim_x"), 0.5) * pw))
        ay = int(round(_unit(ctrl_d.get("aim_y"), 0.46) * ph))
        rd.line([(hx, hy), (ax, ay)], fill=CYAN, width=1)
        rd.ellipse([ax - 4, ay - 4, ax + 4, ay + 4], outline=CYAN, width=1)

    # Hero anchor dot + top-left badge.
    rd.ellipse([hx - 4, hy - 4, hx + 4, hy + 4], fill=EMERALD, outline=(255, 255, 255), width=1)
    draw_text(rd, (7, 5), mode_tag, fill=CYAN, font=font_micro)
    canvas.paste(img, (px, py))
