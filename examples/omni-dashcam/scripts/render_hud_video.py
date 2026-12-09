#!/usr/bin/env python3
"""Render a 30.0-second 1280x720 @ 20 FPS H.264 telemetry HUD video from live `omni-dashcam video-infer` output.

Requirements:
    pip install av numpy pillow
"""

import argparse
import json
import math
import textwrap
import time
from pathlib import Path

import av
from PIL import Image, ImageDraw, ImageFont

W, H = 1280, 720
VID_W = 720
SIDE_X = 720
SIDE_W = W - VID_W

BG = (10, 14, 22)
CARD = (17, 24, 37)
CARD_ALT = (22, 31, 48)
BORDER = (38, 51, 74)
FG = (241, 245, 249)
MUTED = (148, 163, 184)
DIM = (100, 116, 139)
GREEN = (34, 197, 94)
AMBER = (245, 158, 11)
CYAN = (6, 182, 212)
ROSE = (244, 63, 94)
BLUE = (59, 130, 246)

CLS_COL = {0: AMBER, 1: CYAN, 2: ROSE}
CLS_TAG = {0: "VEH", 1: "CYC", 2: "PED"}


def load_font(bold: bool, mono: bool, size: int):
    if mono:
        names = (
            ["consolab.ttf", "DejaVuSansMono-Bold.ttf", "LiberationMono-Bold.ttf"]
            if bold
            else ["consola.ttf", "DejaVuSansMono.ttf", "LiberationMono-Regular.ttf"]
        )
    else:
        names = (
            ["segoeuib.ttf", "DejaVuSans-Bold.ttf", "LiberationSans-Bold.ttf", "arialbd.ttf"]
            if bold
            else ["segoeui.ttf", "DejaVuSans.ttf", "LiberationSans-Regular.ttf", "arial.ttf"]
        )
    dirs = [
        Path(r"C:\Windows\Fonts"),
        Path("/usr/share/fonts/truetype/dejavu"),
        Path("/usr/share/fonts/truetype/liberation"),
        Path("/System/Library/Fonts/Supplemental"),
    ]
    for d in dirs:
        for n in names:
            p = d / n
            if p.exists():
                try:
                    return ImageFont.truetype(str(p), size)
                except Exception:
                    pass
    return ImageFont.load_default()


F_TITLE = load_font(True, False, 17)
F_HEAD = load_font(True, False, 12)
F_SUB = load_font(False, False, 11)
F_BODY = load_font(False, False, 12)
F_BOLD = load_font(True, False, 12)
F_KPI = load_font(True, True, 16)
F_MONO = load_font(False, True, 11)
F_MONOB = load_font(True, True, 11)
F_TINY = load_font(False, True, 10)
F_PILL = load_font(True, False, 10)


def box_iou(a, b) -> float:
    ax1, ay1, ax2, ay2 = a["cx"] - 0.5 * a["w"], a["cy"] - 0.5 * a["h"], a["cx"] + 0.5 * a["w"], a["cy"] + 0.5 * a["h"]
    bx1, by1, bx2, by2 = b["cx"] - 0.5 * b["w"], b["cy"] - 0.5 * b["h"], b["cx"] + 0.5 * b["w"], b["cy"] + 0.5 * b["h"]
    inter = max(0.0, min(ax2, bx2) - max(ax1, bx1)) * max(0.0, min(ay2, by2) - max(ay1, by1))
    union = max(1e-6, a["w"] * a["h"] + b["w"] * b["h"] - inter)
    return inter / union


def interpolate_boxes(b0, b1, alpha: float):
    if alpha <= 0.001 or not b1:
        return b0
    if alpha >= 0.999:
        return b1
    used1 = [False] * len(b1)
    out = []
    for a in b0:
        best_j, best_sc = None, 0.0
        for j, b in enumerate(b1):
            if used1[j] or b["class_id"] != a["class_id"]:
                continue
            iou = box_iou(a, b)
            dist = math.hypot(a["cx"] - b["cx"], a["cy"] - b["cy"])
            if iou > 0.15 or dist < 0.10:
                sc = iou + max(0.0, 0.12 - dist)
                if sc > best_sc:
                    best_sc, best_j = sc, j
        if best_j is not None:
            used1[best_j] = True
            b = b1[best_j]
            out.append({
                "class_id": a["class_id"],
                "class_name": a["class_name"],
                "cx": a["cx"] * (1 - alpha) + b["cx"] * alpha,
                "cy": a["cy"] * (1 - alpha) + b["cy"] * alpha,
                "w": a["w"] * (1 - alpha) + b["w"] * alpha,
                "h": a["h"] * (1 - alpha) + b["h"] * alpha,
                "score": a["score"] * (1 - alpha) + b["score"] * alpha,
            })
        elif alpha < 0.65:
            out.append(a)
    for j, b in enumerate(b1):
        if not used1[j] and alpha >= 0.35:
            out.append(b)
    return out


def draw_dashed_rect(draw: ImageDraw.ImageDraw, x1: int, y1: int, x2: int, y2: int, col, width: int = 2, dash: int = 7, gap: int = 5):
    for side in ("top", "bottom", "left", "right"):
        if side in ("top", "bottom"):
            y = y1 if side == "top" else y2
            x = x1
            while x < x2:
                draw.line([(x, y), (min(x + dash, x2), y)], fill=col, width=width)
                x += dash + gap
        else:
            x = x1 if side == "left" else x2
            y = y1
            while y < y2:
                draw.line([(x, y), (x, min(y + dash, y2))], fill=col, width=width)
                y += dash + gap


def draw_corner_box(draw: ImageDraw.ImageDraw, x1: int, y1: int, x2: int, y2: int, col, corner_len: int = 12, width: int = 3):
    cl = max(6, min(corner_len, (x2 - x1) // 3, (y2 - y1) // 3))
    draw.line([(x1, y1), (x1 + cl, y1)], fill=col, width=width)
    draw.line([(x1, y1), (x1, y1 + cl)], fill=col, width=width)
    draw.line([(x2, y1), (x2 - cl, y1)], fill=col, width=width)
    draw.line([(x2, y1), (x2, y1 + cl)], fill=col, width=width)
    draw.line([(x1, y2), (x1 + cl, y2)], fill=col, width=width)
    draw.line([(x1, y2), (x1, y2 - cl)], fill=col, width=width)
    draw.line([(x2, y2), (x2 - cl, y2)], fill=col, width=width)
    draw.line([(x2, y2), (x2, y2 - cl)], fill=col, width=width)


def build_thought_text(tk: dict) -> tuple[str, str]:
    counts = [0, 0, 0]
    for b in tk["cur_boxes"]:
        if 0 <= b["class_id"] < 3:
            counts[b["class_id"]] += 1
    parts = []
    if counts[0]:
        parts.append(f"{counts[0]} vehicle{'s' if counts[0] > 1 else ''}")
    if counts[1]:
        parts.append(f"{counts[1]} cyclist{'s' if counts[1] > 1 else ''}")
    if counts[2]:
        parts.append(f"{counts[2]} pedestrian{'s' if counts[2] > 1 else ''}")
    seen = ", ".join(parts) if parts else "clear open lane"

    r = tk["cur_corridor_risk"]
    if r >= 1.0:
        assess = f"High corridor hazard (risk {r:.2f}); yielding & tracking +1.0s paths."
    elif r >= 0.50:
        assess = f"Moderate corridor traffic (risk {r:.2f}); forecasting +0.5s/+1.0s paths."
    else:
        assess = f"Forward corridor open (risk {r:.2f}); predicting +1.0s traffic flow."

    branches = sorted(tk["action_branches"], key=lambda b: -b["rl_score"])
    best, runner = branches[0], branches[1]
    line2 = (
        f"5-branch MPC picks {best['action_name']} "
        f"(risk {best['corridor_risk']:.2f}, V={best['terminal_value']:+.2f} "
        f"vs {runner['action_name']} {runner['terminal_value']:+.2f})."
    )
    return f"Tracking {seen}. {assess}", line2


def draw_small_boxes(img: Image.Image, boxes, max_b: int = 8) -> Image.Image:
    w, h = img.size
    d = ImageDraw.Draw(img)
    for b in sorted(boxes, key=lambda x: -x["score"])[:max_b]:
        col = CLS_COL.get(b["class_id"], FG)
        x1, y1 = int((b["cx"] - 0.5 * b["w"]) * w), int((b["cy"] - 0.5 * b["h"]) * h)
        x2, y2 = int((b["cx"] + 0.5 * b["w"]) * w), int((b["cy"] + 0.5 * b["h"]) * h)
        d.rectangle([x1, y1, x2, y2], outline=col, width=2)
    return img


def main():
    ap = argparse.ArgumentParser(description="Render 30s 1280x720 FOLO-Omni telemetry HUD MP4.")
    ap.add_argument("--work-dir", type=Path, default=Path("work-omni-dashcam"))
    ap.add_argument("--out", type=Path, default=None, help="Output MP4 path (default: <work-dir>/video_demo/folo_omni_dashcam_30s.mp4)")
    args = ap.parse_args()

    t0 = time.time()
    demo_dir = args.work_dir / "video_demo"
    out_mp4 = args.out or (demo_dir / "folo_omni_dashcam_30s.mp4")
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    tel = json.loads((demo_dir / "telemetry.json").read_text(encoding="utf-8"))
    fps = int(tel["video_fps"])
    clips = tel["clips"]
    params_m = tel.get("model_params", 0) / 1e6
    arch_lbl = tel.get("model_arch", "folo-omni")

    imag_dir = demo_dir / "imagined"
    imag_cache = {}
    for clip in clips:
        for tk in clip["ticks"]:
            for key in ("imag_h2_png", "imag_h4_png"):
                fn = tk[key]
                if fn not in imag_cache:
                    imag_cache[fn] = Image.open(imag_dir / fn).convert("RGB").resize((246, 152), Image.Resampling.LANCZOS)

    container = av.open(str(out_mp4), mode="w", options={"movflags": "+faststart"})
    stream = container.add_stream("libx264", rate=fps)
    stream.width, stream.height, stream.pix_fmt = W, H, "yuv420p"
    stream.options = {"crf": "18", "preset": "medium"}

    hist_risk, hist_val = [], []
    total_frames = sum(c["video_frames"] for c in clips)
    total_sec = total_frames / max(1, fps)
    num_clips = len(clips)
    global_frame = 0
    smooth_scores = smooth_risks = smooth_vals = None
    smooth_cur_risk = 0.0

    for ci, clip in enumerate(clips):
        cid = clip["clip_id"]
        ticks = clip["ticks"]
        hd_dir = demo_dir / "hd_720" / cid

        for fi in range(clip["video_frames"]):
            tick_f = fi / 5.0
            ti = min(len(ticks) - 1, int(tick_f))
            ti_next = min(len(ticks) - 1, ti + 1)
            alpha = tick_f - ti if ti < len(ticks) - 1 else 0.0
            tk, tk_next = ticks[ti], ticks[ti_next]

            if fi % 5 == 0:
                hist_risk.append(tk["cur_corridor_risk"])
                hist_val.append(tk["chosen_value"])
                if len(hist_risk) > 32:
                    hist_risk.pop(0)
                    hist_val.pop(0)

            cur_scores = [b["rl_score"] for b in tk["action_branches"]]
            cur_risks = [b["corridor_risk"] for b in tk["action_branches"]]
            cur_vals = [b["terminal_value"] for b in tk["action_branches"]]
            if smooth_scores is None:
                smooth_scores, smooth_risks, smooth_vals = list(cur_scores), list(cur_risks), list(cur_vals)
                smooth_cur_risk = tk["cur_corridor_risk"]
            else:
                lerp = 0.30
                smooth_scores = [s * (1 - lerp) + c * lerp for s, c in zip(smooth_scores, cur_scores)]
                smooth_risks = [s * (1 - lerp) + c * lerp for s, c in zip(smooth_risks, cur_risks)]
                smooth_vals = [s * (1 - lerp) + c * lerp for s, c in zip(smooth_vals, cur_vals)]
                smooth_cur_risk = smooth_cur_risk * (1 - lerp) + tk["cur_corridor_risk"] * lerp

            canvas = Image.new("RGB", (W, H), BG)
            dash = Image.open(hd_dir / f"f{fi:03d}.jpg").convert("RGBA")
            overlay = Image.new("RGBA", (VID_W, H), (0, 0, 0, 0))
            od = ImageDraw.Draw(overlay)

            # Ego safety corridor
            if smooth_cur_risk >= 1.0:
                pulse = int(42 + 22 * math.sin(global_frame * 0.45))
                corr_fill, corr_edge = (239, 68, 68, pulse), (248, 113, 113, 185)
            elif smooth_cur_risk >= 0.50:
                corr_fill, corr_edge = (245, 158, 11, 36), (251, 191, 36, 150)
            else:
                corr_fill, corr_edge = (16, 185, 129, 28), (52, 211, 153, 130)
            poly = [(185, 610), (300, 395), (420, 395), (535, 610)]
            od.polygon(poly, fill=corr_fill)
            od.line([poly[0], poly[1]], fill=corr_edge, width=2)
            od.line([poly[3], poly[2]], fill=corr_edge, width=2)
            od.line([poly[1], poly[2]], fill=corr_edge, width=1)

            cur_boxes = interpolate_boxes(tk["cur_boxes"], tk_next["cur_boxes"], alpha)
            fut2_boxes = interpolate_boxes(tk["fut_h2_boxes"], tk_next["fut_h2_boxes"], alpha)
            fut4_boxes = interpolate_boxes(tk["fut_h4_boxes"], tk_next["fut_h4_boxes"], alpha)

            for fb in sorted(fut4_boxes, key=lambda x: -x["score"])[:10]:
                col = CLS_COL.get(fb["class_id"], FG)
                draw_dashed_rect(
                    od,
                    int((fb["cx"] - 0.5 * fb["w"]) * VID_W),
                    int((fb["cy"] - 0.5 * fb["h"]) * H),
                    int((fb["cx"] + 0.5 * fb["w"]) * VID_W),
                    int((fb["cy"] + 0.5 * fb["h"]) * H),
                    (*col, 145),
                    width=2,
                    dash=6,
                    gap=5,
                )

            for cb in cur_boxes[:12]:
                col = CLS_COL.get(cb["class_id"], FG)
                c0 = (int(cb["cx"] * VID_W), int(cb["cy"] * H))
                m2 = min((b for b in fut2_boxes if b["class_id"] == cb["class_id"]), key=lambda b: math.hypot(b["cx"] - cb["cx"], b["cy"] - cb["cy"]), default=None)
                m4 = min((b for b in fut4_boxes if b["class_id"] == cb["class_id"]), key=lambda b: math.hypot(b["cx"] - cb["cx"], b["cy"] - cb["cy"]), default=None)
                pts = [c0]
                if m2 and math.hypot(m2["cx"] - cb["cx"], m2["cy"] - cb["cy"]) < 0.16:
                    pts.append((int(m2["cx"] * VID_W), int(m2["cy"] * H)))
                if m4 and math.hypot(m4["cx"] - cb["cx"], m4["cy"] - cb["cy"]) < 0.24:
                    pts.append((int(m4["cx"] * VID_W), int(m4["cy"] * H)))
                if len(pts) >= 2 and math.hypot(pts[-1][0] - pts[0][0], pts[-1][1] - pts[0][1]) >= 6:
                    od.line(pts, fill=(*col, 220), width=2)
                    ex, ey = pts[-1]
                    od.ellipse([ex - 4, ey - 4, ex + 4, ey + 4], fill=(*col, 240))

            for cb in sorted(cur_boxes, key=lambda x: -x["score"])[:12]:
                col = CLS_COL.get(cb["class_id"], FG)
                x1, y1 = int((cb["cx"] - 0.5 * cb["w"]) * VID_W), int((cb["cy"] - 0.5 * cb["h"]) * H)
                x2, y2 = int((cb["cx"] + 0.5 * cb["w"]) * VID_W), int((cb["cy"] + 0.5 * cb["h"]) * H)
                od.rectangle([x1, y1, x2, y2], fill=(*col, 24))
                draw_corner_box(od, x1, y1, x2, y2, (*col, 245), corner_len=14, width=3)
                lbl = f"{CLS_TAG.get(cb['class_id'], 'OBJ')} {int(round(cb['score'] * 100))}%"
                tw = len(lbl) * 6 + 10
                ly = max(4, y1 - 18)
                od.rounded_rectangle([x1, ly, x1 + tw, ly + 16], radius=3, fill=(*col, 225))
                od.text((x1 + 5, ly + 2), lbl, fill=(9, 12, 18, 255), font=F_PILL)

            t_sec = global_frame / fps
            od.rounded_rectangle([12, 12, 370, 42], radius=6, fill=(10, 14, 22, 200), outline=(56, 74, 102, 180), width=1)
            dot_col = (239, 68, 68, 255) if (global_frame // 10) % 2 == 0 else (248, 113, 113, 170)
            od.ellipse([22, 22, 31, 31], fill=dot_col)
            od.text((38, 19), f"LIVE  FOLO-OMNI ({params_m:.1f}M) | 00:{t_sec:04.1f} / 00:{total_sec:04.1f}", fill=(241, 245, 249, 255), font=F_MONOB)

            sc_lbl = f"UNSEEN CLIP {ci + 1}/{num_clips} · {clip['source_file']}"
            sc_w = len(sc_lbl) * 6 + 18
            od.rounded_rectangle([VID_W - sc_w - 12, 12, VID_W - 12, 42], radius=6, fill=(10, 14, 22, 200), outline=(56, 74, 102, 180), width=1)
            od.text((VID_W - sc_w - 3, 20), sc_lbl, fill=(203, 213, 225, 255), font=F_TINY)

            od.rounded_rectangle([12, H - 44, VID_W - 12, H - 12], radius=6, fill=(10, 14, 22, 205), outline=(56, 74, 102, 170), width=1)
            lx = 24
            for col, name in [(AMBER, "Vehicle"), (CYAN, "Cyclist/Moto"), (ROSE, "Pedestrian")]:
                od.rectangle([lx, H - 33, lx + 10, H - 23], fill=(*col, 240))
                od.text((lx + 15, H - 35), name, fill=(226, 232, 240, 255), font=F_SUB)
                lx += 18 + len(name) * 7 + 10
            draw_dashed_rect(od, lx + 4, H - 33, lx + 16, H - 23, (148, 163, 184, 240), width=1, dash=3, gap=2)
            od.text((lx + 21, H - 35), "+1.0s Forecast", fill=(148, 163, 184, 255), font=F_SUB)
            act_txt = f"RL PICK: {tk['chosen_action_name'].upper()}"
            aw = len(act_txt) * 7 + 16
            od.rounded_rectangle([VID_W - aw - 18, H - 39, VID_W - 18, H - 17], radius=4, fill=(34, 197, 94, 55), outline=(34, 197, 94, 210), width=1)
            od.text((VID_W - aw - 10, H - 35), act_txt, fill=(134, 239, 172, 255), font=F_PILL)

            if ci > 0 and fi < 6:
                od.rectangle([0, 0, VID_W, H], fill=(10, 14, 22, int(160 * (1.0 - fi / 6.0))))
            canvas.paste(Image.alpha_composite(dash, overlay).convert("RGB"), (0, 0))

            # Right telemetry sidebar
            d = ImageDraw.Draw(canvas)
            d.line([(SIDE_X, 0), (SIDE_X, H)], fill=BORDER, width=2)
            px, pw = SIDE_X + 14, SIDE_W - 28

            d.text((px, 12), f"FOLO-OMNI LIVE BRAIN ({params_m:.1f}M)", fill=FG, font=F_TITLE)
            d.text((px, 34), f"{arch_lbl} · Self-Perceptual Flow + FuturePyramid + TD(λ) RL", fill=MUTED, font=F_SUB)
            fps_pill = f"{1000.0 / max(1.0, tk['step_ms']):.0f} step/s · {tk['step_ms']:.1f}ms"
            d.rounded_rectangle([W - 166, 13, W - 14, 36], radius=5, fill=(22, 46, 36), outline=GREEN, width=1)
            d.text((W - 158, 18), fps_pill, fill=(134, 239, 172), font=F_MONOB)

            # Card 1: Open-loop imagination
            c1_y, c1_h = 56, 202
            d.rounded_rectangle([px, c1_y, px + pw, c1_y + c1_h], radius=8, fill=CARD, outline=BORDER, width=1)
            d.text((px + 12, c1_y + 9), "LIVE IMAGINATION (OPEN-LOOP WORLD ROLLOUT)", fill=FG, font=F_HEAD)
            b_txt = f"Simulating: {tk['chosen_action_name']}"
            d.text((px + pw - len(b_txt) * 6 - 14, c1_y + 10), b_txt, fill=CYAN, font=F_MONOB)

            im2 = draw_small_boxes(imag_cache[tk["imag_h2_png"]].copy(), tk["fut_h2_boxes"], max_b=6)
            im4 = draw_small_boxes(imag_cache[tk["imag_h4_png"]].copy(), tk["fut_h4_boxes"], max_b=6)
            ix1, ix2, iy = px + 12, px + 274, c1_y + 30
            canvas.paste(im2, (ix1, iy))
            canvas.paste(im4, (ix2, iy))
            d.rectangle([ix1, iy, ix1 + 246, iy + 152], outline=BORDER, width=1)
            d.rectangle([ix2, iy, ix2 + 246, iy + 152], outline=BORDER, width=1)
            d.rounded_rectangle([ix1 + 5, iy + 5, ix1 + 140, iy + 22], radius=3, fill=(10, 14, 22))
            d.text((ix1 + 10, iy + 7), "+0.5s IMAGINED (h=2)", fill=CYAN, font=F_TINY)
            d.rounded_rectangle([ix2 + 5, iy + 5, ix2 + 140, iy + 22], radius=3, fill=(10, 14, 22))
            d.text((ix2 + 10, iy + 7), "+1.0s IMAGINED (h=4)", fill=AMBER, font=F_TINY)
            d.text((ix1, iy + 155), f"FuturePyramid: {len(tk['fut_h2_boxes'])} anticipated objs", fill=MUTED, font=F_TINY)
            d.text((ix2, iy + 155), f"FuturePyramid: {len(tk['fut_h4_boxes'])} anticipated objs", fill=MUTED, font=F_TINY)

            # Card 2: 5 Counterfactual action branches
            c2_y, c2_h = c1_y + c1_h + 10, 162
            d.rounded_rectangle([px, c2_y, px + pw, c2_y + c2_h], radius=8, fill=CARD, outline=BORDER, width=1)
            d.text((px + 12, c2_y + 9), "COUNTERFACTUAL MPC (5 ACTIONS ROLLED OUT +1.0 s)", fill=FG, font=F_HEAD)
            p_lbl = f"Plan {tk['plan_ms']:.0f}ms"
            d.text((px + pw - len(p_lbl) * 6 - 14, c2_y + 10), p_lbl, fill=MUTED, font=F_MONO)

            s_min = min(smooth_scores) - 0.15
            s_max = max(smooth_scores) + 0.05
            s_span = max(0.35, s_max - s_min)
            chosen_id = tk["chosen_action_id"]
            for bi, br in enumerate(tk["action_branches"]):
                ry = c2_y + 31 + bi * 25
                is_best = br["action_id"] == chosen_id
                if is_best:
                    d.rounded_rectangle([px + 8, ry - 2, px + pw - 8, ry + 20], radius=4, fill=(18, 46, 33), outline=GREEN, width=1)
                    d.ellipse([px + 13, ry + 6, px + 19, ry + 12], fill=GREEN)
                    d.text((px + 24, ry + 2), br["action_name"], fill=(187, 247, 208), font=F_BOLD)
                else:
                    d.text((px + 24, ry + 2), br["action_name"], fill=MUTED, font=F_BODY)
                bx0, bx1 = px + 114, px + 314
                frac = max(0.06, min(1.0, (smooth_scores[bi] - s_min) / s_span))
                d.rounded_rectangle([bx0, ry + 4, bx1, ry + 15], radius=3, fill=CARD_ALT)
                d.rounded_rectangle([bx0, ry + 4, bx0 + int((bx1 - bx0) * frac), ry + 15], radius=3, fill=GREEN if is_best else BLUE)
                d.text((bx1 + 8, ry + 3), f"Sc {smooth_scores[bi]:+.2f} | Rk {smooth_risks[bi]:.2f} | V {smooth_vals[bi]:+.2f}", fill=FG if is_best else MUTED, font=F_TINY)

            # Card 3: World state + sparklines
            c3_y, c3_h = c2_y + c2_h + 10, 122
            d.rounded_rectangle([px, c3_y, px + pw, c3_y + c3_h], radius=8, fill=CARD, outline=BORDER, width=1)
            d.text((px + 12, c3_y + 9), "LIVE WORLD STATE & TD(λ) VALUE TELEMETRY", fill=FG, font=F_HEAD)

            nv = sum(1 for b in tk["cur_boxes"] if b["class_id"] == 0)
            nc = sum(1 for b in tk["cur_boxes"] if b["class_id"] == 1)
            np_ = sum(1 for b in tk["cur_boxes"] if b["class_id"] == 2)
            r_col = ROSE if smooth_cur_risk >= 0.95 else (AMBER if smooth_cur_risk >= 0.50 else GREEN)
            v_col = GREEN if tk["chosen_value"] >= 0.0 else ROSE
            for ki, (kl, kv, kc) in enumerate([
                ("CORRIDOR RISK", f"{smooth_cur_risk:.2f}", r_col),
                ("TD(λ) VALUE V(sH)", f"{tk['chosen_value']:+.2f}", v_col),
                ("PRED REWARD (+1s)", f"{tk['chosen_reward']:+.2f}", CYAN if tk["chosen_reward"] >= 0 else ROSE),
                ("TRACKED V/C/P", f"{nv} / {nc} / {np_}", FG),
            ]):
                kx, ky = px + 12 + (ki % 2) * 124, c3_y + 29 + (ki // 2) * 44
                d.rounded_rectangle([kx, ky, kx + 116, ky + 38], radius=5, fill=CARD_ALT, outline=BORDER, width=1)
                d.text((kx + 7, ky + 4), kl, fill=MUTED, font=F_TINY)
                d.text((kx + 7, ky + 17), kv, fill=kc, font=F_KPI)

            sx, sy, sw, sh = px + 266, c3_y + 29, 254, 82
            d.rounded_rectangle([sx, sy, sx + sw, sy + sh], radius=5, fill=CARD_ALT, outline=BORDER, width=1)
            d.text((sx + 7, sy + 4), "RISK", fill=ROSE, font=F_TINY)
            d.text((sx + 44, sy + 4), "TD(λ) V(sH)", fill=CYAN, font=F_TINY)
            d.text((sx + sw - 64, sy + 4), "8s window", fill=DIM, font=F_TINY)
            zy = sy + 18 + int((sh - 24) * 0.55)
            d.line([(sx + 6, zy), (sx + sw - 6, zy)], fill=(50, 65, 92), width=1)
            if len(hist_risk) >= 2:
                pts_r, pts_v = [], []
                for hi in range(len(hist_risk)):
                    gx = sx + 8 + int((sw - 16) * (hi / 31.0))
                    pts_r.append((gx, sy + sh - 6 - int((sh - 24) * min(1.0, hist_risk[hi] / 2.0))))
                    v_norm = max(0.0, min(1.0, (hist_val[hi] + 2.0) / 3.5))
                    pts_v.append((gx, sy + sh - 6 - int((sh - 24) * v_norm)))
                d.line(pts_r, fill=ROSE, width=2)
                d.line(pts_v, fill=CYAN, width=2)
                d.ellipse([pts_r[-1][0] - 3, pts_r[-1][1] - 3, pts_r[-1][0] + 3, pts_r[-1][1] + 3], fill=ROSE)
                d.ellipse([pts_v[-1][0] - 3, pts_v[-1][1] - 3, pts_v[-1][0] + 3, pts_v[-1][1] + 3], fill=CYAN)

            # Card 4: Natural-language model thinking
            c4_y = c3_y + c3_h + 10
            c4_h = H - c4_y - 12
            d.rounded_rectangle([px, c4_y, px + pw, c4_y + c4_h], radius=8, fill=CARD, outline=BORDER, width=1)
            d.text((px + 12, c4_y + 9), "WHAT THE MODEL IS THINKING", fill=FG, font=F_HEAD)
            if smooth_cur_risk >= 0.95:
                st_lbl, st_bg, st_fg = "HAZARD AHEAD", (68, 22, 32), ROSE
            elif smooth_cur_risk >= 0.50:
                st_lbl, st_bg, st_fg = "CAUTION", (64, 44, 14), AMBER
            else:
                st_lbl, st_bg, st_fg = "CLEAR CORRIDOR", (18, 46, 33), GREEN
            stw = len(st_lbl) * 6 + 14
            d.rounded_rectangle([px + pw - stw - 10, c4_y + 7, px + pw - 10, c4_y + 24], radius=4, fill=st_bg, outline=st_fg, width=1)
            d.text((px + pw - stw - 3, c4_y + 9), st_lbl, fill=st_fg, font=F_PILL)

            l1, l2 = build_thought_text(tk)
            y_txt = c4_y + 30
            for line in textwrap.wrap(l1, width=72)[:2]:
                d.text((px + 12, y_txt), line, fill=FG, font=F_BODY)
                y_txt += 17
            for line in textwrap.wrap(l2, width=72)[:2]:
                d.text((px + 12, y_txt), line, fill=(147, 197, 253), font=F_BODY)
                y_txt += 17

            div_y = c4_y + c4_h - 36
            d.line([(px + 12, div_y), (px + pw - 12, div_y)], fill=BORDER, width=1)
            h_ins = clip["human_meta"].get("instruction", "")
            h_short = (h_ins[:62] + "...") if len(h_ins) > 65 else h_ins
            d.text((px + 12, div_y + 6), f'Dataset Instruction: "{h_short}"', fill=MUTED, font=F_TINY)
            d.text((px + 12, div_y + 20), f"Observed Ego Optical Flow: {tk['observed_ego_action']} (spd {tk['observed_ego_speed']:.2f}) · Predictive Fusion: ON", fill=DIM, font=F_TINY)

            for packet in stream.encode(av.VideoFrame.from_image(canvas)):
                container.mux(packet)
            global_frame += 1
            if global_frame % 100 == 0 or global_frame == total_frames:
                print(f"  Rendered {global_frame}/{total_frames} frames ({time.time() - t0:.1f}s)", flush=True)

    for packet in stream.encode():
        container.mux(packet)
    container.close()
    print(f"\nFinished {total_sec:.1f}s HD video -> {out_mp4} ({out_mp4.stat().st_size / (1024 * 1024):.2f} MB, {time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
