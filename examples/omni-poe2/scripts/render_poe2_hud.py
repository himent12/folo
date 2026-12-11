#!/usr/bin/env python3
"""Render a 1280x720 @ 20 FPS H.264 PoE2 Tactical Brain HUD video from live `omni-poe2 video-infer` output.

Layout (1280x720, zero widescreen cropping so Life & Mana orbs stay fully visible):
  - Top bar (1280x44): live model & dynamic resolution title, precision, recurrent memory (`MEM <n>`)
    & RL mode badges, scenario tag, timestamp, and batched GPU MPC latency.
  - Left-top (768x432, exact 16:9): HD PoE2 gameplay with 5-class entity boxes (de-overlapped
    tag pills), pulsing hero danger ring, dashed +0.5s/+1.0s anticipated threat trajectories,
    and tactical callout banner.
  - Left-bottom (768x216): Exact current-tick Hero HP%/Mana%, Threat/Critic KPIs, per-clip
    scrolling sparklines, and natural-language "WHAT THE POE2 BOT IS THINKING & RECOMMENDING" panel.
  - Right sidebar (476x658): live +0.5s & +1.0s open-loop imagined frames with FuturePyramid
    boxes, entity class legend, and all 8 counterfactual PoE2 tactical action scores (exact numeric
    labels with smooth animated bar fills and guaranteed chosen-bar monotonicity).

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
GAME_X, GAME_Y, GAME_W, GAME_H = 12, 50, 768, 432
CONS_X, CONS_Y, CONS_W, CONS_H = 12, 492, 768, 216
SIDE_X, SIDE_Y, SIDE_W, SIDE_H = 792, 50, 476, 658

BG = (9, 11, 18)
CARD = (16, 20, 32)
CARD_ALT = (22, 28, 44)
BORDER = (44, 54, 78)
FG = (242, 245, 250)
MUTED = (148, 163, 184)
DIM = (100, 116, 139)

GOLD = (245, 198, 66)
CRIMSON = (239, 68, 68)
ORANGE = (249, 115, 22)
CYAN = (34, 211, 238)
EMERALD = (34, 197, 94)
BLUE = (59, 130, 246)
VIOLET = (168, 85, 247)

CLS_COL = {0: GOLD, 1: CRIMSON, 2: ORANGE, 3: CYAN, 4: EMERALD}
CLS_TAG = {0: "HERO", 1: "ENEMY", 2: "AOE", 3: "PROJ", 4: "LOOT"}
CLS_LABEL = [(GOLD, "Player"), (CRIMSON, "Boss/Enemy"), (ORANGE, "AoE Hazard"), (CYAN, "Projectile"), (EMERALD, "Loot")]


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
        Path("/usr/share/fonts/TTF"),
        Path("/usr/share/fonts/dejavu-sans-fonts"),
        Path("/usr/share/fonts/dejavu-sans-mono-fonts"),
        Path("/usr/share/fonts/liberation-sans"),
        Path("/usr/share/fonts/liberation-mono"),
        Path("/usr/share/fonts/liberation"),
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
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def validate_subdir_name(flag: str, name: str) -> str:
    """Validate that a subdirectory CLI flag is a single relative normal path segment."""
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
            f"invalid {flag} value {name!r}: expected a single relative directory name without path separators"
        )
    return name


def finite_float(val, default: float = 0.0) -> float:
    """Coerce `val` to a finite float, falling back to `default` for NaN, ±Inf, or invalid inputs."""
    try:
        f = float(val)
    except (TypeError, ValueError):
        return default
    return f if math.isfinite(f) else default


def clamp_unit(val, default: float = 0.0) -> float:
    """Coerce `val` to a finite float clamped to `[0.0, 1.0]`."""
    return max(0.0, min(1.0, finite_float(val, default)))


def fmt_mmss(sec: float) -> str:
    """Format seconds as `MM:SS.t` without overflowing 60 seconds."""
    sec = max(0.0, finite_float(sec, 0.0))
    total_tenths = int(round(sec * 10.0))
    whole_sec, tenths = divmod(total_tenths, 10)
    mins, rem_sec = divmod(whole_sec, 60)
    return f"{mins:02d}:{rem_sec:02d}.{tenths}"


def _parse_positive_int(val) -> int | None:
    """Parse a finite positive integer, rejecting bools, NaN/Inf, fractional floats, and <= 0."""
    if val is None or isinstance(val, bool) or type(val).__name__ == "bool_":
        return None
    if isinstance(val, int):
        return val if val > 0 else None
    if isinstance(val, float):
        if not math.isfinite(val) or not val.is_integer():
            return None
        iv = int(val)
        return iv if iv > 0 else None
    if isinstance(val, str):
        s = val.strip()
        if not s:
            return None
        try:
            iv = int(s)
        except ValueError:
            return None
        return iv if iv > 0 else None
    try:
        f = float(val)
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(f) or not f.is_integer():
        return None
    try:
        iv = int(f)
    except (TypeError, ValueError, OverflowError):
        return None
    return iv if iv > 0 else None


def format_resolution_label(tel: dict) -> str:
    """Format telemetry `resolution: [w, h]` cleanly (e.g. `256×256`, `192×192`) without hardcoded sizes."""
    res = tel.get("resolution")
    if isinstance(res, (list, tuple)) and len(res) == 2:
        rw = _parse_positive_int(res[0])
        rh = _parse_positive_int(res[1])
        if rw is not None and rh is not None:
            return f"{rw}×{rh}"
    return ""


def format_memory_badge(tel: dict) -> str:
    """Return `MEM <n>` badge text when recurrent SpatialMemory (`memory_channels > 0`) is active."""
    mem_ch = _parse_positive_int(tel.get("memory_channels", 0))
    return f"MEM {mem_ch}" if mem_ch is not None else ""


def format_header_title(tel: dict) -> str:
    """Build the top-bar model title including dynamic resolution when reported."""
    params_m = finite_float(tel.get("model_params", 0), 0.0) / 1e6
    arch_lbl = str(tel.get("model_arch") or "folo-omni").strip()
    res_lbl = format_resolution_label(tel)
    parts = [arch_lbl, f"{params_m:.1f}M"]
    if res_lbl:
        parts.append(res_lbl)
    meta_str = " · ".join(parts)
    has_badges = bool(
        str(tel.get("precision") or "").strip()
        or format_memory_badge(tel)
        or str(tel.get("rl_mode") or "").strip()
    )
    return f"FOLO-OMNI POE2 ({meta_str})" if has_badges else f"FOLO-OMNI POE2 TACTICAL BRAIN ({meta_str})"


F_TITLE = load_font(True, False, 15)
F_HEAD = load_font(True, False, 12)
F_SUB = load_font(False, False, 11)
F_BODY = load_font(False, False, 11)
F_BOLD = load_font(True, False, 11)
F_BANNER = load_font(True, False, 14)
F_KPI = load_font(True, True, 15)
F_MONO = load_font(False, True, 11)
F_MONOB = load_font(True, True, 11)
F_TINY = load_font(False, True, 10)
F_PILL = load_font(True, False, 10)


def text_width(draw: ImageDraw.ImageDraw, txt: str, font) -> int:
    bb = draw.textbbox((0, 0), txt, font=font)
    return int(bb[2] - bb[0])


def rects_overlap(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> bool:
    return not (a[2] <= b[0] or a[0] >= b[2] or a[3] <= b[1] or a[1] >= b[3])


def place_tag_pill(
    x1: int,
    y1: int,
    tw: int,
    placed_pills: list[tuple[int, int, int, int]],
    *,
    vp_w: int = GAME_W,
    vp_h: int = GAME_H,
    min_y: int = 44,
    pill_h: int = 15,
    step_y: int = 18,
) -> tuple[int, int]:
    """Place a bounding-box tag pill without colliding with previously drawn tag pills or banner."""
    px1 = max(2, min(vp_w - tw - 2, x1))
    base_y = max(min_y, min(vp_h - pill_h - 4, y1 - 17))
    ly = base_y
    if any(rects_overlap((px1, ly, px1 + tw, ly + pill_h), p) for p in placed_pills):
        for k in range(1, 14):
            cand_down = base_y + k * step_y
            if cand_down + pill_h <= vp_h - 2 and not any(
                rects_overlap((px1, cand_down, px1 + tw, cand_down + pill_h), p) for p in placed_pills
            ):
                ly = cand_down
                break
            cand_up = base_y - k * step_y
            if cand_up >= min_y and not any(
                rects_overlap((px1, cand_up, px1 + tw, cand_up + pill_h), p) for p in placed_pills
            ):
                ly = cand_up
                break
    placed_pills.append((px1, ly, px1 + tw, ly + pill_h))
    return px1, ly


def compute_bar_display_scores(
    anim_scores: list[float],
    exact_scores: list[float],
    chosen_bi: int,
) -> list[float]:
    """Return finite display bar values ensuring the chosen action's bar is never shorter than a lower-scoring action."""
    clean_exact = [finite_float(v, 0.0) for v in exact_scores]
    if not clean_exact:
        return []
    if len(anim_scores) != len(clean_exact):
        bar_scores = list(clean_exact)
    else:
        bar_scores = [finite_float(a, e) for a, e in zip(anim_scores, clean_exact)]
    if 0 <= chosen_bi < len(bar_scores):
        chosen_exact = clean_exact[chosen_bi]
        lower_vals = [
            bar_scores[i] for i in range(len(bar_scores)) if i != chosen_bi and clean_exact[i] <= chosen_exact
        ]
        if lower_vals:
            max_lower = max(lower_vals)
            if bar_scores[chosen_bi] < max_lower:
                bar_scores[chosen_bi] = max(max_lower, chosen_exact)
    return bar_scores


def append_tick_history(
    ti: int,
    prev_ti: int,
    exact_hp: float,
    exact_risk: float,
    exact_val: float,
    hist_hp: list[float],
    hist_risk: list[float],
    hist_val: list[float],
    max_len: int = 36,
) -> int:
    """Append sanitized per-tick telemetry only when `ti != prev_ti` (avoids duplicating trailing ticks)."""
    if ti == prev_ti:
        return prev_ti
    hist_hp.append(clamp_unit(exact_hp, 0.0))
    hist_risk.append(max(0.0, finite_float(exact_risk, 0.0)))
    hist_val.append(finite_float(exact_val, 0.0))
    if len(hist_risk) > max_len:
        hist_hp.pop(0)
        hist_risk.pop(0)
        hist_val.pop(0)
    return ti


def build_sparkline_points(
    hist_hp: list[float],
    hist_risk: list[float],
    hist_val: list[float],
    num_ticks: int,
    sx: int,
    sy: int,
    sw: int,
    sh: int,
) -> tuple[list[tuple[int, int]], list[tuple[int, int]], list[tuple[int, int]]]:
    """Compute strictly in-bounds `(x, y)` polylines for HP%, Threat Risk, and Critic V(sH)."""
    n = min(len(hist_hp), len(hist_risk), len(hist_val))
    if n < 2:
        return [], [], []
    denom = max(1.0, float(max(n - 1, min(35, max(1, num_ticks - 1)))))
    pts_hp: list[tuple[int, int]] = []
    pts_r: list[tuple[int, int]] = []
    pts_v: list[tuple[int, int]] = []
    for hi in range(n):
        x_frac = max(0.0, min(1.0, hi / denom))
        gx = sx + 8 + int((sw - 16) * x_frac)
        hp_n = clamp_unit(hist_hp[hi], 0.0)
        risk_n = max(0.0, min(1.0, finite_float(hist_risk[hi], 0.0) / 2.2))
        val_n = max(0.0, min(1.0, (finite_float(hist_val[hi], 0.0) + 2.0) / 4.0))
        pts_hp.append((gx, sy + sh - 6 - int((sh - 24) * hp_n)))
        pts_r.append((gx, sy + sh - 6 - int((sh - 24) * risk_n)))
        pts_v.append((gx, sy + sh - 6 - int((sh - 24) * val_n)))
    return pts_hp, pts_r, pts_v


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
    cl = max(5, min(corner_len, (x2 - x1) // 3, (y2 - y1) // 3))
    draw.line([(x1, y1), (x1 + cl, y1)], fill=col, width=width)
    draw.line([(x1, y1), (x1, y1 + cl)], fill=col, width=width)
    draw.line([(x2, y1), (x2 - cl, y1)], fill=col, width=width)
    draw.line([(x2, y1), (x2, y1 + cl)], fill=col, width=width)
    draw.line([(x1, y2), (x1 + cl, y2)], fill=col, width=width)
    draw.line([(x1, y2), (x1, y2 - cl)], fill=col, width=width)
    draw.line([(x2, y2), (x2 - cl, y2)], fill=col, width=width)
    draw.line([(x2, y2), (x2, y2 - cl)], fill=col, width=width)


def draw_small_boxes(img: Image.Image, boxes, max_b: int = 8) -> Image.Image:
    w, h = img.size
    d = ImageDraw.Draw(img)
    for b in sorted(boxes, key=lambda x: -x["score"])[:max_b]:
        col = CLS_COL.get(b["class_id"], FG)
        x1, y1 = int((b["cx"] - 0.5 * b["w"]) * w), int((b["cy"] - 0.5 * b["h"]) * h)
        x2, y2 = int((b["cx"] + 0.5 * b["w"]) * w), int((b["cy"] + 0.5 * b["h"]) * h)
        d.rectangle([x1, y1, x2, y2], outline=col, width=2)
    return img


def build_thought_lines(tk: dict) -> tuple[str, str]:
    counts = [0] * 5
    for b in tk["cur_boxes"]:
        cid = int(b["class_id"])
        if 0 <= cid < 5:
            counts[cid] += 1
    parts = []
    if counts[1]:
        parts.append(f"{counts[1]} {'enemy' if counts[1] == 1 else 'enemies'}")
    if counts[2]:
        parts.append(f"{counts[2]} AoE {'zone' if counts[2] == 1 else 'zones'}")
    if counts[3]:
        parts.append(f"{counts[3]} {'projectile' if counts[3] == 1 else 'projectiles'}")
    if counts[4]:
        parts.append(f"{counts[4]} loot")
    seen = ", ".join(parts) if parts else "clear arena space"

    hp = clamp_unit(tk.get("hp_pct", 0.85), 0.85) * 100.0
    r = max(0.0, finite_float(tk.get("cur_threat_risk", 0.0), 0.0))
    if hp < 38.0:
        assess = f"HP critical ({hp:.0f}%); prioritize Life Flask & defensive disengage."
    elif r >= 1.0:
        assess = f"Lethal threat near hero (risk {r:.2f}); evading telegraphed impact."
    elif r >= 0.45:
        assess = f"Active pressure (risk {r:.2f}); tracking +0.5s/+1.0s threat paths."
    else:
        assess = f"Hero HP {hp:.0f}% & low danger (risk {r:.2f}); holding DPS window."

    chosen_id = int(tk.get("chosen_action_id", 0))
    branches = tk.get("action_branches") or []
    if not branches:
        act_name = str(tk.get("chosen_action_name") or "Hold/Attack")
        val = finite_float(tk.get("chosen_value", 0.0), 0.0)
        return f"Tracking {seen}. {assess}", f"8-action GPU MPC recommends {act_name} (V={val:+.2f})."
    best = next(
        (b for b in branches if int(b["action_id"]) == chosen_id),
        max(branches, key=lambda b: finite_float(b.get("rl_score"), -1e30)),
    )
    others = [b for b in branches if int(b["action_id"]) != int(best["action_id"])]
    runner = max(others, key=lambda b: finite_float(b.get("rl_score"), -1e30)) if others else best
    best_sc = finite_float(best.get("rl_score", 0.0), 0.0)
    best_rk = max(0.0, finite_float(best.get("threat_risk", 0.0), 0.0))
    best_v = finite_float(best.get("terminal_value", 0.0), 0.0)
    run_sc = finite_float(runner.get("rl_score", 0.0), 0.0)
    l2 = (
        f"8-action GPU MPC recommends {best['action_name']} "
        f"(Score {best_sc:+.2f}, Risk {best_rk:.2f}, V={best_v:+.2f} "
        f"vs {runner['action_name']} {run_sc:+.2f})."
    )
    return f"Tracking {seen}. {assess}", l2


def main():
    ap = argparse.ArgumentParser(description="Render 1280x720 @ 20 FPS FOLO-Omni PoE2 Tactical HUD MP4.")
    ap.add_argument("--work-dir", type=Path, default=Path("work-omni-poe2"))
    ap.add_argument(
        "--demo-subdir",
        default="video_demo",
        help="Subdirectory under --work-dir holding telemetry.json & imagined/ (default: video_demo)",
    )
    ap.add_argument("--out", type=Path, default=None, help="Output MP4 path")
    args = ap.parse_args()
    try:
        demo_subdir = validate_subdir_name("--demo-subdir", args.demo_subdir)
    except ValueError as exc:
        ap.error(str(exc))

    t0 = time.time()
    demo_dir = args.work_dir / demo_subdir
    fallback_hd_root = args.work_dir / "video_demo" / "hd_720"
    hd_root = (demo_dir / "hd_720") if (demo_dir / "hd_720").is_dir() else fallback_hd_root
    out_mp4 = args.out or (demo_dir / "folo_omni_poe2_demo.mp4")
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    tel = json.loads((demo_dir / "telemetry.json").read_text(encoding="utf-8"))
    fps = max(1, int(tel["video_fps"]))
    clips = tel["clips"]
    title_txt = format_header_title(tel)
    precision_badge = str(tel.get("precision") or "").strip().upper()
    mem_badge = format_memory_badge(tel)
    rl_mode_badge = str(tel.get("rl_mode") or "").strip()
    prior_mode_raw = str(tel.get("prior_mode") or "").strip()
    prior_tag = (
        "FP-Reuse"
        if prior_mode_raw == "future_pyramid_reuse"
        else ("FullEnc" if prior_mode_raw == "full_encode" else "")
    )

    imag_dir = demo_dir / "imagined"
    imag_cache = {}
    for clip in clips:
        for tk in clip["ticks"]:
            for key in ("imag_h2_png", "imag_h4_png"):
                fn = tk[key]
                if fn not in imag_cache:
                    imag_cache[fn] = Image.open(imag_dir / fn).convert("RGB").resize((220, 124), Image.Resampling.LANCZOS)

    total_frames = sum(c["video_frames"] for c in clips)
    total_sec = total_frames / fps
    num_clips = len(clips)
    global_frame = 0

    with av.open(str(out_mp4), mode="w", options={"movflags": "+faststart"}) as container:
        stream = container.add_stream("libx264", rate=fps)
        stream.width, stream.height, stream.pix_fmt = W, H, "yuv420p"
        stream.options = {"crf": "18", "preset": "medium"}

        for ci, clip in enumerate(clips):
            cid = clip["clip_id"]
            ticks = clip["ticks"]
            if not ticks:
                continue
            hd_dir = hd_root / cid
            ratio = max(1, clip["video_frames"] // max(1, len(ticks)))

            # Reset sparkline history & animation-only bar fills cleanly at every clip boundary.
            hist_hp: list[float] = []
            hist_risk: list[float] = []
            hist_val: list[float] = []
            prev_ti = -1
            anim_scores: list[float] | None = None
            anim_hp = 0.85
            anim_mana = 0.80

            for fi in range(clip["video_frames"]):
                ti = min(len(ticks) - 1, fi // ratio)
                tk = ticks[ti]

                exact_hp = clamp_unit(tk.get("hp_pct", 0.85), 0.85)
                exact_mana = clamp_unit(tk.get("mana_pct", 0.80), 0.80)
                exact_risk = max(0.0, finite_float(tk.get("cur_threat_risk", 0.0), 0.0))
                exact_val = finite_float(tk.get("chosen_value", 0.0), 0.0)
                exact_rew = finite_float(tk.get("chosen_reward", 0.0), 0.0)
                branches = tk.get("action_branches") or []
                cur_scores = [finite_float(b.get("rl_score", 0.0), 0.0) for b in branches]
                cur_risks = [max(0.0, finite_float(b.get("threat_risk", 0.0), 0.0)) for b in branches]
                cur_vals = [finite_float(b.get("terminal_value", 0.0), 0.0) for b in branches]

                if fi == 0:
                    hist_hp.clear()
                    hist_risk.clear()
                    hist_val.clear()
                    prev_ti = -1
                    anim_scores = list(cur_scores)
                    anim_hp = exact_hp
                    anim_mana = exact_mana
                else:
                    # Smooth ONLY visual bar-fill width animation (lerp=0.55); all numeric text stays exact!
                    lerp = 0.55
                    if anim_scores is None or len(anim_scores) != len(cur_scores):
                        anim_scores = list(cur_scores)
                    else:
                        anim_scores = [finite_float(s, c) * (1.0 - lerp) + c * lerp for s, c in zip(anim_scores, cur_scores)]
                    anim_hp = finite_float(anim_hp, exact_hp) * (1.0 - lerp) + exact_hp * lerp
                    anim_mana = finite_float(anim_mana, exact_mana) * (1.0 - lerp) + exact_mana * lerp

                prev_ti = append_tick_history(
                    ti, prev_ti, exact_hp, exact_risk, exact_val, hist_hp, hist_risk, hist_val
                )

                canvas = Image.new("RGB", (W, H), BG)
                d = ImageDraw.Draw(canvas)

                # ---- Top Global Header Bar (measured widths for zero overlap) ----
                d.rectangle([0, 0, W, 42], fill=(12, 16, 26))
                d.line([(0, 42), (W, 42)], fill=BORDER, width=1)
                dot_col = CRIMSON if (global_frame // 10) % 2 == 0 else (248, 113, 113)
                d.ellipse([12, 15, 23, 26], fill=dot_col)
                t_sec = global_frame / fps

                # Right-aligned status pills first so left badges never collide with them.
                batched_ms = finite_float(tk.get("batched_step_ms", 0.0), 0.0)
                plan_ms = finite_float(tk.get("plan_ms", 0.0), 0.0)
                spd_txt = f"8-ACT {batched_ms:.1f}ms | PLAN {plan_ms:.0f}ms"
                spd_w = text_width(d, spd_txt, F_TINY) + 18
                x_spd = W - 12 - spd_w
                d.rounded_rectangle([x_spd, 9, W - 12, 33], radius=5, fill=(18, 46, 33), outline=EMERALD, width=1)
                d.text((x_spd + 9, 15), spd_txt, fill=(134, 239, 172), font=F_TINY)

                time_txt = f"{fmt_mmss(t_sec)} / {fmt_mmss(total_sec)}"
                time_w = text_width(d, time_txt, F_MONOB)
                x_time = x_spd - time_w - 12
                d.text((x_time, 14), time_txt, fill=MUTED, font=F_MONOB)

                scen = (clip.get("scenario") or cid).replace("_", " ").upper()
                clip_txt = f"CLIP {ci + 1}/{num_clips} · {scen[:20]}"
                clip_w = text_width(d, clip_txt, F_MONOB) + 18
                x_clip = x_time - clip_w - 12
                d.rounded_rectangle([x_clip, 9, x_clip + clip_w, 33], radius=5, fill=CARD_ALT, outline=BORDER, width=1)
                d.text((x_clip + 9, 14), clip_txt, fill=GOLD, font=F_MONOB)

                # Left title + optional precision, memory_channels & rl_mode badges
                d.text((30, 12), title_txt, fill=FG, font=F_TITLE)
                bx = 30 + text_width(d, title_txt, F_TITLE) + 10
                if precision_badge:
                    pw = text_width(d, precision_badge, F_TINY) + 14
                    if bx + pw + 6 < x_clip:
                        d.rounded_rectangle([bx, 10, bx + pw, 32], radius=5, fill=(14, 42, 58), outline=CYAN, width=1)
                        d.text((bx + 7, 15), precision_badge, fill=(165, 243, 252), font=F_TINY)
                        bx += pw + 6
                if mem_badge:
                    mw = text_width(d, mem_badge, F_TINY) + 14
                    if bx + mw + 6 < x_clip:
                        d.rounded_rectangle([bx, 10, bx + mw, 32], radius=5, fill=(54, 38, 12), outline=GOLD, width=1)
                        d.text((bx + 7, 15), mem_badge, fill=(254, 240, 138), font=F_TINY)
                        bx += mw + 6
                if rl_mode_badge:
                    badge_txt = rl_mode_badge
                    avail_w = x_clip - bx - 8
                    if avail_w >= 64:
                        while len(badge_txt) > 8 and text_width(d, badge_txt, F_TINY) + 14 > avail_w:
                            badge_txt = badge_txt[:-2] + "…"
                        rw = text_width(d, badge_txt, F_TINY) + 14
                        if rw <= avail_w:
                            d.rounded_rectangle([bx, 10, bx + rw, 32], radius=5, fill=(44, 24, 68), outline=VIOLET, width=1)
                            d.text((bx + 7, 15), badge_txt, fill=(233, 213, 255), font=F_TINY)

                # ---- Left-Top 16:9 HD PoE2 Gameplay Viewport ----
                game_img = Image.open(hd_dir / f"f{fi:03d}.jpg").convert("RGBA").resize((GAME_W, GAME_H), Image.Resampling.LANCZOS)
                ov = Image.new("RGBA", (GAME_W, GAME_H), (0, 0, 0, 0))
                od = ImageDraw.Draw(ov)

                # Pulsing Hero Danger Zone Ring around screen-center hero (0.50, 0.46) using EXACT tick vitals
                hx, hy = int(0.50 * GAME_W), int(0.46 * GAME_H)
                rx, ry = 88, 62
                if exact_risk >= 0.95 or exact_hp < 0.35:
                    pulse = int(42 + 24 * math.sin(global_frame * 0.5))
                    od.ellipse([hx - rx, hy - ry, hx + rx, hy + ry], fill=(239, 68, 68, pulse), outline=(248, 113, 113, 210), width=3)
                elif exact_risk >= 0.45:
                    od.ellipse([hx - rx, hy - ry, hx + rx, hy + ry], fill=(245, 158, 11, 26), outline=(251, 191, 36, 170), width=2)
                else:
                    od.ellipse([hx - rx, hy - ry, hx + rx, hy + ry], fill=(34, 197, 94, 16), outline=(52, 211, 153, 115), width=2)

                cur_boxes = tk["cur_boxes"]
                fut2_boxes = tk["fut_h2_boxes"]
                fut4_boxes = tk["fut_h4_boxes"]

                # Dashed +1.0s anticipated threat boxes
                for fb in sorted(fut4_boxes, key=lambda x: -x["score"])[:10]:
                    col = CLS_COL.get(fb["class_id"], FG)
                    draw_dashed_rect(
                        od,
                        int((fb["cx"] - 0.5 * fb["w"]) * GAME_W),
                        int((fb["cy"] - 0.5 * fb["h"]) * GAME_H),
                        int((fb["cx"] + 0.5 * fb["w"]) * GAME_W),
                        int((fb["cy"] + 0.5 * fb["h"]) * GAME_H),
                        (*col, 145),
                        width=2,
                        dash=6,
                        gap=5,
                    )

                # Motion trajectory arrows (current -> +0.5s -> +1.0s)
                for cb in cur_boxes[:12]:
                    if cb["class_id"] == 0:
                        continue
                    col = CLS_COL.get(cb["class_id"], FG)
                    c0 = (int(cb["cx"] * GAME_W), int(cb["cy"] * GAME_H))
                    m2 = min((b for b in fut2_boxes if b["class_id"] == cb["class_id"]), key=lambda b: math.hypot(b["cx"] - cb["cx"], b["cy"] - cb["cy"]), default=None)
                    m4 = min((b for b in fut4_boxes if b["class_id"] == cb["class_id"]), key=lambda b: math.hypot(b["cx"] - cb["cx"], b["cy"] - cb["cy"]), default=None)
                    pts = [c0]
                    if m2 and math.hypot(m2["cx"] - cb["cx"], m2["cy"] - cb["cy"]) < 0.20:
                        pts.append((int(m2["cx"] * GAME_W), int(m2["cy"] * GAME_H)))
                    if m4 and math.hypot(m4["cx"] - cb["cx"], m4["cy"] - cb["cy"]) < 0.28:
                        pts.append((int(m4["cx"] * GAME_W), int(m4["cy"] * GAME_H)))
                    if len(pts) >= 2 and math.hypot(pts[-1][0] - pts[0][0], pts[-1][1] - pts[0][1]) >= 6:
                        od.line(pts, fill=(*col, 225), width=2)
                        ex, ey = pts[-1]
                        od.ellipse([ex - 4, ey - 4, ex + 4, ey + 4], fill=(*col, 245))

                # Current detections with crisp corner brackets & de-overlapped tag pills
                placed_pills: list[tuple[int, int, int, int]] = [(0, 0, GAME_W, 42)]  # Reserve banner band
                for cb in sorted(cur_boxes, key=lambda x: -x["score"])[:14]:
                    col = CLS_COL.get(cb["class_id"], FG)
                    x1, y1 = int((cb["cx"] - 0.5 * cb["w"]) * GAME_W), int((cb["cy"] - 0.5 * cb["h"]) * GAME_H)
                    x2, y2 = int((cb["cx"] + 0.5 * cb["w"]) * GAME_W), int((cb["cy"] + 0.5 * cb["h"]) * GAME_H)
                    fill_alpha = 52 if cb["class_id"] == 2 else 22
                    od.rectangle([x1, y1, x2, y2], fill=(*col, fill_alpha))
                    draw_corner_box(od, x1, y1, x2, y2, (*col, 245), corner_len=12, width=3)
                    lbl = f"{CLS_TAG.get(cb['class_id'], 'OBJ')} {int(round(cb['score'] * 100))}%"
                    tw = text_width(od, lbl, F_PILL) + 10
                    px1, ly = place_tag_pill(x1, y1, tw, placed_pills)
                    od.rounded_rectangle([px1, ly, px1 + tw, ly + 15], radius=3, fill=(*col, 230))
                    od.text((px1 + 5, ly + 1), lbl, fill=(9, 11, 18, 255), font=F_PILL)

                # Prominent Tactical Callout Banner at top-center of gameplay frame
                banner = tk.get("callout_banner") or f"RECOMMEND: {tk['chosen_action_name'].upper()}"
                cid_act = int(tk["chosen_action_id"])
                if cid_act == 7 or exact_hp < 0.35:
                    b_bg, b_fg = (120, 20, 32, 225), (254, 202, 202, 255)
                elif cid_act == 5 or exact_risk >= 0.85:
                    b_bg, b_fg = (124, 45, 18, 225), (254, 215, 170, 255)
                elif cid_act == 6:
                    b_bg, b_fg = (30, 58, 138, 225), (191, 219, 254, 255)
                else:
                    b_bg, b_fg = (15, 45, 34, 215), (167, 243, 208, 255)
                bb = od.textbbox((0, 0), banner, font=F_BANNER)
                tw_b = bb[2] - bb[0]
                bw = min(GAME_W - 28, tw_b + 32)
                bx0 = (GAME_W - bw) // 2
                od.rounded_rectangle([bx0, 10, bx0 + bw, 38], radius=6, fill=b_bg, outline=b_fg, width=2)
                od.text((bx0 + (bw - tw_b) // 2, 15), banner, fill=b_fg, font=F_BANNER)

                if ci > 0 and fi < 6:
                    od.rectangle([0, 0, GAME_W, GAME_H], fill=(9, 11, 18, int(170 * (1.0 - fi / 6.0))))
                canvas.paste(Image.alpha_composite(game_img, ov).convert("RGB"), (GAME_X, GAME_Y))
                d.rectangle([GAME_X, GAME_Y, GAME_X + GAME_W, GAME_Y + GAME_H], outline=BORDER, width=1)

                # ---- Left-Bottom Console (Vitals + Sparklines | Model Thinking) ----
                d.rounded_rectangle([CONS_X, CONS_Y, CONS_X + CONS_W, CONS_Y + CONS_H], radius=8, fill=CARD, outline=BORDER, width=1)
                mid_x = CONS_X + 356
                d.line([(mid_x, CONS_Y + 10), (mid_x, CONS_Y + CONS_H - 10)], fill=BORDER, width=1)

                # Left half: Exact HP / Mana labels + animated bar fills + per-clip Sparklines
                d.text((CONS_X + 12, CONS_Y + 8), "HERO VITALS & THREAT TELEMETRY", fill=FG, font=F_HEAD)
                bar_x, bar_w = CONS_X + 12, 158
                d.text((bar_x, CONS_Y + 28), f"LIFE ORB  {exact_hp * 100:4.0f}%", fill=(252, 165, 165), font=F_MONOB)
                d.rounded_rectangle([bar_x, CONS_Y + 44, bar_x + bar_w, CONS_Y + 58], radius=4, fill=(45, 16, 20), outline=CRIMSON, width=1)
                d.rounded_rectangle([bar_x + 1, CONS_Y + 45, bar_x + 1 + int((bar_w - 2) * max(0.02, min(1.0, anim_hp))), CONS_Y + 57], radius=3, fill=CRIMSON)

                mx = bar_x + 172
                d.text((mx, CONS_Y + 28), f"MANA ORB  {exact_mana * 100:4.0f}%", fill=(147, 197, 253), font=F_MONOB)
                d.rounded_rectangle([mx, CONS_Y + 44, mx + bar_w, CONS_Y + 58], radius=4, fill=(16, 28, 56), outline=BLUE, width=1)
                d.rounded_rectangle([mx + 1, CONS_Y + 45, mx + 1 + int((bar_w - 2) * max(0.02, min(1.0, anim_mana))), CONS_Y + 57], radius=3, fill=BLUE)

                # Mini KPI pills (EXACT current-tick values!)
                r_col = CRIMSON if exact_risk >= 0.95 else (ORANGE if exact_risk >= 0.45 else EMERALD)
                v_col = EMERALD if exact_val >= 0.0 else CRIMSON
                for ki, (kl, kv, kc) in enumerate([
                    ("THREAT", f"{exact_risk:.2f}", r_col),
                    ("CRITIC V(sH)", f"{exact_val:+.2f}", v_col),
                    ("PRED REW", f"{exact_rew:+.2f}", CYAN if exact_rew >= 0.0 else CRIMSON),
                ]):
                    kx = CONS_X + 12 + ki * 112
                    ky = CONS_Y + 66
                    d.rounded_rectangle([kx, ky, kx + 104, ky + 38], radius=5, fill=CARD_ALT, outline=BORDER, width=1)
                    d.text((kx + 6, ky + 3), kl, fill=MUTED, font=F_TINY)
                    d.text((kx + 6, ky + 17), kv, fill=kc, font=F_KPI)

                # Scrolling sparkline (per-clip reset so clips never bleed into each other)
                sx, sy, sw, sh = CONS_X + 12, CONS_Y + 112, 330, 92
                d.rounded_rectangle([sx, sy, sx + sw, sy + sh], radius=5, fill=CARD_ALT, outline=BORDER, width=1)
                d.text((sx + 7, sy + 4), "HP%", fill=CRIMSON, font=F_TINY)
                d.text((sx + 38, sy + 4), "THREAT", fill=ORANGE, font=F_TINY)
                d.text((sx + 88, sy + 4), "CRITIC V(sH)", fill=CYAN, font=F_TINY)
                d.text((sx + sw - 64, sy + 4), "clip window", fill=DIM, font=F_TINY)
                pts_hp, pts_r, pts_v = build_sparkline_points(
                    hist_hp, hist_risk, hist_val, len(ticks), sx, sy, sw, sh
                )
                if len(pts_r) >= 2:
                    d.line(pts_hp, fill=CRIMSON, width=2)
                    d.line(pts_r, fill=ORANGE, width=2)
                    d.line(pts_v, fill=CYAN, width=2)

                # Right half of Console: Natural-language Bot Thinking & Recommendations
                tx = mid_x + 14
                d.text((tx, CONS_Y + 8), "WHAT THE POE2 BOT IS THINKING & RECOMMENDING", fill=FG, font=F_HEAD)
                l1, l2 = build_thought_lines(tk)
                yt = CONS_Y + 32
                for ln in textwrap.wrap(l1, width=56)[:3]:
                    d.text((tx, yt), ln, fill=FG, font=F_BODY)
                    yt += 17
                yt += 4
                for ln in textwrap.wrap(l2, width=56)[:3]:
                    d.text((tx, yt), ln, fill=(147, 197, 253), font=F_BODY)
                    yt += 17

                div_y = CONS_Y + CONS_H - 42
                d.line([(tx, div_y), (CONS_X + CONS_W - 14, div_y)], fill=BORDER, width=1)
                obs_spd = finite_float(tk.get("observed_flow_speed", 0.0), 0.0)
                det_ms = finite_float(tk.get("detect_ms", 0.0), 0.0)
                d.text((tx, div_y + 6), f"Observed Player Action (HUD+Flow): {tk['observed_action']} (spd {obs_spd:.2f})", fill=MUTED, font=F_TINY)
                prior_suffix = f" · {prior_tag}" if prior_tag else ""
                d.text(
                    (tx, div_y + 21),
                    f"Detect {det_ms:.1f}ms · Fusion ON{prior_suffix} · FuturePyr {len(fut2_boxes)}@+0.5s, {len(fut4_boxes)}@+1.0s",
                    fill=DIM,
                    font=F_TINY,
                )

                # ---- Right Sidebar ----
                # Card 1: Open-loop Imagination (+0.5s & +1.0s)
                c1_y, c1_h = SIDE_Y, 224
                d.rounded_rectangle([SIDE_X, c1_y, SIDE_X + SIDE_W, c1_y + c1_h], radius=8, fill=CARD, outline=BORDER, width=1)
                d.text((SIDE_X + 12, c1_y + 8), "OPEN-LOOP IMAGINATION (+0.5s / +1.0s)", fill=FG, font=F_HEAD)
                sim_lbl = f"Sim: {tk['chosen_action_name']}"
                d.text((SIDE_X + SIDE_W - text_width(d, sim_lbl, F_MONOB) - 12, c1_y + 9), sim_lbl, fill=CYAN, font=F_MONOB)

                im2 = draw_small_boxes(imag_cache[tk["imag_h2_png"]].copy(), fut2_boxes, max_b=7)
                im4 = draw_small_boxes(imag_cache[tk["imag_h4_png"]].copy(), fut4_boxes, max_b=7)
                ix1, ix2, iy = SIDE_X + 12, SIDE_X + 244, c1_y + 30
                canvas.paste(im2, (ix1, iy))
                canvas.paste(im4, (ix2, iy))
                d.rectangle([ix1, iy, ix1 + 220, iy + 124], outline=BORDER, width=1)
                d.rectangle([ix2, iy, ix2 + 220, iy + 124], outline=BORDER, width=1)
                d.rounded_rectangle([ix1 + 4, iy + 4, ix1 + 128, iy + 20], radius=3, fill=(10, 14, 22))
                d.text((ix1 + 8, iy + 6), "+0.5s IMAGINED (h=2)", fill=CYAN, font=F_TINY)
                d.rounded_rectangle([ix2 + 4, iy + 4, ix2 + 128, iy + 20], radius=3, fill=(10, 14, 22))
                d.text((ix2 + 8, iy + 6), "+1.0s IMAGINED (h=4)", fill=GOLD, font=F_TINY)

                # Class Legend strip inside Card 1 bottom
                ly_leg = iy + 134
                lx = SIDE_X + 14
                for col, name in CLS_LABEL:
                    d.rectangle([lx, ly_leg + 2, lx + 9, ly_leg + 11], fill=col)
                    d.text((lx + 13, ly_leg), name, fill=MUTED, font=F_TINY)
                    lx += 18 + text_width(d, name, F_TINY) + 10
                d.text((SIDE_X + 14, ly_leg + 22), "Dashed boxes = +1.0s FuturePyramid forecast · Arrows = predicted motion", fill=DIM, font=F_TINY)

                # Card 2: All 8 Counterfactual Tactical Actions
                c2_y = c1_y + c1_h + 10
                c2_h = SIDE_Y + SIDE_H - c2_y
                d.rounded_rectangle([SIDE_X, c2_y, SIDE_X + SIDE_W, c2_y + c2_h], radius=8, fill=CARD, outline=BORDER, width=1)
                d.text((SIDE_X + 12, c2_y + 9), "COUNTERFACTUAL GPU MPC (ALL 8 POE2 ACTIONS +1.0s)", fill=FG, font=F_HEAD)

                chosen_id = int(tk.get("chosen_action_id", 0))
                if branches:
                    chosen_bi = next(
                        (i for i, br in enumerate(branches) if int(br["action_id"]) == chosen_id),
                        0,
                    )
                    bar_scores = compute_bar_display_scores(anim_scores or [], cur_scores, chosen_bi)
                    s_min = min(bar_scores) - 0.15
                    s_max = max(bar_scores) + 0.05
                    s_span = max(0.35, s_max - s_min)
                    row_h = 46
                    for bi, br in enumerate(branches):
                        ry = c2_y + 34 + bi * row_h
                        is_best = int(br["action_id"]) == chosen_id
                        if is_best:
                            d.rounded_rectangle([SIDE_X + 8, ry - 2, SIDE_X + SIDE_W - 8, ry + row_h - 6], radius=6, fill=(18, 46, 33), outline=EMERALD, width=1)
                            d.ellipse([SIDE_X + 15, ry + 7, SIDE_X + 22, ry + 14], fill=EMERALD)
                            d.text((SIDE_X + 28, ry + 3), br["action_name"], fill=(187, 247, 208), font=F_BOLD)
                        else:
                            d.rounded_rectangle([SIDE_X + 8, ry - 2, SIDE_X + SIDE_W - 8, ry + row_h - 6], radius=5, fill=CARD_ALT, outline=(32, 42, 62), width=1)
                            d.text((SIDE_X + 18, ry + 3), br["action_name"], fill=MUTED, font=F_BODY)

                        # Always print EXACT current-tick numeric values (100% consistent with banner & narrative).
                        stat_s = f"Sc {cur_scores[bi]:+.2f} | Rk {cur_risks[bi]:.2f} | V {cur_vals[bi]:+.2f}"
                        d.text((SIDE_X + SIDE_W - text_width(d, stat_s, F_TINY) - 14, ry + 4), stat_s, fill=FG if is_best else MUTED, font=F_TINY)

                        bx0, bx1 = SIDE_X + 18, SIDE_X + SIDE_W - 18
                        frac = max(0.05, min(1.0, finite_float((bar_scores[bi] - s_min) / s_span, 0.05)))
                        bar_col = EMERALD if is_best else (ORANGE if bi == 5 else (VIOLET if bi == 6 else (CRIMSON if bi == 7 else BLUE)))
                        d.rounded_rectangle([bx0, ry + 23, bx1, ry + 33], radius=3, fill=(12, 16, 26))
                        d.rounded_rectangle([bx0, ry + 23, bx0 + int((bx1 - bx0) * frac), ry + 33], radius=3, fill=bar_col)
                else:
                    d.text((SIDE_X + 18, c2_y + 42), "No counterfactual action branches reported.", fill=MUTED, font=F_BODY)

                for packet in stream.encode(av.VideoFrame.from_image(canvas)):
                    container.mux(packet)
                global_frame += 1
                if global_frame % 100 == 0 or global_frame == total_frames:
                    print(f"  Rendered {global_frame}/{total_frames} frames ({time.time() - t0:.1f}s)", flush=True)

        for packet in stream.encode():
            container.mux(packet)
    print(f"\nFinished {total_sec:.1f}s HD PoE2 Tactical HUD video -> {out_mp4} ({out_mp4.stat().st_size / (1024 * 1024):.2f} MB, {time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
