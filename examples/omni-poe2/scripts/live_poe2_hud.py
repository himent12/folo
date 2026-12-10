#!/usr/bin/env python3
"""Real-Time Read-Only FOLO-Omni Path of Exile 2 Live Co-Pilot HUD (1280x720).

STRICTLY READ-ONLY CO-PILOT: screen-pixel capture + live HUD display ONLY.
ZERO OS input injection and ZERO game process memory reading.

Core deps: Python stdlib + numpy + Pillow.
Optional deps: `mss` (fast capture), `cv2` (phaseCorrelate; automatic pure-NumPy 2D FFT fallback),
`av` (only required for `--video`, `[R]` recording, or `--headless-out`).
"""

from __future__ import annotations

import argparse, contextlib, ctypes, json, math, os, struct, subprocess, sys, textwrap, threading, time
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageGrab

for _opt in ("av", "mss", "cv2"):
    try:
        globals()[_opt] = __import__(_opt)
    except ImportError:
        globals()[_opt] = None

# ---- Binary FLV1/FLR1 RPC Protocol (mirrors examples/omni-poe2/live/protocol.rs) ----
REQ_MAGIC, RESP_MAGIC = b"FLV1", b"FLR1"
REQ_HDR, RESP_HDR = struct.Struct("<4sBBBBIIffIf"), struct.Struct("<4sB3sIIII")  # 32B / 24B LE
CMD_INFER, CMD_RESET, CMD_SHUTDOWN = 0, 1, 2
FLAG_WANT_IMAGINED_RGB, FLAG_FAST_ACTOR_ONLY = 1 << 0, 1 << 1
MAX_JSON_BYTES, MAX_PAYLOAD_BYTES = 4 * 1024 * 1024, 32 * 1024 * 1024
ACTION_NAMES = [
    "Hold/Attack", "Move/Kite North", "Move/Kite South", "Move/Kite West",
    "Move/Kite East", "Dodge Roll", "Skill Burst", "Life Flask",
]

# ---- 1280x720 Dark Tactical Brain HUD Layout & Palette ----
HUD_W, HUD_H = 1280, 720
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
WINDOW_TITLE = "FOLO-OMNI LIVE CO-PILOT (READ-ONLY)"

def finite_float(val: Any, default: float = 0.0) -> float:
    try:
        f = float(val)
        return f if math.isfinite(f) else default
    except (TypeError, ValueError):
        return default

def clamp_unit(val: Any, default: float = 0.0) -> float:
    return max(0.0, min(1.0, finite_float(val, default)))

def validate_subdir_name(flag: str, name: str) -> str:
    if (not name or name in (".", "..") or any(c in name for c in "/\\:\x00")
            or Path(name).is_absolute() or len(Path(name).parts) != 1):
        raise ValueError(f"invalid {flag} value {name!r}: expected a single relative directory name")
    return name

def load_font(bold: bool, mono: bool, size: int):
    names = (["consolab.ttf", "DejaVuSansMono-Bold.ttf"] if bold else ["consola.ttf", "DejaVuSansMono.ttf"]) if mono else (
        ["segoeuib.ttf", "DejaVuSans-Bold.ttf", "arialbd.ttf"] if bold else ["segoeui.ttf", "DejaVuSans.ttf", "arial.ttf"]
    )
    for d in (Path(r"C:\Windows\Fonts"), Path("/usr/share/fonts/truetype/dejavu"),
              Path("/usr/share/fonts/truetype/liberation"), Path("/System/Library/Fonts/Supplemental")):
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


# ---- Binary FLV1 / FLR1 Framing ----
def encode_request(
    cmd: int, *, flags: int = 0, horizon: int = 0, sample_steps: int = 0,
    width: int = 0, height: int = 0, hp_pct: float = 0.85, mana_pct: float = 0.80,
    obs_action: int = 0, obs_flow: float = 0.0, rgb_bytes: bytes = b"",
) -> bytes:
    if cmd == CMD_INFER:
        if len(rgb_bytes) != width * height * 3:
            raise ValueError(f"RGB length {len(rgb_bytes)} != {width}x{height}x3")
    else:
        width, height, rgb_bytes = 0, 0, b""
    hdr = REQ_HDR.pack(
        REQ_MAGIC, cmd & 0xFF, flags & 0xFF, horizon & 0xFF, sample_steps & 0xFF,
        int(width), int(height), float(clamp_unit(hp_pct, 0.85)), float(clamp_unit(mana_pct, 0.80)),
        max(0, min(len(ACTION_NAMES) - 1, int(obs_action))), max(0.0, finite_float(obs_flow, 0.0)),
    )
    return hdr + rgb_bytes if rgb_bytes else hdr

def read_exact(stream, n: int) -> bytes:
    chunks, rem = [], n
    while rem > 0:
        part = stream.read(rem)
        if not part:
            raise EOFError(f"unexpected EOF from live engine ({rem}/{n} bytes remaining)")
        chunks.append(part); rem -= len(part)
    return b"".join(chunks)

def read_response(stream) -> tuple[int, dict[str, Any], Image.Image | None]:
    magic, status, _res, jlen, iw, ih, ilen = RESP_HDR.unpack(read_exact(stream, RESP_HDR.size))
    if magic != RESP_MAGIC or jlen > MAX_JSON_BYTES or ilen > MAX_PAYLOAD_BYTES:
        raise ValueError(f"invalid FLR1 header (magic={magic!r}, json={jlen}, imag={ilen})")
    payload = json.loads(read_exact(stream, jlen).decode("utf-8"))
    if ilen == 0:
        return status, payload, None
    if iw <= 0 or ih <= 0 or iw * ih * 3 != ilen:
        raise ValueError(f"FLR1 bad image dims {iw}x{ih} vs {ilen} bytes")
    return status, payload, Image.frombytes("RGB", (iw, ih), read_exact(stream, ilen))

# ---- Live HUD Orb & Causal Optical-Flow Extractor (pure-NumPy 2D FFT fallback) ----
def parse_poe2_hud_orbs(rgb: np.ndarray) -> tuple[float, float, bool]:
    """Read bottom-left crimson Life Orb & bottom-right sapphire Mana Orb fills in [0, 1]."""
    h, w = rgb.shape[:2]
    y0, y1 = int(h * 0.835), int(h * 0.978)
    lp, mp = rgb[y0:y1, int(w * 0.044) : int(w * 0.068)].astype(np.float32), rgb[y0:y1, int(w * 0.922) : int(w * 0.952)].astype(np.float32)
    if lp.size == 0 or mp.size == 0:
        return 0.85, 0.80, False
    red_ex, red_v = np.mean(lp[:, :, 0] - np.maximum(lp[:, :, 1], lp[:, :, 2]), axis=1), np.mean(lp[:, :, 0], axis=1)
    blue_ex, blue_v = np.mean(mp[:, :, 2] - mp[:, :, 0], axis=1), np.mean(mp[:, :, 2], axis=1)
    life_ok, mana_ok = (red_ex > 22.0) & (red_v > 60.0), (blue_ex > 18.0) & (blue_v > 60.0)
    hp, mana = float(np.clip(np.mean(life_ok) / 0.90, 0.0, 1.0)), float(np.clip(np.mean(mana_ok) / 0.92, 0.0, 1.0))
    bot = max(4, len(life_ok) // 4)
    l_bot = float(np.mean(red_ex[-bot:])) > 24.0 or float(np.mean(lp[-bot:, :, 0])) < 55.0
    ctr = rgb[int(h * 0.35) : int(h * 0.65), int(w * 0.35) : int(w * 0.65)].astype(np.float32)
    flood = ctr.size > 0 and float(np.mean(ctr[:, :, 0] - np.maximum(ctr[:, :, 1], ctr[:, :, 2]))) > 55.0
    return round(hp, 4), round(mana, 4), bool(float(np.mean(blue_ex[-bot:])) > 18.0 and l_bot and not flood and (hp > 0.05 or mana > 0.08))

def phase_correlate_numpy(patch_a: np.ndarray, patch_b: np.ndarray) -> tuple[tuple[float, float], float]:
    """Pure-NumPy 2D FFT cross-power-spectrum phase correlation with parabolic sub-pixel peak."""
    h, w = patch_a.shape
    if h < 4 or w < 4:
        return (0.0, 0.0), 0.0
    win = np.outer(np.hanning(h), np.hanning(w)).astype(np.float32)
    a, b = (patch_a.astype(np.float32) - float(np.mean(patch_a))) * win, (patch_b.astype(np.float32) - float(np.mean(patch_b))) * win
    cps = np.conj(np.fft.rfft2(a)) * np.fft.rfft2(b)
    corr = np.fft.irfft2(cps / np.maximum(np.abs(cps), 1e-8), s=(h, w))
    py, px = np.unravel_index(int(np.argmax(corr)), (h, w))
    pk = float(corr[py, px])
    _sub = lambda m1, c0, p1: 0.0 if abs(m1 - 2 * c0 + p1) < 1e-8 else float(np.clip(0.5 * (m1 - p1) / (m1 - 2 * c0 + p1), -0.5, 0.5))
    dx = px + _sub(float(corr[py, (px - 1) % w]), pk, float(corr[py, (px + 1) % w]))
    dy = py + _sub(float(corr[(py - 1) % h, px]), pk, float(corr[(py + 1) % h, px]))
    return (float(dx if dx <= w / 2 else dx - w), float(dy if dy <= h / 2 else dy - h)), max(0.0, pk)

def estimate_camera_flow(gray_a: np.ndarray, gray_b: np.ndarray) -> tuple[float, float, float]:
    """Estimate inverted isometric hero motion `(hero_dx, hero_dy, conf)` on a 160x90 crop."""
    h, w = gray_a.shape
    scale = 240.0 / float(max(1, w))
    quads = [(int(h * 0.14), int(h * 0.44), int(w * 0.08), int(w * 0.42)), (int(h * 0.14), int(h * 0.44), int(w * 0.58), int(w * 0.86)),
             (int(h * 0.48), int(h * 0.76), int(w * 0.14), int(w * 0.44)), (int(h * 0.48), int(h * 0.76), int(w * 0.56), int(w * 0.86))]
    dxs, dys, confs = [], [], []
    for y0, y1, x0, x1 in quads:
        pa, pb = gray_a[y0:y1, x0:x1], gray_b[y0:y1, x0:x1]
        if pa.size < 16 or float(np.std(pa)) < 4.0:
            continue
        if cv2 is not None:
            win = np.outer(np.hanning(pa.shape[0]), np.hanning(pa.shape[1])).astype(np.float32)
            (sx, sy), resp = cv2.phaseCorrelate(pa.astype(np.float32) * win, pb.astype(np.float32) * win)
        else:
            (sx, sy), resp = phase_correlate_numpy(pa, pb)
        sx_s, sy_s = float(sx) * scale, float(sy) * scale
        if resp > 0.04 and abs(sx_s) < 28.0 and abs(sy_s) < 22.0:
            dxs.append(-sx_s); dys.append(-sy_s); confs.append(float(resp))
    return (float(np.median(dxs)), float(np.median(dys)), float(np.mean(confs))) if dxs else (0.0, 0.0, 0.0)

class LiveSignalExtractor:
    """Strictly causal live Life/Mana orb + 160x90 phase-correlation action/flow extractor."""
    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.prev_gray, self.prev_small, self.prev_hp, self.prev_mana, self.prev_spd = None, None, 0.85, 0.80, 0.0

    def update(self, rgb: np.ndarray) -> tuple[float, float, int, float, bool]:
        hp_r, mana_r, vis = parse_poe2_hud_orbs(rgb)
        hp, mana = (hp_r, mana_r) if vis else (self.prev_hp, self.prev_mana)
        small = np.asarray(Image.fromarray(rgb).resize((160, 90), Image.Resampling.BILINEAR), dtype=np.float32)
        gray = (0.299 * small[:, :, 0] + 0.587 * small[:, :, 1] + 0.114 * small[:, :, 2]).astype(np.float32)
        act, spd_norm = 0, 0.0
        if self.prev_gray is not None and self.prev_small is not None:
            hx, hy, _ = estimate_camera_flow(self.prev_gray, gray)
            spd_px = math.hypot(hx, hy)
            spd_norm = float(np.clip(spd_px / 14.0, 0.0, 1.0))
            spell = float(np.mean(np.abs(small[23:60, 54:106] - self.prev_small[23:60, 54:106]) > 38.0))
            dhp, dmana = hp - self.prev_hp, mana - self.prev_mana
            if dhp >= 0.055 and self.prev_hp < 0.88:
                act = 7
            elif dmana <= -0.045 or (spd_px < 2.2 and spell > 0.20):
                act = 6
            elif spd_px >= 9.2 or (spd_px >= 6.8 and spd_px - self.prev_spd >= 4.2):
                act = 5
            elif spd_px >= 1.65:
                act = (3 if hx < 0 else 4) if abs(hx) >= abs(hy) * 1.08 else (1 if hy < 0 else 2)
            self.prev_spd = spd_px
        self.prev_gray, self.prev_small, self.prev_hp, self.prev_mana = gray, small, hp, mana
        return hp, mana, act, round(spd_norm, 4), vis


# ---- Read-Only Screen / Window / Video Input Sources ----
def find_window_client_rect(title_substr: str) -> tuple[int, int, int, int] | None:
    """Locate the first visible Windows client rect matching `title_substr` (strictly read-only)."""
    if sys.platform != "win32":
        return None
    from ctypes import wintypes

    user32, needle, found = ctypes.windll.user32, title_substr.lower(), []

    def _cb(hwnd, _lp):
        if not user32.IsWindowVisible(hwnd):
            return True
        n = user32.GetWindowTextLengthW(hwnd)
        if n <= 0:
            return True
        buf = ctypes.create_unicode_buffer(n + 1)
        user32.GetWindowTextW(hwnd, buf, n + 1)
        t = buf.value.lower()
        if WINDOW_TITLE.lower() in t or needle not in t:
            return True
        r = wintypes.RECT()
        if user32.GetClientRect(hwnd, ctypes.byref(r)):
            tl, br = wintypes.POINT(r.left, r.top), wintypes.POINT(r.right, r.bottom)
            if (user32.ClientToScreen(hwnd, ctypes.byref(tl)) and user32.ClientToScreen(hwnd, ctypes.byref(br))
                    and br.x - tl.x >= 64 and br.y - tl.y >= 64):
                found.append((int(tl.x), int(tl.y), int(br.x), int(br.y)))
                return False
        return True

    user32.EnumWindows(ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)(_cb), 0)
    return found[0] if found else None

def parse_region_arg(raw: str) -> tuple[int, int, int, int]:
    parts = [p.strip() for p in raw.split(",")]
    if len(parts) != 4:
        raise ValueError(f"--region expects x,y,w,h (got {raw!r})")
    x, y, w, h = (int(p) for p in parts)
    if w <= 0 or h <= 0:
        raise ValueError(f"--region width and height must be > 0 (got {w}x{h})")
    return (x, y, x + w, y + h)


class ScreenCaptureSource:
    """Read-only pixel grabber supporting --window, --monitor, or --region via mss or ImageGrab."""
    def __init__(self, *, window: str | None = None, monitor: int | None = None, region: tuple[int, int, int, int] | None = None) -> None:
        if sys.platform == "win32":
            with contextlib.suppress(Exception):
                ctypes.windll.user32.SetProcessDPIAware()
        self.window, self.monitor, self.region, self.status_note = window, monitor, region, ""
        self.sct = mss.mss() if mss is not None else None

    def close(self) -> None:
        if self.sct is not None:
            with contextlib.suppress(Exception):
                self.sct.close()
            self.sct = None

    def _grab(self, bbox: tuple[int, int, int, int] | None) -> Image.Image:
        if self.sct is not None:
            mon = (self.sct.monitors[max(1, min(self.monitor or 1, len(self.sct.monitors) - 1))] if bbox is None
                   else {"left": bbox[0], "top": bbox[1], "width": max(1, bbox[2] - bbox[0]), "height": max(1, bbox[3] - bbox[1])})
            raw = self.sct.grab(mon)
            return Image.frombytes("RGB", raw.size, raw.bgra, "raw", "BGRX")
        try:
            img = ImageGrab.grab(bbox=bbox, all_screens=True) if bbox is not None else ImageGrab.grab()
        except TypeError:
            img = ImageGrab.grab(bbox=bbox)
        return img.convert("RGB")

    def read_frame(self) -> Image.Image | None:
        if self.region is not None:
            self.status_note = f"Region {self.region[2]-self.region[0]}x{self.region[3]-self.region[1]}"
            return self._grab(self.region)
        if self.monitor is not None:
            self.status_note = f"Monitor #{self.monitor}"
            return self._grab(None)
        assert self.window is not None
        bbox = find_window_client_rect(self.window)
        if bbox is None:
            self.status_note = f"Waiting for window matching '{self.window}'..."
            return None
        self.status_note = f"Window '{self.window}' ({bbox[2]-bbox[0]}x{bbox[3]-bbox[1]})"
        return self._grab(bbox)

class VideoFrameSource:
    """Video file reader via PyAV (`av`) with clean looping."""
    def __init__(self, path: Path, *, loop: bool = True) -> None:
        if av is None:
            raise RuntimeError("`av` (PyAV) is required for --video; install with `pip install av`")
        if not path.is_file():
            raise FileNotFoundError(f"--video file not found: {path}")
        self.path, self.loop, self.container, self.decoder, self.fps, self.status_note = path, loop, None, None, 20.0, f"Video: {path.name}"
        self._open()

    def _open(self) -> None:
        self.close()
        self.container = av.open(str(self.path))
        if self.container.streams.video[0].average_rate:
            self.fps = max(1.0, float(self.container.streams.video[0].average_rate))
        self.decoder = self.container.decode(video=0)

    def read_frame(self) -> Image.Image | None:
        for _ in range(2 if self.loop else 1):
            if self.decoder is None:
                return None
            try:
                return next(self.decoder).to_image().convert("RGB")
            except StopIteration:
                if not self.loop:
                    return None
                self._open()
        return None

    def close(self) -> None:
        if self.container is not None:
            with contextlib.suppress(Exception):
                self.container.close()
            self.container = self.decoder = None

# ---- Rust Subprocess Driver + Latest-Frame Async Worker ----
def resolve_engine_cmd(args: argparse.Namespace) -> list[str]:
    if args.exe:
        cmd = [str(args.exe)]
    else:
        ext = ".exe" if sys.platform == "win32" else ""
        roots = ([Path(os.environ["CARGO_TARGET_DIR"])] if os.environ.get("CARGO_TARGET_DIR") else []) + [Path(__file__).resolve().parents[3] / "target"]
        found = next((r / p / "examples" / f"omni-poe2{ext}" for r in roots for p in ("release", "debug")
                      if (r / p / "examples" / f"omni-poe2{ext}").is_file()), None)
        cmd = [str(found)] if found else ["cargo", "run", "--release", "-p", "folo-omni", "--example", "omni-poe2", "--"]
    cmd.extend(["live", "--stdin-frames", "--work-dir", str(args.work_dir), "--out-subdir", args.out_subdir,
                "--device", args.device, "--horizon", str(args.horizon), "--sample-steps", str(args.sample_steps)])
    cmd.extend(f for f, on in (("--f16", args.f16), ("--tensor-cores", args.tensor_cores), ("--full-encode-prior", args.full_encode_prior)) if on)
    for flag, val in (("--actor-critic", args.actor_critic), ("--value-head", args.value_head)):
        if val:
            cmd.extend([flag, str(val)])
    return cmd

class LiveEngineClient:
    """Binary-framed stdin/stdout RPC client driving `omni-poe2 live --stdin-frames`."""
    def __init__(self, cmd: list[str]) -> None:
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0)
        assert self.proc.stdin and self.proc.stdout and self.proc.stderr
        self._stderr: deque[str] = deque(maxlen=40)
        threading.Thread(target=self._drain_stderr, daemon=True).start()
        try:
            status, payload, _ = read_response(self.proc.stdout)
        except Exception as exc:
            self.close()
            raise RuntimeError(f"failed reading FLR1 handshake: {exc}\n" + "\n".join(self._stderr)) from exc
        if status != 0 or not payload.get("ready"):
            self.close()
            raise RuntimeError(f"omni-poe2 live handshake failed: {payload}")
        self.ready, res = payload, payload.get("resolution") or [192, 192]
        self.model_res = (int(res[0]), int(res[1]))

    def _drain_stderr(self) -> None:
        assert self.proc.stderr
        for raw in self.proc.stderr:
            line = raw.decode("utf-8", errors="replace").rstrip()
            self._stderr.append(line); print(line, file=sys.stderr, flush=True)

    def infer(self, frame_pil: Image.Image, *, hp_pct: float, mana_pct: float, obs_action: int, obs_flow: float,
              want_imagined_rgb: bool, fast_actor_only: bool, horizon: int, sample_steps: int) -> tuple[dict[str, Any], Image.Image | None]:
        assert self.proc.stdin and self.proc.stdout
        rw, rh = self.model_res
        im = (frame_pil if frame_pil.size == (rw, rh) else frame_pil.resize((rw, rh), Image.Resampling.BILINEAR)).convert("RGB")
        flags = (FLAG_WANT_IMAGINED_RGB if want_imagined_rgb else 0) | (FLAG_FAST_ACTOR_ONLY if fast_actor_only else 0)
        pkt = encode_request(CMD_INFER, flags=flags, horizon=horizon, sample_steps=sample_steps, width=rw, height=rh,
                             hp_pct=hp_pct, mana_pct=mana_pct, obs_action=obs_action, obs_flow=obs_flow, rgb_bytes=im.tobytes())
        self.proc.stdin.write(pkt); self.proc.stdin.flush()
        status, payload, imag = read_response(self.proc.stdout)
        if status != 0:
            raise RuntimeError(f"live engine error: {payload.get('error', payload)}")
        return payload, imag

    def reset(self) -> dict[str, Any]:
        assert self.proc.stdin and self.proc.stdout
        self.proc.stdin.write(encode_request(CMD_RESET)); self.proc.stdin.flush()
        status, payload, _ = read_response(self.proc.stdout)
        if status != 0:
            raise RuntimeError(f"live engine reset error: {payload}")
        return payload

    def close(self) -> None:
        if self.proc.poll() is None and self.proc.stdin:
            with contextlib.suppress(Exception):
                self.proc.stdin.write(encode_request(CMD_SHUTDOWN)); self.proc.stdin.flush()
        for s in (self.proc.stdin, self.proc.stdout):
            if s:
                with contextlib.suppress(Exception):
                    s.close()
        try:
            self.proc.wait(timeout=3.0)
        except subprocess.TimeoutExpired:
            self.proc.terminate()
            with contextlib.suppress(subprocess.TimeoutExpired):
                self.proc.wait(timeout=2.0)
            if self.proc.poll() is None:
                self.proc.kill()

class AsyncInferenceWorker:
    """Single-slot latest-frame worker dropping stale frames so latency never queues."""
    def __init__(self, client: LiveEngineClient) -> None:
        self.client, self._cond, self._lock = client, threading.Condition(), threading.Lock()
        self._pending: dict[str, Any] | None = None
        self._reset_req = self._stop = False
        self._tel, self._imag, self._hz, self._err = None, None, 0.0, None
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def submit(self, job: dict[str, Any]) -> None:
        with self._cond:
            self._pending = job; self._cond.notify()

    def request_reset(self) -> None:
        with self._cond:
            self._reset_req, self._pending = True, None; self._cond.notify()

    def snapshot(self) -> tuple[dict[str, Any] | None, Image.Image | None, float, str | None]:
        with self._lock:
            return self._tel, self._imag, self._hz, self._err

    def stop(self) -> None:
        with self._cond:
            self._stop = True; self._cond.notify()
        self._thread.join(timeout=4.0)

    def _run(self) -> None:
        ema_dt = 0.0
        while True:
            with self._cond:
                while not self._stop and not self._reset_req and self._pending is None:
                    self._cond.wait(timeout=0.2)
                if self._stop:
                    return
                do_reset, job = self._reset_req, self._pending
                self._reset_req, self._pending = False, None
            try:
                if do_reset:
                    self.client.reset()
                    with self._lock:
                        self._imag, self._err = None, None
                elif job is not None:
                    t0 = time.perf_counter()
                    tel, imag = self.client.infer(**job)
                    dt = max(1e-4, time.perf_counter() - t0)
                    ema_dt = dt if ema_dt <= 0.0 else (0.75 * ema_dt + 0.25 * dt)
                    with self._lock:
                        self._tel, self._imag, self._hz, self._err = tel, imag, 1.0 / ema_dt, None
            except Exception as exc:
                with self._lock:
                    self._err = str(exc)


# ---- HUD Drawing Utilities & Renderer (1280x720) ----
def text_w(draw: ImageDraw.ImageDraw, txt: str, font) -> int:
    bb = draw.textbbox((0, 0), txt, font=font)
    return int(bb[2] - bb[0])


def _box_xyxy(b: dict[str, Any], w: int, h: int) -> tuple[int, int, int, int]:
    return (int((b["cx"] - 0.5 * b["w"]) * w), int((b["cy"] - 0.5 * b["h"]) * h),
            int((b["cx"] + 0.5 * b["w"]) * w), int((b["cy"] + 0.5 * b["h"]) * h))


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
    for seg in ([(x1, y1), (x1 + cl, y1)], [(x1, y1), (x1, y1 + cl)], [(x2, y1), (x2 - cl, y1)], [(x2, y1), (x2, y1 + cl)],
                [(x1, y2), (x1 + cl, y2)], [(x1, y2), (x1, y2 - cl)], [(x2, y2), (x2 - cl, y2)], [(x2, y2), (x2, y2 - cl)]):
        d.line(seg, fill=col, width=3)


def draw_dashed_rect(d: ImageDraw.ImageDraw, x1: int, y1: int, x2: int, y2: int, col) -> None:
    for x in range(x1, x2, 11):
        d.line([(x, y1), (min(x + 6, x2), y1)], fill=col, width=2); d.line([(x, y2), (min(x + 6, x2), y2)], fill=col, width=2)
    for y in range(y1, y2, 11):
        d.line([(x1, y), (x1, min(y + 6, y2))], fill=col, width=2); d.line([(x2, y), (x2, min(y + 6, y2))], fill=col, width=2)


def compute_bar_display_scores(anim: list[float], exact: list[float], chosen_bi: int) -> list[float]:
    clean = [finite_float(v) for v in exact]
    if not clean:
        return []
    bars = list(clean) if len(anim) != len(clean) else [finite_float(a, e) for a, e in zip(anim, clean)]
    if 0 <= chosen_bi < len(bars):
        lowers = [bars[i] for i in range(len(bars)) if i != chosen_bi and clean[i] <= clean[chosen_bi]]
        if lowers and bars[chosen_bi] < max(lowers):
            bars[chosen_bi] = max(max(lowers), clean[chosen_bi])
    return bars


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
        self.prev_ti, self.anim_scores, self.anim_hp, self.anim_mana, self.anim_risk = -1, [], 0.85, 0.80, 0.0

    def render(self, frame_pil: Image.Image | None, tel: dict[str, Any] | None, imag_pil: Image.Image | None, *,
               live_hz: float, show_boxes: bool = True, show_imag: bool = True, paused: bool = False,
               recording: bool = False, fast_actor_ui: bool = False, horizon_ui: int = 2,
               status_note: str = "", error_msg: str | None = None) -> Image.Image:
        self.frame_seq += 1
        canvas = Image.new("RGB", (HUD_W, HUD_H), BG)
        d = ImageDraw.Draw(canvas)
        hp, mana = clamp_unit((tel or {}).get("hp_pct", 0.85), 0.85), clamp_unit((tel or {}).get("mana_pct", 0.80), 0.80)
        risk = max(0.0, finite_float((tel or {}).get("cur_threat_risk")))
        branches = (tel or {}).get("action_branches") or []
        exact_sc = [finite_float(b.get("rl_score")) for b in branches]
        if tel is not None and int(tel.get("tick_idx", -1)) != self.prev_ti:
            self.prev_ti = int(tel.get("tick_idx", -1))
            self.hist_hp.append(hp); self.hist_risk.append(risk); self.hist_val.append(finite_float(tel.get("chosen_value")))
        lerp = 0.55
        self.anim_hp = self.anim_hp * (1 - lerp) + hp * lerp
        self.anim_mana = self.anim_mana * (1 - lerp) + mana * lerp
        self.anim_risk = self.anim_risk * (1 - lerp) + risk * lerp
        self.anim_scores = list(exact_sc) if len(self.anim_scores) != len(exact_sc) else [a * (1 - lerp) + e * lerp for a, e in zip(self.anim_scores, exact_sc)]
        self._draw_header(d, tel, live_hz, paused, recording, fast_actor_ui, horizon_ui)
        self._draw_viewport(canvas, d, frame_pil, tel, hp, risk, show_boxes, status_note, error_msg)
        self._draw_console(d, tel, hp, risk, status_note)
        self._draw_sidebar(canvas, d, tel, imag_pil, hp, mana, risk, exact_sc, show_imag, horizon_ui)
        return canvas

    def _draw_header(self, d, tel, live_hz, paused, recording, fast_actor_ui, horizon_ui) -> None:
        d.rectangle([0, 0, HUD_W, 44], fill=(12, 16, 26))
        d.line([(0, 44), (HUD_W, 44)], fill=BORDER, width=1)
        d.ellipse([12, 16, 23, 27], fill=EMERALD if (self.frame_seq // 12) % 2 == 0 else (74, 222, 128))
        title = "FOLO-OMNI LIVE CO-PILOT"
        d.text((30, 13), title, fill=FG, font=F_TITLE)
        bx = 30 + text_w(d, title, F_TITLE) + 10
        bx += _pill(d, bx, 10, "READ-ONLY · NO INPUTS", (14, 52, 34), EMERALD, (134, 239, 172)) + 8
        spd = f"DET {finite_float((tel or {}).get('detect_ms')):.1f}ms · PLAN {finite_float((tel or {}).get('plan_ms')):.1f}ms · {max(0.0, finite_float(live_hz)):.1f} Hz"
        xr = HUD_W - 12 - (text_w(d, spd, F_MONOB) + 16)
        _pill(d, xr, 10, spd, (16, 38, 52), CYAN, (165, 243, 252), font=F_MONOB)
        for on, lbl, bg_c, bd_c, fg_c in ((recording, "REC", (88, 18, 26), CRIMSON, (254, 202, 202)), (paused, "PAUSED", (72, 46, 12), GOLD, GOLD)):
            if on:
                xr -= text_w(d, lbl, F_TINY) + 24; _pill(d, xr, 10, lbl, bg_c, bd_c, fg_c)
        meta, is_fa = tel or self.meta, (tel or {}).get("mode") == "fast_actor" or fast_actor_ui
        for txt, fc, oc, tc in (
            (f"{meta.get('model_arch', 'folo-omni')} · {finite_float(meta.get('model_params'))/1e6:.1f}M · {meta.get('precision', 'F32')}", (22, 32, 52), BORDER, FG),
            (f"MEM {int(meta.get('memory_channels') or 0)}ch", (36, 22, 58), VIOLET, (233, 213, 255)),
            ("FAST-ACTOR" if is_fa else f"MPC h={horizon_ui}", (56, 32, 16) if is_fa else (18, 42, 38), ORANGE if is_fa else EMERALD, FG),
        ):
            if bx + text_w(d, txt, F_TINY) + 22 < xr:
                bx += _pill(d, bx, 11, txt, fc, oc, tc, h=22) + 6

    def _draw_viewport(self, canvas, d, frame_pil, tel, hp, risk, show_boxes, status_note, error_msg) -> None:
        if frame_pil is not None:
            vp = frame_pil.convert("RGBA").resize((VIEW_W, VIEW_H), Image.Resampling.BILINEAR)
        else:
            vp = Image.new("RGBA", (VIEW_W, VIEW_H), (14, 18, 28, 255))
            vd, msg = ImageDraw.Draw(vp), status_note or "Waiting for video / PoE2 window capture..."
            vd.text(((VIEW_W - text_w(vd, msg, F_TITLE)) // 2, VIEW_H // 2 - 10), msg, fill=MUTED, font=F_TITLE)
        ov = Image.new("RGBA", (VIEW_W, VIEW_H), (0, 0, 0, 0))
        od = ImageDraw.Draw(ov)
        if tel is not None:
            hx, hy = int(0.50 * VIEW_W), int(0.46 * VIEW_H)
            ring = ((239, 68, 68, int(40 + 22 * math.sin(self.frame_seq * 0.45))), (248, 113, 113, 210), 3) if (risk >= 0.95 or hp < 0.35) else (
                ((245, 158, 11, 24), (251, 191, 36, 170), 2) if risk >= 0.45 else ((34, 197, 94, 14), (52, 211, 153, 110), 2))
            od.ellipse([hx - 86, hy - 60, hx + 86, hy + 60], fill=ring[0], outline=ring[1], width=ring[2])
            if show_boxes:
                for fb in sorted(tel.get("fut_boxes") or [], key=lambda b: -finite_float(b.get("score")))[:8]:
                    draw_dashed_rect(od, *_box_xyxy(fb, VIEW_W, VIEW_H), (*CLS_COL.get(int(fb["class_id"]), FG), 150))
                placed: list[tuple[int, int, int, int]] = [(0, 0, VIEW_W, 42)]
                for cb in sorted(tel.get("cur_boxes") or [], key=lambda b: -finite_float(b.get("score")))[:14]:
                    cid, col, (x1, y1, x2, y2) = int(cb["class_id"]), CLS_COL.get(int(cb["class_id"]), FG), _box_xyxy(cb, VIEW_W, VIEW_H)
                    od.rectangle([x1, y1, x2, y2], fill=(*col, 48 if cid == 2 else 22))
                    draw_corner_box(od, x1, y1, x2, y2, (*col, 245))
                    lbl = f"{CLS_TAG.get(cid, 'OBJ')} {int(round(clamp_unit(cb.get('score')) * 100))}%"
                    tw = text_w(od, lbl, F_PILL) + 10
                    px1, ly = place_pill(x1, y1, tw, placed)
                    od.rounded_rectangle([px1, ly, px1 + tw, ly + 15], radius=3, fill=(*col, 235))
                    od.text((px1 + 5, ly + 1), lbl, fill=(9, 11, 18, 255), font=F_PILL)
            banner, aid = str(tel.get("callout_banner") or f"RECOMMEND: {tel.get('chosen_action_name', 'HOLD').upper()}"), int(tel.get("chosen_action_id", 0))
            b_bg, b_fg = (((120, 20, 32, 230), (254, 202, 202, 255)) if (aid == 7 or hp < 0.35)
                          else ((124, 45, 18, 230), (254, 215, 170, 255)) if (aid == 5 or risk >= 0.85)
                          else ((30, 58, 138, 230), (191, 219, 254, 255)) if aid == 6 else ((15, 45, 34, 220), (167, 243, 208, 255)))
            tw_b = text_w(od, banner, F_BANNER)
            bw = min(VIEW_W - 24, tw_b + 30); bx0 = (VIEW_W - bw) // 2
            od.rounded_rectangle([bx0, 10, bx0 + bw, 38], radius=6, fill=b_bg, outline=b_fg, width=2)
            od.text((bx0 + (bw - tw_b) // 2, 15), banner, fill=b_fg, font=F_BANNER)
        if error_msg:
            es = f"ENGINE WARN: {error_msg[:88]}"
            od.rounded_rectangle([12, VIEW_H - 28, 12 + min(VIEW_W - 24, text_w(od, es, F_TINY) + 18), VIEW_H - 8], radius=4, fill=(100, 20, 28, 230), outline=CRIMSON)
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
            for s, fn, col in ((self.hist_hp, clamp_unit, CRIMSON), (self.hist_risk, lambda v: min(1.0, v / 2.2), ORANGE), (self.hist_val, lambda v: clamp_unit((v + 2.0) / 4.0), CYAN)):
                d.line([(sx + 8 + int((sw - 16) * i / (n - 1)), sy + sh - 8 - int((sh - 28) * fn(s[i]))) for i in range(n)], fill=col, width=2)
        tx = sx0 + 14
        d.text((tx, CONS_Y + 8), "LIVE CO-PILOT ASSESSMENT (READ-ONLY)", fill=FG, font=F_HEAD)
        if tel is not None:
            cnt = [0] * 5
            for b in tel.get("cur_boxes") or []:
                if 0 <= int(b["class_id"]) < 5:
                    cnt[int(b["class_id"])] += 1
            seen = ", ".join(p for p in (f"{cnt[1]} enemies" if cnt[1] else "", f"{cnt[2]} AoE" if cnt[2] else "", f"{cnt[3]} proj" if cnt[3] else "", f"{cnt[4]} loot" if cnt[4] else "") if p) or "clear arena"
            l1 = f"Tracking {seen}. Hero HP {hp*100:.0f}% · Threat {risk:.2f} · Prior {'ON' if tel.get('used_prior') else 'INIT'}."
            l2 = f"Recommending {tel.get('chosen_action_name', 'Hold/Attack')} (V={finite_float(tel.get('chosen_value')):+.2f}, Risk={finite_float(tel.get('chosen_risk')):.2f}, Mode={str(tel.get('mode', 'mpc')).upper()})."
            obs_s = f"Observed flow: {tel.get('observed_action', 'N/A')} (spd {finite_float(tel.get('observed_flow_speed')):.2f}) · {status_note}"
        else:
            l1, l2, obs_s = "Warming up FOLO-Omni TemporalDetectEngine + 8-Action Counterfactual MPC...", status_note or "Capture active. Zero OS inputs are ever injected.", "Read-only observation mode."
        yt = CONS_Y + 32
        for txt, col in ((l1, FG), (l2, (147, 197, 253))):
            for ln in textwrap.wrap(txt, width=56)[:3]:
                d.text((tx, yt), ln, fill=col, font=F_BODY); yt += 17
            yt += 4
        d.text((tx, CONS_Y + 156), obs_s[:64], fill=MUTED, font=F_TINY)
        hy = CONS_Y + CONS_H - 26
        d.line([(CONS_X + 10, hy - 4), (CONS_X + CONS_W - 10, hy - 4)], fill=BORDER, width=1)
        d.text((CONS_X + 12, hy + 2), "[Q/Esc] Quit   [Space] Reset Mem   [F] MPC/Fast   [H] Horizon 2/4   [I] Imag PIP   [B] Boxes   [P] Pause   [R] Record", fill=DIM, font=F_TINY)

    def _draw_sidebar(self, canvas, d, tel, imag_pil, hp, mana, risk, exact_sc, show_imag, horizon_ui) -> None:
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
            note = "PIP HIDDEN [I]" if not show_imag else ("FAST-ACTOR MODE [F]" if (tel or {}).get("mode") == "fast_actor" else "Awaiting rollout...")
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
            d.rounded_rectangle([bx0 + 1, my + 3, bx0 + 1 + max(4, int((bx1 - bx0 - 2) * max(0.02, mf))), my + 15], radius=3, fill=mc)
            d.text((bx1 + 8, my + 2), mv, fill=FG, font=F_MONOB)

        c3_y, c3_h = c2_y + c2_h + 10, SIDE_Y + SIDE_H - (c2_y + c2_h + 10)
        _card(d, SIDE_X, c3_y, SIDE_W, c3_h, "8-ACTION COUNTERFACTUAL SCORES")
        branches, chosen_id = (tel or {}).get("action_branches") or [], int((tel or {}).get("chosen_action_id", 0))
        if not branches:
            d.text((SIDE_X + 16, c3_y + 42), "Waiting for first inference tick...", fill=MUTED, font=F_BODY)
            return
        bars = compute_bar_display_scores(self.anim_scores, exact_sc, next((i for i, b in enumerate(branches) if int(b["action_id"]) == chosen_id), 0))
        s_min, s_span, row_h = min(bars) - 0.15, max(0.35, max(bars) - min(bars) + 0.20), max(32, (c3_h - 36) // len(branches))
        for bi, br in enumerate(branches):
            ry, is_best = c3_y + 30 + bi * row_h, int(br["action_id"]) == chosen_id
            d.rounded_rectangle([SIDE_X + 8, ry, SIDE_X + SIDE_W - 8, ry + row_h - 4], radius=5 if is_best else 4,
                                fill=(18, 46, 33) if is_best else CARD_ALT, outline=EMERALD if is_best else (32, 42, 62), width=1)
            if is_best:
                d.ellipse([SIDE_X + 14, ry + 6, SIDE_X + 21, ry + 13], fill=EMERALD)
                d.text((SIDE_X + 26, ry + 2), br["action_name"], fill=(187, 247, 208), font=F_BOLD)
            else:
                d.text((SIDE_X + 16, ry + 2), br["action_name"], fill=MUTED, font=F_BODY)
            st = f"Sc {exact_sc[bi]:+.2f} | Rk {finite_float(br.get('threat_risk')):.2f} | V {finite_float(br.get('terminal_value')):+.2f}"
            d.text((SIDE_X + SIDE_W - text_w(d, st, F_TINY) - 14, ry + 3), st, fill=FG if is_best else MUTED, font=F_TINY)
            bx0, bx1 = SIDE_X + 16, SIDE_X + SIDE_W - 16
            frac = max(0.05, min(1.0, finite_float((bars[bi] - s_min) / s_span, 0.05)))
            bcol = EMERALD if is_best else (ORANGE if bi == 5 else (VIOLET if bi == 6 else (CRIMSON if bi == 7 else BLUE)))
            d.rounded_rectangle([bx0, ry + row_h - 14, bx1, ry + row_h - 7], radius=3, fill=(12, 16, 26))
            d.rounded_rectangle([bx0, ry + row_h - 14, bx0 + int((bx1 - bx0) * frac), ry + row_h - 7], radius=3, fill=bcol)

class Mp4Recorder:
    """H.264 MP4 encoder via PyAV (`av`) for --headless-out and [R] recording."""
    def __init__(self, path: Path, fps: int = 20) -> None:
        if av is None:
            raise RuntimeError("`av` (PyAV) is required for MP4 recording; install with `pip install av`")
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path, self.frames = path, 0
        self.container = av.open(str(path), mode="w", options={"movflags": "+faststart"})
        self.stream = self.container.add_stream("libx264", rate=max(1, int(fps)))
        self.stream.width, self.stream.height, self.stream.pix_fmt, self.stream.options = HUD_W, HUD_H, "yuv420p", {"crf": "19", "preset": "veryfast"}

    def write(self, img: Image.Image) -> None:
        im = img if img.size == (HUD_W, HUD_H) else img.resize((HUD_W, HUD_H), Image.Resampling.BILINEAR)
        for pkt in self.stream.encode(av.VideoFrame.from_image(im)):
            self.container.mux(pkt)
        self.frames += 1

    def close(self) -> None:
        for pkt in self.stream.encode():
            self.container.mux(pkt)
        self.container.close()

# ---- Headless MP4 & Interactive Tkinter Runners ----
def run_headless(args: argparse.Namespace, client: LiveEngineClient) -> None:
    if not args.video:
        raise SystemExit("--headless-out requires --video <path.mp4>")
    src, ext, hud = VideoFrameSource(args.video, loop=False), LiveSignalExtractor(), HudRenderer(client.ready)
    fps, stride = max(1, int(round(src.fps))), max(1, int(round(src.fps / 4.0)))
    rec, tel, imag, live_hz = Mp4Recorder(args.headless_out, fps=fps), None, None, 0.0
    try:
        for fi in range(args.max_frames if args.max_frames and args.max_frames > 0 else 10**9):
            frame = src.read_frame()
            if frame is None:
                break
            if fi % stride == 0 or tel is None:
                hp, mana, act, flow, _ = ext.update(np.asarray(frame, dtype=np.uint8))
                t0 = time.perf_counter()
                tel, imag = client.infer(frame, hp_pct=hp, mana_pct=mana, obs_action=act, obs_flow=flow,
                                         want_imagined_rgb=True, fast_actor_only=args.fast_actor_only,
                                         horizon=args.horizon, sample_steps=args.sample_steps)
                live_hz = 1.0 / max(1e-4, time.perf_counter() - t0)
            rec.write(hud.render(frame, tel, imag, live_hz=live_hz, fast_actor_ui=args.fast_actor_only, horizon_ui=args.horizon, status_note=src.status_note))
    finally:
        rec.close(); src.close()
    print(f"Saved headless live Co-Pilot HUD ({rec.frames} frames @ {fps} FPS) -> {args.headless_out}", flush=True)

def run_gui(args: argparse.Namespace, client: LiveEngineClient) -> None:
    import tkinter as tk
    from PIL import ImageTk
    source: ScreenCaptureSource | VideoFrameSource = (
        VideoFrameSource(args.video, loop=not args.no_loop) if args.video
        else ScreenCaptureSource(region=parse_region_arg(args.region)) if args.region
        else ScreenCaptureSource(monitor=args.monitor) if args.monitor is not None
        else ScreenCaptureSource(window=args.window or "Path of Exile 2"))
    ext, hud, worker = LiveSignalExtractor(), HudRenderer(client.ready), AsyncInferenceWorker(client)
    st: dict[str, Any] = {"run": True, "paused": False, "boxes": True, "imag": True, "fast": bool(args.fast_actor_only),
                          "horizon": int(args.horizon), "steps": int(args.sample_steps), "frame": None, "tk": None,
                          "rec": Mp4Recorder(args.record, fps=args.target_fps) if args.record else None}
    root = tk.Tk()
    root.title(WINDOW_TITLE); root.configure(bg="#090b12"); root.geometry(f"{HUD_W}x{HUD_H}")
    lbl = tk.Label(root, bg="#090b12", bd=0, highlightthickness=0); lbl.pack(fill=tk.BOTH, expand=True)

    def shutdown(_ev=None) -> None:
        if not st["run"]:
            return
        st["run"] = False
        if st["rec"] is not None:
            with contextlib.suppress(Exception):
                st["rec"].close()
            st["rec"] = None
        worker.stop(); source.close(); root.quit()

    def on_key(ev) -> None:
        k = (ev.keysym or "").lower()
        if k in ("q", "escape"):
            shutdown()
        elif k == "space":
            ext.reset(); hud.reset_history(); worker.request_reset()
        elif k == "h":
            st["horizon"] = 4 if st["horizon"] == 2 else 2
        elif k in ("f", "i", "b", "p"):
            key_map = {"f": "fast", "i": "imag", "b": "boxes", "p": "paused"}
            st[key_map[k]] = not st[key_map[k]]
        elif k == "r":
            if st["rec"] is not None:
                st["rec"].close(); print(f"Saved live recording -> {st['rec'].path}", flush=True); st["rec"] = None
            elif av is not None:
                p = Path(f"poe2_live_{int(time.time())}.mp4")
                st["rec"] = Mp4Recorder(p, fps=args.target_fps); print(f"Started recording -> {p}", flush=True)

    root.bind("<KeyPress>", on_key); root.protocol("WM_DELETE_WINDOW", shutdown)
    frame_ms = max(16, int(round(1000.0 / max(1, args.target_fps))))

    def tick() -> None:
        if not st["run"]:
            return
        if not st["paused"]:
            fr = source.read_frame()
            if fr is not None:
                st["frame"] = fr
                hp, mana, act, flow, _ = ext.update(np.asarray(fr, dtype=np.uint8))
                worker.submit({"frame_pil": fr, "hp_pct": hp, "mana_pct": mana, "obs_action": act, "obs_flow": flow,
                               "want_imagined_rgb": st["imag"], "fast_actor_only": st["fast"], "horizon": st["horizon"], "sample_steps": st["steps"]})
            elif isinstance(source, VideoFrameSource) and not source.loop:
                shutdown(); return
        tel, imag, hz, err = worker.snapshot()
        canvas = hud.render(st["frame"], tel, imag, live_hz=hz, show_boxes=st["boxes"], show_imag=st["imag"], paused=st["paused"],
                            recording=st["rec"] is not None, fast_actor_ui=st["fast"], horizon_ui=st["horizon"], status_note=source.status_note, error_msg=err)
        if st["rec"] is not None and not st["paused"]:
            st["rec"].write(canvas)
        st["tk"] = ImageTk.PhotoImage(canvas); lbl.configure(image=st["tk"]); root.after(frame_ms, tick)

    root.after(10, tick)
    try:
        root.mainloop()
    finally:
        shutdown()
        with contextlib.suppress(Exception):
            root.destroy()

def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Real-Time Read-Only FOLO-Omni PoE2 Co-Pilot HUD (zero input injection).")
    for flag, kw in (
        ("--window", dict(default=None, help="Window title substring (default: 'Path of Exile 2')")),
        ("--monitor", dict(type=int, default=None, help="Monitor index (1-based)")),
        ("--region", dict(default=None, help="Screen region x,y,w,h")),
        ("--video", dict(type=Path, default=None, help="MP4 video file input (via PyAV)")),
        ("--no-loop", dict(action="store_true")), ("--exe", dict(type=Path, default=None)),
        ("--work-dir", dict(type=Path, default=Path("work-omni-poe2"))), ("--out-subdir", dict(default="out")),
        ("--device", dict(choices=["gpu", "cpu"], default="gpu")),
        ("--actor-critic", dict(type=Path, default=None)), ("--value-head", dict(type=Path, default=None)),
        ("--f16", dict(action="store_true")), ("--tensor-cores", dict(action="store_true")),
        ("--full-encode-prior", dict(action="store_true")),
        ("--horizon", dict(type=int, default=2, choices=[1, 2, 3, 4])),
        ("--sample-steps", dict(type=int, default=2, choices=[1, 2, 3, 4, 5, 6, 7, 8])),
        ("--fast-actor-only", dict(action="store_true")), ("--target-fps", dict(type=int, default=30)),
        ("--record", dict(type=Path, default=None)), ("--headless-out", dict(type=Path, default=None)),
        ("--max-frames", dict(type=int, default=0)),
    ):
        ap.add_argument(flag, **kw)
    return ap

def main() -> None:
    ap = build_arg_parser(); args = ap.parse_args()
    try:
        args.out_subdir = validate_subdir_name("--out-subdir", args.out_subdir)
    except ValueError as exc:
        ap.error(str(exc))
    client = LiveEngineClient(resolve_engine_cmd(args))
    try:
        run_headless(args, client) if args.headless_out is not None else run_gui(args, client)
    finally:
        client.close()

if __name__ == "__main__":
    main()
