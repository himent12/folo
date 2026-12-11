#!/usr/bin/env python3
"""Read-only screen/window/video capture and causal PoE2 HUD signal extraction.

STRICTLY READ-ONLY: zero OS input injection and zero game memory reading.
"""

from __future__ import annotations

import contextlib
import ctypes
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageGrab

for _opt in ("av", "mss", "cv2"):
    try:
        globals()[_opt] = __import__(_opt)
    except ImportError:
        globals()[_opt] = None

HUD_W, HUD_H = 1280, 720
WINDOW_TITLE = "FOLO-OMNI LIVE CO-PILOT (READ-ONLY)"

_USER32: Any = None
_DPI_INITIALIZED = False
_WNDENUMPROC: Any = None
_MONITORENUMPROC: Any = None
_MONITORINFO_CLS: Any = None


def finite_float(val: Any, default: float = 0.0) -> float:
    """Return `float(val)` when finite, else `default`."""
    try:
        f = float(val)
        return f if math.isfinite(f) else default
    except (TypeError, ValueError):
        return default


def clamp_unit(val: Any, default: float = 0.0) -> float:
    """Clamp a numeric value into `[0.0, 1.0]` with finite fallback."""
    return max(0.0, min(1.0, finite_float(val, default)))


def validate_subdir_name(flag: str, name: str) -> str:
    """Ensure `name` is a single relative path component (no separators, `..`, or drive prefix)."""
    if (
        not name
        or name in (".", "..")
        or any(c in name for c in "/\\:\x00")
        or Path(name).is_absolute()
        or len(Path(name).parts) != 1
    ):
        raise ValueError(f"invalid {flag} value {name!r}: expected a single relative directory name")
    return name


# ---- Live HUD Orb & Causal Optical-Flow Extractor (pure-NumPy 2D FFT fallback) ----
def parse_poe2_hud_orbs(rgb: np.ndarray) -> tuple[float, float, bool, bool]:
    """Read bottom-left crimson Life Orb & bottom-right sapphire Mana Orb fills in `[0, 1]`.

    Returns `(hp_pct, mana_pct, life_visible, mana_visible)` validating Life and Mana
    independently so an empty Mana orb (`0.0`) or single-orb UI occlusion never freezes
    Life tracking (critical for Life Flask recommendations).
    """
    h, w = rgb.shape[:2]
    y0, y1 = int(h * 0.835), int(h * 0.978)
    lx0, lx1 = int(w * 0.044), int(w * 0.068)
    mx0, mx1 = int(w * 0.922), int(w * 0.952)
    lp = rgb[y0:y1, lx0:lx1].astype(np.float32)
    mp = rgb[y0:y1, mx0:mx1].astype(np.float32)
    if lp.size == 0 or mp.size == 0:
        return 0.85, 0.80, False, False

    red_ex = np.mean(lp[:, :, 0] - np.maximum(lp[:, :, 1], lp[:, :, 2]), axis=1)
    red_v = np.mean(lp[:, :, 0], axis=1)
    blue_ex = np.mean(mp[:, :, 2] - mp[:, :, 0], axis=1)
    blue_v = np.mean(mp[:, :, 2], axis=1)

    life_ok = (red_ex > 22.0) & (red_v > 60.0)
    mana_ok = (blue_ex > 18.0) & (blue_v > 60.0)
    hp = float(np.clip(np.mean(life_ok) / 0.90, 0.0, 1.0))
    mana = float(np.clip(np.mean(mana_ok) / 0.92, 0.0, 1.0))

    bot = max(4, len(life_ok) // 4)
    ctr = rgb[int(h * 0.35) : int(h * 0.65), int(w * 0.35) : int(w * 0.65)].astype(np.float32)
    red_flood = ctr.size > 0 and float(np.mean(ctr[:, :, 0] - np.maximum(ctr[:, :, 1], ctr[:, :, 2]))) > 55.0
    blue_flood = ctr.size > 0 and float(np.mean(ctr[:, :, 2] - np.maximum(ctr[:, :, 0], ctr[:, :, 1]))) > 55.0
    non_flat_frame = ctr.size > 0 and float(np.std(ctr)) > 4.0

    life_liquid = (not red_flood) and (float(np.mean(red_ex[-bot:])) > 24.0) and (hp > 0.02)
    mana_liquid = (not blue_flood) and (float(np.mean(blue_ex[-bot:])) > 18.0) and (mana > 0.02)

    # Dark glassy empty-globe interior (distinct from bright inventory/menu panels).
    life_dark_empty = (
        (not red_flood)
        and float(np.mean(lp[-bot:])) < 58.0
        and float(np.max(np.mean(lp[-bot:], axis=(0, 1)))) < 70.0
    )
    mana_dark_empty = (
        (not blue_flood)
        and float(np.mean(mp[-bot:])) < 58.0
        and float(np.max(np.mean(mp[-bot:], axis=(0, 1)))) < 70.0
    )

    def _has_bezel_contrast(ox0: int, ox1: int, interior_patch: np.ndarray) -> bool:
        ry0 = max(0, int(h * 0.805))
        ry1 = max(ry0 + 1, y0)
        rx0 = max(0, ox0 - max(2, int(w * 0.015)))
        rx1 = min(w, ox1 + max(2, int(w * 0.015)))
        rim = rgb[ry0:ry1, rx0:rx1].astype(np.float32)
        if rim.size == 0:
            return False
        int_lum = float(np.mean(interior_patch))
        return float(np.mean(rim)) > int_lum + 14.0 and float(np.max(rim)) > int_lum + 30.0

    life_bezel = life_dark_empty and non_flat_frame and _has_bezel_contrast(lx0, lx1, lp)
    mana_bezel = mana_dark_empty and non_flat_frame and _has_bezel_contrast(mx0, mx1, mp)

    life_vis = bool(life_liquid or (life_dark_empty and (mana_liquid or life_bezel)))
    mana_vis = bool(mana_liquid or (mana_dark_empty and (life_liquid or mana_bezel)))
    return round(hp, 4), round(mana, 4), life_vis, mana_vis


def phase_correlate_numpy(patch_a: np.ndarray, patch_b: np.ndarray) -> tuple[tuple[float, float], float]:
    """Pure-NumPy 2D FFT cross-power-spectrum phase correlation with parabolic sub-pixel peak."""
    h, w = patch_a.shape
    if h < 4 or w < 4:
        return (0.0, 0.0), 0.0
    pa_f = patch_a.astype(np.float32)
    pb_f = patch_b.astype(np.float32)
    if float(np.std(pa_f)) < 1e-4 or float(np.std(pb_f)) < 1e-4:
        return (0.0, 0.0), 0.0
    win = np.outer(np.hanning(h), np.hanning(w)).astype(np.float32)
    a = (pa_f - float(np.mean(pa_f))) * win
    b = (pb_f - float(np.mean(pb_f))) * win
    cps = np.conj(np.fft.rfft2(a)) * np.fft.rfft2(b)
    mag = np.abs(cps)
    if float(np.max(mag)) < 1e-5:
        return (0.0, 0.0), 0.0
    corr = np.fft.irfft2(cps / np.maximum(mag, 1e-8), s=(h, w))
    py, px = np.unravel_index(int(np.argmax(corr)), (h, w))
    pk = float(corr[py, px])

    def _sub(m1: float, c0: float, p1: float) -> float:
        denom = m1 - 2.0 * c0 + p1
        return 0.0 if abs(denom) < 1e-8 else float(np.clip(0.5 * (m1 - p1) / denom, -0.5, 0.5))

    dx = px + _sub(float(corr[py, (px - 1) % w]), pk, float(corr[py, (px + 1) % w]))
    dy = py + _sub(float(corr[(py - 1) % h, px]), pk, float(corr[(py + 1) % h, px]))
    return (float(dx if dx <= w / 2 else dx - w), float(dy if dy <= h / 2 else dy - h)), max(0.0, pk)


def estimate_camera_flow(gray_a: np.ndarray, gray_b: np.ndarray) -> tuple[float, float, float]:
    """Estimate inverted isometric hero motion `(hero_dx, hero_dy, conf)` on a 160x90 crop."""
    h, w = gray_a.shape
    scale = 240.0 / float(max(1, w))
    quads = (
        (int(h * 0.14), int(h * 0.44), int(w * 0.08), int(w * 0.42)),
        (int(h * 0.14), int(h * 0.44), int(w * 0.58), int(w * 0.86)),
        (int(h * 0.48), int(h * 0.76), int(w * 0.14), int(w * 0.44)),
        (int(h * 0.48), int(h * 0.76), int(w * 0.56), int(w * 0.86)),
    )
    dxs, dys, confs = [], [], []
    for y0, y1, x0, x1 in quads:
        pa, pb = gray_a[y0:y1, x0:x1], gray_b[y0:y1, x0:x1]
        if pa.size < 16 or pb.size < 16 or float(np.std(pa)) < 4.0 or float(np.std(pb)) < 4.0:
            continue
        if cv2 is not None:
            win = np.outer(np.hanning(pa.shape[0]), np.hanning(pa.shape[1])).astype(np.float32)
            pa_z = (pa.astype(np.float32) - float(np.mean(pa))) * win
            pb_z = (pb.astype(np.float32) - float(np.mean(pb))) * win
            (sx, sy), resp = cv2.phaseCorrelate(pa_z, pb_z)
        else:
            (sx, sy), resp = phase_correlate_numpy(pa, pb)
        sx_s, sy_s = float(sx) * scale, float(sy) * scale
        if resp > 0.04 and abs(sx_s) < 28.0 and abs(sy_s) < 22.0:
            dxs.append(-sx_s)
            dys.append(-sy_s)
            confs.append(float(resp))
    return (float(np.median(dxs)), float(np.median(dys)), float(np.mean(confs))) if dxs else (0.0, 0.0, 0.0)


class LiveSignalExtractor:
    """Strictly causal live Life/Mana orb + 160x90 phase-correlation action/flow extractor."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.prev_gray: np.ndarray | None = None
        self.prev_small: np.ndarray | None = None
        self.prev_hp = 0.85
        self.prev_mana = 0.80
        self.prev_spd = 0.0

    def update(self, rgb: np.ndarray) -> tuple[float, float, int, float, bool]:
        hp_r, mana_r, life_vis, mana_vis = parse_poe2_hud_orbs(rgb)
        hp = hp_r if life_vis else self.prev_hp
        mana = mana_r if mana_vis else self.prev_mana
        vis = life_vis or mana_vis
        small = np.asarray(Image.fromarray(rgb).resize((160, 90), Image.Resampling.BILINEAR), dtype=np.float32)
        gray = (0.299 * small[:, :, 0] + 0.587 * small[:, :, 1] + 0.114 * small[:, :, 2]).astype(np.float32)
        act, spd_norm = 0, 0.0
        cur_mean = float(np.mean(gray))
        if self.prev_gray is not None and self.prev_small is not None:
            prev_mean = float(np.mean(self.prev_gray))
            is_blackout = (cur_mean < 6.0) or (prev_mean < 6.0)
            hx, hy, _ = estimate_camera_flow(self.prev_gray, gray)
            spd_px = math.hypot(hx, hy)
            spd_norm = float(np.clip(spd_px / 14.0, 0.0, 1.0))
            if not is_blackout:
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
            else:
                self.prev_spd = 0.0
        self.prev_gray, self.prev_small, self.prev_hp, self.prev_mana = gray, small, hp, mana
        return hp, mana, act, round(spd_norm, 4), vis


# ---- 64-Bit Safe Win32 Read-Only Window & Monitor Discovery ----
def _get_user32():
    """Return a configured `WinDLL('user32', use_last_error=True)` with explicit 64-bit argtypes."""
    global _USER32, _WNDENUMPROC, _MONITORENUMPROC, _MONITORINFO_CLS
    if sys.platform != "win32":
        return None
    if _USER32 is not None:
        return _USER32
    from ctypes import wintypes

    class MONITORINFO(ctypes.Structure):
        _fields_ = [
            ("cbSize", wintypes.DWORD),
            ("rcMonitor", wintypes.RECT),
            ("rcWork", wintypes.RECT),
            ("dwFlags", wintypes.DWORD),
        ]

    _MONITORINFO_CLS = MONITORINFO
    _WNDENUMPROC = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    _MONITORENUMPROC = ctypes.WINFUNCTYPE(
        wintypes.BOOL, wintypes.HMONITOR, wintypes.HDC, ctypes.POINTER(wintypes.RECT), wintypes.LPARAM
    )

    u32 = ctypes.WinDLL("user32", use_last_error=True)
    u32.EnumWindows.argtypes = [_WNDENUMPROC, wintypes.LPARAM]
    u32.EnumWindows.restype = wintypes.BOOL
    u32.IsWindowVisible.argtypes = [wintypes.HWND]
    u32.IsWindowVisible.restype = wintypes.BOOL
    u32.IsIconic.argtypes = [wintypes.HWND]
    u32.IsIconic.restype = wintypes.BOOL
    u32.GetWindowTextLengthW.argtypes = [wintypes.HWND]
    u32.GetWindowTextLengthW.restype = ctypes.c_int
    u32.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
    u32.GetWindowTextW.restype = ctypes.c_int
    u32.GetClientRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
    u32.GetClientRect.restype = wintypes.BOOL
    u32.ClientToScreen.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.POINT)]
    u32.ClientToScreen.restype = wintypes.BOOL
    u32.EnumDisplayMonitors.argtypes = [
        wintypes.HDC, ctypes.POINTER(wintypes.RECT), _MONITORENUMPROC, wintypes.LPARAM
    ]
    u32.EnumDisplayMonitors.restype = wintypes.BOOL
    u32.GetMonitorInfoW.argtypes = [wintypes.HMONITOR, ctypes.POINTER(MONITORINFO)]
    u32.GetMonitorInfoW.restype = wintypes.BOOL
    u32.GetSystemMetrics.argtypes = [ctypes.c_int]
    u32.GetSystemMetrics.restype = ctypes.c_int
    u32.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
    u32.GetWindowThreadProcessId.restype = wintypes.DWORD
    if hasattr(u32, "SetProcessDpiAwarenessContext"):
        u32.SetProcessDpiAwarenessContext.argtypes = [ctypes.c_void_p]
        u32.SetProcessDpiAwarenessContext.restype = wintypes.BOOL
    if hasattr(u32, "SetProcessDPIAware"):
        u32.SetProcessDPIAware.argtypes = []
        u32.SetProcessDPIAware.restype = wintypes.BOOL
    _USER32 = u32
    return _USER32


def enable_dpi_awareness() -> None:
    """Prefer Per-Monitor v2 DPI awareness on Windows, falling back to `SetProcessDPIAware`."""
    global _DPI_INITIALIZED
    if sys.platform != "win32" or _DPI_INITIALIZED:
        return
    _DPI_INITIALIZED = True
    u32 = _get_user32()
    if u32 is None:
        return
    if hasattr(u32, "SetProcessDpiAwarenessContext"):
        with contextlib.suppress(Exception):
            # DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2 = (DPI_AWARENESS_CONTEXT)-4
            if u32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4)):
                return
    if hasattr(u32, "SetProcessDPIAware"):
        with contextlib.suppress(Exception):
            u32.SetProcessDPIAware()


def intersect_rect(
    a: tuple[int, int, int, int], b: tuple[int, int, int, int]
) -> tuple[int, int, int, int] | None:
    """Return the intersection of two `(left, top, right, bottom)` rectangles, or `None` if empty."""
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    return (x0, y0, x1, y1) if (x1 > x0 and y1 > y0) else None


def get_virtual_desktop_rect() -> tuple[int, int, int, int] | None:
    """Return the Windows virtual desktop bounding box `(left, top, right, bottom)`."""
    u32 = _get_user32()
    if u32 is None:
        return None
    vx = int(u32.GetSystemMetrics(76))  # SM_XVIRTUALSCREEN
    vy = int(u32.GetSystemMetrics(77))  # SM_YVIRTUALSCREEN
    vw = int(u32.GetSystemMetrics(78))  # SM_CXVIRTUALSCREEN
    vh = int(u32.GetSystemMetrics(79))  # SM_CYVIRTUALSCREEN
    return (vx, vy, vx + vw, vy + vh) if (vw > 0 and vh > 0) else None


def enum_monitor_rects() -> list[tuple[int, int, int, int]]:
    """Enumerate Windows physical monitor rects `(left, top, right, bottom)`, primary monitor first."""
    u32 = _get_user32()
    if u32 is None:
        return []
    enable_dpi_awareness()
    monitors: list[tuple[bool, tuple[int, int, int, int]]] = []

    def _mon_cb(hmon, _hdc, _lprc, _data):
        mi = _MONITORINFO_CLS()
        mi.cbSize = ctypes.sizeof(_MONITORINFO_CLS)
        if u32.GetMonitorInfoW(hmon, ctypes.byref(mi)):
            rc = mi.rcMonitor
            if rc.right > rc.left and rc.bottom > rc.top:
                monitors.append((bool(mi.dwFlags & 1), (int(rc.left), int(rc.top), int(rc.right), int(rc.bottom))))
        return True

    cb = _MONITORENUMPROC(_mon_cb)
    u32.EnumDisplayMonitors(None, None, cb, 0)
    primary = [r for is_p, r in monitors if is_p]
    others = [r for is_p, r in monitors if not is_p]
    return primary + others


def find_window_client_rect_with_hwnd(title_substr: str) -> tuple[int, tuple[int, int, int, int]] | None:
    """Locate the first visible, non-minimized on-screen Windows `(hwnd, client_rect)` matching `title_substr`.

    Excludes our own process windows (`os.getpid()`) and prefers an exact title match over a substring match.
    """
    u32 = _get_user32()
    if u32 is None:
        return None
    from ctypes import wintypes

    enable_dpi_awareness()
    vdesk = get_virtual_desktop_rect()
    needle = (title_substr or "").strip().lower()
    if not needle:
        return None
    own_pid = os.getpid()
    exact_matches: list[tuple[int, tuple[int, int, int, int]]] = []
    sub_matches: list[tuple[int, tuple[int, int, int, int]]] = []

    def _cb(hwnd, _lp):
        if not u32.IsWindowVisible(hwnd) or u32.IsIconic(hwnd):
            return True
        pid = wintypes.DWORD(0)
        u32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        if int(pid.value) == own_pid:
            return True
        n = int(u32.GetWindowTextLengthW(hwnd))
        if n <= 0:
            return True
        buf = ctypes.create_unicode_buffer(n + 1)
        u32.GetWindowTextW(hwnd, buf, n + 1)
        t = buf.value.strip().lower()
        if WINDOW_TITLE.lower() in t or needle not in t:
            return True
        r = wintypes.RECT()
        if u32.GetClientRect(hwnd, ctypes.byref(r)):
            tl, br = wintypes.POINT(r.left, r.top), wintypes.POINT(r.right, r.bottom)
            if u32.ClientToScreen(hwnd, ctypes.byref(tl)) and u32.ClientToScreen(hwnd, ctypes.byref(br)):
                raw = (int(tl.x), int(tl.y), int(br.x), int(br.y))
                if raw[2] - raw[0] >= 64 and raw[3] - raw[1] >= 64:
                    clipped = intersect_rect(raw, vdesk) if vdesk is not None else raw
                    if clipped is not None and clipped[2] - clipped[0] >= 64 and clipped[3] - clipped[1] >= 64:
                        entry = (int(hwnd), clipped)
                        if t == needle:
                            exact_matches.append(entry)
                            return False
                        sub_matches.append(entry)
        return True

    cb = _WNDENUMPROC(_cb)
    u32.EnumWindows(cb, 0)
    if exact_matches:
        return exact_matches[0]
    return sub_matches[0] if sub_matches else None


def find_window_client_rect(title_substr: str) -> tuple[int, int, int, int] | None:
    """Locate the first visible, non-minimized on-screen Windows client rect matching `title_substr`."""
    res = find_window_client_rect_with_hwnd(title_substr)
    return res[1] if res is not None else None


def parse_region_arg(raw: str) -> tuple[int, int, int, int]:
    """Parse `--region x,y,w,h` into `(left, top, right, bottom)`."""
    parts = [p.strip() for p in raw.split(",")]
    if len(parts) != 4:
        raise ValueError(f"--region expects x,y,w,h (got {raw!r})")
    x, y, w, h = (int(p) for p in parts)
    if w <= 0 or h <= 0:
        raise ValueError(f"--region width and height must be > 0 (got {w}x{h})")
    return (x, y, x + w, y + h)


# ---- Read-Only Screen / Video Sources & MP4 Recorder ----
class ScreenCaptureSource:
    """Read-only pixel grabber supporting `--window`, `--monitor`, or `--region` via mss or ImageGrab."""

    def __init__(
        self,
        *,
        window: str | None = None,
        monitor: int | None = None,
        region: tuple[int, int, int, int] | None = None,
    ) -> None:
        enable_dpi_awareness()
        self.window, self.monitor, self.region, self.status_note = window, monitor, region, ""
        self.target_hwnd: int | None = None
        self.sct = mss.mss() if mss is not None else None
        self._win_monitors: list[tuple[int, int, int, int]] = []
        if monitor is not None:
            if monitor < 1:
                self.close()
                raise ValueError(f"--monitor must be >= 1 (got {monitor})")
            if self.sct is not None:
                n_mon = max(0, len(self.sct.monitors) - 1)
                if monitor > n_mon:
                    self.close()
                    raise ValueError(f"--monitor {monitor} out of range (found {n_mon} monitor(s))")
            elif sys.platform == "win32":
                self._win_monitors = enum_monitor_rects()
                if not self._win_monitors:
                    raise RuntimeError("failed to enumerate Windows monitors via EnumDisplayMonitors")
                if monitor > len(self._win_monitors):
                    raise ValueError(
                        f"--monitor {monitor} out of range (found {len(self._win_monitors)} monitor(s))"
                    )
            elif monitor > 1:
                raise RuntimeError(
                    f"--monitor {monitor} requires `mss` on {sys.platform}; install with `pip install mss`"
                )

    def close(self) -> None:
        if self.sct is not None:
            with contextlib.suppress(Exception):
                self.sct.close()
            self.sct = None

    def _grab(self, bbox: tuple[int, int, int, int] | None) -> Image.Image:
        if self.sct is not None:
            if bbox is None:
                idx = max(1, min(self.monitor or 1, len(self.sct.monitors) - 1))
                mon = self.sct.monitors[idx]
            else:
                mon = {
                    "left": bbox[0],
                    "top": bbox[1],
                    "width": max(1, bbox[2] - bbox[0]),
                    "height": max(1, bbox[3] - bbox[1]),
                }
            raw = self.sct.grab(mon)
            return Image.frombytes("RGB", raw.size, raw.bgra, "raw", "BGRX")
        try:
            img = ImageGrab.grab(bbox=bbox, all_screens=True) if bbox is not None else ImageGrab.grab()
        except TypeError:
            img = ImageGrab.grab(bbox=bbox)
        return img.convert("RGB")

    def read_frame(self) -> Image.Image | None:
        if self.region is not None:
            self.target_hwnd = None
            self.status_note = f"Region {self.region[2]-self.region[0]}x{self.region[3]-self.region[1]}"
            return self._grab(self.region)
        if self.monitor is not None:
            self.target_hwnd = None
            if self.sct is None and sys.platform == "win32":
                rects = enum_monitor_rects() or self._win_monitors
                if self.monitor > len(rects):
                    raise RuntimeError(f"--monitor {self.monitor} no longer available ({len(rects)} found)")
                bbox = rects[self.monitor - 1]
                self.status_note = f"Monitor #{self.monitor} ({bbox[2]-bbox[0]}x{bbox[3]-bbox[1]})"
                return self._grab(bbox)
            self.status_note = f"Monitor #{self.monitor}"
            return self._grab(None)
        assert self.window is not None
        found = find_window_client_rect_with_hwnd(self.window)
        if found is None:
            self.target_hwnd = None
            self.status_note = f"Waiting for window matching '{self.window}'..."
            return None
        hwnd, bbox = found
        self.target_hwnd = hwnd
        self.status_note = f"Window '{self.window}' ({bbox[2]-bbox[0]}x{bbox[3]-bbox[1]})"
        return self._grab(bbox)


class VideoFrameSource:
    """Video file reader via PyAV (`av`) with clean looping and rewind detection."""

    def __init__(self, path: Path, *, loop: bool = True) -> None:
        if av is None:
            raise RuntimeError("`av` (PyAV) is required for --video; install with `pip install av`")
        if not path.is_file():
            raise FileNotFoundError(f"--video file not found: {path}")
        self.path, self.loop = path, loop
        self.container: Any = None
        self.decoder: Any = None
        self.fps = 20.0
        self.status_note = f"Video: {path.name}"
        self.rewound = False
        self.loop_count = 0
        self._last_frame: Image.Image | None = None
        self._play_t0: float | None = None
        self._decoded_idx = -1
        self._open()

    def _open(self) -> None:
        self.close()
        self.container = av.open(str(self.path))
        if self.container.streams.video[0].average_rate:
            self.fps = max(1.0, float(self.container.streams.video[0].average_rate))
        self.decoder = self.container.decode(video=0)
        self._decoded_idx = -1
        self._play_t0 = None

    def reset_clock(self) -> None:
        """Re-anchor real-time playback clock (e.g., when resuming from GUI pause)."""
        self._play_t0 = None

    def read_frame(self) -> Image.Image | None:
        for attempt in range(2 if self.loop else 1):
            if self.decoder is None:
                return None
            try:
                fr = next(self.decoder).to_image().convert("RGB")
                self._decoded_idx = getattr(self, "_decoded_idx", -1) + 1
                self._last_frame = fr
                return fr
            except StopIteration:
                if not self.loop or attempt > 0:
                    return None
                self._open()
                self.rewound = True
                self.loop_count += 1
        return None

    def read_frame_realtime(self, now: float | None = None) -> Image.Image | None:
        """Return the video frame matching real-time wall-clock playback at `self.fps`."""
        ts = time.monotonic() if now is None else float(now)
        if self._play_t0 is None or self._decoded_idx < 0:
            self._play_t0 = ts - (max(0, self._decoded_idx) / self.fps if self._decoded_idx >= 0 else 0.0)
            if self._decoded_idx < 0:
                return self.read_frame()
        target_idx = int((ts - self._play_t0) * self.fps)
        if target_idx <= self._decoded_idx and self._last_frame is not None:
            return self._last_frame
        steps = min(max(1, target_idx - self._decoded_idx), max(4, int(round(self.fps))))
        fr: Image.Image | None = self._last_frame
        prev_loops = self.loop_count
        for _ in range(steps):
            nxt = self.read_frame()
            if nxt is None:
                return None
            fr = nxt
            if self.loop_count != prev_loops:
                self._play_t0 = ts
                break
        return fr

    def consume_rewound(self) -> bool:
        """Return True once after the video wrapped from EOF back to frame 0."""
        if self.rewound:
            self.rewound = False
            return True
        return False

    def close(self) -> None:
        if self.container is not None:
            with contextlib.suppress(Exception):
                self.container.close()
            self.container = self.decoder = None


class Mp4Recorder:
    """H.264 MP4 encoder via PyAV (`av`) for `--headless-out` and `[R]` recording."""

    def __init__(self, path: Path, fps: int = 20) -> None:
        if av is None:
            raise RuntimeError("`av` (PyAV) is required for MP4 recording; install with `pip install av`")
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path, self.frames = path, 0
        self.container = av.open(str(path), mode="w", options={"movflags": "+faststart"})
        self.stream = self.container.add_stream("libx264", rate=max(1, int(fps)))
        self.stream.width, self.stream.height, self.stream.pix_fmt = HUD_W, HUD_H, "yuv420p"
        self.stream.options = {"crf": "18", "preset": "veryfast"}

    def write(self, img: Image.Image) -> None:
        im = img if img.size == (HUD_W, HUD_H) else img.resize((HUD_W, HUD_H), Image.Resampling.BILINEAR)
        for pkt in self.stream.encode(av.VideoFrame.from_image(im)):
            self.container.mux(pkt)
        self.frames += 1

    def close(self) -> None:
        for pkt in self.stream.encode():
            self.container.mux(pkt)
        self.container.close()
