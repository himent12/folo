#!/usr/bin/env python3
"""Transparent, fail-safe user-space Windows `SendInput` controller for 60+ Hz FOLO-Omni control.

STRICT BOUNDARIES:
- Uses ONLY standard OS user-space `SendInput` + foreground window geometry APIs.
- ZERO game process memory reading, ZERO DLL injection, ZERO hooking, ZERO anti-cheat bypass.
- DRY-RUN / DISARMED by default: emits zero OS inputs unless explicitly constructed with
  `enable_control=True` AND armed by the user (`F8`).
- Automatic safety disarms:
  1. `F8` toggles arm/disarm; `F9` or `Esc` immediately disarms and releases all held keys.
  2. Foreground window-focus guard: dispatches ONLY while the configured target window is focused
     and immediately releases all held keys on focus loss.
  3. Human mouse-takeover pause: if the user physically moves the mouse more than `takeover_px`
     away from the controller's last position, pauses input dispatch and releases held buttons.
  4. `atexit` + `close()` guaranteed `release_all()` so no key or mouse button can stay stuck.
"""

from __future__ import annotations

import atexit
import math
import os
import sys
import threading
import time
import weakref
from dataclasses import dataclass, field
from typing import Any, Protocol

# Standard IBM PC Set-1 hardware scan codes (used with KEYEVENTF_SCANCODE in Win32 SendInput).
SCAN_CODES: dict[str, int] = {
    "esc": 0x01,
    "1": 0x02, "2": 0x03, "3": 0x04, "4": 0x05, "5": 0x06,
    "q": 0x10, "w": 0x11, "e": 0x12, "r": 0x13, "t": 0x14,
    "a": 0x1E, "s": 0x1F, "d": 0x20, "f": 0x21, "g": 0x22,
    "z": 0x2C, "x": 0x2D, "c": 0x2E, "v": 0x2F,
    "space": 0x39,
    "lshift": 0x2A,
    "lctrl": 0x1D,
}

VK_F8 = 0x77
VK_F9 = 0x78
VK_ESCAPE = 0x1B

DEFAULT_KEYBINDS: dict[str, str] = {
    "primary_attack": "LMB",
    "secondary_skill": "RMB",
    "skill_burst": "q",
    "dodge_roll": "space",
    "life_flask": "1",
    "move_w": "w",
    "move_a": "a",
    "move_s": "s",
    "move_d": "d",
}


class InputBackend(Protocol):
    """Abstract user-space input backend (real Win32 `SendInput` or mocked test backend)."""

    def move_mouse_abs(self, x: int, y: int) -> Any: ...
    def mouse_button(self, button: str, down: bool) -> Any: ...
    def key_event(self, key: str, down: bool) -> Any: ...
    def get_cursor_pos(self) -> tuple[int, int] | None: ...
    def get_focused_window_rect(self, title_substr: str, target_hwnd: int | None = None) -> tuple[int, int, int, int] | None: ...
    def poll_hotkey_edges(self) -> tuple[bool, bool]: ...


class NoOpInputBackend:
    """Safe no-op backend used in dry-run, video replay, and non-Windows environments."""

    def move_mouse_abs(self, x: int, y: int) -> None:
        pass

    def mouse_button(self, button: str, down: bool) -> None:
        pass

    def key_event(self, key: str, down: bool) -> None:
        pass

    def get_cursor_pos(self) -> tuple[int, int] | None:
        return None

    def get_focused_window_rect(self, title_substr: str, target_hwnd: int | None = None) -> tuple[int, int, int, int] | None:
        return None

    def poll_hotkey_edges(self) -> tuple[bool, bool]:
        return False, False


class Win32SendInputBackend:
    """Standard Win32 user-space `SendInput` + foreground window geometry backend."""

    def __init__(self) -> None:
        if sys.platform != "win32":
            raise RuntimeError("Win32SendInputBackend is only available on Windows")
        import ctypes
        from ctypes import wintypes

        try:
            from live_poe2_capture import enable_dpi_awareness
            enable_dpi_awareness()
        except Exception:
            pass

        self._ctypes = ctypes
        self._u32 = ctypes.WinDLL("user32", use_last_error=True)
        self._prev_f8 = False
        self._prev_kill = False

        ulong_ptr = ctypes.c_uint64 if ctypes.sizeof(ctypes.c_void_p) == 8 else ctypes.c_uint32

        class MOUSEINPUT(ctypes.Structure):
            _fields_ = [
                ("dx", wintypes.LONG),
                ("dy", wintypes.LONG),
                ("mouseData", wintypes.DWORD),
                ("dwFlags", wintypes.DWORD),
                ("time", wintypes.DWORD),
                ("dwExtraInfo", ulong_ptr),
            ]

        class KEYBDINPUT(ctypes.Structure):
            _fields_ = [
                ("wVk", wintypes.WORD),
                ("wScan", wintypes.WORD),
                ("dwFlags", wintypes.DWORD),
                ("time", wintypes.DWORD),
                ("dwExtraInfo", ulong_ptr),
            ]

        class HARDWAREINPUT(ctypes.Structure):
            _fields_ = [
                ("uMsg", wintypes.DWORD),
                ("wParamL", wintypes.WORD),
                ("wParamH", wintypes.WORD),
            ]

        class _INPUTUNION(ctypes.Union):
            _fields_ = [("mi", MOUSEINPUT), ("ki", KEYBDINPUT), ("hi", HARDWAREINPUT)]

        class INPUT(ctypes.Structure):
            _fields_ = [("type", wintypes.DWORD), ("u", _INPUTUNION)]

        self._MOUSEINPUT = MOUSEINPUT
        self._KEYBDINPUT = KEYBDINPUT
        self._INPUTUNION = _INPUTUNION
        self._INPUT = INPUT
        self._POINT = wintypes.POINT
        self._RECT = wintypes.RECT

        u32 = self._u32
        u32.SendInput.argtypes = [wintypes.UINT, ctypes.POINTER(INPUT), ctypes.c_int]
        u32.SendInput.restype = wintypes.UINT
        u32.GetSystemMetrics.argtypes = [ctypes.c_int]
        u32.GetSystemMetrics.restype = ctypes.c_int
        u32.GetCursorPos.argtypes = [ctypes.POINTER(wintypes.POINT)]
        u32.GetCursorPos.restype = wintypes.BOOL
        u32.GetForegroundWindow.argtypes = []
        u32.GetForegroundWindow.restype = wintypes.HWND
        u32.GetWindowTextLengthW.argtypes = [wintypes.HWND]
        u32.GetWindowTextLengthW.restype = ctypes.c_int
        u32.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
        u32.GetWindowTextW.restype = ctypes.c_int
        u32.GetClientRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
        u32.GetClientRect.restype = wintypes.BOOL
        u32.ClientToScreen.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.POINT)]
        u32.ClientToScreen.restype = wintypes.BOOL
        u32.GetAsyncKeyState.argtypes = [ctypes.c_int]
        u32.GetAsyncKeyState.restype = ctypes.c_short
        u32.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
        u32.GetWindowThreadProcessId.restype = wintypes.DWORD
        self._own_pid = os.getpid()
        # Prime GetAsyncKeyState LSB press bits so pre-launch presses do not spuriously fire.
        self._prev_f8 = bool(u32.GetAsyncKeyState(VK_F8) & 0x8000)
        _ = u32.GetAsyncKeyState(VK_F9)
        _ = u32.GetAsyncKeyState(VK_ESCAPE)

    def _send(self, inp: Any) -> bool:
        sent = int(self._u32.SendInput(1, self._ctypes.byref(inp), self._ctypes.sizeof(self._INPUT)))
        return sent == 1

    def move_mouse_abs(self, x: int, y: int) -> bool:
        vx = self._u32.GetSystemMetrics(76)  # SM_XVIRTUALSCREEN
        vy = self._u32.GetSystemMetrics(77)  # SM_YVIRTUALSCREEN
        vw = max(1, self._u32.GetSystemMetrics(78))  # SM_CXVIRTUALSCREEN
        vh = max(1, self._u32.GetSystemMetrics(79))  # SM_CYVIRTUALSCREEN
        nx = int(round(((x - vx) * 65535.0) / max(1, vw - 1)))
        ny = int(round(((y - vy) * 65535.0) / max(1, vh - 1)))
        nx = max(0, min(65535, nx))
        ny = max(0, min(65535, ny))
        # MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK
        mi = self._MOUSEINPUT(nx, ny, 0, 0x0001 | 0x8000 | 0x4000, 0, 0)
        return self._send(self._INPUT(0, self._INPUTUNION(mi=mi)))

    def mouse_button(self, button: str, down: bool) -> bool:
        b = button.upper()
        if b == "LMB":
            flag = 0x0002 if down else 0x0004
        elif b == "RMB":
            flag = 0x0008 if down else 0x0010
        elif b == "MMB":
            flag = 0x0020 if down else 0x0040
        else:
            return False
        mi = self._MOUSEINPUT(0, 0, 0, flag, 0, 0)
        return self._send(self._INPUT(0, self._INPUTUNION(mi=mi)))

    def key_event(self, key: str, down: bool) -> bool:
        sc = SCAN_CODES.get(key.lower())
        if sc is None:
            return False
        flags = 0x0008 | (0x0000 if down else 0x0002)  # KEYEVENTF_SCANCODE [| KEYEVENTF_KEYUP]
        ki = self._KEYBDINPUT(0, sc, flags, 0, 0)
        return self._send(self._INPUT(1, self._INPUTUNION(ki=ki)))

    def get_cursor_pos(self) -> tuple[int, int] | None:
        pt = self._POINT()
        if not self._u32.GetCursorPos(self._ctypes.byref(pt)):
            return None
        return (int(pt.x), int(pt.y))

    def get_focused_window_rect(self, title_substr: str, target_hwnd: int | None = None) -> tuple[int, int, int, int] | None:
        needle = (title_substr or "").strip().lower()
        if not needle or target_hwnd is None:
            return None
        hwnd = self._u32.GetForegroundWindow()
        if not hwnd or int(hwnd) != int(target_hwnd):
            return None
        pid = self._ctypes.c_uint32(0)
        self._u32.GetWindowThreadProcessId(hwnd, self._ctypes.byref(pid))
        if int(pid.value) == self._own_pid:
            return None
        n = self._u32.GetWindowTextLengthW(hwnd)
        if n <= 0:
            return None
        buf = self._ctypes.create_unicode_buffer(n + 1)
        self._u32.GetWindowTextW(hwnd, buf, n + 1)
        if needle not in buf.value.lower():
            return None
        rc = self._RECT()
        if not self._u32.GetClientRect(hwnd, self._ctypes.byref(rc)):
            return None
        tl, br = self._POINT(rc.left, rc.top), self._POINT(rc.right, rc.bottom)
        if not (self._u32.ClientToScreen(hwnd, self._ctypes.byref(tl)) and self._u32.ClientToScreen(hwnd, self._ctypes.byref(br))):
            return None
        # Clip to the virtual desktop identically to `find_window_client_rect_with_hwnd()` so
        # normalized `(aim_x, aim_y)` coordinates map strictly onto the visible captured pixels.
        vx = int(self._u32.GetSystemMetrics(76))
        vy = int(self._u32.GetSystemMetrics(77))
        vw = int(self._u32.GetSystemMetrics(78))
        vh = int(self._u32.GetSystemMetrics(79))
        x0, y0, x1, y1 = int(tl.x), int(tl.y), int(br.x), int(br.y)
        if vw > 0 and vh > 0:
            x0, y0 = max(x0, vx), max(y0, vy)
            x1, y1 = min(x1, vx + vw), min(y1, vy + vh)
        w, h = x1 - x0, y1 - y0
        if w <= 16 or h <= 16:
            return None
        return (x0, y0, w, h)

    def poll_hotkey_edges(self) -> tuple[bool, bool]:
        """Return `(f8_rising_edge, kill_active)`.

        `kill_active` checks BOTH `0x8000` (currently held) and `0x0001` (pressed since last poll)
        on `VK_F9` and `VK_ESCAPE` so even a brief tap during a blocked RPC is never missed and
        holding a kill key always suppresses `F8` arming.
        """
        f8_state = int(self._u32.GetAsyncKeyState(VK_F8))
        f9_state = int(self._u32.GetAsyncKeyState(VK_F9))
        esc_state = int(self._u32.GetAsyncKeyState(VK_ESCAPE))
        f8_down = bool(f8_state & 0x8000)
        f8_edge = (f8_down and not self._prev_f8) or (not self._prev_f8 and bool(f8_state & 0x0001))
        self._prev_f8 = f8_down
        kill_active = bool((f9_state & 0x8001) or (esc_state & 0x8001))
        return f8_edge, kill_active


@dataclass
class ControllerConfig:
    """Configuration & fail-safe thresholds for `DesktopController`."""

    enable_control: bool = False
    window_title: str = "Path of Exile 2"
    move_style: str = "wasd"  # "wasd" or "click"
    keybinds: dict[str, str] = field(default_factory=lambda: dict(DEFAULT_KEYBINDS))
    flask_cooldown_s: float = 0.90
    dodge_cooldown_s: float = 0.45
    burst_cooldown_s: float = 0.65
    tap_duration_s: float = 0.045
    takeover_px: float = 120.0
    takeover_pause_s: float = 1.50
    cursor_deadzone_px: float = 4.0


class DesktopController:
    """Fail-safe 60+ Hz controller translating `FLR1` `control` payloads to user-space inputs."""

    def __init__(
        self,
        config: ControllerConfig | None = None,
        *,
        backend: InputBackend | None = None,
        clock: Any = time.monotonic,
    ) -> None:
        self.cfg = config if config is not None else ControllerConfig()
        if self.cfg.move_style not in ("wasd", "click"):
            raise ValueError(f"invalid move_style {self.cfg.move_style!r}: expected 'wasd' or 'click'")
        self._clock = clock
        self._lock = threading.RLock()
        if backend is not None:
            self._backend: InputBackend = backend
            self._uses_global_hotkeys = False
        elif self.cfg.enable_control and sys.platform == "win32":
            self._backend = Win32SendInputBackend()
            self._uses_global_hotkeys = True
        else:
            self._backend = NoOpInputBackend()
            self._uses_global_hotkeys = False

        self._armed = False
        self._closed = False
        self._target_hwnd: int | None = None
        self._held_keys: set[str] = set()
        self._held_mouse: set[str] = set()
        self._tap_until: dict[str, float] = {}
        self._last_trigger: dict[str, float] = {}
        self._last_sent_cursor: tuple[int, int] | None = None
        self._takeover_until: float = 0.0
        self._status = "DRY-RUN" if not self.cfg.enable_control else "DISARMED [F8]"
        ref = weakref.ref(self)

        def _cleanup() -> None:
            inst = ref()
            if inst is not None:
                inst.release_all()

        self._atexit_cb = _cleanup
        atexit.register(self._atexit_cb)

    @property
    def enabled(self) -> bool:
        return bool(self.cfg.enable_control)

    @property
    def uses_global_hotkeys(self) -> bool:
        return self._uses_global_hotkeys

    @property
    def armed(self) -> bool:
        with self._lock:
            return self._armed and self.cfg.enable_control and not self._closed

    @property
    def status_label(self) -> str:
        with self._lock:
            return self._status

    def set_armed(self, on: bool) -> None:
        with self._lock:
            if not self.cfg.enable_control or self._closed:
                self._armed = False
                self._status = "CLOSED" if self._closed else "DRY-RUN"
                return
            want = bool(on)
            released = True
            if not want and (self._armed or self._held_keys or self._held_mouse):
                released = self.release_all()
            self._armed = want
            self._last_sent_cursor = None
            self._takeover_until = 0.0
            if want:
                self._status = "ARMED [F8]"
            else:
                self._status = "DISARMED [F8]" if released else "RELEASE RETRY"

    def toggle_armed(self) -> bool:
        with self._lock:
            self.set_armed(not self._armed)
            return self._armed

    def set_target_hwnd(self, hwnd: int | None) -> None:
        """Bind input focus checks strictly to the exact captured window `HWND`."""
        with self._lock:
            if hwnd != self._target_hwnd and (self._armed or self._held_keys or self._held_mouse):
                self.release_all()
            self._target_hwnd = hwnd

    def poll_global_hotkeys(self) -> None:
        with self._lock:
            if not self.cfg.enable_control or self._closed:
                return
            f8_edge, kill_active = self._backend.poll_hotkey_edges()
            # Kill-switch ALWAYS dominates F8 — even when disarmed or pressed simultaneously.
            if kill_active:
                was_armed_or_killed = self._armed or self._status == "KILLED [F9/ESC]"
                self.set_armed(False)
                if was_armed_or_killed and self._status != "RELEASE RETRY":
                    self._status = "KILLED [F9/ESC]"
            elif f8_edge:
                self.toggle_armed()
            # Retry any pending failed releases even while disarmed or during blocked RPCs.
            if not self._armed and (self._held_keys or self._held_mouse):
                if self.release_all():
                    if self._status == "RELEASE RETRY":
                        self._status = "DISARMED [F8]"
                else:
                    self._status = "RELEASE RETRY"

    def _set_bind(self, bind_val: str, down: bool) -> bool:
        b = bind_val.strip()
        if not b:
            return True
        up = b.upper()
        if up in ("LMB", "RMB", "MMB"):
            if down and up not in self._held_mouse:
                ok = self._backend.mouse_button(up, True)
                if ok is not False:
                    self._held_mouse.add(up)
                return ok is not False
            if not down and up in self._held_mouse:
                ok = self._backend.mouse_button(up, False)
                if ok is not False:
                    self._held_mouse.discard(up)
                    return True
                return False
            return True
        kl = b.lower()
        if down and kl not in self._held_keys:
            ok = self._backend.key_event(kl, True)
            if ok is not False:
                self._held_keys.add(kl)
            return ok is not False
        if not down and kl in self._held_keys:
            ok = self._backend.key_event(kl, False)
            if ok is not False:
                self._held_keys.discard(kl)
                return True
            return False
        return True

    def release_all(self) -> bool:
        """Attempt to release every held keyboard key and mouse button; retain failures for retry."""
        all_ok = True
        with self._lock:
            for mb in list(self._held_mouse):
                try:
                    ok = self._backend.mouse_button(mb, False)
                    if ok is False:
                        all_ok = False
                    else:
                        self._held_mouse.discard(mb)
                except Exception:
                    all_ok = False
            for k in list(self._held_keys):
                try:
                    ok = self._backend.key_event(k, False)
                    if ok is False:
                        all_ok = False
                    else:
                        self._held_keys.discard(k)
                except Exception:
                    all_ok = False
            self._tap_until.clear()
            self._last_sent_cursor = None
        return all_ok

    def close(self) -> None:
        with self._lock:
            self._closed = True
            self._armed = False
            released = self.release_all()
            self._status = "CLOSED" if released else "RELEASE RETRY"
        if released:
            try:
                atexit.unregister(self._atexit_cb)
            except Exception:
                pass

    def apply(self, tel: dict[str, Any] | None) -> str:
        """Apply one 60 Hz telemetry/control tick safely; returns the live controller status label."""
        with self._lock:
            now = float(self._clock())
            self.poll_global_hotkeys()
            if not self.cfg.enable_control:
                self._status = "DRY-RUN"
                return self._status
            if not self.armed:
                if self.release_all():
                    if self._status == "RELEASE RETRY":
                        self._status = "DISARMED [F8]"
                else:
                    self._status = "RELEASE RETRY"
                return self._status

            rect = self._backend.get_focused_window_rect(self.cfg.window_title, self._target_hwnd)
            if rect is None:
                ok = self.release_all()
                self._status = "UNFOCUSED" if ok else "RELEASE RETRY"
                return self._status

            # Human mouse-takeover guard: pause immediately if the human physically grabs the mouse.
            cur_pos = self._backend.get_cursor_pos()
            if self._last_sent_cursor is not None and cur_pos is not None:
                moved = math.hypot(cur_pos[0] - self._last_sent_cursor[0], cur_pos[1] - self._last_sent_cursor[1])
                if moved > self.cfg.takeover_px:
                    ok = self.release_all()
                    self._takeover_until = now + self.cfg.takeover_pause_s
                    self._status = "USER OVERRIDE" if ok else "RELEASE RETRY"
                    return self._status
            if now < self._takeover_until:
                ok = self.release_all()
                self._status = "USER OVERRIDE" if ok else "RELEASE RETRY"
                return self._status

            if not isinstance(tel, dict) or not _strict_bool(tel.get("recommendation_valid", True), False):
                ok = self.release_all()
                self._status = "ARMED · WAIT" if ok else "RELEASE RETRY"
                return self._status
            ctrl = tel.get("control")
            if not isinstance(ctrl, dict):
                ok = self.release_all()
                self._status = "ARMED · NO CTRL" if ok else "RELEASE RETRY"
                return self._status

            buttons = ctrl.get("buttons") if isinstance(ctrl.get("buttons"), dict) else {}
            rx, ry, rw, rh = rect
            aim_x = _unit(ctrl.get("aim_x"), 0.5)
            aim_y = _unit(ctrl.get("aim_y"), 0.46)
            tx = int(round(rx + aim_x * max(0, rw - 1)))
            ty = int(round(ry + aim_y * max(0, rh - 1)))
            if self._last_sent_cursor is None or math.hypot(tx - self._last_sent_cursor[0], ty - self._last_sent_cursor[1]) >= self.cfg.cursor_deadzone_px:
                if self._backend.move_mouse_abs(tx, ty) is not False:
                    self._last_sent_cursor = (tx, ty)

            kb = self.cfg.keybinds
            release_ok = True
            # Edge-triggered cooldown taps (`life_flask`, `dodge_roll`, `skill_burst`).
            for slot, cd_s in (
                ("life_flask", self.cfg.flask_cooldown_s),
                ("dodge_roll", self.cfg.dodge_cooldown_s),
                ("skill_burst", self.cfg.burst_cooldown_s),
            ):
                bind_val = kb.get(slot, "")
                want = _strict_bool(buttons.get(slot), False)
                last_t = self._last_trigger.get(slot)
                if want and (last_t is None or (now - last_t) >= cd_s):
                    self._last_trigger[slot] = now
                    self._tap_until[slot] = now + self.cfg.tap_duration_s
                tap_end = self._tap_until.get(slot)
                active_tap = tap_end is not None and now < tap_end
                if not active_tap and not self._set_bind(bind_val, False):
                    release_ok = False
                elif active_tap:
                    self._set_bind(bind_val, True)

            # Continuous held binds (`WASD` movement or click-to-move, plus primary/secondary attack).
            if self.cfg.move_style == "wasd":
                for slot in ("move_w", "move_a", "move_s", "move_d"):
                    want_s = _strict_bool(buttons.get(slot), False)
                    if not self._set_bind(kb.get(slot, ""), want_s) and not want_s:
                        release_ok = False
                w_pri = _strict_bool(buttons.get("primary_attack"), False)
                w_sec = _strict_bool(buttons.get("secondary_skill"), False)
                if not self._set_bind(kb.get("primary_attack", "LMB"), w_pri) and not w_pri:
                    release_ok = False
                if not self._set_bind(kb.get("secondary_skill", "RMB"), w_sec) and not w_sec:
                    release_ok = False
            else:
                # Click-to-move: hold LMB when moving or primary attacking; release WASD keys.
                for slot in ("move_w", "move_a", "move_s", "move_d"):
                    if not self._set_bind(kb.get(slot, ""), False):
                        release_ok = False
                moving = any(_strict_bool(buttons.get(s), False) for s in ("move_w", "move_a", "move_s", "move_d"))
                w_pri = moving or _strict_bool(buttons.get("primary_attack"), False)
                w_sec = _strict_bool(buttons.get("secondary_skill"), False)
                if not self._set_bind(kb.get("primary_attack", "LMB"), w_pri) and not w_pri:
                    release_ok = False
                if not self._set_bind(kb.get("secondary_skill", "RMB"), w_sec) and not w_sec:
                    release_ok = False

            self._status = "ARMED [F8]" if release_ok else "RELEASE RETRY"
            return self._status


def _strict_bool(val: Any, default: bool = False) -> bool:
    return val if isinstance(val, bool) else default


def _unit(val: Any, default: float) -> float:
    if isinstance(val, bool):
        return default
    try:
        f = float(val)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(f):
        return default
    return max(0.0, min(1.0, f))
