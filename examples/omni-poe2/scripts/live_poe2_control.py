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

    def move_mouse_abs(self, x: int, y: int) -> None: ...
    def mouse_button(self, button: str, down: bool) -> None: ...
    def key_event(self, key: str, down: bool) -> None: ...
    def get_cursor_pos(self) -> tuple[int, int] | None: ...
    def get_focused_window_rect(self, title_substr: str) -> tuple[int, int, int, int] | None: ...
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

    def get_focused_window_rect(self, title_substr: str) -> tuple[int, int, int, int] | None:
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

    def _send(self, inp: Any) -> None:
        self._u32.SendInput(1, self._ctypes.byref(inp), self._ctypes.sizeof(self._INPUT))

    def move_mouse_abs(self, x: int, y: int) -> None:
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
        self._send(self._INPUT(0, self._INPUTUNION(mi=mi)))

    def mouse_button(self, button: str, down: bool) -> None:
        b = button.upper()
        if b == "LMB":
            flag = 0x0002 if down else 0x0004
        elif b == "RMB":
            flag = 0x0008 if down else 0x0010
        elif b == "MMB":
            flag = 0x0020 if down else 0x0040
        else:
            return
        mi = self._MOUSEINPUT(0, 0, 0, flag, 0, 0)
        self._send(self._INPUT(0, self._INPUTUNION(mi=mi)))

    def key_event(self, key: str, down: bool) -> None:
        sc = SCAN_CODES.get(key.lower())
        if sc is None:
            return
        flags = 0x0008 | (0x0000 if down else 0x0002)  # KEYEVENTF_SCANCODE [| KEYEVENTF_KEYUP]
        ki = self._KEYBDINPUT(0, sc, flags, 0, 0)
        self._send(self._INPUT(1, self._INPUTUNION(ki=ki)))

    def get_cursor_pos(self) -> tuple[int, int] | None:
        pt = self._POINT()
        if not self._u32.GetCursorPos(self._ctypes.byref(pt)):
            return None
        return (int(pt.x), int(pt.y))

    def get_focused_window_rect(self, title_substr: str) -> tuple[int, int, int, int] | None:
        needle = (title_substr or "").strip().lower()
        if not needle:
            return None
        hwnd = self._u32.GetForegroundWindow()
        if not hwnd:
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
        w, h = int(br.x - tl.x), int(br.y - tl.y)
        if w <= 16 or h <= 16:
            return None
        return (int(tl.x), int(tl.y), w, h)

    def poll_hotkey_edges(self) -> tuple[bool, bool]:
        f8 = bool(self._u32.GetAsyncKeyState(VK_F8) & 0x8000)
        kill = bool((self._u32.GetAsyncKeyState(VK_F9) & 0x8000) or (self._u32.GetAsyncKeyState(VK_ESCAPE) & 0x8000))
        f8_edge = f8 and not self._prev_f8
        kill_edge = kill and not self._prev_kill
        self._prev_f8, self._prev_kill = f8, kill
        return f8_edge, kill_edge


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
            if not want and self._armed:
                self.release_all()
            self._armed = want
            self._last_sent_cursor = None
            self._takeover_until = 0.0
            self._status = "ARMED [F8]" if want else "DISARMED [F8]"

    def toggle_armed(self) -> bool:
        with self._lock:
            self.set_armed(not self._armed)
            return self._armed

    def poll_global_hotkeys(self) -> None:
        with self._lock:
            if not self.cfg.enable_control or self._closed:
                return
            f8_edge, kill_edge = self._backend.poll_hotkey_edges()
            if kill_edge and self._armed:
                self.set_armed(False)
                self._status = "KILLED [F9/ESC]"
            elif f8_edge:
                self.toggle_armed()

    def _set_bind(self, bind_val: str, down: bool) -> None:
        b = bind_val.strip()
        if not b:
            return
        up = b.upper()
        if up in ("LMB", "RMB", "MMB"):
            if down and up not in self._held_mouse:
                self._backend.mouse_button(up, True)
                self._held_mouse.add(up)
            elif not down and up in self._held_mouse:
                self._backend.mouse_button(up, False)
                self._held_mouse.discard(up)
        else:
            kl = b.lower()
            if down and kl not in self._held_keys:
                self._backend.key_event(kl, True)
                self._held_keys.add(kl)
            elif not down and kl in self._held_keys:
                self._backend.key_event(kl, False)
                self._held_keys.discard(kl)

    def release_all(self) -> None:
        """Unconditionally release every held keyboard key and mouse button."""
        with self._lock:
            for mb in list(self._held_mouse):
                try:
                    self._backend.mouse_button(mb, False)
                except Exception:
                    pass
                self._held_mouse.discard(mb)
            for k in list(self._held_keys):
                try:
                    self._backend.key_event(k, False)
                except Exception:
                    pass
                self._held_keys.discard(k)
            self._tap_until.clear()
            self._last_sent_cursor = None

    def close(self) -> None:
        with self._lock:
            self._closed = True
            self._armed = False
            self.release_all()
            self._status = "CLOSED"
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
                self.release_all()
                return self._status

            rect = self._backend.get_focused_window_rect(self.cfg.window_title)
            if rect is None:
                self.release_all()
                self._status = "UNFOCUSED"
                return self._status

            # Human mouse-takeover guard: pause immediately if the human physically grabs the mouse.
            cur_pos = self._backend.get_cursor_pos()
            if self._last_sent_cursor is not None and cur_pos is not None:
                moved = math.hypot(cur_pos[0] - self._last_sent_cursor[0], cur_pos[1] - self._last_sent_cursor[1])
                if moved > self.cfg.takeover_px:
                    self.release_all()
                    self._takeover_until = now + self.cfg.takeover_pause_s
                    self._status = "USER OVERRIDE"
                    return self._status
            if now < self._takeover_until:
                self.release_all()
                self._status = "USER OVERRIDE"
                return self._status

            if not tel or not bool(tel.get("recommendation_valid", True)):
                self.release_all()
                self._status = "ARMED · WAIT"
                return self._status
            ctrl = tel.get("control")
            if not isinstance(ctrl, dict):
                self.release_all()
                self._status = "ARMED · NO CTRL"
                return self._status

            buttons = ctrl.get("buttons") if isinstance(ctrl.get("buttons"), dict) else {}
            rx, ry, rw, rh = rect
            aim_x = _unit(ctrl.get("aim_x"), 0.5)
            aim_y = _unit(ctrl.get("aim_y"), 0.46)
            tx = int(round(rx + aim_x * max(0, rw - 1)))
            ty = int(round(ry + aim_y * max(0, rh - 1)))
            if self._last_sent_cursor is None or math.hypot(tx - self._last_sent_cursor[0], ty - self._last_sent_cursor[1]) >= self.cfg.cursor_deadzone_px:
                self._backend.move_mouse_abs(tx, ty)
                self._last_sent_cursor = (tx, ty)

            kb = self.cfg.keybinds
            # Edge-triggered cooldown taps (`life_flask`, `dodge_roll`, `skill_burst`).
            for slot, cd_s in (
                ("life_flask", self.cfg.flask_cooldown_s),
                ("dodge_roll", self.cfg.dodge_cooldown_s),
                ("skill_burst", self.cfg.burst_cooldown_s),
            ):
                bind_val = kb.get(slot, "")
                want = bool(buttons.get(slot, False))
                last_t = self._last_trigger.get(slot)
                if want and (last_t is None or (now - last_t) >= cd_s):
                    self._last_trigger[slot] = now
                    self._tap_until[slot] = now + self.cfg.tap_duration_s
                tap_end = self._tap_until.get(slot)
                active_tap = tap_end is not None and now < tap_end
                self._set_bind(bind_val, active_tap)

            # Continuous held binds (`WASD` movement or click-to-move, plus primary/secondary attack).
            if self.cfg.move_style == "wasd":
                for slot in ("move_w", "move_a", "move_s", "move_d"):
                    self._set_bind(kb.get(slot, ""), bool(buttons.get(slot, False)))
                self._set_bind(kb.get("primary_attack", "LMB"), bool(buttons.get("primary_attack", False)))
                self._set_bind(kb.get("secondary_skill", "RMB"), bool(buttons.get("secondary_skill", False)))
            else:
                # Click-to-move: hold LMB when moving or primary attacking; release WASD keys.
                for slot in ("move_w", "move_a", "move_s", "move_d"):
                    self._set_bind(kb.get(slot, ""), False)
                moving = any(bool(buttons.get(s, False)) for s in ("move_w", "move_a", "move_s", "move_d"))
                self._set_bind(kb.get("primary_attack", "LMB"), moving or bool(buttons.get("primary_attack", False)))
                self._set_bind(kb.get("secondary_skill", "RMB"), bool(buttons.get("secondary_skill", False)))

            self._status = "ARMED [F8]"
            return self._status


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
