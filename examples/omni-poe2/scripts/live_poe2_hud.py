#!/usr/bin/env python3
"""Real-Time 60+ Hz FOLO-Omni Path of Exile 2 Co-Pilot HUD, Controller & Build Advisor.

Supports:
- 60–220+ Hz `--mode reflex` & `--mode hybrid --reflex-stride 15` (decoupled capture -> RPC -> control
  thread so HUD rendering never stalls high-FPS inference or control).
- Virtual mouse-aim crosshair + live keybind strip (`W A S D · LMB · RMB · Q · SPACE · 1`).
- Opt-in standard Windows user-space `SendInput` controller (`--enable-control`, OFF/dry-run by
  default; `F8` arm/disarm, `F9`/`Esc` kill-switch, focus lock, mouse-takeover pause, release-all-keys).
- Curated PoE2 SSF meta builds, passive skill tree checkpoints, and `Ctrl+C` clipboard weapon/gear
  upgrade scoring (`--build <id>`, `--list-builds`, `--score-item <file>`, or `[C]` hotkey).

ZERO game process memory reading, ZERO DLL injection, ZERO anti-cheat bypass.
"""

from __future__ import annotations

import argparse
import contextlib
import math
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np

_SCRIPT_DIR = str(Path(__file__).resolve().parent)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

from live_poe2_build import (  # noqa: E402
    get_build,
    get_passive_recommendation,
    list_build_summaries,
    read_clipboard_text,
    score_item_for_build,
)
from live_poe2_capture import (  # noqa: E402
    HUD_H,
    HUD_W,
    WINDOW_TITLE,
    LiveSignalExtractor,
    Mp4Recorder,
    ScreenCaptureSource,
    VideoFrameSource,
    av,
    clamp_unit,
    cv2,
    enable_dpi_awareness,
    enum_monitor_rects,
    estimate_camera_flow,
    find_window_client_rect,
    finite_float,
    mss,
    parse_poe2_hud_orbs,
    parse_region_arg,
    phase_correlate_numpy,
    validate_subdir_name,
)
from live_poe2_control import ControllerConfig, DEFAULT_KEYBINDS, DesktopController  # noqa: E402
from live_poe2_render import (  # noqa: E402
    HudRenderer,
    compute_bar_display_scores,
    is_hard_scene_cut,
)
from live_poe2_rpc import (  # noqa: E402
    ACTION_NAMES,
    CMD_INFER,
    CMD_RESET,
    CMD_SHUTDOWN,
    FLAG_FAST_ACTOR_ONLY,
    FLAG_REFLEX_ONLY,
    FLAG_WANT_IMAGINED_RGB,
    MAX_JSON_BYTES,
    MAX_PAYLOAD_BYTES,
    REQ_HDR,
    REQ_MAGIC,
    RESP_HDR,
    RESP_MAGIC,
    AsyncInferenceWorker,
    LiveEngineClient,
    encode_request,
    read_exact,
    read_response,
    resolve_engine_cmd,
    write_all,
)


def paths_refer_to_same_file(a: Path, b: Path) -> bool:
    """Return True if two paths resolve to the same existing or target file."""
    try:
        if a.exists() and b.exists():
            return os.path.samefile(a, b)
    except OSError:
        pass
    try:
        return a.resolve(strict=False) == b.resolve(strict=False)
    except OSError:
        return str(a) == str(b)


def build_controller_from_args(args: argparse.Namespace, build: dict[str, Any] | None) -> DesktopController:
    """Construct a fail-safe `DesktopController` tuned to CLI args and active PoE2 build profile."""
    kb = dict(DEFAULT_KEYBINDS)
    move_style = getattr(args, "move_style", None) or "wasd"
    if isinstance(build, dict):
        cp = build.get("combat_profile") or {}
        if isinstance(cp.get("keybinds"), dict):
            kb.update({str(k): str(v) for k, v in cp["keybinds"].items()})
        if getattr(args, "move_style", None) is None and cp.get("move_style") in ("wasd", "click"):
            move_style = str(cp["move_style"])
    # Never allow OS input dispatch while replaying a video file.
    enable = bool(getattr(args, "enable_control", False)) and (getattr(args, "video", None) is None)
    cfg = ControllerConfig(
        enable_control=enable,
        window_title=getattr(args, "window", None) or "Path of Exile 2",
        move_style=move_style,
        keybinds=kb,
    )
    return DesktopController(cfg)


def format_build_note(build: dict[str, Any] | None, level: int = 45) -> str:
    """Build a concise one-line passive-tree & build summary for the HUD console."""
    if not isinstance(build, dict):
        return ""
    tree = get_passive_recommendation(build, level)
    name = str(build.get("name") or build.get("id") or "Build")
    return f"Build: {name} (Lv{level}) \u00b7 Tree: {tree}" if tree else f"Build: {name}"


def _make_source(args: argparse.Namespace) -> ScreenCaptureSource | VideoFrameSource:
    if args.video:
        return VideoFrameSource(args.video, loop=not args.no_loop)
    if args.region:
        return ScreenCaptureSource(region=parse_region_arg(args.region))
    if args.monitor is not None:
        return ScreenCaptureSource(monitor=args.monitor)
    return ScreenCaptureSource(window=args.window or "Path of Exile 2")


def _infer_flags_for_mode(mode: str, fast_actor_only: bool) -> tuple[bool, bool]:
    m = (mode or "").lower()
    if m == "reflex":
        return False, True
    if m == "fast" or fast_actor_only:
        return True, False
    return False, False


class FastControlLoop:
    """Dedicated 60+ Hz capture -> RPC -> control thread decoupled from GUI Pillow rendering."""

    def __init__(
        self,
        source_factory: Callable[[], ScreenCaptureSource | VideoFrameSource],
        client: Any,
        controller: DesktopController,
        *,
        model_hz: float,
        mode: str,
        horizon: int,
        sample_steps: int,
        want_imagined_rgb: bool,
    ) -> None:
        self._source_factory = source_factory
        self._client = client
        if hasattr(client, "mark_worker_owned"):
            client.mark_worker_owned()
        self._controller = controller
        self._min_dt = (1.0 / model_hz) if model_hz > 0.0 else 0.0
        self._lock = threading.Lock()
        self._stop = False
        self._stop_done = False
        self._paused = False
        self._reset_req = False
        self._reset_gen = 0
        self._rewound_gen = 0
        self._mode = mode
        self._horizon = horizon
        self._sample_steps = sample_steps
        self._want_imag = want_imagined_rgb
        self._frame: Any = None
        self._tel: dict[str, Any] | None = None
        self._imag: Any = None
        self._src_frame: Any = None
        self._err: str | None = None
        self._hz: float = 0.0
        self._status_note: str = ""
        self._eof = False
        self._thread = threading.Thread(target=self._run, name="folo-60hz-loop", daemon=True)
        self._thread.start()

    def set_options(
        self,
        *,
        mode: str | None = None,
        horizon: int | None = None,
        paused: bool | None = None,
        want_imag: bool | None = None,
    ) -> None:
        with self._lock:
            if mode is not None:
                self._mode = mode
            if horizon is not None:
                self._horizon = horizon
            if paused is not None:
                if paused and not self._paused:
                    # Invalidate any in-flight pre-pause RPC so a fast pause+resume cannot dispatch stale inputs.
                    self._reset_gen += 1
                    self._controller.release_all()
                self._paused = paused
            if want_imag is not None:
                self._want_imag = want_imag

    def request_reset(self) -> None:
        with self._lock:
            self._reset_gen += 1
            self._reset_req = True
            self._tel = None
            self._imag = None
            self._src_frame = None
            self._err = None
            self._hz = 0.0
            self._controller.release_all()

    def consume_rewound_gen(self, last_seen: int) -> int:
        with self._lock:
            return self._rewound_gen if self._rewound_gen != last_seen else last_seen

    def snapshot(self) -> tuple[Any, dict[str, Any] | None, Any, Any, str | None, float, str, bool]:
        with self._lock:
            return (
                self._frame, self._tel, self._imag, self._src_frame,
                self._err, self._hz, self._status_note, self._eof,
            )

    def stop(self) -> None:
        with self._lock:
            if self._stop_done:
                return
            self._stop_done = True
            self._stop = True
        self._controller.close()
        self._thread.join(timeout=2.5)
        if self._thread.is_alive() and hasattr(self._client, "terminate_process"):
            self._client.terminate_process(wait_timeout=1.0)
            self._thread.join(timeout=2.0)
        if hasattr(self._client, "wait_or_terminate"):
            self._client.wait_or_terminate(graceful_timeout=2.0)

    def _run(self) -> None:
        src = None
        ext = LiveSignalExtractor()
        ema_dt = 0.0
        was_paused = False
        last_video_frame: Any = None
        try:
            try:
                src = self._source_factory()
            except Exception as exc:
                msg = f"Capture init failed: {exc}"
                with self._lock:
                    self._err = msg
                    self._status_note = msg
                    self._eof = True
                return
            while True:
                t_loop = time.perf_counter()
                with self._lock:
                    if self._stop:
                        break
                    paused = self._paused
                    do_reset = self._reset_req
                    self._reset_req = False
                    job_gen = self._reset_gen
                    mode = self._mode
                    horizon = self._horizon
                    steps = self._sample_steps
                    want_imag = self._want_imag

                self._controller.poll_global_hotkeys()
                if do_reset:
                    ext.reset()
                    ema_dt = 0.0
                    last_video_frame = None
                    self._controller.release_all()
                    with contextlib.suppress(Exception):
                        self._client.reset()
                if paused:
                    was_paused = True
                    self._controller.release_all()
                    time.sleep(0.015)
                    continue
                if was_paused:
                    was_paused = False
                    if isinstance(src, VideoFrameSource):
                        src.reset_clock()

                try:
                    fr = src.read_frame_realtime() if isinstance(src, VideoFrameSource) else src.read_frame()
                    note = src.status_note
                except Exception as exc:
                    fr, note = None, f"Capture error: {exc}"
                self._controller.set_target_hwnd(getattr(src, "target_hwnd", None))
                if isinstance(src, VideoFrameSource) and src.consume_rewound():
                    ext.reset()
                    ema_dt = 0.0
                    last_video_frame = None
                    with self._lock:
                        self._rewound_gen += 1
                        self._tel = None
                        self._imag = None
                        self._src_frame = None
                        self._controller.release_all()
                    with contextlib.suppress(Exception):
                        self._client.reset()
                if fr is None:
                    self._controller.release_all()
                    if isinstance(src, VideoFrameSource) and not src.loop:
                        with self._lock:
                            self._eof = True
                        break
                    with self._lock:
                        self._status_note = note
                    time.sleep(0.01)
                    continue
                # Do not advance model state or re-infer on duplicate cached frames from real-time video replay.
                if isinstance(src, VideoFrameSource) and fr is last_video_frame:
                    time.sleep(0.004)
                    continue
                if isinstance(src, VideoFrameSource):
                    last_video_frame = fr
                # Publish captured frame immediately so the HUD viewport renders smoothly even during slow MPC.
                with self._lock:
                    if not self._stop:
                        self._frame = fr
                        self._status_note = note

                try:
                    hp, mana, act, flow, _ = ext.update(np.asarray(fr, dtype=np.uint8))
                    fa, rx = _infer_flags_for_mode(mode, mode == "fast")
                    t0 = time.perf_counter()
                    infer_kw: dict[str, Any] = {
                        "hp_pct": hp,
                        "mana_pct": mana,
                        "obs_action": act,
                        "obs_flow": flow,
                        "want_imagined_rgb": want_imag and mode == "mpc",
                        "fast_actor_only": fa,
                        "horizon": horizon,
                        "sample_steps": steps,
                    }
                    if rx:
                        infer_kw["reflex_only"] = True
                    tel, imag = self._client.infer(fr, **infer_kw)
                    dt = max(1e-4, time.perf_counter() - t0)
                    ema_dt = dt if ema_dt <= 0.0 else (0.80 * ema_dt + 0.20 * dt)
                    with self._lock:
                        stale = (job_gen != self._reset_gen) or self._reset_req or self._stop or self._paused
                        if not stale:
                            self._frame = fr
                            self._tel = tel
                            self._imag = imag
                            self._src_frame = fr
                            self._err = None
                            self._hz = 1.0 / ema_dt
                            self._status_note = note
                            self._controller.apply(tel)
                except Exception as exc:
                    self._controller.release_all()
                    with self._lock:
                        stale = (job_gen != self._reset_gen) or self._reset_req or self._stop
                        if not stale:
                            self._frame = fr
                            self._err = str(exc)
                            self._status_note = note
                    time.sleep(0.02)

                if self._min_dt > 0.0:
                    rem = self._min_dt - (time.perf_counter() - t_loop)
                    if rem > 0.0005:
                        time.sleep(rem)
        finally:
            self._controller.release_all()
            if src is not None:
                with contextlib.suppress(Exception):
                    src.close()
            if hasattr(self._client, "shutdown_rpc"):
                self._client.shutdown_rpc()


def run_headless(
    args: argparse.Namespace,
    client: Any,
    *,
    source: VideoFrameSource | None = None,
    recorder: Mp4Recorder | None = None,
) -> None:
    """Run non-interactive MP4-to-HUD-MP4 rendering through `omni-poe2 live`."""
    if source is None and not args.video:
        raise SystemExit("--headless-out requires --video <path.mp4>")
    if args.video is not None and args.headless_out is not None and paths_refer_to_same_file(args.video, args.headless_out):
        raise SystemExit(f"--headless-out cannot overwrite input --video file: {args.headless_out}")
    src = source if source is not None else VideoFrameSource(args.video, loop=False)
    rec: Mp4Recorder | None = recorder
    mode = getattr(args, "mode", None) or ("fast" if getattr(args, "fast_actor_only", False) else "mpc")
    build = get_build(getattr(args, "build", None)) if getattr(args, "build", None) else None
    build_note = format_build_note(build, int(getattr(args, "level", 45) or 45))
    show_cursor = not bool(getattr(args, "no_cursor", False))
    try:
        ext, hud = LiveSignalExtractor(), HudRenderer(client.ready)
        src_fps = max(1, int(round(src.fps)))
        out_fps = int(getattr(args, "out_fps", 0) or 0) or src_fps
        model_hz = finite_float(getattr(args, "model_hz", 4.0), 4.0)
        stride = max(1, int(round(src.fps / model_hz))) if model_hz > 0.0 else 1
        if rec is None:
            rec = Mp4Recorder(args.headless_out, fps=out_fps)
        tel, imag, infer_frame, live_hz = None, None, None, 0.0
        fa, rx = _infer_flags_for_mode(mode, mode == "fast")
        max_f = args.max_frames if args.max_frames and args.max_frames > 0 else 10**9
        for fi in range(max_f):
            frame = src.read_frame()
            if frame is None:
                break
            if hasattr(src, "consume_rewound") and src.consume_rewound():
                ext.reset()
                hud.reset_history()
                client.reset()
                tel, imag, infer_frame, live_hz = None, None, None, 0.0
            if fi % stride == 0 or tel is None:
                hp, mana, act, flow, _ = ext.update(np.asarray(frame, dtype=np.uint8))
                t0 = time.perf_counter()
                infer_kw: dict[str, Any] = {
                    "hp_pct": hp,
                    "mana_pct": mana,
                    "obs_action": act,
                    "obs_flow": flow,
                    "want_imagined_rgb": mode == "mpc",
                    "fast_actor_only": fa,
                    "horizon": args.horizon,
                    "sample_steps": args.sample_steps,
                }
                if rx:
                    infer_kw["reflex_only"] = True
                tel, imag = client.infer(frame, **infer_kw)
                infer_frame = frame
                live_hz = 1.0 / max(1e-4, time.perf_counter() - t0)
            rec.write(
                hud.render(
                    frame,
                    tel,
                    imag,
                    infer_frame_pil=infer_frame,
                    live_hz=live_hz,
                    fast_actor_ui=fa,
                    mode_ui=mode,
                    control_status="DRY-RUN" if show_cursor else "READ-ONLY",
                    show_cursor=show_cursor,
                    build_note=build_note,
                    horizon_ui=args.horizon,
                    status_note=src.status_note,
                )
            )
    finally:
        try:
            if rec is not None:
                rec.close()
        finally:
            src.close()
    if recorder is None and rec is not None:
        print(f"Saved headless live Co-Pilot HUD ({rec.frames} frames @ {out_fps} FPS) -> {args.headless_out}", flush=True)


def run_no_gui(args: argparse.Namespace, client: LiveEngineClient) -> None:
    """Ultra-low-latency 60+ Hz headless terminal control loop (zero Pillow/Tkinter overhead)."""
    enable_dpi_awareness()
    build = get_build(args.build) if args.build else None
    controller = build_controller_from_args(args, build)
    mode = args.mode or ("fast" if args.fast_actor_only else "hybrid")
    runner = FastControlLoop(
        lambda: _make_source(args),
        client,
        controller,
        model_hz=args.model_hz,
        mode=mode,
        horizon=args.horizon,
        sample_steps=args.sample_steps,
        want_imagined_rgb=False,
    )
    print(
        f"[FOLO-OMNI 60Hz] mode={mode} status={controller.status_label} "
        f"(F8=Arm/Disarm, F9/Esc=Kill, Ctrl+C=Quit)",
        flush=True,
    )
    last_print = 0.0
    try:
        while True:
            # Poll global F8/F9/Esc at ~40 Hz on the main thread even if RPC is temporarily blocked.
            controller.poll_global_hotkeys()
            _, tel, _, _, err, hz, _, eof = runner.snapshot()
            now = time.monotonic()
            if eof:
                if err:
                    print(f"[error] {err}", file=sys.stderr, flush=True)
                break
            if (now - last_print) >= 0.5:
                last_print = now
                if err:
                    print(f"[warn] {err}", flush=True)
                elif tel:
                    ctrl = tel.get("control") if isinstance(tel.get("control"), dict) else {}
                    print(
                        f"[tick {tel.get('tick_idx', 0):5d}] {hz:5.1f} Hz | DET {tel.get('detect_ms', 0.0):4.1f}ms | "
                        f"{tel.get('chosen_action_name', '-'):15s} | aim=({ctrl.get('aim_x', 0.5):.2f},{ctrl.get('aim_y', 0.46):.2f}) | "
                        f"{controller.status_label}",
                        flush=True,
                    )
            time.sleep(0.025)
    except KeyboardInterrupt:
        pass
    finally:
        runner.stop()


def run_gui(args: argparse.Namespace, client: LiveEngineClient) -> None:
    """Launch the interactive 1280x720 Tkinter Live Co-Pilot HUD with decoupled 60+ Hz worker."""
    enable_dpi_awareness()
    import tkinter as tk
    from PIL import ImageTk

    build = get_build(args.build) if args.build else None
    build_note = format_build_note(build, args.level)
    controller = build_controller_from_args(args, build)
    init_mode = args.mode or ("fast" if args.fast_actor_only else "mpc")
    # Only cycle modes that the running Rust `LiveSession::resolve_tick_mode` can honor per tick.
    if init_mode == "hybrid":
        mode_cycle: tuple[str, ...] = ("hybrid", "reflex", "fast")
    elif init_mode == "mpc":
        mode_cycle = ("mpc", "reflex", "fast")
    elif init_mode == "reflex":
        mode_cycle = ("reflex", "fast")
    else:
        mode_cycle = ("fast", "reflex")
    runner: FastControlLoop | None = None
    root: tk.Tk | None = None
    st: dict[str, Any] = {
        "run": True,
        "paused": False,
        "boxes": True,
        "cursor": not args.no_cursor,
        "imag": True,
        "sync": False,
        "mode": init_mode,
        "horizon": int(args.horizon),
        "rewound_gen": 0,
        "tk": None,
        "rec": None,
        "rec_note": "",
        "item_note": "",
    }

    def shutdown(_ev=None) -> None:
        st["run"] = False
        if st["rec"] is not None:
            with contextlib.suppress(Exception):
                st["rec"].close()
            st["rec"] = None
        if runner is not None:
            with contextlib.suppress(Exception):
                runner.stop()
        else:
            with contextlib.suppress(Exception):
                controller.close()
        if root is not None:
            with contextlib.suppress(Exception):
                root.quit()

    try:
        hud = HudRenderer(client.ready)
        if args.record:
            st["rec"] = Mp4Recorder(args.record, fps=args.target_fps)
        root = tk.Tk()
        root.title("FOLO-OMNI 60Hz CO-PILOT (OPT-IN CTRL · F8 ARM)" if controller.enabled else WINDOW_TITLE)
        root.configure(bg="#08090b")
        root.geometry(f"{HUD_W}x{HUD_H}")
        lbl = tk.Label(root, bg="#08090b", bd=0, highlightthickness=0)
        lbl.pack(fill=tk.BOTH, expand=True)

        runner = FastControlLoop(
            lambda: _make_source(args),
            client,
            controller,
            model_hz=args.model_hz,
            mode=init_mode,
            horizon=args.horizon,
            sample_steps=args.sample_steps,
            want_imagined_rgb=True,
        )

        def on_key(ev) -> None:
            k = (ev.keysym or "").lower()
            if k in ("q", "escape"):
                controller.set_armed(False)
                shutdown()
            elif k == "f8":
                if not controller.uses_global_hotkeys:
                    controller.toggle_armed()
            elif k == "f9":
                controller.set_armed(False)
            elif k == "space":
                hud.reset_history()
                if runner is not None:
                    runner.request_reset()
            elif k == "f":
                nxt = mode_cycle[(mode_cycle.index(st["mode"]) + 1) % len(mode_cycle)] if st["mode"] in mode_cycle else mode_cycle[0]
                st["mode"] = nxt
                if runner is not None:
                    runner.set_options(mode=nxt)
            elif k == "h":
                st["horizon"] = 4 if st["horizon"] == 2 else 2
                if runner is not None:
                    runner.set_options(horizon=st["horizon"])
            elif k == "c":
                raw = read_clipboard_text(tk_root=root)
                active_b = build if build is not None else get_build(None)
                if raw and "rarity:" in raw.lower():
                    ev_item = score_item_for_build(raw, active_b)
                    st["item_note"] = ev_item.summary
                else:
                    st["item_note"] = "Hover a PoE2 item and press Ctrl+C first, then press [C] to score"
            elif k in ("i", "b", "p", "s"):
                key_map = {"i": "imag", "b": "boxes", "p": "paused", "s": "sync"}
                st[key_map[k]] = not st[key_map[k]]
                if runner is not None:
                    runner.set_options(paused=st["paused"], want_imag=st["imag"])
            elif k == "r":
                try:
                    if st["rec"] is not None:
                        rec_path = st["rec"].path
                        st["rec"].close()
                        st["rec"] = None
                        print(f"Saved live recording -> {rec_path}", flush=True)
                    elif av is not None:
                        p = Path(f"poe2_live_{int(time.time())}.mp4")
                        if args.video is not None and paths_refer_to_same_file(args.video, p):
                            raise RuntimeError(f"recording output collides with input --video: {p}")
                        st["rec"] = Mp4Recorder(p, fps=args.target_fps)
                        st["rec_note"] = ""
                        print(f"Started recording -> {p}", flush=True)
                    else:
                        st["rec_note"] = "Recording unavailable: install PyAV (`pip install av`)"
                except Exception as exc:
                    st["rec_note"] = f"Record error: {exc}"
                    st["rec"] = None

        root.bind("<KeyPress>", on_key)
        root.protocol("WM_DELETE_WINDOW", shutdown)
        frame_ms = max(16, int(round(1000.0 / max(1, args.target_fps))))

        def tick() -> None:
            if not st["run"]:
                return
            assert runner is not None and root is not None
            try:
                controller.poll_global_hotkeys()
                rw_gen = runner.consume_rewound_gen(st["rewound_gen"])
                if rw_gen != st["rewound_gen"]:
                    st["rewound_gen"] = rw_gen
                    hud.reset_history()
                fr, tel, imag, src_frame, err, hz, note, eof = runner.snapshot()
                if eof:
                    if err:
                        print(f"[error] {err}", file=sys.stderr, flush=True)
                    shutdown()
                    return
                display_note = st["rec_note"] or note
                canvas = hud.render(
                    fr,
                    tel,
                    imag,
                    infer_frame_pil=src_frame,
                    sync_viewport=st["sync"],
                    live_hz=hz,
                    show_boxes=st["boxes"],
                    show_cursor=st["cursor"],
                    show_imag=st["imag"],
                    paused=st["paused"],
                    recording=st["rec"] is not None,
                    fast_actor_ui=st["mode"] == "fast",
                    mode_ui=st["mode"],
                    control_status=controller.status_label,
                    build_note=build_note,
                    item_note=st["item_note"],
                    horizon_ui=st["horizon"],
                    status_note=display_note,
                    error_msg=err,
                )
                if st["rec"] is not None and not st["paused"]:
                    try:
                        st["rec"].write(canvas)
                    except Exception as exc:
                        st["rec_note"] = f"Record error: {exc}"
                        with contextlib.suppress(Exception):
                            st["rec"].close()
                        st["rec"] = None
                st["tk"] = ImageTk.PhotoImage(canvas)
                lbl.configure(image=st["tk"])
            except Exception as exc:
                st["rec_note"] = f"HUD error: {exc}"
            finally:
                if st["run"]:
                    with contextlib.suppress(Exception):
                        root.after(frame_ms, tick)

        root.after(10, tick)
        root.mainloop()
    finally:
        shutdown()
        if root is not None:
            with contextlib.suppress(Exception):
                root.destroy()


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Real-Time 60+ Hz FOLO-Omni PoE2 Co-Pilot HUD, Controller & Build Advisor."
    )
    for flag, kw in (
        ("--window", dict(default=None, help="Window title substring (default: 'Path of Exile 2')")),
        ("--monitor", dict(type=int, default=None, help="Monitor index (1-based)")),
        ("--region", dict(default=None, help="Screen region x,y,w,h")),
        ("--video", dict(type=Path, default=None, help="MP4 video file input (via PyAV)")),
        ("--no-loop", dict(action="store_true")),
        ("--exe", dict(type=Path, default=None)),
        ("--work-dir", dict(type=Path, default=Path("work-omni-poe2"))),
        ("--out-subdir", dict(default="out")),
        ("--device", dict(choices=["gpu", "cpu"], default="gpu")),
        ("--actor-critic", dict(type=Path, default=None)),
        ("--value-head", dict(type=Path, default=None)),
        ("--f16", dict(action="store_true")),
        ("--tensor-cores", dict(action="store_true")),
        ("--full-encode-prior", dict(action="store_true")),
        ("--mode", dict(choices=["reflex", "hybrid", "fast", "mpc"], default=None, help="Engine mode (reflex/hybrid=60+ Hz)")),
        ("--reflex-stride", dict(type=int, default=15, help="System-2 world-model refresh period in hybrid mode")),
        ("--horizon", dict(type=int, default=2, choices=[1, 2, 3, 4])),
        ("--sample-steps", dict(type=int, default=2, choices=[1, 2, 3, 4, 5, 6, 7, 8])),
        ("--fast-actor-only", dict(action="store_true")),
        ("--model-hz", dict(type=float, default=None, help="Target inference Hz (default: 60 for reflex/hybrid, 4 for mpc; 0=uncapped)")),
        ("--target-fps", dict(type=int, default=30)),
        ("--out-fps", dict(type=int, default=0, help="Override headless MP4 output FPS (0 = match input video)")),
        ("--record", dict(type=Path, default=None)),
        ("--headless-out", dict(type=Path, default=None)),
        ("--max-frames", dict(type=int, default=0)),
        ("--enable-control", dict(action="store_true", help="Enable opt-in Windows SendInput control (disarmed until F8)")),
        ("--move-style", dict(choices=["wasd", "click"], default=None, help="Movement style for live control")),
        ("--no-gui", dict(action="store_true", help="Run ultra-low-latency 60+ Hz headless terminal loop")),
        ("--no-cursor", dict(action="store_true", help="Hide virtual aim cursor & live keybind strip")),
        ("--build", dict(default=None, help="Active PoE2 SSF build profile id (see --list-builds)")),
        ("--level", dict(type=int, default=45, help="Character level (1..100) for passive-tree guidance")),
        ("--list-builds", dict(action="store_true", help="List curated current-meta PoE2 SSF builds and exit")),
        ("--score-item", dict(type=Path, default=None, help="Score a PoE2 Ctrl+C item text file against --build and exit")),
    ):
        ap.add_argument(flag, **kw)
    return ap


def validate_cli_args(ap: argparse.ArgumentParser, args: argparse.Namespace) -> argparse.Namespace:
    """Validate CLI arguments BEFORE spawning the Rust `omni-poe2 live` subprocess."""
    if not (1 <= int(args.level) <= 100):
        ap.error(f"--level must be in 1..100 (got {args.level})")
    if args.build is not None:
        try:
            get_build(args.build)
        except ValueError as exc:
            ap.error(str(exc))
    if getattr(args, "score_item", None) is not None and not args.score_item.is_file():
        ap.error(f"--score-item file not found: {args.score_item}")
    if getattr(args, "list_builds", False) or getattr(args, "score_item", None) is not None:
        return args
    if args.mode is None:
        if args.fast_actor_only:
            args.mode = "fast"
        elif getattr(args, "no_gui", False) or getattr(args, "enable_control", False):
            args.mode = "hybrid"
        else:
            args.mode = "mpc"
    if args.model_hz is None:
        args.model_hz = 60.0 if args.mode in ("reflex", "hybrid") else 4.0
    if args.mode == "hybrid" and args.reflex_stride < 2:
        ap.error(f"--reflex-stride must be >= 2 for --mode hybrid (got {args.reflex_stride})")
    try:
        args.out_subdir = validate_subdir_name("--out-subdir", args.out_subdir)
    except ValueError as exc:
        ap.error(str(exc))
    if args.headless_out is not None and args.video is None:
        ap.error("--headless-out requires --video <path.mp4>")
    if args.video is not None and not args.video.is_file():
        ap.error(f"--video file not found: {args.video}")
    if args.video is not None and args.headless_out is not None and paths_refer_to_same_file(args.video, args.headless_out):
        ap.error(f"--headless-out cannot refer to the same file as --video: {args.headless_out}")
    if args.video is not None and args.record is not None and paths_refer_to_same_file(args.video, args.record):
        ap.error(f"--record cannot refer to the same file as --video: {args.record}")
    if args.region is not None:
        try:
            parse_region_arg(args.region)
        except ValueError as exc:
            ap.error(str(exc))
    if args.enable_control and (args.monitor is not None or args.region is not None):
        ap.error("--enable-control requires --window <title> capture so inputs are bound strictly to the captured window")
    if args.monitor is not None and args.monitor < 1:
        ap.error(f"--monitor must be >= 1 (got {args.monitor})")
    if not math.isfinite(args.model_hz) or args.model_hz < 0.0:
        ap.error(f"--model-hz must be finite and >= 0 (got {args.model_hz})")
    if args.target_fps < 1:
        ap.error(f"--target-fps must be >= 1 (got {args.target_fps})")
    if args.out_fps < 0:
        ap.error(f"--out-fps must be >= 0 (got {args.out_fps})")
    return args


def main() -> None:
    ap = build_arg_parser()
    args = validate_cli_args(ap, ap.parse_args())
    if args.list_builds:
        for bid, name, tier in list_build_summaries():
            b = get_build(bid)
            print(f"  {bid:24s} | {tier:15s} | {name} ({b.get('ascendancy', '')})")
            print(f"    Tree (Lv{args.level}): {get_passive_recommendation(b, args.level)}")
        return
    if args.score_item is not None:
        b = get_build(args.build)
        ev = score_item_for_build(args.score_item.read_text(encoding="utf-8"), b)
        print(ev.summary)
        if ev.highlights:
            print("  Strengths:", ", ".join(ev.highlights))
        if ev.missing:
            print("  Missing key mods:", ", ".join(ev.missing))
        return

    client = LiveEngineClient(resolve_engine_cmd(args))
    try:
        if args.headless_out is not None:
            run_headless(args, client)
        elif args.no_gui:
            run_no_gui(args, client)
        else:
            run_gui(args, client)
    finally:
        client.close()


if __name__ == "__main__":
    main()
