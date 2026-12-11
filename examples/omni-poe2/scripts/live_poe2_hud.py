#!/usr/bin/env python3
"""Real-Time Read-Only FOLO-Omni Path of Exile 2 Live Co-Pilot HUD (1280x720).

STRICTLY READ-ONLY CO-PILOT: screen-pixel capture + live HUD display ONLY.
ZERO OS input injection and ZERO game process memory reading.

Core deps: Python stdlib + numpy + Pillow.
Optional deps: `mss` (fast capture), `cv2` (phaseCorrelate; automatic pure-NumPy 2D FFT fallback),
`av` (only required for `--video`, `[R]` recording, or `--headless-out`).
"""

from __future__ import annotations

import argparse
import contextlib
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

_SCRIPT_DIR = str(Path(__file__).resolve().parent)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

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
    try:
        ext, hud = LiveSignalExtractor(), HudRenderer(client.ready)
        fps = max(1, int(round(src.fps)))
        model_hz = finite_float(getattr(args, "model_hz", 4.0), 4.0)
        stride = max(1, int(round(src.fps / model_hz))) if model_hz > 0.0 else 1
        if rec is None:
            rec = Mp4Recorder(args.headless_out, fps=fps)
        tel, imag, infer_frame, live_hz = None, None, None, 0.0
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
                tel, imag = client.infer(
                    frame,
                    hp_pct=hp,
                    mana_pct=mana,
                    obs_action=act,
                    obs_flow=flow,
                    want_imagined_rgb=True,
                    fast_actor_only=args.fast_actor_only,
                    horizon=args.horizon,
                    sample_steps=args.sample_steps,
                )
                infer_frame = frame
                live_hz = 1.0 / max(1e-4, time.perf_counter() - t0)
            rec.write(
                hud.render(
                    frame,
                    tel,
                    imag,
                    infer_frame_pil=infer_frame,
                    live_hz=live_hz,
                    fast_actor_ui=args.fast_actor_only,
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
        print(f"Saved headless live Co-Pilot HUD ({rec.frames} frames @ {fps} FPS) -> {args.headless_out}", flush=True)


def run_gui(args: argparse.Namespace, client: LiveEngineClient) -> None:
    """Launch the interactive 1280x720 Tkinter Live Co-Pilot HUD window."""
    import tkinter as tk
    from PIL import ImageTk

    source: ScreenCaptureSource | VideoFrameSource | None = None
    worker: AsyncInferenceWorker | None = None
    root: tk.Tk | None = None
    st: dict[str, Any] = {
        "run": True,
        "paused": False,
        "boxes": True,
        "imag": True,
        "sync": False,
        "fast": bool(args.fast_actor_only),
        "horizon": int(args.horizon),
        "steps": int(args.sample_steps),
        "frame": None,
        "tk": None,
        "rec": None,
        "rec_note": "",
    }

    def shutdown(_ev=None) -> None:
        st["run"] = False
        if st["rec"] is not None:
            with contextlib.suppress(Exception):
                st["rec"].close()
            st["rec"] = None
        if worker is not None:
            with contextlib.suppress(Exception):
                worker.stop()
        if source is not None:
            with contextlib.suppress(Exception):
                source.close()
        if root is not None:
            with contextlib.suppress(Exception):
                root.quit()

    try:
        source = (
            VideoFrameSource(args.video, loop=not args.no_loop)
            if args.video
            else ScreenCaptureSource(region=parse_region_arg(args.region))
            if args.region
            else ScreenCaptureSource(monitor=args.monitor)
            if args.monitor is not None
            else ScreenCaptureSource(window=args.window or "Path of Exile 2")
        )
        hud = HudRenderer(client.ready)
        if args.record:
            st["rec"] = Mp4Recorder(args.record, fps=args.target_fps)
        root = tk.Tk()
        root.title(WINDOW_TITLE)
        root.configure(bg="#090b12")
        root.geometry(f"{HUD_W}x{HUD_H}")
        lbl = tk.Label(root, bg="#090b12", bd=0, highlightthickness=0)
        lbl.pack(fill=tk.BOTH, expand=True)
        worker = AsyncInferenceWorker(client, model_hz=args.model_hz)

        def on_key(ev) -> None:
            k = (ev.keysym or "").lower()
            if k in ("q", "escape"):
                shutdown()
            elif k == "space":
                hud.reset_history()
                if worker is not None:
                    worker.request_reset()
            elif k == "h":
                st["horizon"] = 4 if st["horizon"] == 2 else 2
            elif k in ("f", "i", "b", "p", "s"):
                key_map = {"f": "fast", "i": "imag", "b": "boxes", "p": "paused", "s": "sync"}
                st[key_map[k]] = not st[key_map[k]]
                if k == "p" and not st["paused"] and isinstance(source, VideoFrameSource):
                    source.reset_clock()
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
            assert source is not None and worker is not None and root is not None
            note = source.status_note
            try:
                if not st["paused"]:
                    cap_err = False
                    try:
                        fr = (
                            source.read_frame_realtime()
                            if isinstance(source, VideoFrameSource)
                            else source.read_frame()
                        )
                        note = source.status_note
                    except Exception as exc:
                        fr = None
                        cap_err = True
                        note = f"Capture error: {exc}"
                    if isinstance(source, VideoFrameSource) and source.consume_rewound():
                        hud.reset_history()
                        worker.request_reset()
                    if fr is not None:
                        is_fresh_frame = (not isinstance(source, VideoFrameSource)) or (fr is not st["frame"])
                        st["frame"] = fr
                        if is_fresh_frame:
                            worker.submit({
                                "frame_pil": fr,
                                "want_imagined_rgb": st["imag"],
                                "fast_actor_only": st["fast"],
                                "horizon": st["horizon"],
                                "sample_steps": st["steps"],
                            })
                    elif isinstance(source, VideoFrameSource) and not source.loop and not cap_err:
                        shutdown()
                        return
                tel, imag, src_frame, err, hz = worker.snapshot()
                display_note = st["rec_note"] or note
                canvas = hud.render(
                    st["frame"],
                    tel,
                    imag,
                    infer_frame_pil=src_frame,
                    sync_viewport=st["sync"],
                    live_hz=hz,
                    show_boxes=st["boxes"],
                    show_imag=st["imag"],
                    paused=st["paused"],
                    recording=st["rec"] is not None,
                    fast_actor_ui=st["fast"],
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
        description="Real-Time Read-Only FOLO-Omni PoE2 Co-Pilot HUD (zero input injection)."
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
        ("--horizon", dict(type=int, default=2, choices=[1, 2, 3, 4])),
        ("--sample-steps", dict(type=int, default=2, choices=[1, 2, 3, 4, 5, 6, 7, 8])),
        ("--fast-actor-only", dict(action="store_true")),
        ("--model-hz", dict(type=float, default=4.0, help="Target inference cadence in Hz (default: 4.0; 0 = uncapped)")),
        ("--target-fps", dict(type=int, default=30)),
        ("--record", dict(type=Path, default=None)),
        ("--headless-out", dict(type=Path, default=None)),
        ("--max-frames", dict(type=int, default=0)),
    ):
        ap.add_argument(flag, **kw)
    return ap


def validate_cli_args(ap: argparse.ArgumentParser, args: argparse.Namespace) -> argparse.Namespace:
    """Validate CLI arguments BEFORE spawning the Rust `omni-poe2 live` subprocess."""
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
    if args.monitor is not None and args.monitor < 1:
        ap.error(f"--monitor must be >= 1 (got {args.monitor})")
    if not math.isfinite(args.model_hz) or args.model_hz < 0.0:
        ap.error(f"--model-hz must be finite and >= 0 (got {args.model_hz})")
    if args.target_fps < 1:
        ap.error(f"--target-fps must be >= 1 (got {args.target_fps})")
    return args


def main() -> None:
    ap = build_arg_parser()
    args = validate_cli_args(ap, ap.parse_args())
    client = LiveEngineClient(resolve_engine_cmd(args))
    try:
        run_headless(args, client) if args.headless_out is not None else run_gui(args, client)
    finally:
        client.close()


if __name__ == "__main__":
    main()
