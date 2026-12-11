#!/usr/bin/env python3
"""Unit tests for the read-only PoE2 Live Co-Pilot HUD (CPU-only, no GPU required)."""

from __future__ import annotations

import contextlib
import io
import json
import struct
import sys
import tempfile
import textwrap
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image

_SCRIPT_DIR = str(Path(__file__).resolve().parent)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

import live_poe2_capture as cap
import live_poe2_hud as hud_mod
import live_poe2_render as rnd
import live_poe2_rpc as rpc


def make_poe2_frame(
    hp: float,
    mana: float,
    *,
    w: int = 320,
    h: int = 180,
    bg_seed: int = 0,
    shift_x: int = 0,
    shift_y: int = 0,
    draw_bezel: bool = False,
    mana_occluded_bright: bool = False,
) -> np.ndarray:
    """Create a synthetic PoE2-like RGB frame with bottom-left Life & bottom-right Mana orbs."""
    rng = np.random.default_rng(bg_seed)
    base = rng.integers(18, 85, size=(h, w, 3), dtype=np.uint8)
    # Add deterministic spatial blocks so optical flow has clear texture
    yy, xx = np.mgrid[0:h, 0:w]
    pattern = (((xx + shift_x) // 12 + (yy + shift_y) // 12) % 2) * 35
    base = np.clip(base.astype(np.int32) + pattern[:, :, None], 0, 255).astype(np.uint8)

    y0, y1 = int(h * 0.835), int(h * 0.978)
    lx0, lx1 = int(w * 0.044), int(w * 0.068)
    mx0, mx1 = int(w * 0.922), int(w * 0.952)
    span = y1 - y0

    # Empty dark glass interiors
    base[y0:y1, lx0:lx1] = (14, 14, 18)
    base[y0:y1, mx0:mx1] = (14, 14, 20)

    if draw_bezel:
        ry0 = max(0, int(h * 0.805))
        for ox0, ox1 in ((lx0, lx1), (mx0, mx1)):
            rx0, rx1 = max(0, ox0 - max(2, int(w * 0.015))), min(w, ox1 + max(2, int(w * 0.015)))
            base[ry0:y0, rx0:rx1] = (135, 118, 82)

    if hp > 0.0:
        n_red = min(span, max(0, int(round(hp * 0.90 * span))))
        if n_red > 0:
            base[y1 - n_red : y1, lx0:lx1] = (215, 22, 24)
    if mana_occluded_bright:
        base[y0:y1, mx0:mx1] = (195, 172, 130)
    elif mana > 0.0:
        n_blue = min(span, max(0, int(round(mana * 0.92 * span))))
        if n_blue > 0:
            base[y1 - n_blue : y1, mx0:mx1] = (22, 48, 220)
    return base


class TestOrbAndFlowSignals(unittest.TestCase):
    def test_empty_mana_does_not_freeze_life_tracking(self) -> None:
        ext = cap.LiveSignalExtractor()
        f1 = make_poe2_frame(1.0, 0.0, bg_seed=1)
        f2 = make_poe2_frame(0.35, 0.0, bg_seed=1)
        f3 = make_poe2_frame(0.75, 0.0, bg_seed=1)

        hp1, mn1, lv1, mv1 = cap.parse_poe2_hud_orbs(f1)
        self.assertTrue(lv1)
        self.assertTrue(mv1)
        self.assertEqual(mn1, 0.0)
        self.assertGreaterEqual(hp1, 0.95)

        hp2, mn2, lv2, mv2 = cap.parse_poe2_hud_orbs(f2)
        self.assertTrue(lv2)
        self.assertTrue(mv2)
        self.assertEqual(mn2, 0.0)
        self.assertAlmostEqual(hp2, 0.35, delta=0.06)

        e_hp1, e_mn1, act1, _spd1, vis1 = ext.update(f1)
        e_hp2, e_mn2, act2, _spd2, vis2 = ext.update(f2)
        e_hp3, e_mn3, act3, _spd3, vis3 = ext.update(f3)

        self.assertTrue(vis1 and vis2 and vis3)
        self.assertEqual(e_mn1, 0.0)
        self.assertEqual(e_mn2, 0.0)
        self.assertEqual(e_mn3, 0.0)
        self.assertGreaterEqual(e_hp1, 0.95)
        self.assertAlmostEqual(e_hp2, 0.35, delta=0.06)
        self.assertGreater(e_hp3, 0.68)
        self.assertEqual(act1, 0)
        self.assertEqual(act3, 7, "Life Flask recovery must still be detected when Mana is empty (0.0)")

    def test_independent_orb_visibility_blackout_bezel_and_single_occlusion(self) -> None:
        # Pure black blackout frame -> neither orb visible (must hold previous vitals)
        black = np.zeros((180, 320, 3), dtype=np.uint8)
        _hp, _mn, lv, mv = cap.parse_poe2_hud_orbs(black)
        self.assertFalse(lv)
        self.assertFalse(mv)

        # Both orbs empty (0.0, 0.0) WITH visible metallic bezel rim on textured scene -> both visible at 0.0
        empty_bezel = make_poe2_frame(0.0, 0.0, bg_seed=5, draw_bezel=True)
        hp_b, mn_b, lv_b, mv_b = cap.parse_poe2_hud_orbs(empty_bezel)
        self.assertTrue(lv_b and mv_b)
        self.assertEqual(hp_b, 0.0)
        self.assertEqual(mn_b, 0.0)

        # Bright right-side UI panel covering Mana orb -> Life stays visible, Mana holds prior value
        ext = cap.LiveSignalExtractor()
        ext.update(make_poe2_frame(0.90, 0.65, bg_seed=7))
        occluded = make_poe2_frame(0.40, 0.0, bg_seed=7, mana_occluded_bright=True)
        hp_o, mn_o, _act, _spd, vis_o = ext.update(occluded)
        self.assertTrue(vis_o)
        self.assertAlmostEqual(hp_o, 0.40, delta=0.06)
        self.assertAlmostEqual(mn_o, 0.65, delta=0.08, msg="Occluded Mana orb should hold previous Mana")

    def test_textured_to_solid_phase_correlation_yields_zero_flow(self) -> None:
        rng = np.random.default_rng(42)
        textured_rgb = rng.integers(10, 240, size=(90, 160, 3), dtype=np.uint8)
        solid_rgb = np.full((90, 160, 3), (200, 50, 10), dtype=np.uint8)

        gray_tex = (0.299 * textured_rgb[:, :, 0] + 0.587 * textured_rgb[:, :, 1] + 0.114 * textured_rgb[:, :, 2]).astype(np.float32)
        gray_sol = (0.299 * solid_rgb[:, :, 0] + 0.587 * solid_rgb[:, :, 1] + 0.114 * solid_rgb[:, :, 2]).astype(np.float32)

        # Direct pure-NumPy phase correlation guard
        shift, resp = cap.phase_correlate_numpy(gray_tex[:32, :32], gray_sol[:32, :32])
        self.assertEqual(shift, (0.0, 0.0))
        self.assertEqual(resp, 0.0)

        # Full estimate_camera_flow with both pure-NumPy fallback and cv2 (if installed)
        self.assertEqual(cap.estimate_camera_flow(gray_tex, gray_sol), (0.0, 0.0, 0.0))
        with mock.patch.object(cap, "cv2", None):
            self.assertEqual(cap.estimate_camera_flow(gray_tex, gray_sol), (0.0, 0.0, 0.0))

        # Positive sanity check: known shift on textured frame still recovers nonzero flow
        shifted = np.roll(gray_tex, shift=(0, -4), axis=(0, 1))
        with mock.patch.object(cap, "cv2", None):
            hx, hy, conf = cap.estimate_camera_flow(gray_tex, shifted)
        self.assertGreater(conf, 0.1)
        self.assertGreater(hx, 2.0, "Leftward background shift must yield positive Eastward hero motion")
        self.assertLess(abs(hy), 2.0)


class TestPipeAndShutdownSafety(unittest.TestCase):
    def test_write_all_loops_over_partial_pipe_writes_and_rejects_zero(self) -> None:
        class ShortPipe:
            def __init__(self, max_chunk: int) -> None:
                self.max_chunk = max_chunk
                self.buf = bytearray()
                self.calls = 0
                self.flushed = False

            def write(self, view) -> int:
                self.calls += 1
                chunk = bytes(view[: self.max_chunk])
                self.buf.extend(chunk)
                return len(chunk)

            def flush(self) -> None:
                self.flushed = True

        payload = bytes(range(256)) * 20  # 5120 bytes
        pipe = ShortPipe(max_chunk=13)
        hud_mod.write_all(pipe, payload)
        self.assertEqual(bytes(pipe.buf), payload)
        self.assertGreater(pipe.calls, 100)
        self.assertTrue(pipe.flushed)

        class ZeroPipe:
            def write(self, _view):
                return 0

            def flush(self) -> None:
                pass

        with self.assertRaises(OSError):
            hud_mod.write_all(ZeroPipe(), b"abc")

    def _spawn_fake_engine(self, *, wedged: bool) -> hud_mod.LiveEngineClient:
        mode = "wedge" if wedged else "ok"
        script = textwrap.dedent(f"""
            import json, struct, sys, time
            REQ_HDR = struct.Struct("<4sBBBBIIffIf")
            RESP_HDR = struct.Struct("<4sB3sIIII")
            inp, out = sys.stdin.buffer, sys.stdout.buffer

            def send_resp(status, payload):
                jb = json.dumps(payload).encode("utf-8")
                out.write(RESP_HDR.pack(b"FLR1", status, b"\\x00\\x00\\x00", len(jb), 0, 0, 0) + jb)
                out.flush()

            def read_exact(n):
                buf = bytearray()
                while len(buf) < n:
                    part = inp.read(n - len(buf))
                    if not part:
                        return None
                    buf.extend(part)
                return bytes(buf)

            sys.stderr.write("fake-engine boot line 1\\n")
            sys.stderr.write("fake-engine boot line 2\\n")
            sys.stderr.flush()
            send_resp(0, {{"ready": True, "read_only": True, "resolution": [16, 16], "model_arch": "tiny", "model_params": 1000, "precision": "F32", "rl_mode": "Q", "memory_channels": 8}})

            if "{mode}" == "wedge":
                time.sleep(60.0)
                sys.exit(0)

            tick = 0
            while True:
                hdr = read_exact(REQ_HDR.size)
                if hdr is None:
                    break
                magic, cmd, flags, hor, steps, w, h, hp, mana, act, flow = REQ_HDR.unpack(hdr)
                if cmd == 0:
                    payload = read_exact(w * h * 3)
                    if payload is None:
                        break
                    send_resp(0, {{"read_only": True, "tick_idx": tick, "hp_pct": hp, "mana_pct": mana, "observed_action": str(act), "observed_flow_speed": flow, "cur_threat_risk": 0.1, "chosen_action_id": 0, "chosen_action_name": "Hold/Attack", "chosen_value": 0.2, "chosen_risk": 0.1, "recommendation_valid": True, "callout_banner": "OK", "action_branches": [], "mode": "mpc", "lookahead_sec": 0.5}})
                    tick += 1
                elif cmd == 1:
                    tick = 0
                    send_resp(0, {{"ok": True, "read_only": True, "event": "reset"}})
                elif cmd == 2:
                    send_resp(0, {{"ok": True, "read_only": True, "event": "shutdown"}})
                    break
        """)
        return hud_mod.LiveEngineClient([sys.executable, "-u", "-c", script])

    def test_clean_single_owner_shutdown_and_bounded_stderr_drain(self) -> None:
        client = self._spawn_fake_engine(wedged=False)
        worker = hud_mod.AsyncInferenceWorker(client, model_hz=0.0)
        try:
            img = Image.fromarray(make_poe2_frame(0.85, 0.70, bg_seed=3))
            worker.submit({"frame_pil": img, "want_imagined_rgb": False, "fast_actor_only": False, "horizon": 2, "sample_steps": 1})
            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline:
                tel, _imag, src_f, err, hz = worker.snapshot()
                if tel is not None:
                    self.assertIsNone(err)
                    self.assertIs(src_f, img)
                    self.assertGreater(hz, 0.0)
                    break
                time.sleep(0.02)
            else:
                self.fail("worker did not publish telemetry in time")
        finally:
            t0 = time.monotonic()
            worker.stop(join_timeout=2.5)
            elapsed = time.monotonic() - t0
            client.close()

        self.assertLess(elapsed, 2.5)
        self.assertEqual(client.proc.poll(), 0, "clean shutdown should exit 0 after draining FLR1 ack")
        self.assertFalse(worker._thread.is_alive())
        stderr_lines = client.recent_stderr()
        self.assertTrue(any("fake-engine boot line 1" in ln for ln in stderr_lines))

    def test_wedged_fake_engine_shutdown_terminates_without_hanging(self) -> None:
        client = self._spawn_fake_engine(wedged=True)
        worker = hud_mod.AsyncInferenceWorker(client, model_hz=0.0)
        img = Image.fromarray(make_poe2_frame(0.85, 0.70, bg_seed=4))
        worker.submit({"frame_pil": img, "want_imagined_rgb": False, "fast_actor_only": False, "horizon": 2, "sample_steps": 1})
        time.sleep(0.15)  # Allow worker to block inside read_response on wedged child

        t0 = time.monotonic()
        worker.stop(join_timeout=0.35)
        elapsed = time.monotonic() - t0
        client.close()

        self.assertLess(elapsed, 2.5, "stop() must not hang when child engine is wedged")
        self.assertFalse(worker._thread.is_alive(), "worker thread must unblock and exit after child termination")
        self.assertIsNotNone(client.proc.poll(), "wedged child process must be terminated/killed")


class TestWorkerCadenceResetAndRewind(unittest.TestCase):
    def test_causal_action_preserved_when_intermediate_frames_dropped(self) -> None:
        recorded: list[dict] = []
        first_started = threading.Event()
        release_first = threading.Event()
        second_done = threading.Event()

        class FakeClient:
            def __init__(self) -> None:
                self.resets = 0
                self.shutdowns = 0

            def infer(self, frame_pil, **kwargs):
                recorded.append({"frame": frame_pil, **kwargs})
                if len(recorded) == 1:
                    first_started.set()
                    release_first.wait(timeout=3.0)
                elif len(recorded) == 2:
                    second_done.set()
                return ({"tick_idx": len(recorded) - 1, "hp_pct": kwargs["hp_pct"], "obs_action": kwargs["obs_action"]}, None)

            def reset(self):
                self.resets += 1
                return {"ok": True}

            def shutdown_rpc(self):
                self.shutdowns += 1

        fake = FakeClient()
        worker = hud_mod.AsyncInferenceWorker(fake, model_hz=0.0)
        try:
            f_low = Image.fromarray(make_poe2_frame(0.35, 0.0, bg_seed=10))
            worker.submit({"frame_pil": f_low})
            self.assertTrue(first_started.wait(timeout=2.0))

            # Flood 10 intermediate frames ramping HP gradually while worker is busy; all 9 mid frames drop.
            for step_hp in (0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.72, 0.75):
                worker.submit({"frame_pil": Image.fromarray(make_poe2_frame(step_hp, 0.0, bg_seed=10))})
            f_final = Image.fromarray(make_poe2_frame(0.78, 0.0, bg_seed=10))
            worker.submit({"frame_pil": f_final})
            release_first.set()
            self.assertTrue(second_done.wait(timeout=2.0))

            # Wait briefly for snapshot publication
            time.sleep(0.05)
            tel, _imag, src_f, err, hz = worker.snapshot()
            self.assertIsNone(err)
            self.assertIs(src_f, f_final)
            self.assertGreater(hz, 0.0)
            self.assertEqual(len(recorded), 2, "Only frame 0 and latest frame 11 should be sent to engine")
            self.assertEqual(recorded[0]["obs_action"], 0)
            self.assertEqual(
                recorded[1]["obs_action"],
                7,
                "Causal delta between sent frames (0.35 -> 0.78) must detect Life Flask even though mid frames dropped",
            )
            self.assertEqual(tel["tick_idx"], 1)
        finally:
            worker.stop(join_timeout=1.0)
        self.assertEqual(fake.shutdowns, 1)

    def test_request_reset_clears_stale_telemetry_and_extractor_and_drops_inflight(self) -> None:
        infer_entered = threading.Event()
        infer_release = threading.Event()
        reset_seen = threading.Event()

        class SlowFakeClient:
            def __init__(self) -> None:
                self.calls = 0
                self.resets = 0

            def infer(self, frame_pil, **kwargs):
                self.calls += 1
                if self.calls == 2:
                    infer_entered.set()
                    infer_release.wait(timeout=3.0)
                return ({"tick_idx": self.calls - 1, "hp_pct": kwargs["hp_pct"]}, Image.new("RGB", (8, 8)))

            def reset(self):
                self.resets += 1
                reset_seen.set()
                return {"ok": True}

        ext = cap.LiveSignalExtractor()
        fake = SlowFakeClient()
        worker = hud_mod.AsyncInferenceWorker(fake, model_hz=0.0, extractor=ext)
        try:
            f0 = Image.fromarray(make_poe2_frame(0.70, 0.60, bg_seed=11))
            worker.submit({"frame_pil": f0})
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline and worker.snapshot()[0] is None:
                time.sleep(0.01)
            self.assertIsNotNone(worker.snapshot()[0])
            self.assertIsNotNone(ext.prev_gray)

            # Start a second in-flight inference, then trigger reset while it is still running.
            worker.submit({"frame_pil": Image.fromarray(make_poe2_frame(0.50, 0.50, bg_seed=11))})
            self.assertTrue(infer_entered.wait(timeout=2.0))

            worker.request_reset()
            # Snapshot must be cleared IMMEDIATELY
            self.assertEqual(worker.snapshot(), (None, None, None, None, 0.0))

            # Release stale in-flight infer -> result MUST be discarded, then reset runs
            infer_release.set()
            self.assertTrue(reset_seen.wait(timeout=2.0))
            time.sleep(0.05)
            self.assertEqual(worker.snapshot(), (None, None, None, None, 0.0))
            self.assertIsNone(ext.prev_gray, "extractor must be reset on do_reset")
            self.assertEqual(fake.resets, 1)
        finally:
            worker.stop(join_timeout=1.0)

    def test_video_loop_rewind_triggers_reset_in_headless(self) -> None:
        class FakeLoopingSource:
            def __init__(self) -> None:
                self.fps = 4.0
                self.status_note = "FakeVideo"
                self._frames = [
                    Image.fromarray(make_poe2_frame(0.35, 0.50, bg_seed=20)),
                    Image.fromarray(make_poe2_frame(0.35, 0.50, bg_seed=20)),
                    # Rewind happens before frame 2 -> HP jumps back to 0.90 (must NOT trigger Life Flask!)
                    Image.fromarray(make_poe2_frame(0.90, 0.80, bg_seed=20)),
                ]
                self._i = 0
                self._rewound = False
                self.closed = False

            def read_frame(self):
                if self._i >= len(self._frames):
                    return None
                if self._i == 2:
                    self._rewound = True
                fr = self._frames[self._i]
                self._i += 1
                return fr

            def consume_rewound(self) -> bool:
                if self._rewound:
                    self._rewound = False
                    return True
                return False

            def close(self) -> None:
                self.closed = True

        class FakeRecorder:
            def __init__(self) -> None:
                self.frames = 0
                self.closed = False

            def write(self, _img) -> None:
                self.frames += 1

            def close(self) -> None:
                self.closed = True

        class RecordingClient:
            def __init__(self) -> None:
                self.ready = {"model_arch": "tiny", "model_params": 1000, "precision": "F32", "memory_channels": 8, "rl_mode": "Q"}
                self.resets = 0
                self.obs_actions: list[int] = []

            def infer(self, _frame, **kwargs):
                self.obs_actions.append(kwargs["obs_action"])
                return ({"tick_idx": len(self.obs_actions) - 1, "hp_pct": kwargs["hp_pct"], "mana_pct": kwargs["mana_pct"], "action_branches": []}, None)

            def reset(self):
                self.resets += 1
                return {"ok": True}

        src = FakeLoopingSource()
        rec = FakeRecorder()
        cli = RecordingClient()
        args = hud_mod.build_arg_parser().parse_args(["--model-hz", "4.0"])
        hud_mod.run_headless(args, cli, source=src, recorder=rec)

        self.assertEqual(cli.resets, 1, "video loop rewind must send CMD_RESET to live engine")
        self.assertEqual(cli.obs_actions, [0, 0, 0], "HP jump across loop rewind must NOT trigger false Life Flask (act 7)")
        self.assertEqual(rec.frames, 3)
        self.assertTrue(src.closed and rec.closed)

    def test_model_hz_cadence_throttling_and_video_source_consume_rewound(self) -> None:
        times: list[float] = []
        done = threading.Event()

        class FastClient:
            def infer(self, _frame, **_kw):
                times.append(time.monotonic())
                if len(times) >= 2:
                    done.set()
                return ({"tick_idx": len(times) - 1}, None)

            def reset(self):
                return {"ok": True}

        worker = hud_mod.AsyncInferenceWorker(FastClient(), model_hz=8.0)  # 0.125s cadence
        try:
            f = Image.fromarray(make_poe2_frame(0.8, 0.8, bg_seed=21))
            worker.submit({"frame_pil": f})
            time.sleep(0.02)
            worker.submit({"frame_pil": f})
            self.assertTrue(done.wait(timeout=2.0))
            self.assertGreaterEqual(times[1] - times[0], 0.10, "worker must honor --model-hz minimum interval")
        finally:
            worker.stop(join_timeout=1.0)

        # Verify VideoFrameSource.consume_rewound() sets & clears flag on StopIteration loop wrap.
        src = object.__new__(cap.VideoFrameSource)
        src.loop, src.rewound, src.loop_count, src.container = True, False, 0, None
        img0 = Image.new("RGB", (16, 16), (10, 20, 30))

        class _FakeAVFrame:
            def to_image(self):
                return img0

        opens = 0

        def _fake_open():
            nonlocal opens
            opens += 1
            src.decoder = iter([_FakeAVFrame()])

        src._open = _fake_open  # type: ignore[method-assign]
        _fake_open()
        self.assertIsNotNone(src.read_frame())
        self.assertFalse(src.consume_rewound())
        self.assertIsNotNone(src.read_frame())  # Hits StopIteration -> reopens & returns frame 0
        self.assertEqual(opens, 2)
        self.assertTrue(src.consume_rewound())
        self.assertFalse(src.consume_rewound())


class TestHudInvalidBranchesAndCliWin32(unittest.TestCase):
    def test_invalid_branch_bars_and_hud_render(self) -> None:
        # Partial invalid branch (0.0) must NOT beat valid negative scores (-2.5, -1.0)
        exact = [-2.5, -1.0, 0.0, -3.0]
        valid = [True, True, False, True]
        bars = rnd.compute_bar_display_scores(exact, exact, chosen_bi=1, valid_mask=valid)
        self.assertEqual(bars[1], -1.0)
        self.assertGreater(bars[1], bars[0])

        hud = rnd.HudRenderer({"model_arch": "tiny", "model_params": 1000, "precision": "F32", "memory_channels": 8, "rl_mode": "Q"})
        frame = Image.fromarray(make_poe2_frame(0.65, 0.50, bg_seed=30))

        # 1. Partial invalid branches
        branches_partial = [
            {"action_id": i, "action_name": hud_mod.ACTION_NAMES[i], "threat_risk": 0.2, "terminal_value": -1.0, "rl_score": (-1.0 if i == 1 else (0.0 if i == 3 else -2.0)), "valid": (i != 3)}
            for i in range(8)
        ]
        tel_partial = {
            "tick_idx": 0, "hp_pct": 0.65, "mana_pct": 0.50, "cur_threat_risk": 0.2,
            "chosen_action_id": 1, "chosen_action_name": "Move/Kite North", "chosen_value": -1.0,
            "chosen_risk": 0.2, "recommendation_valid": True, "callout_banner": "MOVE/KITE NORTH",
            "action_branches": branches_partial, "cur_boxes": [], "fut_boxes": [], "mode": "mpc", "lookahead_sec": 0.5,
        }
        out1 = hud.render(frame, tel_partial, None, infer_frame_pil=frame, live_hz=4.0)
        self.assertEqual(out1.size, (cap.HUD_W, cap.HUD_H))

        # 2. All invalid branches -> fallback banner & N/A rows
        branches_all_bad = [
            {"action_id": i, "action_name": hud_mod.ACTION_NAMES[i], "threat_risk": 0.4, "terminal_value": 0.0, "rl_score": 0.0, "valid": False}
            for i in range(8)
        ]
        tel_bad = {
            **tel_partial, "tick_idx": 1, "chosen_action_id": 0, "chosen_action_name": "Hold/Attack",
            "recommendation_valid": False, "callout_banner": "HOLD / FALLBACK — NON-FINITE MODEL OUTPUT",
            "action_branches": branches_all_bad,
        }
        out2 = hud.render(frame, tel_bad, None, infer_frame_pil=frame, live_hz=4.0)
        self.assertEqual(out2.size, (cap.HUD_W, cap.HUD_H))

        # Scene cut detector distinguishes identical vs abruptly changed frames
        bright = Image.new("RGB", (64, 36), (240, 240, 240))
        dark = Image.new("RGB", (64, 36), (10, 10, 10))
        self.assertFalse(rnd.is_hard_scene_cut(dark, dark))
        self.assertTrue(rnd.is_hard_scene_cut(dark, bright))

    def test_cli_validation_and_cargo_manifest_fallback_and_win32_argtypes(self) -> None:
        ap = hud_mod.build_arg_parser()
        # --headless-out without --video fails BEFORE engine launch
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            hud_mod.validate_cli_args(ap, ap.parse_args(["--headless-out", "out.mp4"]))
        # Negative --model-hz rejected
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            hud_mod.validate_cli_args(ap, ap.parse_args(["--model-hz", "-1.0"]))
        # --monitor 0 rejected
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            hud_mod.validate_cli_args(ap, ap.parse_args(["--monitor", "0"]))

        # cargo run fallback includes --manifest-path <repo>/Cargo.toml
        args = ap.parse_args(["--device", "cpu"])
        with mock.patch.dict("os.environ", {"CARGO_TARGET_DIR": str(Path(__file__).resolve().parent / "_nonexistent_target_dir")}):
            with mock.patch.object(Path, "is_file", return_value=False):
                cmd = hud_mod.resolve_engine_cmd(args)
        self.assertIn("--manifest-path", cmd)
        mp = Path(cmd[cmd.index("--manifest-path") + 1])
        self.assertEqual(mp.name, "Cargo.toml")

        # --monitor N without mss: non-Windows fails loudly for monitor > 1
        with mock.patch.object(cap, "mss", None), mock.patch.object(cap.sys, "platform", "linux"):
            with self.assertRaises(RuntimeError):
                cap.ScreenCaptureSource(monitor=2)

        # --monitor 2 without mss on Windows: passes enumerated monitor bbox to ImageGrab.grab(..., all_screens=True)
        fake_rects = [(0, 0, 1920, 1080), (1920, 0, 3840, 1080)]
        grab_calls: list[dict] = []

        def _fake_grab(**kw):
            grab_calls.append(kw)
            return Image.new("RGB", (32, 32), (5, 5, 5))

        with (
            mock.patch.object(cap, "mss", None),
            mock.patch.object(cap.sys, "platform", "win32"),
            mock.patch.object(cap, "enum_monitor_rects", return_value=fake_rects),
            mock.patch.object(cap.ImageGrab, "grab", side_effect=_fake_grab),
        ):
            src = cap.ScreenCaptureSource(monitor=2)
            fr = src.read_frame()
            self.assertIsNotNone(fr)
            self.assertEqual(grab_calls, [{"bbox": (1920, 0, 3840, 1080), "all_screens": True}])

        if sys.platform == "win32":
            u32 = cap._get_user32()
            self.assertIsNotNone(u32)
            for fn_name in (
                "EnumWindows", "IsWindowVisible", "IsIconic", "GetWindowTextLengthW", "GetWindowTextW",
                "GetClientRect", "ClientToScreen", "EnumDisplayMonitors", "GetMonitorInfoW",
                "GetSystemMetrics", "SetProcessDPIAware",
            ):
                fn = getattr(u32, fn_name)
                self.assertIsNotNone(fn.argtypes, f"{fn_name}.argtypes must be explicitly set")
                self.assertIsNotNone(fn.restype, f"{fn_name}.restype must be explicitly set")
            if hasattr(u32, "SetProcessDpiAwarenessContext"):
                self.assertIsNotNone(u32.SetProcessDpiAwarenessContext.argtypes)
                self.assertIsNotNone(u32.SetProcessDpiAwarenessContext.restype)
            mons = cap.enum_monitor_rects()
            self.assertGreaterEqual(len(mons), 1)
            for l, t, r, b in mons:
                self.assertGreater(r, l)
                self.assertGreater(b, t)
            vdesk = cap.get_virtual_desktop_rect()
            self.assertIsNotNone(vdesk)
            # Live EnumWindows smoke check with explicit 64-bit argtypes
            self.assertIsNone(cap.find_window_client_rect("__folo_nonexistent_window_99999__"))
            with self.assertRaises(ValueError):
                cap.ScreenCaptureSource(monitor=99)

    def test_round2_regressions_samefile_blackout_bounded_stderr_and_post_reset_frame0(self):
        # 1. Same-file guard rejects --headless-out / --record pointing to --video
        with tempfile.TemporaryDirectory() as td:
            vid = Path(td) / "clip.mp4"
            vid.write_bytes(b"fake")
            ap = hud_mod.build_arg_parser()
            with self.assertRaises(SystemExit):
                hud_mod.validate_cli_args(ap, ap.parse_args(["--video", str(vid), "--headless-out", str(vid)]))
            with self.assertRaises(SystemExit):
                hud_mod.validate_cli_args(ap, ap.parse_args(["--video", str(vid), "--record", str(vid)]))

        # 2. Blackout transition suppresses false Skill Burst (action 6)
        ext = cap.LiveSignalExtractor()
        rng = np.random.default_rng(7)
        textured = rng.integers(50, 220, size=(360, 640, 3), dtype=np.uint8)
        black = np.zeros((360, 640, 3), dtype=np.uint8)
        ext.update(textured)
        _, _, act_black, _, _ = ext.update(black)
        self.assertEqual(act_black, 0, "blackout frame must not trigger false Skill Burst (action 6)")

        # 3. Bounded stderr chunk drain caps huge unterminated diagnostic lines
        class _FakeStderr:
            def __init__(self, data: bytes) -> None:
                self._mv = memoryview(data)
                self._pos = 0

            def read(self, n: int = -1) -> bytes:
                if self._pos >= len(self._mv):
                    return b""
                end = len(self._mv) if n < 0 else min(len(self._mv), self._pos + n)
                out = bytes(self._mv[self._pos : end])
                self._pos = end
                return out

        fake_client = object.__new__(rpc.LiveEngineClient)
        fake_client.proc = mock.MagicMock(stderr=_FakeStderr(b"X" * 20000 + b"\nshort\n"))
        fake_client._stderr_lock = threading.Lock()
        fake_client._stderr = rpc.deque(maxlen=200)
        fake_client._drain_stderr()
        lines = fake_client.recent_stderr()
        self.assertTrue(all(len(ln) <= 4096 for ln in lines))
        self.assertEqual(lines[-1], "short")

        # 4. Post-reset frame 0 submitted right after request_reset() is preserved (not dropped)
        #    and stale pre-reset result is never published after request_reset()
        gate = threading.Event()
        in_infer = threading.Event()
        seen_ticks: list[int] = []

        class _SyncClient:
            def infer(self, frame_pil, **_kw):
                idx = len(seen_ticks)
                seen_ticks.append(idx)
                if idx == 0:
                    in_infer.set()
                    gate.wait(timeout=2.0)
                return {"tick_idx": idx, "chosen_action_id": 0, "action_branches": []}, None

            def reset(self):
                return {"reset": True}

            def shutdown_rpc(self):
                pass

        worker = rpc.AsyncInferenceWorker(_SyncClient(), model_hz=0.0)
        try:
            f0 = Image.new("RGB", (64, 36), (10, 20, 30))
            f_post = Image.new("RGB", (64, 36), (40, 50, 60))
            worker.submit({"frame_pil": f0})
            self.assertTrue(in_infer.wait(timeout=2.0))
            worker.request_reset()
            worker.submit({"frame_pil": f_post})
            gate.set()
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline:
                tel, _, src_f, _, _ = worker.snapshot()
                if tel is not None:
                    self.assertEqual(tel["tick_idx"], 1, "stale pre-reset tick 0 must never be published")
                    self.assertIs(src_f, f_post, "post-reset frame 0 must be inferred and published")
                    break
                time.sleep(0.01)
            else:
                self.fail("post-reset frame 0 was dropped instead of inferred")
        finally:
            worker.stop()

    def test_clean_hud_display_filters_text_helpers_and_geist_fonts(self) -> None:
        # 1. Punctuation normalization & callout banner splitting eliminate missing-glyph tofu boxes
        self.assertEqual(rnd.sanitize_hud_text("DODGE ROLL \u2014 BOSS SLAM!"), "DODGE ROLL - BOSS SLAM!")
        self.assertEqual(rnd.split_callout_banner("DODGE ROLL \u2014 BOSS AOE SLAM IN +0.50s!"), ("DODGE ROLL", "BOSS AOE SLAM IN +0.50s"))
        self.assertEqual(rnd.split_callout_banner("HOLD POSITION!"), ("HOLD POSITION", ""))
        self.assertEqual(rnd.truncate_ellipsis("raw_unseen_clip.mp4", 12), "raw_unseen…")
        self.assertEqual(rnd.truncate_ellipsis("short.mp4", 20), "short.mp4")

        # 2. Static PoE2 HUD chrome false positives (party portrait, bottom orb bar, low-conf minimap) suppressed,
        #    high-priority combat threats preserved, duplicate IoU boxes deduped, and loot capped.
        boxes = [
            {"class_id": 0, "cx": 0.50, "cy": 0.46, "w": 0.08, "h": 0.14, "score": 0.98},  # hero (rendered as reticle)
            {"class_id": 4, "cx": 0.05, "cy": 0.20, "w": 0.08, "h": 0.06, "score": 0.90},  # party portrait FP
            {"class_id": 2, "cx": 0.05, "cy": 0.22, "w": 0.09, "h": 0.07, "score": 0.88},  # party portrait FP
            {"class_id": 2, "cx": 0.10, "cy": 0.92, "w": 0.10, "h": 0.12, "score": 0.70},  # bottom orb bar FP
            {"class_id": 4, "cx": 0.90, "cy": 0.18, "w": 0.12, "h": 0.08, "score": 0.55},  # minimap low-conf FP
            {"class_id": 1, "cx": 0.42, "cy": 0.36, "w": 0.12, "h": 0.18, "score": 0.82},  # real boss
            {"class_id": 2, "cx": 0.48, "cy": 0.62, "w": 0.20, "h": 0.18, "score": 0.65},  # real AoE
            {"class_id": 2, "cx": 0.485, "cy": 0.625, "w": 0.19, "h": 0.17, "score": 0.52},  # overlapping duplicate AoE
            {"class_id": 3, "cx": 0.62, "cy": 0.44, "w": 0.04, "h": 0.04, "score": 0.50},  # real projectile
            {"class_id": 4, "cx": 0.50, "cy": 0.35, "w": 0.09, "h": 0.04, "score": 0.72},  # real loot 1
            {"class_id": 4, "cx": 0.66, "cy": 0.38, "w": 0.09, "h": 0.04, "score": 0.68},  # real loot 2
            {"class_id": 4, "cx": 0.30, "cy": 0.58, "w": 0.09, "h": 0.04, "score": 0.55},  # real loot 3 (capped at 2)
        ]
        filtered = rnd.filter_display_boxes(boxes, max_boxes=8, max_loot=2, include_hero=False)
        self.assertEqual([b["class_id"] for b in filtered], [1, 2, 3, 4, 4])
        self.assertAlmostEqual(filtered[1]["score"], 0.65, places=3)

        # 3. Repo design/fonts/ Geist font directory discovered cleanly
        fonts_dir = rnd._repo_fonts_dir()
        self.assertIsNotNone(fonts_dir)
        self.assertTrue((fonts_dir / "Geist-Regular.ttf").is_file())

        # 4. Cross-class overlapping threats must NOT deduplicate each other (Sol/Neon R1 regression)
        overlap_multi = [
            {"class_id": 1, "cx": 0.50, "cy": 0.45, "w": 0.16, "h": 0.16, "score": 0.85},
            {"class_id": 2, "cx": 0.50, "cy": 0.45, "w": 0.16, "h": 0.16, "score": 0.80},
            {"class_id": 3, "cx": 0.50, "cy": 0.45, "w": 0.16, "h": 0.16, "score": 0.75},
        ]
        kept_multi = rnd.filter_display_boxes(overlap_multi, max_boxes=8)
        self.assertEqual(sorted(b["class_id"] for b in kept_multi), [1, 2, 3])

        # 5. Pre-cap min_score floor prevents low-conf enemies from evicting high-conf AoE hazards
        fut_evict = [
            {"class_id": 1, "cx": 0.25 + i * 0.12, "cy": 0.40, "w": 0.08, "h": 0.08, "score": 0.31}
            for i in range(4)
        ] + [
            {"class_id": 2, "cx": 0.55, "cy": 0.60, "w": 0.20, "h": 0.18, "score": 0.92},
        ]
        kept_fut = rnd.filter_display_boxes(fut_evict, max_boxes=4, max_loot=0, min_score=0.34)
        self.assertEqual(len(kept_fut), 1)
        self.assertEqual(kept_fut[0]["class_id"], 2)

        # 6. Malformed NaN/Inf/negative/zero-area/missing/non-integral class_id boxes & partial telemetry never crash render()
        bad_boxes = [
            {"class_id": 1, "cx": float("nan"), "cy": 0.4, "w": 0.1, "h": 0.1, "score": 0.9},
            {"class_id": 2, "cx": 0.5, "cy": 0.5, "w": -0.2, "h": 0.1, "score": 0.9},
            {"class_id": 2, "cx": 0.5, "cy": 0.5, "w": 0.0, "h": 0.1, "score": 0.9},
            {"cx": 0.5, "cy": 0.5, "w": 0.1, "h": 0.1, "score": 0.9},  # missing class_id
            {"class_id": True, "cx": 0.5, "cy": 0.5, "w": 0.1, "h": 0.1, "score": 0.9},
            {"class_id": 1.8, "cx": 0.5, "cy": 0.5, "w": 0.1, "h": 0.1, "score": 0.9},  # non-integral float class_id
            {"class_id": float("inf"), "cx": 0.5, "cy": 0.5, "w": 0.1, "h": 0.1, "score": 0.9},  # inf class_id
            {"class_id": 2, "cx": 0.5, "cy": 0.91, "w": 0.14, "h": 0.12, "score": 0.85},  # high-conf bottom-center AoE stays
        ]
        kept_bad = rnd.filter_display_boxes(bad_boxes, max_boxes=8)
        self.assertEqual(len(kept_bad), 1)
        self.assertEqual(kept_bad[0]["score"], 0.85)
        self.assertEqual(rnd._parse_resolution([256, None]), None)
        self.assertEqual(rnd._parse_resolution([256, 192]), (256, 192))

        hud = rnd.HudRenderer({
            "model_arch": "folo-omni-m", "model_params": 60_200_000, "precision": "F16+TC",
            "memory_channels": 16, "rl_mode": "GeoSpatial Q-Critic (65b)", "resolution": [256, 192],
        })
        fr = Image.fromarray(make_poe2_frame(0.80, 0.70, bg_seed=42))
        partial_tel = {
            "tick_idx": None, "hp_pct": 0.8, "mana_pct": 0.7, "cur_threat_risk": 0.6,
            "resolution": [256, None],  # malformed tick resolution must fall back cleanly to self.meta
            "chosen_action_id": 0, "chosen_action_name": None, "callout_banner": "",
            "cur_boxes": bad_boxes, "fut_boxes": bad_boxes,
            "action_branches": [{"rl_score": 1.0, "valid": True}],  # missing action_id & action_name
        }
        img_out = hud.render(fr, partial_tel, fr.resize((64, 64)), infer_frame_pil=fr, live_hz=2.0)
        self.assertEqual(img_out.size, (cap.HUD_W, cap.HUD_H))

        # 7. Sparkline truly alpha-composites translucent threat fill & gridlines (not solid opaque white/amber)
        for ti in range(1, 5):
            partial_tel["tick_idx"] = ti
            partial_tel["cur_threat_risk"] = 1.6
            img_out = hud.render(fr, partial_tel, None, infer_frame_pil=fr, live_hz=2.0)
        arr = np.asarray(img_out, dtype=np.uint8)
        chart_crop = arr[595:645, 80:280, :]
        self.assertLess(float(np.median(chart_crop[:, :, 0])), 120.0, "sparkline threat fill must stay translucent")

        # 8. _render_safe_text preserves intentional layout whitespace and encodes safely on bitmap fallback font
        self.assertEqual(rnd._render_safe_text("  \u00b7  ", rnd.F_BANNER_SUB), "  \u00b7  ")
        self.assertEqual(rnd._render_safe_text("SCORE    RISK", rnd.F_TINY), "SCORE    RISK")
        self.assertEqual(rnd._render_safe_text("  N/A", rnd.F_MONO), "  N/A")
        bm = (
            rnd.ImageFont.load_default_imagefont()
            if hasattr(rnd.ImageFont, "load_default_imagefont")
            else rnd.ImageFont.load_default()
        )
        self.assertTrue(rnd._is_bitmap_font(bm))
        safe = rnd._render_safe_text("Warming up\u2026  \u00b7  A \u2014 B", bm)
        self.assertIn("  |  ", safe)
        safe.encode("ascii")


if __name__ == "__main__":
    unittest.main()
