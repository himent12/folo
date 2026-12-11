#!/usr/bin/env python3
"""CPU-only unit tests for 60+ Hz controller, virtual cursor overlays, and PoE2 build/item advisor.

Uses a mocked `DummyInputBackend` exclusively — emits ZERO real OS input events and touches ZERO GPU.
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import tempfile
import threading
import time
import unittest
from contextlib import redirect_stderr
from pathlib import Path

from PIL import Image

_SCRIPTS_DIR = str(Path(__file__).resolve().parent)
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

import live_poe2_build as lb  # noqa: E402
import live_poe2_control as lc  # noqa: E402
import live_poe2_hud as lhud  # noqa: E402
import live_poe2_overlay as lov  # noqa: E402
import live_poe2_render as lren  # noqa: E402
import live_poe2_rpc as lrpc  # noqa: E402


class DummyInputBackend:
    """In-memory `InputBackend` recording every event without touching the OS."""

    def __init__(self) -> None:
        self.events: list[tuple[str, Any]] = []
        self.cursor: tuple[int, int] = (640, 360)
        self.focused_rect: tuple[int, int, int, int] | None = (100, 50, 1280, 720)
        self.focused_hwnd: int | None = 12345
        self.next_hotkeys: tuple[bool, bool] = (False, False)
        self.fail_release_once: bool = False

    def move_mouse_abs(self, x: int, y: int) -> bool:
        self.events.append(("move", (x, y)))
        self.cursor = (x, y)
        return True

    def mouse_button(self, button: str, down: bool) -> bool:
        if not down and self.fail_release_once:
            self.fail_release_once = False
            return False
        self.events.append(("mouse", (button, down)))
        return True

    def key_event(self, key: str, down: bool) -> bool:
        if not down and self.fail_release_once:
            self.fail_release_once = False
            return False
        self.events.append(("key", (key, down)))
        return True

    def get_cursor_pos(self) -> tuple[int, int] | None:
        return self.cursor

    def get_focused_window_rect(self, title_substr: str, target_hwnd: int | None = None) -> tuple[int, int, int, int] | None:
        if not (title_substr or "").strip():
            return None
        if target_hwnd is not None and self.focused_hwnd != target_hwnd:
            return None
        return self.focused_rect

    def poll_hotkey_edges(self) -> tuple[bool, bool]:
        out = self.next_hotkeys
        self.next_hotkeys = (False, False)
        return out


def _sample_tel(
    *,
    mode: str = "hybrid",
    aim_x: float = 0.72,
    aim_y: float = 0.38,
    buttons: dict[str, bool] | None = None,
    valid: bool = True,
    target_box: list[float] | None = None,
    cursor_mode: str = "target_lock",
) -> dict[str, Any]:
    btns = {
        "move_w": False,
        "move_a": False,
        "move_s": False,
        "move_d": True,
        "primary_attack": True,
        "secondary_skill": False,
        "skill_burst": False,
        "dodge_roll": False,
        "life_flask": False,
    }
    if buttons:
        btns.update(buttons)
    ctrl: dict[str, Any] = {
        "aim_x": aim_x,
        "aim_y": aim_y,
        "hero_x": 0.50,
        "hero_y": 0.46,
        "move_dx": 0.80,
        "move_dy": -0.25,
        "cursor_mode": cursor_mode,
        "buttons": btns,
    }
    if target_box is not None:
        ctrl["target_box"] = target_box
    return {
        "tick_idx": 42,
        "mode": mode,
        "resolution": [256, 256],
        "memory_channels": 16,
        "rl_mode": "GeoSpatial Q-Critic (65b)",
        "detect_ms": 4.6,
        "total_ms": 4.9,
        "hp_pct": 0.84,
        "mana_pct": 0.71,
        "cur_threat_risk": 0.52,
        "chosen_action_id": 2,
        "chosen_action_name": "Attack / Skill",
        "chosen_risk": 0.24,
        "chosen_value": 1.18,
        "recommendation_valid": valid,
        "used_prior": True,
        "lookahead_sec": 0.0,
        "cur_boxes": [
            {"class_id": 0, "cx": 0.50, "cy": 0.46, "w": 0.08, "h": 0.14, "score": 0.92},
            {"class_id": 1, "cx": 0.72, "cy": 0.38, "w": 0.10, "h": 0.14, "score": 0.86},
            {"class_id": 2, "cx": 0.44, "cy": 0.52, "w": 0.14, "h": 0.12, "score": 0.78},
        ],
        "fut_boxes": [
            {"class_id": 2, "cx": 0.48, "cy": 0.50, "w": 0.15, "h": 0.13, "score": 0.72},
        ],
        "action_branches": [
            {"action_id": i, "action_name": f"Act{i}", "rl_score": 0.4 + 0.1 * i, "risk": 0.3, "valid": True}
            for i in range(8)
        ],
        "control": ctrl,
    }


class TestPoe2BuildAndItemScorer(unittest.TestCase):
    def test_curated_builds_validate_and_passive_checkpoints(self) -> None:
        builds = lb.load_builds()
        self.assertGreaterEqual(len(builds), 6)
        for bid, b in builds.items():
            self.assertEqual(b["id"], bid)
            self.assertTrue(b.get("preferred_weapons"))
            self.assertTrue(b.get("weapon_stat_weights"))
            self.assertTrue(b.get("armor_stat_weights"))
            cp = b.get("combat_profile") or {}
            self.assertIn(cp.get("move_style"), ("wasd", "click"))
            self.assertIsInstance(cp.get("keybinds"), dict)
            # Passive tree checkpoints cover levels 1..100 cleanly.
            for lvl in (1, 15, 45, 70, 95):
                rec = lb.get_passive_recommendation(b, lvl)
                self.assertTrue(rec.strip(), f"empty passive tree tip for {bid} lv{lvl}")
        self.assertEqual(lb.get_build("deadeye")["id"], "lightning_arrow_deadeye")
        with self.assertRaises(ValueError):
            lb.get_build("nonexistent_build_xyz")

    def test_weapon_parsing_canonical_matching_and_scoring(self) -> None:
        endgame_bow = """Item Class: Bows
Rarity: Rare
Stormsong
Dualstring Bow
--------
Physical Damage: 165-290 (augmented)
Elemental Damage: 75-160 (augmented)
Critical Hit Chance: 8.60% (augmented)
Attacks per Second: 1.55 (augmented)
--------
+4 to Level of all Projectile Skills
22% increased Attack Speed
+38% to Critical Damage Bonus
"""
        deadeye = lb.get_build("lightning_arrow_deadeye")
        tactician = lb.get_build("stormblast_tactician")
        lich = lb.get_build("ed_contagion_lich")

        parsed = lb.parse_poe2_item_text(endgame_bow)
        self.assertAlmostEqual(parsed.pdps, 0.5 * (165 + 290) * 1.55, places=2)
        self.assertAlmostEqual(parsed.edps, 0.5 * (75 + 160) * 1.55, places=2)
        self.assertEqual(parsed.stats["plus_projectile_skills"], 4.0)

        ev_de = lb.score_item_for_build(parsed, deadeye)
        self.assertTrue(ev_de.weapon_match)
        self.assertEqual(ev_de.tier, "S")
        self.assertEqual(ev_de.verdict, "UPGRADE")

        # Critical regression guard: "Bow" MUST NOT substring-match "Crossbow".
        ev_tac = lb.score_item_for_build(parsed, tactician)
        self.assertFalse(ev_tac.weapon_match)
        self.assertLess(ev_tac.score, ev_de.score * 0.5)

        ev_lich = lb.score_item_for_build(parsed, lich)
        self.assertFalse(ev_lich.weapon_match)

        chaos_wand = """Item Class: Wands
Rarity: Rare
Blightcall
Withered Wand
--------
+5 to Level of all Chaos Spell Skills
98% increased Spell Damage
+34% to Chaos Damage over Time Multiplier
24% increased Cast Speed
"""
        ev_wand = lb.score_item_for_build(chaos_wand, lich)
        self.assertTrue(ev_wand.weapon_match)
        self.assertEqual(ev_wand.tier, "S")
        self.assertIn("UPGRADE", ev_wand.summary)

    def test_shield_and_dual_resistance_and_vendor_trash(self) -> None:
        tower_shield = """Item Class: Shields
Rarity: Rare
Kitava's Bastion
Tower Shield
--------
Armour: 1480 (augmented)
Chance to Block: 31%
--------
+152 to maximum Life
+36% to Fire and Cold Resistances
+24% to Chaos Resistance
"""
        smith = lb.get_build("shield_wall_smith")
        parsed = lb.parse_poe2_item_text(tower_shield)
        self.assertEqual(parsed.stats["shield_armour"], 1480.0)
        self.assertEqual(parsed.stats["fire_res"], 36.0)
        self.assertEqual(parsed.stats["total_ele_res"], 72.0)
        ev = lb.score_item_for_build(parsed, smith)
        self.assertTrue(ev.weapon_match)
        self.assertIn(ev.tier, ("S", "A"))

        trash_mace = """Item Class: One Hand Maces
Rarity: Normal
Driftwood Club
--------
Physical Damage: 5-8
Attacks per Second: 1.20
"""
        ev_trash = lb.score_item_for_build(trash_mace, lb.get_build("ed_contagion_lich"))
        self.assertEqual(ev_trash.tier, "D")
        self.assertEqual(ev_trash.verdict, "VENDOR")

    def test_sceptre_base_spirit_all_skills_minion_res_and_focus_match(self) -> None:
        sceptre = """Item Class: Sceptres
Rarity: Normal
Rattling Sceptre
--------
Spirit: 100
--------
Minions have +25% to all Elemental Resistances
+2 to Level of all Skills
"""
        parsed = lb.parse_poe2_item_text(sceptre)
        self.assertEqual(parsed.stats["spirit"], 100.0)
        self.assertEqual(parsed.stats["plus_minion_skills"], 2.0)
        self.assertNotIn("total_ele_res", parsed.stats)
        ev = lb.score_item_for_build(parsed, lb.get_build("minion_infernalist"))
        self.assertGreater(ev.score, 40.0)

        focus = """Item Class: Foci
Rarity: Rare
Void Mirror
Crystal Focus
--------
+2 to Level of all Spell Skills
65% increased Spell Damage
"""
        ev_focus = lb.score_item_for_build(focus, lb.get_build("ed_contagion_lich"))
        self.assertTrue(ev_focus.weapon_match)


class TestDesktopControllerSafety(unittest.TestCase):
    def test_dry_run_default_emits_zero_events(self) -> None:
        be = DummyInputBackend()
        ctrl = lc.DesktopController(lc.ControllerConfig(enable_control=False), backend=be)
        ctrl.set_armed(True)
        self.assertFalse(ctrl.armed)
        st = ctrl.apply(_sample_tel())
        self.assertEqual(st, "DRY-RUN")
        self.assertEqual(be.events, [])
        ctrl.close()

    def test_arm_dispatch_cooldowns_focus_takeover_and_kill_switch(self) -> None:
        now = [10.0]
        be = DummyInputBackend()
        cfg = lc.ControllerConfig(
            enable_control=True,
            move_style="wasd",
            flask_cooldown_s=0.90,
            dodge_cooldown_s=0.45,
            tap_duration_s=0.05,
            takeover_px=100.0,
            takeover_pause_s=1.5,
        )
        ctrl = lc.DesktopController(cfg, backend=be, clock=lambda: now[0])
        # Starts disarmed -> zero OS events.
        self.assertEqual(ctrl.apply(_sample_tel()), "DISARMED [F8]")
        self.assertEqual(be.events, [])

        # Global F8 arms the controller.
        be.next_hotkeys = (True, False)
        st = ctrl.apply(_sample_tel(buttons={"move_d": True, "primary_attack": True, "life_flask": True}))
        self.assertEqual(st, "ARMED [F8]")
        self.assertTrue(ctrl.armed)
        self.assertIn(("key", ("1", True)), be.events)
        self.assertIn(("key", ("d", True)), be.events)
        self.assertIn(("mouse", ("LMB", True)), be.events)

        # Advance past tap_duration_s (0.05s) but inside flask_cooldown_s (0.90s): flask releases and does NOT re-fire.
        be.events.clear()
        now[0] = 10.10
        ctrl.apply(_sample_tel(buttons={"move_d": True, "primary_attack": True, "life_flask": True}))
        self.assertIn(("key", ("1", False)), be.events)
        self.assertNotIn(("key", ("1", True)), be.events)

        # Focus loss immediately releases ALL held inputs.
        be.events.clear()
        be.focused_rect = None
        now[0] = 10.20
        self.assertEqual(ctrl.apply(_sample_tel()), "UNFOCUSED")
        self.assertIn(("key", ("d", False)), be.events)
        self.assertIn(("mouse", ("LMB", False)), be.events)

        # Regain focus, dispatch once, then simulate human grabbing the mouse (> 100 px away).
        be.focused_rect = (100, 50, 1280, 720)
        now[0] = 10.30
        self.assertEqual(ctrl.apply(_sample_tel()), "ARMED [F8]")
        be.events.clear()
        be.cursor = (be.cursor[0] + 220, be.cursor[1])
        now[0] = 10.35
        self.assertEqual(ctrl.apply(_sample_tel()), "USER OVERRIDE")
        self.assertIn(("key", ("d", False)), be.events)
        self.assertIn(("mouse", ("LMB", False)), be.events)

        # Still paused during takeover_pause_s.
        be.events.clear()
        now[0] = 11.00
        self.assertEqual(ctrl.apply(_sample_tel()), "USER OVERRIDE")
        self.assertEqual(be.events, [])

        # Resumes after pause, then F9/Esc kill-switch immediately disarms and releases.
        now[0] = 12.00
        self.assertEqual(ctrl.apply(_sample_tel()), "ARMED [F8]")
        be.events.clear()
        be.next_hotkeys = (False, True)
        now[0] = 12.05
        self.assertEqual(ctrl.apply(_sample_tel()), "KILLED [F9/ESC]")
        self.assertFalse(ctrl.armed)
        self.assertIn(("key", ("d", False)), be.events)
        self.assertIn(("mouse", ("LMB", False)), be.events)
        ctrl.close()

    def test_click_to_move_and_invalid_recommendation_releases(self) -> None:
        be = DummyInputBackend()
        ctrl = lc.DesktopController(lc.ControllerConfig(enable_control=True, move_style="click"), backend=be)
        ctrl.set_armed(True)
        ctrl.apply(_sample_tel(buttons={"move_w": True, "move_d": False, "primary_attack": False}))
        self.assertIn(("mouse", ("LMB", True)), be.events)
        self.assertNotIn(("key", ("w", True)), be.events)
        be.events.clear()
        self.assertEqual(ctrl.apply(_sample_tel(valid=False)), "ARMED · WAIT")
        self.assertIn(("mouse", ("LMB", False)), be.events)
        ctrl.close()
        ctrl.set_armed(True)
        self.assertFalse(ctrl.armed)

    def test_kill_dominates_f8_hwnd_mismatch_strict_bool_and_release_retry(self) -> None:
        be = DummyInputBackend()
        ctrl = lc.DesktopController(lc.ControllerConfig(enable_control=True), backend=be)
        # Simultaneous F8 + kill while disarmed MUST NOT arm.
        be.next_hotkeys = (True, True)
        ctrl.poll_global_hotkeys()
        self.assertFalse(ctrl.armed)

        # Arm, bind target HWND, verify mismatched foreground HWND blocks input.
        ctrl.set_armed(True)
        ctrl.set_target_hwnd(99999)
        self.assertEqual(ctrl.apply(_sample_tel()), "UNFOCUSED")
        self.assertEqual(be.events, [])

        # Match HWND and test strict bool rejection ("false" must NOT trigger key-down).
        ctrl.set_target_hwnd(12345)
        bad_tel = _sample_tel()
        bad_tel["recommendation_valid"] = "false"
        self.assertEqual(ctrl.apply(bad_tel), "ARMED · WAIT")
        bad_tel["recommendation_valid"] = True
        bad_tel["control"]["buttons"] = {"move_d": "false", "primary_attack": "false"}
        self.assertEqual(ctrl.apply(bad_tel), "ARMED [F8]")
        self.assertNotIn(("key", ("d", True)), be.events)
        self.assertNotIn(("mouse", ("LMB", True)), be.events)

        # Press D, fail key-up once, verify D stays tracked and retries cleanly on next poll_global_hotkeys().
        ctrl.apply(_sample_tel(buttons={"move_d": True, "primary_attack": False}))
        self.assertIn(("key", ("d", True)), be.events)
        be.events.clear()
        be.fail_release_once = True
        ctrl.set_armed(False)
        self.assertEqual(ctrl.status_label, "RELEASE RETRY")
        self.assertNotIn(("key", ("d", False)), be.events)
        ctrl.poll_global_hotkeys()
        self.assertIn(("key", ("d", False)), be.events)
        self.assertEqual(ctrl.status_label, "DISARMED [F8]")
        ctrl.close()
        self.assertEqual(ctrl.status_label, "CLOSED")


class TestOverlayRenderRpcAndFastLoop(unittest.TestCase):
    def test_hud_render_with_60hz_radar_cursor_keybinds_and_malformed_boxes(self) -> None:
        hud = lren.HudRenderer({"resolution": [256, 256], "memory_channels": 16, "rl_mode": "GeoSpatial Q-Critic (65b)"})
        frame = Image.new("RGB", (640, 360), (24, 28, 34))
        for cmode, tbox in (
            ("target_lock", [0.72, 0.38, 0.10, 0.14]),
            ("kite_target", [2.5, 2.5, 0.1, 0.1]),  # out-of-frame box must not raise Pillow ValueError
            ("evade_vector", [True, False, 0.1, 0.1]),
            ("center_guard", [float("nan"), 0.5, 0.1, 0.1]),
        ):
            tel = _sample_tel(
                mode="hybrid",
                cursor_mode=cmode,
                target_box=tbox,
                buttons={"move_w": True, "move_d": True, "primary_attack": True, "skill_burst": True, "dodge_roll": True},
            )
            out = hud.render(
                frame,
                tel,
                None,
                live_hz=177.2,
                mode_ui="hybrid",
                control_status="DRY-RUN",
                show_cursor=True,
                build_note="Build: ED/Contagion Lich (Lv45) · Tree: Chaos DoT + ES",
                item_note="S-TIER (92/100) UPGRADE · Blightcall · +5 Chaos Skills",
            )
            self.assertEqual(out.size, (1280, 720))

        # Extreme finite coordinates, non-dict control, and non-list fut_boxes must never raise.
        malformed = _sample_tel(mode="hybrid", target_box=[1e308, 0.5, 0.25, 0.25])
        malformed["fut_boxes"] = 7
        malformed["cur_boxes"] = [{"class_id": 1, "cx": 1e308, "cy": 0.5, "w": 0.1, "h": 0.1, "score": 0.9}]
        self.assertEqual(hud.render(frame, malformed, None, mode_ui="hybrid").size, (1280, 720))
        malformed["control"] = "bad"
        self.assertEqual(hud.render(frame, malformed, None, mode_ui="hybrid").size, (1280, 720))

    def test_cli_validation_and_rpc_flag_forwarding(self) -> None:
        ap = lhud.build_arg_parser()
        # Default with --enable-control picks hybrid @ 60 Hz.
        args_ctrl = lhud.validate_cli_args(ap, ap.parse_args(["--enable-control"]))
        self.assertEqual(args_ctrl.mode, "hybrid")
        self.assertEqual(args_ctrl.model_hz, 60.0)
        cmd = lrpc.resolve_engine_cmd(args_ctrl)
        self.assertIn("--mode", cmd)
        self.assertIn("hybrid", cmd)
        self.assertIn("--reflex-stride", cmd)
        self.assertIn("15", cmd)

        # Backwards-compat default stays mpc @ 4 Hz.
        args_def = lhud.validate_cli_args(ap, ap.parse_args([]))
        self.assertEqual(args_def.mode, "mpc")
        self.assertEqual(args_def.model_hz, 4.0)

        # Early-exit flags still validate --level, --build, and --score-item path;
        # --enable-control rejects --monitor and --region so inputs stay HWND-pinned.
        for bad_argv in (
            ["--list-builds", "--level", "999"],
            ["--list-builds", "--build", "bogus_build"],
            ["--score-item", "definitely_missing_item_12345.txt"],
            ["--enable-control", "--monitor", "1"],
            ["--enable-control", "--region", "0,0,640,360"],
        ):
            with redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    lhud.validate_cli_args(ap, ap.parse_args(bad_argv))

        # Video input always disables OS control dispatch.
        with tempfile.TemporaryDirectory() as td:
            vpath = Path(td) / "clip.mp4"
            vpath.write_bytes(b"")
            args_vid = lhud.validate_cli_args(ap, ap.parse_args(["--video", str(vpath), "--enable-control"]))
            c = lhud.build_controller_from_args(args_vid, lb.get_build("ed_contagion_lich"))
            self.assertFalse(c.enabled)
            c.close()

    def test_fast_control_loop_suppresses_stale_pre_reset_telemetry(self) -> None:
        infer_started = threading.Event()
        allow_infer_finish = threading.Event()
        call_count = [0]

        class FakeSource:
            status_note = "fake"

            def read_frame(self):
                return Image.new("RGB", (64, 64), (10, 20, 30))

            def close(self) -> None:
                pass

        class FakeClient:
            def infer(self, _frame, **_kw):
                call_count[0] += 1
                idx = call_count[0]
                if idx == 1:
                    infer_started.set()
                    allow_infer_finish.wait(timeout=2.0)
                t = _sample_tel(mode="reflex")
                t["tick_idx"] = idx
                return t, None

            def reset(self) -> None:
                pass

            def shutdown_rpc(self) -> None:
                pass

        be = DummyInputBackend()
        ctrl = lc.DesktopController(lc.ControllerConfig(enable_control=True), backend=be)
        ctrl.set_armed(True)
        loop = lhud.FastControlLoop(
            FakeSource,
            FakeClient(),
            ctrl,
            model_hz=120.0,
            mode="reflex",
            horizon=2,
            sample_steps=2,
            want_imagined_rgb=False,
        )
        try:
            self.assertTrue(infer_started.wait(timeout=2.0))
            loop.request_reset()
            allow_infer_finish.set()
            # Wait for post-reset tick (tick_idx >= 2) and confirm tick 1 was never published.
            deadline = time.monotonic() + 2.0
            seen_ticks: list[int] = []
            while time.monotonic() < deadline:
                _, tel, *_ = loop.snapshot()
                if tel is not None:
                    seen_ticks.append(int(tel["tick_idx"]))
                    if int(tel["tick_idx"]) >= 2:
                        break
                time.sleep(0.01)
            self.assertTrue(seen_ticks, "expected post-reset telemetry")
            self.assertNotIn(1, seen_ticks, "pre-reset tick 1 must not be republished")
        finally:
            loop.stop()

    def test_fast_control_loop_pause_atomicity_and_init_failure_eof(self) -> None:
        # 1. Source factory failure sets err + eof immediately instead of hanging forever.
        class DummyClient:
            def shutdown_rpc(self) -> None:
                pass

        ctrl = lc.DesktopController(lc.ControllerConfig(enable_control=False), backend=DummyInputBackend())
        bad_loop = lhud.FastControlLoop(
            lambda: (_ for _ in ()).throw(ValueError("monitor out of range")),
            DummyClient(),
            ctrl,
            model_hz=60.0,
            mode="reflex",
            horizon=2,
            sample_steps=2,
            want_imagined_rgb=False,
        )
        try:
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline:
                _, _, _, _, err, _, _, eof = bad_loop.snapshot()
                if eof:
                    break
                time.sleep(0.01)
            _, _, _, _, err, _, _, eof = bad_loop.snapshot()
            self.assertTrue(eof)
            self.assertIn("monitor out of range", err or "")
        finally:
            bad_loop.stop()
            bad_loop.stop()  # idempotent stop

        # 2. Pause during in-flight infer prevents stale key-down from remaining held.
        entered = threading.Event()
        release = threading.Event()

        class Src:
            status_note = "ok"
            target_hwnd = 12345

            def read_frame(self):
                return Image.new("RGB", (32, 32), (10, 10, 10))

            def close(self) -> None:
                pass

        class SlowClient:
            def infer(self, _frame, **_kw):
                entered.set()
                release.wait(timeout=2.0)
                return _sample_tel(mode="reflex", buttons={"move_d": True, "primary_attack": True}), None

            def shutdown_rpc(self) -> None:
                pass

        be = DummyInputBackend()
        ctrl2 = lc.DesktopController(lc.ControllerConfig(enable_control=True), backend=be)
        ctrl2.set_armed(True)
        loop2 = lhud.FastControlLoop(
            Src, SlowClient(), ctrl2,
            model_hz=60.0, mode="reflex", horizon=2, sample_steps=2, want_imagined_rgb=False,
        )
        try:
            self.assertTrue(entered.wait(timeout=2.0))
            # Captured frame is already published to viewport even while infer() is blocked.
            fr_live, *_ = loop2.snapshot()
            self.assertIsNotNone(fr_live)
            # Quick pause + resume invalidates the in-flight pre-pause RPC so D/LMB are not sent.
            loop2.set_options(paused=True)
            loop2.set_options(paused=False)
            loop2.set_options(paused=True)
            release.set()
            time.sleep(0.05)
            self.assertNotIn(("key", ("d", True)), be.events)
            self.assertNotIn(("mouse", ("LMB", True)), be.events)
        finally:
            loop2.stop()


if __name__ == "__main__":
    unittest.main()
