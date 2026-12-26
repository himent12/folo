//! World Playground, session lifecycle, counterfactual branching, feature-gate, and reconnect tests.

use std::sync::atomic::Ordering;

use folo_ui::{Primitive, ScaledPixels};

use crate::api::{ApiError, Backend, FEATURE_WORLD_MODELS, WorldAction, WorldActionSpace, WorldOdeSolver};
use crate::app::test_helpers::{
    AppHarness, assert_ring_unclipped, assert_sprites_unclipped, quads_in, sp, sprites_in,
};
use crate::app::{Route, ServerMode};
use crate::store::Load;
use crate::theme::Mode;
use crate::world::WorldTab;

use super::{CallGate, WorldSpyBackend, open_world, open_world_spy};

#[test]
fn world_navigation_feature_gate_and_playground_session_flow() {
    assert_eq!(Route::parse("world"), Some(Route::World));
    let mut h = AppHarness::open_keys(1280., 800., Mode::Dark);
    h.press_settle("ctrl-8");
    h.check(|t| {
        t.route == Route::World
            && t.world_on()
            && t.world.tab == WorldTab::Playground
            && t.world.envs.ready().is_some_and(|e| e.envs.len() == 3)
            && t.world.models.ready().is_some_and(|m| m.models.len() == 3)
    });

    h.activate_settle("world-start-session");
    let sess_id = h.read(|t| {
        let s = t.world.session.as_ref().expect("active session");
        assert!(s.step == 0 && t.world.session_frame.is_some());
        s.id.clone()
    });
    h.activate_settle("world-act-1");
    h.activate_settle("world-act-2");
    let frame_before = h.read(|t| {
        let s = t.world_session();
        assert_eq!((s.step, t.world.latency_history.len()), (2, 2));
        s.frame.clone()
    });

    // Non-mutating counterfactual rollout preserves live step/frame and decodes previews.
    h.activate_settle("world-rollout-btn");
    h.check(|t| {
        let (s, r) = (t.world_session(), t.world.rollout.as_ref().unwrap());
        s.step == 2
            && s.frame == frame_before
            && r.branches.len() >= 3
            && r.branches.iter().all(|b| b.decoded.is_some() && b.cumulative_reward.is_some())
    });

    h.activate_settle("world-reset-session");
    h.check(|t| {
        let s = t.world_session();
        s.id == sess_id && s.step == 0 && t.world.latency_history.is_empty()
    });

    // Feature gate renders settings CTA when feature absent.
    h.mutate_frame(|t| {
        t.store.features.retain(|f| f != FEATURE_WORLD_MODELS);
    });
    h.assert_keys(&["world-settings"]);
}

#[test]
fn world_rollout_race_cleanup_model_switch_and_frame_recovery() {
    // 1. Rollout raced with step discards stale result & disables Compare while session_busy.
    let (api, mut h) = open_world_spy(true, WorldTab::Playground);
    h.activate_settle("world-start-session");
    let release = CallGate::hold(&api.rollout_gate, &mut h, |t, cx| t.world_compare_counterfactuals(cx));
    assert!(h.update(|t, _, _| t.world.rollout_busy));
    h.step_cx(1, |t, cx| t.world_step(WorldAction::Discrete(1), cx));
    assert_eq!(h.update(|t, _, _| (t.world_session().step, t.world.rollout_busy)), (1, false));
    let _ = release.send(());
    h.settle();
    h.check(|t| !t.world.rollout_busy && t.world.rollout.is_none());
    h.activate_settle("world-rollout-btn");
    h.check(|t| !t.world.rollout_busy && t.world.rollout.is_some());
    h.mutate_frame(|t| t.world.session_busy = true);
    assert!(!h.is_mounted("world-rollout-btn") && h.is_mounted("world-rollout-btn-disabled"));

    // 2. Switching model invalidates active session & syncs continuous controls.
    h.mutate_frame(|t| t.world.session_busy = false);
    let arena_sess = h.read(|t| t.world_session().id.clone());
    h.act_settle(|t, cx| t.world_select_model("wm_drive".into(), cx));
    assert!(api.deleted_sessions.lock().unwrap().contains(&arena_sess));
    h.check(|t| {
        t.world.session.is_none()
            && t.world.session_frame.is_none()
            && t.world.rollout.is_none()
            && !t.world.session_busy
            && !t.world.rollout_busy
            && t.world.selected_env == "drive"
            && t.world.continuous_values == vec![0.0, 0.0]
    });

    // 3. Cleanup on retry_all, backend switch, stale create RAII Drop, overlapping create, and failed restart.
    let (api_a, mut h) = open_world_spy(true, WorldTab::Playground);
    h.activate_settle("world-start-session");
    let s1 = h.read(|t| t.world_session().id.clone());
    h.retry_all();
    assert!(api_a.deleted_sessions.lock().unwrap().contains(&s1));

    h.activate_settle("world-start-session");
    let s2 = h.read(|t| t.world_session().id.clone());
    let api_b = WorldSpyBackend::new(true);
    h.act_settle(|t, cx| t.set_backend(api_b.clone(), ServerMode::Mock, cx));
    assert!(
        api_a.deleted_sessions.lock().unwrap().contains(&s2)
            && api_b.deleted_sessions.lock().unwrap().is_empty()
    );

    let release = CallGate::hold(&api_b.create_gate, &mut h, |t, cx| t.world_start_session(cx));
    let api_c = WorldSpyBackend::new(true);
    h.step_cx(1, |t, cx| t.set_backend(api_c.clone(), ServerMode::Mock, cx));
    let _ = release.send(());
    h.settle();
    let created_on_b = api_b.created_sessions.lock().unwrap().clone();
    assert!(created_on_b.len() == 1 && api_b.deleted_sessions.lock().unwrap().contains(&created_on_b[0]));

    let release2 = CallGate::hold(&api_c.create_gate, &mut h, |t, cx| t.world_start_session(cx));
    h.step_cx(1, |t, cx| t.world_start_session(cx));
    let active_after = h.upd(|t| t.world_session().id.clone());
    let _ = release2.send(());
    h.settle();
    let created_on_c = api_c.created_sessions.lock().unwrap().clone();
    let stale_id = created_on_c.iter().find(|id| **id != active_after).unwrap();
    assert!(
        h.read(|t| t.world_session().id == active_after)
            && created_on_c.len() == 2
            && api_c.deleted_sessions.lock().unwrap().contains(stale_id)
    );

    api_c.fail_next_create.store(true, Ordering::SeqCst);
    h.act_settle(|t, cx| t.world_start_session(cx));
    assert!(api_c.deleted_sessions.lock().unwrap().contains(&active_after));
    h.check(|t| {
        t.world.session.is_none() && t.world.session_frame.is_none() && t.world.session_error.is_some()
    });

    // 4. Frame decode failure preserves last frame, Retry frame recovers without stepping, reset clears stale pixels.
    let (api, mut h) = open_world_spy(true, WorldTab::Playground);
    h.activate_settle("world-start-session");
    let displayed =
        |t: &crate::app::FoloApp| (t.world_session().step, t.world.session_frame.as_ref().map(|f| f.step));
    let stats = |t: &crate::app::FoloApp| {
        (t.world.last_reward, t.world.last_latency_ms, t.world.latency_history.len())
    };
    for expected in [(1, Some(0)), (2, Some(0))] {
        api.fail_next_frame.store(true, Ordering::SeqCst);
        h.activate_settle("world-act-1");
        assert_eq!(h.read(displayed), expected);
        assert!(h.read(|t| t.world.session_error.is_some()));
    }
    let before = h.read(stats);
    api.fail_next_frame.store(true, Ordering::SeqCst);
    h.activate_settle("world-retry-frame");
    assert_eq!(h.read(displayed), (2, Some(0)));
    h.activate_settle("world-retry-frame");
    assert_eq!(
        (h.read(displayed), h.read(stats), h.is_mounted("world-retry-frame")),
        ((2, Some(2)), before, false)
    );
    h.activate_settle("world-act-1");
    assert_eq!((h.read(displayed), h.read(|t| t.world.session_error.is_none())), ((3, Some(3)), true));
    api.fail_next_frame.store(true, Ordering::SeqCst);
    h.activate_settle("world-reset-session");
    assert_eq!((h.read(displayed), h.read(|t| t.world.session_error.is_some())), ((0, None), true));
    h.activate_settle("world-retry-frame");
    assert_eq!((h.read(displayed), h.read(|t| t.world.session_error.is_none())), ((0, Some(0)), true));
}

#[test]
fn world_empty_setup_idle_skeleton_and_reconnect_sanitization() {
    // 1. Empty world setup opens the right form and preserves drafts.
    let mut h = open_world(960., 620.);
    h.notify_settle(|t, _| t.world.models.ready_mut().unwrap().models.clear());
    h.activate_settle("world-first-train");
    h.check(|t| t.world.tab == WorldTab::Runs && t.world.new_run_form.is_some());
    h.notify_settle(|t, cx| {
        t.world.datasets.ready_mut().unwrap().datasets.clear();
        t.world_close_new_run_form(cx);
        t.world_set_tab(WorldTab::Models, cx);
    });
    h.activate_settle("world-first-generate");
    h.check(|t| t.world.tab == WorldTab::Datasets && t.world.synth_form.is_some());
    let draft = h.read(|t| t.world.form_seq);
    h.notify_settle(|t, cx| t.world_set_tab(WorldTab::Runs, cx));
    h.activate_settle("world-first-generate");
    h.check(|t| t.world.tab == WorldTab::Datasets && t.world.form_seq == draft);

    // 2. Load::Idle renders the same loading skeleton as Load::Loading (not empty state).
    let mut h = open_world(1280., 800.);
    h.mutate_frame(|t| {
        t.clear_focus();
        t.hold_loading = true;
        t.world.models = Load::Idle;
    });
    let idle_quads = h.scene().primitives.len();
    assert!(!h.is_mounted("world-start-session") && !h.is_mounted("world-models-retry"));
    h.mutate_frame(|t| t.world.models = Load::Loading);
    assert_eq!(idle_quads, h.scene().primitives.len());

    // 3. Initial model sanitizes solver/denoise steps & reconnect clears only unreachable errors.
    let api = WorldSpyBackend::new(true);
    let mut custom = api.inner.world_models().unwrap();
    (custom.models[0].denoise_steps, custom.models[0].solver) = (3, WorldOdeSolver::Unknown);
    *api.models_override.lock().unwrap() = Some(custom);
    let mut h = AppHarness::open_api_keys(api, 1280., 800., Mode::Dark);
    h.nav(Route::World);
    h.check(|t| (t.world.denoise_steps, t.world.solver) == (4, WorldOdeSolver::Euler));
    h.world_tab(WorldTab::Datasets);
    h.activate_settle("world-ds-synth-open");
    h.world_tab(WorldTab::Runs);
    h.activate_settle("world-run-new-open");
    h.act(|t, cx| {
        let unreach = ApiError::new("server_unreachable", "down");
        t.world.session_error = Some(unreach.clone());
        t.world.rollout_error = Some(ApiError::new("invalid_action", "bad"));
        t.world.synth_form.as_mut().unwrap().error = Some(unreach.clone());
        t.world.new_run_form.as_mut().unwrap().error = Some(unreach);
        t.reconnected(cx);
        assert!(
            t.world.session_error.is_none()
                && t.world.rollout_error.is_some()
                && t.world.synth_form.as_ref().unwrap().error.is_none()
                && t.world_run_form().error.is_none()
        );
    });
}

#[test]
fn world_playground_solver_picker_reaches_unipc2_and_fits_compact_and_wide() {
    let (api, mut h) = open_world_spy(true, WorldTab::Playground);
    h.focus("world-solver-seg");
    h.press_settle("end");
    assert_eq!(h.read(|t| t.world.solver), WorldOdeSolver::UniPc2);

    h.activate_settle("world-start-session");
    let req = api.created_session_reqs.lock().unwrap().last().cloned().unwrap();
    assert_eq!(req.solver, Some(WorldOdeSolver::UniPc2));
    assert_eq!(h.read(|t| t.world_session().solver), WorldOdeSolver::UniPc2);

    let down_key = h.read(|t| match &t.world_session().action_space {
        WorldActionSpace::Discrete { names } => {
            let idx = names.iter().position(|n| n == "down").expect("arena down action");
            format!("world-act-{idx}")
        }
        other => panic!("expected discrete action space, got {other:?}"),
    });
    let focus = h.theme(|t| t.focus);
    let live_frame = h.read(|t| t.world.session_frame.as_ref().unwrap().image.clone());

    // Check horizontal and vertical layout fit across compact, standard, and wide viewports.
    for (w, h_px, single_settings_row, label) in [
        (960., 620., false, "Playground UniPC-2 960x620"),
        (1280., 800., true, "Playground UniPC-2 1280x800"),
        (1440., 900., true, "Playground UniPC-2 1440x900"),
    ] {
        h.resize(w, h_px);
        h.frame();
        assert_sprites_unclipped(sprites_in(h.scene(), |_| true), Some(w), label);
        let image = h
            .scene()
            .primitives
            .iter()
            .find_map(|p| match p {
                Primitive::Image(image) if std::sync::Arc::ptr_eq(&image.image, &live_frame) => Some(image),
                _ => None,
            })
            .expect("live World frame should be painted");
        let top = sp(image.bounds.origin.y);
        let bottom = sp(image.bounds.bottom());
        assert!(
            top >= sp(image.clip.origin.y).max(0.) - 1. && bottom <= sp(image.clip.bottom()).min(h_px) + 1.,
            "{label}: live image at {top}..{bottom} is clipped"
        );

        let mut focus_bounds = |key: &str| {
            h.drive_frame(|t, win, cx| {
                t.kb = true;
                t.focus_key(key, win, cx);
                cx.notify();
            });
            let rings = quads_in(h.scene(), |q| {
                q.border_color == focus && q.border_widths.top >= ScaledPixels::from(2.)
            });
            let r = assert_ring_unclipped(&rings, false, &format!("{label} {key}"));
            assert!(
                sp(r.right()) <= w + 1. && sp(r.bottom()) <= h_px + 1.,
                "{label} {key} clipped outside {w}x{h_px}: {r:?}"
            );
            r
        };
        let solver_r = focus_bounds("world-solver-seg");
        let denoise_r = focus_bounds("world-denoise-seg");
        if single_settings_row {
            assert!(
                (sp(solver_r.origin.y) - sp(denoise_r.origin.y)).abs() <= 1.5,
                "{label}: solver and denoise should share one row (solver={solver_r:?}, denoise={denoise_r:?})"
            );
        }
        let _ = focus_bounds("world-rollout-btn");
        let _ = focus_bounds(&down_key);
    }
}
