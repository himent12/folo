//! World Playground, session lifecycle, counterfactual branching, feature-gate, and reconnect tests.

use std::sync::atomic::Ordering;

use crate::api::{ApiError, Backend, FEATURE_WORLD_MODELS, WorldAction, WorldOdeSolver};
use crate::app::test_helpers::AppHarness;
use crate::app::{Route, ServerMode};
use crate::store::Load;
use crate::theme::Mode;
use crate::world::WorldTab;

use super::{CallGate, WorldSpyBackend};

#[test]
fn world_navigation_shortcut_and_feature_gate() {
    assert_eq!(Route::parse("world"), Some(Route::World));

    let mut h = AppHarness::open_keys(1280., 800., Mode::Dark);
    h.press("ctrl-8");
    h.settle();
    assert_eq!(h.read(|t| t.route.clone()), Route::World);
    assert!(h.read(|t| t.world_on()));
    assert!(h.read(|t| t.world.envs.ready().is_some_and(|e| e.envs.len() == 3)));
    assert!(h.read(|t| t.world.models.ready().is_some_and(|m| m.models.len() == 3)));

    // Verify feature gate shows informative empty state with settings button when feature absent.
    h.drive_frame(|this, _, cx| {
        this.store.features.retain(|f| f != FEATURE_WORLD_MODELS);
        cx.notify();
    });
    h.assert_keys(&["world-settings"]);
}

#[test]
fn world_playground_session_step_reset_and_non_mutating_counterfactuals() {
    let mut h = AppHarness::open_keys(1280., 800., Mode::Dark);
    h.nav(Route::World);
    assert_eq!(h.read(|t| t.world.tab), WorldTab::Playground);

    // Start Arena session via button and verify real decoded frame.
    h.activate_settle("world-start-session");
    let (sess_id, init_step, has_frame) = h.read(|t| {
        let s = t.world.session.as_ref().expect("active world session");
        (s.id.clone(), s.step, t.world.session_frame.is_some())
    });
    assert_eq!(init_step, 0);
    assert!(has_frame, "initial frame PNG should decode to RenderImage");

    // Step twice with discrete actions.
    h.activate_settle("world-act-1");
    h.activate_settle("world-act-2");
    let (step_before_rollout, frame_before_rollout, lat_len) = h.read(|t| {
        let s = t.world.session.as_ref().unwrap();
        (s.step, s.frame.clone(), t.world.latency_history.len())
    });
    assert_eq!(step_before_rollout, 2);
    assert_eq!(lat_len, 2);

    // Compare counterfactuals: branches must NOT mutate live session step or frame.
    h.activate_settle("world-rollout-btn");
    let (step_after_rollout, frame_after_rollout, branch_count, all_decoded) = h.read(|t| {
        let s = t.world.session.as_ref().unwrap();
        let r = t.world.rollout.as_ref().expect("counterfactual rollout result");
        (
            s.step,
            s.frame.clone(),
            r.branches.len(),
            r.branches.iter().all(|b| b.decoded.is_some() && b.cumulative_reward.is_some()),
        )
    });
    assert_eq!(step_after_rollout, step_before_rollout);
    assert_eq!(frame_after_rollout, frame_before_rollout);
    assert!(branch_count >= 3, "expected at least 3 counterfactual branches");
    assert!(all_decoded, "every counterfactual branch should render a crisp preview frame");

    // Reset session back to step 0.
    h.activate_settle("world-reset-session");
    let (reset_id, reset_step, reset_lat_len) = h.read(|t| {
        let s = t.world.session.as_ref().unwrap();
        (s.id.clone(), s.step, t.world.latency_history.len())
    });
    assert_eq!(reset_id, sess_id);
    assert_eq!(reset_step, 0);
    assert_eq!(reset_lat_len, 0);
}

#[test]
fn world_rollout_raced_with_step_never_wedges_and_compare_disables_while_session_busy() {
    let api = WorldSpyBackend::new(true);
    let mut h = AppHarness::open_api_keys(api.clone(), 1280., 800., Mode::Dark);
    h.nav(Route::World);
    h.activate_settle("world-start-session");

    // Hold rollout in flight, verify rollout_busy == true, then fire a step while rollout is running.
    let (gate, entered, release) = CallGate::pair();
    *api.rollout_gate.lock().unwrap() = Some(gate);
    h.step_held(1, |t, _, cx| t.world_compare_counterfactuals(cx));
    entered.recv().expect("rollout entered gate");
    assert!(h.update(|t, _, _| t.world.rollout_busy));

    // Step bumps session_seq + rollout_seq and clears rollout_busy immediately.
    h.step_held(1, |t, _, cx| t.world_step(WorldAction::Discrete(1), cx));
    assert_eq!(h.update(|t, _, _| t.world.session.as_ref().unwrap().step), 1);
    assert!(!h.update(|t, _, _| t.world.rollout_busy));

    // Release the stale rollout and settle: stale result must be discarded and rollout_busy stays false.
    let _ = release.send(());
    h.settle();
    assert!(!h.read(|t| t.world.rollout_busy));
    assert!(h.read(|t| t.world.rollout.is_none()), "stale rollout must not commit after step");

    // Subsequent compare works cleanly.
    h.activate_settle("world-rollout-btn");
    assert!(!h.read(|t| t.world.rollout_busy));
    assert!(h.read(|t| t.world.rollout.is_some()));

    // Compare button is disabled while session_busy is true.
    h.drive_frame(|t, _, cx| {
        t.world.session_busy = true;
        cx.notify();
    });
    assert!(!h.is_mounted("world-rollout-btn"), "Compare button must be disabled while session_busy");
    assert!(h.is_mounted("world-rollout-btn-disabled"));
}

#[test]
fn world_session_cleanup_on_retry_backend_switch_stale_create_and_failed_restart() {
    // 1. Retry (`retry_all`) closes the active session on its originating backend.
    let api_a = WorldSpyBackend::new(true);
    let mut h = AppHarness::open_api_keys(api_a.clone(), 1280., 800., Mode::Dark);
    h.nav(Route::World);
    h.activate_settle("world-start-session");
    let s1 = h.read(|t| t.world.session.as_ref().unwrap().id.clone());
    h.drive_settle(|t, _, cx| t.retry_all(cx));
    assert!(api_a.deleted_sessions.lock().unwrap().contains(&s1), "retry_all must delete live session");

    // 2. Backend switch (`set_backend`) deletes the old session on backend A, not backend B.
    h.activate_settle("world-start-session");
    let s2 = h.read(|t| t.world.session.as_ref().unwrap().id.clone());
    let api_b = WorldSpyBackend::new(true);
    h.drive_settle(|t, _, cx| t.set_backend(api_b.clone(), ServerMode::Mock, cx));
    assert!(
        api_a.deleted_sessions.lock().unwrap().contains(&s2),
        "set_backend must delete previous session on originating backend A"
    );
    assert!(api_b.deleted_sessions.lock().unwrap().is_empty());

    // 3. Stale create when backend_gen changes (UI callback skipped!) is cleaned up by Drop guard.
    let (gate, entered, release) = CallGate::pair();
    *api_b.create_gate.lock().unwrap() = Some(gate);
    h.step_held(1, |t, _, cx| t.world_start_session(cx));
    entered.recv().expect("create entered gate");
    let api_c = WorldSpyBackend::new(true);
    h.step_held(1, |t, _, cx| t.set_backend(api_c.clone(), ServerMode::Mock, cx));
    let _ = release.send(());
    h.settle();
    let created_on_b = api_b.created_sessions.lock().unwrap().clone();
    assert_eq!(created_on_b.len(), 1);
    assert!(
        api_b.deleted_sessions.lock().unwrap().contains(&created_on_b[0]),
        "orphaned session from skipped backend_gen callback must be deleted via RAII Drop"
    );

    // 4. Overlapping create on same backend (session_seq changes) cleans up the superseded session.
    let (gate2, entered2, release2) = CallGate::pair();
    *api_c.create_gate.lock().unwrap() = Some(gate2);
    h.step_held(1, |t, _, cx| t.world_start_session(cx));
    entered2.recv().expect("first create entered gate");
    // Second create immediately supersedes the first.
    h.step_held(1, |t, _, cx| t.world_start_session(cx));
    let active_after_second = h.update(|t, _, _| t.world.session.as_ref().unwrap().id.clone());
    let _ = release2.send(());
    h.settle();
    assert_eq!(h.read(|t| t.world.session.as_ref().unwrap().id.clone()), active_after_second);
    let created_on_c = api_c.created_sessions.lock().unwrap().clone();
    assert_eq!(created_on_c.len(), 2);
    let stale_id = created_on_c.iter().find(|id| **id != active_after_second).unwrap();
    assert!(
        api_c.deleted_sessions.lock().unwrap().contains(stale_id),
        "superseded create session must be deleted"
    );

    // 5. Failed restart clears the old session immediately so UI never points at a deleted session.
    api_c.fail_next_create.store(true, Ordering::SeqCst);
    h.drive_settle(|t, _, cx| t.world_start_session(cx));
    assert!(api_c.deleted_sessions.lock().unwrap().contains(&active_after_second));
    assert!(h.read(|t| t.world.session.is_none()));
    assert!(h.read(|t| t.world.session_frame.is_none()));
    assert!(h.read(|t| t.world.session_error.is_some()));
}

#[test]
fn world_model_switch_invalidates_active_session_and_syncs_controls() {
    let api = WorldSpyBackend::new(true);
    let mut h = AppHarness::open_api_keys(api.clone(), 1280., 800., Mode::Dark);
    h.nav(Route::World);
    h.activate_settle("world-start-session");
    h.activate_settle("world-rollout-btn");
    let arena_sess = h.read(|t| t.world.session.as_ref().unwrap().id.clone());
    assert!(h.read(|t| t.world.rollout.is_some() && t.world.session_frame.is_some()));

    // Switching from discrete wm_arena to continuous wm_drive invalidates the active session.
    h.drive_settle(|t, _, cx| t.world_select_model("wm_drive".into(), cx));
    assert!(api.deleted_sessions.lock().unwrap().contains(&arena_sess));
    assert!(h.read(|t| t.world.session.is_none()));
    assert!(h.read(|t| t.world.session_frame.is_none()));
    assert!(h.read(|t| t.world.rollout.is_none()));
    assert!(!h.read(|t| t.world.session_busy || t.world.rollout_busy));
    assert_eq!(h.read(|t| t.world.selected_env.clone()), "drive");
    assert_eq!(h.read(|t| t.world.continuous_values.clone()), vec![0.0, 0.0]);
}

#[test]
fn empty_world_setup_opens_the_right_form_and_keeps_a_draft() {
    let mut h = AppHarness::open_keys(960., 620., Mode::Dark);
    h.nav(Route::World);
    h.notify_settle(|t, _| {
        t.world.models.ready_mut().unwrap().models.clear();
    });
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
}

#[test]
fn world_playground_idle_models_shows_loading_skeleton_not_empty_state() {
    let mut h = AppHarness::open_keys(1280., 800., Mode::Dark);
    h.nav(Route::World);
    h.drive_frame(|t, _, cx| {
        t.clear_focus();
        t.hold_loading = true;
        t.world.models = Load::Idle;
        cx.notify();
    });
    let idle_quads = h.scene().primitives.len();
    assert!(!h.is_mounted("world-start-session"));
    assert!(!h.is_mounted("world-models-retry"));

    // Compare against explicit empty Ready([]) state: Load::Idle must match Load::Loading skeleton,
    // not the empty-state panel ("No world models available").
    h.drive_frame(|t, _, cx| {
        t.world.models = Load::Loading;
        cx.notify();
    });
    let loading_quads = h.scene().primitives.len();
    assert_eq!(
        idle_quads, loading_quads,
        "Load::Idle must render the same loading skeleton as Load::Loading"
    );
}

#[test]
fn world_frame_decode_failure_preserves_last_frame_and_surfaces_error() {
    let api = WorldSpyBackend::new(true);
    let mut h = AppHarness::open_api_keys(api.clone(), 1280., 800., Mode::Dark);
    h.nav(Route::World);
    h.activate_settle("world-start-session");
    assert!(h.read(|t| t.world.session_frame.is_some() && t.world.session_error.is_none()));

    api.fail_next_frame.store(true, Ordering::SeqCst);
    h.activate_settle("world-act-1");
    assert!(h.read(|t| t.world.session_frame.is_some()), "last valid frame must stay painted on frame error");
    assert!(
        h.read(|t| t.world.session_error.is_some()),
        "frame fetch/decode failure must surface session_error"
    );
    let displayed = |t: &crate::app::FoloApp| {
        (t.world.session.as_ref().unwrap().step, t.world.session_frame.as_ref().map(|image| image.step))
    };
    assert_eq!(h.read(displayed), (1, Some(0)));
    api.fail_next_frame.store(true, Ordering::SeqCst);
    h.activate_settle("world-act-1");
    assert_eq!(h.read(displayed), (2, Some(0)));
    let stats = |t: &crate::app::FoloApp| {
        (t.world.last_reward, t.world.last_latency_ms, t.world.latency_history.len())
    };
    let before = h.read(stats);
    api.fail_next_frame.store(true, Ordering::SeqCst);
    h.activate_settle("world-retry-frame");
    assert_eq!(h.read(displayed), (2, Some(0)));
    h.activate_settle("world-retry-frame");
    assert_eq!(h.read(displayed), (2, Some(2)));
    assert_eq!(h.read(stats), before);
    assert!(!h.is_mounted("world-retry-frame"));
    h.activate_settle("world-act-1");
    assert_eq!(h.read(displayed), (3, Some(3)));
    assert!(h.read(|t| t.world.session_error.is_none()));
    api.fail_next_frame.store(true, Ordering::SeqCst);
    h.activate_settle("world-reset-session");
    assert_eq!(h.read(displayed), (0, None));
    assert!(h.read(|t| t.world.session_error.is_some()));
    h.activate_settle("world-retry-frame");
    assert_eq!(h.read(displayed), (0, Some(0)));
    assert!(h.read(|t| t.world.session_error.is_none()));
}

#[test]
fn world_reconnect_clears_unreachable_errors_and_initial_model_sanitizes_solver_steps() {
    let api = WorldSpyBackend::new(true);
    let mut custom_models = api.inner.world_models().unwrap();
    custom_models.models[0].denoise_steps = 3;
    custom_models.models[0].solver = WorldOdeSolver::Unknown;
    *api.models_override.lock().unwrap() = Some(custom_models);

    let mut h = AppHarness::open_api_keys(api, 1280., 800., Mode::Dark);
    h.nav(Route::World);
    assert_eq!(h.read(|t| t.world.denoise_steps), 4);
    assert_eq!(h.read(|t| t.world.solver), WorldOdeSolver::Euler);

    // Verify clear_unreachable_dialogs clears world unreachable errors and preserves other errors.
    h.drive_settle(|t, _, cx| t.world_set_tab(WorldTab::Datasets, cx));
    h.activate_settle("world-ds-synth-open");
    h.drive_settle(|t, _, cx| t.world_set_tab(WorldTab::Runs, cx));
    h.activate_settle("world-run-new-open");
    h.drive(|t, _, cx| {
        let unreach = ApiError::new("server_unreachable", "down");
        let other = ApiError::new("invalid_action", "bad");
        t.world.session_error = Some(unreach.clone());
        t.world.rollout_error = Some(other);
        t.world.synth_form.as_mut().unwrap().error = Some(unreach.clone());
        t.world.new_run_form.as_mut().unwrap().error = Some(unreach);
        t.reconnected(cx);
        assert!(t.world.session_error.is_none());
        assert!(t.world.rollout_error.is_some());
        assert!(t.world.synth_form.as_ref().unwrap().error.is_none());
        assert!(t.world.new_run_form.as_ref().unwrap().error.is_none());
    });
}
