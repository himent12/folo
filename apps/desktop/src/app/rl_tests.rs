//! Reinforcement Learning screen, state/actions, SSE live updates, and "RL this model" handoffs.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::channel;
use std::time::Duration;

use crate::api::*;
use crate::app::test_helpers::{AppHarness, CallGate, delegate_backend_core};
use crate::app::{FoloApp, Route, Section};
use crate::rl::RlTab;
use crate::world::WorldTab;

fn assert_envs(app: &FoloApp, want: &[&str]) {
    let ids = &app.rl.selected_env_ids;
    assert!(ids.len() == want.len() && want.iter().all(|w| ids.contains(*w)), "got {ids:?}, want {want:?}");
}

#[test]
fn rl_studio_routes_handoffs_feature_gate_and_action_space_compatibility() {
    assert_eq!(
        (Route::parse("/rl"), Route::parse("rl"), Route::Rl.path().as_str(), Route::Rl.section()),
        (Some(Route::Rl), Some(Route::Rl), "/rl", Section::Rl)
    );

    let api = Arc::new(crate::api::mock::MockBackend::new(4200, false));
    let mut h = AppHarness::open_with(api);
    h.nav(Route::Rl);
    h.read(|app| {
        assert!(app.route == Route::Rl && app.rl_on());
        let agents = app.rl.agents.ready().expect("rl agents loaded");
        assert_eq!(agents.len(), 3);
        for id in [LabelAgentId::Claude, LabelAgentId::Codex, LabelAgentId::Antigravity] {
            assert!(agents.iter().any(|a| a.id == id));
        }
        assert!(!app.rl.base_models.ready().unwrap().is_empty() && !app.rl.envs.ready().unwrap().is_empty());
        assert_envs(app, &["builtin_arena_chase"]);
        assert!(!app.rl.previews.is_empty());
    });

    h.act(|app, _| {
        for (preset, want) in [(RlPreset::Fast, (8, 2, 1)), (RlPreset::Sota, (50, 8, 4))] {
            app.rl.apply_preset(preset);
            assert_eq!((app.rl.iterations, app.rl.episodes_per_env, app.rl.dyna_rounds), want);
        }
        app.rl.apply_preset(RlPreset::Fast);
        app.rl.clear_env_selection();
        assert_envs(app, &[]);
        app.rl.select_all_envs();
        assert!(
            app.rl.selected_env_ids.len() == 3 && !app.rl.selected_env_ids.contains("builtin_breakout_rally")
        );
        let first = app.rl.envs.ready().unwrap()[0].id.clone();
        app.rl.toggle_env(&first);
        assert_eq!(app.rl.selected_env_ids.len(), 2);
    });

    let before_envs = h.read(|app| app.rl.envs.ready().unwrap().len());
    h.act_settle(|app, cx| {
        (app.rl.agent_id, app.rl.count) = (LabelAgentId::Antigravity, 2);
        (app.rl.goal, app.rl.difficulty_spread) =
            ("stress-test moving obstacle evasion".into(), "adversarial".into());
        app.rl_generate_envs(cx);
    });
    h.read(|app| {
        assert!(!app.rl.generating && app.rl.gen_error.is_none());
        assert_eq!(app.rl.envs.ready().unwrap().len(), before_envs + 2);
        assert!(app.rl.last_rationale.is_some() && app.rl.last_usage.is_some());
    });

    let before_policies = h.read(|app| app.rl.policies.ready().unwrap().len());
    h.act_settle(|app, cx| {
        (app.frozen, app.rl.iterations) = (false, 3);
        app.rl_start_run(cx);
    });
    let run_id = h.read(|app| app.rl.active_run_id.clone().expect("active run"));
    for tick in 1..=80 {
        std::thread::sleep(Duration::from_millis(15));
        h.act_settle(|app, cx| _ = app.rl_pump(tick, cx));
        if h.read(|app| {
            app.rl
                .runs
                .ready()
                .and_then(|l| l.iter().find(|r| r.id == run_id))
                .is_some_and(|r| r.status == RlRunStatus::Done)
        }) {
            break;
        }
    }
    h.read(|app| {
        let run = app.rl.runs.ready().unwrap().iter().find(|r| r.id == run_id).unwrap();
        assert!(
            run.status == RlRunStatus::Done
                && run.policy_id.is_some()
                && app.rl.policies.ready().unwrap().len() > before_policies
        );
    });
    for tab in [RlTab::Runs, RlTab::Policies, RlTab::Studio] {
        h.act_frame(|app, cx| app.rl_set_tab(tab, cx));
        h.check_eq(|app| app.rl.tab, tab);
    }

    let mut h = AppHarness::settled();
    let model_id = h.first_model();
    h.nav(Route::Model(model_id.clone()));
    h.activate_settle("model-rl");
    h.check(|app| {
        app.route == Route::Rl
            && app.rl.selected_base_id.as_deref() == Some(format!("detect:{model_id}").as_str())
    });
    h.nav(Route::World);
    h.world_tab(WorldTab::Models);
    h.activate_settle("world-model-rl-wm_arena");
    h.check(|app| app.route == Route::Rl && app.rl.selected_base_id.as_deref() == Some("world:wm_arena"));

    h.act(|app, _| {
        app.rl.selected_base_id = Some("world:wm_breakout".into());
        app.rl.select_default_env();
        assert_envs(app, &["builtin_breakout_rally"]);
        app.rl.select_all_envs();
        assert_envs(app, &["builtin_breakout_rally"]);

        app.rl.selected_base_id = Some("detect:m_44c0".into());
        app.rl.select_default_env();
        assert_envs(app, &["builtin_arena_chase"]);
        app.rl.clear_env_selection();
        app.rl.toggle_env("builtin_breakout_rally");
        app.rl.select_all_envs();
        assert_envs(app, &["builtin_breakout_rally"]);
        app.rl.clear_env_selection();
        app.rl.select_all_envs();
        assert!(
            app.rl.selected_env_ids.len() == 3 && !app.rl.selected_env_ids.contains("builtin_breakout_rally")
        );

        let mut reordered = app.rl.base_models.ready().unwrap()[0].clone();
        reordered.id = "world:wm_vertical3".into();
        reordered.action_space =
            Some(WorldActionSpace::Discrete { names: vec!["stay".into(), "up".into(), "down".into()] });
        app.rl.base_models.ready_mut().unwrap().push(reordered);
        for id in ["world:wm_drive", "world:wm_vertical3"] {
            app.rl.selected_base_id = Some(id.into());
            app.rl.select_default_env();
            assert_envs(app, &[]);
            app.rl.select_all_envs();
            assert_envs(app, &[]);
        }
    });

    h.drive_frame(|app, _, cx| {
        app.store.features.retain(|f| f != FEATURE_RL);
        cx.notify();
    });
    h.assert_keys(&["rl-settings"]);
}

crate::struct_defaults! {
struct CountingRlBackend => fn init() {
    inner: Arc<crate::api::mock::MockBackend> = crate::app::test_helpers::mock(),
    runs_fetches: AtomicUsize,
    policies_fetches: AtomicUsize,
    base_models_fetches: AtomicUsize,
    metrics_fetches: AtomicUsize,
    last_amp: std::sync::Mutex<Option<bool>>,
    metrics_override: std::sync::Mutex<Option<RlRunMetrics>>,
    metrics_gate: std::sync::Mutex<Option<Arc<CallGate>>>,
    next_events: std::sync::Mutex<Option<RlSubscription>>,
}
}

impl CountingRlBackend {
    crate::impl_fns! {
        fn new() -> Arc<Self> => Arc::new(Self::init());
        fn reset_counts(&self) => for c in [&self.runs_fetches, &self.policies_fetches, &self.base_models_fetches, &self.metrics_fetches] { c.store(0, Ordering::SeqCst); };
        fn counts(&self) -> (usize, usize, usize, usize) => (self.runs_fetches.load(Ordering::SeqCst), self.policies_fetches.load(Ordering::SeqCst), self.base_models_fetches.load(Ordering::SeqCst), self.metrics_fetches.load(Ordering::SeqCst));
        fn set_metrics(&self, run_id: &str, iterations: Vec<RlRunIteration>) => *self.metrics_override.lock().unwrap() = Some(RlRunMetrics { run_id: run_id.into(), iterations, env_scores: Vec::new() });
    }
}

impl Backend for CountingRlBackend {
    delegate_backend_core!(@health @system @export @rl);

    fn rl_base_models(&self) -> ApiResult<Vec<RlBaseModel>> {
        self.base_models_fetches.fetch_add(1, Ordering::SeqCst);
        self.inner.rl_base_models()
    }
    fn rl_runs(&self) -> ApiResult<Vec<RlRun>> {
        self.runs_fetches.fetch_add(1, Ordering::SeqCst);
        self.inner.rl_runs()
    }
    fn create_rl_run(&self, cfg: &RlRunConfig) -> ApiResult<RlRun> {
        *self.last_amp.lock().unwrap() = Some(cfg.amp);
        self.inner.create_rl_run(cfg)
    }
    fn rl_run_metrics(&self, id: &str) -> ApiResult<RlRunMetrics> {
        self.metrics_fetches.fetch_add(1, Ordering::SeqCst);
        CallGate::pause_slot(&self.metrics_gate);
        if let Some(ov) = self.metrics_override.lock().unwrap().clone() {
            return Ok(ov);
        }
        self.inner.rl_run_metrics(id)
    }
    fn rl_run_events(&self, id: &str) -> ApiResult<RlSubscription> {
        if let Some(sub) = self.next_events.lock().unwrap().take() {
            return Ok(sub);
        }
        self.inner.rl_run_events(id)
    }
    fn rl_policies(&self) -> ApiResult<Vec<RlPolicy>> {
        self.policies_fetches.fetch_add(1, Ordering::SeqCst);
        self.inner.rl_policies()
    }
}

crate::impl_fns! {
    fn make_rl_iter(iteration: u32, total_iterations: u32, mean_return: f32) -> RlRunIteration => RlRunIteration {
        iteration, total_iterations, actor_loss: 0.2, critic_loss: 0.3, entropy: 0.8, mean_return, elapsed_s: f64::from(iteration),
    };
    fn iter_nums(app: &FoloApp) -> Vec<u32> => app.rl.active_metrics.as_ref().unwrap().iterations.iter().map(|i| i.iteration).collect();
}

fn open_counted_rl() -> (Arc<CountingRlBackend>, AppHarness, String) {
    let api = CountingRlBackend::new();
    let mut h = AppHarness::open_scaled(api.clone(), 1280., 800., 1.0);
    h.nav(Route::Rl);
    h.act_settle(FoloApp::rl_start_run);
    let run_id = h.read(|app| app.rl.active_run_id.clone().expect("active run"));
    (api, h, run_id)
}

#[test]
fn rl_sse_lifecycle_dedup_reconnect_and_amp_capability_gating() {
    let (api, mut h, run_id) = open_counted_rl();
    let (tx, rx) = channel();
    let (sub, _cancel) = EventStream::new(rx);
    for ev in [
        RlEvent::Iteration(make_rl_iter(1, 4, 5.0)),
        RlEvent::Iteration(make_rl_iter(2, 4, 8.0)),
        RlEvent::Iteration(make_rl_iter(1, 4, 5.5)),
        RlEvent::Status(StatusEvent::new(RunStatus::Completed, None)),
    ] {
        tx.send(ev).unwrap();
    }
    api.reset_counts();
    h.act(|app, cx| {
        app.rl.events = Some((run_id.clone(), sub));
        assert!(app.rl_pump(1, cx) && app.rl.events.is_none());
        let iters = &app.rl.active_metrics.as_ref().unwrap().iterations;
        assert!(iter_nums(app) == vec![1, 2] && (iters[0].mean_return - 5.5).abs() < 1e-5);
        let run = app.rl.runs.ready().unwrap().iter().find(|r| r.id == run_id).unwrap();
        assert_eq!((run.status, run.phase, run.iteration), (RlRunStatus::Done, RlRunPhase::Done, 2));
    });
    h.settle();
    assert_eq!(api.counts(), (1, 1, 1, 1));

    for (cap, expect_amp) in [
        (None, false),
        (Some(("cpu", true)), false),
        (Some(("", true)), false),
        (Some(("gpu:0", false)), false),
        (Some(("gpu:0", true)), true),
    ] {
        *api.last_amp.lock().unwrap() = None;
        h.act_settle(|app, cx| {
            app.store.capabilities = cap.map(|(dev, avail)| Capabilities {
                device: dev.into(),
                amp: AmpSupport { available: avail, reason: None },
                ..Default::default()
            });
            app.rl_start_run(cx);
        });
        assert_eq!(*api.last_amp.lock().unwrap(), Some(expect_amp), "cap={cap:?}");
    }

    let (api, mut h, run_id) = open_counted_rl();
    let (tx1, rx1) = channel();
    let (sub1, _cancel1) = EventStream::new(rx1);
    tx1.send(RlEvent::Iteration(make_rl_iter(1, 6, 4.0))).unwrap();
    h.act(|app, cx| {
        app.rl.events = Some((run_id.clone(), sub1));
        assert!(app.rl_pump(1, cx) && iter_nums(app) == vec![1]);
    });

    drop(tx1);
    api.set_metrics(&run_id, vec![make_rl_iter(1, 6, 4.0), make_rl_iter(2, 6, 7.5)]);
    api.reset_counts();
    h.act_settle(|app, cx| {
        app.rl_pump(2, cx);
        assert!(app.rl.events.is_none());
    });
    assert_eq!((api.counts().0, api.counts().3), (1, 1));
    h.check_eq(iter_nums, vec![1, 2]);

    api.reset_counts();
    let (tx2, rx2) = channel();
    let (sub2, _cancel2) = EventStream::new(rx2);
    *api.next_events.lock().unwrap() = Some(sub2);
    api.set_metrics(
        &run_id,
        vec![make_rl_iter(1, 6, 4.0), make_rl_iter(2, 6, 7.5), make_rl_iter(3, 6, 10.0)],
    );
    let (entered_rx, gate_tx) = CallGate::arm(&api.metrics_gate);
    h.upd_cx(|app, cx| {
        app.frozen = false;
        app.rl_pump(20, cx);
    });
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    while entered_rx.try_recv().is_err() {
        assert!(std::time::Instant::now() < deadline, "timed out waiting for reconnect metrics fetch");
        h.app.pump_progress(std::time::Duration::from_millis(5));
    }
    h.settle_held(1);
    assert_eq!((api.counts().0, api.counts().3), (1, 1));

    tx2.send(RlEvent::Iteration(make_rl_iter(4, 6, 13.5))).unwrap();
    h.upd_cx(|app, cx| {
        assert!(app.rl.events.is_some() && app.rl_pump(21, cx) && iter_nums(app) == vec![1, 2, 4])
    });
    h.release_tx(gate_tx);
    h.read(|app| {
        let iters = &app.rl.active_metrics.as_ref().unwrap().iterations;
        assert_eq!(iter_nums(app), vec![1, 2, 3, 4]);
        assert!((iters[2].mean_return - 10.0).abs() < 1e-5 && (iters[3].mean_return - 13.5).abs() < 1e-5);
    });
}
