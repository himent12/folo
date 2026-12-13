//! Unit & UI-driver tests for the Reinforcement Learning screen, state/actions, SSE live updates,
//! and "RL this model" handoffs from Model detail and World Models.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::channel;
use std::time::Duration;

use crate::api::*;
use crate::app::test_helpers::AppHarness;
use crate::app::{Route, Section};
use crate::rl::RlTab;
use crate::world::WorldTab;

#[test]
fn rl_route_parse_path_and_section() {
    assert_eq!(Route::parse("/rl"), Some(Route::Rl));
    assert_eq!(Route::parse("rl"), Some(Route::Rl));
    assert_eq!(Route::Rl.path(), "/rl");
    assert_eq!(Route::Rl.section(), Section::Rl);
}

#[test]
fn rl_studio_loads_generates_envs_and_runs_to_policy_completion() {
    let api = std::sync::Arc::new(crate::api::mock::MockBackend::new(4200, false));
    let mut h = AppHarness::open_with(api);
    h.nav(Route::Rl);
    h.settle();

    h.read(|app| {
        assert_eq!(app.route, Route::Rl);
        assert!(app.rl_on());
        let agents = app.rl.agents.ready().expect("rl agents loaded");
        assert_eq!(agents.len(), 3);
        assert!(agents.iter().any(|a| a.id == LabelAgentId::Claude));
        assert!(agents.iter().any(|a| a.id == LabelAgentId::Codex));
        assert!(agents.iter().any(|a| a.id == LabelAgentId::Antigravity));
        assert!(!app.rl.base_models.ready().unwrap().is_empty());
        assert!(!app.rl.envs.ready().unwrap().is_empty());
        // Default selection picks a single compatible env, never mixing incompatible action spaces.
        assert_eq!(app.rl.selected_env_ids.len(), 1);
        assert!(app.rl.selected_env_ids.contains("builtin_arena_chase"));
        assert!(!app.rl.previews.is_empty(), "expected env preview PNG bytes");
    });

    // Exercise state selection helpers & preset budgets
    h.drive(|app, _, _| {
        app.rl.apply_preset(RlPreset::Fast);
        assert_eq!((app.rl.iterations, app.rl.episodes_per_env, app.rl.dyna_rounds), (8, 2, 1));
        app.rl.apply_preset(RlPreset::Sota);
        assert_eq!((app.rl.iterations, app.rl.episodes_per_env, app.rl.dyna_rounds), (50, 8, 4));
        app.rl.apply_preset(RlPreset::Fast);
        app.rl.clear_env_selection();
        assert!(app.rl.selected_env_ids.is_empty());
        app.rl.select_all_envs();
        // Scoped to the selected base model's 5-way action space (excludes 3-way breakout).
        assert_eq!(app.rl.selected_env_ids.len(), 3);
        assert!(!app.rl.selected_env_ids.contains("builtin_breakout_rally"));
        let first = app.rl.envs.ready().unwrap()[0].id.clone();
        app.rl.toggle_env(&first);
        assert_eq!(app.rl.selected_env_ids.len(), 2);
    });

    // Generate 2 new environments via Antigravity
    let before_envs = h.read(|app| app.rl.envs.ready().unwrap().len());
    h.drive_settle(|app, _, cx| {
        app.rl.agent_id = LabelAgentId::Antigravity;
        app.rl.count = 2;
        app.rl.goal = "stress-test moving obstacle evasion".into();
        app.rl.difficulty_spread = "adversarial".into();
        app.rl_generate_envs(cx);
    });
    h.read(|app| {
        assert!(!app.rl.generating);
        assert!(app.rl.gen_error.is_none());
        assert_eq!(app.rl.envs.ready().unwrap().len(), before_envs + 2);
        assert!(app.rl.last_rationale.is_some());
        assert!(app.rl.last_usage.is_some());
    });

    // Launch a fast RL run and pump SSE events until completion
    let before_policies = h.read(|app| app.rl.policies.ready().unwrap().len());
    h.drive_settle(|app, _, cx| {
        app.frozen = false;
        app.rl.iterations = 3;
        app.rl_start_run(cx);
    });
    let run_id = h.read(|app| app.rl.active_run_id.clone().expect("active run created"));
    for tick in 1..=80 {
        std::thread::sleep(Duration::from_millis(15));
        h.drive_settle(|app, _, cx| {
            app.rl_pump(tick, cx);
        });
        let done = h.read(|app| {
            app.rl
                .runs
                .ready()
                .and_then(|l| l.iter().find(|r| r.id == run_id))
                .is_some_and(|r| r.status == RlRunStatus::Done)
        });
        if done {
            break;
        }
    }
    h.read(|app| {
        let run = app.rl.runs.ready().unwrap().iter().find(|r| r.id == run_id).unwrap();
        assert_eq!(run.status, RlRunStatus::Done);
        assert!(run.policy_id.is_some());
        assert!(app.rl.policies.ready().unwrap().len() > before_policies);
    });

    // Render Runs and Policies sub-tabs cleanly
    for tab in [RlTab::Runs, RlTab::Policies, RlTab::Studio] {
        h.drive_frame(|app, _, cx| app.rl_set_tab(tab, cx));
        h.check_eq(|app| app.rl.tab, tab);
    }
}

#[test]
fn rl_handoff_from_model_detail_and_world_models_selects_base_model() {
    let mut h = AppHarness::open();
    h.settle();

    // Handoff from Model detail -> detect:<id>
    let model_id = h.read(|app| app.store.models.ready().unwrap()[0].id.clone());
    h.nav(Route::Model(model_id.clone()));
    h.settle();
    h.activate_settle("model-rl");
    h.read(|app| {
        assert_eq!(app.route, Route::Rl);
        assert_eq!(app.rl.selected_base_id.as_deref(), Some(format!("detect:{model_id}").as_str()));
    });

    // Handoff from World Models -> world:<id>
    h.nav(Route::World);
    h.settle();
    h.drive_settle(|app, _, cx| app.world_set_tab(WorldTab::Models, cx));
    h.frame();
    h.activate_settle("world-model-rl-wm_arena");
    h.read(|app| {
        assert_eq!(app.route, Route::Rl);
        assert_eq!(app.rl.selected_base_id.as_deref(), Some("world:wm_arena"));
    });
}

#[test]
fn rl_screen_handles_unsupported_server_gracefully() {
    let mut h = AppHarness::open();
    h.settle();
    h.drive_frame(|app, w, cx| {
        app.store.features.retain(|f| f != FEATURE_RL);
        app.navigate(Route::Rl, w, cx);
    });
    h.assert_keys(&["rl-settings"]);
}

#[test]
fn rl_default_and_select_all_respect_action_space_compatibility() {
    let mut h = AppHarness::open();
    h.nav(Route::Rl);
    h.settle();

    h.drive(|app, _, _| {
        // Explicit 3-way base model selects only the matching 3-way env.
        app.rl.selected_base_id = Some("world:wm_breakout".into());
        app.rl.select_default_env();
        assert_eq!(app.rl.selected_env_ids.len(), 1);
        assert!(app.rl.selected_env_ids.contains("builtin_breakout_rally"));
        app.rl.select_all_envs();
        assert_eq!(app.rl.selected_env_ids.len(), 1);
        assert!(app.rl.selected_env_ids.contains("builtin_breakout_rally"));

        // Detector base model (action_space: None): default picks single first env;
        // select_all_envs scopes to the first currently selected env's action space.
        app.rl.selected_base_id = Some("detect:m_44c0".into());
        app.rl.select_default_env();
        assert_eq!(app.rl.selected_env_ids.len(), 1);
        assert!(app.rl.selected_env_ids.contains("builtin_arena_chase"));

        app.rl.clear_env_selection();
        app.rl.toggle_env("builtin_breakout_rally");
        app.rl.select_all_envs();
        assert_eq!(app.rl.selected_env_ids.len(), 1);
        assert!(app.rl.selected_env_ids.contains("builtin_breakout_rally"));

        // With no env selected and detector base model, select_all_envs scopes to first available env's space.
        app.rl.clear_env_selection();
        app.rl.select_all_envs();
        assert_eq!(app.rl.selected_env_ids.len(), 3);
        assert!(!app.rl.selected_env_ids.contains("builtin_breakout_rally"));

        // Explicit continuous base model with NO matching env leaves selection empty (never picks incompatible env).
        app.rl.selected_base_id = Some("world:wm_drive".into());
        app.rl.select_default_env();
        assert!(app.rl.selected_env_ids.is_empty());
        app.rl.select_all_envs();
        assert!(app.rl.selected_env_ids.is_empty());

        // Same-arity discrete space with different/reordered action names (["stay", "up", "down"] vs
        // builtin_breakout_rally's ["stay", "left", "right"]) must be treated as incompatible.
        let mut reordered_base = app.rl.base_models.ready().unwrap()[0].clone();
        reordered_base.id = "world:wm_vertical3".into();
        reordered_base.action_space =
            Some(WorldActionSpace::Discrete { names: vec!["stay".into(), "up".into(), "down".into()] });
        app.rl.base_models.ready_mut().unwrap().push(reordered_base);
        app.rl.selected_base_id = Some("world:wm_vertical3".into());
        app.rl.select_default_env();
        assert!(
            app.rl.selected_env_ids.is_empty(),
            "reordered/mismatched 3-way discrete base must not select incompatible breakout env"
        );
        app.rl.select_all_envs();
        assert!(
            app.rl.selected_env_ids.is_empty(),
            "select_all_envs must stay empty when no env matches base discrete action names"
        );
    });
}

struct CountingRlBackend {
    inner: Arc<crate::api::mock::MockBackend>,
    runs_fetches: AtomicUsize,
    policies_fetches: AtomicUsize,
    base_models_fetches: AtomicUsize,
    metrics_fetches: AtomicUsize,
    last_amp: std::sync::Mutex<Option<bool>>,
    metrics_override: std::sync::Mutex<Option<RlRunMetrics>>,
    metrics_entered: std::sync::Mutex<Option<std::sync::mpsc::Sender<()>>>,
    metrics_gate: std::sync::Mutex<Option<std::sync::mpsc::Receiver<()>>>,
    next_events: std::sync::Mutex<Option<RlSubscription>>,
}

impl CountingRlBackend {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            inner: Arc::new(crate::api::mock::MockBackend::new(4200, true)),
            runs_fetches: AtomicUsize::new(0),
            policies_fetches: AtomicUsize::new(0),
            base_models_fetches: AtomicUsize::new(0),
            metrics_fetches: AtomicUsize::new(0),
            last_amp: std::sync::Mutex::new(None),
            metrics_override: std::sync::Mutex::new(None),
            metrics_entered: std::sync::Mutex::new(None),
            metrics_gate: std::sync::Mutex::new(None),
            next_events: std::sync::Mutex::new(None),
        })
    }

    fn reset_counts(&self) {
        self.runs_fetches.store(0, Ordering::SeqCst);
        self.policies_fetches.store(0, Ordering::SeqCst);
        self.base_models_fetches.store(0, Ordering::SeqCst);
        self.metrics_fetches.store(0, Ordering::SeqCst);
    }
}

impl Backend for CountingRlBackend {
    fn describe(&self) -> String {
        self.inner.describe()
    }
    fn now(&self) -> i64 {
        self.inner.now()
    }
    fn health(&self) -> ApiResult<Health> {
        self.inner.health()
    }
    fn system(&self) -> ApiResult<SystemResponse> {
        self.inner.system()
    }
    fn datasets(&self) -> ApiResult<Vec<Dataset>> {
        self.inner.datasets()
    }
    fn dataset(&self, id: &str) -> ApiResult<Dataset> {
        self.inner.dataset(id)
    }
    fn images(&self, id: &str, q: &ImageQuery) -> ApiResult<ImagePage> {
        self.inner.images(id, q)
    }
    fn image(&self, d: &str, i: &str, t: Option<u32>) -> ApiResult<ImageData> {
        self.inner.image(d, i, t)
    }
    fn models(&self) -> ApiResult<Vec<Model>> {
        self.inner.models()
    }
    fn model_eval(&self, id: &str) -> ApiResult<ModelEval> {
        self.inner.model_eval(id)
    }
    fn export_model(&self, id: &str, format: &str) -> ApiResult<ExportResult> {
        self.inner.export_model(id, format)
    }
    fn runs(&self) -> ApiResult<Vec<Run>> {
        self.inner.runs()
    }
    fn run(&self, id: &str) -> ApiResult<Run> {
        self.inner.run(id)
    }
    fn create_run(&self, cfg: TrainConfig) -> ApiResult<Run> {
        self.inner.create_run(cfg)
    }
    fn stop_run(&self, id: &str) -> ApiResult<Run> {
        self.inner.stop_run(id)
    }
    fn delete_run(&self, id: &str) -> ApiResult<()> {
        self.inner.delete_run(id)
    }
    fn delete_dataset(&self, id: &str, files: bool) -> ApiResult<()> {
        self.inner.delete_dataset(id, files)
    }
    fn metrics(&self, id: &str) -> ApiResult<RunMetrics> {
        self.inner.metrics(id)
    }
    fn samples(&self, id: &str, epoch: Option<u32>) -> ApiResult<RunSamples> {
        self.inner.samples(id, epoch)
    }
    fn logs(&self, id: &str) -> ApiResult<RunLogs> {
        self.inner.logs(id)
    }
    fn events(&self, id: &str) -> ApiResult<Subscription> {
        self.inner.events(id)
    }
    fn predict(&self, req: &PredictRequest) -> ApiResult<PredictResponse> {
        self.inner.predict(req)
    }
    fn rl_agents(&self) -> ApiResult<Vec<LabelAgent>> {
        self.inner.rl_agents()
    }
    fn rl_base_models(&self) -> ApiResult<Vec<RlBaseModel>> {
        self.base_models_fetches.fetch_add(1, Ordering::SeqCst);
        self.inner.rl_base_models()
    }
    fn rl_envs(&self) -> ApiResult<Vec<RlEnv>> {
        self.inner.rl_envs()
    }
    fn rl_env_preview(&self, id: &str, seed: u64) -> ApiResult<Vec<u8>> {
        self.inner.rl_env_preview(id, seed)
    }
    fn rl_runs(&self) -> ApiResult<Vec<RlRun>> {
        self.runs_fetches.fetch_add(1, Ordering::SeqCst);
        self.inner.rl_runs()
    }
    fn create_rl_run(&self, cfg: &RlRunConfig) -> ApiResult<RlRun> {
        *self.last_amp.lock().unwrap() = Some(cfg.amp);
        self.inner.create_rl_run(cfg)
    }
    fn rl_run(&self, id: &str) -> ApiResult<RlRun> {
        self.inner.rl_run(id)
    }
    fn stop_rl_run(&self, id: &str) -> ApiResult<RlRun> {
        self.inner.stop_rl_run(id)
    }
    fn delete_rl_run(&self, id: &str) -> ApiResult<()> {
        self.inner.delete_rl_run(id)
    }
    fn rl_run_metrics(&self, id: &str) -> ApiResult<RlRunMetrics> {
        self.metrics_fetches.fetch_add(1, Ordering::SeqCst);
        if let Some(tx) = self.metrics_entered.lock().unwrap().take() {
            let _ = tx.send(());
        }
        let gate = self.metrics_gate.lock().unwrap().take();
        if let Some(rx) = gate {
            let _ = rx.recv();
        }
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

#[test]
fn rl_terminal_status_event_closes_stream_deduplicates_iterations_and_refreshes() {
    let api = CountingRlBackend::new();
    let mut h = AppHarness::open_scaled(api.clone(), 1280., 800., 1.0);
    h.nav(Route::Rl);
    h.settle();

    // Create a frozen (running) RL run and attach a synthetic SSE channel.
    h.drive_settle(|app, _, cx| {
        app.rl_start_run(cx);
    });
    let run_id = h.read(|app| app.rl.active_run_id.clone().expect("active run"));

    let (tx, rx) = channel();
    let (sub, _cancel) = EventStream::new(rx);
    let make_iter = |it: u32, ret: f32| RlRunIteration {
        iteration: it,
        total_iterations: 4,
        actor_loss: 0.2,
        critic_loss: 0.3,
        entropy: 0.8,
        mean_return: ret,
        elapsed_s: f64::from(it),
    };
    tx.send(RlEvent::Iteration(make_iter(1, 5.0))).unwrap();
    tx.send(RlEvent::Iteration(make_iter(2, 8.0))).unwrap();
    // Reconnect/resync replay of iteration 1 (duplicate, out of order) must not duplicate or regress.
    tx.send(RlEvent::Iteration(make_iter(1, 5.5))).unwrap();
    // Terminal Status event must transition run, close subscription, and trigger completion refreshes.
    tx.send(RlEvent::Status(StatusEvent::new(RunStatus::Completed, None))).unwrap();

    api.reset_counts();
    h.drive(|app, _, cx| {
        app.rl.events = Some((run_id.clone(), sub));
        assert!(app.rl_pump(1, cx));
        // Before the async refresh overwrites active_metrics, verify deduplication and stream closure.
        assert!(app.rl.events.is_none(), "terminal Status must close subscription");
        let iters = &app.rl.active_metrics.as_ref().unwrap().iterations;
        assert_eq!(iters.len(), 2, "duplicate iteration on resync must be deduplicated");
        assert_eq!((iters[0].iteration, iters[1].iteration), (1, 2));
        assert!((iters[0].mean_return - 5.5).abs() < 1e-5);
        let run = app.rl.runs.ready().unwrap().iter().find(|r| r.id == run_id).unwrap();
        assert_eq!(run.status, RlRunStatus::Done);
        assert_eq!(run.phase, RlRunPhase::Done);
        assert_eq!(run.iteration, 2, "replay of earlier iteration must not regress run.iteration");
    });
    h.settle();

    assert_eq!(api.runs_fetches.load(Ordering::SeqCst), 1, "expected rl_runs refresh");
    assert_eq!(api.policies_fetches.load(Ordering::SeqCst), 1, "expected rl_policies refresh");
    assert_eq!(api.base_models_fetches.load(Ordering::SeqCst), 1, "expected rl_base_models refresh");
    assert_eq!(api.metrics_fetches.load(Ordering::SeqCst), 1, "expected rl_run_metrics refresh");
}

#[test]
fn rl_start_run_amp_requires_non_cpu_auto_device() {
    let api = CountingRlBackend::new();
    let mut h = AppHarness::open_scaled(api.clone(), 1280., 800., 1.0);
    h.nav(Route::Rl);
    h.settle();

    let cases = [
        (None, false),
        (Some(("cpu", true)), false),
        (Some(("", true)), false),
        (Some(("gpu:0", false)), false),
        (Some(("gpu:0", true)), true),
    ];
    for (cap, expect_amp) in cases {
        *api.last_amp.lock().unwrap() = None;
        h.drive_settle(|app, _, cx| {
            app.store.capabilities = cap.map(|(dev, avail)| Capabilities {
                device: dev.into(),
                amp: AmpSupport { available: avail, reason: None },
                ..Default::default()
            });
            app.rl_start_run(cx);
        });
        assert_eq!(
            *api.last_amp.lock().unwrap(),
            Some(expect_amp),
            "unexpected amp flag for capabilities={cap:?}"
        );
    }
}

#[test]
fn rl_sse_disconnect_and_reconnect_reconcile_missed_iterations_without_losing_live_events() {
    let api = CountingRlBackend::new();
    let mut h = AppHarness::open_scaled(api.clone(), 1280., 800., 1.0);
    h.nav(Route::Rl);
    h.settle();

    h.drive_settle(|app, _, cx| {
        app.rl_start_run(cx);
    });
    let run_id = h.read(|app| app.rl.active_run_id.clone().expect("active run"));
    let make_iter = |it: u32, ret: f32| RlRunIteration {
        iteration: it,
        total_iterations: 6,
        actor_loss: 0.25,
        critic_loss: 0.35,
        entropy: 0.85,
        mean_return: ret,
        elapsed_s: f64::from(it),
    };

    // Initial live stream delivers iteration 1, then disconnects mid-run without a terminal event.
    let (tx1, rx1) = channel();
    let (sub1, _cancel1) = EventStream::new(rx1);
    tx1.send(RlEvent::Iteration(make_iter(1, 4.0))).unwrap();
    h.drive(|app, _, cx| {
        app.rl.events = Some((run_id.clone(), sub1));
        assert!(app.rl_pump(1, cx));
        assert_eq!(app.rl.active_metrics.as_ref().unwrap().iterations.len(), 1);
    });

    // Mid-run disconnect reconciles missed iteration 2 immediately.
    drop(tx1);
    *api.metrics_override.lock().unwrap() = Some(RlRunMetrics {
        run_id: run_id.clone(),
        iterations: vec![make_iter(1, 4.0), make_iter(2, 7.5)],
        env_scores: Vec::new(),
    });
    api.reset_counts();
    h.drive(|app, _, cx| {
        app.rl_pump(2, cx);
        assert!(app.rl.events.is_none(), "disconnected SSE stream must be cleared");
    });
    h.settle();
    assert_eq!(api.runs_fetches.load(Ordering::SeqCst), 1, "disconnect must refresh rl_runs");
    assert_eq!(api.metrics_fetches.load(Ordering::SeqCst), 1, "disconnect must fetch rl_run_metrics");
    h.read(|app| {
        let nums: Vec<u32> =
            app.rl.active_metrics.as_ref().unwrap().iterations.iter().map(|i| i.iteration).collect();
        assert_eq!(nums, vec![1, 2]);
    });

    // Reconnect fetches missed iteration 3 while a newer live SSE event (iteration 4) arrives in flight.
    api.reset_counts();
    let (tx2, rx2) = channel();
    let (sub2, _cancel2) = EventStream::new(rx2);
    *api.next_events.lock().unwrap() = Some(sub2);
    *api.metrics_override.lock().unwrap() = Some(RlRunMetrics {
        run_id: run_id.clone(),
        iterations: vec![make_iter(1, 4.0), make_iter(2, 7.5), make_iter(3, 10.0)],
        env_scores: Vec::new(),
    });
    let (entered_tx, entered_rx) = channel();
    *api.metrics_entered.lock().unwrap() = Some(entered_tx);
    let (gate_tx, gate_rx) = channel();
    *api.metrics_gate.lock().unwrap() = Some(gate_rx);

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
    assert_eq!(api.metrics_fetches.load(Ordering::SeqCst), 1, "reconnect must fetch rl_run_metrics");
    assert_eq!(api.runs_fetches.load(Ordering::SeqCst), 1, "reconnect must refresh rl_runs");

    // While the reconnect metrics fetch is still in flight, deliver newer live iteration 4.
    tx2.send(RlEvent::Iteration(make_iter(4, 13.5))).unwrap();
    h.upd_cx(|app, cx| {
        assert!(app.rl.events.is_some(), "reconnected SSE stream must be attached");
        assert!(app.rl_pump(21, cx));
        let nums: Vec<u32> =
            app.rl.active_metrics.as_ref().unwrap().iterations.iter().map(|i| i.iteration).collect();
        assert_eq!(nums, vec![1, 2, 4]);
    });

    // Release the in-flight reconnect metrics fetch ([1, 2, 3]); merge must add 3 without dropping 4.
    drop(gate_tx);
    h.settle();
    h.read(|app| {
        let iters = &app.rl.active_metrics.as_ref().unwrap().iterations;
        let nums: Vec<u32> = iters.iter().map(|i| i.iteration).collect();
        assert_eq!(nums, vec![1, 2, 3, 4], "missed iteration 3 merged while live iteration 4 preserved");
        assert!((iters[2].mean_return - 10.0).abs() < 1e-5);
        assert!((iters[3].mean_return - 13.5).abs() < 1e-5);
    });
}
