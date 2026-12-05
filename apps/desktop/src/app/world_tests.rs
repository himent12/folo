//! Behavior tests for the World Models screen, interactive World Playground, synthetic datasets,
//! world training runs, model evaluation/export, and counterfactual branching rollouts.

use std::sync::{
    Arc, Mutex,
    atomic::{AtomicBool, AtomicUsize, Ordering},
    mpsc,
};

use crate::api::mock::MockBackend;
use crate::api::{
    ApiError, ApiResult, Backend, CreateWorldSession, ExportResult, FEATURE_WORLD_MODELS, Health, ImageData,
    RunStatus, Split, SyntheticWorldDataset, SystemResponse, WorldAction, WorldDataset, WorldDatasetList,
    WorldEnvList, WorldEpisodePage, WorldEvalReport, WorldEvalRequest, WorldExportFormat, WorldExportResult,
    WorldExportSpec, WorldModel, WorldModelList, WorldOdeSolver, WorldResetRequest, WorldRolloutRequest,
    WorldRolloutResponse, WorldRun, WorldRunList, WorldRunMetrics, WorldSession, WorldSessionInit,
    WorldStepFormat, WorldStepRequest, WorldStepResponse, WorldTrainConfig,
};
use crate::app::test_helpers::{AppHarness, assert_sprites_unclipped, delegate_backend_core, sprites_in};
use crate::app::{Route, ServerMode};
use crate::store::Load;
use crate::theme::Mode;
use crate::world::{WorldTab, frame_key_from_url};

/// Deterministic test gate: blocks one backend call until `release` is triggered.
struct CallGate {
    entered: Mutex<Option<mpsc::Sender<()>>>,
    wait: Mutex<mpsc::Receiver<()>>,
}

impl CallGate {
    fn pair() -> (Arc<Self>, mpsc::Receiver<()>, mpsc::Sender<()>) {
        let (enter_tx, enter_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel();
        (
            Arc::new(Self { entered: Mutex::new(Some(enter_tx)), wait: Mutex::new(release_rx) }),
            enter_rx,
            release_tx,
        )
    }

    fn pause(&self) {
        if let Some(tx) = self.entered.lock().unwrap().take() {
            let _ = tx.send(());
        }
        let _ = self.wait.lock().unwrap().recv();
    }
}

/// Configurable `Backend` wrapper over `MockBackend` for deterministic concurrency, cleanup,
/// capability-gating, and polling tests.
struct WorldSpyBackend {
    inner: Arc<MockBackend>,
    amp_available: AtomicBool,
    created_runs: Mutex<Vec<WorldTrainConfig>>,
    created_sessions: Mutex<Vec<String>>,
    deleted_sessions: Mutex<Vec<String>>,
    fail_next_create: AtomicBool,
    fail_next_frame: AtomicBool,
    create_gate: Mutex<Option<Arc<CallGate>>>,
    rollout_gate: Mutex<Option<Arc<CallGate>>>,
    runs_override: Mutex<Option<WorldRunList>>,
    models_override: Mutex<Option<WorldModelList>>,
    metrics_override: Mutex<Option<WorldRunMetrics>>,
    runs_poll_count: AtomicUsize,
    models_poll_count: AtomicUsize,
    metrics_poll_count: AtomicUsize,
}

impl WorldSpyBackend {
    fn new(amp_available: bool) -> Arc<Self> {
        Arc::new(Self {
            inner: Arc::new(MockBackend::new(4200, true)),
            amp_available: AtomicBool::new(amp_available),
            created_runs: Mutex::new(Vec::new()),
            created_sessions: Mutex::new(Vec::new()),
            deleted_sessions: Mutex::new(Vec::new()),
            fail_next_create: AtomicBool::new(false),
            fail_next_frame: AtomicBool::new(false),
            create_gate: Mutex::new(None),
            rollout_gate: Mutex::new(None),
            runs_override: Mutex::new(None),
            models_override: Mutex::new(None),
            metrics_override: Mutex::new(None),
            runs_poll_count: AtomicUsize::new(0),
            models_poll_count: AtomicUsize::new(0),
            metrics_poll_count: AtomicUsize::new(0),
        })
    }
}

impl Backend for WorldSpyBackend {
    delegate_backend_core!();

    fn health(&self) -> ApiResult<Health> {
        self.inner.health()
    }

    fn system(&self) -> ApiResult<SystemResponse> {
        let mut resp = self.inner.system()?;
        if let Some(caps) = resp.capabilities.as_mut() {
            caps.amp.available = self.amp_available.load(Ordering::SeqCst);
        }
        Ok(resp)
    }

    fn export_model(&self, id: &str, format: &str) -> ApiResult<ExportResult> {
        self.inner.export_model(id, format)
    }

    fn world_envs(&self) -> ApiResult<WorldEnvList> {
        self.inner.world_envs()
    }

    fn world_datasets(&self) -> ApiResult<WorldDatasetList> {
        self.inner.world_datasets()
    }

    fn world_create_synthetic_dataset(&self, req: &SyntheticWorldDataset) -> ApiResult<WorldDataset> {
        self.inner.world_create_synthetic_dataset(req)
    }

    fn world_delete_dataset(&self, id: &str) -> ApiResult<()> {
        self.inner.world_delete_dataset(id)
    }

    fn world_episodes(
        &self,
        id: &str,
        split: Option<Split>,
        offset: u64,
        limit: u64,
    ) -> ApiResult<WorldEpisodePage> {
        self.inner.world_episodes(id, split, offset, limit)
    }

    fn world_runs(&self) -> ApiResult<WorldRunList> {
        self.runs_poll_count.fetch_add(1, Ordering::SeqCst);
        if let Some(ov) = self.runs_override.lock().unwrap().clone() {
            return Ok(ov);
        }
        self.inner.world_runs()
    }

    fn world_create_run(&self, req: &WorldTrainConfig) -> ApiResult<WorldRun> {
        self.created_runs.lock().unwrap().push(req.clone());
        self.inner.world_create_run(req)
    }

    fn world_stop_run(&self, id: &str) -> ApiResult<WorldRun> {
        self.inner.world_stop_run(id)
    }

    fn world_delete_run(&self, id: &str) -> ApiResult<()> {
        self.inner.world_delete_run(id)
    }

    fn world_run_metrics(&self, id: &str) -> ApiResult<WorldRunMetrics> {
        self.metrics_poll_count.fetch_add(1, Ordering::SeqCst);
        if let Some(ov) = self.metrics_override.lock().unwrap().clone() {
            return Ok(ov);
        }
        self.inner.world_run_metrics(id)
    }

    fn world_models(&self) -> ApiResult<WorldModelList> {
        self.models_poll_count.fetch_add(1, Ordering::SeqCst);
        if let Some(ov) = self.models_override.lock().unwrap().clone() {
            return Ok(ov);
        }
        self.inner.world_models()
    }

    fn world_eval_model(&self, id: &str, req: &WorldEvalRequest) -> ApiResult<WorldEvalReport> {
        self.inner.world_eval_model(id, req)
    }

    fn world_export_model(&self, id: &str, req: &WorldExportSpec) -> ApiResult<WorldExportResult> {
        self.inner.world_export_model(id, req)
    }

    fn world_create_session(&self, req: &CreateWorldSession) -> ApiResult<WorldSession> {
        let gate = self.create_gate.lock().unwrap().take();
        if let Some(gate) = gate {
            gate.pause();
        }
        if self.fail_next_create.swap(false, Ordering::SeqCst) {
            return Err(ApiError::new("session_limit", "Server session pool full"));
        }
        let sess = self.inner.world_create_session(req)?;
        self.created_sessions.lock().unwrap().push(sess.id.clone());
        Ok(sess)
    }

    fn world_step_session(&self, id: &str, req: &WorldStepRequest) -> ApiResult<WorldStepResponse> {
        self.inner.world_step_session(id, req)
    }

    fn world_reset_session(&self, id: &str, req: &WorldResetRequest) -> ApiResult<WorldSession> {
        self.inner.world_reset_session(id, req)
    }

    fn world_rollout_session(&self, id: &str, req: &WorldRolloutRequest) -> ApiResult<WorldRolloutResponse> {
        let gate = self.rollout_gate.lock().unwrap().take();
        if let Some(gate) = gate {
            gate.pause();
        }
        self.inner.world_rollout_session(id, req)
    }

    fn world_session_frame(&self, id: &str, key: &str) -> ApiResult<ImageData> {
        if self.fail_next_frame.swap(false, Ordering::SeqCst) {
            return Err(ApiError::new("image_not_found", "Frame evicted"));
        }
        self.inner.world_session_frame(id, key)
    }

    fn world_delete_session(&self, id: &str) -> ApiResult<()> {
        self.deleted_sessions.lock().unwrap().push(id.to_string());
        self.inner.world_delete_session(id)
    }
}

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
fn world_datasets_runs_and_models_end_to_end() {
    let mut h = AppHarness::open_keys(1280., 800., Mode::Dark);
    h.nav(Route::World);

    // 1. Datasets tab: switch tab, open synthetic form, generate dataset, verify episodes & delete.
    h.drive_settle(|t, _, cx| t.world_set_tab(WorldTab::Datasets, cx));
    let before_ds = h.read(|t| t.world.datasets.ready().unwrap().datasets.len());
    h.activate_settle("world-ds-synth-open");
    h.drive(|t, _, cx| {
        let input = t.world.synth_form.as_ref().unwrap().name.clone();
        t.set_text(&input, "test-arena-mini", cx);
    });
    h.activate_settle("world-synth-submit");
    let new_ds_id = h.read(|t| {
        let list = &t.world.datasets.ready().unwrap().datasets;
        assert_eq!(list.len(), before_ds + 1);
        list.iter().find(|d| d.name == "test-arena-mini").expect("generated dataset").id.clone()
    });
    assert!(h.read(|t| {
        t.world.episodes.get(&new_ds_id).and_then(|l| l.ready()).is_some_and(|p| !p.episodes.is_empty())
    }));
    h.drive_settle(|t, _, cx| t.world_delete_dataset(new_ds_id.clone(), cx));
    assert_eq!(h.read(|t| t.world.datasets.ready().unwrap().datasets.len()), before_ds);

    // 2. Runs tab: switch tab, create new run, stop it, delete it, verify metrics load.
    h.drive_settle(|t, _, cx| t.world_set_tab(WorldTab::Runs, cx));
    let before_runs = h.read(|t| t.world.runs.ready().unwrap().runs.len());
    h.activate_settle("world-run-new-open");
    h.drive(|t, _, cx| {
        let input = t.world.new_run_form.as_ref().unwrap().name.clone();
        t.set_text(&input, "arena-exp-1", cx);
    });
    h.activate_settle("world-run-submit");
    let new_run_id = h.read(|t| {
        let runs = &t.world.runs.ready().unwrap().runs;
        assert_eq!(runs.len(), before_runs + 1);
        let r = runs.iter().find(|r| r.name == "arena-exp-1").expect("created run");
        assert_eq!(r.status, RunStatus::Running);
        r.id.clone()
    });
    assert!(h.read(|t| t.world.run_metrics.get(&new_run_id).and_then(|l| l.ready()).is_some()));

    h.drive_settle(|t, _, cx| t.world_stop_run(new_run_id.clone(), cx));
    assert_eq!(
        h.read(|t| t.world.runs.ready().unwrap().runs.iter().find(|r| r.id == new_run_id).unwrap().status),
        RunStatus::Stopped
    );
    h.drive_settle(|t, _, cx| t.world_delete_run(new_run_id.clone(), cx));
    assert_eq!(h.read(|t| t.world.runs.ready().unwrap().runs.len()), before_runs);

    // 3. Models tab: evaluate on-demand, export f16/f32, and open continuous model in Playground.
    h.drive_settle(|t, _, cx| t.world_set_tab(WorldTab::Models, cx));
    h.activate_settle("world-model-eval-wm_arena");
    assert!(h.read(|t| {
        t.world
            .eval_reports
            .get("wm_arena")
            .and_then(|l| l.ready())
            .is_some_and(|r| r.psnr_1step.is_some() && !r.rollout.is_empty() && r.fps > 0.0)
    }));
    h.drive_settle(|t, _, cx| t.world_export_model("wm_arena".into(), WorldExportFormat::FoloF16, cx));
    assert!(h.read(|t| t.toasts.iter().any(|x| x.title.contains("Exported folo-f16"))));
    h.drive_settle(|t, _, cx| t.world_export_model("wm_arena".into(), WorldExportFormat::FoloF32, cx));
    assert!(h.read(|t| t.toasts.iter().any(|x| x.title.contains("Exported folo-f32"))));

    // Open continuous `wm_drive` model in Playground and verify continuous stepping works.
    h.activate_settle("world-model-play-wm_drive");
    assert_eq!(h.read(|t| t.world.tab), WorldTab::Playground);
    assert_eq!(h.read(|t| t.world.session.as_ref().unwrap().model_id.clone()), "wm_drive");
    h.drive_settle(|t, _, cx| t.world_step(WorldAction::Continuous(vec![0.25, 0.5]), cx));
    assert_eq!(h.read(|t| t.world.session.as_ref().unwrap().step), 1);
}

#[test]
fn mock_world_backend_detail_and_frame_contract() {
    use crate::api::mock::MockBackend;
    use crate::api::{Backend, CreateWorldSession, ImageData, WorldSessionInit, WorldStepFormat};

    let api = MockBackend::new(0, true);
    let ds = api.world_dataset("wds_arena").expect("seeded arena dataset");
    assert_eq!(ds.name, "arena-64");

    let eps = api.world_episodes("wds_arena", None, 0, 10).expect("seeded episodes");
    let first_ep_id = eps.episodes.first().expect("at least one episode").id.clone();

    let ep = api.world_episode("wds_arena", &first_ep_id).expect("seeded episode detail");
    assert_eq!(ep.id, first_ep_id);
    assert!(ep.frames > 0);

    let frame = api.world_episode_frame("wds_arena", &first_ep_id, 0).expect("episode frame PNG");
    match frame {
        ImageData::Encoded(bytes) => {
            assert!(bytes.starts_with(b"\x89PNG\r\n\x1a\n"), "episode frame must be valid PNG");
        }
        ImageData::Rgba { .. } => panic!("expected encoded PNG bytes from mock world episode frame"),
    }

    let run = api.world_run("wrun_a101").expect("seeded world run");
    assert_eq!(run.id, "wrun_a101");

    let model = api.world_model("wm_breakout").expect("seeded breakout model");
    assert_eq!(model.id, "wm_breakout");

    let sess = api
        .world_create_session(&CreateWorldSession {
            model_id: "wm_arena".into(),
            run_id: None,
            checkpoint: None,
            init: WorldSessionInit::EnvSeed { env: "arena".into(), seed: 7 },
            denoise_steps: Some(4),
            solver: None,
            seed: 7,
            format: WorldStepFormat::Url,
        })
        .expect("create session");
    api.world_delete_session(&sess.id).expect("delete session");
    assert!(api.world_session_frame(&sess.id, "0").is_err());
}

#[test]
fn world_new_run_amp_defaults_false_and_respects_capabilities() {
    // 1. CPU-only / non-AMP server: toggle is disabled and submit forces amp = false.
    let cpu_api = WorldSpyBackend::new(false);
    let mut h = AppHarness::open_api_keys(cpu_api.clone(), 1280., 800., Mode::Dark);
    h.nav(Route::World);
    h.drive_settle(|t, _, cx| t.world_set_tab(WorldTab::Runs, cx));
    h.activate_settle("world-run-new-open");
    assert!(!h.read(|t| t.world.new_run_form.as_ref().unwrap().amp));
    assert!(!h.is_mounted("world-run-amp"), "AMP toggle must be disabled when amp.available is false");

    // Even if form.amp is flipped programmatically, submit must clamp amp = false without capability.
    h.drive(|t, _, _| t.world.new_run_form.as_mut().unwrap().amp = true);
    h.activate_settle("world-run-submit");
    assert!(!cpu_api.created_runs.lock().unwrap().last().unwrap().amp);

    // 2. AMP-capable server: default is still false, toggling enables amp = true.
    let gpu_api = WorldSpyBackend::new(true);
    let mut h = AppHarness::open_api_keys(gpu_api.clone(), 1280., 800., Mode::Dark);
    h.nav(Route::World);
    h.drive_settle(|t, _, cx| t.world_set_tab(WorldTab::Runs, cx));
    h.activate_settle("world-run-new-open");
    assert!(!h.read(|t| t.world.new_run_form.as_ref().unwrap().amp));
    assert!(h.is_mounted("world-run-amp"), "AMP toggle must be enabled when amp.available is true");
    h.activate_settle("world-run-submit");
    assert!(!gpu_api.created_runs.lock().unwrap().last().unwrap().amp);

    h.activate_settle("world-run-new-open");
    h.activate_settle("world-run-amp");
    assert!(h.read(|t| t.world.new_run_form.as_ref().unwrap().amp));
    h.activate_settle("world-run-submit");
    assert!(gpu_api.created_runs.lock().unwrap().last().unwrap().amp);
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
fn world_form_shortcuts_are_scoped_to_active_tab() {
    let mut h = AppHarness::open_keys(1280., 800., Mode::Dark);
    h.nav(Route::World);

    // Open synthetic dataset form on Datasets tab, then switch to Playground.
    h.drive_settle(|t, _, cx| t.world_set_tab(WorldTab::Datasets, cx));
    h.activate_settle("world-ds-synth-open");
    assert!(h.read(|t| t.world.synth_form.is_some()));

    h.drive_settle(|t, _, cx| t.world_set_tab(WorldTab::Playground, cx));
    assert!(!h.drive(|t, w, cx| t.dismiss_world_form(w, cx)));
    assert!(!h.drive(|t, _, cx| t.submit_world_form(cx)));
    assert!(h.read(|t| t.world.synth_form.is_some()), "hidden synth form must stay untouched on Playground");

    // Open new run form on Runs tab, switch back to Datasets: Esc dismisses synth_form, NOT new_run_form.
    h.drive_settle(|t, _, cx| t.world_set_tab(WorldTab::Runs, cx));
    h.activate_settle("world-run-new-open");
    assert!(h.read(|t| t.world.new_run_form.is_some()));

    h.drive_settle(|t, _, cx| t.world_set_tab(WorldTab::Datasets, cx));
    assert!(h.drive(|t, w, cx| t.dismiss_world_form(w, cx)));
    assert!(h.read(|t| t.world.synth_form.is_none()));
    assert!(
        h.read(|t| t.world.new_run_form.is_some()),
        "hidden new_run_form must not dismiss on Datasets tab"
    );

    // Back on Runs tab: Esc now dismisses new_run_form.
    h.drive_settle(|t, _, cx| t.world_set_tab(WorldTab::Runs, cx));
    assert!(h.drive(|t, w, cx| t.dismiss_world_form(w, cx)));
    assert!(h.read(|t| t.world.new_run_form.is_none()));
}

#[test]
fn world_delete_selected_dataset_and_run_fetches_next_details() {
    let mut h = AppHarness::open_keys(1280., 800., Mode::Dark);
    h.nav(Route::World);

    // Datasets: only wds_arena episodes loaded initially; deleting it auto-selects & loads wds_breakout.
    h.drive_settle(|t, _, cx| t.world_set_tab(WorldTab::Datasets, cx));
    assert_eq!(
        h.read(|t| t.world.selected_dataset_id.as_deref().map(str::to_string)),
        Some("wds_arena".into())
    );
    assert!(h.read(|t| !t.world.episodes.contains_key("wds_breakout")));
    h.drive_settle(|t, _, cx| t.world_delete_dataset("wds_arena".into(), cx));
    assert_eq!(
        h.read(|t| t.world.selected_dataset_id.as_deref().map(str::to_string)),
        Some("wds_breakout".into())
    );
    assert!(
        h.read(|t| t.world.episodes.get("wds_breakout").and_then(|l| l.ready()).is_some()),
        "auto-selected next dataset must fetch its episodes immediately"
    );

    // Runs: stop wrun_c303, verify wrun_b202 metrics aren't loaded yet, delete wrun_c303 -> fetches wrun_b202.
    h.drive_settle(|t, _, cx| t.world_set_tab(WorldTab::Runs, cx));
    assert_eq!(h.read(|t| t.world.selected_run_id.as_deref().map(str::to_string)), Some("wrun_c303".into()));
    assert!(h.read(|t| !t.world.run_metrics.contains_key("wrun_b202")));
    h.drive_settle(|t, _, cx| t.world_stop_run("wrun_c303".into(), cx));
    h.drive_settle(|t, _, cx| t.world_delete_run("wrun_c303".into(), cx));
    assert_eq!(h.read(|t| t.world.selected_run_id.as_deref().map(str::to_string)), Some("wrun_b202".into()));
    assert!(
        h.read(|t| t.world.run_metrics.get("wrun_b202").and_then(|l| l.ready()).is_some()),
        "auto-selected next run must fetch its metrics immediately"
    );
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
fn world_live_run_polling_updates_progress_refreshes_models_on_completion_and_stops() {
    let api = WorldSpyBackend::new(true);
    let mut h = AppHarness::open_api_keys(api.clone(), 1280., 800., Mode::Dark);
    h.nav(Route::World);
    h.drive_settle(|t, _, cx| t.world_set_tab(WorldTab::Runs, cx));

    // Seed an active run progression (epoch 18 -> epoch 25) and verify poll updates run + selected metrics.
    let mut runs_progressed = api.inner.world_runs().unwrap();
    runs_progressed.runs[0].epoch = 25;
    *api.runs_override.lock().unwrap() = Some(runs_progressed.clone());
    let metrics_before = api.metrics_poll_count.load(Ordering::SeqCst);
    h.drive_settle(|t, _, cx| {
        t.world_pump(20, cx);
    });
    assert_eq!(h.read(|t| t.world.runs.ready().unwrap().runs[0].epoch), 25);
    assert!(api.metrics_poll_count.load(Ordering::SeqCst) > metrics_before);

    // Now transition the active run to Completed and add a newly trained model on the server.
    let mut runs_done = runs_progressed;
    runs_done.runs[0].status = RunStatus::Completed;
    runs_done.runs[0].epoch = 50;
    runs_done.runs[0].model_id = Some("wm_new_trained".into());
    *api.runs_override.lock().unwrap() = Some(runs_done);

    let mut models_next = api.inner.world_models().unwrap();
    let mut new_model: WorldModel = models_next.models[0].clone();
    new_model.id = "wm_new_trained".into();
    new_model.name = "fresh-world-s".into();
    models_next.models.insert(0, new_model);
    *api.models_override.lock().unwrap() = Some(models_next);

    let metrics_before_done = api.metrics_poll_count.load(Ordering::SeqCst);
    h.drive_settle(|t, _, cx| {
        t.world_pump(40, cx);
    });
    assert_eq!(h.read(|t| t.world.runs.ready().unwrap().runs[0].status), RunStatus::Completed);
    assert!(
        h.read(|t| t.world.models.ready().unwrap().models.iter().any(|m| m.id == "wm_new_trained")),
        "completing a world run must refresh world.models automatically"
    );
    assert!(
        api.metrics_poll_count.load(Ordering::SeqCst) > metrics_before_done,
        "completing the selected world run must refresh its final metrics"
    );

    // Once no runs remain active, subsequent pump ticks stop polling world_runs automatically.
    let runs_polls_after_done = api.runs_poll_count.load(Ordering::SeqCst);
    h.drive_settle(|t, _, cx| {
        t.world_pump(60, cx);
        t.world_pump(80, cx);
    });
    assert_eq!(api.runs_poll_count.load(Ordering::SeqCst), runs_polls_after_done);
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

#[test]
fn mock_world_session_parity_with_server() {
    let api = MockBackend::new(0, true);

    // 1. Format handling (Url vs Base64 vs None) on create, step, reset, rollout.
    let s_b64 = api
        .world_create_session(&CreateWorldSession {
            model_id: "wm_arena".into(),
            run_id: None,
            checkpoint: None,
            init: WorldSessionInit::EnvSeed { env: "arena".into(), seed: 7 },
            denoise_steps: Some(4),
            solver: Some(WorldOdeSolver::Euler),
            seed: 7,
            format: WorldStepFormat::Base64,
        })
        .unwrap();
    assert!(s_b64.frame.url.is_none());
    assert!(s_b64.frame.png_base64.as_deref().is_some_and(|b| b.starts_with("iVBORw0KGgo")));

    let step_none = api
        .world_step_session(
            &s_b64.id,
            &WorldStepRequest {
                action: WorldAction::Discrete(1),
                steps: 1,
                denoise_steps: Some(2),
                solver: Some(WorldOdeSolver::Heun),
                format: WorldStepFormat::None,
            },
        )
        .unwrap();
    assert!(step_none.frame.url.is_none() && step_none.frame.png_base64.is_none());

    // 2. Per-step overrides must NOT mutate session's stored solver/denoise_steps, and reset with
    // explicit override must NOT overwrite original_init / original_seed.
    let reset_override = api
        .world_reset_session(
            &s_b64.id,
            &WorldResetRequest {
                init: Some(WorldSessionInit::EnvSeed { env: "arena".into(), seed: 99 }),
                seed: Some(99),
                format: WorldStepFormat::Base64,
            },
        )
        .unwrap();
    assert_eq!((reset_override.solver, reset_override.denoise_steps), (WorldOdeSolver::Euler, 4));
    assert_ne!(reset_override.frame.png_base64, s_b64.frame.png_base64);

    let reset_default = api
        .world_reset_session(
            &s_b64.id,
            &WorldResetRequest { init: None, seed: None, format: WorldStepFormat::Base64 },
        )
        .unwrap();
    assert_eq!(
        reset_default.frame.png_base64, s_b64.frame.png_base64,
        "empty reset must return to original creation init/seed"
    );

    // 3. Action validation returns `invalid_action` and rejects Unknown solver / 0 denoise_steps.
    let bad_act = api
        .world_step_session(
            &s_b64.id,
            &WorldStepRequest {
                action: WorldAction::Discrete(99),
                steps: 1,
                denoise_steps: Some(0),
                solver: Some(WorldOdeSolver::Unknown),
                format: WorldStepFormat::None,
            },
        )
        .unwrap_err();
    assert_eq!(bad_act.code, "invalid_action");

    let bad_solver = api
        .world_step_session(
            &s_b64.id,
            &WorldStepRequest {
                action: WorldAction::Discrete(0),
                steps: 1,
                denoise_steps: None,
                solver: Some(WorldOdeSolver::Unknown),
                format: WorldStepFormat::None,
            },
        )
        .unwrap_err();
    assert_eq!(bad_solver.code, "invalid_config");

    let bad_steps = api
        .world_step_session(
            &s_b64.id,
            &WorldStepRequest {
                action: WorldAction::Discrete(0),
                steps: 1,
                denoise_steps: Some(0),
                solver: None,
                format: WorldStepFormat::None,
            },
        )
        .unwrap_err();
    assert_eq!(bad_steps.code, "invalid_config");

    // 4. Rollout cache capacity (320): 2 branches x 64 steps (128 frames) never evicts its own URLs.
    let rollout = api
        .world_rollout_session(
            &s_b64.id,
            &WorldRolloutRequest {
                branches: vec![vec![WorldAction::Discrete(1); 64], vec![WorldAction::Discrete(2); 64]],
                denoise_steps: None,
                solver: None,
                seed: Some(7),
                format: WorldStepFormat::Url,
            },
        )
        .unwrap();
    for br in &rollout.branches {
        for frame in &br.frames {
            let key = frame_key_from_url(frame.url.as_deref().expect("Url format")).unwrap();
            assert!(
                api.world_session_frame(&s_b64.id, &key).is_ok(),
                "frame key {key} must stay cached after 2x64 rollout"
            );
        }
    }

    // 5. Rollout bounds enforcement matches folo-server.
    let too_many_steps = api
        .world_rollout_session(
            &s_b64.id,
            &WorldRolloutRequest {
                branches: vec![vec![WorldAction::Discrete(0); 65]],
                denoise_steps: None,
                solver: None,
                seed: None,
                format: WorldStepFormat::None,
            },
        )
        .unwrap_err();
    assert_eq!(too_many_steps.code, "invalid_body");

    let too_many_branches = api
        .world_rollout_session(
            &s_b64.id,
            &WorldRolloutRequest {
                branches: vec![vec![WorldAction::Discrete(0)]; 17],
                denoise_steps: None,
                solver: None,
                seed: None,
                format: WorldStepFormat::None,
            },
        )
        .unwrap_err();
    assert_eq!(too_many_branches.code, "invalid_body");
}

#[test]
fn world_models_rows_fit_without_clipping_at_1120px_full_sidebar() {
    let mut h = AppHarness::open_keys(1120., 800., Mode::Dark);
    h.nav(Route::World);
    h.drive_settle(|t, _, cx| t.world_set_tab(WorldTab::Models, cx));
    h.frame();

    // At 1120px the full sidebar is visible (~840px content width).
    assert!(!h.read(|t| t.narrow));
    h.assert_keys(&[
        "world-model-eval-wm_arena",
        "world-model-f16-wm_arena",
        "world-model-f32-wm_arena",
        "world-model-play-wm_arena",
    ]);
    assert_sprites_unclipped(
        sprites_in(h.scene(), |_| true),
        Some(1120.),
        "World Models at 1120px full sidebar",
    );

    // Every operation button remains keyboard-activatable at 1120px.
    h.activate_settle("world-model-play-wm_arena");
    assert_eq!(h.read(|t| t.world.tab), WorldTab::Playground);
    assert_eq!(h.read(|t| t.world.session.as_ref().unwrap().model_id.clone()), "wm_arena");
}
