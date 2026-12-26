//! Behavior tests for the World Models screen, interactive World Playground, synthetic datasets,
//! world training runs, diagnostic charts, mid-run checkpoint Playground, model eval/export,
//! and counterfactual branching rollouts.

mod episodes;
mod parity;
mod playground;
mod runs;

use std::sync::{
    Arc, Mutex,
    atomic::{AtomicBool, AtomicUsize, Ordering},
    mpsc,
};

use crate::api::mock::MockBackend;
use crate::api::*;
use crate::app::test_helpers::{AppHarness, delegate_backend_core};
use crate::app::{FoloApp, Route};
use crate::theme::Mode;
use crate::world::WorldTab;

/// Deterministic test gate: blocks one backend call until `release` is triggered.
pub(super) struct CallGate {
    entered: Mutex<Option<mpsc::Sender<()>>>,
    wait: Mutex<mpsc::Receiver<()>>,
}

impl CallGate {
    /// Start exactly one blocked request. Let the test decide when and how to release it.
    pub(super) fn hold(
        slot: &Mutex<Option<Arc<Self>>>,
        h: &mut AppHarness,
        request: impl FnOnce(&mut FoloApp, &mut folo_ui::Context<FoloApp>),
    ) -> mpsc::Sender<()> {
        let (enter_tx, entered) = mpsc::channel();
        let (release, wait) = mpsc::channel();
        *slot.lock().unwrap() =
            Some(Arc::new(Self { entered: Mutex::new(Some(enter_tx)), wait: Mutex::new(wait) }));
        h.step_cx(1, request);
        entered.recv().expect("world request reached its gate");
        release
    }

    fn pause(&self) {
        if let Some(tx) = self.entered.lock().unwrap().take() {
            let _ = tx.send(());
        }
        let _ = self.wait.lock().unwrap().recv();
    }
}

/// Configurable `Backend` wrapper over `MockBackend` for deterministic world tests.
pub(super) struct WorldSpyBackend {
    pub(super) inner: Arc<MockBackend>,
    pub(super) amp_available: AtomicBool,
    pub(super) created_runs: Mutex<Vec<WorldTrainConfig>>,
    pub(super) created_sessions: Mutex<Vec<String>>,
    pub(super) created_session_reqs: Mutex<Vec<CreateWorldSession>>,
    pub(super) deleted_sessions: Mutex<Vec<String>>,
    pub(super) fail_next_create: AtomicBool,
    pub(super) fail_next_frame: AtomicBool,
    pub(super) episode_gate: Mutex<Option<Arc<CallGate>>>,
    pub(super) frame_requests: Mutex<Vec<(String, u32)>>,
    pub(super) fail_next_episode_frame: AtomicBool,
    pub(super) create_gate: Mutex<Option<Arc<CallGate>>>,
    pub(super) rollout_gate: Mutex<Option<Arc<CallGate>>>,
    pub(super) runs_override: Mutex<Option<WorldRunList>>,
    pub(super) models_override: Mutex<Option<WorldModelList>>,
    pub(super) metrics_override: Mutex<Option<WorldRunMetrics>>,
    pub(super) runs_poll_count: AtomicUsize,
    pub(super) models_poll_count: AtomicUsize,
    pub(super) metrics_poll_count: AtomicUsize,
}

impl WorldSpyBackend {
    pub(super) fn new(amp_available: bool) -> Arc<Self> {
        Arc::new(Self {
            inner: crate::app::test_helpers::mock(),
            amp_available: AtomicBool::new(amp_available),
            created_runs: Default::default(),
            created_sessions: Default::default(),
            created_session_reqs: Default::default(),
            deleted_sessions: Default::default(),
            fail_next_create: Default::default(),
            fail_next_frame: Default::default(),
            episode_gate: Default::default(),
            frame_requests: Default::default(),
            fail_next_episode_frame: Default::default(),
            create_gate: Default::default(),
            rollout_gate: Default::default(),
            runs_override: Default::default(),
            models_override: Default::default(),
            metrics_override: Default::default(),
            runs_poll_count: Default::default(),
            models_poll_count: Default::default(),
            metrics_poll_count: Default::default(),
        })
    }
}

pub(super) fn open_world(w: f32, h: f32) -> AppHarness {
    AppHarness::keys_on(w, h, Mode::Dark, Route::World)
}

impl AppHarness {
    /// Change the active tab and settle its data and layout.
    pub(super) fn world_tab(&mut self, tab: WorldTab) {
        self.act_settle(|app, cx| app.world_set_tab(tab, cx));
    }
}

impl FoloApp {
    #[track_caller]
    fn world_session(&self) -> &WorldSession {
        self.world.session.as_ref().expect("active world session")
    }

    #[track_caller]
    fn world_run_form(&self) -> &crate::world::WorldNewRunForm {
        self.world.new_run_form.as_ref().expect("open world training form")
    }

    #[track_caller]
    fn world_runs(&self) -> &[WorldRun] {
        &self.world.runs.ready().expect("world training runs loaded").runs
    }
}

pub(super) fn open_world_spy(amp: bool, tab: WorldTab) -> (Arc<WorldSpyBackend>, AppHarness) {
    let api = WorldSpyBackend::new(amp);
    let mut h = AppHarness::open_api_keys(api.clone(), 1280., 800., Mode::Dark);
    h.nav(Route::World);
    if tab != WorldTab::Playground {
        h.world_tab(tab);
    }
    (api, h)
}

pub(super) fn sess_req(model_id: &str, format: WorldStepFormat) -> CreateWorldSession {
    CreateWorldSession {
        model_id: model_id.into(),
        run_id: None,
        checkpoint: None,
        init: WorldSessionInit::EnvSeed { env: "arena".into(), seed: 7 },
        denoise_steps: Some(4),
        solver: Some(WorldOdeSolver::Euler),
        seed: 7,
        format,
    }
}

pub(super) fn step_req(
    action: WorldAction,
    denoise_steps: Option<u32>,
    solver: Option<WorldOdeSolver>,
    format: WorldStepFormat,
) -> WorldStepRequest {
    WorldStepRequest { action, steps: 1, denoise_steps, solver, format }
}

impl Backend for WorldSpyBackend {
    delegate_backend_core! {
        fn health(&self) -> ApiResult<Health>;
        fn export_model(&self, id: &str, format: &str) -> ApiResult<ExportResult>;
        fn cloud_providers(&self) -> ApiResult<Vec<CloudProvider>>;
        fn cloud_connections(&self) -> ApiResult<Vec<CloudConnection>>;
        fn cloud_offers(&self, connection: &str, refresh: bool) -> ApiResult<CloudOfferList>;
        fn cloud_instances(&self) -> ApiResult<Vec<CloudInstance>>;
        fn world_envs(&self) -> ApiResult<WorldEnvList>;
        fn world_datasets(&self) -> ApiResult<WorldDatasetList>;
        fn world_create_synthetic_dataset(&self, req: &SyntheticWorldDataset) -> ApiResult<WorldDataset>;
        fn world_delete_dataset(&self, id: &str) -> ApiResult<()>;
        fn world_episodes(&self, id: &str, split: Option<Split>, offset: u64, limit: u64) -> ApiResult<WorldEpisodePage>;
        fn world_episode(&self, id: &str, episode_id: &str) -> ApiResult<WorldEpisodeDetail>;
        fn world_stop_run(&self, id: &str) -> ApiResult<WorldRun>;
        fn world_delete_run(&self, id: &str) -> ApiResult<()>;
        fn world_eval_model(&self, id: &str, req: &WorldEvalRequest) -> ApiResult<WorldEvalReport>;
        fn world_export_model(&self, id: &str, req: &WorldExportSpec) -> ApiResult<WorldExportResult>;
        fn world_step_session(&self, id: &str, req: &WorldStepRequest) -> ApiResult<WorldStepResponse>;
        fn world_reset_session(&self, id: &str, req: &WorldResetRequest) -> ApiResult<WorldSession>;
    }

    fn world_episode_frame(&self, id: &str, episode_id: &str, frame: u32) -> ApiResult<ImageData> {
        self.frame_requests.lock().unwrap().push((id.into(), frame));
        let gate = self.episode_gate.lock().unwrap().take();
        if let Some(gate) = gate {
            gate.pause();
        }
        if self.fail_next_episode_frame.swap(false, Ordering::SeqCst) {
            return Err(ApiError::new("image_not_found", "Frame unavailable"));
        }
        self.inner.world_episode_frame(id, episode_id, frame)
    }

    fn system(&self) -> ApiResult<SystemResponse> {
        let mut resp = self.inner.system()?;
        if let Some(caps) = resp.capabilities.as_mut() {
            caps.amp.available = self.amp_available.load(Ordering::SeqCst);
        }
        Ok(resp)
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
    fn world_create_session(&self, req: &CreateWorldSession) -> ApiResult<WorldSession> {
        self.created_session_reqs.lock().unwrap().push(req.clone());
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
