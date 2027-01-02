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
};

use crate::api::mock::MockBackend;
use crate::api::*;
pub(super) use crate::app::test_helpers::CallGate;
use crate::app::test_helpers::{AppHarness, delegate_backend_core};
use crate::app::{FoloApp, Route};
use crate::theme::Mode;
use crate::world::WorldTab;

crate::struct_defaults! {
/// Configurable `Backend` wrapper over `MockBackend` for deterministic world tests.
pub(super) struct WorldSpyBackend => fn init(amp_available: bool) {
    pub(super) inner: Arc<MockBackend> = crate::app::test_helpers::mock(),
    pub(super) amp_available: AtomicBool = AtomicBool::new(amp_available),
    pub(super) created_runs: Mutex<Vec<WorldTrainConfig>>,
    pub(super) created_sessions: Mutex<Vec<String>>,
    pub(super) created_session_reqs: Mutex<Vec<CreateWorldSession>>,
    pub(super) deleted_sessions: Mutex<Vec<String>>,
    pub(super) fail_next_create: AtomicBool,
    pub(super) fail_next_frame: AtomicBool,
    pub(super) fail_next_run_metrics: AtomicBool,
    pub(super) fail_next_run_metrics_unreachable: AtomicBool,
    pub(super) fail_next_runs: AtomicBool,
    pub(super) episode_gate: Mutex<Option<Arc<CallGate>>>,
    pub(super) frame_requests: Mutex<Vec<(String, u32)>>,
    pub(super) fail_next_episode_frame: AtomicBool,
    pub(super) create_gate: Mutex<Option<Arc<CallGate>>>,
    pub(super) rollout_gate: Mutex<Option<Arc<CallGate>>>,
    pub(super) metrics_gate: Mutex<Option<Arc<CallGate>>>,
    pub(super) runs_gate: Mutex<Option<Arc<CallGate>>>,
    pub(super) runs_override: Mutex<Option<WorldRunList>>,
    pub(super) models_override: Mutex<Option<WorldModelList>>,
    pub(super) metrics_override: Mutex<Option<WorldRunMetrics>>,
    pub(super) runs_poll_count: AtomicUsize,
    pub(super) models_poll_count: AtomicUsize,
    pub(super) metrics_poll_count: AtomicUsize,
}
}

impl WorldSpyBackend {
    crate::impl_fns! {
        pub(super) fn new(amp_available: bool) -> Arc<Self> => Arc::new(Self::init(amp_available));
        pub(super) fn set_runs(&self, v: Option<WorldRunList>) => *self.runs_override.lock().unwrap() = v;
        pub(super) fn set_models(&self, v: Option<WorldModelList>) => *self.models_override.lock().unwrap() = v;
        pub(super) fn set_metrics(&self, v: Option<WorldRunMetrics>) => *self.metrics_override.lock().unwrap() = v;
        pub(super) fn fail_metrics(&self) => self.fail_next_run_metrics.store(true, Ordering::SeqCst);
        pub(super) fn fail_metrics_unreachable(&self) => self.fail_next_run_metrics_unreachable.store(true, Ordering::SeqCst);
        pub(super) fn fail_runs(&self) => self.fail_next_runs.store(true, Ordering::SeqCst);
        pub(super) fn fail_frame(&self) => self.fail_next_frame.store(true, Ordering::SeqCst);
        pub(super) fn fail_create(&self) => self.fail_next_create.store(true, Ordering::SeqCst);
        pub(super) fn runs_polls(&self) -> usize => self.runs_poll_count.load(Ordering::SeqCst);
        pub(super) fn metrics_polls(&self) -> usize => self.metrics_poll_count.load(Ordering::SeqCst);
        pub(super) fn pop_run(&self) -> WorldTrainConfig => self.created_runs.lock().unwrap().pop().unwrap();
        pub(super) fn last_session_req(&self) -> CreateWorldSession => self.created_session_reqs.lock().unwrap().last().cloned().unwrap();
        pub(super) fn deleted_session(&self, id: &str) -> bool => self.deleted_sessions.lock().unwrap().iter().any(|s| s == id);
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
    crate::impl_fns! {
        #[track_caller] fn world_session(&self) -> &WorldSession => self.world.session.as_ref().expect("active world session");
        #[track_caller] fn world_run_form(&self) -> &crate::world::WorldNewRunForm => self.world.new_run_form.as_ref().expect("open world training form");
        #[track_caller] fn world_runs(&self) -> &[WorldRun] => &self.world.runs.ready().expect("world training runs loaded").runs;
        fn world_metrics_ready(&self, id: &str) -> bool => self.world.run_metrics.get(id).and_then(|l| l.ready()).is_some();
        fn world_metrics_len(&self, id: &str) -> Option<usize> => self.world.run_metrics.get(id).and_then(|l| l.ready()).map(|m| m.epochs.len());
        fn fail_world_metrics(&mut self, id: &str, msg: &str) => { self.world.run_metrics.insert(id.into(), crate::store::Load::Failed(ApiError::new("internal", msg))); };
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
    delegate_backend_core!(@health @export @cloud @world);

    fn world_episode_frame(&self, id: &str, episode_id: &str, frame: u32) -> ApiResult<ImageData> {
        self.frame_requests.lock().unwrap().push((id.into(), frame));
        CallGate::pause_slot(&self.episode_gate);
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
        if self.fail_next_runs.swap(false, Ordering::SeqCst) {
            return Err(ApiError::new("internal", "Run list temporarily unavailable"));
        }
        let snapshot = self.runs_override.lock().unwrap().clone().map_or_else(|| self.inner.world_runs(), Ok);
        CallGate::pause_slot(&self.runs_gate);
        snapshot
    }
    fn world_create_run(&self, req: &WorldTrainConfig) -> ApiResult<WorldRun> {
        self.created_runs.lock().unwrap().push(req.clone());
        self.inner.world_create_run(req)
    }
    fn world_run_metrics(&self, id: &str) -> ApiResult<WorldRunMetrics> {
        self.metrics_poll_count.fetch_add(1, Ordering::SeqCst);
        CallGate::pause_slot(&self.metrics_gate);
        if let Some(ov) = self.metrics_override.lock().unwrap().take() {
            return Ok(ov);
        }
        if self.fail_next_run_metrics_unreachable.swap(false, Ordering::SeqCst) {
            return Err(ApiError::new("server_unreachable", "Could not reach folo serve"));
        }
        if self.fail_next_run_metrics.swap(false, Ordering::SeqCst) {
            return Err(ApiError::new("internal", "Metrics temporarily unavailable"));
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
        CallGate::pause_slot(&self.create_gate);
        if self.fail_next_create.swap(false, Ordering::SeqCst) {
            return Err(ApiError::new("session_limit", "Server session pool full"));
        }
        let sess = self.inner.world_create_session(req)?;
        self.created_sessions.lock().unwrap().push(sess.id.clone());
        Ok(sess)
    }
    fn world_rollout_session(&self, id: &str, req: &WorldRolloutRequest) -> ApiResult<WorldRolloutResponse> {
        CallGate::pause_slot(&self.rollout_gate);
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
