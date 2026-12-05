//! Behavior tests for the World Models screen, interactive World Playground, synthetic datasets,
//! world training runs (rectangular W×H, SOTA memory/BPTT/self-forcing/terminal/RAM/flip/VAE,
//! cloud compute), rollout/ACS diagnostic charts, mid-run checkpoint Playground, model eval/export,
//! and counterfactual branching rollouts.

mod parity;
mod playground;
mod runs;

use std::sync::{
    Arc, Mutex,
    atomic::{AtomicBool, AtomicUsize, Ordering},
    mpsc,
};

use crate::api::mock::MockBackend;
use crate::api::{
    ApiError, ApiResult, Backend, CloudConnection, CloudInstance, CloudOfferList, CloudProvider,
    CreateWorldSession, ExportResult, Health, ImageData, Split, SyntheticWorldDataset, SystemResponse,
    WorldDataset, WorldDatasetList, WorldEnvList, WorldEpisodePage, WorldEvalReport, WorldEvalRequest,
    WorldExportResult, WorldExportSpec, WorldModelList, WorldResetRequest, WorldRolloutRequest,
    WorldRolloutResponse, WorldRun, WorldRunList, WorldRunMetrics, WorldSession, WorldStepRequest,
    WorldStepResponse, WorldTrainConfig,
};
use crate::app::test_helpers::delegate_backend_core;

/// Deterministic test gate: blocks one backend call until `release` is triggered.
pub(super) struct CallGate {
    entered: Mutex<Option<mpsc::Sender<()>>>,
    wait: Mutex<mpsc::Receiver<()>>,
}

impl CallGate {
    pub(super) fn pair() -> (Arc<Self>, mpsc::Receiver<()>, mpsc::Sender<()>) {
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
/// capability-gating, cloud compute, mid-run checkpoint, and polling tests.
pub(super) struct WorldSpyBackend {
    pub(super) inner: Arc<MockBackend>,
    pub(super) amp_available: AtomicBool,
    pub(super) created_runs: Mutex<Vec<WorldTrainConfig>>,
    pub(super) created_sessions: Mutex<Vec<String>>,
    pub(super) created_session_reqs: Mutex<Vec<CreateWorldSession>>,
    pub(super) deleted_sessions: Mutex<Vec<String>>,
    pub(super) fail_next_create: AtomicBool,
    pub(super) fail_next_frame: AtomicBool,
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
            inner: Arc::new(MockBackend::new(4200, true)),
            amp_available: AtomicBool::new(amp_available),
            created_runs: Mutex::new(Vec::new()),
            created_sessions: Mutex::new(Vec::new()),
            created_session_reqs: Mutex::new(Vec::new()),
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

    fn cloud_providers(&self) -> ApiResult<Vec<CloudProvider>> {
        self.inner.cloud_providers()
    }

    fn cloud_connections(&self) -> ApiResult<Vec<CloudConnection>> {
        self.inner.cloud_connections()
    }

    fn cloud_offers(&self, connection: &str, refresh: bool) -> ApiResult<CloudOfferList> {
        self.inner.cloud_offers(connection, refresh)
    }

    fn cloud_instances(&self) -> ApiResult<Vec<CloudInstance>> {
        self.inner.cloud_instances()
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
