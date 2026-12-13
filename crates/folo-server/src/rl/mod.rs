//! Reinforcement learning and agent-generated RL environments (`/api/rl/*`).
//!
//! Files:
//! - `mod.rs`: [`RlStore`] trait, [`RlRunSseSubscription`], [`RlRunSseResync`], [`RlService`], shared
//!   action-space conversions, PNG encoding, and error helpers.
//! - `base_models.rs`: unified base-model catalog across Vision detectors (`detect:*`), World models
//!   (`world:*`), Omni models (`omni:*`), and trained RL policies (`omni-rl:*`), plus local `.folo`
//!   registration and resolution.
//! - `envs.rs`: built-in simulation environments (`builtin:*`), persisted procedural environments
//!   (`<data_dir>/rl/envs/<id>.json`), creation/validation/smoke-testing, instantiation, and PNG previews.
//! - `generate.rs`: agent-driven batch generation of diverse, validated, smoke-tested `ProceduralEnvSpec`
//!   environments using Claude Code, Codex, and Antigravity CLIs.
//! - `runs.rs`: persisted RL training runs, FIFO queue, worker thread, stop handling, and live SSE broadcast.
//! - `train_exec.rs`: real multi-environment RL training pipeline (`FoloOmniModel`, weight transfer from
//!   Vision/World, dynamics adaptation, `OmniRlTrainer` + Dyna online collection, greedy per-env evaluation,
//!   and `omni-rl` `.folo` policy export).
//! - `policies.rs`: saved RL policy catalog (`<data_dir>/rl/policies.json`), weight streaming, and deletion.

pub mod base_models;
pub mod envs;
pub mod generate;
pub mod policies;
pub mod runs;
mod train_exec;

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, RwLock};
use std::time::Duration;

use axum::http::StatusCode;
use folo_api::{
    CreateRlEnvRequest, GenerateRlEnvsRequest, GenerateRlEnvsResponse, LabelAgent, RegisterRlBaseModel,
    RlBaseModel, RlEnv, RlEnvDifficulty, RlEnvSource, RlPolicy, RlRun, RlRunConfig, RlRunMetrics,
    RlRunStatus, RunStatus, StatusEvent, WorldActionSpace,
};
use folo_data::Image;
use folo_data::world::ActionSpace;
use folo_omni::OmniError;
use tokio::sync::broadcast;

use crate::error::{Error, Result};
use crate::store::{ImageData, SseFrame, Store, Weights};

use base_models::RlBaseModels;
use envs::RlEnvs;
use policies::RlPolicies;
use runs::RlRuns;

/// Callback atomically returning an RL run's current [`StatusEvent`] paired with a tail-positioned frame
/// receiver for SSE lag recovery (`None` once the run is deleted).
pub type RlRunSseResync = Arc<dyn Fn() -> Option<(StatusEvent, broadcast::Receiver<SseFrame>)> + Send + Sync>;

/// Live SSE subscription to an RL training run's events.
pub struct RlRunSseSubscription {
    /// The run's initial `status` frame (sent first).
    pub initial: SseFrame,
    /// Subsequent live pre-serialized frames.
    pub stream: broadcast::Receiver<SseFrame>,
    /// Atomic status snapshot and tail-positioned receiver for lag recovery.
    pub resync: Option<RlRunSseResync>,
}

/// Query filters for listing RL environments (`GET /api/rl/envs`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RlEnvFilter {
    /// Filter by environment source (`builtin`, `agent`, or `custom`).
    pub source: Option<RlEnvSource>,
    /// Filter by associated base model id (e.g. `omni:om_1`).
    pub base_model_id: Option<String>,
    /// Filter by target difficulty tier (`easy`, `medium`, `hard`, or `adversarial`).
    pub difficulty: Option<RlEnvDifficulty>,
}

impl RlEnvFilter {
    /// Returns `true` when `env` satisfies every populated filter field.
    pub fn matches(&self, env: &RlEnv) -> bool {
        if let Some(src) = self.source
            && env.source != src
        {
            return false;
        }
        if let Some(ref base) = self.base_model_id
            && env.base_model_id.as_deref() != Some(base.as_str())
        {
            return false;
        }
        if let Some(diff) = self.difficulty
            && env.difficulty != diff
        {
            return false;
        }
        true
    }
}

/// Backend contract for all `/api/rl/*` endpoints (implemented by [`RlService`] and `MockRl`).
pub trait RlStore: Send + Sync {
    /// Lists coding agent CLIs available for generating RL environments (`GET /api/rl/agents`).
    fn list_agents(&self, store: &dyn Store) -> Result<Vec<LabelAgent>>;

    /// Lists all base models available to seed RL environments and training (`GET /api/rl/base-models`).
    fn list_base_models(&self, store: &dyn Store) -> Result<Vec<RlBaseModel>>;

    /// Inspects and registers a local `.folo` weights file as an RL base model (`POST /api/rl/base-models`).
    fn register_base_model(&self, req: RegisterRlBaseModel) -> Result<RlBaseModel>;

    /// Lists built-in, agent-generated, and custom RL environments (`GET /api/rl/envs`).
    fn list_envs(&self, filter: &RlEnvFilter) -> Result<Vec<RlEnv>>;

    /// Returns one RL environment by id (`GET /api/rl/envs/{id}`).
    fn get_env(&self, id: &str) -> Result<RlEnv>;

    /// Validates, smoke-tests, and saves a custom procedural RL environment (`POST /api/rl/envs`).
    fn create_env(&self, req: CreateRlEnvRequest) -> Result<RlEnv>;

    /// Invokes a coding agent CLI to design and validate a batch of procedural RL environments
    /// (`POST /api/rl/envs/generate`).
    fn generate_envs(&self, store: &dyn Store, req: GenerateRlEnvsRequest) -> Result<GenerateRlEnvsResponse>;

    /// Renders a deterministic preview frame of environment `id` as PNG (`GET /api/rl/envs/{id}/preview`).
    fn preview_env(&self, id: &str, seed: u64, step: u32) -> Result<ImageData>;

    /// Deletes a saved custom or agent-generated RL environment (`DELETE /api/rl/envs/{id}`).
    fn delete_env(&self, id: &str) -> Result<()>;

    /// Lists RL training runs, newest first (`GET /api/rl/runs`).
    fn list_runs(&self) -> Result<Vec<RlRun>>;

    /// Validates, persists, and enqueues an RL training run (`POST /api/rl/runs`).
    fn create_run(&self, store: &dyn Store, config: RlRunConfig) -> Result<RlRun>;

    /// Returns one RL training run by id (`GET /api/rl/runs/{id}`).
    fn get_run(&self, id: &str) -> Result<RlRun>;

    /// Requests a stop on a queued or running RL training run (`POST /api/rl/runs/{id}/stop`).
    fn stop_run(&self, id: &str) -> Result<RlRun>;

    /// Deletes a finished RL training run (`DELETE /api/rl/runs/{id}`).
    fn delete_run(&self, id: &str) -> Result<()>;

    /// Returns per-iteration metric history and latest per-env evaluation scores (`GET /api/rl/runs/{id}/metrics`).
    fn run_metrics(&self, id: &str) -> Result<RlRunMetrics>;

    /// Subscribes to an RL run's live SSE events (`GET /api/rl/runs/{id}/events`).
    fn subscribe_run_sse(&self, id: &str) -> Result<RlRunSseSubscription>;

    /// Lists saved RL policies, newest first (`GET /api/rl/policies`).
    fn list_policies(&self) -> Result<Vec<RlPolicy>>;

    /// Returns one saved RL policy (`GET /api/rl/policies/{id}`).
    fn get_policy(&self, id: &str) -> Result<RlPolicy>;

    /// Streams raw `.folo` weights of an RL policy (`GET /api/rl/policies/{id}/weights`).
    fn policy_weights(&self, id: &str) -> Result<Weights>;

    /// Deletes a saved RL policy and its weights file (`DELETE /api/rl/policies/{id}`).
    fn delete_policy(&self, id: &str) -> Result<()>;
}

/// Real disk- and engine-backed implementation of [`RlStore`] rooted under `<data_dir>/rl/`.
pub struct RlService {
    root: PathBuf,
    closing: Arc<AtomicBool>,
    device: RwLock<String>,
    base_models: Arc<RlBaseModels>,
    envs: Arc<RlEnvs>,
    policies: Arc<RlPolicies>,
    runs: Arc<RlRuns>,
}

impl RlService {
    /// Opens or initializes `<data_dir>/rl/{base_models.json,envs/,runs/,policies/}`.
    pub fn open(data_dir: &Path) -> Self {
        let root = data_dir.join("rl");
        let base_models = Arc::new(RlBaseModels::open(root.join("base_models.json")));
        let envs = Arc::new(RlEnvs::open(root.join("envs")));
        let policies = Arc::new(RlPolicies::open(root.join("policies")));
        let runs = RlRuns::open(root.join("runs"), envs.clone(), policies.clone());
        Self {
            root,
            closing: Arc::new(AtomicBool::new(false)),
            device: RwLock::new("auto".into()),
            base_models,
            envs,
            policies,
            runs,
        }
    }

    /// Overrides the default compute device (`auto`, `cpu`, `gpu:<n>`).
    pub fn set_device(&self, device: &str) {
        *self.device.write().unwrap_or_else(|p| p.into_inner()) = device.to_string();
        self.runs.set_default_device(device);
    }

    /// Signals cancellation for in-flight env generation and shuts down active RL runs cleanly.
    pub fn shutdown(&self, wait: Option<Duration>) {
        self.closing.store(true, Ordering::SeqCst);
        self.runs.shutdown(wait);
    }

    /// Root `<data_dir>/rl` path.
    pub fn root(&self) -> &Path {
        &self.root
    }
}

impl RlStore for RlService {
    fn list_agents(&self, store: &dyn Store) -> Result<Vec<LabelAgent>> {
        Ok(store.labeler()?.agents())
    }

    fn list_base_models(&self, store: &dyn Store) -> Result<Vec<RlBaseModel>> {
        self.base_models.list(store, &self.policies)
    }

    fn register_base_model(&self, req: RegisterRlBaseModel) -> Result<RlBaseModel> {
        self.base_models.register(req)
    }

    fn list_envs(&self, filter: &RlEnvFilter) -> Result<Vec<RlEnv>> {
        Ok(self.envs.list(filter))
    }

    fn get_env(&self, id: &str) -> Result<RlEnv> {
        self.envs.get(id)
    }

    fn create_env(&self, req: CreateRlEnvRequest) -> Result<RlEnv> {
        self.envs.create(req)
    }

    fn generate_envs(&self, store: &dyn Store, req: GenerateRlEnvsRequest) -> Result<GenerateRlEnvsResponse> {
        generate::generate_envs(
            store,
            &self.envs,
            &self.base_models,
            &self.policies,
            &self.closing,
            &self.root.join("tmp"),
            req,
        )
    }

    fn preview_env(&self, id: &str, seed: u64, step: u32) -> Result<ImageData> {
        self.envs.preview(id, seed, step)
    }

    fn delete_env(&self, id: &str) -> Result<()> {
        self.envs.delete(id)
    }

    fn list_runs(&self) -> Result<Vec<RlRun>> {
        Ok(self.runs.list())
    }

    fn create_run(&self, store: &dyn Store, config: RlRunConfig) -> Result<RlRun> {
        let base = self.base_models.resolve(store, &self.policies, &config.base_model_id)?;
        let default_device = self.device.read().unwrap_or_else(|p| p.into_inner()).clone();
        self.runs.create(base, config, &default_device)
    }

    fn get_run(&self, id: &str) -> Result<RlRun> {
        self.runs.get_run(id)
    }

    fn stop_run(&self, id: &str) -> Result<RlRun> {
        self.runs.stop(id)
    }

    fn delete_run(&self, id: &str) -> Result<()> {
        self.runs.delete(id)
    }

    fn run_metrics(&self, id: &str) -> Result<RlRunMetrics> {
        self.runs.metrics(id)
    }

    fn subscribe_run_sse(&self, id: &str) -> Result<RlRunSseSubscription> {
        self.runs.subscribe_sse(id)
    }

    fn list_policies(&self) -> Result<Vec<RlPolicy>> {
        Ok(self.policies.list())
    }

    fn get_policy(&self, id: &str) -> Result<RlPolicy> {
        self.policies.get(id)
    }

    fn policy_weights(&self, id: &str) -> Result<Weights> {
        self.policies.weights(id)
    }

    fn delete_policy(&self, id: &str) -> Result<()> {
        self.policies.delete(id)
    }
}

// --- Shared conversions, encoding, and error helpers ---

/// Converts a wire [`WorldActionSpace`] to a `folo-data` [`ActionSpace`].
pub fn to_data_action_space(space: &WorldActionSpace) -> Result<ActionSpace> {
    let data = crate::world::action_space_to_data(space)?;
    data.validate().map_err(|e| err_invalid_config(format!("action_space: {e}")))?;
    Ok(data)
}

/// Converts a `folo-data` [`ActionSpace`] to a wire [`WorldActionSpace`].
pub fn from_data_action_space(space: &ActionSpace) -> WorldActionSpace {
    crate::world::action_space_to_api(space)
}

/// Encodes an RGB [`Image`] into PNG bytes wrapped in [`ImageData`].
pub fn encode_png(img: &Image) -> Result<ImageData> {
    let bytes = crate::world::encode_png(img)?;
    Ok(ImageData { content_type: "image/png", bytes, immutable: false })
}

/// Maps an [`RlRunStatus`] onto the shared wire [`RunStatus`] carried by [`StatusEvent`].
pub fn rl_status_to_run_status(status: RlRunStatus) -> RunStatus {
    match status {
        RlRunStatus::Queued => RunStatus::Queued,
        RlRunStatus::Running => RunStatus::Running,
        RlRunStatus::Done => RunStatus::Completed,
        RlRunStatus::Failed => RunStatus::Failed,
        RlRunStatus::Stopped => RunStatus::Stopped,
    }
}

/// Maps an [`OmniError`] to a server [`Error`] using codes registered in `folo_api::codes::CODES`.
pub fn omni_error(err: OmniError) -> Error {
    let msg = folo_api::codes::cap(&err.to_string(), folo_api::codes::MAX_MESSAGE_CHARS);
    match err {
        OmniError::Invalid(_) => err_invalid_config(msg),
        OmniError::Data(d) => crate::index::data_error(d, ""),
        OmniError::Nn(n) => crate::engine::nn_error(n),
        OmniError::World(w) => crate::world::world_error(w),
        OmniError::Vision(v) => crate::engine::engine_error(v),
        OmniError::Io(_) => Error::io(msg),
        OmniError::Core(c) => {
            if c.to_string().to_ascii_lowercase().contains("out of memory") {
                Error::new(StatusCode::INSUFFICIENT_STORAGE, "gpu_out_of_memory", msg)
            } else {
                Error::internal(msg)
            }
        }
        OmniError::Stopped => Error::conflict("run_not_active", msg),
    }
}

/// `400 invalid_body`.
pub fn err_invalid_body(msg: impl Into<String>) -> Error {
    Error::new(StatusCode::BAD_REQUEST, "invalid_body", msg)
}

/// `400 invalid_config`.
pub fn err_invalid_config(msg: impl Into<String>) -> Error {
    Error::new(StatusCode::BAD_REQUEST, "invalid_config", msg)
}

/// `404 model_not_found` for an RL base model.
pub fn err_base_model_not_found(id: &str) -> Error {
    Error::new(StatusCode::NOT_FOUND, "model_not_found", format!("RL base model '{id}' does not exist"))
        .hint("GET /api/rl/base-models lists the available base models")
}

/// `404 world_env_not_found` for an RL environment.
pub fn err_env_not_found(id: &str) -> Error {
    Error::new(StatusCode::NOT_FOUND, "world_env_not_found", format!("RL environment '{id}' does not exist"))
        .hint("GET /api/rl/envs lists the available RL environments")
}

/// `404 run_not_found` for an RL run.
pub fn err_run_not_found(id: &str) -> Error {
    Error::new(StatusCode::NOT_FOUND, "run_not_found", format!("RL run '{id}' does not exist"))
        .hint("GET /api/rl/runs lists the RL training runs")
}

/// `404 model_not_found` for a saved RL policy.
pub fn err_policy_not_found(id: &str) -> Error {
    Error::new(StatusCode::NOT_FOUND, "model_not_found", format!("RL policy '{id}' does not exist"))
        .hint("GET /api/rl/policies lists the saved RL policies")
}

/// `409 run_active` when attempting to delete an active RL run.
pub fn err_run_active(id: &str) -> Error {
    Error::conflict("run_active", format!("RL run '{id}' is still active"))
        .hint(format!("stop it first: POST /api/rl/runs/{id}/stop"))
}

/// `409 run_active` when attempting to delete an RL policy pinned by an active or queued RL run.
pub fn err_policy_in_use(id: &str) -> Error {
    Error::conflict("run_active", format!("RL policy '{id}' is in use by an active RL run"))
        .hint("wait for queued or running RL runs using this policy to finish, or stop them first")
}

/// `409 run_not_active` when attempting to stop an already finished RL run.
pub fn err_run_not_active(id: &str, status: &str) -> Error {
    Error::conflict("run_not_active", format!("RL run '{id}' is already {status}"))
        .hint("nothing to stop: the RL run has already finished")
}
