//! World models service (`/api/world/*`): built-in environments, episode datasets, training runs,
//! trained models, interactive rollout sessions and RL Lab experiments.
//!
//! Files: `mod.rs` ([`WorldStore`], [`Worlds`], shared conversions & error helpers), `envs.rs` (built-in
//! environment catalog), `datasets.rs` (dataset registry, synthetic generation, episode browsing and frame
//! rendering), `runs/` (FIFO training queue, worker thread, SSE broadcast, metrics and filmstrip samples),
//! `rl/` (in-memory Omni experiments, cancellation and paired simulator evaluation),
//! `models.rs` (model catalog, evaluation, export, weight downloads and deletion), and `sessions.rs` (bounded
//! interactive rollout session pool and non-mutating counterfactual branching).

pub mod datasets;
pub mod envs;
pub mod models;
mod rl;
pub mod runs;
pub mod sessions;

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use axum::http::StatusCode;
use folo_api::{
    CreateWorldSession, RegisterWorldDataset, Split, SyntheticWorldDataset, WorldAction, WorldActionSpace,
    WorldArch, WorldDataset, WorldEnvInfo, WorldEpisodeDetail, WorldEpisodePage, WorldEvalReport,
    WorldEvalRequest, WorldExportResult, WorldExportSpec, WorldModel, WorldOdeSolver, WorldResetRequest,
    WorldRlConfig, WorldRlExperiment, WorldRolloutRequest, WorldRolloutResponse, WorldRun, WorldRunMetrics,
    WorldRunSamples, WorldSession, WorldStepRequest, WorldStepResponse, WorldTrainConfig,
};
use folo_data::Image;
use folo_data::world::{Action, ActionSpace};
use folo_world::{OdeSolver, WorldActionConfig, WorldError, WorldScale, WorldVaeConfig};
use serde::{Deserialize, Serialize};
use tokio::sync::broadcast;

use crate::error::{Error, Result};
use crate::store::{ImageData, SseFrame, Weights};

use datasets::WorldDatasets;
use models::WorldModels;
use runs::WorldRuns;
use sessions::WorldSessions;

/// Request body for `POST /api/world/models`: registers/imports a standalone `.folo` world model
/// (`folo.task = "world"`) or spatial VAE codec (`folo.task = "world-vae"`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RegisterWorldModel {
    /// Optional display name; defaults to the source `.folo` file stem.
    #[serde(default)]
    pub name: Option<String>,
    /// Path to an existing `.folo` file on disk.
    pub path: String,
    /// Optional spatial VAE model id to associate with a standalone latent world model.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vae_id: Option<String>,
}

/// Filter and pagination of `GET /api/world/datasets/{id}/episodes`.
#[derive(Clone, Debug, Default)]
pub struct WorldEpisodeQuery {
    /// Only this split (all splits when `None`).
    pub split: Option<Split>,
    /// Skip this many matching episodes.
    pub offset: u64,
    /// Return at most this many episodes.
    pub limit: u64,
}

/// Callback atomically returning a world run's current [`StatusEvent`] paired with a tail-positioned frame
/// receiver for SSE lag recovery (`None` once the run is deleted).
pub type WorldRunSseResync = crate::store::RunSseResync;

/// Live SSE subscription to a world training run's events.
pub struct WorldRunSseSubscription {
    /// The run's initial `status` frame (sent first).
    pub initial: SseFrame,
    /// Subsequent live pre-serialized frames.
    pub stream: broadcast::Receiver<SseFrame>,
    /// Atomic status snapshot and tail-positioned receiver for lag recovery.
    pub resync: Option<WorldRunSseResync>,
}

/// Backend contract for all `/api/world/*` endpoints (implemented by [`Worlds`] and `MockWorlds`).
pub trait WorldStore: Send + Sync {
    /// Starts a bounded in-memory Omni experiment on stores with the world_rl capability.
    fn start_rl(&self, _config: WorldRlConfig) -> Result<WorldRlExperiment> {
        Err(Error::not_implemented("RL Lab"))
    }

    /// Starts an experiment with a client-generated recovery ID for a subsequent GET.
    fn start_rl_with_id(&self, _config: WorldRlConfig, _id: &str) -> Result<WorldRlExperiment> {
        Err(Error::not_implemented("RL Lab"))
    }

    /// Retrieves the current learning curve and, after evaluation, the measured results.
    fn get_rl(&self, _id: &str) -> Result<WorldRlExperiment> {
        Err(Error::not_implemented("RL Lab"))
    }

    /// Requests cancellation. A terminal snapshot stays available for inspection.
    fn cancel_rl(&self, _id: &str) -> Result<WorldRlExperiment> {
        Err(Error::not_implemented("RL Lab"))
    }

    /// Lists built-in simulation environments (`GET /api/world/envs`).
    fn list_envs(&self) -> Result<Vec<WorldEnvInfo>>;

    /// Lists registered world datasets, oldest first, without stats (`GET /api/world/datasets`).
    fn list_datasets(&self) -> Result<Vec<WorldDataset>>;
    /// Registers an existing world dataset folder on disk (`POST /api/world/datasets`).
    fn register_dataset(&self, req: RegisterWorldDataset) -> Result<WorldDataset>;
    /// Generates and registers a synthetic world dataset (`POST /api/world/datasets/synthetic`).
    fn create_synthetic_dataset(&self, req: SyntheticWorldDataset) -> Result<WorldDataset>;
    /// Returns one world dataset with stats (`GET /api/world/datasets/{id}`).
    fn get_dataset(&self, id: &str) -> Result<WorldDataset>;
    /// Unregisters a world dataset (`DELETE /api/world/datasets/{id}`).
    fn delete_dataset(&self, id: &str) -> Result<()>;
    /// Paginates episodes of a world dataset (`GET /api/world/datasets/{id}/episodes`).
    fn list_episodes(&self, id: &str, q: &WorldEpisodeQuery) -> Result<WorldEpisodePage>;
    /// Returns full metadata and frame URLs of one episode (`GET /api/world/datasets/{id}/episodes/{episode_id}`).
    fn get_episode(&self, id: &str, episode_id: &str) -> Result<WorldEpisodeDetail>;
    /// Renders frame `frame` of an episode as PNG (`GET /api/world/datasets/{id}/episodes/{episode_id}/frames/{i}`).
    fn episode_frame(&self, id: &str, episode_id: &str, frame: u32) -> Result<ImageData>;

    /// Lists world training runs, newest first (`GET /api/world/runs`).
    fn list_runs(&self) -> Result<Vec<WorldRun>>;
    /// Queues and starts a world training run (`POST /api/world/runs`).
    fn create_run(&self, config: WorldTrainConfig) -> Result<WorldRun>;
    /// Returns one world training run (`GET /api/world/runs/{id}`).
    fn get_run(&self, id: &str) -> Result<WorldRun>;
    /// Stops an active world training run (`POST /api/world/runs/{id}/stop`).
    fn stop_run(&self, id: &str) -> Result<WorldRun>;
    /// Deletes a finished world training run (`DELETE /api/world/runs/{id}`).
    fn delete_run(&self, id: &str) -> Result<()>;
    /// Returns step and epoch metrics of a world training run (`GET /api/world/runs/{id}/metrics`).
    fn run_metrics(&self, id: &str) -> Result<WorldRunMetrics>;
    /// Returns validation rollout filmstrip samples (`GET /api/world/runs/{id}/samples`).
    fn run_samples(&self, id: &str, epoch: Option<u32>) -> Result<WorldRunSamples>;
    /// Returns a rendered rollout filmstrip PNG (`GET /api/world/runs/{id}/samples/{sample_id}.png`).
    fn run_sample_png(&self, id: &str, sample_id: &str) -> Result<ImageData>;
    /// Subscribes to a world run's live SSE events (`GET /api/world/runs/{id}/events`).
    fn subscribe_run_sse(&self, id: &str) -> Result<WorldRunSseSubscription>;

    /// Lists trained world models, newest first (`GET /api/world/models`).
    fn list_models(&self) -> Result<Vec<WorldModel>>;
    /// Registers/imports a standalone world model or `world-vae` `.folo` file (`POST /api/world/models`).
    fn register_model(&self, req: RegisterWorldModel) -> Result<WorldModel>;
    /// Returns one world model (`GET /api/world/models/{id}`).
    fn get_model(&self, id: &str) -> Result<WorldModel>;
    /// Evaluates a world model and caches the report (`POST /api/world/models/{id}/eval`).
    fn eval_model(&self, id: &str, req: WorldEvalRequest) -> Result<WorldEvalReport>;
    /// Exports a world model (`POST /api/world/models/{id}/export`).
    fn export_model(&self, id: &str, spec: WorldExportSpec) -> Result<WorldExportResult>;
    /// Opens raw `.folo` weight bytes for streaming download (`GET /api/world/models/{id}/weights`).
    fn model_weights(&self, id: &str) -> Result<Weights>;
    /// Deletes a world model (`DELETE /api/world/models/{id}`).
    fn delete_model(&self, id: &str) -> Result<()>;

    /// Creates an interactive world session (`POST /api/world/sessions`).
    fn create_session(&self, req: CreateWorldSession) -> Result<WorldSession>;
    /// Returns an interactive world session's current state (`GET /api/world/sessions/{id}`).
    fn get_session(&self, id: &str) -> Result<WorldSession>;
    /// Steps an interactive world session (`POST /api/world/sessions/{id}/step`).
    fn step_session(&self, id: &str, req: WorldStepRequest) -> Result<WorldStepResponse>;
    /// Resets an interactive world session (`POST /api/world/sessions/{id}/reset`).
    fn reset_session(&self, id: &str, req: WorldResetRequest) -> Result<WorldSession>;
    /// Runs non-mutating counterfactual branching rollouts (`POST /api/world/sessions/{id}/rollout`).
    fn rollout_session(&self, id: &str, req: WorldRolloutRequest) -> Result<WorldRolloutResponse>;
    /// Serves a cached PNG frame of an interactive world session (`GET /api/world/sessions/{id}/frames/{key}`).
    fn session_frame(&self, id: &str, key: &str) -> Result<ImageData>;
    /// Closes an interactive world session (`DELETE /api/world/sessions/{id}`).
    fn delete_session(&self, id: &str) -> Result<()>;
}

/// Real disk- and engine-backed implementation of [`WorldStore`] rooted under `<data_dir>/world/`.
pub struct Worlds {
    root: PathBuf,
    device: std::sync::RwLock<String>,
    datasets: Arc<WorldDatasets>,
    runs: Arc<WorldRuns>,
    models: Arc<WorldModels>,
    sessions: Arc<WorldSessions>,
    lab: rl::Lab,
}

impl Worlds {
    /// Opens or initializes `<data_dir>/world/{datasets,runs,models}/`.
    pub fn open(data_dir: &std::path::Path) -> Self {
        Self::open_with_cloud(data_dir, None)
    }

    /// Opens `<data_dir>/world/` with an optional cloud control plane for remote GPU world runs.
    pub fn open_with_cloud(data_dir: &std::path::Path, cloud: Option<Arc<crate::cloud::Cloud>>) -> Self {
        let root = data_dir.join("world");
        let datasets = Arc::new(WorldDatasets::open(root.clone()));
        let runs = WorldRuns::open_with_cloud(root.join("runs"), datasets.clone(), cloud);
        let models = Arc::new(WorldModels::open(root.join("models"), datasets.clone(), runs.clone()));
        runs.attach_models(Arc::downgrade(&models));
        let sessions = Arc::new(WorldSessions::new(datasets.clone(), models.clone(), runs.clone()));
        Self {
            root,
            device: std::sync::RwLock::new("auto".into()),
            datasets,
            runs,
            models,
            sessions,
            lab: rl::Lab::default(),
        }
    }

    /// Overrides the default inference/eval device (`auto`, `cpu`, `gpu:<n>`).
    pub fn set_device(&self, device: &str) {
        *crate::util::write_rw(&self.device) = device.to_string();
    }

    /// Test support: trains using compact `WorldScale::TinyTest` weights so CPU tests finish in < 1 s.
    #[doc(hidden)]
    pub fn set_tiny_scale(&self, on: bool) {
        self.runs.set_tiny_scale(on);
    }

    /// Request both cancellations immediately, sharing one graceful shutdown budget.
    pub fn shutdown(&self, wait: Option<Duration>) {
        let start = std::time::Instant::now();
        self.lab.shutdown(None);
        self.runs.shutdown(wait);
        if let Some(wait) = wait {
            self.lab.shutdown(Some(wait.saturating_sub(start.elapsed())));
        }
    }

    /// Root `<data_dir>/world` path.
    pub fn root(&self) -> &std::path::Path {
        &self.root
    }

    fn device(&self) -> String {
        crate::util::read_rw(&self.device).clone()
    }
}

impl WorldStore for Worlds {
    fn start_rl(&self, config: WorldRlConfig) -> Result<WorldRlExperiment> {
        self.lab.start(config)
    }

    fn start_rl_with_id(&self, config: WorldRlConfig, id: &str) -> Result<WorldRlExperiment> {
        self.lab.start_with_id(config, Some(id))
    }

    fn get_rl(&self, id: &str) -> Result<WorldRlExperiment> {
        self.lab.snapshot(id, false)
    }

    fn cancel_rl(&self, id: &str) -> Result<WorldRlExperiment> {
        self.lab.snapshot(id, true)
    }

    fn list_envs(&self) -> Result<Vec<WorldEnvInfo>> {
        Ok(envs::catalog())
    }

    fn list_datasets(&self) -> Result<Vec<WorldDataset>> {
        self.datasets.list()
    }
    fn register_dataset(&self, req: RegisterWorldDataset) -> Result<WorldDataset> {
        self.datasets.register(req)
    }
    fn create_synthetic_dataset(&self, req: SyntheticWorldDataset) -> Result<WorldDataset> {
        self.datasets.create_synthetic(req)
    }
    fn get_dataset(&self, id: &str) -> Result<WorldDataset> {
        self.datasets.get(id)
    }
    fn delete_dataset(&self, id: &str) -> Result<()> {
        self.datasets.delete(id)
    }
    fn list_episodes(&self, id: &str, q: &WorldEpisodeQuery) -> Result<WorldEpisodePage> {
        self.datasets.list_episodes(id, q)
    }
    fn get_episode(&self, id: &str, episode_id: &str) -> Result<WorldEpisodeDetail> {
        self.datasets.get_episode(id, episode_id)
    }
    fn episode_frame(&self, id: &str, episode_id: &str, frame: u32) -> Result<ImageData> {
        self.datasets.episode_frame(id, episode_id, frame)
    }

    fn list_runs(&self) -> Result<Vec<WorldRun>> {
        Ok(self.runs.list())
    }
    fn create_run(&self, config: WorldTrainConfig) -> Result<WorldRun> {
        self.runs.create(config)
    }
    fn get_run(&self, id: &str) -> Result<WorldRun> {
        self.runs.get_run(id)
    }
    fn stop_run(&self, id: &str) -> Result<WorldRun> {
        self.runs.stop(id)
    }
    fn delete_run(&self, id: &str) -> Result<()> {
        self.runs.delete(id)
    }
    fn run_metrics(&self, id: &str) -> Result<WorldRunMetrics> {
        self.runs.metrics(id)
    }
    fn run_samples(&self, id: &str, epoch: Option<u32>) -> Result<WorldRunSamples> {
        self.runs.samples(id, epoch)
    }
    fn run_sample_png(&self, id: &str, sample_id: &str) -> Result<ImageData> {
        self.runs.sample_png(id, sample_id)
    }
    fn subscribe_run_sse(&self, id: &str) -> Result<WorldRunSseSubscription> {
        self.runs.subscribe_sse(id)
    }

    fn list_models(&self) -> Result<Vec<WorldModel>> {
        Ok(self.models.list())
    }
    fn register_model(&self, req: RegisterWorldModel) -> Result<WorldModel> {
        self.models.register(req)
    }
    fn get_model(&self, id: &str) -> Result<WorldModel> {
        self.models.get(id)
    }
    fn eval_model(&self, id: &str, req: WorldEvalRequest) -> Result<WorldEvalReport> {
        self.models.eval(id, req, &self.device())
    }
    fn export_model(&self, id: &str, spec: WorldExportSpec) -> Result<WorldExportResult> {
        self.models.export(id, spec)
    }
    fn model_weights(&self, id: &str) -> Result<Weights> {
        self.models.weights(id)
    }
    fn delete_model(&self, id: &str) -> Result<()> {
        self.models.delete(id)
    }

    fn create_session(&self, req: CreateWorldSession) -> Result<WorldSession> {
        self.sessions.create(req, &self.device())
    }
    fn get_session(&self, id: &str) -> Result<WorldSession> {
        self.sessions.get(id)
    }
    fn step_session(&self, id: &str, req: WorldStepRequest) -> Result<WorldStepResponse> {
        self.sessions.step(id, req)
    }
    fn reset_session(&self, id: &str, req: WorldResetRequest) -> Result<WorldSession> {
        self.sessions.reset(id, req)
    }
    fn rollout_session(&self, id: &str, req: WorldRolloutRequest) -> Result<WorldRolloutResponse> {
        self.sessions.rollout(id, req)
    }
    fn session_frame(&self, id: &str, key: &str) -> Result<ImageData> {
        self.sessions.frame(id, key)
    }
    fn delete_session(&self, id: &str) -> Result<()> {
        self.sessions.delete(id)
    }
}

// --- Shared conversions, validation, rendering, and verified-code error helpers ---

/// Converts a `folo-data` [`ActionSpace`] to wire [`WorldActionSpace`].
pub fn action_space_to_api(space: &ActionSpace) -> WorldActionSpace {
    match space {
        ActionSpace::Discrete { names } => WorldActionSpace::Discrete { names: names.clone() },
        ActionSpace::Continuous { dim, names, low, high } => WorldActionSpace::Continuous {
            dim: *dim as u32,
            names: names.clone(),
            low: low.clone(),
            high: high.clone(),
        },
    }
}

/// Converts a wire [`WorldActionSpace`] back to a `folo-data` [`ActionSpace`].
pub fn action_space_to_data(space: &WorldActionSpace) -> Result<ActionSpace> {
    match space {
        WorldActionSpace::Discrete { names } if !names.is_empty() => {
            Ok(ActionSpace::Discrete { names: names.clone() })
        }
        WorldActionSpace::Continuous { dim, names, low, high } if *dim > 0 => {
            let d = *dim as usize;
            let names =
                if names.len() == d { names.clone() } else { (0..d).map(|i| format!("dim_{i}")).collect() };
            Ok(ActionSpace::Continuous { dim: d, names, low: low.clone(), high: high.clone() })
        }
        _ => Err(err_invalid_config("unsupported or empty action space")),
    }
}

/// Validates `action` against `space` and converts it to a `folo-data` [`Action`].
pub fn validate_action(space: &ActionSpace, action: &WorldAction) -> Result<Action> {
    let data = match action {
        WorldAction::Discrete(i) => Action::Discrete(*i),
        WorldAction::Continuous(v) => Action::Continuous(v.clone()),
    };
    if !space.contains(&data) {
        let msg = match (space, action) {
            (ActionSpace::Discrete { names }, WorldAction::Discrete(i)) => {
                format!("discrete action {i} out of range 0..{}", names.len())
            }
            (ActionSpace::Discrete { .. }, WorldAction::Continuous(_)) => {
                "expected a discrete action index, got a continuous vector".to_string()
            }
            (ActionSpace::Continuous { dim, low, high, .. }, WorldAction::Continuous(v)) => {
                if v.len() != *dim {
                    format!("continuous action length {} does not match expected dim {dim}", v.len())
                } else {
                    format!("continuous action {v:?} outside bounds low={low:?}..high={high:?}")
                }
            }
            (ActionSpace::Continuous { dim, .. }, WorldAction::Discrete(_)) => {
                format!("expected a continuous action vector of length {dim}, got a discrete index")
            }
        };
        return Err(err_invalid_action(msg));
    }
    Ok(data)
}

/// Converts a `folo-data` [`Action`] to wire [`WorldAction`].
pub fn action_to_api(action: &Action) -> WorldAction {
    match action {
        Action::Discrete(i) => WorldAction::Discrete(*i),
        Action::Continuous(v) => WorldAction::Continuous(v.clone()),
    }
}

/// Maps [`WorldScale`] to wire [`WorldArch`] (compact test weights map to `FoloWorldN`).
pub fn scale_to_arch(scale: WorldScale) -> WorldArch {
    scale.to_arch().unwrap_or(WorldArch::FoloWorldN)
}

/// Validates and converts wire [`WorldOdeSolver`] to [`OdeSolver`].
pub fn parse_solver(solver: WorldOdeSolver) -> Result<OdeSolver> {
    OdeSolver::from_api(solver).map_err(|_| {
        err_invalid_config("unknown ODE solver (expected `euler`, `midpoint`, `heun`, or `unipc2`)")
    })
}

/// Encodes an RGB [`Image`] to PNG bytes.
pub fn encode_png(img: &Image) -> Result<Vec<u8>> {
    folo_data::encode(img, folo_data::ImageFormat::Png)
        .map_err(|e| Error::internal(format!("encoding PNG frame: {e}")))
}

/// Renders a two-row ground-truth (top) vs predicted (bottom) filmstrip PNG for rollout samples.
pub fn render_filmstrip_png(gt: &[Image], pred: &[Image]) -> Result<Vec<u8>> {
    let n = gt.len().min(pred.len());
    if n == 0 {
        return Err(Error::internal("filmstrip requires at least one frame pair"));
    }
    let w = gt[0].width as usize;
    let h = gt[0].height as usize;
    let gap = 2usize;
    let out_w = n * w + (n.saturating_sub(1)) * gap;
    let out_h = 2 * h + gap;
    let mut img = Image::new(out_w as u32, out_h as u32, [20, 22, 26]);
    for i in 0..n {
        blit_rgb(&mut img, &gt[i], i * (w + gap), 0);
        blit_rgb(&mut img, &pred[i], i * (w + gap), h + gap);
    }
    encode_png(&img)
}

fn blit_rgb(dst: &mut Image, src: &Image, ox: usize, oy: usize) {
    let dw = dst.width as usize;
    let sw = src.width as usize;
    let sh = src.height as usize;
    for y in 0..sh {
        let dy = oy + y;
        if dy >= dst.height as usize {
            break;
        }
        let copy_w = sw.min(dw.saturating_sub(ox));
        let src_row = &src.data[y * sw * 3..(y * sw + copy_w) * 3];
        let dst_off = (dy * dw + ox) * 3;
        dst.data[dst_off..dst_off + copy_w * 3].copy_from_slice(src_row);
    }
}

/// Map out-of-memory failures to insufficient storage and other failures to internal errors.
pub(crate) fn core_error_status(err: &impl std::fmt::Display, msg: String) -> Error {
    if err.to_string().to_ascii_lowercase().contains("out of memory") {
        Error::new(StatusCode::INSUFFICIENT_STORAGE, "gpu_out_of_memory", msg)
    } else {
        Error::internal(msg)
    }
}

/// Maps a [`WorldError`] to a server [`Error`] using codes in `folo_api::codes::CODES`.
pub fn world_error(err: WorldError) -> Error {
    let msg = folo_api::codes::cap(&err.to_string(), folo_api::codes::MAX_MESSAGE_CHARS);
    match err {
        WorldError::Invalid(_) => err_invalid_config(msg),
        WorldError::Data(d) => crate::index::data_error(d, ""),
        WorldError::Nn(n) => crate::engine::nn_error(n),
        WorldError::Io(_) => Error::io(msg),
        WorldError::Core(c) => core_error_status(&c, msg),
        WorldError::Stopped => Error::new(StatusCode::CONFLICT, "world_run_not_active", msg),
    }
}

/// Converts a `folo_api::Split` to `folo_data::Split`.
pub fn to_data_split(s: Split) -> folo_data::Split {
    match s {
        Split::Train => folo_data::Split::Train,
        Split::Val => folo_data::Split::Val,
        Split::Test => folo_data::Split::Test,
    }
}

/// Converts a `folo_data::Split` to `folo_api::Split`.
pub fn from_data_split(s: folo_data::Split) -> Split {
    match s {
        folo_data::Split::Train => Split::Train,
        folo_data::Split::Val => Split::Val,
        folo_data::Split::Test => Split::Test,
    }
}

macro_rules! world_err_fn {
    ($(#[$m:meta])* $vis:vis fn $name:ident($($arg:ident: $ty:ty),*) => $status:ident, $code:literal, $msg:expr, $hint:expr) => {
        $(#[$m])*
        $vis fn $name($($arg: $ty),*) -> Error {
            Error::new(StatusCode::$status, $code, $msg).hint($hint)
        }
    };
    ($(#[$m:meta])* $vis:vis fn $name:ident($msg:ident) => $code:literal) => {
        $(#[$m])*
        $vis fn $name($msg: impl Into<String>) -> Error {
            Error::new(StatusCode::BAD_REQUEST, $code, $msg)
        }
    };
}

world_err_fn!(/// `404 world_env_not_found`.
    pub fn err_env_not_found(id: &str) => NOT_FOUND, "world_env_not_found",
    format!("world environment '{id}' does not exist"),
    "GET /api/world/envs lists the built-in environments (arena, breakout, drive)");
world_err_fn!(/// `404 world_dataset_not_found`.
    pub fn err_dataset_not_found(id: &str) => NOT_FOUND, "world_dataset_not_found",
    format!("world dataset '{id}' does not exist"),
    "GET /api/world/datasets lists the registered world datasets");
world_err_fn!(/// `404 world_episode_not_found`.
    pub fn err_episode_not_found(dataset_id: &str, episode_id: &str) => NOT_FOUND, "world_episode_not_found",
    format!("episode '{episode_id}' does not exist in world dataset '{dataset_id}'"),
    format!("GET /api/world/datasets/{dataset_id}/episodes lists its episodes"));
world_err_fn!(/// `404 world_run_not_found`.
    pub fn err_run_not_found(id: &str) => NOT_FOUND, "world_run_not_found",
    format!("world run '{id}' does not exist"), "GET /api/world/runs lists the world training runs");
world_err_fn!(/// `404 world_model_not_found`.
    pub fn err_model_not_found(id: &str) => NOT_FOUND, "world_model_not_found",
    format!("world model '{id}' does not exist"), "GET /api/world/models lists the available world models");
world_err_fn!(/// `404 world_session_not_found`.
    pub fn err_session_not_found(id: &str) => NOT_FOUND, "world_session_not_found",
    format!("world session '{id}' does not exist"), "create one with POST /api/world/sessions");
world_err_fn!(/// `409 world_run_active`.
    pub fn err_run_active(id: &str) => CONFLICT, "world_run_active",
    format!("world run '{id}' is still active"), format!("stop it first: POST /api/world/runs/{id}/stop"));
world_err_fn!(/// `409 world_run_not_active`.
    pub fn err_run_not_active(id: &str, status: &str) => CONFLICT, "world_run_not_active",
    format!("world run '{id}' is already {status}"), "nothing to stop: the world run has already finished");
world_err_fn!(/// `409 world_session_limit`.
    pub fn err_session_limit(max: usize) => CONFLICT, "world_session_limit",
    format!("maximum concurrent interactive world sessions ({max}) reached"),
    "close an unused session with DELETE /api/world/sessions/{id}");
world_err_fn!(/// `400 invalid_action`.
    pub fn err_invalid_action(msg) => "invalid_action");
world_err_fn!(/// `400 invalid_config`.
    pub fn err_invalid_config(msg) => "invalid_config");
world_err_fn!(/// `400 unknown_format`.
    pub fn err_unknown_format(msg) => "unknown_format");
world_err_fn!(/// `400 invalid_dataset`.
    pub fn err_invalid_dataset(msg) => "invalid_dataset");

/// Validates a world training config's static field bounds (`400 invalid_config`).
pub fn validate_world_train_config(c: &WorldTrainConfig) -> Result<()> {
    crate::store::check_run_name(&c.name)?;
    if c.arch == WorldArch::Unknown {
        return Err(err_invalid_config(
            "arch: unknown world architecture (expected folo-world-n, folo-world-s, or folo-world-m)",
        ));
    }
    if c.solver == WorldOdeSolver::Unknown {
        return Err(err_invalid_config(
            "solver: unknown ODE solver (expected euler, midpoint, heun, or unipc2)",
        ));
    }
    if matches!(c.optimizer, folo_api::Optimizer::Unknown | folo_api::Optimizer::Sgd) {
        return Err(err_invalid_config("optimizer: world training supports `auto`, `adamw`, or `musgd`"));
    }
    let checks = [
        ((1..=10_000).contains(&c.epochs), "epochs", "must be in 1..=10000"),
        ((1..=1024).contains(&c.batch), "batch", "must be in 1..=1024"),
        (
            (8..=512).contains(&c.imgsz) && c.imgsz.is_multiple_of(8),
            "imgsz",
            "must be a multiple of 8 in 8..=512",
        ),
        ((1..=16).contains(&c.context_frames), "context_frames", "must be in 1..=16"),
        ((1..=64).contains(&c.rollout_horizon), "rollout_horizon", "must be in 1..=64"),
        ((1..=128).contains(&c.denoise_steps), "denoise_steps", "must be in 1..=128"),
        ((1..=64).contains(&c.bptt_steps), "bptt_steps", "must be in 1..=64"),
        (c.lr0.is_finite() && c.lr0 > 0.0 && c.lr0 < 10.0, "lr0", "must be finite and in (0, 10)"),
    ];
    for (ok, field, why) in checks {
        if !ok {
            return Err(err_invalid_config(format!("{field}: {why}")));
        }
    }
    for (name, dim) in [("width", c.width), ("height", c.height)] {
        if let Some(v) = dim
            && (!(8..=512).contains(&v) || !v.is_multiple_of(8))
        {
            return Err(err_invalid_config(format!("{name}: must be a multiple of 8 in 8..=512")));
        }
    }
    if c.memory_channels > 0 {
        let scale = WorldScale::from_arch(c.arch).map_err(world_error)?;
        let groups = scale.spec().groups as u32;
        let m = c.memory_channels;
        let group_align = groups.min(m);
        if !(4..=512).contains(&m) || !m.is_multiple_of(4) || !m.is_multiple_of(group_align) {
            return Err(err_invalid_config(format!(
                "memory_channels: must be 0, 4, or a multiple of {groups} in 4..=512 (got {m})"
            )));
        }
    }
    if let Some(p) = c.self_forcing_prob
        && (!p.is_finite() || !(0.0..=1.0).contains(&p))
    {
        return Err(err_invalid_config("self_forcing_prob: must be finite and in [0, 1]"));
    }
    if let Some(t) = c.terminal_oversample
        && !(1..=64).contains(&t)
    {
        return Err(err_invalid_config("terminal_oversample: must be in 1..=64"));
    }
    if let Some(ref vae_id) = c.vae_id {
        if vae_id.trim().is_empty() {
            return Err(err_invalid_config("vae_id: must not be empty when specified"));
        }
        if c.compute.is_some() {
            return Err(err_invalid_config(
                "vae_id: cloud world training does not yet support uploading a local spatial VAE",
            )
            .hint("omit `compute` to train with a local `vae_id`, or omit `vae_id` for cloud runs"));
        }
    }
    if let Some(ref compute) = c.compute {
        crate::cloud::check_limits(compute)?;
        if compute.swarm_size > 1 {
            return Err(err_invalid_config(
                "compute.swarm_size above 1 is only supported for detector training",
            ));
        }
        if !matches!(c.device.trim().to_ascii_lowercase().as_str(), "" | "auto") {
            return Err(err_invalid_config(format!(
                "device is `{}`, but a cloud world run trains on the device its worker picks",
                c.device
            ))
            .hint("leave `device` out (or set it to auto) when `compute` is set"));
        }
    } else {
        let gpu_ord = c.device.strip_prefix("gpu:").and_then(|n| n.parse::<u32>().ok());
        if c.device != "auto" && c.device != "cpu" && gpu_ord.is_none() {
            return Err(err_invalid_config("device: must be `auto`, `cpu`, or `gpu:<n>`"));
        }
    }
    Ok(())
}

/// Validates that pixel frame size `[w, h]` is divisible by `vae.downsample` and yields a latent grid
/// `(w/ds, h/ds)` with both sides `>= 8` and divisible by `8` (`400 invalid_config`).
pub fn validate_latent_size(size: [u32; 2], vae: &WorldVaeConfig) -> Result<()> {
    let [w, h] = size;
    let ds = vae.downsample as u32;
    if ds == 0 || !w.is_multiple_of(ds) || !h.is_multiple_of(ds) {
        return Err(err_invalid_config(format!(
            "frame size {w}x{h} must be divisible by WorldVae downsample factor {ds}"
        )));
    }
    let (lw, lh) = (w / ds, h / ds);
    if lw < 8 || lh < 8 || !lw.is_multiple_of(8) || !lh.is_multiple_of(8) {
        return Err(err_invalid_config(format!(
            "latent grid {lw}x{lh} (from {w}x{h} / {ds}) must be >= 8 and divisible by 8 in both dimensions"
        )));
    }
    Ok(())
}

/// Default world run name `<dataset>-<arch suffix>`, bounded to `MAX_RUN_NAME_CHARS`.
pub fn default_world_run_name(dataset: &str, arch: WorldArch) -> String {
    let suffix = arch.as_str().trim_start_matches("folo-");
    let room = crate::store::MAX_RUN_NAME_CHARS.saturating_sub(suffix.chars().count() + 1);
    let base: String = dataset.chars().take(room).collect();
    format!("{}-{suffix}", base.trim_end())
}

/// Maximum uncompressed RGB24 frame bytes allowed for one synthetic world dataset (128 MiB).
pub const MAX_SYNTHETIC_WORLD_BYTES: u64 = 128 * 1024 * 1024;

/// Validates a `SyntheticWorldDataset` request (`400 invalid_body` / `404 world_env_not_found`).
pub fn validate_synthetic_world_req(req: &SyntheticWorldDataset) -> Result<&'static str> {
    let bad = |m: String| Error::new(StatusCode::BAD_REQUEST, "invalid_body", m);
    if req.name.trim().is_empty() {
        return Err(bad("name must not be empty".into()));
    }
    if req.name.chars().count() > crate::store::MAX_RUN_NAME_CHARS {
        return Err(bad(format!("name must be at most {} characters", crate::store::MAX_RUN_NAME_CHARS)));
    }
    let env_id = envs::canonical_env(&req.env)?;
    if !(1..=10_000).contains(&req.episodes) {
        return Err(bad("episodes must be in 1..=10000".into()));
    }
    if !(2..=4096).contains(&req.steps) {
        return Err(bad("steps must be in 2..=4096".into()));
    }
    if !(32..=512).contains(&req.resolution) || !req.resolution.is_multiple_of(8) {
        return Err(bad("resolution must be a multiple of 8 in 32..=512".into()));
    }
    if !req.val_fraction.is_finite() || !(0.0..=1.0).contains(&req.val_fraction) {
        return Err(bad("val_fraction must be finite and in 0..=1".into()));
    }
    let frames_per_ep = (req.steps as u64).checked_add(1);
    let frame_bytes =
        (req.resolution as u64).checked_mul(req.resolution as u64).and_then(|px| px.checked_mul(3));
    let total_bytes = frames_per_ep
        .and_then(|f| f.checked_mul(req.episodes as u64))
        .and_then(|f| frame_bytes.and_then(|b| f.checked_mul(b)));
    if total_bytes.is_none_or(|b| b > MAX_SYNTHETIC_WORLD_BYTES) {
        return Err(bad(format!(
            "synthetic world dataset exceeds the {} MiB uncompressed budget",
            MAX_SYNTHETIC_WORLD_BYTES / (1024 * 1024)
        ))
        .hint(
            "reduce episodes, steps, or resolution so episodes * (steps + 1) * resolution^2 * 3 <= 128 MiB",
        ));
    }
    Ok(env_id)
}

pub(crate) fn check_guard(path: &Path) -> Result<()> {
    folo_data::guard::check(path)
        .map_err(|e| Error::new(StatusCode::FORBIDDEN, "path_outside_data_dir", e.to_string()))
}

pub(crate) fn invalid_weights_err(msg: impl Into<String>) -> Error {
    Error::new(StatusCode::UNPROCESSABLE_ENTITY, "invalid_weights", msg)
}

pub(crate) fn parse_vae_id_opt(raw: Option<&str>) -> Result<Option<String>> {
    match raw {
        Some(r) => {
            let trimmed = r.trim();
            if trimmed.is_empty() {
                Err(err_invalid_config("vae_id: must not be empty when specified"))
            } else {
                Ok(Some(trimmed.to_string()))
            }
        }
        None => Ok(None),
    }
}

pub(crate) fn empty_split_eval_err(target_split: Split, has_train: bool) -> Error {
    let name = match target_split {
        Split::Train => "train",
        Split::Val => "val",
        Split::Test => "test",
    };
    let err = err_invalid_dataset(format!("split '{name}' has no episodes to evaluate"));
    if target_split == Split::Val && has_train {
        err.hint("pass `\"split\": \"train\"` to evaluate on the training split")
    } else {
        err
    }
}

pub(crate) fn read_model_bytes(path: &Path, id: &str) -> Result<Vec<u8>> {
    std::fs::read(path).map_err(|e| {
        if e.kind() == std::io::ErrorKind::NotFound {
            err_model_not_found(id)
        } else {
            Error::io(format!("reading {}: {e}", path.display()))
        }
    })
}

pub(crate) fn open_regular_file(src: &Path) -> Result<std::fs::File> {
    let file = std::fs::File::open(src).map_err(|e| {
        if e.kind() == std::io::ErrorKind::NotFound
            || (e.kind() == std::io::ErrorKind::PermissionDenied
                && std::fs::metadata(src).is_ok_and(|m| m.is_dir()))
        {
            Error::new(
                StatusCode::NOT_FOUND,
                "path_not_found",
                format!("weights file '{}' does not exist", src.display()),
            )
        } else {
            Error::io(format!("opening {}: {e}", src.display()))
        }
    })?;
    let meta = file.metadata().map_err(|e| Error::io(format!("stat {}: {e}", src.display())))?;
    if !meta.is_file() {
        return Err(Error::new(
            StatusCode::NOT_FOUND,
            "path_not_found",
            format!("weights file '{}' is not a regular file", src.display()),
        ));
    }
    Ok(file)
}

pub(crate) fn fallback_action_space(cfg: &WorldActionConfig) -> WorldActionSpace {
    match *cfg {
        WorldActionConfig::Discrete { num_actions } => {
            WorldActionSpace::Discrete { names: (0..num_actions).map(|i| format!("action_{i}")).collect() }
        }
        WorldActionConfig::Continuous { dim } => WorldActionSpace::Continuous {
            dim: dim as u32,
            names: (0..dim).map(|i| format!("dim_{i}")).collect(),
            low: vec![-1.0; dim],
            high: vec![1.0; dim],
        },
    }
}
