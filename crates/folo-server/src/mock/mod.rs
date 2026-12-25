//! `MockStore`: deterministic, realistic data for UI work before (or without) the engine.
//!
//! Three procedural datasets, six models, six finished runs (one stopped, one failed) with full metric histories,
//! and one live run that advances in real time (100 epochs in ~10 minutes, then it loops). Runs created through the
//! API are simulated the same way. Datasets registered from disk are scanned for real.
//!
//! Files: `mod.rs` (`MockStore`, [`MockTensorCores`], and [`Store`] impl), `seed` (catalog seeding, throughput
//! table, benchmark probe, and run estimates), `datasets` (procedural scenes and disk datasets), `models` (fake
//! detections, evaluation, validation, and generated `.folo` weights), `cloud` ([`MockCloud`] and [`SimCloud`]),
//! `runs` (simulated run lifecycle, clock, queue, and SSE ticker), `curve` (metric curves and run unit tests),
//! `rl` (mock RL store, procedural environments, and simulated RL runs), and `world` (mock world-model store,
//! simulated runs, and interactive sessions).

mod cloud;
mod curve;
mod datasets;
mod models;
mod rl;
mod runs;
mod seed;
mod world;

use std::sync::{Arc, Mutex, RwLock};
use std::time::Instant;

use axum::http::StatusCode;
use folo_api::{
    AmpSupport, BenchmarkReport, BenchmarkRequest, Capabilities, CliCommand, CloudConnection, CloudInstance,
    CloudOffer, CloudOfferList, CloudProvider, ConnectCloud, Dataset, ExportResult, ExportSpec, GpuBackend,
    GpuInfo, ImagePage, InferenceProfileReport, InferenceProfileRequest, IssuePage, LogLevel, Model,
    ModelEval, Optimizer, PredictResponse, RegisterDataset, Run, RunEstimate, RunLogs, RunMetrics,
    RunSamples, RunStatus, Sample, SyntheticDataset, TensorCoreSupport, ThroughputTable, TrainConfig,
    ValReport, ValRequest,
};

use crate::error::{Error, Result};
use crate::store::{
    self as st, AutoBatchOptions, DynamicAxes, ImageData, ImageQuery, IssueQuery, LogsQuery, MetricsQuery,
    PredictInput, QueueMove, RunOptions, RunSseSubscription, Store, Subscription, ValDiagConfig,
    ValDiagnostics, ValExtended, Weights, WeightsFormat,
};
use crate::util::{fnv1a, mix64, noise, rfc3339, unique_id, unix_now};
use cloud::SimCloud;
use datasets::DatasetEntry;
use models::{StaticModel, fake_detections};
use runs::{LiveClock, SimRun, Timeline, move_waiting, reschedule};

pub use cloud::{ENV_MOCK_CLOUD, MockCloud, PHASE_S};
pub use runs::TICK;

const DEVICE: &str = "NVIDIA GeForce RTX 4080 SUPER (vulkan)";
const MOCK_GPU: &str = "NVIDIA GeForce RTX 4080 SUPER";
const LIVE_RUN: &str = "run_3c02";
const CLOUD_RUN: &str = "run_3c01";

/// The mock store. See the module docs.
pub struct MockStore {
    datasets: RwLock<Vec<Arc<DatasetEntry>>>,
    retired: RwLock<Vec<(Option<std::path::PathBuf>, folo_api::DatasetFormat, String)>>,
    models: RwLock<Vec<StaticModel>>,
    runs: RwLock<Vec<(Arc<SimRun>, Arc<DatasetEntry>)>>,
    queue: Mutex<Vec<Arc<SimRun>>>,
    weights: models::MockWeights,
    tensor_cores: MockTensorCores,
    throughput: crate::throughput::Throughput,
    cloud: MockCloud,
    connections: RwLock<Vec<CloudConnection>>,
    worlds: world::MockWorlds,
    rl: rl::MockRl,
}

/// Environment variable that picks the mock GPU's tensor-core state ([`MockTensorCores`]): `on`, `off`, or `none`.
pub const ENV_MOCK_TENSOR_CORES: &str = "FOLO_MOCK_TENSOR_CORES";

/// The mock GPU's tensor cores, as `/api/system`'s `capabilities` reports them.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum MockTensorCores {
    /// Vulkan with `--tensor-cores`: tensor cores and `amp` available.
    #[default]
    On,
    /// Vulkan without `--tensor-cores`: available but not enabled, so no `amp`.
    Off,
    /// DX12 without cooperative matrices: neither tensor cores nor `amp`.
    None,
}

impl MockTensorCores {
    /// [`ENV_MOCK_TENSOR_CORES`], or [`MockTensorCores::On`] when unset or unrecognised.
    pub fn from_env() -> Self {
        Self::parse(&std::env::var(ENV_MOCK_TENSOR_CORES).unwrap_or_default())
    }

    /// Parses an [`ENV_MOCK_TENSOR_CORES`] value (case-insensitive).
    pub fn parse(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "off" => Self::Off,
            "none" | "0" | "false" | "no" => Self::None,
            _ => Self::On,
        }
    }

    fn backend(self) -> GpuBackend {
        if self == Self::None { GpuBackend::Dx12 } else { GpuBackend::Vulkan }
    }

    pub(super) fn capabilities(self) -> Capabilities {
        let reason = match self {
            Self::On => None,
            Self::Off => Some(folo_gpu::context::TENSOR_CORES_NOT_REQUESTED.to_string()),
            Self::None => Some(format!("off: {MOCK_GPU} (Dx12) has no cooperative matrices in wgpu")),
        };
        let amp = match &reason {
            None => AmpSupport { available: true, reason: None },
            Some(s) => AmpSupport {
                available: false,
                reason: Some(
                    folo_vision::train::amp_not_supported(&format!("gpu:0 has tensor cores {s}")).to_string(),
                ),
            },
        };
        Capabilities {
            device: "gpu:0".into(),
            shader_f16: true,
            tensor_cores: TensorCoreSupport {
                available: self != Self::None,
                enabled: reason.is_none(),
                reason,
            },
            amp,
        }
    }
}

struct PreparedRun {
    config: TrainConfig,
    options: RunOptions,
    ds: Arc<DatasetEntry>,
    offer: Option<CloudOffer>,
    weights_v2: Option<folo_api::ModelV2Config>,
}

pub(super) fn mock_weights(id: &str) -> String {
    if folo_api::weights::find(id).is_some() { id.into() } else { format!("~/.folo/models/{id}.folo") }
}
pub(super) fn r2(v: f64) -> f64 {
    (v * 100.0).round() / 100.0
}
pub(super) fn steps_per_epoch(train: u64, batch: u32) -> u64 {
    train.div_ceil(batch.max(1) as u64).max(1)
}
pub(super) fn model_bytes(params: u64, f16: bool) -> u64 {
    params * if f16 { 2 } else { 4 } + 18_432
}
pub(super) fn quality_of(model: &Model) -> f32 {
    model.metrics.map_or(0.5, |m| m.map50)
}
pub(super) fn invalid_config(msg: impl Into<String>) -> Error {
    Error::new(StatusCode::BAD_REQUEST, "invalid_config", msg)
}
pub(super) fn run_device(offer: Option<&CloudOffer>, dev: &str) -> String {
    match (offer, dev) {
        (Some(o), _) => format!("NVIDIA GeForce {} (vulkan)", o.gpu),
        (None, "cpu") => "CPU".into(),
        _ => DEVICE.into(),
    }
}
pub(super) fn train_cli(
    config: &TrainConfig,
    meta: &Dataset,
    arch: Option<&str>,
    ab: AutoBatchOptions,
) -> CliCommand {
    let w = config.weights.as_deref().map(mock_weights);
    let cli = crate::cli::train_command(config, &meta.path, meta.format, w.as_deref());
    crate::cli::with_auto_batch(crate::cli::with_arch(cli, arch), config, ab.enabled.then_some(ab))
}

impl Default for MockStore {
    fn default() -> Self {
        Self::new()
    }
}

impl MockStore {
    /// The tensor-core state `/api/system`'s `capabilities` reports (default: [`MockTensorCores::from_env`]).
    pub fn with_tensor_cores(mut self, tensor_cores: MockTensorCores) -> Self {
        self.tensor_cores = tensor_cores;
        self
    }

    /// `(subscribers, ticker running)` of a run's event hub. For tests that check streams do not leak.
    #[doc(hidden)]
    pub fn hub_state(&self, id: &str) -> (usize, bool) {
        self.run(id).unwrap().0.hub_state()
    }

    /// Lets `d` pass at once for every live run (test support).
    #[doc(hidden)]
    pub fn pass_time(&self, d: std::time::Duration) {
        for run in self.all_runs() {
            run.pass_time(d);
        }
    }

    fn all_runs(&self) -> Vec<Arc<SimRun>> {
        self.runs.read().unwrap().iter().map(|(r, _)| Arc::clone(r)).collect()
    }

    fn user_runs(&self) -> Vec<(Arc<SimRun>, Arc<DatasetEntry>)> {
        self.runs.read().unwrap().iter().filter(|r| r.0.user).cloned().collect()
    }

    fn run(&self, id: &str) -> Result<(Arc<SimRun>, Arc<DatasetEntry>)> {
        self.runs
            .read()
            .unwrap()
            .iter()
            .find(|r| r.0.id == id)
            .cloned()
            .ok_or_else(|| Error::not_found("run", id))
    }

    fn active_user_run(&self) -> Option<String> {
        self.all_runs()
            .into_iter()
            .find(|r| r.id != LIVE_RUN && r.snap().status.is_active())
            .map(|r| r.config.name.clone())
    }

    fn validate(&self, c: &TrainConfig) -> Result<()> {
        let gpu_ord = c.device.strip_prefix("gpu:").and_then(|n| n.parse::<u32>().ok());
        for (ok, f, why) in [
            ((1..=10_000).contains(&c.epochs), "epochs", "must be in 1..=10000"),
            ((1..=1024).contains(&c.batch), "batch", "must be in 1..=1024"),
            (
                (32..=4096).contains(&c.imgsz) && c.imgsz.is_multiple_of(32),
                "imgsz",
                "must be a multiple of 32 in 32..=4096",
            ),
            (c.lr0.is_finite() && c.lr0 > 0.0 && c.lr0 < 10.0, "lr0", "must be in (0, 10)"),
            (c.lrf.is_none_or(|v| v.is_finite() && v > 0.0 && v <= 1.0), "lrf", "must be in (0, 1]"),
            (
                c.warmup_epochs.is_none_or(|v| v.is_finite() && v >= 0.0),
                "warmup_epochs",
                "must be a finite number >= 0",
            ),
            (
                c.optimizer != Optimizer::Unknown,
                "optimizer",
                "unknown value (this build knows auto, sgd, adamw and musgd)",
            ),
            (
                c.device == "auto" || c.device == "cpu" || gpu_ord.is_some(),
                "device",
                "must be auto, cpu or gpu:<n>",
            ),
        ] {
            if !ok {
                return Err(invalid_config(format!("{f}: {why}")));
            }
        }
        if c.compute.is_none()
            && let Some(n) = gpu_ord
            && n != 0
        {
            return Err(Error::new(
                StatusCode::NOT_FOUND,
                "device_not_found",
                format!("gpu:{n} does not exist (this mock server has only gpu:0)"),
            )
            .hint("use auto, cpu or gpu:0"));
        }
        folo_vision::TrainConfig::from_api(c)
            .and_then(|v| {
                v.augment.validate().map_err(|e| folo_vision::Error::Config(format!("augment: {e}")))
            })
            .map_err(crate::engine::engine_error)?;
        if let Some(w) = &c.weights {
            self.get_model(w)?;
        }
        Ok(())
    }

    fn check_amp(&self, c: &TrainConfig) -> Result<()> {
        if c.compute.is_some() || !c.amp || (c.device != "cpu" && self.tensor_cores == MockTensorCores::On) {
            return Ok(());
        }
        let why = if c.device == "cpu" {
            "the run is on the CPU".to_string()
        } else {
            format!(
                "gpu:0 has tensor cores {}",
                self.tensor_cores.capabilities().tensor_cores.reason.unwrap_or_default()
            )
        };
        Err(crate::engine::engine_error(folo_vision::train::amp_not_supported(&why)))
    }

    fn prepare_run(
        &self,
        mut config: TrainConfig,
        mut options: RunOptions,
        for_create: bool,
    ) -> Result<PreparedRun> {
        st::check_auto_batch_options(&options.auto_batch)?;
        if let Some(parsed) = st::check_arch_override(options.arch.as_deref())? {
            config.arch = parsed;
            if !options.arch.as_deref().is_some_and(|a| a.starts_with("folo2-")) {
                options.arch = None;
            }
        }
        if options.auto_batch.enabled && config.compute.is_some() {
            return Err(invalid_config(
                "auto_batch is not supported for cloud runs yet (pass an explicit integer `batch` for cloud compute)",
            ));
        }
        let ds = self.dataset(&config.dataset_id)?;
        if for_create {
            st::check_run_name(&config.name)?;
        }
        self.validate(&config)?;
        let mut weights_v2 = None;
        if let Some(w) = &config.weights {
            let (m, w_arch) = self.model_with_arch(w)?;
            config.arch = m.arch;
            options.arch = w_arch.starts_with("folo2-").then_some(w_arch);
            weights_v2 = m.v2;
        }
        let check_nonempty = || {
            let m = ds.meta();
            if m.classes.is_empty() || m.splits.train == 0 {
                return Err(invalid_config(format!(
                    "dataset_id: '{}' has no classes or no training images",
                    m.id
                )));
            }
            Ok(())
        };
        if !for_create {
            check_nonempty()?;
        }
        let offer = config.compute.as_ref().map(|c| self.cloud_offer(&config, c)).transpose()?;
        self.check_amp(&config)?;
        if for_create {
            check_nonempty()?;
        }
        Ok(PreparedRun { config, options, ds, offer, weights_v2 })
    }

    fn create_run_inner(&self, config: TrainConfig, options: RunOptions) -> Result<Run> {
        let PreparedRun { mut config, options, ds, offer, weights_v2 } =
            self.prepare_run(config, options, true)?;
        let meta = ds.meta();
        if config.name.trim().is_empty() {
            config.name = st::default_run_name_for_arch(
                &meta.name,
                st::effective_arch(config.arch, options.arch.as_deref()),
            );
        }
        let mut models_taken: std::collections::HashSet<String> =
            self.models.read().unwrap().iter().map(|m| m.model.id.clone()).collect();
        let mut runs = self.runs.write().unwrap();
        models_taken.extend(runs.iter().filter_map(|r| r.0.model_id.clone()));
        let id = unique_id("run", fnv1a(config.name.as_bytes()) ^ unix_now().to_bits(), |id| {
            runs.iter().any(|r| r.0.id == id)
        });
        let model_id = unique_id("m", fnv1a(id.as_bytes()), |m| models_taken.contains(m));
        let quality = 0.45 + 0.4 * (fnv1a(meta.id.as_bytes()) % 100) as f32 / 100.0;
        let device = run_device(offer.as_ref(), &config.device);
        let clock = match offer {
            Some(_) => LiveClock::new(6.0, 3.0 * PHASE_S, 0.0, false, 0.0).with_tail(2.0 * PHASE_S),
            None => LiveClock::new(6.0, 2.0, 0.0, false, 0.0),
        };
        let cloud = offer.zip(config.compute.clone()).map(|(o, c)| {
            let provider = self
                .connection(&c.connection_id)
                .map(|conn| conn.provider)
                .unwrap_or_else(|_| "runpod".into());
            SimCloud::new(&id, &c.connection_id, &provider, o, c.max_hours)
        });
        let local = cloud.is_none();
        let seed = fnv1a(id.as_bytes());
        let run = Arc::new(
            SimRun::for_dataset(
                id,
                config,
                meta,
                (seed, quality),
                device,
                Some(model_id),
                (true, Timeline::Live(Mutex::new(clock)), options, cloud),
            )
            .with_v2(weights_v2),
        );
        runs.push((Arc::clone(&run), Arc::clone(&ds)));
        drop(runs);
        if local {
            let mut queue = self.queue.lock().unwrap();
            queue.push(Arc::clone(&run));
            reschedule(&queue, Instant::now());
        }
        Ok(run.to_api())
    }
}

impl Store for MockStore {
    fn is_mock(&self) -> bool {
        true
    }
    fn capabilities(&self) -> Option<Capabilities> {
        Some(self.tensor_cores.capabilities())
    }
    fn features(&self) -> &'static [&'static str] {
        if self.cloud == MockCloud::Off {
            &[folo_api::FEATURE_RUN_CURSORS, folo_api::FEATURE_WORLD_MODELS]
        } else {
            &[
                folo_api::FEATURE_RUN_CURSORS,
                folo_api::FEATURE_CLOUD,
                folo_api::FEATURE_COLAB_SWARM,
                folo_api::FEATURE_WORLD_MODELS,
            ]
        }
    }
    fn gpus(&self) -> Vec<GpuInfo> {
        let busy = self.all_runs().iter().any(|r| r.snap().status == RunStatus::Running);
        let t = unix_now() as u64;
        let util = if busy { 0.9 + 0.06 * noise(&[t, 1]) } else { 0.03 + 0.02 * noise(&[t, 2]).abs() };
        vec![GpuInfo {
            ordinal: 0,
            name: MOCK_GPU.into(),
            backend: self.tensor_cores.backend(),
            memory_bytes: 17_171_480_576,
            util: Some(r2(util as f64) as f32),
        }]
    }
    fn throughput(&self) -> Result<ThroughputTable> {
        Ok(self.throughput.table(&seed::gpu(), &[seed::gpu(), seed::cpu()]))
    }
    fn estimate_run(&self, c: TrainConfig) -> Result<RunEstimate> {
        self.estimate_run_impl(c, RunOptions::default())
    }
    fn estimate_run_with_auto_batch(
        &self,
        c: TrainConfig,
        auto_batch: AutoBatchOptions,
    ) -> Result<RunEstimate> {
        self.estimate_run_impl(c, RunOptions { auto_batch, ..RunOptions::default() })
    }
    fn estimate_run_with_options(&self, c: TrainConfig, o: RunOptions) -> Result<RunEstimate> {
        self.estimate_run_impl(c, o)
    }
    fn benchmark(&self, req: BenchmarkRequest) -> Result<BenchmarkReport> {
        self.benchmark_impl(req)
    }
    fn list_datasets(&self) -> Result<Vec<Dataset>> {
        Ok(self.datasets.read().unwrap().iter().map(|d| d.meta().clone()).collect())
    }
    fn register_dataset(&self, req: RegisterDataset) -> Result<Dataset> {
        self.register_dataset_impl(req)
    }
    fn create_synthetic(&self, req: SyntheticDataset) -> Result<Dataset> {
        self.create_synthetic_impl(req)
    }
    fn get_dataset(&self, id: &str) -> Result<Dataset> {
        Ok(self.dataset(id)?.with_stats())
    }
    fn list_images(&self, id: &str, q: &ImageQuery) -> Result<ImagePage> {
        Ok(self.dataset(id)?.list_images(q))
    }
    fn list_issues(&self, id: &str, q: &IssueQuery) -> Result<IssuePage> {
        Ok(self.dataset(id)?.list_issues(q))
    }
    fn image(&self, id: &str, image_id: &str, thumb: Option<u32>) -> Result<ImageData> {
        self.dataset(id)?.image(image_id, thumb)
    }
    fn delete_dataset_files(&self, id: &str) -> Result<()> {
        self.delete_dataset_files_impl(id)
    }
    fn delete_dataset(&self, id: &str) -> Result<()> {
        self.delete_dataset_impl(id)
    }
    fn list_models(&self) -> Result<Vec<Model>> {
        Ok(self.all_models_with_arch().into_iter().map(|(m, _)| m).collect())
    }
    fn list_models_with_arch(&self) -> Result<Vec<(Model, String)>> {
        Ok(self.all_models_with_arch())
    }
    fn get_model(&self, id: &str) -> Result<Model> {
        Ok(self.model_with_arch(id)?.0)
    }
    fn model_arch(&self, id: &str) -> Result<String> {
        Ok(self.model_with_arch(id)?.1)
    }
    fn get_model_with_arch(&self, id: &str) -> Result<(Model, String)> {
        self.model_with_arch(id)
    }
    fn model_eval(&self, id: &str) -> Result<ModelEval> {
        self.model_eval_impl(id)
    }
    fn export_model(&self, id: &str, spec: ExportSpec) -> Result<ExportResult> {
        self.export_model_impl(id, spec, DynamicAxes::from_dynamic(spec.onnx.dynamic))
    }
    fn export_model_with_axes(&self, id: &str, spec: ExportSpec, axes: DynamicAxes) -> Result<ExportResult> {
        self.export_model_impl(id, spec, axes)
    }
    fn model_weights(&self, id: &str, format: WeightsFormat) -> Result<Weights> {
        let (model, arch_name) = self.model_with_arch(id)?;
        self.weights.get(&model, &arch_name, format)
    }
    fn list_runs(&self) -> Result<Vec<Run>> {
        let mut runs: Vec<Run> = self.all_runs().into_iter().map(|r| r.to_api()).collect();
        runs.sort_by(|a, b| b.created.cmp(&a.created).then(b.id.cmp(&a.id)));
        Ok(runs)
    }
    fn create_run(&self, c: TrainConfig) -> Result<Run> {
        self.create_run_inner(c, RunOptions::default())
    }
    fn create_run_with_auto_batch(&self, c: TrainConfig, auto_batch: AutoBatchOptions) -> Result<Run> {
        self.create_run_with_options(c, RunOptions { auto_batch, ..RunOptions::default() })
    }
    fn create_run_with_options(&self, config: TrainConfig, options: RunOptions) -> Result<Run> {
        st::check_auto_batch_options(&options.auto_batch)?;
        st::check_max_preempt_retries(options.max_preempt_retries, config.compute.is_some())?;
        if options.max_preempt_retries.is_some() {
            return Err(Error::not_implemented("per-run cloud preemption retries"));
        }
        self.create_run_inner(config, options)
    }
    fn get_run(&self, id: &str) -> Result<Run> {
        Ok(self.run(id)?.0.to_api())
    }
    fn run_cli(&self, id: &str) -> Result<CliCommand> {
        let (run, ds) = self.run(id)?;
        crate::cli::check_optimizer(&run.config)?;
        let cmd = train_cli(&run.config, ds.meta(), run.arch_override.as_deref(), run.auto_batch);
        crate::cli::with_swarm_options(cmd, &run.config, run.arch_override.as_deref(), None)
    }
    fn stop_run(&self, id: &str) -> Result<Run> {
        let (run, _) = self.run(id)?;
        if !run.stop() {
            let status = serde_json::to_value(run.to_api().status).unwrap();
            return Err(Error::run_not_active(id, status.as_str().unwrap_or("")));
        }
        reschedule(&self.queue.lock().unwrap(), Instant::now());
        Ok(run.to_api())
    }
    fn move_run(&self, id: &str, mv: QueueMove) -> Result<Run> {
        let (run, _) = self.run(id)?;
        if let Some((from, to, waiting)) = move_waiting(&mut self.queue.lock().unwrap(), id, mv) {
            let (after, place) = (run.to_api(), format!("{} of {waiting}", to + 1));
            let msg = match mv {
                QueueMove::Start if after.status == RunStatus::Running => {
                    "start requested: starting now".into()
                }
                QueueMove::Start => format!(
                    "start requested: moved to the front ({place}); it starts when the active run ends"
                ),
                _ if from == to => format!("queue position unchanged ({place})"),
                _ => format!("moved in the queue to position {place}"),
            };
            run.note(LogLevel::Info, msg);
            return Ok(after);
        }
        let what = match run.to_api().status {
            RunStatus::Queued => "is not in the training queue".into(),
            s => format!("is {}", serde_json::to_value(s).unwrap().as_str().unwrap_or("finished")),
        };
        Err(Error::conflict("run_not_queued", format!("run '{id}' {what}, not waiting in the queue"))
            .hint("only runs waiting in the queue (with a queue_position) can be moved"))
    }
    fn delete_run(&self, id: &str) -> Result<()> {
        let (run, _) = self.run(id)?;
        let api = run.to_api();
        let never_started =
            api.status == RunStatus::Queued && api.started.is_none() && api.config.compute.is_none();
        if run.is_active() && !never_started {
            return Err(Error::conflict("run_active", format!("run '{id}' is still active"))
                .hint(format!("stop it first: POST /api/runs/{id}/stop")));
        }
        run.delete();
        self.runs.write().unwrap().retain(|r| r.0.id != id);
        let mut queue = self.queue.lock().unwrap();
        queue.retain(|r| r.id != id);
        reschedule(&queue, Instant::now());
        Ok(())
    }
    fn run_metrics(&self, id: &str, q: &MetricsQuery) -> Result<RunMetrics> {
        Ok(q.select(self.run(id)?.0.metrics()))
    }
    fn run_samples(&self, id: &str, epoch: Option<u32>) -> Result<RunSamples> {
        let (run, ds) = self.run(id)?;
        let done = run.epochs_done(&run.snap());
        let epoch = epoch.unwrap_or(done);
        if epoch == 0 || epoch > done {
            return Err(Error::new(
                StatusCode::NOT_FOUND,
                "epoch_not_available",
                format!("run '{id}' has no validation results for epoch {epoch} (finished epochs: {done})"),
            ));
        }
        let quality = run.curve.val(epoch).map50;
        let samples = ds
            .sample_ids(16)
            .into_iter()
            .filter_map(|image_id| {
                let (w, h, truth) = ds.truth(&image_id).ok()?;
                let seed = mix64(fnv1a(run.id.as_bytes()) ^ epoch as u64) ^ fnv1a(image_id.as_bytes());
                let pred = fake_detections(&truth, w, h, &run.classes, quality, seed)
                    .into_iter()
                    .filter(|b| b.score >= 0.25)
                    .collect();
                Some(Sample { image_id, dataset_id: ds.meta().id.clone(), width: w, height: h, truth, pred })
            })
            .collect();
        Ok(RunSamples { epoch, samples })
    }
    fn run_logs(&self, id: &str, q: &LogsQuery) -> Result<RunLogs> {
        Ok(q.select(self.run(id)?.0.logs()))
    }
    fn subscribe(&self, id: &str) -> Result<Subscription> {
        Ok(self.run(id)?.0.subscribe())
    }
    fn subscribe_sse(&self, id: &str) -> Result<RunSseSubscription> {
        Ok(self.run(id)?.0.subscribe_sse())
    }
    fn predict(&self, input: PredictInput) -> Result<PredictResponse> {
        let spec = st::InferenceSpec::legacy_predict(&input, st::PredictPostproc::default());
        self.predict_impl(input, spec)
    }
    fn predict_with_postproc(
        &self,
        input: PredictInput,
        postproc: st::PredictPostproc,
    ) -> Result<PredictResponse> {
        st::check_predict_postproc(&postproc)?;
        let spec = st::InferenceSpec::legacy_predict(&input, postproc);
        self.predict_impl(input, spec)
    }
    fn predict_with_spec(&self, input: PredictInput, spec: st::InferenceSpec) -> Result<PredictResponse> {
        self.predict_impl(input, spec)
    }
    fn profile_model(&self, id: &str, req: InferenceProfileRequest) -> Result<InferenceProfileReport> {
        self.profile_model_impl(id, req)
    }
    fn cloud_providers(&self) -> Result<Vec<CloudProvider>> {
        self.providers()
    }
    fn cloud_connections(&self) -> Result<Vec<CloudConnection>> {
        self.providers()?;
        Ok(self.connections.read().unwrap().clone())
    }
    fn connect_cloud(&self, req: ConnectCloud) -> Result<CloudConnection> {
        self.connect_cloud_impl(req)
    }
    fn check_cloud(&self, id: &str) -> Result<CloudConnection> {
        self.check_cloud_impl(id)
    }
    fn disconnect_cloud(&self, id: &str) -> Result<()> {
        self.disconnect_cloud_impl(id)
    }
    fn cloud_offers(&self, id: &str, _refresh: bool) -> Result<CloudOfferList> {
        Ok(CloudOfferList { offers: Self::offers_of(&self.connection(id)?), fetched: rfc3339(unix_now()) })
    }
    fn cloud_instances(&self) -> Result<Vec<CloudInstance>> {
        self.providers()?;
        Ok(self.instances())
    }
    fn terminate_instance(&self, id: &str) -> Result<CloudInstance> {
        self.terminate_instance_impl(id)
    }
    fn val(&self, req: ValRequest) -> Result<ValReport> {
        let spec = st::InferenceSpec::legacy_val(&req);
        models::val_with_spec(self, req, None, spec).map(|v| v.report)
    }
    fn val_with_diagnostics(
        &self,
        req: ValRequest,
        diag: Option<ValDiagConfig>,
    ) -> Result<(ValReport, Option<ValDiagnostics>)> {
        let spec = st::InferenceSpec::legacy_val(&req);
        models::val_with_spec(self, req, diag, spec).map(|v| (v.report, v.diagnostics))
    }
    fn val_extended(&self, req: ValRequest, diag: Option<ValDiagConfig>) -> Result<ValExtended> {
        let spec = st::InferenceSpec::legacy_val(&req);
        models::val_with_spec(self, req, diag, spec)
    }
    fn val_with_spec(
        &self,
        req: ValRequest,
        diag: Option<ValDiagConfig>,
        spec: st::InferenceSpec,
    ) -> Result<ValExtended> {
        models::val_with_spec(self, req, diag, spec)
    }
    fn dataset_root(&self, id: &str) -> Result<Option<std::path::PathBuf>> {
        Ok(match &*self.dataset(id)? {
            DatasetEntry::Disk(_, idx, _) => Some(idx.root.clone()),
            DatasetEntry::Proc(_) => None,
        })
    }
    fn worlds(&self) -> Result<&dyn crate::world::WorldStore> {
        Ok(&self.worlds)
    }
    fn rl(&self) -> Result<&dyn crate::rl::RlStore> {
        Ok(&self.rl)
    }
}
