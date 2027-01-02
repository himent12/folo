//! The [`Store`] trait backing HTTP handlers and MCP tools (`MockStore`, `RealStore`, `HttpStore`).

use std::path::{Path, PathBuf};
use std::sync::Arc;

use axum::body::Bytes;
use axum::http::StatusCode;
use folo_api::{
    BenchmarkReport, BenchmarkRequest, Capabilities, CliCommand, CloudConnection, CloudInstance,
    CloudOfferList, CloudProvider, ConnectCloud, CreateUpload, Dataset, DatasetFormat, ExportResult,
    ExportSpec, GpuInfo, GpuPool, InferenceProfileReport, InferenceProfileRequest, LabelDatasetRequest,
    LogLine, Model, ModelEval, PredictResponse, RegisterDataset, Run, RunEstimate, RunEvent, RunLogs,
    RunMetrics, RunSamples, Split, StatusEvent, SyntheticDataset, ThroughputTable, TrainConfig, Upload,
    UploadCreated, Uploaded, ValReport, ValRequest,
};
use tokio::sync::broadcast;

use crate::error::{Error, Result};

#[path = "store_diag.rs"]
mod diag;
pub use diag::{
    AutoBatchOptions, BoxFusion, ClassThreshold, CloudPreemptionStatus, DEFAULT_IOU_FUSION_ALPHA,
    DEFAULT_MASK_SIZE, DEFAULT_MAX_PREEMPT_RETRIES, DEFAULT_TOP_K, DEFAULT_TTA_SCALES,
    DEFAULT_VAL_DIAG_BG_IOU, DEFAULT_VAL_DIAG_CONF, DEFAULT_VAL_DIAG_TP_IOU, DEFAULT_VAL_DIAG_WORST,
    DynamicAxes, FEATURE_BENCH_GENERATED_SOURCE, FEATURE_BENCH_UPLOAD_SAFE, FEATURE_CLOUD_SPOT_RESUME,
    FEATURE_EXPORT_DYNAMIC_AXES, FEATURE_FOLO2_ARCH, FEATURE_INFERENCE_PRESETS, FEATURE_INFERENCE_PROFILE,
    FEATURE_PREDICT_OPTIONS, FEATURE_TASK_PREDICT, FEATURE_THRESHOLD_CALIBRATION, FEATURE_TRAIN_AUTO_BATCH,
    FEATURE_TRAIN_SCHEDULE_OVERRIDES, FEATURE_VAL_DIAGNOSTICS, FUSION_IOU, ImageDiagnostics, InferenceSpec,
    MAX_API_PROFILE_IMGSZ, MAX_API_PROFILE_PIXEL_PASSES, MAX_API_PROFILE_REPEATS, MAX_API_PROFILE_WALL_SECS,
    MAX_API_PROFILE_WARMUP, MAX_MASK_SIZE, MAX_PREDICT_CROP_BYTES, MAX_PREDICT_MATRIX_NMS_CANDIDATES,
    MAX_PREDICT_TILE_BATCH, MAX_PREDICT_TILES, MAX_PREDICT_TTA_VIEWS, MAX_PREEMPT_RETRIES,
    MAX_PROFILE_REPEATS, MAX_PROFILE_WARMUP, MAX_VAL_DIAG_WORST, MAX_VAL_MAX_DET, MIN_MASK_SIZE,
    MultiViewMode, NmsKind, OperatingPoint, OutputOptions, PredictOptions, PredictPostproc, PresetOverrides,
    RunOptions, ScoreRule, ThresholdCalibration, TileConfig, TileMergeMetric, TtaConfig, ValDiagConfig,
    ValDiagnostics, ValDiagnosticsSummary, ValExtended, check_arch_override, check_auto_batch_options,
    check_export_axes, check_inference_spec, check_max_preempt_retries, check_per_class_conf,
    check_predict_model, check_predict_options, check_predict_postproc, check_predict_workload,
    check_profile_request, check_profile_workload, check_val_diag_config, check_val_inference_spec,
    default_run_name_for_arch, effective_arch, parse_arch_override, parse_classes, parse_nms_kind_str,
    parse_nms_kind_value, validate_per_class_conf,
};
pub(crate) use diag::{clamp_predict_max_det, multi_view_mode, prevalidate_predict};

/// Filter and page of `GET /api/datasets/{id}/images`.
#[derive(Clone, Debug, Default)]
pub struct ImageQuery {
    /// Only this split (all splits when `None`).
    pub split: Option<Split>,
    /// Skip this many matching images.
    pub offset: u64,
    /// Return at most this many.
    pub limit: u64,
    /// Only images with at least one box of this class.
    pub class: Option<u32>,
}

/// Filter and page of `GET /api/datasets/{id}/issues`.
#[derive(Clone, Debug, Default)]
pub struct IssueQuery {
    /// Only issues of this kind.
    pub kind: Option<String>,
    /// Only issues of this severity.
    pub severity: Option<folo_api::IssueSeverity>,
    /// Skip this many matching issues.
    pub offset: u64,
    /// Return at most this many.
    pub limit: u64,
}

impl IssueQuery {
    /// Returns the page of `issues` selected by this query along with total counts in a single pass.
    pub fn page<'a>(&self, issues: impl Iterator<Item = &'a folo_api::DatasetIssue>) -> folo_api::IssuePage {
        let (mut total, mut page, mut counts) = (0u64, Vec::new(), folo_api::IssueCounts::default());
        for i in issues {
            match i.severity {
                folo_api::IssueSeverity::Error => counts.error += 1,
                folo_api::IssueSeverity::Warning => counts.warning += 1,
                folo_api::IssueSeverity::Info => counts.info += 1,
            }
            if let Some(n) = counts.by_kind.get_mut(i.kind.as_str()) {
                *n += 1;
            } else {
                counts.by_kind.insert(i.kind.clone(), 1);
            }
            if self.kind.as_ref().is_none_or(|k| *k == i.kind)
                && self.severity.is_none_or(|s| s == i.severity)
            {
                if total >= self.offset && (page.len() as u64) < self.limit {
                    page.push(i.clone());
                }
                total += 1;
            }
        }
        folo_api::IssuePage { total, issues: page, counts }
    }
}

/// Selection of `GET /api/runs/{id}/metrics`: cursors first, then step thinning.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MetricsQuery {
    /// Keep every `every`-th step (and always the latest); 1 keeps all.
    pub every: u64,
    /// Only steps with `step > after_step`.
    pub after_step: Option<u64>,
    /// Only epochs with `epoch > after_epoch`.
    pub after_epoch: Option<u32>,
}

impl Default for MetricsQuery {
    fn default() -> Self {
        MetricsQuery { every: 1, after_step: None, after_epoch: None }
    }
}

impl MetricsQuery {
    /// Full history thinned to every `every`-th step.
    pub fn every(every: u64) -> MetricsQuery {
        MetricsQuery { every, ..MetricsQuery::default() }
    }

    /// Filters and thins `m` according to this query.
    pub fn select(&self, mut m: RunMetrics) -> RunMetrics {
        if let Some(after) = self.after_step {
            m.steps.retain(|s| s.step > after);
        }
        if let Some(after) = self.after_epoch {
            m.epochs.retain(|e| e.epoch > after);
        }
        if self.every > 1 {
            let latest = m.steps.last().map(|s| s.step);
            m.steps.retain(|s| s.step % self.every == 0 || Some(s.step) == latest);
        }
        m
    }
}

/// Selection of `GET /api/runs/{id}/logs`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LogsQuery {
    /// Most lines answered.
    pub limit: usize,
    /// If set, return the oldest `limit` lines after index `after` instead of the last `limit` lines.
    pub after: Option<u64>,
}

impl LogsQuery {
    /// The last `limit` lines.
    pub fn last(limit: usize) -> LogsQuery {
        LogsQuery { limit, after: None }
    }

    /// Selects the requested slice of `lines` along with total length.
    pub fn select(&self, lines: Vec<LogLine>) -> RunLogs {
        let total = lines.len() as u64;
        let skip = match self.after {
            Some(after) => usize::try_from(after).unwrap_or(usize::MAX),
            None => lines.len().saturating_sub(self.limit),
        };
        RunLogs { lines: lines.into_iter().skip(skip).take(self.limit).collect(), total }
    }
}

/// Encoded image bytes with their MIME type.
#[derive(Clone, Debug)]
pub struct ImageData {
    /// e.g. `image/jpeg`.
    pub content_type: &'static str,
    /// File contents.
    pub bytes: Vec<u8>,
    /// True when the bytes never change for this URL (immutable caching).
    pub immutable: bool,
}

/// Which weights file `GET /api/models/{id}/weights` serves.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum WeightsFormat {
    /// Stored `.folo` file.
    #[default]
    Stored,
    /// Cached `folo-f16` export.
    F16,
    /// Cached ONNX export with these switches.
    Onnx(folo_api::OnnxSwitches),
}

/// Where the bytes of a [`Weights`] come from.
#[derive(Debug)]
pub enum WeightsBody {
    /// An open file, streamed from its start.
    File(std::fs::File),
    /// Bytes in memory.
    Bytes(Bytes),
}

/// A model's weights file with its HTTP validators.
#[derive(Debug)]
pub struct Weights {
    /// The bytes.
    pub body: WeightsBody,
    /// Their length (`Content-Length`).
    pub len: u64,
    /// Last modification (`Last-Modified`).
    pub modified: std::time::SystemTime,
    /// Strong ETag, quoted (`"..."`).
    pub etag: String,
    /// Suggested file name (`Content-Disposition`).
    pub file_name: String,
}

impl Weights {
    /// Opens `path` for streaming. A missing file is `model_not_found`.
    pub fn open(path: &Path, id: &str, file_name: String) -> Result<Weights> {
        let file = std::fs::File::open(path).map_err(|e| weights_io(e, path, id))?;
        Weights::from_file(file, path, id, file_name)
    }

    /// Builds [`Weights`] from an already-opened file handle.
    pub fn from_file(file: std::fs::File, path: &Path, id: &str, file_name: String) -> Result<Weights> {
        let meta = file.metadata().map_err(|e| weights_io(e, path, id))?;
        let modified = meta.modified().map_err(|e| weights_io(e, path, id))?;
        let nanos = modified.duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_nanos());
        let len = meta.len();
        Ok(Weights {
            body: WeightsBody::File(file),
            len,
            modified,
            etag: format!("\"{len:x}-{nanos:x}\""),
            file_name,
        })
    }
}

/// Rejects ONNX switches on a non-ONNX export.
pub fn check_export(spec: &ExportSpec) -> Result<()> {
    if spec.format != folo_api::ExportFormat::Onnx && spec.onnx.any() {
        return Err(Error::invalid_body("decode, dynamic and half only apply to format onnx")
            .hint("folo-f16 is already the half-precision .folo export; leave the switches out"));
    }
    Ok(())
}

/// Maximum run name length in characters.
pub const MAX_RUN_NAME_CHARS: usize = 64;

/// Rejects run names exceeding [`MAX_RUN_NAME_CHARS`].
pub fn check_run_name(name: &str) -> Result<()> {
    if name.chars().count() > MAX_RUN_NAME_CHARS {
        return Err(Error::invalid_config(format!("name: must be at most {MAX_RUN_NAME_CHARS} characters"))
            .hint("pick a shorter run name, or leave it empty for <dataset name>-<size>"));
    }
    Ok(())
}

/// Default run name `<dataset>-<size>`, shortened to fit [`MAX_RUN_NAME_CHARS`].
pub fn default_run_name(dataset: &str, arch: folo_api::Arch) -> String {
    default_run_name_for_arch(dataset, arch.as_str())
}

/// Maps an IO error on model `id`'s weights file to `model_not_found` or `internal`.
pub fn weights_io(e: std::io::Error, path: &Path, id: &str) -> Error {
    if e.kind() == std::io::ErrorKind::NotFound {
        Error::not_found("model", id)
    } else {
        Error::internal(format!("{}: {e}", path.display()))
    }
}

/// Sanitizes `model_name` into a portable download file name for `format`.
pub fn weights_file_name(model_name: &str, format: WeightsFormat) -> String {
    let stem: String = model_name
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-') { c } else { '_' })
        .take(200)
        .collect();
    let stem = match stem.trim_matches('.') {
        "" => "model",
        s => s,
    };
    match format {
        WeightsFormat::Stored => format!("{stem}.folo"),
        WeightsFormat::F16 => format!("{stem}-f16.folo"),
        WeightsFormat::Onnx(s) => format!("{stem}{}.onnx", s.file_suffix()),
    }
}

/// Input of `POST /api/predict`.
#[derive(Clone, Debug)]
pub struct PredictInput {
    /// Model to run.
    pub model_id: String,
    /// The image.
    pub source: PredictSource,
    /// Confidence threshold.
    pub conf: f32,
    /// NMS IoU threshold.
    pub iou: f32,
    /// Maximum detections.
    pub max_det: u32,
    /// Optional SAHI tiled inference or TTA settings.
    pub options: PredictOptions,
    /// Optional per-class confidence thresholds (`class_id -> conf` in `0.0..=1.0`).
    pub per_class_conf: Option<std::collections::BTreeMap<u32, f32>>,
    /// Keep detections with `score >= threshold` when true.
    pub conf_inclusive: bool,
    /// Which classes to keep, and what models of other tasks than detection return.
    pub output: OutputOptions,
}

/// Where the image of a prediction comes from.
#[derive(Clone, Debug)]
pub enum PredictSource {
    /// Uploaded file bytes.
    Upload(Vec<u8>),
    /// An image of a registered dataset.
    Dataset {
        /// Dataset id.
        dataset_id: String,
        /// Image id.
        image_id: String,
    },
}

/// Validated `POST /api/runs/{id}/queue` move.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QueueMove {
    /// To the front.
    Top,
    /// One place forward.
    Up,
    /// One place back.
    Down,
    /// To the back.
    Bottom,
    /// To the front, starting immediately when idle.
    Start,
    /// To this 1-based place (at least 1).
    To(u32),
}

impl QueueMove {
    /// Validates a [`folo_api::QueueRequest`].
    pub fn parse(req: folo_api::QueueRequest) -> Result<QueueMove> {
        use folo_api::QueueAction as A;
        let bad = |m: &str| {
            Error::invalid_body(m)
                .hint(r#"send {"action": "top" | "up" | "down" | "bottom" | "start"} or {"position": 1}"#)
        };
        match (req.action, req.position) {
            (Some(_), Some(_)) => Err(bad("give either action or position, not both")),
            (None, None) => Err(bad("give action or position")),
            (None, Some(0)) => Err(bad("position is 1-based (1 starts next)")),
            (None, Some(p)) => Ok(QueueMove::To(p)),
            (Some(a), None) => Ok(match a {
                A::Top => QueueMove::Top,
                A::Up => QueueMove::Up,
                A::Down => QueueMove::Down,
                A::Bottom => QueueMove::Bottom,
                A::Start => QueueMove::Start,
            }),
        }
    }

    /// 0-based destination index for moving from `from` in a queue of length `len`.
    pub fn target(self, from: usize, len: usize) -> usize {
        let last = len.saturating_sub(1);
        match self {
            QueueMove::Top | QueueMove::Start => 0,
            QueueMove::Up => from.saturating_sub(1),
            QueueMove::Down => (from + 1).min(last),
            QueueMove::Bottom => last,
            QueueMove::To(p) => (p.max(1) as usize - 1).min(last),
        }
    }
}

fn not_uploads() -> Error {
    Error::not_implemented("uploading").hint("uploads need a real server (`folo serve` without --mock)")
}

fn not_cloud() -> Error {
    Error::not_implemented("cloud compute")
        .hint("cloud compute needs a server with the `cloud` feature (GET /api/system lists its features)")
}

fn apply_arch_override(config: &mut TrainConfig, options: &mut RunOptions) -> Result<()> {
    if let Some(parsed) = check_arch_override(options.arch.as_deref())? {
        config.arch = parsed;
        if !options.arch.as_deref().is_some_and(|a| a.starts_with("folo2-")) {
            options.arch = None;
        }
    }
    Ok(())
}

/// A live subscription to a run's events.
pub struct Subscription {
    /// Current status snapshot sent first.
    pub initial: StatusEvent,
    /// Subsequent events.
    pub events: broadcast::Receiver<RunEvent>,
}

/// Pre-serialized SSE frame shared across concurrent subscribers.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SseFrame {
    /// SSE `event:` name.
    pub event: &'static str,
    /// Pre-serialized JSON `data:` payload.
    pub data: Arc<str>,
}

impl SseFrame {
    crate::util::delegate_methods! {
        /// Builds a shared frame from an event name and JSON payload.
        pub fn new(event: &'static str, data: impl Into<Arc<str>>) -> Self => Self { event, data: data.into() };
        /// Encodes a [`RunEvent`] for SSE broadcast.
        pub fn run(ev: &RunEvent) -> Self => Self::new(ev.name(), ev.data_json());
        /// Encodes a [`folo_api::LabelEvent`] for SSE broadcast.
        pub fn label(ev: &folo_api::LabelEvent) -> Self => Self::new(ev.name(), ev.data_json());
        /// Encodes a [`folo_api::BenchEvent`] for SSE broadcast.
        pub fn bench(ev: &folo_api::BenchEvent) -> Self => Self::new(ev.name(), ev.data_json());
        /// Encodes a [`folo_api::WorldEvent`] for SSE broadcast.
        pub fn world(ev: &folo_api::WorldEvent) -> Self => Self::new(ev.name(), ev.data_json());
        /// Encodes a [`folo_api::RlEvent`] for SSE broadcast.
        pub fn rl(ev: &folo_api::RlEvent) -> Self => Self::new(ev.name(), ev.data_json());
        pub(crate) fn to_sse(&self) -> axum::response::sse::Event => axum::response::sse::Event::default().event(self.event).data(self.data.as_ref());
    }
}

/// Live stream backing `GET /api/runs/{id}/events`.
pub enum RunSseStream {
    /// Pre-serialized frames shared across concurrent HTTP subscribers.
    Frames(broadcast::Receiver<SseFrame>),
    /// Typed events fallback.
    Events(broadcast::Receiver<RunEvent>),
}

/// Callback atomically returning a run's current [`StatusEvent`] and a tail-positioned frame receiver.
pub type RunSseResync = Arc<dyn Fn() -> Option<(StatusEvent, broadcast::Receiver<SseFrame>)> + Send + Sync>;

/// Wraps a weak reference to `entry` into a [`RunSseResync`] callback.
pub(crate) fn weak_status_resync<T: Send + Sync + 'static>(
    entry: &Arc<T>,
    snap: impl Fn(&T) -> Option<(StatusEvent, broadcast::Receiver<SseFrame>)> + Send + Sync + 'static,
) -> RunSseResync {
    let weak = Arc::downgrade(entry);
    Arc::new(move || {
        let entry = weak.upgrade()?;
        snap(&entry)
    })
}

/// Live SSE subscription to a status-resyncing run stream (world or RL runs).
pub struct StatusSseSubscription {
    /// The run's initial `status` frame (sent first).
    pub initial: SseFrame,
    /// Subsequent live pre-serialized frames.
    pub stream: broadcast::Receiver<SseFrame>,
    /// Atomic status snapshot and tail-positioned receiver for lag recovery.
    pub resync: Option<RunSseResync>,
}

impl StatusSseSubscription {
    /// Subscribes to a run entry with an initial status frame and weak lag-recovery resync.
    pub(crate) fn live<T: Send + Sync + 'static>(
        entry: &Arc<T>,
        frame: impl FnOnce(StatusEvent) -> SseFrame,
        snap: impl Fn(&T) -> Option<(StatusEvent, broadcast::Receiver<SseFrame>)> + Send + Sync + 'static,
        not_found: impl FnOnce() -> Error,
    ) -> Result<Self> {
        let (status, stream) = snap(entry).ok_or_else(not_found)?;
        Ok(Self { initial: frame(status), stream, resync: Some(weak_status_resync(entry, snap)) })
    }
}

/// Live SSE subscription to a run's events with optional lag-recovery resync callback.
pub struct RunSseSubscription {
    /// Initial `status` frame.
    pub initial: SseFrame,
    /// Subsequent live events.
    pub stream: RunSseStream,
    /// Atomic status snapshot and tail-positioned receiver for lag recovery.
    pub resync: Option<RunSseResync>,
}

/// Data store backing the HTTP and MCP APIs.
pub trait Store: Send + Sync + 'static {
    /// True for the mock store.
    fn is_mock(&self) -> bool;
    /// GPUs to report in `/api/system`.
    fn gpus(&self) -> Vec<GpuInfo>;
    crate::util::delegate_methods! {
        /// Pre-enumerates GPU adapters so `/api/system` can overlap work with [`Store::capabilities`].
        fn prepare_gpus(&self) => {};
        /// Device capabilities reported in `/api/system`.
        fn capabilities(&self) -> Option<Capabilities> => None;
        /// GPU buffer pool stats for `/api/system`.
        fn gpu_pool(&self) -> Option<GpuPool> => None;
        /// Data directory reported in `/api/system`.
        fn data_dir(&self) -> Option<&Path> => None;
        /// Store-dependent capability flags advertised in `/api/system`.
        fn features(&self) -> &'static [&'static str] => &[];
        /// Throughput table (`GET /api/system/throughput`).
        fn throughput(&self) -> Result<ThroughputTable> => Err(Error::not_implemented("the throughput table"));
        /// Estimates run duration (`POST /api/runs/estimate`).
        fn estimate_run(&self, _config: TrainConfig) -> Result<RunEstimate> => Err(Error::not_implemented("run estimates"));
        /// Runs a short training/inference benchmark probe (`POST /api/system/benchmark`).
        fn benchmark(&self, _req: BenchmarkRequest) -> Result<BenchmarkReport> => Err(Error::not_implemented("benchmark probes"));
    }
    /// Like [`Store::estimate_run`], with optional GPU auto-batch sizing.
    fn estimate_run_with_auto_batch(
        &self,
        config: TrainConfig,
        auto_batch: AutoBatchOptions,
    ) -> Result<RunEstimate> {
        check_auto_batch_options(&auto_batch)?;
        if auto_batch.enabled && config.compute.is_some() {
            return Err(Error::invalid_config(
                "auto_batch is not supported for cloud runs yet (pass an explicit integer `batch` for cloud compute)",
            ));
        }
        self.estimate_run(config)
    }
    /// Like [`Store::estimate_run_with_auto_batch`], with optional `folo2-*` arch override.
    fn estimate_run_with_options(
        &self,
        mut config: TrainConfig,
        mut options: RunOptions,
    ) -> Result<RunEstimate> {
        check_auto_batch_options(&options.auto_batch)?;
        apply_arch_override(&mut config, &mut options)?;
        if options.arch.is_none() {
            return self.estimate_run_with_auto_batch(config, options.auto_batch);
        }
        Err(Error::not_implemented("folo2 architectures"))
    }

    /// All datasets (without stats), oldest first.
    fn list_datasets(&self) -> Result<Vec<Dataset>>;
    /// Registers a dataset folder on disk.
    fn register_dataset(&self, req: RegisterDataset) -> Result<Dataset>;
    /// Generates a synthetic dataset.
    fn create_synthetic(&self, req: SyntheticDataset) -> Result<Dataset>;
    /// One dataset with stats.
    fn get_dataset(&self, id: &str) -> Result<Dataset>;
    /// A page of images.
    fn list_images(&self, id: &str, q: &ImageQuery) -> Result<folo_api::ImagePage>;
    /// A page of dataset issues.
    fn list_issues(&self, id: &str, q: &IssueQuery) -> Result<folo_api::IssuePage>;
    /// Original image bytes or a JPEG thumbnail.
    fn image(&self, id: &str, image_id: &str, thumb: Option<u32>) -> Result<ImageData>;
    /// Unregisters a dataset (never deletes files).
    fn delete_dataset(&self, id: &str) -> Result<()>;

    /// All models, newest first.
    fn list_models(&self) -> Result<Vec<Model>>;
    /// One model.
    fn get_model(&self, id: &str) -> Result<Model>;
    /// Validation results of a model.
    fn model_eval(&self, id: &str) -> Result<ModelEval>;
    /// Exports a model.
    fn export_model(&self, id: &str, spec: ExportSpec) -> Result<ExportResult>;

    /// All runs, newest first.
    fn list_runs(&self) -> Result<Vec<Run>>;
    /// Starts a training run.
    fn create_run(&self, config: TrainConfig) -> Result<Run>;
    /// One run.
    fn get_run(&self, id: &str) -> Result<Run>;
    /// Requests a run stop.
    fn stop_run(&self, id: &str) -> Result<Run>;
    /// Deletes an inactive run.
    fn delete_run(&self, id: &str) -> Result<()>;
    /// Selected run metrics.
    fn run_metrics(&self, id: &str, q: &MetricsQuery) -> Result<RunMetrics>;
    /// Validation samples for an epoch (latest when `None`).
    fn run_samples(&self, id: &str, epoch: Option<u32>) -> Result<RunSamples>;
    /// Selected run log lines.
    fn run_logs(&self, id: &str, q: &LogsQuery) -> Result<RunLogs>;
    /// Subscribes to a run's live events (must be called inside a tokio runtime).
    fn subscribe(&self, id: &str) -> Result<Subscription>;

    crate::util::delegate_methods! {
        /// Registers a folder and returns an exclusive rollback token when a new registration was created.
        fn register_dataset_tracked(&self, req: RegisterDataset) -> Result<(Dataset, Option<String>)> => self.register_dataset(req).map(|ds| (ds, None));
        /// Unregisters `id` only if its registration still matches `token` and is unused.
        fn delete_dataset_if_unused(&self, id: &str, _token: &str) -> Result<()> => Err(Error::conflict("dataset_in_use", format!("dataset '{id}' cannot be verified unused")));
        /// Unregisters a managed dataset and deletes its folder under `<data dir>/datasets`.
        fn delete_dataset_files(&self, _id: &str) -> Result<()> => Err(Error::new(StatusCode::BAD_REQUEST, "invalid_query", "this server does not delete dataset files"));
        /// All models paired with their canonical architecture string, newest first.
        fn list_models_with_arch(&self) -> Result<Vec<(Model, String)>> => Ok(self.list_models()?.into_iter().map(|m| { let arch = m.arch.as_str().to_string(); (m, arch) }).collect());
        /// Canonical architecture string of model `id`.
        fn model_arch(&self, id: &str) -> Result<String> => Ok(self.get_model(id)?.arch.as_str().to_string());
        /// One model paired with its canonical architecture string.
        fn get_model_with_arch(&self, id: &str) -> Result<(Model, String)> => Ok((self.get_model(id)?, self.model_arch(id)?));
        /// Model weights stream (`GET /api/models/{id}/weights`).
        fn model_weights(&self, id: &str, _format: WeightsFormat) -> Result<Weights> => { self.get_model(id)?; Err(Error::not_implemented("downloading weights")) };
        /// Resumes a stopped or failed run from its last checkpoint.
        fn resume_run(&self, id: &str, _fields: &serde_json::Map<String, serde_json::Value>) -> Result<Run> => { self.get_run(id)?; Err(Error::not_implemented("resuming runs")) };
        /// Starts a new run continuing from a checkpoint model.
        fn continue_run(&self, _checkpoint: &str, _config: TrainConfig) -> Result<Run> => Err(Error::not_implemented("continuing a checkpoint"));
        /// One run paired with its cloud spot preemption status if applicable.
        fn get_run_with_preemption(&self, id: &str) -> Result<(Run, Option<CloudPreemptionStatus>)> => Ok((self.get_run(id)?, None));
        /// Equivalent `folo train` CLI command for a run.
        fn run_cli(&self, _id: &str) -> Result<CliCommand> => Err(Error::not_implemented("the CLI command of a run"));
        /// Moves a queued run in the training queue.
        fn move_run(&self, id: &str, _mv: QueueMove) -> Result<Run> => { self.get_run(id)?; Err(Error::not_implemented("moving queued runs")) };
        /// Subscribes to a run's live events as shared SSE frames.
        fn subscribe_sse(&self, id: &str) -> Result<RunSseSubscription> => { let sub = self.subscribe(id)?; Ok(RunSseSubscription { initial: SseFrame::run(&RunEvent::Status(sub.initial)), stream: RunSseStream::Events(sub.events), resync: None }) };
        /// Evaluates a model on a dataset split (`POST /api/val`).
        fn val(&self, _req: ValRequest) -> Result<ValReport> => Err(Error::not_implemented("validation"));
        /// Evaluates a model returning report, optional diagnostics, and calibrated F1 thresholds.
        fn val_extended(&self, req: ValRequest, diag: Option<ValDiagConfig>) -> Result<ValExtended> => { let (report, diagnostics) = self.val_with_diagnostics(req, diag)?; Ok(ValExtended { report, diagnostics, thresholds: None }) };
    }
    /// Starts a run with optional GPU auto-batch sizing.
    fn create_run_with_auto_batch(&self, config: TrainConfig, auto_batch: AutoBatchOptions) -> Result<Run> {
        check_auto_batch_options(&auto_batch)?;
        if !auto_batch.enabled {
            return self.create_run(config);
        }
        Err(Error::not_implemented("auto-batch training"))
    }
    /// Starts a run with optional auto-batch, `folo2-*` arch override, and cloud preemption retries.
    fn create_run_with_options(&self, mut config: TrainConfig, mut options: RunOptions) -> Result<Run> {
        check_auto_batch_options(&options.auto_batch)?;
        check_max_preempt_retries(options.max_preempt_retries, config.compute.is_some())?;
        apply_arch_override(&mut config, &mut options)?;
        if options.arch.is_none() && options.max_preempt_retries.is_none() {
            return self.create_run_with_auto_batch(config, options.auto_batch);
        }
        bail_if!(options.arch.is_some(), Error::not_implemented("folo2 architectures"));
        Err(Error::not_implemented("per-run cloud preemption retries"))
    }
    /// Like [`Store::continue_run`], forwarding per-run [`RunOptions`].
    fn continue_run_with_options(
        &self,
        checkpoint: &str,
        config: TrainConfig,
        options: RunOptions,
    ) -> Result<Run> {
        check_max_preempt_retries(options.max_preempt_retries, config.compute.is_some())?;
        if options.max_preempt_retries.is_some() {
            return Err(Error::not_implemented("per-run cloud preemption retries"));
        }
        self.continue_run(checkpoint, config)
    }

    /// Runs inference on one image.
    fn predict(&self, input: PredictInput) -> Result<PredictResponse>;
    /// Runs inference with optional post-processing overrides.
    fn predict_with_postproc(
        &self,
        input: PredictInput,
        postproc: PredictPostproc,
    ) -> Result<PredictResponse> {
        check_predict_postproc(&postproc)?;
        if postproc.is_default() {
            return self.predict(input);
        }
        Err(Error::not_implemented("prediction post-processing overrides"))
    }
    /// Runs inference with optional preset and explicit post-processing overrides (`POST /api/predict`).
    fn predict_with_spec(&self, mut input: PredictInput, spec: InferenceSpec) -> Result<PredictResponse> {
        check_inference_spec(&spec, &input.options)?;
        if spec.preset.is_none() && spec.rect.is_none() && spec.refine_edges.is_none() {
            input.conf = spec.conf.unwrap_or(input.conf);
            input.iou = spec.iou.unwrap_or(input.iou);
            input.max_det = spec.max_det.unwrap_or(input.max_det);
            return self.predict_with_postproc(input, spec.to_legacy_postproc());
        }
        Err(Error::not_implemented("inference presets"))
    }
    /// Profiles `fast`, `balanced`, and `accurate` presets on model `id` (`POST /api/models/{id}/profile`).
    fn profile_model(&self, id: &str, req: InferenceProfileRequest) -> Result<InferenceProfileReport> {
        check_profile_request(&req)?;
        self.get_model(id)?;
        Err(Error::not_implemented("inference preset profiling"))
    }
    /// Exports a model with optional independent ONNX dynamic axes.
    fn export_model_with_axes(
        &self,
        id: &str,
        mut spec: ExportSpec,
        axes: DynamicAxes,
    ) -> Result<ExportResult> {
        check_export_axes(&spec, axes)?;
        if axes.batch == axes.hw {
            spec.onnx.dynamic = axes.batch;
            return self.export_model(id, spec);
        }
        Err(Error::not_implemented("split ONNX dynamic axes"))
    }

    /// Evaluates a model with optional per-image error diagnostics.
    fn val_with_diagnostics(
        &self,
        req: ValRequest,
        diag: Option<ValDiagConfig>,
    ) -> Result<(ValReport, Option<ValDiagnostics>)> {
        let Some(cfg) = diag else { return self.val(req).map(|r| (r, None)) };
        check_val_diag_config(&cfg)?;
        Err(Error::not_implemented("validation diagnostics"))
    }
    /// Evaluates a model with preset/override resolution, optional diagnostics, and calibrated thresholds.
    fn val_with_spec(
        &self,
        mut req: ValRequest,
        diag: Option<ValDiagConfig>,
        spec: InferenceSpec,
    ) -> Result<ValExtended> {
        check_val_inference_spec(&spec)?;
        if !spec.needs_val_preset_feature() {
            req.conf = spec.conf.unwrap_or(req.conf);
            req.iou = spec.iou.unwrap_or(req.iou);
            return self.val_extended(req, diag);
        }
        Err(Error::not_implemented("inference presets"))
    }

    crate::util::delegate_methods! {
        /// Starts an upload session.
        fn create_upload(&self, _req: CreateUpload) -> Result<UploadCreated> => Err(not_uploads());
        /// Fetches an upload session.
        fn get_upload(&self, _id: &str) -> Result<Upload> => Err(not_uploads());
        /// Uploads one part of an upload session.
        fn upload_part(&self, _id: &str, _part: u32, _bytes: Bytes) -> Result<Upload> => Err(not_uploads());
        /// Completes an upload and registers its dataset/weights.
        fn complete_upload(&self, _id: &str) -> Result<Uploaded> => Err(not_uploads());
        /// Deletes an upload session.
        fn delete_upload(&self, _id: &str) -> Result<()> => Err(not_uploads());
        /// An ephemeral, token-protected Colab runtime. Ordinary servers have no worker exchange.
        #[doc(hidden)]
        fn swarm_worker(&self) -> Option<&crate::SwarmWorker> => None;
        /// Lists known cloud providers.
        fn cloud_providers(&self) -> Result<Vec<CloudProvider>> => Err(not_cloud());
        /// Lists cloud connections, oldest first.
        fn cloud_connections(&self) -> Result<Vec<CloudConnection>> => Err(not_cloud());
        /// Creates a verified cloud connection.
        fn connect_cloud(&self, _req: ConnectCloud) -> Result<CloudConnection> => Err(not_cloud());
        /// Re-verifies a cloud connection.
        fn check_cloud(&self, _id: &str) -> Result<CloudConnection> => Err(not_cloud());
        /// Removes an unused cloud connection.
        fn disconnect_cloud(&self, _id: &str) -> Result<()> => Err(not_cloud());
        /// Lists GPU offers for a cloud connection.
        fn cloud_offers(&self, _id: &str, _refresh: bool) -> Result<CloudOfferList> => Err(not_cloud());
        /// Lists launched cloud instances.
        fn cloud_instances(&self) -> Result<Vec<CloudInstance>> => Err(not_cloud());
        /// Terminates a cloud instance.
        fn terminate_instance(&self, _id: &str) -> Result<CloudInstance> => Err(not_cloud());
        /// Agent-labeling service behind `/api/label`.
        fn labeler(&self) -> Result<&crate::label::Labeler> => Err(Error::not_implemented("agent labeling"));
        /// Vision-benchmarks service behind `/api/bench`.
        fn benches(&self) -> Result<&crate::bench::Benches> => Err(Error::not_implemented("vision benchmarks")
            .hint("vision benchmarks need a real server (`folo serve` without --mock)"));
        /// World-models service behind `/api/world`.
        fn worlds(&self) -> Result<&dyn crate::world::WorldStore> => Err(Error::not_implemented("this store does not implement world models"));
        /// Reinforcement-learning and agent-generated environments service behind `/api/rl`.
        fn rl(&self) -> Result<&dyn crate::rl::RlStore> => Err(Error::not_implemented("reinforcement learning"));
        /// Validates a run config without checking its dataset.
        fn check_run(&self, _config: &TrainConfig) -> Result<()> => Ok(());
        /// File path of image `image_id` in dataset `id`.
        fn dataset_image_path(&self, _id: &str, _image_id: &str) -> Result<PathBuf> => Err(Error::not_implemented("reading dataset files"));
        /// Effective root folder of dataset `id` when local.
        fn dataset_root(&self, _id: &str) -> Result<Option<PathBuf>> => Ok(None);
        /// Checks that the data behind this store can be read now (`GET /readyz`).
        fn ready(&self) -> Result<()> => Ok(());
        /// Graceful server shutdown hook.
        fn shutdown(&self) => {};
    }

    /// Exports a labeling job as a YOLO dataset and registers it.
    fn label_dataset(&self, id: &str, req: LabelDatasetRequest) -> Result<Dataset> {
        let labeler = self.labeler()?;
        let written = labeler.write_dataset(id, &req)?;
        let dataset = self
            .register_dataset(RegisterDataset {
                name: Some(written.name.clone()),
                path: written.path.to_string_lossy().into_owned(),
                format: DatasetFormat::Yolo,
            })
            .inspect_err(|_| {
                let _ = std::fs::remove_dir_all(&written.path);
            })?;
        labeler.set_dataset(written, &dataset);
        Ok(dataset)
    }
}

#[cfg(test)]
#[path = "store_tests.rs"]
mod tests;
