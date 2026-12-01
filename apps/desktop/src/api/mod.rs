//! The data seam: everything the UI knows about FOLO comes through [`Backend`].
//!
//! Two implementations: [`http::HttpBackend`] (`folo serve` over HTTP + SSE) and
//! [`mock::MockBackend`] (in-process fixtures with a live training simulator).

pub mod http;
pub mod mock;
mod mock_bench;
pub mod time;
pub mod types;

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::Receiver;

pub use types::*;

/// Suffix identifying a syntactically invalid server address ([`ApiError::is_bad_address`]).
pub const NOT_AN_ADDRESS: &str = "is not a server address";

/// A failed call, shaped like the API's error body.
#[derive(Clone, Debug, PartialEq)]
pub struct ApiError {
    pub code: String,
    pub message: String,
    pub hint: Option<String>,
    pub status: Option<u16>,
}

impl ApiError {
    pub fn new(code: &str, message: impl Into<String>) -> Self {
        Self { code: code.into(), message: message.into(), hint: None, status: None }
    }

    pub fn with_hint(mut self, hint: impl Into<String>) -> Self {
        self.hint = Some(hint.into());
        self
    }

    pub fn with_status(mut self, status: u16) -> Self {
        self.status = Some(status);
        self
    }

    pub fn is_bad_address(&self) -> bool {
        self.code == "server_unreachable" && self.message.ends_with(NOT_AN_ADDRESS)
    }
}

impl std::fmt::Display for ApiError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} ({})", self.message, self.code)
    }
}

pub type ApiResult<T> = Result<T, ApiError>;

/// Image pixels delivered by a backend: encoded bytes from HTTP, raw RGBA from the mock.
pub enum ImageData {
    #[allow(dead_code)]
    Encoded(Vec<u8>),
    Rgba {
        width: u32,
        height: u32,
        pixels: Vec<u8>,
    },
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct ImageQuery {
    pub split: Option<Split>,
    pub offset: u32,
    pub limit: u32,
    pub class: Option<u32>,
}

#[derive(Clone, Debug, PartialEq)]
pub enum PredictInput {
    Dataset { dataset_id: String, image_id: String },
    File { name: String, bytes: Arc<Vec<u8>> },
}

#[derive(Clone, Debug, PartialEq)]
pub struct PredictRequest {
    pub model_id: String,
    pub input: PredictInput,
    pub conf: f32,
    pub iou: f32,
    pub max_det: u32,
    pub per_class_conf: Option<std::collections::BTreeMap<u32, f32>>,
    pub conf_inclusive: bool,
}

/// Feature flag for `source.kind == "generated"` on `POST /api/bench/benchmarks`.
pub const FEATURE_BENCH_GENERATED_SOURCE: &str = "bench_generated_source";
/// Feature flag for calibrated per-class thresholds on `POST /api/val`.
pub const FEATURE_THRESHOLD_CALIBRATION: &str = "threshold_calibration";
/// Synthetic `dataset_id` persisted for generated benchmarks.
pub const GENERATED_BENCH_SOURCE_ID: &str = "generated";

/// Deterministic generated-image source payload for `POST /api/bench/benchmarks`.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
pub struct GeneratedBenchSource {
    pub kind: &'static str,
    pub images: u32,
    pub classes: Vec<String>,
    pub imgsz: u32,
    pub seed: u64,
    pub vary_aspect: bool,
}

/// Request body for creating a generated-scene benchmark.
#[derive(Clone, Debug, PartialEq, serde::Serialize)]
pub struct CreateGeneratedBench {
    pub name: String,
    #[serde(skip_serializing_if = "String::is_empty")]
    pub description: String,
    pub source: GeneratedBenchSource,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub plan: Option<BenchPlan>,
}

/// Options for `POST /api/models/{id}/export` (`folo-f16` or `onnx` with switches).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ModelExportOptions {
    pub format: &'static str,
    pub decode: bool,
    pub dynamic_batch: bool,
    pub dynamic_hw: bool,
    pub half: bool,
}

impl ModelExportOptions {
    pub fn plain(format: &'static str) -> Self {
        Self { format, decode: false, dynamic_batch: false, dynamic_hw: false, half: false }
    }
}

macro_rules! unsupported_methods {
    ($err:ident; $( fn $name:ident(&self $(, $arg:ident : $ty:ty)* ) -> $ret:ty; )+) => {
        $(
            fn $name(&self $(, $arg : $ty)*) -> $ret {
                Err($err())
            }
        )+
    };
}

pub trait Backend: Send + Sync + 'static {
    fn describe(&self) -> String;
    fn now(&self) -> i64;
    fn health(&self) -> ApiResult<Health>;
    fn system(&self) -> ApiResult<SystemResponse>;

    fn datasets(&self) -> ApiResult<Vec<Dataset>>;
    fn dataset(&self, id: &str) -> ApiResult<Dataset>;
    fn images(&self, id: &str, q: &ImageQuery) -> ApiResult<ImagePage>;
    fn image(&self, dataset_id: &str, image_id: &str, thumb: Option<u32>) -> ApiResult<ImageData>;

    fn models(&self) -> ApiResult<Vec<Model>>;
    fn model_eval(&self, id: &str) -> ApiResult<ModelEval>;
    fn val_thresholds(
        &self,
        _model_id: &str,
        _dataset_id: &str,
        _split: Split,
    ) -> ApiResult<Option<folo_vision::ThresholdCalibration>> {
        Err(ApiError::new("not_supported", "This server doesn't calibrate thresholds"))
    }
    fn model_arch(&self, _id: &str) -> ApiResult<Option<String>> {
        Ok(None)
    }
    fn known_archs(
        &self,
    ) -> (std::collections::HashMap<String, String>, std::collections::HashMap<String, String>) {
        Default::default()
    }
    fn clear_arch_cache(&self) {}
    fn export_model(&self, id: &str, format: &str) -> ApiResult<ExportResult>;
    fn export_model_with_options(&self, id: &str, opts: ModelExportOptions) -> ApiResult<ExportResult> {
        self.export_model(id, opts.format)
    }
    fn is_remote(&self) -> bool {
        false
    }
    fn export_download_url(&self, _id: &str, _format: &str) -> Option<String> {
        None
    }
    fn export_download_url_with_options(&self, id: &str, opts: ModelExportOptions) -> Option<String> {
        self.export_download_url(id, opts.format)
    }

    fn runs(&self) -> ApiResult<Vec<Run>>;
    #[allow(dead_code)]
    fn run(&self, id: &str) -> ApiResult<Run>;
    fn create_run(&self, config: TrainConfig) -> ApiResult<Run>;
    fn create_run_with_arch(&self, config: TrainConfig, _arch_override: Option<&str>) -> ApiResult<Run> {
        self.create_run(config)
    }
    fn stop_run(&self, id: &str) -> ApiResult<Run>;
    fn delete_run(&self, id: &str) -> ApiResult<()>;
    fn delete_dataset(&self, id: &str, files: bool) -> ApiResult<()>;
    fn run_cli(&self, _id: &str) -> ApiResult<CliCommand> {
        Err(ApiError::new("not_supported", "This server can't build the run's command"))
    }
    fn estimate_run(&self, _config: &TrainConfig) -> ApiResult<RunEstimate> {
        Err(ApiError::new("not_supported", "This server can't estimate a run"))
    }
    fn estimate_run_with_arch(
        &self,
        config: &TrainConfig,
        _arch_override: Option<&str>,
    ) -> ApiResult<RunEstimate> {
        self.estimate_run(config)
    }
    fn throughput(&self) -> ApiResult<ThroughputTable> {
        Err(ApiError::new("not_supported", "This server doesn't keep a throughput table"))
    }
    fn benchmark(&self, _req: &BenchmarkRequest) -> ApiResult<BenchmarkReport> {
        Err(ApiError::new("not_supported", "This server can't measure its speed"))
    }
    fn queue_run(&self, _id: &str, _req: QueueRequest) -> ApiResult<Run> {
        Err(ApiError::new("not_supported", "This server can't reorder its queue"))
    }
    fn metrics(&self, id: &str) -> ApiResult<RunMetrics>;
    fn samples(&self, id: &str, epoch: Option<u32>) -> ApiResult<RunSamples>;
    fn logs(&self, id: &str) -> ApiResult<RunLogs>;
    fn events(&self, id: &str) -> ApiResult<Subscription>;
    fn predict(&self, req: &PredictRequest) -> ApiResult<PredictResponse>;

    fn register_dataset(&self, _req: &RegisterDataset) -> ApiResult<Dataset> {
        Err(ApiError::new("not_supported", "Registering folders needs folo serve")
            .with_hint("The built-in demo has a fixed set of datasets."))
    }
    fn synth_dataset(&self, _req: &SyntheticDataset) -> ApiResult<Dataset> {
        Err(ApiError::new("not_supported", "Synthetic datasets need folo serve")
            .with_hint("Run `folo dataset synth`, or connect to folo serve in Settings."))
    }
    fn resume_run(&self, _id: &str) -> ApiResult<Run> {
        Err(ApiError::new("not_supported", "Resuming runs needs folo serve"))
    }
    fn dataset_issues(&self, _id: &str) -> ApiResult<IssuePage> {
        Err(ApiError::new("not_supported", "Issue counts need folo serve"))
    }
    fn create_generated_bench(&self, _req: &CreateGeneratedBench) -> ApiResult<Bench> {
        Err(ApiError::new("not_supported", "This server doesn't support generated benchmarks"))
    }

    unsupported_methods! { no_cloud;
        fn cloud_providers(&self) -> ApiResult<Vec<CloudProvider>>;
        fn cloud_connections(&self) -> ApiResult<Vec<CloudConnection>>;
        fn connect_cloud(&self, _req: &ConnectCloud) -> ApiResult<CloudConnection>;
        fn check_cloud(&self, _id: &str) -> ApiResult<CloudConnection>;
        fn disconnect_cloud(&self, _id: &str) -> ApiResult<()>;
        fn cloud_offers(&self, _connection: &str, _refresh: bool) -> ApiResult<CloudOfferList>;
        fn cloud_instances(&self) -> ApiResult<Vec<CloudInstance>>;
        fn terminate_instance(&self, _id: &str) -> ApiResult<CloudInstance>;
    }

    unsupported_methods! { no_bench;
        fn bench_catalog(&self) -> ApiResult<BenchCatalog>;
        fn benches(&self) -> ApiResult<Vec<Bench>>;
        fn create_bench(&self, _req: &CreateBench) -> ApiResult<Bench>;
        fn update_bench(&self, _id: &str, _req: &UpdateBench) -> ApiResult<Bench>;
        fn delete_bench(&self, _id: &str) -> ApiResult<()>;
        fn design_bench(&self, _id: &str, _req: &DesignBench) -> ApiResult<BenchDesign>;
        fn bench_images(&self, _id: &str, _offset: u32, _limit: u32, _condition: Option<(&str, u8)>) -> ApiResult<BenchImagePage>;
        fn bench_image(&self, _id: &str, _image_id: &str, _condition: Option<(&str, u8)>, _thumb: Option<u32>) -> ApiResult<ImageData>;
        fn bench_entries(&self, _id: &str) -> ApiResult<Vec<BenchEntry>>;
        fn bench_entry(&self, _id: &str, _entry_id: &str) -> ApiResult<BenchEntry>;
        fn start_bench_entry(&self, _id: &str, _req: &StartBenchEntry) -> ApiResult<BenchEntry>;
        fn send_bench_predictions(&self, _id: &str, _entry_id: &str, _req: &BenchPredictions) -> ApiResult<BenchEntry>;
        fn finish_bench_entry(&self, _id: &str, _entry_id: &str) -> ApiResult<BenchEntry>;
        fn bench_result(&self, _id: &str, _entry_id: &str) -> ApiResult<BenchResult>;
        fn bench_entry_images(&self, _id: &str, _entry_id: &str, _sort: &str, _offset: u32, _limit: u32) -> ApiResult<BenchEntryImagePage>;
        fn stop_bench_entry(&self, _id: &str, _entry_id: &str) -> ApiResult<BenchEntry>;
        fn delete_bench_entry(&self, _id: &str, _entry_id: &str) -> ApiResult<()>;
        fn bench_loops(&self, _id: &str) -> ApiResult<Vec<BenchLoop>>;
        fn start_bench_loop(&self, _id: &str, _req: &StartBenchLoop) -> ApiResult<BenchLoop>;
        fn stop_bench_loop(&self, _id: &str, _loop_id: &str) -> ApiResult<BenchLoop>;
        fn delete_bench_loop(&self, _id: &str, _loop_id: &str) -> ApiResult<()>;
        fn bench_events(&self, _id: &str) -> ApiResult<BenchSubscription>;
    }

    unsupported_methods! { no_label;
        fn label_agents(&self) -> ApiResult<Vec<LabelAgent>>;
        fn label_jobs(&self) -> ApiResult<Vec<LabelJob>>;
        fn create_label_job(&self, _req: &CreateLabelJob) -> ApiResult<LabelJob>;
        fn delete_label_job(&self, _id: &str) -> ApiResult<()>;
        fn import_label_images(&self, _id: &str, _req: &ImportLabelImages) -> ApiResult<LabelImagesAdded>;
        fn label_images(&self, _id: &str, _offset: u32, _limit: u32) -> ApiResult<LabelImagePage>;
        fn label_image(&self, _job_id: &str, _image_id: &str, _thumb: Option<u32>) -> ApiResult<ImageData>;
        fn update_label_image(&self, _job_id: &str, _image_id: &str, _req: &UpdateLabelImage) -> ApiResult<LabelImage>;
        fn delete_label_image(&self, _job_id: &str, _image_id: &str) -> ApiResult<()>;
        fn start_labeling(&self, _id: &str, _req: &StartLabeling) -> ApiResult<LabelJob>;
        fn stop_labeling(&self, _id: &str) -> ApiResult<LabelJob>;
        fn label_logs(&self, _id: &str) -> ApiResult<RunLogs>;
        fn label_events(&self, _id: &str) -> ApiResult<LabelSubscription>;
        fn create_label_dataset(&self, _id: &str, _req: &LabelDatasetRequest) -> ApiResult<Dataset>;
    }

    fn local_inference(&self) -> bool {
        false
    }
    fn model_weights(&self, _id: &str, _etag: Option<&str>) -> ApiResult<Option<Weights>> {
        Err(ApiError::new("not_supported", "The built-in demo has no weights to run here")
            .with_hint("Connect to folo serve in Settings to run models in this app."))
    }
}

fn no_cloud() -> ApiError {
    ApiError::new("not_supported", "This server can't train in the cloud")
}

fn no_bench() -> ApiError {
    ApiError::new("not_supported", "Vision benchmarks need a real folo serve")
        .with_hint("Start folo serve without --mock, or switch to the built-in demo in Settings.")
}

fn no_label() -> ApiError {
    ApiError::new("not_supported", "This server does not run coding agents")
}

/// A `.folo` file and its ETag.
pub struct Weights {
    pub bytes: Vec<u8>,
    pub etag: String,
}

/// Live event stream; dropping it signals the producer thread to stop.
pub struct EventStream<E> {
    rx: Receiver<E>,
    cancel: Arc<AtomicBool>,
}

pub type Subscription = EventStream<RunEvent>;
pub type BenchSubscription = EventStream<BenchEvent>;
pub type LabelSubscription = EventStream<LabelEvent>;

impl<E> EventStream<E> {
    pub fn new(rx: Receiver<E>) -> (Self, Arc<AtomicBool>) {
        let cancel = Arc::new(AtomicBool::new(false));
        (Self { rx, cancel: cancel.clone() }, cancel)
    }
}

impl<E> std::ops::Deref for EventStream<E> {
    type Target = Receiver<E>;
    fn deref(&self) -> &Receiver<E> {
        &self.rx
    }
}

impl<E> Drop for EventStream<E> {
    fn drop(&mut self) {
        self.cancel.store(true, Ordering::Relaxed);
    }
}
