//! The data seam: everything the UI knows about FOLO comes through [`Backend`].
//!
//! Two implementations: [`http::HttpBackend`] (`folo serve` over HTTP + SSE) and
//! [`mock::MockBackend`] (in-process fixtures with a live training simulator).

pub mod http;
pub mod mock;
mod mock_bench;
pub mod time;

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::Receiver;

pub use types::*;

/// Suffix identifying a syntactically invalid server address ([`ApiError::is_bad_address`]).
pub const NOT_AN_ADDRESS: &str = "is not a server address";
/// Feature flag for `source.kind == "generated"` on `POST /api/bench/benchmarks`.
pub const FEATURE_BENCH_GENERATED_SOURCE: &str = "bench_generated_source";
/// Feature flag for calibrated per-class thresholds on `POST /api/val`.
pub const FEATURE_THRESHOLD_CALIBRATION: &str = "threshold_calibration";
/// Synthetic `dataset_id` persisted for generated benchmarks.
pub const GENERATED_BENCH_SOURCE_ID: &str = "generated";

/// Recovery limits are included only on the run detail response, outside the shared Run type.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Deserialize)]
pub struct RunPreemption {
    pub max_retries: u32,
    pub retries: u32,
    pub recovering: bool,
}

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
    Encoded(Vec<u8>),
    Rgba { width: u32, height: u32, pixels: Vec<u8> },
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
    /// Shared by the local engine and the JSON and multipart server requests.
    pub options: folo_vision::PredictOptions,
    /// High-level inference preset (`None` preserves raw legacy settings on older servers).
    pub preset: Option<InferencePreset>,
    pub conf: f32,
    pub iou: f32,
    /// True when the caller explicitly overrode NMS IoU instead of accepting the preset default.
    pub iou_override: bool,
    pub max_det: u32,
    pub per_class_conf: Option<BTreeMap<u32, f32>>,
    pub conf_inclusive: bool,
}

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
    ($err:expr; $( $(#[$meta:meta])* fn $name:ident(&self $(, $arg:ident : $ty:ty)* ) -> $ret:ty; )+) => {
        $( $(#[$meta])* fn $name(&self $(, $arg : $ty)*) -> $ret { Err($err) } )+
    };
}

macro_rules! unsupported_one {
    ($( fn $name:ident(&self $(, $arg:ident : $ty:ty)* ) -> $ret:ty => $msg:literal $(, hint $hint:literal)?; )+) => {
        $(
            fn $name(&self $(, $arg : $ty)*) -> $ret {
                let err = ApiError::new("not_supported", $msg);
                $( let err = err.with_hint($hint); )?
                Err(err)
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
    fn model_arch(&self, _id: &str) -> ApiResult<Option<String>> {
        Ok(None)
    }
    fn known_archs(&self) -> (HashMap<String, String>, HashMap<String, String>) {
        Default::default()
    }
    fn clear_arch_cache(&self) {}
    fn forget_model_arch(&self, _id: &str, _run_id: Option<&str>) {}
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
    fn run_preemption(&self, _id: &str) -> ApiResult<Option<RunPreemption>> {
        Ok(None)
    }
    fn create_run(&self, config: TrainConfig) -> ApiResult<Run>;
    fn create_run_with_options(
        &self,
        config: TrainConfig,
        _arch_override: Option<&str>,
        _max_preempt_retries: Option<u32>,
    ) -> ApiResult<Run> {
        self.create_run(config)
    }
    fn stop_run(&self, id: &str) -> ApiResult<Run>;
    fn delete_run(&self, id: &str) -> ApiResult<()>;
    fn delete_dataset(&self, id: &str, files: bool) -> ApiResult<()>;
    fn estimate_run_with_arch(
        &self,
        config: &TrainConfig,
        _arch_override: Option<&str>,
    ) -> ApiResult<RunEstimate> {
        self.estimate_run(config)
    }
    fn metrics(&self, id: &str) -> ApiResult<RunMetrics>;
    fn samples(&self, id: &str, epoch: Option<u32>) -> ApiResult<RunSamples>;
    fn logs(&self, id: &str) -> ApiResult<RunLogs>;
    fn events(&self, id: &str) -> ApiResult<Subscription>;
    fn predict(&self, req: &PredictRequest) -> ApiResult<PredictResponse>;
    fn local_inference(&self) -> bool {
        false
    }

    unsupported_one! {
        fn profile_model(&self, _id: &str, _req: &InferenceProfileRequest) -> ApiResult<InferenceProfileReport> => "This server doesn't profile inference presets";
        fn val_thresholds(&self, _model_id: &str, _dataset_id: &str, _split: Split) -> ApiResult<Option<folo_vision::ThresholdCalibration>> => "This server doesn't calibrate thresholds";
        fn run_cli(&self, _id: &str) -> ApiResult<CliCommand> => "This server can't build the run's command";
        fn estimate_run(&self, _config: &TrainConfig) -> ApiResult<RunEstimate> => "This server can't estimate a run";
        fn throughput(&self) -> ApiResult<ThroughputTable> => "This server doesn't keep a throughput table";
        fn benchmark(&self, _req: &BenchmarkRequest) -> ApiResult<BenchmarkReport> => "This server can't measure its speed";
        fn queue_run(&self, _id: &str, _req: QueueRequest) -> ApiResult<Run> => "This server can't reorder its queue";
        fn register_dataset(&self, _req: &RegisterDataset) -> ApiResult<Dataset> => "Registering folders needs folo serve", hint "The built-in demo has a fixed set of datasets.";
        fn synth_dataset(&self, _req: &SyntheticDataset) -> ApiResult<Dataset> => "Synthetic datasets need folo serve", hint "Run `folo dataset synth`, or connect to folo serve in Settings.";
        fn resume_run(&self, _id: &str) -> ApiResult<Run> => "Resuming runs needs folo serve";
        fn dataset_issues(&self, _id: &str) -> ApiResult<IssuePage> => "Issue counts need folo serve";
        fn create_generated_bench(&self, _req: &CreateGeneratedBench) -> ApiResult<Bench> => "This server doesn't support generated benchmarks";
        fn model_weights(&self, _id: &str, _etag: Option<&str>) -> ApiResult<Option<Weights>> => "The built-in demo has no weights to run here", hint "Connect to folo serve in Settings to run models in this app.";
    }

    unsupported_methods! { ApiError::new("not_supported", "This server can't train in the cloud");
        fn cloud_providers(&self) -> ApiResult<Vec<CloudProvider>>;
        fn cloud_connections(&self) -> ApiResult<Vec<CloudConnection>>;
        fn connect_cloud(&self, _req: &ConnectCloud) -> ApiResult<CloudConnection>;
        fn check_cloud(&self, _id: &str) -> ApiResult<CloudConnection>;
        fn disconnect_cloud(&self, _id: &str) -> ApiResult<()>;
        fn cloud_offers(&self, _connection: &str, _refresh: bool) -> ApiResult<CloudOfferList>;
        fn cloud_instances(&self) -> ApiResult<Vec<CloudInstance>>;
        fn terminate_instance(&self, _id: &str) -> ApiResult<CloudInstance>;
    }

    unsupported_methods! { no_bench();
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

    unsupported_methods! { ApiError::new("not_supported", "This server does not run coding agents");
        fn label_agents(&self) -> ApiResult<Vec<LabelAgent>>;
        fn label_jobs(&self) -> ApiResult<Vec<LabelJob>>;
        fn update_label_job(&self, _id: &str, _req: &UpdateLabelJob) -> ApiResult<LabelJob>;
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

    unsupported_methods! { no_world();
        fn world_envs(&self) -> ApiResult<WorldEnvList>;
        fn start_world_rl(&self, _config: WorldRlConfig, _request_id: &str) -> ApiResult<WorldRlExperiment>;
        fn world_rl(&self, _id: &str) -> ApiResult<WorldRlExperiment>;
        fn cancel_world_rl(&self, _id: &str) -> ApiResult<WorldRlExperiment>;
        fn world_datasets(&self) -> ApiResult<WorldDatasetList>;
        #[allow(dead_code)]
        fn world_dataset(&self, _id: &str) -> ApiResult<WorldDataset>;
        fn world_create_synthetic_dataset(&self, _req: &SyntheticWorldDataset) -> ApiResult<WorldDataset>;
        fn world_delete_dataset(&self, _id: &str) -> ApiResult<()>;
        fn world_episodes(&self, _id: &str, _split: Option<Split>, _offset: u64, _limit: u64) -> ApiResult<WorldEpisodePage>;
        fn world_episode(&self, _id: &str, _episode_id: &str) -> ApiResult<WorldEpisodeDetail>;
        fn world_episode_frame(&self, _id: &str, _episode_id: &str, _frame: u32) -> ApiResult<ImageData>;
        fn world_runs(&self) -> ApiResult<WorldRunList>;
        #[allow(dead_code)]
        fn world_run(&self, _id: &str) -> ApiResult<WorldRun>;
        fn world_create_run(&self, _req: &WorldTrainConfig) -> ApiResult<WorldRun>;
        fn world_stop_run(&self, _id: &str) -> ApiResult<WorldRun>;
        fn world_delete_run(&self, _id: &str) -> ApiResult<()>;
        fn world_run_metrics(&self, _id: &str) -> ApiResult<WorldRunMetrics>;
        fn world_models(&self) -> ApiResult<WorldModelList>;
        #[allow(dead_code)]
        fn world_model(&self, _id: &str) -> ApiResult<WorldModel>;
        fn world_eval_model(&self, _id: &str, _req: &WorldEvalRequest) -> ApiResult<WorldEvalReport>;
        fn world_export_model(&self, _id: &str, _req: &WorldExportSpec) -> ApiResult<WorldExportResult>;
        fn world_create_session(&self, _req: &CreateWorldSession) -> ApiResult<WorldSession>;
        fn world_step_session(&self, _id: &str, _req: &WorldStepRequest) -> ApiResult<WorldStepResponse>;
        fn world_reset_session(&self, _id: &str, _req: &WorldResetRequest) -> ApiResult<WorldSession>;
        fn world_rollout_session(&self, _id: &str, _req: &WorldRolloutRequest) -> ApiResult<WorldRolloutResponse>;
        fn world_session_frame(&self, _id: &str, _key: &str) -> ApiResult<ImageData>;
        fn world_delete_session(&self, _id: &str) -> ApiResult<()>;
    }

    unsupported_methods! { no_rl();
        fn rl_agents(&self) -> ApiResult<Vec<LabelAgent>>;
        fn rl_base_models(&self) -> ApiResult<Vec<RlBaseModel>>;
        #[allow(dead_code)]
        fn register_rl_base_model(&self, _req: &RegisterRlBaseModel) -> ApiResult<RlBaseModel>;
        fn rl_envs(&self) -> ApiResult<Vec<RlEnv>>;
        fn generate_rl_envs(&self, _req: &GenerateRlEnvsRequest) -> ApiResult<GenerateRlEnvsResponse>;
        fn delete_rl_env(&self, _id: &str) -> ApiResult<()>;
        fn rl_env_preview(&self, _id: &str, _seed: u64) -> ApiResult<Vec<u8>>;
        fn rl_runs(&self) -> ApiResult<Vec<RlRun>>;
        fn create_rl_run(&self, _cfg: &RlRunConfig) -> ApiResult<RlRun>;
        #[allow(dead_code)]
        fn rl_run(&self, _id: &str) -> ApiResult<RlRun>;
        fn stop_rl_run(&self, _id: &str) -> ApiResult<RlRun>;
        fn delete_rl_run(&self, _id: &str) -> ApiResult<()>;
        fn rl_run_metrics(&self, _id: &str) -> ApiResult<RlRunMetrics>;
        fn rl_run_events(&self, _id: &str) -> ApiResult<RlSubscription>;
        fn rl_policies(&self) -> ApiResult<Vec<RlPolicy>>;
        fn delete_rl_policy(&self, _id: &str) -> ApiResult<()>;
    }
}

fn no_bench() -> ApiError {
    ApiError::new("not_supported", "Vision benchmarks need a real folo serve")
        .with_hint("Start folo serve without --mock, or switch to the built-in demo in Settings.")
}

fn no_world() -> ApiError {
    ApiError::new("not_supported", "This server does not support world models")
        .with_hint("Upgrade folo serve, or switch to the built-in demo in Settings.")
}

fn no_rl() -> ApiError {
    ApiError::new("not_supported", "This server does not support reinforcement learning")
        .with_hint("Upgrade folo serve, or switch to the built-in demo in Settings.")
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
pub type RlSubscription = EventStream<RlEvent>;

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

/// Wire types for `docs/API.md` re-exported from `folo-api`, plus small client-side helpers.
pub mod types {
    pub use folo_api::{
        AmpSupport, Arch, Augment, BBox, BENCH_SEVERITIES, Bench, BenchAccuracy, BenchAxis, BenchBest,
        BenchCalibration, BenchCalibrationBin, BenchCatalog, BenchClassAccuracy, BenchConditionGroup,
        BenchConditionResult, BenchContestant, BenchContestantSpec, BenchDesign, BenchDesigner,
        BenchDetection, BenchEntry, BenchEntryImage, BenchEntryImagePage, BenchEntryList, BenchEntryStatus,
        BenchEvent, BenchGeneration, BenchImage, BenchImagePage, BenchLabelPoint, BenchLabels, BenchList,
        BenchLocalization, BenchLoop, BenchLoopList, BenchLoopPhase, BenchLoopStatus, BenchLoopVerdict,
        BenchPlan, BenchPlanCondition, BenchPrediction, BenchPredictions, BenchProgress, BenchReadiness,
        BenchRemoved, BenchResult, BenchRobustness, BenchSelfLabeling, BenchSeverityPoint, BenchSource,
        BenchSpeed, BenchStudent, BenchmarkReport, BenchmarkRequest, BestEpoch, Capabilities, ClassMetrics,
        CliCommand, CloudAvailability, CloudConnection, CloudConnectionStatus, CloudField, CloudInstance,
        CloudInstanceStatus, CloudOffer, CloudOfferList, CloudPhase, CloudProvider, Compute, Confidence,
        ConnectCloud, CostEstimate, CpuInfo, CreateBench, CreateLabelJob, CreateWorldSession, Dataset,
        DatasetFormat, DatasetStats, DesignBench, EffectiveInference, Epoch, EstimateBasis, EstimatePhase,
        ExportResult, FEATURE_AGENT_LABELING, FEATURE_INFERENCE_PRESETS, FEATURE_INFERENCE_PROFILE,
        FEATURE_RL, FEATURE_VISION_BENCH, FEATURE_WORLD_MODELS, FEATURE_WORLD_RL, GenerateRlEnvsRequest,
        GenerateRlEnvsResponse, GpuBackend, GpuInfo, Head, Health, Histogram, ImageInfo, ImagePage,
        ImageSize, ImportLabelImages, InferPrecision, InferThroughput, InferencePreset,
        InferenceProfileReport, InferenceProfileRequest, InferenceTask, IssueCounts, IssuePage, LabelAgent,
        LabelAgentId, LabelAgentList, LabelCounts, LabelDatasetRequest, LabelEffort, LabelEvent, LabelImage,
        LabelImagePage, LabelImageStatus, LabelImagesAdded, LabelJob, LabelJobList, LabelJobStatus,
        LabelModel, LabelOutcome, LabelRun, LabelScope, LabelSource, LabelUsage, LogLevel, LogLine, Loss,
        MemoryInfo, Model, ModelEval, ModelMetrics, ModelPrecision, ModelSource, OmniPlanObjective,
        Optimizer, PhaseKind, PrCurve, PredictResponse, PresetProfileEntry, QueueAction, QueueRequest,
        RegisterDataset, RegisterRlBaseModel, ResolvedOptimizer, ResolvedTrain, RlBaseModel, RlBaseModelKind,
        RlBaseModelList, RlEnv, RlEnvDifficulty, RlEnvEvalEvent, RlEnvGenerator, RlEnvList, RlEnvScore,
        RlEnvSource, RlEvent, RlPhaseEvent, RlPolicy, RlPolicyList, RlPreset, RlRun, RlRunConfig, RlRunDone,
        RlRunIteration, RlRunList, RlRunMetrics, RlRunPhase, RlRunStatus, RlTransferSummary, Run, RunCloud,
        RunDataset, RunEstimate, RunEvent, RunFailed, RunLogs, RunMetrics, RunSamples, RunStatus, Sample,
        ScoredBox, Split, Splits, StartBenchEntry, StartBenchLoop, StartLabeling, StatusEvent, Step,
        SyntheticDataset, SyntheticWorldDataset, SystemInfo, SystemResponse, TensorCoreSupport,
        ThroughputSource, ThroughputTable, Timing, TrainConfig, TrainThroughput, TransferProgress,
        UpdateBench, UpdateLabelImage, UpdateLabelJob, ValMetrics, WorldAction, WorldActionSpace, WorldArch,
        WorldBestEpoch, WorldDataset, WorldDatasetFormat, WorldDatasetList, WorldDatasetStats, WorldEnvInfo,
        WorldEnvList, WorldEpisodeDetail, WorldEpisodePage, WorldEpisodeSummary, WorldEpoch, WorldEvalReport,
        WorldEvalRequest, WorldExportFormat, WorldExportResult, WorldExportSpec, WorldHorizonMetric,
        WorldLoss, WorldModel, WorldModelList, WorldOdeSolver, WorldResetRequest, WorldRlConfig,
        WorldRlEnvironment, WorldRlExperiment, WorldRlPhase, WorldRlReport, WorldRolloutBranch,
        WorldRolloutRequest, WorldRolloutResponse, WorldRun, WorldRunList, WorldRunMetrics, WorldSession,
        WorldSessionInit, WorldSplits, WorldStep, WorldStepFormat, WorldStepFrame, WorldStepRequest,
        WorldStepResponse, WorldTrainConfig, label_box_revision,
    };

    /// Display labels for wire enums.
    pub trait Label {
        fn label(&self) -> &'static str;
    }

    impl Label for Split {
        fn label(&self) -> &'static str {
            self.as_str()
        }
    }

    macro_rules! impl_label {
        ($( $ty:ident { $( $var:ident => $text:literal ),+ $(,)? } )+) => {$(
            impl Label for $ty {
                fn label(&self) -> &'static str { match self { $( $ty::$var => $text ),+ } }
            }
        )+};
    }

    impl_label! {
        RunStatus { Queued => "Queued", Running => "Running", Stopping => "Stopping", Stopped => "Stopped", Completed => "Completed", Failed => "Failed" }
        DatasetFormat { Auto => "Auto", Yolo => "YOLO", Coco => "COCO" }
        GpuBackend { Vulkan => "Vulkan", Dx12 => "DX12", Metal => "Metal" }
        CloudPhase { Provisioning => "Provisioning", Booting => "Booting", Syncing => "Uploading data", Training => "Training", Collecting => "Collecting weights", Releasing => "Releasing", Released => "Released", Unknown => "In progress" }
        CloudInstanceStatus { Launching => "Launching", Starting => "Starting", Running => "Running", Terminating => "Terminating", Terminated => "Terminated", Lost => "Lost", Unknown => "Unknown" }
        Optimizer { Auto => "auto", Sgd => "sgd", Adamw => "adamw", Musgd => "musgd", Unknown => "unknown" }
        BenchEntryStatus { Queued => "Queued", Running => "Running", Stopping => "Stopping", Done => "Done", Failed => "Failed", Stopped => "Stopped" }
        BenchLoopStatus { Running => "Running", Stopping => "Stopping", Done => "Done", Failed => "Failed", Stopped => "Stopped" }
        BenchLoopPhase { Benchmarking => "Benchmarking", Labeling => "Labeling", Training => "Training" }
        BenchLoopVerdict { Improved => "Improved", Held => "Held", Regressed => "Regressed" }
        BenchConditionGroup { Light => "Light", Blur => "Blur", Noise => "Noise", Medium => "Medium", Digital => "Digital", Geometry => "Geometry" }
        BenchReadiness { Ready => "Ready to self-label", Partial => "Partly ready", NotReady => "Not ready" }
        LabelEffort { Low => "Low", Medium => "Medium", High => "High" }
        WorldOdeSolver { Euler => "Euler", Midpoint => "Midpoint", Heun => "Heun", UniPc2 => "UniPC-2", Unknown => "Unknown" }
        WorldArch { FoloWorldN => "folo-world-n", FoloWorldS => "folo-world-s", FoloWorldM => "folo-world-m", Unknown => "unknown" }
        WorldDatasetFormat { Auto => "Auto", Packed => "Packed", Frames => "Frames", Unknown => "Unknown" }
        WorldExportFormat { FoloF16 => "folo-f16", FoloF32 => "folo-f32", Onnx => "onnx" }
        RlBaseModelKind { Detect => "Detect", World => "World", Omni => "Omni", OmniRl => "RL Policy" }
        RlEnvSource { Builtin => "Built-in", Agent => "Agent", Custom => "Custom" }
        RlEnvDifficulty { Easy => "Easy", Medium => "Medium", Hard => "Hard", Adversarial => "Adversarial" }
        RlRunStatus { Queued => "Queued", Running => "Running", Done => "Done", Failed => "Failed", Stopped => "Stopped" }
        RlRunPhase { Queued => "Queued", PreparingBase => "Preparing base", AdaptingDynamics => "Adapting dynamics", CollectingEpisodes => "Collecting episodes", TrainingRl => "Training RL", Evaluating => "Evaluating", Done => "Done", Failed => "Failed", Stopped => "Stopped" }
        RlPreset { Fast => "Fast", Balanced => "Balanced", Sota => "SOTA" }
        InferencePreset { Fast => "Fast", Balanced => "Balanced", Accurate => "Accurate", Unknown => "Unknown" }
    }

    /// Derived values of a run.
    pub trait RunExt {
        /// Fraction of the planned schedule, using completed epochs when step counts are unavailable.
        fn progress(&self) -> f32;
        /// Whole percent completed, rounded down before reducing precision for drawing.
        fn progress_percent(&self) -> u32;
        fn close_mosaic_epochs(&self) -> u32;
        fn cloud_pending(&self) -> Option<&RunCloud>;
        fn can_continue(&self) -> bool;
        fn never_started(&self) -> bool;
        fn stopped_title(&self) -> String;
        fn stopped_detail(&self) -> &'static str;
        fn failed_epoch(&self) -> u32;
    }

    /// `close_mosaic` capped at half the run, matching `folo-vision`.
    pub fn capped_close_mosaic(close_mosaic: u32, epochs: u32) -> u32 {
        close_mosaic.min(epochs / 2)
    }

    // Same fallback as Studio's runProgress. The server may report the active epoch before its first step.
    fn run_progress(run: &Run) -> f64 {
        let planned = f64::from(run.epochs.max(1));
        if run.steps_per_epoch > 0 {
            (run.step as f64 / (planned * run.steps_per_epoch as f64)).min(1.)
        } else if run.status == RunStatus::Completed {
            1.
        } else {
            (f64::from(run.epoch.saturating_sub(1)) / planned).min(1.)
        }
    }

    impl RunExt for Run {
        fn close_mosaic_epochs(&self) -> u32 {
            if self.config.augment.mosaic <= 0. {
                return self.epochs;
            }
            self.resolved
                .as_ref()
                .and_then(|r| r.close_mosaic)
                .unwrap_or_else(|| capped_close_mosaic(self.config.augment.close_mosaic, self.epochs))
        }
        fn progress(&self) -> f32 {
            run_progress(self) as f32
        }
        fn progress_percent(&self) -> u32 {
            (run_progress(self) * 100. + 1e-9).floor() as u32
        }
        fn failed_epoch(&self) -> u32 {
            let from_steps =
                if self.steps_per_epoch > 0 { self.step.div_ceil(self.steps_per_epoch) } else { 0 };
            self.epoch.max(u32::try_from(from_steps).unwrap_or(u32::MAX))
        }
        fn cloud_pending(&self) -> Option<&RunCloud> {
            self.cloud.as_ref().filter(|c| {
                self.status == RunStatus::Queued
                    && matches!(c.phase, CloudPhase::Provisioning | CloudPhase::Booting | CloudPhase::Syncing)
            })
        }
        fn can_continue(&self) -> bool {
            self.model_id.is_some() || self.best.is_some()
        }
        fn never_started(&self) -> bool {
            self.status == RunStatus::Queued && self.started.is_none() && self.cloud.is_none()
        }
        fn stopped_title(&self) -> String {
            match (self.error_code.as_deref() == Some("interrupted"), self.started.is_some()) {
                (true, true) => "Interrupted: the server stopped during training".into(),
                (true, false) => "Interrupted: the server stopped before it started".into(),
                _ if self.can_continue() => format!("Stopped at epoch {}", self.epoch),
                (_, true) => "Stopped during its first epoch".into(),
                (_, false) => "Stopped before it started".into(),
            }
        }
        fn stopped_detail(&self) -> &'static str {
            match (self.can_continue(), self.model_id.is_some(), self.started.is_some()) {
                (true, true, _) => "The last checkpoint was kept and saved as a model.",
                (true, false, _) => "The last checkpoint was kept.",
                (false, _, true) => "No epoch had finished, so nothing was saved.",
                (false, _, false) => "It never trained, so nothing was saved.",
            }
        }
    }

    /// Local run currently holding the training device (running or stopping), other than `except`.
    pub fn training_now<'a>(runs: &'a [Run], except: &str) -> Option<&'a Run> {
        runs.iter().find(|r| {
            r.id != except
                && r.cloud.is_none()
                && matches!(r.status, RunStatus::Running | RunStatus::Stopping)
        })
    }

    /// Whether a newly queued run waits behind another run rather than starting immediately.
    pub fn waits_to_start(run: &Run, runs: &[Run]) -> bool {
        run.status == RunStatus::Queued
            && (run.queue_position.is_some_and(|p| p > 1)
                || training_now(runs, &run.id).is_some()
                || runs.iter().any(|r| {
                    r.id != run.id
                        && r.cloud.is_none()
                        && r.status == RunStatus::Queued
                        && r.queue_position.is_none()
                }))
    }

    pub trait SplitsExt {
        fn total(&self) -> u64;
    }

    impl SplitsExt for Splits {
        fn total(&self) -> u64 {
            self.train + self.val + self.test
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use crate::api::Backend;

        #[test]
        fn run_contract_failed_stopped_and_queue_rules() {
            let json = r#"{ "id": "run_7d1e", "name": "shapes-n", "status": "running",
              "config": { "name": "shapes-n", "dataset_id": "ds_8f2c", "arch": "folo-n", "epochs": 100,
                "batch": 16, "imgsz": 640, "device": "auto", "optimizer": "auto", "lr0": 0.01,
                "weights": null, "augment": { "mosaic": 1.0, "mixup": 0.0, "hsv": [0.015, 0.7, 0.4],
                "fliplr": 0.5, "scale": 0.5, "translate": 0.1, "close_mosaic": 10 }, "seed": 0 },
              "created": "2026-11-08T06:00:00Z", "started": "2026-11-08T06:00:02Z", "finished": null,
              "epoch": 12, "epochs": 100, "step": 340, "steps_per_epoch": 50, "eta_s": 1840,
              "best": { "epoch": 11, "map50_95": 0.61 }, "device": "RTX 4080 SUPER",
              "model_id": null, "error": null }"#;
            let run: Run = serde_json::from_str(json).unwrap();
            assert!(
                run.status == RunStatus::Running
                    && run.best.as_ref().unwrap().epoch == 11
                    && (run.progress() - 340.0 / 5000.0).abs() < 1e-6
            );

            assert_eq!(run.progress_percent(), 6);
            let mut early = Run { step: 4_999, ..run.clone() };
            assert_eq!(early.progress_percent(), 99);
            early.steps_per_epoch = 0;
            early.epoch = 13;
            assert_eq!(early.progress_percent(), 12);
            early.status = RunStatus::Completed;
            assert_eq!(early.progress(), 1.);

            let base = crate::api::mock::MockBackend::new(4200, true).run("run_a19f").unwrap();
            for ((e, s, spe), want) in
                [((2, 130, 50), 3), ((3, 130, 50), 3), ((2, 100, 50), 2), ((0, 0, 50), 0), ((4, 0, 0), 4)]
            {
                assert_eq!(
                    Run {
                        status: RunStatus::Failed,
                        epoch: e,
                        step: s,
                        steps_per_epoch: spe,
                        ..base.clone()
                    }
                    .failed_epoch(),
                    want
                );
            }

            let stopped = |started: bool, best: bool, code: Option<&str>| Run {
                status: RunStatus::Stopped,
                started: started.then(|| "2026-11-08T06:00:02Z".into()),
                best: if best { base.best } else { None },
                model_id: None,
                error_code: code.map(Into::into),
                ..base.clone()
            };
            let before = stopped(false, false, None);
            assert!(!before.can_continue() && before.stopped_title() == "Stopped before it started");
            assert_eq!(stopped(true, false, None).stopped_title(), "Stopped during its first epoch");
            let kept = stopped(true, true, None);
            assert!(
                kept.can_continue() && kept.stopped_title() == format!("Stopped at epoch {}", kept.epoch)
            );
            assert_eq!(
                stopped(true, true, Some("interrupted")).stopped_title(),
                "Interrupted: the server stopped during training"
            );
            assert_eq!(
                stopped(false, false, Some("interrupted")).stopped_title(),
                "Interrupted: the server stopped before it started"
            );

            let new = Run {
                id: "run_a".into(),
                status: RunStatus::Queued,
                queue_position: Some(1),
                started: None,
                ..run
            };
            let other =
                |id: &str, status, qp| Run { id: id.into(), status, queue_position: qp, ..new.clone() };
            let (done, busy) =
                (other("run_d", RunStatus::Completed, None), other("run_b", RunStatus::Running, None));
            assert!(new.never_started() && !waits_to_start(&new, &[new.clone(), done.clone()]));
            assert!(
                waits_to_start(&new, &[new.clone(), busy.clone()])
                    && training_now(&[new.clone(), busy], "run_a").map(|r| r.id.as_str()) == Some("run_b")
            );
            assert!(waits_to_start(&new, &[new.clone(), other("run_c", RunStatus::Queued, None)]));
            let second = Run { queue_position: Some(2), ..new.clone() };
            assert!(
                waits_to_start(&second, std::slice::from_ref(&second))
                    && !waits_to_start(&Run { status: RunStatus::Running, ..new.clone() }, &[new, done])
            );
        }
    }
}
