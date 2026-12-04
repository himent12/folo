//! Tool arguments and results that are specific to MCP (paging, summaries, the extra fields of `run_status`, ...).
//! Everything else is a `folo-api` type, so the schemas match the HTTP API. See docs/MCP.md. The labeling tools'
//! types are in `label`, the benchmark operations' in `bench`.

use std::collections::BTreeMap;

use folo_api::{
    Arch, BBox, BestEpoch, Capabilities, DatasetFormat, DatasetIssue, Epoch, ExportFormat, GpuInfo, Head,
    IssueCounts, IssueSeverity, LogLine, Loss, ModelMetrics, ModelPrecision, ModelSource, Run, RunStatus,
    Split, Splits, Step, TrainConfig, TrainedWith, ValMetrics,
};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

macro_rules! id_args {
    ($(#[$meta:meta])* $name:ident { $(#[$fmeta:meta])* $field:ident }) => {
        $(#[$meta])*
        #[derive(Debug, Deserialize, JsonSchema)]
        pub struct $name { $(#[$fmeta])* pub $field: String }
    };
}

macro_rules! paged_args {
    ($(#[$meta:meta])* $name:ident $(, $derive:ident)* { $($(#[$fmeta:meta])* pub $field:ident: $ty:ty,)* }) => {
        $(#[$meta])*
        #[derive(Debug, $($derive,)* Deserialize, JsonSchema)]
        pub struct $name {
            $($(#[$fmeta])* pub $field: $ty,)*
            /// `next_cursor` of the previous page; omit for the first page.
            #[serde(default)]
            pub cursor: Option<String>,
            /// Page size (the page may be shorter to stay under the result size limit).
            #[serde(default)]
            #[schemars(range(min = 1, max = 200))]
            pub limit: Option<u32>,
        }
    };
}

macro_rules! args_structs {
    ($($(#[$meta:meta])* $name:ident { $($(#[$fmeta:meta])* pub $field:ident : $ty:ty),* $(,)? })*) => {
        $(
            #[derive(Debug, Deserialize, JsonSchema)]
            $(#[$meta])*
            pub struct $name { $($(#[$fmeta])* pub $field: $ty,)* }
        )*
    };
}

macro_rules! dto_structs {
    ($($(#[$meta:meta])* $name:ident { $($(#[$fmeta:meta])* $vis:vis $field:ident : $ty:ty),* $(,)? })*) => {
        $(
            $(#[$meta])*
            #[derive(Debug, Clone, Serialize, JsonSchema)]
            pub struct $name { $($(#[$fmeta])* $vis $field: $ty,)* }
        )*
    };
}

macro_rules! defaults {
    ($($(#[$meta:meta])* $vis:vis fn $name:ident() -> $ty:ty = $val:expr;)*) => {
        $($(#[$meta])* $vis fn $name() -> $ty { $val })*
    };
}

macro_rules! predict_args_struct {
    (
        $(#[$meta:meta])*
        pub struct $name:ident { $($(#[$sm:meta])* pub $sf:ident: $st:ty,)* }
        after_iou { $($(#[$mm:meta])* pub $mf:ident: $mt:ty,)* }
    ) => {
        $(#[$meta])*
        #[derive(Debug, Deserialize, JsonSchema)]
        pub struct $name {
            /// Model id.
            pub model_id: String,
            $($(#[$sm])* pub $sf: $st,)*
            /// Confidence threshold (default 0.25; mutually exclusive with `thresholds_path`; fallback for classes omitted from `per_class_conf`).
            #[serde(default)] #[schemars(range(min = 0.0, max = 1.0))] pub conf: Option<f32>,
            /// NMS IoU threshold.
            #[serde(default = "folo_api::default_iou")] #[schemars(range(min = 0.0, max = 1.0))] pub iou: f32,
            $($(#[$mm])* pub $mf: $mt,)*
            /// SAHI square tile size in pixels (`>= 1`). Mutually exclusive with `tta`.
            #[serde(default)] #[schemars(range(min = 1))] pub tile: Option<u32>,
            /// Tile overlap ratio in `[0, 1)` (requires `tile`; default 0.2).
            #[serde(default)] pub tile_overlap: Option<f32>,
            /// Run a full-image pass alongside tiles (requires `tile`; default true).
            #[serde(default)] pub tile_full_image: Option<bool>,
            /// Enable Test-Time Augmentation (multi-scale + horizontal flip). Mutually exclusive with `tile`.
            #[serde(default)] pub tta: bool,
            /// TTA scale multipliers (`> 0`; requires `tta: true`; default `[0.83, 1.0, 1.17]`).
            #[serde(default)] pub tta_scales: Option<Vec<f32>>,
            /// Include horizontally flipped views with TTA (requires `tta: true`; default true).
            #[serde(default)] pub tta_hflip: Option<bool>,
            /// Path to a `ThresholdCalibration` JSON file from `folo val --save-thresholds`. Mutually exclusive with `conf` and `per_class_conf`.
            #[serde(default)] pub thresholds_path: Option<String>,
            /// Per-class confidence thresholds (`class_id -> conf` in `0..=1`; unlisted classes use `conf`). Mutually exclusive with `thresholds_path`.
            #[serde(default)] pub per_class_conf: Option<BTreeMap<u32, f32>>,
        }
    };
}

pub mod bench;
pub mod curate;
pub mod label;
pub mod world;
pub use bench::*;
pub use curate::*;
pub use label::*;
pub use world::*;

/// Default page size of list tools.
pub const DEFAULT_LIMIT: u32 = 50;
/// Largest page size of list tools.
pub const MAX_LIMIT: u32 = 200;

/// No arguments.
#[derive(Debug, Default, Deserialize, JsonSchema)]
pub struct NoArgs {}

defaults! {
    fn default_synth_images() -> u64 = 1000;
    fn default_synth_classes() -> Vec<String> = vec!["circle".into(), "square".into(), "triangle".into()];
    fn default_imgsz() -> u32 = 640;
    fn default_log_lines() -> u32 = 20;
    fn default_val_split() -> Split = Split::Val;
}

paged_args! { /// Paging of a list tool.
PageArgs, Default {} }
id_args! { /// `get_dataset`.
DatasetIdArgs { /// Dataset id, e.g. `ds_5a1e`.
    dataset_id } }
id_args! { /// `stop_run`.
RunIdArgs { /// Run id.
    run_id } }
id_args! { /// `cloud_terminate`.
InstanceIdArgs { /// Instance id, e.g. `ci_8a2f` (cloud_instances).
    instance_id } }

paged_args! {
    /// `list_dataset_images`.
    ListImagesArgs {
        /// Dataset id.
        pub dataset_id: String,
        /// Only this split (all splits when omitted).
        #[serde(default)] pub split: Option<Split>,
        /// Only images with at least one box of this class index.
        #[serde(default)] pub class: Option<u32>,
        /// Include the ground-truth boxes of each image.
        #[serde(default)] pub include_boxes: bool,
    }
}

paged_args! {
    /// `list_runs`.
    ListRunsArgs {
        /// Only runs with this status.
        #[serde(default)] pub status: Option<RunStatus>,
    }
}

paged_args! {
    /// `list_dataset_issues`.
    ListIssuesArgs {
        /// Dataset id.
        pub dataset_id: String,
        /// Only this severity (`error`: the loader skips the image; `warning`; `info`: background images).
        #[serde(default)] pub severity: Option<IssueSeverity>,
        /// Only this kind, e.g. `class_overflow`.
        #[serde(default)] pub kind: Option<String>,
    }
}

args_structs! {
    /// `register_dataset`.
    RegisterArgs {
        /// Display name; defaults to the folder name.
        #[serde(default)] pub name: Option<String>,
        /// Dataset folder (absolute, or relative to `--data-dir`).
        pub path: String,
        /// Format; `auto` detects it.
        #[serde(default)] pub format: DatasetFormat,
    }
    /// `create_synthetic_dataset`.
    SyntheticArgs {
        /// Display name.
        pub name: String,
        /// Number of images (split 80 / 20 into train / val).
        #[serde(default = "default_synth_images")] #[schemars(range(min = 1, max = 100_000))] pub images: u64,
        /// Class names; `circle`, `square`, `triangle` and `star` get those shapes.
        #[serde(default = "default_synth_classes")] pub classes: Vec<String>,
        /// Square image side in pixels.
        #[serde(default = "default_imgsz")] #[schemars(range(min = 32, max = 4096))] pub imgsz: u32,
        /// RNG seed.
        #[serde(default)] pub seed: u64,
    }
    /// `train`: a `TrainConfig` (docs/API.md) plus `resume_run_id` and VRAM auto-batch controls.
    TrainArgs {
        /// The training configuration; only `dataset_id` is required (and not even that when resuming).
        #[serde(flatten)] pub config: TrainConfig,
        /// Resume this `stopped` or `failed` run (same id) from its last checkpoint instead of starting a new one. The
        /// other fields must then match the run's config or be omitted (`device` may change).
        #[serde(default)] pub resume_run_id: Option<String>,
        /// Probe GPU VRAM at startup and pick the largest batch size that fits (with gradient accumulation to reach
        /// the target effective batch). Equivalent to passing `batch: "auto"`.
        #[serde(default)] pub auto_batch: Option<bool>,
        /// Target VRAM utilization fraction for auto-batch probing in `0.25..=0.95` (default `0.80`; requires
        /// `batch: "auto"` or `auto_batch: true`).
        #[serde(default)] #[schemars(range(min = 0.25, max = 0.95))] pub auto_batch_target: Option<f64>,
        /// Cloud runs only: maximum automatic spot-preemption retries (`0..=20`, default `3`; `0` disables automatic
        /// spot recovery). Rejected on local runs.
        #[serde(default)] #[schemars(range(min = 0, max = 20))] pub max_preempt_retries: Option<u32>,
    }
    /// `run_status`.
    RunStatusArgs {
        /// Run id.
        pub run_id: String,
        /// How many of the most recent log lines to include.
        #[serde(default = "default_log_lines")] #[schemars(range(min = 0, max = 200))] pub log_lines: u32,
    }
    /// `cloud_offers`.
    CloudOffersArgs {
        /// Connection id, e.g. `cc_4d2a` (cloud_connections).
        pub connection_id: String,
        /// Ask the provider again instead of using the answer of the last minute.
        #[serde(default)] pub refresh: bool,
    }
    /// `reorder_run`: exactly one of `action` and `position` (docs/API.md, `POST /api/runs/{id}/queue`).
    ReorderRunArgs {
        /// Run id of a run waiting in the queue (`queue_position` set).
        pub run_id: String,
        /// `top` / `up` / `down` / `bottom` move it; `start` starts it now when nothing trains, else moves it to the
        /// front (the active run is never preempted).
        #[serde(default)] pub action: Option<folo_api::QueueAction>,
        /// The 1-based place to move it to (1 starts next; past the end means the end).
        #[serde(default)] #[schemars(range(min = 1))] pub position: Option<u32>,
    }
    /// `val`.
    ValArgs {
        /// Model id.
        pub model_id: String,
        /// Dataset id.
        pub dataset_id: String,
        /// Split to evaluate.
        #[serde(default = "default_val_split")] pub split: Split,
        /// Square input size [default: the model's].
        #[serde(default)] pub imgsz: Option<u32>,
        /// Confidence threshold.
        #[serde(default = "folo_api::default_val_conf")] #[schemars(range(min = 0.0, max = 1.0))] pub conf: f32,
        /// NMS IoU threshold.
        #[serde(default = "folo_api::default_iou")] #[schemars(range(min = 0.0, max = 1.0))] pub iou: f32,
        /// Include per-image error diagnosis summary and worst failing images.
        #[serde(default)] pub diagnostics: bool,
        /// Return the worst N failing images (1..=50; implies `diagnostics: true`).
        #[serde(default)] #[schemars(range(min = 1, max = 50))] pub worst: Option<usize>,
        /// Confidence threshold for error diagnosis (default 0.25; requires `diagnostics` or `worst`).
        #[serde(default)] #[schemars(range(min = 0.0, max = 1.0))] pub diag_conf: Option<f32>,
        /// TP IoU threshold for error diagnosis (default 0.50; requires `diagnostics` or `worst`).
        #[serde(default)] #[schemars(range(min = 0.0, max = 1.0))] pub diag_tp_iou: Option<f32>,
        /// Background IoU threshold for error diagnosis (default 0.10; requires `diagnostics` or `worst`).
        #[serde(default)] #[schemars(range(min = 0.0, max = 1.0))] pub diag_bg_iou: Option<f32>,
    }
    /// `export`.
    ExportArgs {
        /// Model id.
        pub model_id: String,
        /// Target format.
        pub format: ExportFormat,
        /// ONNX only: decode inside the graph (one `detections` output instead of the raw head).
        #[serde(default)] pub decode: bool,
        /// ONNX only: symbolic batch, height and width.
        #[serde(default)] pub dynamic: bool,
        /// ONNX only: symbolic batch axis only (`"batch"`, static H/W unless `dynamic_hw` is also true).
        #[serde(default)] pub dynamic_batch: Option<bool>,
        /// ONNX only: symbolic spatial axes only (`"height"`, `"width"`, static batch unless `dynamic_batch` is also true).
        #[serde(default)] pub dynamic_hw: Option<bool>,
        /// ONNX only: f16 weights, input and outputs (the file name gets `-f16`).
        #[serde(default)] pub half: bool,
    }
    /// `compare_runs`.
    CompareArgs {
        /// 2 to 8 run ids.
        #[schemars(length(min = 2, max = 8))] pub run_ids: Vec<String>,
    }
}

predict_args_struct! {
    /// `predict`. Give exactly one image source: `image_path`, `image_base64`, or `dataset_id` + `image_id`.
    pub struct PredictArgs {
        /// An image file (absolute, or relative to `--data-dir`) on the machine running `folo mcp`.
        #[serde(default)] pub image_path: Option<String>,
        /// The image bytes (JPEG, PNG, BMP or WebP), base64-encoded.
        #[serde(default)] pub image_base64: Option<String>,
        /// A dataset image: its dataset id (with `image_id`).
        #[serde(default)] pub dataset_id: Option<String>,
        /// A dataset image: its id (with `dataset_id`).
        #[serde(default)] pub image_id: Option<String>,
    }
    after_iou {
        /// Maximum detections.
        #[serde(default = "folo_api::default_max_det")] #[schemars(range(min = 1, max = 300))] pub max_det: u32,
    }
}

predict_args_struct! {
    /// `predict_batch`. Give `paths` or `glob`; at most 256 images after glob expansion.
    pub struct PredictBatchArgs {
        /// Image files (absolute, or relative to `--data-dir`).
        #[serde(default)] pub paths: Option<Vec<String>>,
        /// A glob such as `D:/photos/*.jpg` (relative patterns are relative to `--data-dir`).
        #[serde(default)] pub glob: Option<String>,
    }
    after_iou {}
}

/// Cloud spot-preemption auto-resume status reported alongside a cloud run.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct CloudPreemptionSummary {
    pub retries: u32,
    pub max_retries: u32,
    pub recovering: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub preempted_instances: Vec<String>,
}

/// Wall time of a batch.
#[derive(Debug, Clone, Copy, Serialize, JsonSchema)]
pub struct BatchTiming {
    pub total_ms: f64,
    pub mean_ms: f64,
}

dto_structs! {
    /// `train` result.
    TrainResult {
        /// The new (or resumed) run.
        pub run_id: String,
        /// Its status (`queued` right after creation or resuming).
        pub status: RunStatus,
    }
    /// `reorder_run` result.
    ReorderResult {
        /// The moved run.
        pub run_id: String,
        /// Its status (`queued`, or `running` when `start` found the slot free).
        pub status: RunStatus,
        /// Its new 1-based place in the queue; `null` once it started.
        pub queue_position: Option<u32>,
    }
    /// `run_status` result: the run plus its latest step, epoch and log lines.
    RunStatusResult {
        /// The run.
        #[serde(flatten)] pub run: Run,
        /// Cloud spot-preemption retry count and recovery state (cloud runs only).
        #[serde(skip_serializing_if = "Option::is_none")] pub cloud_preemption: Option<CloudPreemptionSummary>,
        /// The latest optimizer step, if any.
        pub last_step: Option<Step>,
        /// The latest validated epoch, if any.
        pub last_epoch: Option<Epoch>,
        /// The run's distinct `warn` log lines, oldest first (at most 5): for example a run too short to learn
        /// from (docs/MODEL.md §8.4) or skipped non-finite batches. Left out when there are none.
        #[serde(skip_serializing_if = "Vec::is_empty")] pub warnings: Vec<String>,
        /// The most recent log lines, oldest first (fewer than asked when the result would exceed the size limit).
        pub log: Vec<LogLine>,
    }
    /// One image `predict_batch` could not process.
    BatchFailure { pub path: String, pub code: String, pub message: String }
    /// `predict_batch` result: summaries only; the per-image boxes are at `details_uri`.
    PredictBatchResult {
        /// Id of the batch (`folo://predictions/{batch_id}`).
        pub batch_id: String,
        /// Images processed.
        pub processed: u64,
        /// Images that failed (at most 50 listed; `failed_total` counts all).
        pub failed: Vec<BatchFailure>,
        /// All failures.
        pub failed_total: u64,
        /// Boxes over all images.
        pub boxes_total: u64,
        /// Boxes per class name.
        pub per_class_counts: BTreeMap<String, u64>,
        /// Timing.
        pub timing: BatchTiming,
        /// Resource with the per-image boxes.
        pub details_uri: String,
    }
    /// One run in `compare_runs`.
    CompareEntry {
        pub run_id: String, pub name: String, pub status: RunStatus, pub arch: Arch,
        pub epochs_done: u32, pub epochs: u32, pub best: Option<BestEpoch>,
        pub best_metrics: Option<ModelMetrics>, pub final_train_loss: Option<Loss>, pub duration_s: f64,
    }
    /// `compare_runs` result.
    CompareResult {
        /// The runs, in the order asked.
        pub runs: Vec<CompareEntry>,
        /// TrainConfig fields that differ between the runs (dotted paths such as `augment.mosaic`), each with one
        /// value per run in the same order.
        pub config_diff: BTreeMap<String, Vec<serde_json::Value>>,
    }
    /// `list_datasets` item.
    DatasetSummary {
        pub id: String, pub name: String, pub format: DatasetFormat,
        pub num_classes: usize, pub classes: Vec<String>, pub splits: Splits,
    }
    /// `get_dataset` result: the dataset with stats, plus its most serious issues.
    DatasetDetail {
        /// The dataset, with `stats`.
        #[serde(flatten)] pub dataset: folo_api::Dataset,
        /// Errors, then warnings, each in dataset order (at most 50; infos are only counted). `list_dataset_issues`
        /// pages through all of them.
        pub issues: Vec<DatasetIssue>,
        /// All issues, infos included.
        pub issues_total: u64,
        /// All issues by severity and by kind.
        pub issue_counts: IssueCounts,
    }
    /// `list_dataset_issues` result: a page of issues plus the counts of all of them.
    IssuesPage {
        /// This page, in dataset order.
        pub items: Vec<DatasetIssue>,
        /// Pass as `cursor` to get the next page; `null` on the last page.
        pub next_cursor: Option<String>,
        /// Issues matching the filter over all pages.
        pub total: u64,
        /// All issues of the dataset by severity and by kind, whatever the filter.
        pub counts: IssueCounts,
    }
    /// `list_dataset_images` item.
    ImageSummary {
        pub image_id: String, pub file: String, pub split: Split, pub width: u32, pub height: u32,
        #[serde(skip_serializing_if = "Option::is_none")] pub boxes: Option<Vec<BBox>>,
    }
    /// `list_models` item.
    ModelSummary {
        pub id: String, pub name: String, pub arch: Arch, pub arch_name: String, pub imgsz: u32,
        pub num_classes: usize, pub classes: Vec<String>, pub metrics: Option<ModelMetrics>,
        pub head: Head, pub trained_with: Option<TrainedWith>,
        #[serde(skip_serializing_if = "Option::is_none")] pub precision: Option<ModelPrecision>,
        #[serde(skip_serializing_if = "Option::is_none")] pub fused: Option<bool>,
        #[serde(skip_serializing_if = "Option::is_none")] pub source: Option<ModelSource>,
        #[serde(skip_serializing_if = "Option::is_none")] pub about: Option<String>,
    }
    /// CPU SIMD capabilities and active INT8 Q8 kernel tier.
    CpuSimdInfo {
        pub avx2: bool, pub avx_vnni: bool, pub avx512_vnni: bool,
        pub neon: bool, pub int8_fast: bool, pub int8_kernel: String,
    }
    /// CPU of the machine running `folo mcp`.
    CpuDevice {
        pub name: String, pub threads: u32, pub memory_bytes: u64,
        #[serde(skip_serializing_if = "Option::is_none")] pub simd: Option<CpuSimdInfo>,
    }
    /// Compute devices.
    Devices { pub cpu: CpuDevice, pub gpus: Vec<GpuInfo> }
    /// One model scale.
    ScaleInfo { pub arch: Arch, pub params: u64, pub gflops_640: f64, pub gflops_320: f64 }
    /// `folo_info` result.
    FoloInfo {
        /// FOLO version.
        pub version: String,
        /// `embedded`, `mock` or `proxy`.
        pub mode: String,
        /// The `folo serve` this server forwards to (proxy mode).
        pub server: Option<String>,
        /// Where FOLO keeps datasets, runs, models and exports, with `/` separators. In proxy mode the server's
        /// (`/api/system`'s `data_dir`; `null` for a server too old to report it).
        pub data_dir: Option<String>,
        /// Mutating tools are disabled.
        pub read_only: bool,
        /// Input paths must be inside `data_dir`.
        pub confine: bool,
        /// Devices of this machine (of the server's machine in proxy mode).
        pub devices: Devices,
        /// What runs with `device: auto` can use: f16 inference, tensor cores, mixed-precision training (`amp`, with
        /// the reason when it is not available). `/api/system`'s `capabilities` (`null` from a server too old to
        /// report it).
        pub capabilities: Option<Capabilities>,
        /// Model scales.
        pub scales: Vec<ScaleInfo>,
    }
}

/// A page of a list tool.
#[derive(Debug, Serialize, JsonSchema)]
pub struct Page<T> {
    /// This page.
    pub items: Vec<T>,
    /// Pass as `cursor` to get the next page; `null` on the last page.
    pub next_cursor: Option<String>,
    /// Matching items over all pages.
    pub total: u64,
}

/// Rebuilds the summary of a val report (kept here so `compare_runs` and `val` describe metrics the same way).
pub fn metrics_of(v: &ValMetrics) -> ModelMetrics {
    ModelMetrics {
        map50: v.map50,
        map50_95: v.map50_95,
        precision: v.precision,
        recall: v.recall,
        best_f1_conf: v.best_f1_conf,
    }
}
