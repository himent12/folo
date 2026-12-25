//! Tool arguments and results that are specific to MCP (paging, summaries, the extra fields of `run_status`, ...).
//! Everything else is a `folo-api` type, so the schemas match the HTTP API. See docs/MCP.md. The labeling tools'
//! types are in `label`, the benchmark operations' in `bench`.

use std::collections::BTreeMap;

use folo_api::{
    Arch, BBox, BestEpoch, Capabilities, DatasetFormat, DatasetIssue, EffectiveInference, Epoch,
    ExportFormat, GpuInfo, Head, InferencePreset, InferenceTask, IssueCounts, IssueSeverity, LogLine, Loss,
    ModelMetrics, ModelPrecision, ModelSource, ModelV2Config, Run, RunStatus, Split, Splits, Step,
    TrainConfig, TrainedWith, ValMetrics,
};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

macro_rules! id_args {
    ($($(#[$meta:meta])* $name:ident { $field:ident => $doc:literal })*) => {
        $(
            $(#[$meta])*
            #[derive(Debug, Deserialize, JsonSchema)]
            pub struct $name { #[doc = $doc] pub $field: String }
        )*
    };
}

macro_rules! paged_args {
    ($($(#[$meta:meta])* $name:ident $(, $derive:ident)* { $($(#[$fmeta:meta])* $field:ident : $ty:ty => $doc:literal),* $(,)? })*) => {
        $(
            $(#[$meta])*
            #[derive(Debug, $($derive,)* Deserialize, JsonSchema)]
            pub struct $name {
                $(#[doc = $doc] $(#[$fmeta])* pub $field: $ty,)*
                /// `next_cursor` of the previous page; omit for the first page.
                #[serde(default)]
                pub cursor: Option<String>,
                /// Page size (the page may be shorter to stay under the result size limit).
                #[serde(default)]
                #[schemars(range(min = 1, max = 200))]
                pub limit: Option<u32>,
            }
        )*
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

macro_rules! mcp_args {
    ($($(#[$meta:meta])* $name:ident { $($(#[$fmeta:meta])* $field:ident : $ty:ty => $doc:literal),* $(,)? })*) => {
        $(
            #[derive(Debug, Deserialize, JsonSchema)]
            $(#[$meta])*
            pub struct $name { $(#[doc = $doc] $(#[$fmeta])* pub $field: $ty,)* }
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

macro_rules! mcp_dto {
    ($($(#[$meta:meta])* $name:ident { $($(#[$fmeta:meta])* $field:ident : $ty:ty => $doc:literal),* $(,)? })*) => {
        $(
            $(#[$meta])*
            #[derive(Debug, Clone, Serialize, JsonSchema)]
            pub struct $name { $(#[doc = $doc] $(#[$fmeta])* pub $field: $ty,)* }
        )*
    };
}

macro_rules! defaults {
    ($($(#[$meta:meta])* $vis:vis fn $name:ident($($arg:ident: $aty:ty),*) -> $ty:ty = $val:expr;)*) => {
        $($(#[$meta])* $vis fn $name($($arg: $aty),*) -> $ty { $val })*
    };
}

/// Post-NMS box fusion rule override for MCP `predict`, `predict_batch`, and `val`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, JsonSchema)]
#[serde(rename_all = "kebab-case")]
pub enum BoxFusionArg {
    /// Disable box fusion.
    None,
    /// Confidence-weighted cluster voting.
    Vote,
    /// DFL-sharpness-weighted cluster fusion.
    Dfl,
    /// Soft-exponent box fusion.
    Sebf,
    /// Squared-weight box fusion.
    W2,
}

impl From<BoxFusionArg> for folo_server::store::BoxFusion {
    fn from(v: BoxFusionArg) -> Self {
        match v {
            BoxFusionArg::None => Self::None,
            BoxFusionArg::Vote => Self::Vote,
            BoxFusionArg::Dfl => Self::Dfl,
            BoxFusionArg::Sebf => Self::Sebf,
            BoxFusionArg::W2 => Self::W2,
        }
    }
}

/// Post-NMS score recalibration rule override for MCP `predict`, `predict_batch`, and `val`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, JsonSchema)]
#[serde(rename_all = "kebab-case")]
pub enum ScoreRuleArg {
    /// Raw classifier score.
    None,
    /// Cluster consensus rescoring.
    Consensus,
    /// Expected localization confidence.
    Elc,
    /// DFL consensus rescoring.
    DflConsensus,
    /// DFL repulsion rescoring.
    DflRepulse,
    /// DFL calibrated geometric reliability.
    DflCgr,
    /// DFL CGR with DIoU weighting.
    DflCgrDiou,
    /// Analytical DFL-Loop rescoring.
    DflLoop,
    /// Frozen COCO-fitted DFL-Rank rescoring.
    DflRank,
}

impl From<ScoreRuleArg> for folo_server::store::ScoreRule {
    fn from(v: ScoreRuleArg) -> Self {
        match v {
            ScoreRuleArg::None => Self::None,
            ScoreRuleArg::Consensus => Self::Consensus,
            ScoreRuleArg::Elc => Self::Elc,
            ScoreRuleArg::DflConsensus => Self::DflConsensus,
            ScoreRuleArg::DflRepulse => Self::DflRepulse,
            ScoreRuleArg::DflCgr => Self::DflCgr,
            ScoreRuleArg::DflCgrDiou => Self::DflCgrDiou,
            ScoreRuleArg::DflLoop => Self::DflLoop,
            ScoreRuleArg::DflRank => Self::DflRank,
        }
    }
}

macro_rules! predict_args_struct {
    (
        $(#[$meta:meta])*
        pub struct $name:ident { $($(#[$sm:meta])* $sf:ident : $st:ty => $sdoc:literal,)* }
        after_iou { $($(#[$mm:meta])* $mf:ident : $mt:ty => $mdoc:literal,)* }
    ) => {
        $(#[$meta])*
        #[derive(Debug, Deserialize, JsonSchema)]
        pub struct $name {
            #[doc = "Model id."] pub model_id: String,
            $(#[doc = $sdoc] $(#[$sm])* pub $sf: $st,)*
            #[doc = "Preset (`fast`, `balanced`, `accurate`); default `balanced` unless legacy postproc overrides are set."]
            #[serde(default)] pub preset: Option<InferencePreset>,
            #[doc = "Confidence threshold (default 0.25; exclusive with `thresholds_path`)."]
            #[serde(default)] #[schemars(range(min = 0.0, max = 1.0))] pub conf: Option<f32>,
            #[doc = "NMS IoU threshold override (`0..=1`)."]
            #[serde(default)] #[schemars(range(min = 0.0, max = 1.0))] pub iou: Option<f32>,
            $(#[doc = $mdoc] $(#[$mm])* pub $mf: $mt,)*
            #[doc = "Rectangular letterbox override (default true; false forces square)."]
            #[serde(default)] pub rect: Option<bool>,
            #[doc = "Box fusion override (`none`, `vote`, `dfl`, `sebf`, `w2`)."]
            #[serde(default)] pub fusion: Option<BoxFusionArg>,
            #[doc = "Fusion cluster IoU threshold (`0..=1`)."]
            #[serde(default)] #[schemars(range(min = 0.0, max = 1.0))] pub fusion_iou: Option<f32>,
            #[doc = "Score rescoring rule override."]
            #[serde(default)] pub score: Option<ScoreRuleArg>,
            #[doc = "NMS rule (`standard`, `diou`, `soft_linear`, `soft_gaussian`, `matrix_linear`, `matrix_gaussian`)."]
            #[serde(default)] pub nms_kind: Option<String>,
            #[doc = "v2 IoU-head fusion exponent (`[0, 1)`)."]
            #[serde(default)] #[schemars(range(min = 0.0, max = 1.0))] pub iou_alpha: Option<f32>,
            #[doc = "Single-pass RGB edge refinement override (exclusive with `tile`/`tta`)."]
            #[serde(default)] pub refine_edges: Option<bool>,
            #[doc = "SAHI square tile size in pixels (`>= 1`). Mutually exclusive with `tta`."]
            #[serde(default)] #[schemars(range(min = 1))] pub tile: Option<u32>,
            #[doc = "Tile overlap ratio in `[0, 1)` (requires `tile`; default 0.2)."]
            #[serde(default)] pub tile_overlap: Option<f32>,
            #[doc = "Run a full-image pass alongside tiles (requires `tile`; default true)."]
            #[serde(default)] pub tile_full_image: Option<bool>,
            #[doc = "Enable Test-Time Augmentation (multi-scale + horizontal flip). Mutually exclusive with `tile`."]
            #[serde(default)] pub tta: bool,
            #[doc = "TTA scale multipliers (`> 0`; requires `tta: true`; default `[0.83, 1.0, 1.17]`)."]
            #[serde(default)] pub tta_scales: Option<Vec<f32>>,
            #[doc = "Include horizontally flipped views with TTA (requires `tta: true`; default true)."]
            #[serde(default)] pub tta_hflip: Option<bool>,
            #[doc = "Path to a `ThresholdCalibration` JSON file from `folo val --save-thresholds`. Mutually exclusive with `conf` and `per_class_conf`."]
            #[serde(default)] pub thresholds_path: Option<String>,
            #[doc = "Per-class confidence thresholds (`class_id -> conf` in `0..=1`; unlisted classes use `conf`). Mutually exclusive with `thresholds_path`."]
            #[serde(default)] pub per_class_conf: Option<BTreeMap<u32, f32>>,
        }
    };
}

pub mod bench;
pub mod curate;
pub mod label;
pub mod omni;
pub mod world;
pub use bench::*;
pub use curate::*;
pub use label::*;
pub use omni::*;
pub use world::*;

/// Default page size of list tools.
pub const DEFAULT_LIMIT: u32 = 50;
/// Largest page size of list tools.
pub const MAX_LIMIT: u32 = 200;

/// No arguments.
#[derive(Debug, Default, Deserialize, JsonSchema)]
pub struct NoArgs {}

defaults! {
    pub(crate) fn default_true() -> bool = true;
    fn default_synth_images() -> u64 = 1000;
    fn default_synth_classes() -> Vec<String> = vec!["circle".into(), "square".into(), "triangle".into()];
    fn default_imgsz() -> u32 = 640;
    fn default_log_lines() -> u32 = 20;
    fn default_val_split() -> Split = Split::Val;
}

id_args! {
    /// `get_dataset`.
    DatasetIdArgs { dataset_id => "Dataset id, e.g. `ds_5a1e`." }
    /// `stop_run`.
    RunIdArgs { run_id => "Run id." }
    /// `cloud_terminate`.
    InstanceIdArgs { instance_id => "Instance id, e.g. `ci_8a2f` (cloud_instances)." }
}

paged_args! {
    /// Paging of a list tool.
    PageArgs, Default {}
    /// `list_dataset_images`.
    ListImagesArgs {
        dataset_id: String => "Dataset id.",
        #[serde(default)] split: Option<Split> => "Only this split (all splits when omitted).",
        #[serde(default)] class: Option<u32> => "Only images with at least one box of this class index.",
        #[serde(default)] include_boxes: bool => "Include the ground-truth boxes of each image.",
    }
    /// `list_runs`.
    ListRunsArgs {
        #[serde(default)] status: Option<RunStatus> => "Only runs with this status.",
    }
    /// `list_dataset_issues`.
    ListIssuesArgs {
        dataset_id: String => "Dataset id.",
        #[serde(default)] severity: Option<IssueSeverity> => "Only this severity (`error`: the loader skips the image; `warning`; `info`: background images).",
        #[serde(default)] kind: Option<String> => "Only this kind, e.g. `class_overflow`.",
    }
}

mcp_args! {
    /// `register_dataset`.
    RegisterArgs {
        #[serde(default)] name: Option<String> => "Display name; defaults to the folder name.",
        path: String => "Dataset folder (absolute, or relative to `--data-dir`).",
        #[serde(default)] format: DatasetFormat => "Format; `auto` detects it.",
    }
    /// `create_synthetic_dataset`.
    SyntheticArgs {
        name: String => "Display name.",
        #[serde(default = "default_synth_images")] #[schemars(range(min = 1, max = 100_000))] images: u64 => "Number of images (split 80 / 20 into train / val).",
        #[serde(default = "default_synth_classes")] classes: Vec<String> => "Class names; `circle`, `square`, `triangle` and `star` get those shapes.",
        #[serde(default = "default_imgsz")] #[schemars(range(min = 32, max = 4096))] imgsz: u32 => "Square image side in pixels.",
        #[serde(default)] seed: u64 => "RNG seed.",
    }
    /// `train`: a `TrainConfig` (docs/API.md) plus `resume_run_id` and VRAM auto-batch controls.
    TrainArgs {
        #[serde(flatten)] config: TrainConfig => "The training configuration; only `dataset_id` is required (and not even that when resuming).",
        #[serde(default)] resume_run_id: Option<String> => "Resume this `stopped` or `failed` run (same id) from its last checkpoint instead of starting a new one. The\nother fields must then match the run's config or be omitted (`device` may change).",
        #[serde(default)] auto_batch: Option<bool> => "Probe GPU VRAM at startup and pick the largest batch size that fits (with gradient accumulation to reach\nthe target effective batch). Equivalent to passing `batch: \"auto\"`.",
        #[serde(default)] #[schemars(range(min = 0.25, max = 0.95))] auto_batch_target: Option<f64> => "Target VRAM utilization fraction for auto-batch probing in `0.25..=0.95` (default `0.80`; requires\n`batch: \"auto\"` or `auto_batch: true`).",
        #[serde(default)] #[schemars(range(min = 0, max = 20))] max_preempt_retries: Option<u32> => "Cloud runs only: maximum automatic spot-preemption retries (`0..=20`, default `3`; `0` disables automatic\nspot recovery). Rejected on local runs.",
    }
    /// `run_status`.
    RunStatusArgs {
        run_id: String => "Run id.",
        #[serde(default = "default_log_lines")] #[schemars(range(min = 0, max = 200))] log_lines: u32 => "How many of the most recent log lines to include.",
    }
    /// `cloud_offers`.
    CloudOffersArgs {
        connection_id: String => "Connection id, e.g. `cc_4d2a` (cloud_connections).",
        #[serde(default)] refresh: bool => "Ask the provider again instead of using the answer of the last minute.",
    }
    /// `reorder_run`: exactly one of `action` and `position` (docs/API.md, `POST /api/runs/{id}/queue`).
    ReorderRunArgs {
        run_id: String => "Run id of a run waiting in the queue (`queue_position` set).",
        #[serde(default)] action: Option<folo_api::QueueAction> => "`top` / `up` / `down` / `bottom` move it; `start` starts it now when nothing trains, else moves it to the\nfront (the active run is never preempted).",
        #[serde(default)] #[schemars(range(min = 1))] position: Option<u32> => "The 1-based place to move it to (1 starts next; past the end means the end).",
    }
    /// `val`.
    ValArgs {
        model_id: String => "Model id.",
        dataset_id: String => "Dataset id.",
        #[serde(default = "default_val_split")] split: Split => "Split to evaluate.",
        #[serde(default)] imgsz: Option<u32> => "Square input size [default: the model's].",
        #[serde(default)] preset: Option<InferencePreset> => "Inference preset (`fast`, `balanced`, `accurate`). Defaults to `balanced` when no legacy post-processing overrides are given.",
        #[serde(default)] #[schemars(range(min = 0.0, max = 1.0))] conf: Option<f32> => "Confidence threshold override (default 0.001).",
        #[serde(default)] #[schemars(range(min = 0.0, max = 1.0))] iou: Option<f32> => "NMS IoU threshold override (defaults from `preset`).",
        #[serde(default)] rect: Option<bool> => "Rectangular letterbox override (default false square for val).",
        #[serde(default)] fusion: Option<BoxFusionArg> => "Post-NMS box fusion override.",
        #[serde(default)] #[schemars(range(min = 0.0, max = 1.0))] fusion_iou: Option<f32> => "Cluster IoU threshold override for box fusion.",
        #[serde(default)] score: Option<ScoreRuleArg> => "Post-NMS score rule override.",
        #[serde(default)] nms_kind: Option<String> => "NMS suppression rule override.",
        #[serde(default)] #[schemars(range(min = 0.0, max = 1.0))] iou_alpha: Option<f32> => "FOLO v2 localization-quality fusion exponent override.",
        #[serde(default)] refine_edges: Option<bool> => "Single-pass RGB edge refinement override.",
        #[serde(default)] diagnostics: bool => "Include per-image error diagnosis summary and worst failing images.",
        #[serde(default)] #[schemars(range(min = 1, max = 50))] worst: Option<usize> => "Return the worst N failing images (1..=50; implies `diagnostics: true`).",
        #[serde(default)] #[schemars(range(min = 0.0, max = 1.0))] diag_conf: Option<f32> => "Confidence threshold for error diagnosis (default 0.25; requires `diagnostics` or `worst`).",
        #[serde(default)] #[schemars(range(min = 0.0, max = 1.0))] diag_tp_iou: Option<f32> => "TP IoU threshold for error diagnosis (default 0.50; requires `diagnostics` or `worst`).",
        #[serde(default)] #[schemars(range(min = 0.0, max = 1.0))] diag_bg_iou: Option<f32> => "Background IoU threshold for error diagnosis (default 0.10; requires `diagnostics` or `worst`).",
    }
    /// `profile_model`.
    ProfileModelArgs {
        model_id: String => "Model id.",
        #[serde(default)] budget_ms: Option<f64> => "Target per-image latency budget in ms (null recommends the checkpoint default).",
        #[serde(default)] override_preset: Option<InferencePreset> => "Explicit preset override (`selected` honors this while reporting `recommended`).",
        #[serde(default)] task: Option<InferenceTask> => "Task defaults to profile (`predict` or `val`; default `predict`).",
        #[serde(default)] #[schemars(range(min = 32, max = 2048))] imgsz: Option<u32> => "Input size override (multiple of 32 in 32..=2048).",
        #[serde(default)] rect: Option<bool> => "Rectangular letterbox override.",
        #[serde(default)] #[schemars(range(min = 0.0, max = 1.0))] conf: Option<f32> => "Confidence threshold override.",
        #[serde(default)] #[schemars(range(min = 1, max = 3000))] max_det: Option<u32> => "Maximum detections override (1..=3000).",
        #[serde(default)] #[schemars(range(min = 0, max = 20))] warmup: Option<u32> => "Warmup passes per distinct preset (0..=20).",
        #[serde(default)] #[schemars(range(min = 1, max = 100))] repeats: Option<u32> => "Timed repeats per preset (1..=100).",
        #[serde(default)] dataset_id: Option<String> => "Optional dataset id for a real probe image (requires `image_id`).",
        #[serde(default)] image_id: Option<String> => "Optional image id within `dataset_id` for a real probe image.",
    }
    /// `export`.
    ExportArgs {
        model_id: String => "Model id.",
        format: ExportFormat => "Target format.",
        #[serde(default)] decode: bool => "ONNX only: decode inside the graph (one `detections` output instead of the raw head).",
        #[serde(default)] dynamic: bool => "ONNX only: symbolic batch, height and width.",
        #[serde(default)] dynamic_batch: Option<bool> => "ONNX only: symbolic batch axis only (`\"batch\"`, static H/W unless `dynamic_hw` is also true).",
        #[serde(default)] dynamic_hw: Option<bool> => "ONNX only: symbolic spatial axes only (`\"height\"`, `\"width\"`, static batch unless `dynamic_batch` is also true).",
        #[serde(default)] half: bool => "ONNX only: f16 weights, input and outputs (the file name gets `-f16`).",
    }
    /// `compare_runs`.
    CompareArgs {
        #[schemars(length(min = 2, max = 8))] run_ids: Vec<String> => "2 to 8 run ids.",
    }
}

predict_args_struct! {
    /// `predict`. Give exactly one image source: `image_path`, `image_base64`, or `dataset_id` + `image_id`.
    pub struct PredictArgs {
        #[serde(default)] image_path: Option<String> => "An image file (absolute, or relative to `--data-dir`) on the machine running `folo mcp`.",
        #[serde(default)] image_base64: Option<String> => "The image bytes (JPEG, PNG, BMP or WebP), base64-encoded.",
        #[serde(default)] dataset_id: Option<String> => "A dataset image: its dataset id (with `image_id`).",
        #[serde(default)] image_id: Option<String> => "A dataset image: its id (with `dataset_id`).",
    }
    after_iou {
        #[serde(default)] #[schemars(range(min = 1, max = 300))] max_det: Option<u32> => "Maximum detections (default 300).",
    }
}

predict_args_struct! {
    /// `predict_batch`. Give `paths` or `glob`; at most 256 images after glob expansion.
    pub struct PredictBatchArgs {
        #[serde(default)] paths: Option<Vec<String>> => "Image files (absolute, or relative to `--data-dir`).",
        #[serde(default)] glob: Option<String> => "A glob such as `D:/photos/*.jpg` (relative patterns are relative to `--data-dir`).",
    }
    after_iou {}
}

dto_structs! {
    /// Cloud spot-preemption auto-resume status reported alongside a cloud run.
    #[derive(Deserialize)]
    CloudPreemptionSummary {
        pub retries: u32, pub max_retries: u32, pub recovering: bool,
        #[serde(default, skip_serializing_if = "Vec::is_empty")] pub preempted_instances: Vec<String>,
    }
    /// Wall time of a batch.
    #[derive(Copy)]
    BatchTiming { pub total_ms: f64, pub mean_ms: f64 }
    /// One image `predict_batch` could not process.
    BatchFailure { pub path: String, pub code: String, pub message: String }
    /// One run in `compare_runs`.
    CompareEntry {
        pub run_id: String, pub name: String, pub status: RunStatus, pub arch: Arch,
        pub epochs_done: u32, pub epochs: u32, pub best: Option<BestEpoch>,
        pub best_metrics: Option<ModelMetrics>, pub final_train_loss: Option<Loss>, pub duration_s: f64,
    }
    /// `list_datasets` item.
    DatasetSummary {
        pub id: String, pub name: String, pub format: DatasetFormat,
        pub num_classes: usize, pub classes: Vec<String>, pub splits: Splits,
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
        #[serde(skip_serializing_if = "Option::is_none")] pub v2: Option<ModelV2Config>,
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
}

mcp_dto! {
    /// `train` result.
    TrainResult {
        run_id: String => "The new (or resumed) run.",
        status: RunStatus => "Its status (`queued` right after creation or resuming).",
    }
    /// `reorder_run` result.
    ReorderResult {
        run_id: String => "The moved run.",
        status: RunStatus => "Its status (`queued`, or `running` when `start` found the slot free).",
        queue_position: Option<u32> => "Its new 1-based place in the queue; `null` once it started.",
    }
    /// `run_status` result: the run plus its latest step, epoch and log lines.
    RunStatusResult {
        #[serde(flatten)] run: Run => "The run.",
        #[serde(skip_serializing_if = "Option::is_none")] cloud_preemption: Option<CloudPreemptionSummary> => "Cloud spot-preemption retry count and recovery state (cloud runs only).",
        last_step: Option<Step> => "The latest optimizer step, if any.",
        last_epoch: Option<Epoch> => "The latest validated epoch, if any.",
        #[serde(skip_serializing_if = "Vec::is_empty")] warnings: Vec<String> => "The run's distinct `warn` log lines, oldest first (at most 5): for example a run too short to learn\nfrom (docs/MODEL.md §8.4) or skipped non-finite batches. Left out when there are none.",
        log: Vec<LogLine> => "The most recent log lines, oldest first (fewer than asked when the result would exceed the size limit).",
    }
    /// `predict_batch` result: summaries only; the per-image boxes are at `details_uri`.
    PredictBatchResult {
        batch_id: String => "Id of the batch (`folo://predictions/{batch_id}`).",
        processed: u64 => "Images processed.",
        failed: Vec<BatchFailure> => "Images that failed (at most 50 listed; `failed_total` counts all).",
        failed_total: u64 => "All failures.",
        boxes_total: u64 => "Boxes over all images.",
        per_class_counts: BTreeMap<String, u64> => "Boxes per class name.",
        timing: BatchTiming => "Timing.",
        details_uri: String => "Resource with the per-image boxes.",
        #[serde(skip_serializing_if = "Option::is_none")] effective: Option<EffectiveInference> => "Effective inference settings resolved for this batch.",
    }
    /// `compare_runs` result.
    CompareResult {
        runs: Vec<CompareEntry> => "The runs, in the order asked.",
        config_diff: BTreeMap<String, Vec<serde_json::Value>> => "TrainConfig fields that differ between the runs (dotted paths such as `augment.mosaic`), each with one\nvalue per run in the same order.",
    }
    /// `get_dataset` result: the dataset with stats, plus its most serious issues.
    DatasetDetail {
        #[serde(flatten)] dataset: folo_api::Dataset => "The dataset, with `stats`.",
        issues: Vec<DatasetIssue> => "Errors, then warnings, each in dataset order (at most 50; infos are only counted). `list_dataset_issues`\npages through all of them.",
        issues_total: u64 => "All issues, infos included.",
        issue_counts: IssueCounts => "All issues by severity and by kind.",
    }
    /// `list_dataset_issues` result: a page of issues plus the counts of all of them.
    IssuesPage {
        items: Vec<DatasetIssue> => "This page, in dataset order.",
        next_cursor: Option<String> => "Pass as `cursor` to get the next page; `null` on the last page.",
        total: u64 => "Issues matching the filter over all pages.",
        counts: IssueCounts => "All issues of the dataset by severity and by kind, whatever the filter.",
    }
    /// `folo_info` result.
    FoloInfo {
        version: String => "FOLO version.",
        mode: String => "`embedded`, `mock` or `proxy`.",
        server: Option<String> => "The `folo serve` this server forwards to (proxy mode).",
        data_dir: Option<String> => "Where FOLO keeps datasets, runs, models and exports, with `/` separators. In proxy mode the server's\n(`/api/system`'s `data_dir`; `null` for a server too old to report it).",
        read_only: bool => "Mutating tools are disabled.",
        confine: bool => "Input paths must be inside `data_dir`.",
        devices: Devices => "Devices of this machine (of the server's machine in proxy mode).",
        capabilities: Option<Capabilities> => "What runs with `device: auto` can use: f16 inference, tensor cores, mixed-precision training (`amp`, with\nthe reason when it is not available). `/api/system`'s `capabilities` (`null` from a server too old to\nreport it).",
        scales: Vec<ScaleInfo> => "Model scales.",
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
    let &ValMetrics { map50, map50_95, precision, recall, best_f1_conf, .. } = v;
    ModelMetrics { map50, map50_95, precision, recall, best_f1_conf }
}
