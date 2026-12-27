//! The tools of docs/MCP.md: their schemas (generated from the Rust types with schemars) and their dispatch onto
//! the [`Store`](folo_server::Store).

mod arguments;
mod bench;
mod cloud;
mod curate;
mod dataset_export;
mod datasets;
mod dispatch;
mod info;
mod label;
mod models;
mod omni;
mod results;
mod runs;
mod schemas;
mod world;

use std::sync::{Arc, OnceLock};

use folo_api::{
    CloudConnectionList, CloudInstance, CloudInstanceList, CloudOfferList, Dataset, ExportResult,
    InferenceProfileReport, PredictResponse, Run,
};
use rmcp::model::{JsonObject, Tool, ToolAnnotations};
use serde_json::{Value, json};

use crate::types::*;
use schemas::{
    api_output, create_benchmark_input, input, output, terse_input, terse_output, train_input,
    world_session_open_input, world_synth_input, world_train_input,
};

pub(crate) use arguments::{closest_match, ensure, ensure_with};
pub(crate) use curate::to_data_format;
pub use dispatch::Progress;
pub(crate) use dispatch::{NotFoundTarget, join};
#[cfg(test)]
pub(crate) use results::Output;
pub(crate) use results::{short, summary_classes};

/// One tool of the table in docs/MCP.md.
pub struct ToolDef {
    /// Tool name.
    pub name: &'static str,
    /// What it does (shown to the agent).
    pub description: &'static str,
    /// Changes state: hidden and rejected with `--read-only`.
    pub mutating: bool,
    input: fn() -> JsonObject,
    output: fn() -> JsonObject,
    schemas: SchemaCache,
}

struct SchemaCache {
    input: OnceLock<Arc<JsonObject>>,
    output: OnceLock<Arc<JsonObject>>,
}

impl SchemaCache {
    const fn new() -> Self {
        Self { input: OnceLock::new(), output: OnceLock::new() }
    }
}

macro_rules! mut_flag {
    (ro) => {
        false
    };
    (rw) => {
        true
    };
}

macro_rules! tool_table {
    ($($name:literal [$mode:ident] $in:expr => $out:expr => $desc:literal;)*) => {
        [$(ToolDef {
            name: $name,
            description: $desc,
            mutating: mut_flag!($mode),
            input: $in,
            output: $out,
            schemas: SchemaCache::new(),
        }),*]
    };
}

/// Every tool, in the order of docs/MCP.md.
pub static TOOLS: &[ToolDef] = &TOOL_TABLE;

static TOOL_TABLE: [ToolDef; 57] = tool_table! {
    "folo_info" [ro] input::<NoArgs> => output::<FoloInfo> =>
        "FOLO version, compute devices (CPU, GPUs), data dir, read-only flag and the model scales \
         (params / GFLOPs). Call this first to pick a device, scale and image size.";
    "list_datasets" [ro] input::<PageArgs> => output::<Page<DatasetSummary>> =>
        "Lists registered datasets (summaries: id, name, format, classes, splits). Paged.";
    "get_dataset" [ro] input::<DatasetIdArgs> => output::<DatasetDetail> =>
        "One dataset with statistics (class counts, box sizes, boxes per image), issue counts by \
         severity and kind, and its errors then warnings (first 50; infos are only counted).";
    "list_dataset_issues" [ro] input::<ListIssuesArgs> => output::<IssuesPage> =>
        "Lists a dataset's issues (the `folo dataset check` findings: kind, severity, file, line, \
         message, suggested fix) in dataset order, optionally one severity or kind. Paged.";
    "list_dataset_images" [ro] input::<ListImagesArgs> => output::<Page<ImageSummary>> =>
        "Lists a dataset's images (optionally one split or class, optionally with boxes). Paged. \
         Read folo://datasets/{dataset_id}/images/{image_id} (a 512 px JPEG; ?size=original: the file) to look at an image.";
    "register_dataset" [rw] input::<RegisterArgs> => api_output::<Dataset> =>
        "Registers a YOLO, COCO or Pascal VOC dataset folder on disk (never moves or changes files) \
         and returns it with statistics.";
    "create_synthetic_dataset" [rw] input::<SyntheticArgs> => api_output::<Dataset> =>
        "Generates a synthetic shapes dataset (circles, squares, triangles, stars on textured \
         backgrounds) for quick experiments. Reports progress.";
    "audit_dataset" [ro] terse_input::<AuditDatasetArgs> => terse_output::<AuditDatasetResult> =>
        "Audits a dataset on disk for exact 128-bit content-hash duplicates, 64-bit dHash perceptual \
         near-duplicates, and cross-split train/val/test leakage.";
    "merge_datasets" [rw] terse_input::<MergeDatasetsArgs> => terse_output::<MergeDatasetsResult> =>
        "Merges 2 to 32 registered datasets into a new YOLO dataset with class reconciliation, \
         optional re-splitting and collision handling, then registers it.";
    "filter_dataset" [rw] terse_input::<FilterDatasetArgs> => terse_output::<FilterDatasetResult> =>
        "Filters a registered dataset by class, split, box area/size and image dimensions into a \
         new YOLO or COCO dataset, then registers it.";
    "dataset_export" [rw] terse_input::<DatasetExportArgs> => terse_output::<DatasetExportResult> =>
        "Exports a registered dataset to spec-compliant COCO instances JSON with selectable splits \
         and copy, hard-link, or reference image handling.";
    "list_models" [ro] input::<PageArgs> => output::<Page<ModelSummary>> =>
        "Lists trained models (summaries: id, name, arch, imgsz, classes, metrics). Paged.";
    "train" [rw] train_input => output::<TrainResult> =>
        "Starts a training run (TrainConfig of docs/API.md; only dataset_id is required) and returns \
         at once. Follow it with run_status or by subscribing to folo://runs/{run_id}.";
    "run_status" [ro] input::<RunStatusArgs> => output::<RunStatusResult> =>
        "A run's status, progress, best epoch, latest step and epoch metrics, and its last log lines.";
    "list_runs" [ro] input::<ListRunsArgs> => output::<Page<Run>> =>
        "Lists training runs, newest first, optionally filtered by status. Paged.";
    "stop_run" [rw] input::<RunIdArgs> => api_output::<Run> =>
        "Stops a running run; its last checkpoint is kept.";
    "reorder_run" [rw] input::<ReorderRunArgs> => output::<ReorderResult> =>
        "Moves a run waiting in the training queue: action top / up / down / bottom, or a 1-based \
         position; action start starts it now when nothing is training, else next (never preempting \
         the active run). Returns its status and new queue_position.";
    "val" [ro] terse_input::<ValArgs> => terse_output::<ValToolResult> =>
        "Evaluates a model on a dataset split with checkpoint-aware `preset` (`fast`/`balanced`/`accurate`) \
         and optional overrides: mAP@0.5, mAP@0.5:0.95, precision, recall, per class, effective settings, \
         calibrated F1 `thresholds`, and optional error diagnostics. Reports progress.";
    "predict" [ro] terse_input::<PredictArgs> => terse_output::<PredictResponse> =>
        "Detects objects in one image (path, base64, or dataset image) with checkpoint-aware `preset` \
         (`fast`/`balanced`/`accurate`), optional overrides, SAHI `tile`, `tta`, or calibrated thresholds. Boxes are pixel xyxy, highest score first.";
    "predict_batch" [ro] terse_input::<PredictBatchArgs> => terse_output::<PredictBatchResult> =>
        "Detects objects in up to 256 images (paths or a glob) with checkpoint-aware `preset`, optional \
         overrides, SAHI `tile`, `tta`, or calibrated thresholds. Returns summaries and effective settings; per-image boxes are at folo://predictions/{batch_id}. Reports progress.";
    "profile_model" [ro] terse_input::<ProfileModelArgs> => terse_output::<InferenceProfileReport> =>
        "Profiles `fast`, `balanced`, and `accurate` inference presets on the active device and model with \
         warmup and interleaved repeats, recommending the best feasible preset for an optional `budget_ms`.";
    "export" [rw] input::<ExportArgs> => api_output::<ExportResult> =>
        "Exports a model (folo-f16 or onnx) to a new file under the data dir.";
    "compare_runs" [ro] input::<CompareArgs> => output::<CompareResult> =>
        "Compares 2 to 8 runs: best metrics, final losses, epochs, duration, and the TrainConfig \
         fields that differ.";
    "cloud_connections" [ro] input::<NoArgs> => api_output::<CloudConnectionList> =>
        "Lists the cloud connections (account, balance, last check). Connecting takes credentials, so \
         it is done in Studio, Desktop or `folo cloud connect`.";
    "cloud_offers" [ro] input::<CloudOffersArgs> => api_output::<CloudOfferList> =>
        "What a cloud connection can run on now, cheapest first; train on one with train's \
         compute.offer_id.";
    "cloud_instances" [ro] input::<NoArgs> => api_output::<CloudInstanceList> =>
        "Lists the cloud instances FOLO launched, alive first, with their run, status and cost.";
    "cloud_terminate" [rw] input::<InstanceIdArgs> => api_output::<CloudInstance> =>
        "Terminates a cloud instance now; a run still using it fails (cloud_instance_lost).";
    "list_label_jobs" [ro] terse_input::<PageArgs> => terse_output::<Page<LabelJobSummary>> =>
        "Lists labeling jobs, newest first. Paged.";
    "create_label_job" [rw] terse_input::<CreateLabelJobArgs> => terse_output::<LabelImagesAddedResult> =>
        "Creates a labeling job (name, classes, instructions) from folders or image files on the \
         server's machine; with job_id, adds paths to that job.";
    "start_labeling" [rw] terse_input::<StartLabelingArgs> => terse_output::<LabelRunStarted> =>
        "Starts an agent run on the job's unlabeled images (or image_ids); returns at once, follow \
         it with label_status.";
    "stop_labeling" [rw] terse_input::<JobIdArgs> => terse_output::<LabelJobState> =>
        "Stops a job's agent run; labeled images stay.";
    "label_status" [ro] terse_input::<LabelStatusArgs> => terse_output::<LabelStatusResult> =>
        "A job's counts, run progress, tokens and last log lines.";
    "list_label_images" [ro] terse_input::<ListLabelImagesArgs> => terse_output::<Page<LabelImageSummary>> =>
        "Lists a job's images, optionally by status or review state, with boxes. Paged.";
    "view_label_image" [ro] terse_input::<ViewLabelImageArgs> => terse_output::<LabelImageViewResult> =>
        "Shows an image (default: the next to review) with its boxes numbered and pixel ticks on \
         the edges, plus the box list [class,x1,y1,x2,y2] in pixels of the view and its revision.";
    "set_label_boxes" [rw] terse_input::<SetLabelBoxesArgs> => terse_output::<LabelImageView> =>
        "Corrects an image's boxes, in pixels of the view (size: its size): all of them (boxes), or \
         relabel / remove / add by number. expect: the view's revision. Saved as a reviewed hand edit.";
    "review_label_images" [rw] terse_input::<ReviewLabelImagesArgs> => terse_output::<ReviewLabelImagesResult> =>
        "Marks labeled images whose boxes are right as reviewed (expect: id -> revision seen).";
    "export_label_dataset" [rw] terse_input::<ExportLabelDatasetArgs> => terse_output::<LabelDatasetResult> =>
        "Writes the labeled images as a YOLO dataset, registers it and returns its dataset_id.";
    "bench_catalog" [ro] terse_input::<NoArgs> => terse_output::<BenchCatalogResult> =>
        "The benchmark conditions (id, what each simulates), the default plan and the score's axes.";
    "list_benchmarks" [ro] terse_input::<PageArgs> => terse_output::<Page<BenchSummary>> =>
        "Lists vision benchmarks with their best entry. Paged.";
    "get_benchmark" [ro] terse_input::<BenchmarkIdArgs> => terse_output::<BenchDetail> =>
        "A benchmark: source, classes, plan and its leaderboard (best first).";
    "create_benchmark" [rw] create_benchmark_input => terse_output::<BenchSummary> =>
        "Freezes a benchmark from a dataset split, a labeling job, or deterministic generated scenes, \
         with a plan of conditions.";
    "delete_benchmark" [rw] terse_input::<BenchmarkIdArgs> => terse_output::<BenchDeleted> =>
        "Deletes a benchmark: its frozen images and its entries' results, for good.";
    "start_bench_entry" [rw] terse_input::<StartBenchEntryArgs> => terse_output::<BenchEntryBrief> =>
        "Enters a model (runs in the background: follow it with bench_entry) or a file of \
         predictions made elsewhere (scored at once).";
    "bench_entry" [ro] terse_input::<BenchEntryArgs> => terse_output::<BenchEntryState> =>
        "An entry's progress, or once done its score: five axes, mAP with a 95% interval, per \
         condition [severity, mAP50-95, retention]. wait: seconds to wait for the end.";
    "stop_bench_entry" [rw] terse_input::<BenchEntryIdArgs> => terse_output::<BenchEntryBrief> =>
        "Stops a running entry.";
    "compare_bench_entries" [ro] terse_input::<CompareBenchEntriesArgs> => terse_output::<BenchCompareResult> =>
        "Compares two finished entries of a benchmark head-to-head: overall score delta, \
         per-axis deltas, accuracy deltas with 95% CI overlap, speed delta, and per-condition \
         robustness deltas.";
    "world_synth" [rw] world_synth_input => terse_output::<WorldSynthResult> =>
        "Generates a synthetic world episode dataset (`env`: arena/breakout/drive + `name`) or \
         registers an existing world dataset folder (`path`).";
    "world_datasets" [ro] terse_input::<WorldDatasetsArgs> => terse_output::<WorldDatasetsResult> =>
        "Lists built-in world envs (`envs: true`), lists world datasets, inspects one (`dataset_id`), \
         or browses its episodes (`dataset_id` + `episodes: true`).";
    "world_train" [rw] world_train_input => terse_output::<WorldTrainResult> =>
        "Starts a world model training run (`dataset_id`, optionally `wait: true` up to 50 s) or \
         stops an active world run (`stop_run_id`).";
    "world_runs" [ro] terse_input::<WorldRunsArgs> => terse_output::<WorldRunsResult> =>
        "Lists world training runs or inspects one (`run_id`) with optional `include_metrics` and \
         `include_samples`.";
    "world_eval" [rw] terse_input::<WorldEvalArgs> => terse_output::<WorldEvalToolResult> =>
        "Evaluates a trained world model (`model_id`) on a dataset split and caches the report: \
         1-step PSNR/SSIM, copy-last delta, action-conditioning sensitivity (ACS), rollout horizons, and FPS.";
    "world_models" [ro] terse_input::<WorldModelsArgs> => terse_output::<WorldModelsResult> =>
        "Lists trained world models or inspects one (`model_id`).";
    "world_session_open" [rw] world_session_open_input => terse_output::<WorldSessionOpenResult> =>
        "Opens an interactive world rollout session (`model_id` or `run_id` + optional `checkpoint`: \
         `best`/`last`, with `init`), resets one (`reset_session_id`), or closes one \
         (`close_session_id`); optional `include_image: true`.";
    "world_step" [rw] terse_input::<WorldStepArgs> => terse_output::<WorldStepToolResult> =>
        "Advances an interactive world session by one or more steps of `action`, returning step, \
         reward, done, latency_ms, frame URI, and optional inline PNG (`include_image: true`).";
    "world_rollout" [ro] terse_input::<WorldRolloutArgs> => terse_output::<WorldRolloutToolResult> =>
        "Non-mutating counterfactual MPC lookahead: branches candidate action sequences from a \
         session's current state and returns per-branch cumulative reward, terminal step, and `best_branch`.";
    "inspect_omni_model" [ro] terse_input::<InspectOmniModelArgs> => terse_output::<InspectOmniModelResult> =>
        "Inspects a local FOLO-Omni `.folo` weights or checkpoint file without GPU init: returns \
         architecture summary, memory footprint estimates, capability flags, and real-world readiness warnings.";
    "check_omni_dataset_compat" [ro] terse_input::<CheckOmniDatasetCompatArgs> => terse_output::<CheckOmniDatasetCompatResult> =>
        "Validates compatibility between a local FOLO-Omni `.folo` checkpoint and a world dataset \
         before training or evaluation: checks action space, box sidecar class order, rewards/dones, \
         episode counts, context length, and resolution with actionable fix hints.";
};

impl ToolDef {
    /// The tool's compacted input JSON Schema, generated once and cached.
    pub fn input_schema(&self) -> &Arc<JsonObject> {
        self.schemas.input.get_or_init(|| Arc::new((self.input)()))
    }

    /// The tool's compacted output JSON Schema, generated once and cached.
    pub fn output_schema(&self) -> &Arc<JsonObject> {
        self.schemas.output.get_or_init(|| Arc::new((self.output)()))
    }

    /// The MCP tool definition.
    pub fn tool(&self) -> Tool {
        let annotations = ToolAnnotations::new()
            .read_only(!self.mutating)
            .destructive(matches!(self.name, "delete_benchmark" | "cloud_terminate"))
            .idempotent(
                !self.mutating
                    || matches!(
                        self.name,
                        "stop_run"
                            | "stop_bench_entry"
                            | "stop_labeling"
                            | "register_dataset"
                            | "review_label_images"
                    ),
            )
            .open_world(self.name.starts_with("cloud_") || self.name == "start_labeling");
        Tool::new(self.name, self.description, Arc::clone(self.input_schema()))
            .with_raw_output_schema(Arc::clone(self.output_schema()))
            .with_annotations(annotations)
    }
}

/// Looks a tool up by name.
pub fn find(name: &str) -> Option<&'static ToolDef> {
    TOOLS.iter().find(|t| t.name == name)
}

/// The tools a server lists (`read_only` hides the mutating ones).
pub fn listed(read_only: bool) -> impl Iterator<Item = &'static ToolDef> {
    TOOLS.iter().filter(move |t| !(read_only && t.mutating))
}

/// The `tools/list` entries as JSON (for `folo describe`).
pub fn describe() -> Value {
    Value::Array(
        TOOLS
            .iter()
            .map(|t| {
                json!({
                    "name": t.name,
                    "description": t.description,
                    "mutating": t.mutating,
                    "inputSchema": Value::Object(t.input_schema().as_ref().clone()),
                    "outputSchema": Value::Object(t.output_schema().as_ref().clone()),
                })
            })
            .collect(),
    )
}

#[cfg(test)]
mod bench_tests;
#[cfg(test)]
mod label_tests;
#[cfg(test)]
mod omni_tests;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod world_tests;
