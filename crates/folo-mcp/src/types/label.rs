//! Arguments and results of the labeling tools (docs/MCP.md, Labeling), which `folo label --json` prints too.
//! Output schemas are rendered with `terse_output` (descriptions stripped), so only input `*Args` carry field docs.

use folo_api::{
    LabelAgentId, LabelCounts, LabelEffort, LabelImageStatus, LabelJobStatus, LabelOutcome, LabelRun,
    LabelScope, LabelSource, LabelUsage, SkippedImage,
};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// A box: `[class, x1, y1, x2, y2]`, the class index and the corners in pixels of a view of the image.
pub type PxBox = [u32; 5];
/// The long side of a view when a call names none.
pub const DEFAULT_VIEW_SIZE: u32 = 1024;
/// An image `review_label_images` could not mark.
pub type ReviewFailure = folo_api::LabelReviewFailure;

defaults! {
    /// [`DEFAULT_VIEW_SIZE`], for serde.
    pub fn default_view_size() -> u32 = DEFAULT_VIEW_SIZE;
    fn default_log_lines() -> u32 = 5;
    fn first() -> u32 = 1;
    fn default_val_fraction() -> f32 = 0.2;
    fn is_first(n: &u32) -> bool = *n == 1;
    fn is_zero(n: &u64) -> bool = *n == 0;
}

dto_structs! {
    /// `folo label agents` result.
    LabelAgentsResult { pub agents: Vec<LabelAgentSummary> }
    /// One agent CLI on the server's machine.
    LabelAgentSummary {
        pub id: LabelAgentId, pub available: bool, pub version: Option<String>,
        pub models: Vec<String>, pub default_model: Option<String>, pub default_effort: LabelEffort,
        #[serde(default, skip_serializing_if = "Option::is_none")] pub hint: Option<String>,
    }
    /// `list_label_jobs` item.
    LabelJobSummary {
        pub id: String, pub name: String, pub status: LabelJobStatus,
        pub classes: Vec<String>, pub counts: LabelCounts, pub dataset_id: Option<String>,
    }
    /// `create_label_job` result.
    LabelImagesAddedResult {
        pub job_id: String, pub images: u64, pub added: u64, pub skipped: u64,
        #[serde(default, skip_serializing_if = "Vec::is_empty")] pub skipped_first: Vec<SkippedImage>,
    }
    /// `start_labeling` result: the run is on its way (`label_status` follows it).
    LabelRunStarted { pub job_id: String, pub total: u64, pub model: Option<String> }
    /// `stop_labeling` result.
    LabelJobState { pub job_id: String, pub status: LabelJobStatus }
    /// An agent run of a job, without its timestamps and per-run tokens.
    LabelRunSummary {
        pub agent: LabelAgentId, pub model: Option<String>, pub effort: LabelEffort,
        pub total: u64, pub done: u64, pub failed: u64, pub outcome: Option<LabelOutcome>,
        #[serde(default, skip_serializing_if = "Option::is_none")] pub error: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")] pub hint: Option<String>,
    }
    /// `label_status` result: the job, its last run, the tokens of all its runs (flat) and its last log lines.
    LabelStatusResult {
        pub id: String, pub name: String, pub status: LabelJobStatus,
        pub classes: Vec<String>, pub counts: LabelCounts,
        #[serde(skip_serializing_if = "Option::is_none")] pub reviewed: Option<u64>,
        pub run: Option<LabelRunSummary>, #[serde(flatten)] pub usage: LabelUsage,
        pub dataset_id: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")] pub log: Option<Vec<String>>,
    }
    /// `list_label_images` item.
    LabelImageSummary {
        pub id: String, pub file: String, pub status: LabelImageStatus,
        pub num_boxes: u32, pub source: Option<LabelSource>, pub reviewed: bool,
        #[serde(default, skip_serializing_if = "Option::is_none")] pub error: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")] pub size: Option<[u32; 2]>,
        #[serde(default, skip_serializing_if = "Option::is_none")] pub revision: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")] pub boxes: Option<Vec<PxBox>>,
    }
    /// `view_label_image` result (the image itself is the result's `image` content).
    LabelImageViewResult {
        pub job_id: String, pub classes: Vec<String>, pub to_review: u64, pub image: Option<LabelImageView>,
    }
    /// One image with its boxes, numbered from 1 in this order on the view.
    LabelImageView {
        pub id: String, pub file: String, pub size: [u32; 2], pub status: LabelImageStatus,
        pub source: Option<LabelSource>, pub reviewed: bool,
        #[serde(default, skip_serializing_if = "Option::is_none")] pub error: Option<String>,
        pub revision: String, pub num_boxes: u32,
        #[serde(default = "first", skip_serializing_if = "is_first")] pub from: u32,
        pub boxes: Vec<PxBox>,
    }
    /// `review_label_images` result.
    ReviewLabelImagesResult {
        pub updated: u64,
        #[serde(default, skip_serializing_if = "Vec::is_empty")] pub failed: Vec<ReviewFailure>,
        #[serde(default, skip_serializing_if = "is_zero")] pub failed_total: u64,
        pub to_review: Option<u64>,
    }
    /// `export_label_dataset` result.
    LabelDatasetResult { pub dataset_id: String, pub name: String, pub path: String, pub train: u64, pub val: u64 }
}

impl From<&folo_api::LabelJob> for LabelRunStarted {
    fn from(j: &folo_api::LabelJob) -> Self {
        let run = j.run.as_ref();
        Self {
            job_id: j.id.clone(),
            total: run.map_or(0, |r| r.total),
            model: run.and_then(|r| r.model.clone()),
        }
    }
}

impl From<LabelRun> for LabelRunSummary {
    fn from(r: LabelRun) -> Self {
        let LabelRun { agent, model, effort, total, done, failed, outcome, error, hint, .. } = r;
        Self { agent, model, effort, total, done, failed, outcome, error, hint }
    }
}

id_args! {
    /// Tools that take only a job id.
    JobIdArgs { job_id => "Job id, e.g. `lb_3f9a`." }
}

mcp_args! {
    /// `create_label_job`: a new job, or (with `job_id`) more images for one.
    CreateLabelJobArgs {
        #[serde(default)] job_id: Option<String> => "Add `paths` to this job instead of making one.",
        #[serde(default)] name: Option<String> => "New job: its name (also its dataset's).",
        #[serde(default)] classes: Option<Vec<String>> => "New job: class names (1 to 80).",
        #[serde(default)] instructions: String => "New job: what counts as each class, what to skip.",
        #[serde(default)] #[schemars(length(max = 100))] paths: Vec<String> => "Folders (recursive) or image files on the server's machine, read in place.",
    }
    /// `start_labeling`.
    StartLabelingArgs {
        job_id: String => "Job id.",
        agent: LabelAgentId => "The agent CLI.",
        #[serde(default)] model: Option<String> => "Default: the agent's.",
        #[serde(default)] effort: Option<LabelEffort> => "Default: the agent's.",
        #[serde(default)] fast: bool => "Codex's Fast tier (uses more of the plan).",
        #[serde(default)] scope: LabelScope => "`all` also relabels labeled images.",
        #[serde(default)] image_ids: Option<Vec<String>> => "Only these images (e.g. a sample, or again with a `note`).",
        #[serde(default)] note: String => "An instruction for this run only.",
        #[serde(default)] batch: Option<u32> => "Images per agent call (1 to 16).",
        #[serde(default)] parallel: Option<u32> => "Agent calls in flight (1 to 8).",
    }
    /// `label_status`.
    LabelStatusArgs {
        job_id: String => "Job id.",
        #[serde(default = "default_log_lines")] #[schemars(range(max = 50))] log_lines: u32 => "Last log lines to include.",
    }
    /// `list_label_images`.
    ListLabelImagesArgs {
        job_id: String => "Job id.",
        #[serde(default)] status: Option<LabelImageStatus> => "Only this status.",
        #[serde(default)] reviewed: Option<bool> => "Only reviewed or not reviewed images.",
        #[serde(default)] include_boxes: bool => "Add each image's `boxes` (pixels of its default view, `size`) and `revision`.",
        #[serde(default)] cursor: Option<String> => "`next_cursor` of the previous page.",
        #[serde(default)] #[schemars(range(min = 1, max = 200))] limit: Option<u32> => "Page size.",
    }
    /// `view_label_image`.
    ViewLabelImageArgs {
        job_id: String => "Job id.",
        #[serde(default)] image_id: Option<String> => "Default: the next image to review.",
        #[serde(default = "default_view_size")] #[schemars(range(min = 256, max = 1568))] size: u32 => "Long side of the view, pixels.",
        #[serde(default = "first")] #[schemars(range(min = 1))] from: u32 => "First box (1-based) to list; a dense image lists 300 at a time.",
    }
    /// `set_label_boxes`: either `boxes`, or edits of the current boxes by their view number.
    SetLabelBoxesArgs {
        job_id: String => "Job id.",
        image_id: String => "Image id.",
        #[serde(default)] expect: Option<String> => "The `revision` the edit was made on (required).",
        #[serde(default)] size: Option<[u32; 2]> => "The `size` of the view the coordinates were read on; required with boxes or add.",
        #[serde(default)] boxes: Option<Vec<PxBox>> => "All the image's boxes (`[]`: none).",
        #[serde(default)] relabel: Vec<[u32; 2]> => "`[number, class]`: give box `number` another class.",
        #[serde(default)] remove: Vec<u32> => "Numbers of boxes to delete.",
        #[serde(default)] add: Vec<PxBox> => "Boxes to append.",
    }
    /// `review_label_images`.
    ReviewLabelImagesArgs {
        job_id: String => "Job id.",
        #[schemars(length(min = 1, max = 500))] image_ids: Vec<String> => "Labeled images whose boxes are right.",
        #[serde(default = "super::default_true")] reviewed: bool => "`false` takes the mark back.",
        #[serde(default)] expect: std::collections::BTreeMap<String, String> => "Image id → the `revision` it was checked on.",
    }
    /// `export_label_dataset`.
    ExportLabelDatasetArgs {
        job_id: String => "Job id.",
        #[serde(default)] name: Option<String> => "Default: the job's name.",
        #[serde(default = "default_val_fraction")] val_fraction: f32 => "Share of the images in the val split (0 to 0.5).",
        #[serde(default)] seed: u64 => "Seed of the train / val shuffle.",
    }
}
