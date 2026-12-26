//! Agent labeling (servers with `agent_labeling`, docs/LABELING.md): state, loading, live SSE
//! events, bounding-box editor, sequence accelerators, and mutations backing `screens/label/`.

mod actions;
mod editor;
mod review;
mod sync;

use std::cell::Cell;
use std::collections::{HashMap, HashSet};
use std::rc::Rc;

use folo_ui::{Bounds, Entity, FocusHandle, Pixels, ScrollHandle};

use crate::api::*;
use crate::input::TextInput;
use crate::store::Load;
use crate::ui::contains_query;

#[cfg(test)]
pub use editor::ResizeHandle;
pub use editor::{
    EditTool, LabelEditor, PendingImageSwitch, PendingRouteNav, TransformKind, handle_points,
    hit_resize_handle,
};
pub(crate) use sync::label_img_key;
#[cfg(test)]
pub(crate) use sync::merge_log_lines;
#[cfg(test)]
pub use sync::route_label;

/// True when `im` still needs labels (`Pending` or `Failed`), matching `unlabeled_count`.
pub fn is_unlabeled_image(im: &LabelImage) -> bool {
    matches!(im.status, LabelImageStatus::Pending | LabelImageStatus::Failed)
}

/// Finds the next unlabeled image after `current_id` in the job sequence (wrapping around).
pub fn next_unlabeled_image_id(images: &[LabelImage], current_id: Option<&str>) -> Option<String> {
    let n = images.len();
    let (start, count) = current_id
        .and_then(|cid| images.iter().position(|im| im.id == cid))
        .map_or((0, n), |cur| (cur + 1, n.saturating_sub(1)));
    (0..count).map(|off| &images[(start + off) % n]).find(|im| is_unlabeled_image(im)).map(|im| im.id.clone())
}

/// Finds the nearest preceding labeled image with at least one box before `current_id`.
pub fn previous_labeled_frame<'a>(images: &'a [LabelImage], current_id: &str) -> Option<&'a LabelImage> {
    let cur = images.iter().position(|im| im.id == current_id)?;
    images[..cur].iter().rev().find(|im| im.status == LabelImageStatus::Labeled && !im.boxes.is_empty())
}

/// Validation split shares offered when exporting a labeling job to a YOLO dataset.
pub const LABEL_VAL_FRACTIONS: [f32; 3] = [0.1, 0.2, 0.3];

/// Parses a comma- or newline-separated class list into trimmed non-empty names.
pub fn parse_class_list(raw: &str) -> Vec<String> {
    raw.split([',', '\n', '\r']).map(str::trim).filter(|s| !s.is_empty()).map(str::to_string).collect()
}

/// Validates the New Labeling Job fields before submitting to `/api/label/jobs`.
pub fn validate_new_job(name: &str, classes_raw: &str, instructions: &str) -> Result<Vec<String>, String> {
    let trimmed = name.trim();
    if trimmed.is_empty() {
        return Err("Enter a job name.".into());
    }
    if trimmed.chars().count() > 100 {
        return Err("Job name must be at most 100 characters.".into());
    }
    let classes = parse_class_list(classes_raw);
    if classes.is_empty() {
        return Err("Add at least one class (comma-separated, e.g. car, person).".into());
    }
    if classes.len() > 80 {
        return Err("A job can have at most 80 classes.".into());
    }
    let mut seen = HashSet::new();
    for c in &classes {
        if c.chars().count() > 64 || c.contains(':') {
            return Err(format!("Invalid class name `{c}` (max 64 chars, no colons)."));
        }
        if !seen.insert(c.to_lowercase()) {
            return Err(format!("Duplicate class `{c}`."));
        }
    }
    if instructions.chars().count() > 4000 {
        return Err("Instructions must be at most 4000 characters.".into());
    }
    Ok(classes)
}

/// Filters labeling jobs by status bucket and a case-insensitive substring query (name, id, or classes).
pub fn filter_label_jobs<'a>(jobs: &'a [LabelJob], filter: LabelJobFilter, query: &str) -> Vec<&'a LabelJob> {
    let q = query.trim().to_lowercase();
    jobs.iter()
        .filter(|j| {
            let bucket = if j.status.is_active() {
                LabelJobFilter::Active
            } else if j.run.as_ref().is_some_and(|r| r.outcome == Some(LabelOutcome::Failed)) {
                LabelJobFilter::Failed
            } else {
                LabelJobFilter::Idle
            };
            (filter == LabelJobFilter::All || bucket == filter)
                && (q.is_empty()
                    || contains_query(&j.name, &q)
                    || contains_query(&j.id, &q)
                    || j.classes.iter().any(|c| contains_query(c, &q)))
        })
        .collect()
}

/// Filters a labeling job's images by status/review bucket and optional class index.
pub fn filter_label_images(
    images: &[LabelImage],
    filter: LabelImageFilter,
    class_filter: Option<u32>,
) -> Vec<&LabelImage> {
    images
        .iter()
        .filter(|im| {
            let ok = match filter {
                LabelImageFilter::All => true,
                LabelImageFilter::ToReview => im.status == LabelImageStatus::Labeled && !im.reviewed,
                LabelImageFilter::Reviewed => im.status == LabelImageStatus::Labeled && im.reviewed,
                LabelImageFilter::Pending => {
                    matches!(im.status, LabelImageStatus::Pending | LabelImageStatus::Labeling)
                }
                LabelImageFilter::Failed => im.status == LabelImageStatus::Failed,
            };
            ok && class_filter.is_none_or(|c| im.boxes.iter().any(|b| b.class == c))
        })
        .collect()
}

/// Status filter on the Labeling jobs list.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum LabelJobFilter {
    #[default]
    All,
    Active,
    Failed,
    Idle,
}

/// Image filter inside a labeling job's review workspace.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum LabelImageFilter {
    #[default]
    All,
    ToReview,
    Reviewed,
    Pending,
    Failed,
}

/// Inline form to create a job or edit only the fields the user changed.
pub struct LabelJobForm {
    /// Original values identify the job and protect concurrent edits.
    pub editing: Option<LabelJob>,
    pub seq: u64,
    pub name: Entity<TextInput>,
    pub classes: Entity<TextInput>,
    pub path: Entity<TextInput>,
    pub instructions: Entity<TextInput>,
    pub return_focus: Option<FocusHandle>,
    pub submitting: bool,
    pub touched: bool,
    pub error: Option<ApiError>,
}

/// Inline form to import a folder of images into an existing labeling job.
pub struct AddFolderForm {
    pub job: String,
    pub seq: u64,
    pub path: Entity<TextInput>,
    pub return_focus: Option<FocusHandle>,
    pub submitting: bool,
    pub error: Option<ApiError>,
}

/// Inline form to export & register a YOLO dataset from a labeling job.
pub struct ExportDatasetForm {
    pub job: String,
    pub seq: u64,
    pub name: Entity<TextInput>,
    /// Index into `LABEL_VAL_FRACTIONS` (`0.1`, `0.2`, `0.3`; default `1` = 20%).
    pub val_idx: usize,
    pub return_focus: Option<FocusHandle>,
    pub submitting: bool,
    pub error: Option<ApiError>,
}

/// Selected bounding box bound to `(image_id, revision)` so live updates cannot shift edits to another box.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct SelectedBox {
    pub image_id: String,
    pub index: usize,
    pub revision: String,
}

/// Live image SSE event buffered while a paginated image reload is in flight.
#[derive(Clone, Debug)]
pub enum PendingImageEvent {
    Updated(LabelImage),
    Removed(String),
}

/// Everything the Agent Labeling screens hold, per server.
pub struct LabelState {
    pub epoch: u64,
    pub jobs: Load<Vec<LabelJob>>,
    pub jobs_refreshing: Option<u64>,
    pub jobs_refresh_failed: bool,
    pub agents: Load<Vec<LabelAgent>>,
    pub images: HashMap<String, Load<Vec<LabelImage>>>,
    pub logs: HashMap<String, Load<Vec<LogLine>>>,
    pub events: Option<(String, LabelSubscription)>,
    pub subscribing: Option<String>,
    pub sub_for: Option<String>,
    pub list_filter: LabelJobFilter,
    pub list_stale: bool,
    pub img_filter: LabelImageFilter,
    pub class_filter: Option<u32>,
    pub selected_image: Option<String>,
    pub selected_box: Option<SelectedBox>,
    pub hover_box: Option<usize>,
    pub show_boxes: bool,
    pub show_labels: bool,
    pub zoom: f32,
    pub pan: (f32, f32),
    pub stage_view: Rc<Cell<Option<Bounds<Pixels>>>>,
    pub mutating: bool,
    pub mutating_seq: u64,
    pub pending_advance: Option<(String, String, String)>,
    pub review_error: Option<ApiError>,
    pub editor: LabelEditor,
    pub pending_nav: Option<PendingRouteNav>,
    pub agent_id: Option<LabelAgentId>,
    pub model_idx: usize,
    pub effort: LabelEffort,
    pub fast: bool,
    pub scope: LabelScope,
    pub starting: bool,
    pub starting_seq: u64,
    pub start_error: Option<ApiError>,
    pub new_job: Option<LabelJobForm>,
    pub focus_edit_after_save: bool,
    pub add_folder: Option<AddFolderForm>,
    pub export_ds: Option<ExportDatasetForm>,
    pub confirm_delete_job: Option<String>,
    pub confirm_delete_image: Option<(String, String)>,
    pub busy: HashSet<String>,
    pub removed: HashSet<String>,
    pub job_event_seq: HashMap<String, u64>,
    pub image_event_seq: HashMap<(String, String), u64>,
    pub jobs_seq: u64,
    pub form_seq: u64,
    pub images_seq: u64,
    pub images_reqs: HashMap<String, u64>,
    pub pending_image_events: HashMap<String, Vec<PendingImageEvent>>,
    pub logs_seq: u64,
    pub logs_reqs: HashMap<String, u64>,
    pub pending_log_events: HashMap<String, Vec<LogLine>>,
    pub boxes_scroll: ScrollHandle,
    pub logs_scroll: ScrollHandle,
}

impl Default for LabelState {
    fn default() -> Self {
        Self {
            epoch: 0,
            jobs: Load::Idle,
            agents: Load::Idle,
            images: HashMap::new(),
            logs: HashMap::new(),
            events: None,
            subscribing: None,
            sub_for: None,
            list_filter: LabelJobFilter::All,
            list_stale: false,
            jobs_refreshing: None,
            jobs_refresh_failed: false,
            img_filter: LabelImageFilter::All,
            class_filter: None,
            selected_image: None,
            selected_box: None,
            hover_box: None,
            show_boxes: true,
            show_labels: true,
            zoom: 1.0,
            pan: (0., 0.),
            stage_view: Rc::new(Cell::new(None)),
            mutating: false,
            mutating_seq: 0,
            pending_advance: None,
            review_error: None,
            editor: LabelEditor::default(),
            pending_nav: None,
            agent_id: None,
            model_idx: 0,
            effort: LabelEffort::Low,
            fast: false,
            scope: LabelScope::Unlabeled,
            starting: false,
            starting_seq: 0,
            start_error: None,
            new_job: None,
            focus_edit_after_save: false,
            add_folder: None,
            export_ds: None,
            confirm_delete_job: None,
            confirm_delete_image: None,
            busy: HashSet::new(),
            removed: HashSet::new(),
            job_event_seq: HashMap::new(),
            image_event_seq: HashMap::new(),
            jobs_seq: 0,
            form_seq: 0,
            images_seq: 0,
            images_reqs: HashMap::new(),
            pending_image_events: HashMap::new(),
            logs_seq: 0,
            logs_reqs: HashMap::new(),
            pending_log_events: HashMap::new(),
            boxes_scroll: ScrollHandle::new(),
            logs_scroll: ScrollHandle::new(),
        }
    }
}
