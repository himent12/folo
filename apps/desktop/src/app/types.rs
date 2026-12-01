//! Small shared state types owned by `FoloApp` (filters, overlays, toasts, inspector, and drag state).

use std::sync::Arc;

use folo_ui::{Entity, Pixels, ScrollHandle, SharedString, Subscription};

use crate::api::{PredictInput, Sample};
use crate::input::TextInput;
use crate::ui::Tone;

use super::Action;

/// What the delete confirmation targets.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum DeleteTarget {
    Run(String),
    Dataset(String),
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum RunFilter {
    All,
    Active,
    Completed,
    Failed,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum DsTab {
    Images,
    Statistics,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum SampleView {
    Predictions,
    Truth,
    Both,
}

/// Run log level filter.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum LogFilter {
    All,
    Warn,
    Error,
}

pub struct Toast {
    pub id: u64,
    pub tone: Tone,
    pub title: SharedString,
    pub body: Option<SharedString>,
    pub action: Option<(SharedString, Action)>,
}

/// Frozen filtered/sorted run-sample list captured when opening the inspector from a run's samples.
#[derive(Clone, Debug)]
pub struct SampleSnapshot {
    pub epoch: u32,
    pub conf: f32,
    pub samples: Vec<Sample>,
}

/// Full-screen image inspector state over a dataset grid or run validation sample.
pub struct Inspector {
    pub dataset: String,
    pub index: usize,
    pub zoom: f32,
    pub pan: (f32, f32),
    pub drag_from: Option<(folo_ui::Point<Pixels>, (f32, f32))>,
    pub hover_box: Option<usize>,
    pub hover_from_stage: bool,
    pub focused_box: Option<usize>,
    pub boxes: bool,
    pub labels: bool,
    pub want: Option<String>,
    pub shown: Option<(String, Option<u32>, bool, String, crate::screens::datasets::ImageSort, usize)>,
    pub sample: Option<(String, SampleView)>,
    pub sample_snapshot: Option<SampleSnapshot>,
}

pub struct PlayImage {
    pub name: SharedString,
    pub input: PredictInput,
    pub encoded: Option<Arc<Vec<u8>>>,
    pub image: Arc<folo_ui::RenderImage>,
    pub width: u32,
    pub height: u32,
    pub batch_ref: Option<(u64, usize)>,
}

pub struct Palette {
    pub input: Entity<TextInput>,
    pub query: String,
    pub selected: usize,
    pub shown: Vec<(&'static str, String)>,
    pub scroll: ScrollHandle,
    pub(super) _sub: Subscription,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ServerMode {
    Mock,
    Local,
}

/// Active slider drag identifier.
pub struct Drag {
    pub id: &'static str,
}

/// Per-class box counts of one split, keyed by `(dataset, split, counts...)`.
pub type SplitCounts = ((String, crate::api::Split, usize, usize, usize), Vec<u64>);
