//! What the Benchmarks screens hold: the tabs, the forms, an entry's paged images and the state per server.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use folo_ui::{Entity, ScrollHandle};

use super::create::SourceId;
use crate::api::*;
use crate::input::TextInput;
use crate::store::Load;

/// Status filter on the Benchmarks list page.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum BenchListFilter {
    #[default]
    All,
    Running,
    Scored,
}

/// The tabs of a benchmark's page.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum BenchTab {
    #[default]
    Leaderboard,
    Plan,
    Loops,
}

/// The splits a benchmark can be made from, in the order the form offers them (`val` first: a
/// benchmark should be held out from training).
pub const BENCH_SPLITS: [Split; 3] = [Split::Val, Split::Test, Split::Train];

/// Long-side image resolution presets offered for generated benchmarks (`32..=4096`, default `640`).
pub const BENCH_GEN_IMGSZ: [u32; 4] = [256, 320, 640, 1024];

/// Which source mode the New benchmark form is configuring.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum BenchSourceKind {
    /// Existing dataset split or labeled images from a labeling job.
    #[default]
    Existing,
    /// Deterministic procedural scenes generated on the server (`source.kind == "generated"`).
    Generated,
}

/// The New benchmark form on the Benchmarks page.
pub struct NewBenchForm {
    pub name: Entity<TextInput>,
    pub seq: u64,
    pub source_kind: BenchSourceKind,
    pub source: Option<SourceId>,
    pub split: usize,
    pub gen_images: Entity<TextInput>,
    pub gen_imgsz: usize,
    pub gen_classes: Entity<TextInput>,
    pub gen_seed: Entity<TextInput>,
    pub gen_vary_aspect: bool,
    pub submitting: bool,
    pub error: Option<ApiError>,
}

/// Who runs on a benchmark from its leaderboard: a model of the server, or a coding agent.
#[derive(Clone, Debug, PartialEq)]
pub enum Contender {
    Model(String),
    Agent(LabelAgentId),
}

/// The New loop form on a benchmark's Loops tab.
pub struct NewLoopForm {
    pub bench: String,
    pub seq: u64,
    pub teacher: Option<String>,
    pub pool: Option<SourceId>,
    pub generations: usize,
    pub epochs: usize,
    pub submitting: bool,
    pub error: Option<ApiError>,
}

pub const LOOP_GENERATIONS: [u32; 3] = [1, 2, 3];
pub const LOOP_EPOCHS: [u32; 3] = [10, 30, 60];

/// "Design with an agent" on a benchmark's Plan tab: the request, then the proposal beside the plan.
pub struct DesignForm {
    pub bench: String,
    pub agent: LabelAgentId,
    pub note: Entity<TextInput>,
    pub asking: bool,
    pub proposal: Option<BenchDesign>,
    pub applying: bool,
    pub error: Option<ApiError>,
    pub seq: u64,
}

/// "Import predictions" inline form on a benchmark's Leaderboard tab (external model contestant).
pub struct ExternalEntryForm {
    pub bench: String,
    pub seq: u64,
    pub file_path: Entity<TextInput>,
    pub checked_path: Option<String>,
    pub name: Entity<TextInput>,
    pub suggested_name: Option<String>,
    pub scored: bool,
    pub scored_edited: bool,
    pub reading: bool,
    pub file_name: Option<String>,
    pub file_bytes: u64,
    pub check: Option<Result<super::external::CheckedExternal, String>>,
    pub submitting: bool,
    pub cancel: Option<Arc<AtomicBool>>,
    pub error: Option<ApiError>,
    pub show_how: bool,
}

impl Drop for ExternalEntryForm {
    fn drop(&mut self) {
        if let Some(c) = self.cancel.take() {
            c.store(true, std::sync::atomic::Ordering::Relaxed);
        }
    }
}

/// How an entry's images are ordered.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub enum ImageSort {
    /// Most missed plus wrong boxes first.
    #[default]
    Worst,
    /// The benchmark's order.
    Order,
}

impl ImageSort {
    pub fn as_str(self) -> &'static str {
        match self {
            ImageSort::Worst => "worst",
            ImageSort::Order => "order",
        }
    }
}

/// Images an entry page shows at first, and how many more each Show more adds.
pub const ENTRY_IMAGES_PAGE: u32 = 24;

/// An entry's images as far as they are paged in.
pub struct EntryImages {
    pub sort: ImageSort,
    /// The pages so far, in one: `total` is the entry's whole count.
    pub page: Load<BenchEntryImagePage>,
    /// A next page is out.
    pub more: bool,
    pub more_error: Option<ApiError>,
    /// This load's number: an answer for an earlier sort or load is dropped.
    pub seq: u64,
}

/// What a reload fetches.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Reload {
    Entries,
    Loops,
    List,
}

/// Everything the Benchmarks screens show, per server (cleared on a source switch).
#[derive(Default)]
pub struct BenchState {
    pub list: Load<Vec<Bench>>,
    pub catalog: Load<BenchCatalog>,
    pub entries: HashMap<String, Load<Vec<BenchEntry>>>,
    pub loops: HashMap<String, Load<Vec<BenchLoop>>>,
    pub results: HashMap<(String, String), Load<BenchResult>>,
    pub tab: BenchTab,
    pub events: Option<(String, BenchSubscription)>,
    pub subscribing: Option<String>,
    pub sub_for: Option<String>,
    pub new_bench: Option<NewBenchForm>,
    pub new_loop: Option<NewLoopForm>,
    pub design: Option<DesignForm>,
    pub external: Option<ExternalEntryForm>,
    pub compare: HashMap<String, Vec<String>>,
    pub compare_all_classes: bool,
    pub form_seq: u64,
    pub ev_seq: u64,
    pub touched: HashMap<String, u64>,
    pub removed: HashMap<String, u64>,
    pub early_list: Vec<Bench>,
    pub early_entries: HashMap<String, Vec<BenchEntry>>,
    pub early_loops: HashMap<String, Vec<BenchLoop>>,
    pub reloading: HashMap<(String, Reload), bool>,
    pub agents: Load<Vec<LabelAgent>>,
    pub jobs: Load<Vec<LabelJob>>,
    pub entry_images: HashMap<(String, String), EntryImages>,
    pub image_sort: ImageSort,
    pub previews: HashMap<String, Load<BenchImagePage>>,
    pub run_model: Option<Contender>,
    pub starting: bool,
    pub confirm_delete: Option<(String, Option<String>)>,
    pub busy: HashSet<String>,
    pub list_stale: bool,
    pub leaderboard_sort: Option<(&'static str, bool)>,
    pub sort_bench: Option<String>,
    pub pinned_entry: Option<(String, String)>,
    pub expanded_errors: HashSet<(String, String)>,
    pub list_filter: BenchListFilter,
    pub list_sort: Option<(&'static str, bool)>,
    pub plan_preview_sev: HashMap<(String, String), u8>,
    pub selected_entry_image: Option<(String, String, String)>,
    pub entry_image_reveal: Option<EntryImageReveal>,
    pub entry_inspect_scroll: ScrollHandle,
    pub entry_inspect_hide_truth: bool,
    pub entry_inspect_hide_preds: bool,
    pub entry_inspect_errors_only: bool,
    pub entry_image_filter: crate::screens::bench::EntryImageFilter,
    pub entry_image_order: crate::screens::bench::EntryImageOrder,
    pub entry_grid_height: std::rc::Rc<std::cell::Cell<f32>>,
    pub entry_grid_min_h: Option<((String, String), f32)>,
}

/// One-shot scroll reveal target for the Entry Images panel (works in pointer and keyboard mode).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EntryImageReveal {
    Preview,
    Tile(String),
}
