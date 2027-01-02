//! Vision benchmarks (servers with `vision_bench`, docs/BENCH.md): state, forms, keyboard
//! dispatch, loading, live SSE streaming, comparison, and external prediction import.

mod compare;
mod contestants;
mod external;
mod forms;
mod sync;

use crate::app::Cx;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use folo_ui::{Entity, ScrollHandle, Window};

use crate::api::*;
use crate::app::{FoloApp, Route};
use crate::input::TextInput;
use crate::store::Load;

pub(crate) use compare::displayed_scaled;
#[cfg(test)]
pub use compare::reconcile_compare_entries;
pub use compare::{
    COMPARE_CLS_SHOWN, COMPARE_MAX, COMPARE_SLOTS, best_in_row, compare_caveats, compare_class_rows,
    compare_condition_rows, default_compare_entries, intervals_domain, intervals_verdict, is_comparable,
};
#[cfg(test)]
pub use contestants::model_fits;
pub use contestants::{loop_pool_likely_empty, loop_pool_overlaps};
pub use external::validate_box_scores;
#[cfg(test)]
pub use external::{
    check_predictions, parse_predictions_text, parts_of, suggest_external_name, upload_external_predictions,
};
pub use forms::{SourceChoice, SourceId, SourcePick, is_generated_source, validate_generated_bench};
#[cfg(test)]
pub use forms::{parse_bench_gen_classes, parse_bench_gen_images, parse_bench_gen_seed};
pub use sync::preview_severity;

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

/// Splits a benchmark can be made from (`val` first: held out from training).
pub const BENCH_SPLITS: [Split; 3] = [Split::Val, Split::Test, Split::Train];
/// Long-side image resolution presets for generated benchmarks (`32..=4096`, default `640`).
pub const BENCH_GEN_IMGSZ: [u32; 4] = [256, 320, 640, 1024];
/// Generation count presets for the New loop form.
pub const LOOP_GENERATIONS: [u32; 3] = [1, 2, 3];
/// Student epoch presets for the New loop form.
pub const LOOP_EPOCHS: [u32; 3] = [10, 30, 60];
/// Images an entry page shows at first, and how many more each Show more adds.
pub const ENTRY_IMAGES_PAGE: u32 = 24;

/// Which source mode the New benchmark form is configuring.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum BenchSourceKind {
    #[default]
    Existing,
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

/// "Design with an agent" on a benchmark's Plan tab.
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

crate::struct_defaults! {
/// "Import predictions" inline form on a benchmark's Leaderboard tab (external model contestant).
pub struct ExternalEntryForm => pub(super) fn new(
    bench: String,
    seq: u64,
    file_path: Entity<TextInput>,
    name: Entity<TextInput>,
) {
    pub bench: String = bench,
    pub seq: u64 = seq,
    pub file_path: Entity<TextInput> = file_path,
    pub checked_path: Option<String>,
    pub name: Entity<TextInput> = name,
    pub suggested_name: Option<String>,
    pub scored: bool = true,
    pub scored_edited: bool,
    pub reading: bool,
    pub file_name: Option<String>,
    pub file_bytes: u64,
    pub check: Option<Result<external::CheckedExternal, String>>,
    pub submitting: bool,
    pub cancel: Option<Arc<AtomicBool>>,
    pub error: Option<ApiError>,
    pub show_how: bool,
}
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
    #[default]
    Worst,
    Order,
}

impl ImageSort {
    /// Wire query value for `/api/bench/{id}/entries/{entry}/images`.
    pub fn as_str(self) -> &'static str {
        match self {
            ImageSort::Worst => "worst",
            ImageSort::Order => "order",
        }
    }
}

/// An entry's images as far as they are paged in.
pub struct EntryImages {
    pub sort: ImageSort,
    pub page: Load<BenchEntryImagePage>,
    pub more: bool,
    pub more_error: Option<ApiError>,
    pub seq: u64,
}

/// What a reload fetches.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Reload {
    Entries,
    Loops,
    List,
}

/// One-shot scroll reveal target for the Entry Images panel.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EntryImageReveal {
    Preview,
    Tile(String),
}

/// The bench form the page on screen shows, the one a key goes to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BenchForm {
    NewBench,
    NewLoop,
    Design,
    External,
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
    pub(crate) styles: HashMap<String, crate::charts::ComparisonSlots>,
    pub compare_all_classes: bool,
    pub form_seq: u64,
    pub ev_seq: u64,
    pub touched: HashMap<String, u64>,
    pub removed: HashMap<String, u64>,
    pub early_list: Vec<Bench>,
    pub early_entries: HashMap<String, Vec<BenchEntry>>,
    pub early_loops: HashMap<String, Vec<BenchLoop>>,
    pub reloading: HashMap<(String, Reload), bool>,
    pub refresh_failures: HashSet<(String, Reload)>,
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

impl FoloApp {
    /// Closes `form` and returns focus to the button that opened it.
    pub fn close_bench_form(&mut self, form: BenchForm, window: &mut Window, cx: &mut Cx<'_>) {
        let opener = match form {
            BenchForm::Design => {
                self.bench.design = None;
                "bench-design"
            }
            BenchForm::NewLoop => {
                self.bench.new_loop = None;
                "bench-loop-new"
            }
            BenchForm::NewBench => {
                self.bench.new_bench = None;
                "bench-new"
            }
            BenchForm::External => {
                self.bench.external = None;
                "bench-external-open"
            }
        };
        window.focus(&self.fh(opener, cx));
        cx.notify();
    }

    /// The inline form shown on the page now, if any (a form left on another tab isn't).
    pub fn shown_bench_form(&self) -> Option<BenchForm> {
        let on_tab = |tab, bench: &str| {
            matches!(&self.route, Route::Bench(id) if id == bench) && self.bench.tab == tab
        };
        if self.bench.external.as_ref().is_some_and(|f| on_tab(BenchTab::Leaderboard, &f.bench)) {
            Some(BenchForm::External)
        } else if self.bench.design.as_ref().is_some_and(|f| on_tab(BenchTab::Plan, &f.bench)) {
            Some(BenchForm::Design)
        } else if self.bench.new_loop.as_ref().is_some_and(|f| on_tab(BenchTab::Loops, &f.bench)) {
            Some(BenchForm::NewLoop)
        } else {
            (self.bench.new_bench.is_some() && self.route == Route::Benches).then_some(BenchForm::NewBench)
        }
    }

    /// Esc: closes a visible entry image preview, stands down a pending delete, or closes the open form.
    pub fn dismiss_bench_form(&mut self, window: &mut Window, cx: &mut Cx<'_>) -> bool {
        if let Route::BenchEntry(bid, eid) = &self.route
            && let Some((_, _, img_id)) =
                self.bench.selected_entry_image.as_ref().filter(|(sb, se, _)| sb == bid && se == eid).cloned()
        {
            let key = (bid.clone(), eid.clone());
            self.bench.selected_entry_image = None;
            self.bench.entry_image_reveal = None;
            let filter = self.bench.entry_image_filter;
            let visible =
                self.bench_by_id(&key.0).is_some()
                    && self.bench.entries.get(&key.0).and_then(|l| l.ready()).is_some_and(|l| {
                        l.iter().any(|e| e.id == key.1 && e.status == BenchEntryStatus::Done)
                    })
                    && self.bench.results.get(&key).is_some_and(|l| l.ready().is_some())
                    && self.bench.entry_images.get(&key).and_then(|x| x.page.ready()).is_some_and(|p| {
                        p.images.iter().any(|im| {
                            im.image.id == img_id
                                && crate::screens::bench::entry_image_matches_filter(im, filter)
                        })
                    });
            if visible {
                self.bench.entry_image_reveal = Some(EntryImageReveal::Tile(img_id.clone()));
                let pre =
                    if self.bench_image_failed(&key.0, &img_id, None) { "eimg-retry-" } else { "eimg-open-" };
                window.focus(&self.fh(format!("{pre}{img_id}"), cx));
                cx.notify();
                return true;
            }
        }
        if let Some((bench, item)) = self.bench.confirm_delete.take()
            && matches!(&self.route, Route::Bench(cur) if cur == &bench)
            && let Some(target) = match item {
                None => Some("bench-del".to_string()),
                Some(id) if self.bench.tab == BenchTab::Loops && self.has_bench_loop(&bench, &id) => {
                    Some(format!("bench-loop-{id}-del"))
                }
                Some(id) if self.bench.tab == BenchTab::Leaderboard && self.has_bench_entry(&bench, &id) => {
                    Some(format!("bench-entry-{id}-del"))
                }
                Some(_) => None,
            }
        {
            window.focus(&self.fh(target, cx));
            cx.notify();
            return true;
        }
        let Some(form) = self.shown_bench_form() else { return false };
        self.close_bench_form(form, window, cx);
        true
    }

    /// Ctrl+Enter: submits the inline bench form on screen. False when none is open.
    pub fn submit_bench_form(&mut self, cx: &mut Cx<'_>) -> bool {
        match self.shown_bench_form() {
            Some(BenchForm::NewBench) => self.submit_new_bench(cx),
            Some(BenchForm::NewLoop) => {
                let Some(b) = self.bench.new_loop.as_ref().map(|f| f.bench.clone()) else { return false };
                self.submit_new_loop(&b, cx);
            }
            Some(BenchForm::Design) => {
                if self.bench.design.as_ref().is_some_and(|f| f.proposal.is_none()) {
                    self.ask_design(cx);
                }
            }
            Some(BenchForm::External) => self.submit_external_entry(cx),
            None => return false,
        }
        true
    }
}
