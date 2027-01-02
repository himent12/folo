//! The root view: window chrome, sidebar navigation, routing, data fetching, the live event pump,
//! keyboard actions and the overlay layers (palette, dialogs, inspector, toasts).

mod actions;
#[cfg(test)]
mod bench_tests;
mod chrome;
mod connection;
#[cfg(test)]
mod connection_and_rev_tests;
mod data;
#[cfg(test)]
mod dataset_filters_tests;
#[cfg(test)]
mod dataset_loading_tests;
mod datasets;
mod forms;
#[cfg(test)]
mod image_and_unavailable_tests;
#[cfg(test)]
mod inputs_and_overlays_tests;
#[cfg(test)]
mod label_editor_tests;
#[cfg(test)]
mod label_jobs_tests;
mod lists;
#[cfg(test)]
mod lists_and_models_tests;
#[cfg(test)]
mod live_history_tests;
mod navigation;
mod new_run;
mod overlay_state;
mod playground;
mod playground_batch;
#[cfg(test)]
mod playground_batch_tests;
mod playground_compare;
#[cfg(test)]
mod playground_tests;
mod playground_thresholds;
#[cfg(test)]
mod playtest_ux_tests;
mod register;
mod render;
#[cfg(test)]
mod rl_tests;
#[cfg(test)]
mod run_actions_compare_tests;
#[cfg(test)]
mod run_page_tests;
#[cfg(test)]
mod select_driving;
#[cfg(test)]
mod task_models_tests;
#[cfg(test)]
pub(crate) mod test_helpers;
#[cfg(test)]
pub(crate) mod tests;
#[cfg(test)]
mod theme_tests;
#[cfg(test)]
mod world_tests;

#[cfg(test)]
mod previews {
    pub(super) use super::datasets::PREVIEW_PAGE;
}
#[cfg(test)]
mod titlebar {
    pub(super) use super::chrome::TITLEBAR;
}

use std::{
    cell::RefCell,
    collections::{BTreeMap, HashMap, HashSet},
    rc::Rc,
    sync::Arc,
};

use folo_ui::{
    App, AppContext, Bounds, Context, Entity, FocusHandle, KeyBinding, Pixels, ScrollHandle, SharedString,
    Subscription, Task, Window, actions, px,
};

use crate::api::*;
use crate::input::{InputEvent, TextInput};
use crate::store::*;
use crate::theme::{Mode, theme};
use crate::ui::*;

pub(crate) use actions::picked as picked_path;
pub use chrome::logo;
pub(crate) use chrome::{MAIN_NAV, SETTINGS_NAV};
pub use connection::{Connector, Reason};
pub(crate) use connection::{drop_textures, persistable_server_url};
pub use forms::{
    ARCHS, BATCHES, IMGSZ, NewRunForm, SYNTH_CLASSES, SYNTH_IMGSZ, SynthForm, device_label, format_lr,
    gpu_index, retry_batch, synth_errors,
};
pub(crate) use forms::{parse_grouped_u64, trim_optional_plus};
pub(crate) use navigation::reveal_bounds_in_scroll;
pub use navigation::{Route, Section, focus_ring};
pub use overlay_state::{
    DeleteTarget, Drag, DsTab, Inspector, LogFilter, Palette, PaletteRow, PaletteTarget, PlayImage,
    RunFilter, SampleView, ServerMode, SplitCounts, Toast,
};
pub use playground::{IMAGE_FORMATS, PLAY_CONF_FLOOR};
pub use render::{follow_system_appearance, is_dark};
pub(crate) type Cx<'a> = Context<'a, FoloApp>;

actions!(
    folo,
    [
        OpenPalette,
        NewRunAction,
        GoOverview,
        GoDatasets,
        GoRuns,
        GoModels,
        GoBenchmarks,
        GoPlayground,
        GoLabeling,
        GoWorld,
        GoRl,
        GoSettings,
        ToggleTheme,
        ToggleSidebar,
        ToggleFullscreen,
        Back,
        Forward,
        Dismiss,
        OpenImage,
        FocusNext,
        FocusPrev,
        Submit,
        NextRegion,
        PrevRegion,
    ]
);

pub fn bind_keys(cx: &mut App) {
    macro_rules! binds {
        ($($key:literal => $act:expr),* $(,)?) => {
            cx.bind_keys([$(KeyBinding::new($key, $act, None)),*])
        };
    }
    binds![
        "ctrl-k" => OpenPalette, "ctrl-p" => OpenPalette, "ctrl-n" => NewRunAction,
        "ctrl-1" => GoOverview, "ctrl-2" => GoDatasets, "ctrl-3" => GoRuns, "ctrl-4" => GoModels,
        "ctrl-5" => GoBenchmarks, "ctrl-6" => GoPlayground, "ctrl-7" => GoLabeling, "ctrl-8" => GoWorld,
        "ctrl-9" => GoRl, "ctrl-," => GoSettings,
        "ctrl-b" => ToggleSidebar, "ctrl-shift-l" => ToggleTheme, "f11" => ToggleFullscreen,
        "alt-left" => Back, "alt-right" => Forward, "escape" => Dismiss, "ctrl-o" => OpenImage,
        "tab" => FocusNext, "shift-tab" => FocusPrev, "f6" => NextRegion, "shift-f6" => PrevRegion,
        "ctrl-enter" => Submit,
    ];
}

pub type Action = Rc<dyn Fn(&mut FoloApp, &mut Window, &mut Context<FoloApp>)>;

pub fn act(f: impl Fn(&mut FoloApp, &mut Window, &mut Context<FoloApp>) + 'static) -> Action {
    Rc::new(f)
}

/// Creates a [`TextInput`] initialized with `initial` text.
pub(super) fn text_input(
    placeholder: impl Into<SharedString>,
    initial: impl Into<SharedString>,
    cx: &mut Context<FoloApp>,
) -> Entity<TextInput> {
    let (placeholder, initial) = (placeholder.into(), initial.into());
    cx.new(|cx| {
        let mut i = TextInput::new(placeholder, cx);
        i.set_text(initial, cx);
        i
    })
}

/// Sets the text of a [`TextInput`] entity.
pub(super) fn set_input(input: &Entity<TextInput>, text: impl Into<SharedString>, cx: &mut Context<FoloApp>) {
    let text = text.into();
    input.update(cx, |i, cx| i.set_text(text, cx));
}

crate::struct_defaults! {
pub struct FoloApp => fn defaults(
    api: Arc<dyn Backend>,
    frozen: bool,
    calm: bool,
    window: &Window,
    cx: &mut Context<Self>,
    [
        server_url, ds_search, ds_img_search, run_search, log_search, model_search,
        bench_search, label_search, play_profile_budget, play_thresh_json, play_thresh_filter,
        rl_goal_input,
    ]: [Entity<TextInput>; 12],
    subs: Vec<Subscription>,
) {
    pub store: Store = Store::new(api),
    pub route: Route = Route::Overview,
    pub history: Vec<Route>,
    pub forward_history: Vec<Route>,
    pub mode: Mode = theme(cx).mode,
    pub theme_prefs: crate::theme::ThemePrefs,
    pub themes: crate::theme::Catalog = crate::theme::Catalog::builtin(),
    pub system_dark: bool = is_dark(window.appearance()),
    pub themes_loading: bool,
    frame_mode: Option<Mode>,
    pub frozen: bool = frozen,
    pub hold_loading: bool,
    pub state_path: Option<std::path::PathBuf>,
    pub shown_mode: crate::window_state::WindowMode = crate::window_state::WindowMode::Windowed,

    pub root_focus: FocusHandle = cx.focus_handle(),
    pub focus: RefCell<HashMap<SharedString, FocusHandle>>,
    pub switch_seen: RefCell<HashMap<String, (bool, Option<std::time::Instant>)>>,
    pub kb: bool,
    pub pointer_moved: bool,
    pub page_scroll: ScrollHandle,
    pub reveal_shortcuts: bool,
    pub scroll_drag: Option<(ScrollHandle, Pixels, Pixels)>,
    pub play_side_scroll: ScrollHandle,
    pub dialog_scroll: ScrollHandle,

    // Datasets
    pub ds_format_filter: Option<DatasetFormat>,
    pub ds_search: Entity<TextInput> = ds_search,
    pub ds_sort: crate::screens::datasets::DatasetSort = crate::screens::datasets::DatasetSort::Name,
    pub ds_sort_desc: bool,
    pub ds_tab: DsTab = DsTab::Images,
    pub ds_split: Option<Split>,
    pub ds_img_search: Entity<TextInput> = ds_img_search,
    pub ds_img_query: String,
    pub ds_img_sort: crate::screens::datasets::ImageSort = crate::screens::datasets::ImageSort::Default,
    pub ds_img_dataset: Option<String>,
    pub ds_class: Option<(String, u32)>,
    pub ds_empty_of: Option<String>,
    pub ds_boxes: bool = true,
    pub ds_fill: bool,
    pub ds_split_counts: RefCell<Option<SplitCounts>>,
    pub images_more: HashMap<String, u64>,
    pub failed_pages: HashMap<String, datasets::FailedImagePage>,
    pub images_seq: u64,
    pub preview_reads: HashMap<String, u64>,
    pub ds_recheck: HashSet<String>,
    pub ds_reads: HashMap<String, u64>,
    pub ds_read_seq: u64,
    pub issue_reads: HashMap<String, u64>,
    pub issue_read_seq: u64,
    pub ds_tile: f32 = 168.,
    pub ds_hover_tile: Option<String>,
    pub ds_filter_cache: RefCell<Option<crate::screens::datasets::DatasetFilterCache>>,
    pub ds_cli: crate::screens::datasets::DatasetCliState,
    pub grid_scroll: folo_ui::UniformListScrollHandle,
    pub ds_scroll_anchor: Option<datasets::DatasetScrollAnchor>,
    pub grid_width: Rc<std::cell::Cell<Pixels>> = Rc::new(std::cell::Cell::new(px(900.))),
    pub(crate) grid_focus: Option<crate::screens::datasets::GridFocus>,
    pub inspector: Option<Inspector>,
    pub inspector_focus: FocusHandle = cx.focus_handle(),
    overlay_return: Option<overlay_state::OverlayReturn>,
    pub(crate) verify_focus: Option<FocusHandle>,
    inspector_return: Option<FocusHandle>,
    pub hist_hover: HashMap<&'static str, f32>,

    // Runs
    pub run_filter: RunFilter = RunFilter::All,
    pub run_family_filter: Option<crate::arch::ArchFamily>,
    pub run_arch_filter: Option<Arch>,
    pub run_search: Entity<TextInput> = run_search,
    pub run_error_details: Option<String>,
    pub chart_hover: Option<f32>,
    pub chart_hover_on: Option<&'static str>,
    pub run_x_fit: Option<bool>,
    pub sample_view: SampleView = SampleView::Both,
    pub sample_conf: f32 = crate::screens::runs::SAMPLE_CONF.0,
    pub sample_error_filter: crate::screens::runs::SampleErrorFilter = crate::screens::runs::SampleErrorFilter::All,
    pub sample_sort: crate::screens::runs::SampleSort = crate::screens::runs::SampleSort::Default,
    pub sample_show_all: bool,
    pub log_filter: LogFilter = LogFilter::All,
    pub log_search: Entity<TextInput> = log_search,
    pub(crate) log_cache: crate::screens::runs::LogFilterCache,
    pub loss_parts: [bool; 4] = [true; 4],
    pub run_chart_opts: crate::screens::runs::RunChartOpts,
    pub run_compare: crate::screens::runs::RunCompareState,
    pub log_scroll: ScrollHandle,
    pub per_class_scroll: ScrollHandle,
    pub pc_scroll: ScrollHandle,
    pub log_seen: u64,
    pub log_follow: bool = true,
    pub log_last_y: Pixels = px(0.),
    pub log_run: Option<String>,
    pub sample_epoch: Option<u32>,

    // Models & lists
    pub models_family_filter: Option<crate::arch::ArchFamily>,
    pub models_arch_filter: Option<Arch>,
    pub model_search: Entity<TextInput> = model_search,
    pub bench_search: Entity<TextInput> = bench_search,
    pub label_search: Entity<TextInput> = label_search,
    pub model_classes_expanded: HashSet<String>,
    pub export_open: bool,
    pub exporting: HashSet<(String, &'static str)>,
    pub model_cli: crate::screens::models::ModelCliState,
    pub model_compare: crate::screens::models::ModelCompareState,
    pub(crate) model_eval_cache: crate::screens::models::ModelEvalCache,
    pub pr_hover: Option<f32>,
    pub pr_focus: Option<u32>,
    pub pr_pin: Option<u32>,
    pub class_table_sort: Option<(&'static str, bool)>,
    pub export_hl: usize,
    pub models_sort: Option<(&'static str, bool)> = Some(("map", true)),
    pub runs_sort: Option<(&'static str, bool)> = Some(("created", true)),
    pub confusion_norm: bool = true,
    pub cm_cell: Option<(usize, usize)>,
    pub(crate) cm_hovered: bool,
    /// Actual and predicted class to keep in view when paging or resizing the confusion matrix.
    pub cm_anchor: (usize, usize),

    // Playground
    pub play_model: Option<String>,
    play_model_run: Option<String>,
    play_model_gone: Option<String>,
    pub play_conf: f32 = playground::DEFAULT_PLAY_CONF,
    pub play_fetched_floor: f32 = PLAY_CONF_FLOOR,
    pub(crate) play_fetched_per_class: BTreeMap<u32, f32>,
    pub play_boxes: bool = true,
    pub play_labels: bool = true,
    pub play_class: Option<u32>,
    pub play_picker_open: bool,
    pub play_iou: f32 = 0.7,
    pub play_iou_override: bool,
    pub play_inference: crate::screens::playground::PlayInference,
    pub play_profile: crate::screens::playground::PlayProfileState,
    pub play_profile_budget: Entity<TextInput> = play_profile_budget,
    pub(crate) play_iou_committed: f32 = 0.7,
    pub play_target: Option<crate::local::Target>,
    play_line: Arc<std::sync::atomic::AtomicU64>,
    pub local_gpu: Load<String>,
    pub play_image: Option<PlayImage>,
    pub play_pred: Load<PredictResponse>,
    pub play_hover: Option<usize>,
    pub(crate) play_hover_from_stage: bool,
    pub play_drop_hover: bool,
    pub play_zoom: f32 = 1.0,
    pub play_pan: (f32, f32),
    pub play_drag: Option<(folo_ui::Point<Pixels>, (f32, f32))>,
    play_load_seq: u64,
    play_loading: Option<Option<(String, String)>>,
    play_open_seq: u64,
    play_image_gen: u64,
    play_pred_seq: u64,
    pub play_pred_pending: bool,
    pub play_pred_dim: bool,
    play_pred_for: Option<(u64, String)>,
    pub play_compare: crate::screens::playground::PlayCompareState,
    pub play_batch: crate::screens::playground::PlayBatchState,
    pub play_thresholds: crate::screens::playground::PlayThresholdsState,
    pub(crate) play_thresh_import_seq: u64,
    pub play_thresh_json: Entity<TextInput> = play_thresh_json,
    pub play_thresh_filter: Entity<TextInput> = play_thresh_filter,
    pub play_thresh_scroll: ScrollHandle,

    // Interactive example on an empty Overview
    pub(crate) show_example_boxes: bool = true,

    // Settings & connection
    pub server_mode: ServerMode = ServerMode::Mock,
    pub server_url: Entity<TextInput> = server_url,
    pub saved_server_url: Option<String>,
    pub spawn_server: bool = true,
    server_proc: Option<crate::api::http::ServerProcess>,
    pub connecting: Option<SharedString>,
    pub connector: Connector,
    pub local_url: Option<String>,
    pub local_dir: Option<String>,
    pub connected_url: Option<String>,
    pub recover_tries: u32,
    pub recover_wait: u32,
    pub start_error: Option<SharedString>,
    pub reached: bool,
    pub system_out: bool,
    pub system_seq: u64,
    pub reduce_motion: bool = calm,
    pub sidebar_collapsed: bool,

    // Overlays & services
    pub palette: Option<Palette>,
    pub new_run: Option<NewRunForm>,
    pub new_run_draft: Option<NewRunForm>,
    pub new_run_last: Option<(crate::arch::ArchFamily, usize, usize, f32)>,
    pub open_new_run_pending: bool,
    pub(crate) register: Option<register::RegisterForm>,
    pub synth: Option<SynthForm>,
    pub synth_seq: u64,
    pub restore_pending: bool,
    pub narrow: bool,
    pub(crate) last_scale_factor: f32 = 1.5,
    pub window_activations: u64,
    pub confirm_stop: Option<String>,
    pub confirm_delete: Option<DeleteTarget>,
    pub confirm_close: Option<Vec<String>>,
    pub close_checking: bool,
    pub delete_files: bool,
    pub overlay_presses: crate::overlays::OverlayPresses,
    pub nr_estimate: Option<(String, Load<RunEstimate>)>,
    pub nr_estimate_last: Option<RunEstimate>,
    pub throughput: Load<ThroughputTable>,
    pub cloud: crate::cloud::CloudState,
    pub bench: crate::bench::BenchState,
    pub label: crate::label::LabelState,
    pub world: crate::world::WorldState,
    pub rl: crate::rl::RlState,
    pub rl_goal_input: Entity<TextInput> = rl_goal_input,
    pub route_pending: Option<Route>,
    pub deleted: navigation::Deleted,
    pub tp_view: usize,
    pub tp_all: bool,
    pub bench_busy: bool,
    pub bench_note: Option<(Tone, String)>,
    pub nr_estimate_gen: u64,
    pub scroll_end_pending: u8,
    pub reveal_pending: u8,
    pub key_hint: RefCell<Option<SharedString>>,
    pub toasts: Vec<Toast>,
    pub toast_hover: Option<u64>,
    pub toasts_expanded: bool,
    pub toast_focus: Option<u64>,
    pub toast_stack_focus: bool,
    toast_seq: u64,
    pub menu_open: Option<&'static str>,
    pub menu_hl: usize,
    pub menu_typeahead: crate::controls::SelectTypeahead,
    pub menu_scroll: ScrollHandle,
    pub menu_trigger: Rc<std::cell::Cell<Option<Bounds<Pixels>>>>,
    pub cm_cols: Rc<std::cell::Cell<Option<Pixels>>>,
    pub insp_view: Rc<std::cell::Cell<Option<Bounds<Pixels>>>>,
    pub insp_list_scroll: ScrollHandle,
    pub play_view: Rc<std::cell::Cell<Option<Bounds<Pixels>>>>,

    pub drag: Option<Drag>,
    pub slider_bounds: Rc<RefCell<HashMap<&'static str, Bounds<Pixels>>>>,
    pub slider_ranges: RefCell<HashMap<&'static str, (f32, f32)>>,

    subscriptions: HashMap<String, crate::api::Subscription>,
    subscribing: HashSet<String>,
    stream_lost: HashSet<String>,
    /// Cloud runs whose stream last said that they wait for a machine.
    provisioning: HashSet<String>,
    history_retry: HashSet<String>,
    reconnects: u64,
    sub_attempt: HashMap<String, u64>,
    backend_gen: u64,
    connect_seq: u64,
    list_tickets: lists::ListTickets,
    history_tickets: HashMap<(String, &'static str), u64>,
    history_seq: u64,
    _tasks: Vec<Task<()>>,
    _subs: Vec<Subscription> = subs,
}
}

impl FoloApp {
    pub fn new(api: Arc<dyn Backend>, frozen: bool, window: &mut Window, cx: &mut Cx<'_>) -> Self {
        let calm = os_prefers_reduced_motion();
        set_reduce_motion(calm);
        let mut subs = Vec::new();
        let mut sub_input = |placeholder: &'static str,
                             cx: &mut Context<Self>,
                             on_change: fn(&mut Self, &str, &mut Context<Self>)| {
            let input = cx.new(|cx| TextInput::new(placeholder, cx));
            subs.push(cx.subscribe(&input, move |this, _, ev: &InputEvent, cx| {
                let InputEvent::Changed(text) = ev;
                on_change(this, text, cx);
                cx.notify();
            }));
            input
        };
        let server_url = text_input("http://127.0.0.1:7878", "http://127.0.0.1:7878", cx);
        let [ds_search, run_search, model_search, bench_search, label_search, play_thresh_filter] = [
            "Filter by name or path",
            "Filter by name, dataset or arch",
            "Filter by name, class or arch",
            "Search benchmarks",
            "Filter by name or class",
            "Filter classes…",
        ]
        .map(|p| sub_input(p, cx, |_, _, _| {}));
        let ds_img_search = sub_input("Search files", cx, |this, text, _| {
            if let Route::Dataset(id) = &this.route {
                this.ds_img_dataset = Some(id.clone());
            }
            this.ds_img_query = text.to_string();
            this.ds_hover_tile = None;
            this.ds_scroll_anchor = None;
            this.grid_scroll.scroll_to_item(0, folo_ui::ScrollStrategy::Top);
        });
        let log_search = sub_input("Search logs", cx, |this, _, _| {
            this.log_follow = true;
            this.log_scroll.scroll_to_bottom();
        });
        let play_thresh_json = sub_input(
            r#"{"global":{"best_conf":0.35},"per_class":[{"class":0,"best_conf":0.5}]}"#,
            cx,
            |this, _, _| this.play_thresholds.import_error = None,
        );
        let play_profile_budget = sub_input("Budget ms (e.g. 33.3)", cx, |this, text, _| {
            this.play_profile.budget_changed(text);
        });
        set_input(&play_profile_budget, "33.3", cx);
        let rl_goal_input = sub_input(
            "Describe the target skills, hazards, or curriculum to generate…",
            cx,
            |this, text, _| this.rl.goal = text.to_string(),
        );
        let mut this = Self::defaults(
            api,
            frozen,
            calm,
            window,
            cx,
            [
                server_url,
                ds_search,
                ds_img_search,
                run_search,
                log_search,
                model_search,
                bench_search,
                label_search,
                play_profile_budget,
                play_thresh_json,
                play_thresh_filter,
                rl_goal_input,
            ],
            subs,
        );
        window.focus(&this.root_focus);
        if !frozen {
            this.start_pump(cx);
        }
        this._subs.push(cx.on_app_quit(|this: &mut Self, _| {
            this.server_proc = None;
            async {}
        }));
        this
    }

    /// Runs `work` on the background executor, then applies the result on the UI thread.
    pub(super) fn spawn_bg<T: Send + 'static>(
        &self,
        cx: &mut Context<Self>,
        work: impl FnOnce() -> T + Send + 'static,
        apply: impl FnOnce(&mut Self, T, &mut Context<Self>) + 'static,
    ) {
        let task = cx.background_executor().spawn(async move { work() });
        cx.spawn(async move |this, cx| {
            let res = task.await;
            this.update(cx, |this, cx| apply(this, res, cx)).ok();
        })
        .detach();
    }

    /// Runs `work` on the background executor, then applies the result with `window` on the UI thread.
    pub(super) fn spawn_bg_window<T: Send + 'static>(
        &self,
        window: &Window,
        cx: &mut Context<Self>,
        work: impl FnOnce() -> T + Send + 'static,
        apply: impl FnOnce(&mut Self, T, &mut Window, &mut Context<Self>) + 'static,
    ) {
        let handle = window.window_handle();
        let task = cx.background_executor().spawn(async move { work() });
        cx.spawn(async move |this, cx| {
            let res = task.await;
            handle.update(cx, |_, w, cx| this.update(cx, |this, cx| apply(this, res, w, cx))).ok();
        })
        .detach();
    }

    /// Runs `apply` on the UI thread after `wait`.
    pub(super) fn spawn_after(
        &self,
        wait: std::time::Duration,
        cx: &mut Cx<'_>,
        apply: impl FnOnce(&mut Self, &mut Cx<'_>) + 'static,
    ) {
        cx.spawn(async move |this, cx| {
            cx.background_executor().timer(wait).await;
            this.update(cx, apply).ok();
        })
        .detach();
    }
}
