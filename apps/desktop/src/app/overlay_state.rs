//! Shared app state types, run/model descriptions, overlay lifecycle (toasts, palette,
//! confirmations, inspector), focus saving/restoration, and Esc (`dismiss`).

use std::sync::Arc;
use std::time::Duration;

use folo_ui::{
    App, AppContext, Context, Entity, FocusHandle, Focusable, Pixels, ScrollHandle, SharedString,
    Subscription, Window,
};

use crate::api::*;
use crate::input::{InputEvent, TextInput};
use crate::ui::*;

use super::{Action, FoloApp, Route};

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

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum LogFilter {
    All,
    Warn,
    Error,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ServerMode {
    Mock,
    Local,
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
    /// Whether the shortcut list is expanded in a short window.
    pub shortcuts_open: bool,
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

/// Stable identity for a command-palette row across list refreshes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PaletteTarget {
    Route(Route),
    StopRun(String),
    Theme(String),
    Command,
}

/// Visible palette row. Two resources can share a label, even in the same group.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PaletteRow {
    pub group: &'static str,
    pub title: String,
    pub target: PaletteTarget,
}

impl PaletteRow {
    pub(crate) fn same_target(&self, other: &Self) -> bool {
        match (&self.target, &other.target) {
            (PaletteTarget::Route(a), PaletteTarget::Route(b)) => a == b,
            (PaletteTarget::StopRun(a), PaletteTarget::StopRun(b)) => a == b,
            (PaletteTarget::Theme(a), PaletteTarget::Theme(b)) => a == b,
            (PaletteTarget::Command, PaletteTarget::Command) => self.title == other.title,
            _ => false,
        }
    }
}

pub struct Palette {
    pub input: Entity<TextInput>,
    pub query: String,
    pub selected: usize,
    pub shown: Vec<PaletteRow>,
    pub scroll: ScrollHandle,
    pub(super) _sub: Subscription,
}

/// Active slider drag identifier.
pub struct Drag {
    pub id: &'static str,
}

/// Per-class box counts of one split, keyed by `(dataset, split, counts...)`.
pub type SplitCounts = ((String, Split, usize, usize, usize), Vec<u64>);

#[derive(Clone, PartialEq, Eq)]
struct DetSig {
    class: u32,
    name: String,
    score_bits: u32,
    coords_bits: [u32; 4],
}

pub(super) struct OverlayReturn {
    handle: FocusHandle,
    route: Route,
    det_row: Option<(usize, Option<DetSig>)>,
}

/// Toast display duration (longer when an action button is present).
pub(super) fn toast_ttl(has_action: bool) -> Duration {
    Duration::from_millis(if has_action { 12_000 } else { 4200 })
}

impl FoloApp {
    pub const E2E_HELP: &'static str =
        "End-to-end: predicts boxes directly, without non-maximum suppression (NMS)";

    pub fn run_meta(&self, r: &Run) -> String {
        format!("{} · {}", self.store.run_arch(r).as_str(), self.store.run_dataset_name(r))
    }

    pub fn eval_split(&self, r: &Run) -> &'static str {
        self.store
            .dataset_summary(&r.config.dataset_id)
            .map_or("val", |d| if d.splits.val == 0 { "train" } else { "val" })
    }

    pub fn map_title(&self, r: &Run) -> &'static str {
        if self.eval_split(r) == "train" { "mAP on training images" } else { "Validation mAP" }
    }

    pub fn run_subtitle(
        &self,
        t: &crate::theme::Theme,
        r: &Run,
        size: crate::theme::TypeStep,
        color: folo_ui::Hsla,
        id: &str,
    ) -> folo_ui::Div {
        let mut rest = vec![self.store.run_dataset_name(r)];
        match &r.cloud {
            Some(c) => rest.push(self.cloud_device(r, c)),
            None if r.started.is_some() => rest.push(device_label(&r.device)),
            None => {}
        }
        if r.config.amp {
            rest.push("mixed precision".into());
        }
        if let Some(s) = r.started.as_deref().and_then(crate::api::time::parse) {
            let now = self.store.api.now();
            let when = if r.status.is_active() {
                crate::api::time::ago_live(s, now)
            } else {
                crate::api::time::ago(s, now)
            };
            rest.push(format!("started {when}"));
        }
        let arch = self.store.run_arch(r);
        let tag = (r.config.head == Head::O2o).then(|| e2e_tag(t, format!("e2e-{id}-{}", r.id)));
        meta_row(size, color, arch.as_str(), tag, &rest)
    }

    pub fn model_e2e(&self, m: &Model) -> bool {
        m.head == Head::O2o
    }

    pub fn toast(
        &mut self,
        tone: Tone,
        title: impl Into<SharedString>,
        body: Option<SharedString>,
        cx: &mut Context<Self>,
    ) {
        self.toast_with(tone, title, body, None, cx);
    }

    /// Show a notification with a required detail line.
    pub(crate) fn toast_detail(
        &mut self,
        tone: Tone,
        title: impl Into<SharedString>,
        body: impl Into<SharedString>,
        cx: &mut Context<Self>,
    ) {
        self.toast(tone, title, Some(body.into()), cx);
    }

    pub(crate) fn toast_api_err(&mut self, e: ApiError, cx: &mut Context<Self>) {
        self.toast(Tone::Danger, e.message, e.hint.map(Into::into), cx);
    }

    pub fn toast_with(
        &mut self,
        tone: Tone,
        title: impl Into<SharedString>,
        body: Option<SharedString>,
        action: Option<(SharedString, Action)>,
        cx: &mut Context<Self>,
    ) {
        self.toast_seq += 1;
        let id = self.toast_seq;
        let ttl = toast_ttl(action.is_some());
        self.toasts.push(Toast { id, tone, title: title.into(), body, action });
        while self.toasts.len() > 3 {
            let keep = |t: &Toast| t.id != id && Some(t.id) != self.toast_focus;
            let gone = self
                .toasts
                .iter()
                .position(|t| t.action.is_none() && keep(t))
                .or_else(|| (self.toasts.len() > 5).then(|| self.toasts.iter().position(keep)).flatten());
            let Some(i) = gone else { break };
            self.toasts.remove(i);
        }
        if !self.frozen {
            cx.spawn(async move |this, cx| {
                cx.background_executor().timer(ttl).await;
                while this
                    .update(cx, |this, _| {
                        this.toast_hover == Some(id) || this.toast_focus == Some(id) || this.toast_stack_focus
                    })
                    .unwrap_or(false)
                {
                    cx.background_executor().timer(Duration::from_millis(800)).await;
                }
                this.update(cx, |this, cx| {
                    this.toasts.retain(|t| t.id != id);
                    cx.notify();
                })
                .ok();
            })
            .detach();
        }
        cx.notify();
    }

    pub fn dismiss_toast(&mut self, id: u64, cx: &mut Context<Self>) {
        self.toasts.retain(|t| t.id != id);
        cx.notify();
    }

    pub fn open_palette(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.palette.is_some() {
            return self.close_palette(window, cx);
        }
        if self.modal_open() {
            return;
        }
        self.remember_focus(window, cx);
        self.ensure_benches(cx);
        self.ensure_label_jobs(cx);
        let input =
            cx.new(|cx| TextInput::new("Search runs, models, datasets, benchmarks and commands…", cx));
        let sub = cx.subscribe(&input, |this: &mut Self, _, ev: &InputEvent, cx| {
            let InputEvent::Changed(q) = ev;
            if let Some(p) = this.palette.as_mut() {
                p.query = q.to_string();
                p.selected = 0;
                p.shown.clear();
                p.scroll.set_offset(folo_ui::point(folo_ui::px(0.), folo_ui::px(0.)));
            }
            cx.notify();
        });
        window.focus(&input.read(cx).focus_handle(cx));
        self.palette = Some(Palette {
            input,
            query: String::new(),
            selected: 0,
            shown: Vec::new(),
            scroll: ScrollHandle::new(),
            _sub: sub,
        });
        cx.notify();
    }

    pub fn close_palette(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.palette = None;
        self.restore_focus(window);
        cx.notify();
    }

    fn play_det_sig(&self, idx: usize) -> Option<DetSig> {
        let pred = self.play_pred.ready()?;
        let b = *crate::screens::playground::filter_detections_with_per_class(
            &pred.boxes,
            self.play_conf,
            &self.play_thresholds.per_class,
            self.play_effective_class(),
        )
        .get(idx)?;
        Some(DetSig {
            class: b.class,
            name: b.name.clone(),
            score_bits: b.score.to_bits(),
            coords_bits: [b.x1.to_bits(), b.y1.to_bits(), b.x2.to_bits(), b.y2.to_bits()],
        })
    }

    fn focus_mounted_or_root(&mut self, handle: Option<FocusHandle>, window: &mut Window) {
        if let Some(fh) = handle.filter(|fh| window.is_focus_mounted(fh)) {
            window.focus(&fh);
            self.verify_focus = Some(fh);
        } else {
            self.verify_focus = None;
            window.focus(&self.root_focus);
        }
    }

    pub fn remember_focus(&mut self, window: &Window, cx: &App) {
        self.close_menus();
        if self.any_overlay() && self.overlay_return.is_some() {
            return;
        }
        self.overlay_return = window.focused(cx).map(|handle| {
            let det_row = (self.route == Route::Playground)
                .then(|| {
                    self.focus.borrow().iter().find_map(|(k, fh)| {
                        (fh.id == handle.id).then(|| k.strip_prefix("det-")?.parse::<usize>().ok()).flatten()
                    })
                })
                .flatten()
                .map(|idx| (idx, self.play_det_sig(idx)));
            OverlayReturn { handle, route: self.route.clone(), det_row }
        });
    }

    pub fn restore_focus(&mut self, window: &mut Window) {
        self.close_menus();
        let target = self.overlay_return.take().and_then(|ret| {
            let shifted = ret.det_row.as_ref().is_some_and(|(idx, saved)| self.play_det_sig(*idx) != *saved);
            (ret.route == self.route && !shifted).then_some(ret.handle)
        });
        self.focus_mounted_or_root(target, window);
    }

    pub fn ask_stop(&mut self, id: String, window: &mut Window, cx: &mut Context<Self>) {
        self.remember_focus(window, cx);
        self.confirm_stop = Some(id);
        window.focus(&self.fh("stop-cancel", cx));
        cx.notify();
    }

    pub fn ask_delete(&mut self, target: DeleteTarget, window: &mut Window, cx: &mut Context<Self>) {
        self.remember_focus(window, cx);
        self.palette = None;
        self.close_menus();
        self.confirm_delete = Some(target);
        self.delete_files = false;
        window.focus(&self.fh("del-cancel", cx));
        cx.notify();
    }

    pub fn open_inspector(
        &mut self,
        dataset: String,
        index: usize,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        self.ds_scroll_anchor = None;
        self.close_menus();
        self.inspector = Some(Inspector {
            dataset,
            index,
            zoom: 1.0,
            pan: (0., 0.),
            drag_from: None,
            hover_box: None,
            hover_from_stage: false,
            focused_box: None,
            boxes: true,
            labels: true,
            want: None,
            shown: None,
            sample: None,
            sample_snapshot: None,
            shortcuts_open: false,
        });
        self.inspector_return = window.focused(cx);
        window.focus(&self.inspector_focus);
        cx.notify();
    }

    pub fn open_sample(
        &mut self,
        dataset: String,
        image: String,
        run: String,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let view = self.sample_view;
        let snapshot = self.store.samples.get(&run).and_then(|l| l.ready()).map(|set| {
            let ordered = crate::screens::runs::sample_errors::ordered_filtered_samples(
                &set.samples,
                self.sample_conf,
                self.sample_error_filter,
                self.sample_sort,
            );
            let samples =
                if ordered.iter().any(|s| s.image_id == image) { ordered } else { set.samples.clone() };
            SampleSnapshot { epoch: set.epoch, conf: self.sample_conf, samples }
        });
        self.open_inspector(dataset.clone(), 0, window, cx);
        if let Some(i) = self.inspector.as_mut() {
            (i.want, i.sample, i.sample_snapshot) = (Some(image), Some((run, view)), snapshot);
        }
        self.ensure_dataset(&dataset, cx);
    }

    pub(crate) fn take_inspector(&mut self, cx: &mut Context<Self>) -> Option<Inspector> {
        let closed = self.inspector.take();
        if let Some(i) = &closed
            && self.ds_recheck.contains(&i.dataset)
        {
            self.ensure_dataset(&i.dataset, cx);
        }
        closed
    }

    pub fn close_inspector(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let grid_target = self.inspector.as_ref().and_then(|i| {
            if i.sample.is_some() || self.route != Route::Dataset(i.dataset.clone()) {
                return None;
            }
            let meta = self.filtered_image(&i.dataset, i.index)?.clone();
            let recheck_pending =
                self.ds_recheck.contains(&i.dataset) || self.ds_reads.contains_key(&i.dataset);
            Some((i.dataset.clone(), i.index, meta, recheck_pending))
        });
        let opener = self.inspector_return.take();
        if let Some((dataset, index, meta, recheck_pending)) = grid_target {
            let row = index / self.grid_cols();
            self.grid_scroll.scroll_to_item(row, folo_ui::ScrollStrategy::Center);
            let fh = self.fh(format!("tile-{}", meta.id), cx);
            window.focus(&fh);
            if recheck_pending {
                self.ds_scroll_anchor = Some(super::datasets::DatasetScrollAnchor {
                    dataset,
                    file: meta.file,
                    split: meta.split,
                    fallback_row: row,
                    intra_row: 0.,
                    strategy: Some(folo_ui::ScrollStrategy::Center),
                    pending_recheck: true,
                    focus_from: Some(fh),
                });
            }
            self.take_inspector(cx);
        } else {
            self.take_inspector(cx);
            self.focus_mounted_or_root(opener, window);
        }
        cx.notify();
    }

    pub fn dismiss(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.close_menus() {
        } else if self.confirm_close.is_some() {
            self.keep_open(window, cx);
        } else if self.palette.is_some() {
            self.close_palette(window, cx);
        } else if self.confirm_delete.take().is_some() || self.confirm_stop.take().is_some() {
            self.restore_focus(window);
        } else if self.cloud.disconnect.is_some() || self.cloud.terminate.is_some() {
            self.close_confirm(window, cx);
        } else if self.cloud.connect.is_some() {
            self.close_connect(window, cx);
        } else if self.new_run.is_some() {
            self.close_new_run(window, cx);
        } else if self.register.is_some() {
            self.close_register(window, cx);
        } else if self.synth.is_some() {
            self.close_synth(window, cx);
        } else if self.inspector.is_some() {
            self.close_inspector(window, cx);
        } else if self.dismiss_label_form(window, cx)
            || self.dismiss_world_form(window, cx)
            || self.dismiss_bench_form(window, cx)
        {
        } else if self.route == Route::Playground && self.play_batch.running {
            self.cancel_play_batch();
            self.toast(Tone::Neutral, "Batch run cancelled", None, cx);
        } else if let Some(p) = self.parent_route() {
            self.navigate(p, window, cx);
        }
        cx.notify();
    }
}

#[cfg(test)]
mod tests {
    use crate::api::RunStatus;
    use crate::app::test_helpers::AppHarness;
    use crate::app::{FoloApp, Route};
    use crate::theme::Mode;

    fn complete_running(this: &mut FoloApp) {
        this.store
            .runs
            .ready_mut()
            .unwrap()
            .iter_mut()
            .filter(|r| r.status == RunStatus::Running)
            .for_each(|r| r.status = RunStatus::Completed);
    }

    #[test]
    fn overlay_and_inspector_focus_handoff_fallbacks_and_auto_close() {
        let mut h = AppHarness::keys_on(1280., 800., Mode::Dark, Route::Runs);
        h.focus("runs-new");
        h.drive_frame(|t, w, cx| {
            t.open_palette(w, cx);
            t.ask_delete(crate::app::DeleteTarget::Run("run_52e8".into()), w, cx);
        });
        h.drive_frame(|t, w, cx| t.dismiss(w, cx));
        assert!(h.is_focused("runs-new"));

        // Vanishing opener falls back to root_focus.
        h.focus("live-mini");
        h.drive_frame(|t, w, cx| {
            t.open_palette(w, cx);
            complete_running(t);
            cx.notify();
        });
        h.drive_frame(|t, w, cx| t.close_palette(w, cx));
        assert!(h.drive(|t, w, _| t.root_focus.is_focused(w)));

        h.nav(Route::Settings);
        let conn_id = h.drive_frame(|t, w, cx| {
            let id = t.cloud.connections.ready().unwrap()[0].id.clone();
            t.focus_key(&format!("cloud-disc-{id}"), w, cx);
            id
        });
        h.drive_frame(|t, w, cx| t.ask_disconnect(conn_id.clone(), w, cx));
        h.notify_frame(|t, _| {
            t.cloud.disconnect = None;
            t.cloud.connections.ready_mut().unwrap().retain(|c| c.id != conn_id);
            t.restore_pending = true;
        });
        assert!(h.drive(|t, w, _| t.root_focus.is_focused(w)));

        // Shifting detection list invalidates saved det-0 opener.
        h.stage_play("m_44c0", "ds_3b91", "img_03417");
        h.drive_frame(|t, w, cx| {
            t.play_pred_seq += 1;
            let (seq, key) = (t.play_pred_seq, t.play_pred_for.clone().unwrap());
            let mut rep = t.play_pred.ready().unwrap().clone();
            rep.boxes[0].class += 1;
            rep.boxes[0].name = "replacement".into();
            w.focus(&t.fh("det-0", cx));
            t.open_palette(w, cx);
            t.play_pred_answered(seq, key, Ok(rep));
            cx.notify();
        });
        h.drive_frame(|t, w, cx| t.close_palette(w, cx));
        assert!(h.drive(|t, w, _| t.root_focus.is_focused(w)));

        // Tile preserves Alt+Left back nav, inspector close falls back when opener unmounts, empty dataset auto-closes without blocking clicks.
        let mut h = AppHarness::keys_on(1280., 800., Mode::Dark, Route::Dataset("ds_8f2c".into()));
        let tile_id = h.read(|t| t.filtered_image("ds_8f2c", 2).unwrap().id.clone());
        h.focus(&format!("tile-{tile_id}"));
        h.press("alt-left");
        h.check_eq(|t| t.route.clone(), Route::Overview);

        h.focus("live-mini");
        h.drive_frame(|t, w, cx| {
            t.open_sample("ds_8f2c".into(), "img_00001".into(), "run_7b1a".into(), w, cx);
            complete_running(t);
            cx.notify();
        });
        h.close_inspector();
        assert!(h.drive(|t, w, _| t.root_focus.is_focused(w)));

        h.drive_frame(|t, w, cx| {
            t.server_mode = crate::app::ServerMode::Local;
            t.navigate(Route::Datasets, w, cx);
        });
        h.hover(1050., 73.);
        h.drive_frame(|t, w, cx| {
            t.store.images.insert("ds_empty_auto".into(), crate::store::Load::Ready(Vec::new()));
            t.open_inspector("ds_empty_auto".into(), 0, w, cx);
        });
        assert!(h.drive(|t, w, _| t.inspector.is_none() && !t.any_overlay() && t.root_focus.is_focused(w)));
        h.tap(1050., 73.);
        h.check(|t| t.synth.is_some());
    }
}
