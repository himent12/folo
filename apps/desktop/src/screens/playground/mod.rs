//! Playground: open or drop an image or folder batch, run a model, compare A/B models
//! side-by-side, inspect boxes, tune thresholds, and export annotated PNGs, JSON, or Batch CSV/JSON.

mod batch;
mod batch_export;
mod batch_ui;
mod compare;
mod compare_ui;
mod export;
mod inference;
mod page;
mod profile;
mod side;
mod stage;
mod thresholds;

pub(crate) use inference::{CANDIDATES, EnhancedFilter, PlayInference};

use std::borrow::Cow;

use crate::screens::kit::prelude::*;
use folo_ui::relative;

use crate::api::{Model, ScoredBox};
use crate::app::FoloApp;
use crate::controls::Btn;
use crate::screens::kit;
use crate::screens::th;
use crate::theme::{Theme, radius, ty};
use crate::ui::*;

pub(super) use kit::{
    ell_sm, hover_bg, hstack as row, hwrap as wrap_row, slugify, sm_tnum as tnum_sm, text_box, vstack as col,
    xs_tnum as tnum_xs,
};

pub(crate) use batch::BatchView;
#[cfg(test)]
pub(crate) use batch::batch_action_labels;
pub use batch::{
    BatchItemResult, BatchItemStatus, BatchQaFilter, MAX_BATCH_FILES, PlayBatchItem, PlayBatchSource,
    PlayBatchState, bytes_fingerprint, disambiguate_file_labels, is_supported_image_ext, scan_image_folder,
};
pub use compare::{
    CompareClassFilter, ComparePaneCaption, CompareSideExport, PlayCompareState, PlayPredMeta,
    compare_detections_json, compare_pane_caption_parts, pick_default_model_b, summarize_comparison,
};
pub use export::{
    ExportPalette, export_filename, render_annotated_compare_png, render_annotated_single_png,
    render_image_to_rgba, write_export_bytes,
};
#[cfg(test)]
pub(crate) use page::filter_detections;
pub(crate) use page::{detections_json, pick_val_samples};
pub use profile::{PlayIou, PlayProfileState, format_effective_summary};
pub(crate) use thresholds::calibrated_classes;
pub use thresholds::{
    MAX_THRESHOLDS_JSON_BYTES, PlayThresholdsState, calibration_to_overrides, effective_conf,
    export_calibration_json, export_thresholds_json, filter_detections_with_per_class, fmt_threshold,
    map_per_class_to_classes, parse_thresholds_json, round_conf, thresholds_match,
};

pub(super) fn between(gap: f32) -> Div {
    row(gap).justify_between()
}
pub(super) fn surface(bg: Hsla, border: Hsla, r: f32) -> Div {
    div().surface_box(bg, border, r)
}
pub(super) fn section_bar(t: &Theme, py: f32) -> Div {
    div().pad_xy(12., py).rule_b(t)
}
pub(super) fn toolbar_bar(t: &Theme, gap: f32) -> Div {
    row(gap).h(px(40.)).flex_none().px(px(12.)).bg(t.bg_panel).rule_b(t)
}
pub(super) fn rule_v(t: &Theme) -> Div {
    div().flex_none().w(px(1.)).h(px(16.)).bg(t.line_subtle)
}
pub(super) fn label_med(t: &Theme, s: impl Into<SharedString>) -> Div {
    sm(t.text_secondary, s.into()).med()
}
pub(super) use kit::{muted_wrap, right_tnum};

/// Common threshold/filter metadata flattened into Playground single-image, batch, and compare JSON exports.
#[derive(serde::Serialize)]
pub(super) struct PlayExportFilter<'a> {
    pub(super) conf: f32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) per_class_conf: Option<&'a std::collections::BTreeMap<u32, f32>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) iou: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) class_filter: Option<u32>,
}

impl<'a> PlayExportFilter<'a> {
    pub(super) fn new(
        conf: f32,
        per_class_conf: Option<&'a std::collections::BTreeMap<u32, f32>>,
        iou: Option<f32>,
        class_filter: Option<u32>,
    ) -> Self {
        Self { conf, per_class_conf: per_class_conf.filter(|m| !m.is_empty()), iou, class_filter }
    }
}
pub(super) fn card_box(bg: Hsla, border: Hsla, pad: f32, gap: f32) -> Div {
    surface(bg, border, radius::MD).col().gap(px(gap)).pad(pad)
}
pub(super) fn center_box() -> Div {
    div().center()
}
pub(super) fn bar_4px(track: Hsla, frac: f32, fill: Hsla) -> Div {
    div()
        .flex_1()
        .h(px(4.))
        .rounded_full()
        .bg(track)
        .child(div().h_full().w(relative(frac)).rounded_full().bg(fill))
}
pub(super) fn rail_width(window: &Window) -> f32 {
    if window.viewport_size().width < px(1100.) { 280. } else { 320. }
}
pub(super) fn safe_score(s: f32) -> f32 {
    if s.is_finite() { s.clamp(0.0, 1.0) } else { 0.0 }
}
pub(super) fn box_class_name(b: &ScoredBox) -> Cow<'_, str> {
    if b.name.trim().is_empty() { Cow::Owned(format!("class {}", b.class)) } else { Cow::Borrowed(&b.name) }
}
pub(super) fn stage_frame(t: &Theme) -> Stateful<Div> {
    surface(folo_ui::transparent_black(), t.line_default, radius::LG)
        .id("stage")
        .grow()
        .col()
        .overflow_hidden()
}
pub(super) fn err_panel(
    t: &Theme,
    pad: f32,
    gap: f32,
    msg: String,
    hint: Option<String>,
    actions: AnyElement,
) -> AnyElement {
    col(gap)
        .pad(pad)
        .items_start()
        .child(sm_wrap(t.danger_text, msg))
        .child_some(hint, |h| muted_wrap(t, h))
        .child(actions)
        .into_any_element()
}

impl kit::ScreenUi<'_, '_, '_, '_> {
    fn link(
        &mut self,
        t: &Theme,
        k: &'static str,
        lbl: impl Into<SharedString>,
        mr: f32,
        f: impl kit::AppFn,
    ) -> AnyElement {
        let el =
            hover_bg(t, div().id(k).px(px(4.)).when(mr != 0., |d| d.mr(px(mr))).child(inline_link(t, lbl)));
        self.bind(el, k, radius::SM, f).into_any_element()
    }

    /// An export action shows its hint only when the data is available.
    fn export_button(
        &mut self,
        key: &str,
        label: &'static str,
        icon: &'static str,
        hint: impl kit::Str,
        disabled: kit::Opt,
        export: fn(&mut FoloApp, &mut Context<FoloApp>),
    ) -> kit::S {
        self.opt_tip(key, label, Btn::Secondary, icon, disabled, (hint, None), move |app, _, cx| {
            export(app, cx)
        })
    }
}

impl FoloApp {
    pub(super) fn play_compare_on(&self) -> bool {
        self.play_compare.enabled && self.store.models.ready().is_none_or(|m| !m.is_empty())
    }
    pub(super) fn play_stage_width(&self, window: &Window) -> f32 {
        (self.content_width(window) - rail_width(window) - 18.).max(0.)
    }
    /// Borrow the settings used to validate, filter and export Model A batch results.
    pub(crate) fn batch_view(&self) -> BatchView<'_> {
        BatchView {
            batch: &self.play_batch,
            model_id: self.play_model.as_deref(),
            iou: self.play_iou_setting(),
            target: self.play_target,
            conf: self.play_conf,
            per_class: &self.play_thresholds.per_class,
            class: self.play_class,
            e2e: self.play_shown_model().is_some_and(|m| self.model_e2e(m)),
        }
    }
    pub(super) fn play_filter_a<'a>(&self, boxes: &'a [ScoredBox], class: Option<u32>) -> Vec<&'a ScoredBox> {
        filter_detections_with_per_class(boxes, self.play_conf, &self.play_thresholds.per_class, class)
    }
    pub(super) fn hover_slot(&mut self, is_b: bool) -> (&mut Option<usize>, &mut bool) {
        if is_b {
            (&mut self.play_compare.hover_b, &mut self.play_compare.hover_b_from_stage)
        } else {
            (&mut self.play_hover, &mut self.play_hover_from_stage)
        }
    }

    /// Keeps keyboard focus continuous when a control switches between enabled and `-disabled`.
    pub(super) fn sync_disabled_focus(
        &self,
        key: &'static str,
        enabled: bool,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        kit::sync_disabled_focus(self, key, !enabled, window, cx);
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn play_model_select(
        &self,
        key: &'static str,
        models: &[Model],
        selected: Option<&Model>,
        empty_label: SharedString,
        window: &Window,
        cx: &mut Context<Self>,
        on_pick: impl Fn(&mut FoloApp, String, &mut Context<FoloApp>) + 'static,
    ) -> AnyElement {
        let sel = selected.and_then(|m| models.iter().position(|x| x.id == m.id)).unwrap_or(0);
        let ids: Vec<String> = models.iter().map(|m| m.id.clone()).collect();
        let items = models
            .iter()
            .map(|m| {
                let head = if self.model_e2e(m) { " · end-to-end" } else { " · NMS" };
                let map = m.metrics.as_ref().map_or(String::new(), |x| format!(" · {:.3}", x.map50_95));
                (
                    m.name.clone().into(),
                    Some(format!("{}{head}{map}", self.store.model_arch(m).as_str()).into()),
                )
            })
            .collect();
        self.kit(window, cx)
            .select(
                key,
                selected.map_or(empty_label, |m| m.name.clone().into()),
                items,
                sel,
                move |this, i, cx| {
                    if let Some(id) = ids.get(i) {
                        on_pick(this, id.clone(), cx);
                    }
                },
            )
            .into_any_element()
    }

    pub(super) fn play_model_meta(&self, t: &Theme, m: &Model) -> AnyElement {
        let st = model_storage(m).map_or(String::new(), |s| format!(" · {s}"));
        sm(t.text_tertiary, format!("{} · {} px{st}", self.store.model_arch(m).as_str(), m.imgsz))
            .into_any_element()
    }

    /// Shared `Boxes` / `Labels` overlay toggle bar for Single and Compare rails.
    pub(super) fn play_overlay_chips(
        &self,
        t: &Theme,
        wrap: bool,
        w: &Window,
        cx: &mut Context<Self>,
    ) -> Div {
        let mut u = self.kit(w, cx);
        let boxes = u.toggle_chip("play-boxes", "Boxes", self.play_boxes, |a, _, cx| {
            a.play_boxes = !a.play_boxes;
            if !a.play_boxes {
                a.clear_play_hover();
                a.play_compare.clear_hover();
            }
            cx.notify();
        });
        let labels =
            u.toggle_chip("play-labels", "Labels", self.play_boxes && self.play_labels, |a, _, cx| {
                if !a.play_boxes {
                    (a.play_boxes, a.play_labels) = (true, true);
                } else {
                    a.play_labels = !a.play_labels;
                }
                cx.notify();
            });
        section_bar(t, 6.).flex().when(wrap, |d| d.flex_wrap()).items_center().gap(px(6.)).pair(boxes, labels)
    }

    /// Shared detection column header + interactive rows for Single (`is_b = false`) and Compare A/B.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn play_det_rows(
        &self,
        t: &Theme,
        is_b: bool,
        vis: &[&ScoredBox],
        active: Option<usize>,
        size_w: f32,
        use_disclose: bool,
        window: &Window,
        cx: &mut Context<Self>,
    ) -> (Option<Div>, Vec<AnyElement>) {
        let header = (!vis.is_empty()).then(|| {
            row(8.)
                .h(px(20.))
                .px(px(8.))
                .child(th(t, "Class").w_fix(84.))
                .child(th(t, "Size (px)").w_fix(size_w))
                .child(th(t, "Confidence").flex_1().text_right())
        });
        let (prefix, n_vis) = (if is_b { "det-b" } else { "det" }, vis.len());
        let rows = vis
            .iter()
            .enumerate()
            .map(|(i, b)| {
                let (hot, key, score) = (active == Some(i), format!("{prefix}-{i}"), safe_score(b.score));
                let base = div().id(SharedString::from(key.clone()));
                let el = if use_disclose {
                    self.disclose(
                        base,
                        &key,
                        b.name.clone(),
                        may_overflow(&b.name, ty::SM.size, 68.),
                        28.,
                        false,
                        window,
                        cx,
                    )
                } else {
                    base
                };
                let dims = format!("{:.0}×{:.0}", (b.x2 - b.x1).max(0.0), (b.y2 - b.y1).max(0.0));
                let el = el
                    .flex_none()
                    .h(px(28.))
                    .px(px(8.))
                    .row()
                    .gap(px(8.))
                    .rounded(px(radius::SM))
                    .when(hot, |d| d.bg(t.bg_active).child(select_bar(t)))
                    .hover(|s| s.bg(t.bg_hover))
                    .active(|s| s.bg(t.bg_active))
                    .on_key_down(cx.listener(move |this, ev: &folo_ui::KeyDownEvent, w, cx| {
                        let m = &ev.keystroke.modifiers;
                        if m.control || m.alt || m.platform {
                            return;
                        }
                        let next = match ev.keystroke.key.as_str() {
                            "down" => (i + 1 < n_vis).then_some(i + 1),
                            "up" => i.checked_sub(1),
                            "home" => (i > 0).then_some(0),
                            "end" => (i + 1 < n_vis).then_some(n_vis - 1),
                            _ => return,
                        };
                        if let Some(next) = next {
                            this.focus_key_and_reveal(&format!("{prefix}-{next}"), w, cx);
                        }
                        cx.stop_propagation();
                    }))
                    .on_hover(cx.listener(move |this, h: &bool, _, cx| {
                        let (hover, from_stage) = this.hover_slot(is_b);
                        if *h {
                            *from_stage = false;
                            if *hover != Some(i) {
                                *hover = Some(i);
                                cx.notify();
                            }
                        } else if !*from_stage && *hover == Some(i) {
                            (*hover, *from_stage) = (None, false);
                            cx.notify();
                        }
                    }))
                    .child(class_swatch(t, b.class, 8.))
                    .child(sm(t.text_primary, b.name.clone()).w(px(68.)).ellipsis())
                    .child(tnum_sm(if hot { t.text_secondary } else { t.text_tertiary }, dims).w_fix(size_w))
                    .child(bar_4px(t.bg_inset, score, t.class_on(b.class, crate::theme::Surface::Panel)))
                    .child(tnum_sm(t.text_primary, format!("{score:.2}")).w(px(36.)).text_right());
                self.kit(window, cx)
                    .bind_sm(el, &key, move |a, _, cx| {
                        let (hover, from_stage) = a.hover_slot(is_b);
                        *from_stage = false;
                        *hover = (*hover != Some(i)).then_some(i);
                        cx.notify();
                    })
                    .into_any_element()
            })
            .collect();
        (header, rows)
    }
}

#[cfg(test)]
pub(super) mod test_util {
    use super::{BatchItemResult, BatchItemStatus, PlayBatchItem, PlayBatchSource};
    use crate::api::{PredictResponse, ScoredBox, Timing};
    use crate::app::Route;
    use crate::app::test_helpers::{AppHarness, mk_batch_res, mk_pred, mk_scored};

    pub(super) fn sbox(class: u32, name: &str, score: f32) -> ScoredBox {
        mk_scored(class, name, score, 10., 10., 50., 50.)
    }
    pub(super) fn sbox_rect(class: u32, name: &str, score: f32, [x1, y1, x2, y2]: [f32; 4]) -> ScoredBox {
        mk_scored(class, name, score, x1, y1, x2, y2)
    }
    pub(super) fn fake_pred(model_id: &str, total_ms: f64, boxes: Vec<ScoredBox>) -> PredictResponse {
        let mut p = mk_pred(model_id, 640, 480, boxes);
        p.timing = Timing {
            preprocess_ms: 1.0,
            inference_ms: (total_ms - 1.5).max(0.1),
            postprocess_ms: 0.5,
            total_ms,
        };
        p
    }
    pub(super) fn batch_result(
        model_id: &str,
        iou: f32,
        floor: f32,
        boxes: Vec<ScoredBox>,
    ) -> BatchItemResult {
        mk_batch_res(model_id, 640, 480, iou, floor, Default::default(), boxes)
    }
    pub(super) fn batch_done(name: &str, boxes: Vec<ScoredBox>) -> PlayBatchItem {
        PlayBatchItem {
            name: name.to_string().into(),
            source: PlayBatchSource::Dataset { dataset_id: "ds".into(), image_id: name.into() },
            status: BatchItemStatus::Done(Box::new(batch_result("m_1", 0.7, 0.05, boxes))),
        }
    }
    pub(super) fn open_compare_sample(first_image: bool) -> AppHarness {
        let mut h = AppHarness::open();
        h.app.update(crate::app::bind_keys);
        h.drive(|this, w, cx| {
            this.navigate(Route::Playground, w, cx);
            this.set_play_compare(true, cx);
        });
        h.settle_frames(4);
        h.act(|this, cx| {
            let ds = this.play_sample_dataset().expect("sample dataset");
            let img = if first_image {
                this.store
                    .images
                    .get(&ds)
                    .and_then(|l| l.ready())
                    .and_then(|v| v.first())
                    .map(|m| m.id.clone())
                    .unwrap_or_else(|| "img_00801".into())
            } else {
                "img_00801".into()
            };
            this.play_dataset_image(&ds, &img, cx);
        });
        h.settle_frames(4);
        h
    }
    /// Temporarily swaps `app.store.api` to an unreachable `HttpBackend` with `health.mock = false`
    /// so capability checks can be tested without starting a real server, then restores `api`.
    pub(super) fn with_http_api(
        app: &mut crate::app::FoloApp,
        cx: &mut folo_ui::Context<crate::app::FoloApp>,
        f: impl FnOnce(
            &mut crate::app::FoloApp,
            crate::api::Health,
            crate::api::SystemInfo,
            &mut folo_ui::Context<crate::app::FoloApp>,
        ),
    ) {
        let original = app.store.api.clone();
        let mut health = app.store.health.ready().unwrap().clone();
        let system = app.store.system.ready().unwrap().clone();
        app.store.api = std::sync::Arc::new(crate::api::http::HttpBackend::new("http://127.0.0.1:1"));
        app.store.features.clear();
        health.mock = false;
        f(app, health, system, cx);
        app.store.api = original;
    }
}
