//! Playground: open or drop an image or folder batch, run a model, compare A/B models
//! side-by-side, inspect boxes, tune thresholds, and export annotated PNGs, JSON, or Batch CSV/JSON.

mod batch;
mod batch_export;
mod batch_ui;
mod compare;
mod compare_ui;
mod export;
mod page;
mod side;
mod stage;
mod thresholds;

use std::borrow::Cow;
use std::rc::Rc;

use folo_ui::prelude::FluentBuilder;
use folo_ui::{
    AnyElement, Context, Div, FontWeight, Hsla, InteractiveElement, IntoElement, ParentElement, SharedString,
    Stateful, StatefulInteractiveElement, Styled, Window, div, px, relative,
};

use crate::api::{Model, ScoredBox};
use crate::app::{FoloApp, act};
use crate::controls::{Btn, tip};
use crate::screens::th;
use crate::theme::{Theme, radius, ty};
use crate::ui::*;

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
pub(crate) use thresholds::calibrated_classes;
pub use thresholds::{
    MAX_THRESHOLDS_JSON_BYTES, PlayThresholdsState, calibration_to_overrides, effective_conf,
    export_calibration_json, export_thresholds_json, filter_detections_with_per_class, fmt_threshold,
    map_per_class_to_classes, parse_thresholds_json, round_conf, thresholds_match,
};

pub(super) trait PlayDivExt: Styled {
    fn col(self) -> Self {
        self.flex().flex_col()
    }
    fn pad(self, p: f32) -> Self {
        self.p(px(p))
    }
    fn pad_xy(self, x: f32, y: f32) -> Self {
        self.px(px(x)).py(px(y))
    }
    fn rule_b(self, t: &Theme) -> Self {
        self.border_b_1().border_color(t.line_subtle)
    }
    fn rule_t(self, t: &Theme) -> Self {
        self.border_t_1().border_color(t.line_subtle)
    }
    fn grow_min0(self) -> Self {
        self.flex_1().min_w_0()
    }
    fn w_fix(self, w: f32) -> Self {
        self.w(px(w)).flex_none()
    }
    fn med(self) -> Self {
        self.font_weight(FontWeight::MEDIUM)
    }
    fn mono(self) -> Self {
        self.font_family(crate::theme::MONO)
    }
}
impl<T: Styled> PlayDivExt for T {}

pub(super) fn col(gap: f32) -> Div {
    div().col().gap(px(gap))
}
pub(super) fn row(gap: f32) -> Div {
    div().flex().items_center().gap(px(gap))
}
pub(super) fn between(gap: f32) -> Div {
    row(gap).justify_between()
}
pub(super) fn wrap_row(gap: f32) -> Div {
    row(gap).flex_wrap()
}
pub(super) fn surface(bg: Hsla, border: Hsla, r: f32) -> Div {
    div().rounded(px(r)).bg(bg).border_1().border_color(border)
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
    text(ty::SM, t.text_secondary).med().child(s.into())
}
pub(super) fn muted_wrap(t: &Theme, s: impl Into<SharedString>) -> Div {
    text(ty::SM, t.text_tertiary).whitespace_normal().child(s.into())
}
pub(super) fn tnum_sm(ink: Hsla, s: impl Into<SharedString>) -> Div {
    text(ty::SM, ink).tnum().child(s.into())
}
pub(super) fn tnum_xs(ink: Hsla, s: impl Into<SharedString>) -> Div {
    text(ty::XS, ink).tnum().child(s.into())
}
pub(super) fn ell_sm(ink: Hsla, s: impl Into<SharedString>) -> Div {
    text(ty::SM, ink).min_w_0().ellipsis().child(s.into())
}
pub(super) fn right_tnum(ink: Hsla, w: f32, s: impl Into<SharedString>) -> Div {
    tnum_sm(ink, s).w(px(w)).text_right()
}
pub(super) fn card_box(bg: Hsla, border: Hsla, pad: f32, gap: f32) -> Div {
    surface(bg, border, radius::MD).col().gap(px(gap)).pad(pad)
}
pub(super) fn center_box() -> Div {
    div().flex().items_center().justify_center()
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
        .grow_min0()
        .col()
        .overflow_hidden()
}
pub(super) fn hover_bg<E: StatefulInteractiveElement + Styled>(t: &Theme, el: E) -> E {
    el.rounded(px(radius::SM)).cursor_pointer().hover(|s| s.bg(t.bg_hover)).active(|s| s.bg(t.bg_active))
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
        .child(text(ty::SM, t.danger_text).whitespace_normal().child(msg))
        .when_some(hint, |d, h| d.child(muted_wrap(t, h)))
        .child(actions)
        .into_any_element()
}

/// Normalizes text to an ASCII lowercase hyphenated slug capped at `max_len` chars.
pub(super) fn slugify(raw: &str, max_len: usize, fallback: &str) -> String {
    let (mut out, mut prev_dash) = (String::with_capacity(raw.len()), false);
    for ch in raw.chars().map(|c| c.to_ascii_lowercase()) {
        if ch.is_ascii_alphanumeric() {
            out.push(ch);
            prev_dash = false;
        } else if !prev_dash && !out.is_empty() {
            out.push('-');
            prev_dash = true;
        }
    }
    let mut s: String = out.chars().take(max_len).collect();
    while s.ends_with('-') {
        s.pop();
    }
    if s.is_empty() { fallback.into() } else { s }
}

pub(super) enum BtnState {
    Plain,
    Tip(SharedString, Option<&'static str>),
    Off(&'static str),
}

pub(super) fn opt_tip(ok: bool, msg: impl Into<SharedString>, why: &'static str) -> BtnState {
    if ok { BtnState::Tip(msg.into(), None) } else { BtnState::Off(why) }
}

/// Short-lived control builder binding `(app, window, cx)` so repeated buttons/chips stay concise.
pub(super) struct PlayCtx<'a, 'w, 'c, 'cx> {
    pub app: &'a FoloApp,
    pub w: &'w Window,
    pub cx: &'c mut Context<'cx, FoloApp>,
}

impl PlayCtx<'_, '_, '_, '_> {
    pub fn btn(
        &mut self,
        k: &str,
        lbl: impl Into<SharedString>,
        kind: Btn,
        ic: &'static str,
        st: BtnState,
        f: impl Fn(&mut FoloApp, &mut Window, &mut Context<FoloApp>) + 'static,
    ) -> AnyElement {
        let ic = (!ic.is_empty()).then_some(ic);
        match st {
            BtnState::Off(why) => {
                self.app.button_disabled(k, lbl, kind, ic, why, self.w, self.cx).into_any_element()
            }
            BtnState::Tip(m, kbd) => self
                .app
                .button(k, lbl, kind, ic, self.w, self.cx, act(f))
                .tooltip(tip(m, kbd))
                .into_any_element(),
            BtnState::Plain => self.app.button(k, lbl, kind, ic, self.w, self.cx, act(f)).into_any_element(),
        }
    }
    pub fn sec(
        &mut self,
        k: &str,
        lbl: impl Into<SharedString>,
        ic: &'static str,
        f: impl Fn(&mut FoloApp, &mut Window, &mut Context<FoloApp>) + 'static,
    ) -> AnyElement {
        self.btn(k, lbl, Btn::Secondary, ic, BtnState::Plain, f)
    }
    pub fn sec_st(
        &mut self,
        k: &str,
        lbl: impl Into<SharedString>,
        ic: &'static str,
        st: BtnState,
        f: impl Fn(&mut FoloApp, &mut Window, &mut Context<FoloApp>) + 'static,
    ) -> AnyElement {
        self.btn(k, lbl, Btn::Secondary, ic, st, f)
    }
    pub fn sec_tip(
        &mut self,
        k: &str,
        lbl: impl Into<SharedString>,
        ic: &'static str,
        msg: impl Into<SharedString>,
        f: impl Fn(&mut FoloApp, &mut Window, &mut Context<FoloApp>) + 'static,
    ) -> AnyElement {
        self.sec_st(k, lbl, ic, BtnState::Tip(msg.into(), None), f)
    }
    pub fn retry(
        &mut self,
        k: &str,
        f: impl Fn(&mut FoloApp, &mut Window, &mut Context<FoloApp>) + 'static,
    ) -> AnyElement {
        self.sec(k, "Retry", "icons/refresh-cw.svg", f)
    }
    pub fn ico(
        &mut self,
        k: &str,
        ic: &'static str,
        msg: &'static str,
        f: impl Fn(&mut FoloApp, &mut Window, &mut Context<FoloApp>) + 'static,
    ) -> Stateful<Div> {
        self.app.icon_button(k, ic, msg, self.w, self.cx, act(f))
    }
    pub fn chip(
        &mut self,
        k: &str,
        lbl: impl Into<SharedString>,
        on: bool,
        cls: Option<u32>,
        cnt: Option<u64>,
        f: impl Fn(&mut FoloApp, &mut Window, &mut Context<FoloApp>) + 'static,
    ) -> AnyElement {
        self.app.chip(k, lbl, on, cls, cnt, self.w, self.cx, act(f)).into_any_element()
    }
    pub fn bind(
        &mut self,
        el: Stateful<Div>,
        k: &str,
        r: f32,
        f: impl Fn(&mut FoloApp, &mut Window, &mut Context<FoloApp>) + 'static,
    ) -> Stateful<Div> {
        self.app.bind(el, k, r, self.w, self.cx, act(f))
    }
    pub fn link(
        &mut self,
        t: &Theme,
        k: &'static str,
        lbl: impl Into<SharedString>,
        mr: f32,
        f: impl Fn(&mut FoloApp, &mut Window, &mut Context<FoloApp>) + 'static,
    ) -> AnyElement {
        let el =
            hover_bg(t, div().id(k).px(px(4.)).when(mr != 0., |d| d.mr(px(mr))).child(inline_link(t, lbl)));
        self.bind(el, k, radius::SM, f).into_any_element()
    }
    pub fn sec_bar<const N: usize>(
        &mut self,
        gap: f32,
        specs: [(&str, &str, &'static str, BtnState, crate::app::Action); N],
    ) -> Div {
        wrap_row(gap).children(specs.into_iter().map(|(k, lbl, ic, st, a)| {
            let ic = (!ic.is_empty()).then_some(ic);
            match st {
                BtnState::Off(why) => self
                    .app
                    .button_disabled(k, lbl.to_string(), Btn::Secondary, ic, why, self.w, self.cx)
                    .into_any_element(),
                BtnState::Tip(m, kbd) => self
                    .app
                    .button(k, lbl.to_string(), Btn::Secondary, ic, self.w, self.cx, a)
                    .tooltip(tip(m, kbd))
                    .into_any_element(),
                BtnState::Plain => self
                    .app
                    .button(k, lbl.to_string(), Btn::Secondary, ic, self.w, self.cx, a)
                    .into_any_element(),
            }
        }))
    }
}

impl FoloApp {
    pub(super) fn play_ctx<'a, 'w, 'c, 'cx>(
        &'a self,
        w: &'w Window,
        cx: &'c mut Context<'cx, Self>,
    ) -> PlayCtx<'a, 'w, 'c, 'cx> {
        PlayCtx { app: self, w, cx }
    }
    pub(super) fn play_compare_on(&self) -> bool {
        self.play_compare.enabled && self.store.models.ready().is_none_or(|m| !m.is_empty())
    }
    pub(super) fn play_stage_width(&self, window: &Window) -> f32 {
        (self.content_width(window) - rail_width(window) - 18.).max(0.)
    }
    pub(super) fn play_e2e(&self) -> bool {
        self.play_shown_model().is_some_and(|m| self.model_e2e(m))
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
        let dis = format!("{key}-disabled");
        if !enabled && self.fh(key, cx).is_focused(window) {
            window.focus(&self.fh(dis, cx));
        } else if enabled && self.fh(&dis, cx).is_focused(window) {
            window.focus(&self.fh(key, cx));
        }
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
        self.select(
            key,
            selected.map_or(empty_label, |m| m.name.clone().into()),
            items,
            sel,
            window,
            cx,
            Rc::new(move |this, i, _, cx| {
                if let Some(id) = ids.get(i) {
                    on_pick(this, id.clone(), cx);
                }
            }),
        )
        .into_any_element()
    }

    pub(super) fn play_model_meta(&self, t: &Theme, m: &Model) -> AnyElement {
        let st = model_storage(m).map_or(String::new(), |s| format!(" · {s}"));
        text(ty::SM, t.text_tertiary)
            .child(format!("{} · {} px{st}", self.store.model_arch(m).as_str(), m.imgsz))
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
        let mut u = self.play_ctx(w, cx);
        let boxes = u.chip("play-boxes", "Boxes", self.play_boxes, None, None, |a, _, cx| {
            a.play_boxes = !a.play_boxes;
            if !a.play_boxes {
                a.clear_play_hover();
                a.play_compare.clear_hover();
            }
            cx.notify();
        });
        let labels =
            u.chip("play-labels", "Labels", self.play_boxes && self.play_labels, None, None, |a, _, cx| {
                if !a.play_boxes {
                    (a.play_boxes, a.play_labels) = (true, true);
                } else {
                    a.play_labels = !a.play_labels;
                }
                cx.notify();
            });
        section_bar(t, 6.)
            .flex()
            .when(wrap, |d| d.flex_wrap())
            .items_center()
            .gap(px(6.))
            .child(boxes)
            .child(labels)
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
                    .flex()
                    .items_center()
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
                    .child(text(ty::SM, t.text_primary).w(px(68.)).ellipsis().child(b.name.clone()))
                    .child(tnum_sm(if hot { t.text_secondary } else { t.text_tertiary }, dims).w_fix(size_w))
                    .child(bar_4px(t.bg_inset, score, t.class_on(b.class, crate::theme::Surface::Panel)))
                    .child(tnum_sm(t.text_primary, format!("{score:.2}")).w(px(36.)).text_right());
                self.play_ctx(window, cx)
                    .bind(el, &key, radius::SM, move |a, _, cx| {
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
    use std::collections::BTreeMap;

    use super::{BatchItemResult, BatchItemStatus, PlayBatchItem, PlayBatchSource};
    use crate::api::{ImageSize, PredictResponse, ScoredBox, Timing};
    use crate::app::tests::{drive, open};
    use crate::app::{FoloApp, Route};

    pub(super) fn sbox(class: u32, name: &str, score: f32) -> ScoredBox {
        sbox_rect(class, name, score, [10., 10., 50., 50.])
    }
    pub(super) fn sbox_rect(class: u32, name: &str, score: f32, [x1, y1, x2, y2]: [f32; 4]) -> ScoredBox {
        ScoredBox { class, name: name.into(), score, x1, y1, x2, y2 }
    }
    pub(super) fn fake_pred(model_id: &str, total_ms: f64, boxes: Vec<ScoredBox>) -> PredictResponse {
        PredictResponse {
            model_id: model_id.into(),
            image: ImageSize { width: 640, height: 480 },
            boxes,
            timing: Timing {
                preprocess_ms: 1.0,
                inference_ms: (total_ms - 1.5).max(0.1),
                postprocess_ms: 0.5,
                total_ms,
            },
            device: "cpu".into(),
            cold: false,
        }
    }
    pub(super) fn batch_result(
        model_id: &str,
        iou: f32,
        floor: f32,
        boxes: Vec<ScoredBox>,
    ) -> BatchItemResult {
        BatchItemResult {
            pred: fake_pred(model_id, 5.5, boxes),
            width: 640,
            height: 480,
            model_id: model_id.into(),
            iou_bits: iou.to_bits(),
            target: None,
            floor,
            per_class_conf: BTreeMap::new(),
            content_hash: None,
        }
    }
    pub(super) fn batch_done(name: &str, boxes: Vec<ScoredBox>) -> PlayBatchItem {
        PlayBatchItem {
            name: name.to_string().into(),
            source: PlayBatchSource::Dataset { dataset_id: "ds".into(), image_id: name.into() },
            status: BatchItemStatus::Done(batch_result("m_1", 0.7, 0.05, boxes)),
        }
    }
    pub(super) fn open_compare_sample(
        first_image: bool,
    ) -> (folo_ui::HeadlessApp, folo_ui::WindowHandle<FoloApp>) {
        let (mut app, window) = open();
        app.update(crate::app::bind_keys);
        let tick = |app: &mut folo_ui::HeadlessApp| {
            for _ in 0..4 {
                app.frame(window.into());
                app.run_until_idle();
            }
        };
        drive(&mut app, window, |this, w, cx| {
            this.navigate(Route::Playground, w, cx);
            this.set_play_compare(true, cx);
        });
        tick(&mut app);
        drive(&mut app, window, |this, _, cx| {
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
        tick(&mut app);
        (app, window)
    }
}
