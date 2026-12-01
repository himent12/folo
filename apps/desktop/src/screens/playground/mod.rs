//! Playground: open or drop an image or folder batch, run a model, compare A/B models
//! side-by-side, inspect boxes, tune thresholds, and export annotated PNGs, JSON, or Batch CSV/JSON.

mod batch;
mod batch_export;
mod batch_qa;
mod compare;
mod device;
mod export;
mod export_text;
mod page;
mod samples;
mod side;
mod side_compare;
mod stage;
mod stage_compare;
mod thresholds;
mod thresholds_ui;

use std::borrow::Cow;
use std::cell::Cell;
use std::rc::Rc;
use std::sync::Arc;

use folo_ui::prelude::FluentBuilder;
use folo_ui::{
    AnyElement, Bounds, Context, Div, FontWeight, Hsla, InteractiveElement, IntoElement, MouseMoveEvent,
    ParentElement, Pixels, RenderImage, SharedString, Stateful, StatefulInteractiveElement, Styled, Window,
    canvas, div, px, relative,
};

use crate::api::{Model, ScoredBox};
use crate::app::{Action, FoloApp, act};
use crate::controls::{Btn, tip};
use crate::screens::th;
use crate::theme::{Theme, radius, ty};
use crate::ui::*;
use crate::viz::{DrawBox, Fit, hit_box, paint_image_with_boxes, to_image};

#[cfg(test)]
pub(crate) use batch::batch_action_labels;
pub use batch::{
    BatchItemResult, BatchItemStatus, MAX_BATCH_FILES, PlayBatchItem, PlayBatchSource, PlayBatchState,
    bytes_fingerprint, disambiguate_file_labels, is_supported_image_ext, scan_image_folder,
};
pub use batch_qa::BatchQaFilter;
pub use compare::{
    CompareClassFilter, ComparePaneCaption, CompareSideExport, PlayCompareState, PlayPredMeta,
    compare_detections_json, compare_pane_caption_parts, pick_default_model_b, summarize_comparison,
};
pub use export::{
    ExportPalette, export_filename, render_annotated_compare_png, render_annotated_single_png,
    render_image_to_rgba, write_export_bytes,
};
pub(crate) use page::detections_json;
#[cfg(test)]
pub(crate) use page::filter_detections;
pub(crate) use samples::pick_val_samples;
pub use thresholds::{
    MAX_THRESHOLDS_JSON_BYTES, PlayThresholdsState, calibration_to_overrides, effective_conf,
    export_calibration_json, export_thresholds_json, filter_detections_with_per_class, fmt_threshold,
    map_per_class_to_classes, parse_thresholds_json, round_conf, thresholds_match,
};

pub(super) fn col(gap: f32) -> Div {
    div().flex().flex_col().gap(px(gap))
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
    div().px(px(12.)).py(px(py)).border_b_1().border_color(t.line_subtle)
}
pub(super) fn rule_v(t: &Theme) -> Div {
    div().flex_none().w(px(1.)).h(px(16.)).bg(t.line_subtle)
}
pub(super) fn label_med(t: &Theme, s: impl Into<SharedString>) -> Div {
    text(ty::SM, t.text_secondary).font_weight(FontWeight::MEDIUM).child(s.into())
}
pub(super) fn muted_wrap(t: &Theme, s: impl Into<SharedString>) -> Div {
    text(ty::SM, t.text_tertiary).whitespace_normal().child(s.into())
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
        .flex_1()
        .min_w_0()
        .flex()
        .flex_col()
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
        .p(px(pad))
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

pub(super) struct CanvasPaneArgs {
    pub id: &'static str,
    pub is_b: bool,
    pub image: Arc<RenderImage>,
    pub dims: (f32, f32),
    pub boxes: Vec<DrawBox>,
    pub show_labels: bool,
    pub dim: bool,
    pub pad_px: f32,
    pub zoom: f32,
    pub pan: (f32, f32),
    pub bounds_cell: Rc<Cell<Option<Bounds<Pixels>>>>,
    pub hint: &'static str,
    pub overlay: Option<AnyElement>,
}

impl FoloApp {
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

    pub(super) fn play_res_is_fresh(&self, res: &BatchItemResult) -> bool {
        let e2e = self.play_e2e();
        self.play_model.as_deref().is_some_and(|m| {
            res.matches_current(
                m,
                self.play_iou,
                self.play_target,
                self.play_conf,
                &self.play_thresholds.per_class,
                e2e,
            )
        })
    }

    pub(super) fn play_batch_summary(&self) -> batch::BatchSummary {
        self.play_batch.summary(
            self.play_model.as_deref(),
            self.play_iou,
            self.play_target,
            self.play_conf,
            &self.play_thresholds.per_class,
            self.play_batch.effective_class(self.play_class),
            self.play_e2e(),
        )
    }

    pub(super) fn play_batch_qa_counts(&self) -> batch_qa::BatchQaCounts {
        let classes = self.play_shown_model().map(|m| m.classes.as_slice()).unwrap_or(&[]);
        self.play_batch.qa_counts(
            self.play_model.as_deref(),
            self.play_iou,
            self.play_target,
            self.play_conf,
            &self.play_thresholds.per_class,
            self.play_class,
            self.play_e2e(),
            classes,
        )
    }

    fn hover_slot(&mut self, is_b: bool) -> (&mut Option<usize>, &mut bool) {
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
    pub(super) fn play_btn(
        &self,
        key: &str,
        label: &str,
        kind: Btn,
        icon_path: &'static str,
        state: BtnState,
        window: &Window,
        cx: &mut Context<Self>,
        action: Action,
    ) -> AnyElement {
        let ic = (!icon_path.is_empty()).then_some(icon_path);
        match state {
            BtnState::Off(why) => {
                self.button_disabled(key, label.to_string(), kind, ic, why, window, cx).into_any_element()
            }
            BtnState::Tip(msg, kbd) => self
                .button(key, label.to_string(), kind, ic, window, cx, action)
                .tooltip(tip(msg, kbd))
                .into_any_element(),
            BtnState::Plain => {
                self.button(key, label.to_string(), kind, ic, window, cx, action).into_any_element()
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn sec_btn(
        &self,
        key: &str,
        label: &str,
        ic: &'static str,
        state: BtnState,
        w: &Window,
        cx: &mut Context<Self>,
        a: Action,
    ) -> AnyElement {
        self.play_btn(key, label, Btn::Secondary, ic, state, w, cx, a)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn play_inline_link(
        &self,
        t: &Theme,
        key: &'static str,
        label: impl Into<SharedString>,
        mr: f32,
        w: &Window,
        cx: &mut Context<Self>,
        a: Action,
    ) -> AnyElement {
        let el = hover_bg(
            t,
            div().id(key).px(px(4.)).when(mr != 0., |d| d.mr(px(mr))).child(inline_link(t, label)),
        );
        self.bind(el, key, radius::SM, w, cx, a).into_any_element()
    }

    /// Model dropdown shared by Model A (`side.rs`) and Model B (`side_compare.rs`).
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

    /// Compact model metadata subtitle (`arch · imgsz px · storage`).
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
        let boxes = self.chip(
            "play-boxes",
            "Boxes",
            self.play_boxes,
            None,
            None,
            w,
            cx,
            act(|this, _, cx| {
                this.play_boxes = !this.play_boxes;
                if !this.play_boxes {
                    this.clear_play_hover();
                    this.play_compare.clear_hover();
                }
                cx.notify();
            }),
        );
        let labels = self.chip(
            "play-labels",
            "Labels",
            self.play_boxes && self.play_labels,
            None,
            None,
            w,
            cx,
            act(|this, _, cx| {
                if !this.play_boxes {
                    (this.play_boxes, this.play_labels) = (true, true);
                } else {
                    this.play_labels = !this.play_labels;
                }
                cx.notify();
            }),
        );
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
                .child(th(t, "Class").w(px(84.)).flex_none())
                .child(th(t, "Size (px)").w(px(size_w)).flex_none())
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
                    .child(
                        text(ty::SM, if hot { t.text_secondary } else { t.text_tertiary })
                            .tnum()
                            .w(px(size_w))
                            .flex_none()
                            .child(dims),
                    )
                    .child(
                        div().flex_1().h(px(4.)).rounded_full().bg(t.bg_inset).child(
                            div()
                                .h_full()
                                .w(relative(score))
                                .rounded_full()
                                .bg(t.class_on(b.class, crate::theme::Surface::Panel)),
                        ),
                    )
                    .child(
                        text(ty::SM, t.text_primary)
                            .tnum()
                            .w(px(36.))
                            .text_right()
                            .child(format!("{score:.2}")),
                    );
                self.bind(
                    el,
                    &key,
                    radius::SM,
                    window,
                    cx,
                    act(move |this, _, cx| {
                        let (hover, from_stage) = this.hover_slot(is_b);
                        *from_stage = false;
                        *hover = (*hover != Some(i)).then_some(i);
                        cx.notify();
                    }),
                )
                .into_any_element()
            })
            .collect();
        (header, rows)
    }

    /// Shared zoom controls toolbar (`help`, `zoom-out`, `Fit / %`, `zoom-in`).
    pub(super) fn play_zoom_bar(
        &self,
        help_tip: &'static str,
        zoom: f32,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> Div {
        if zoom <= 1.0 && self.fh("play-fit", cx).is_focused(window) {
            window.focus(&self.fh("play-zoom-in", cx));
        }
        row(2.)
            .child(div().pr(px(4.)).child(self.help_icon("play-view-help", help_tip, window, cx)))
            .child(self.icon_button(
                "play-zoom-out",
                "icons/zoom-out.svg",
                "Zoom out (−)",
                window,
                cx,
                act(|this, _, cx| this.play_zoom_by(1.0 / 1.4, cx)),
            ))
            .child(self.zoom_readout(
                "play-fit",
                zoom,
                window,
                cx,
                act(|this, _, cx| {
                    (this.play_zoom, this.play_pan, this.play_drag) = (1.0, (0., 0.), None);
                    cx.notify();
                }),
            ))
            .child(self.icon_button(
                "play-zoom-in",
                "icons/zoom-in.svg",
                "Zoom in (+)",
                window,
                cx,
                act(|this, _, cx| this.play_zoom_by(1.4, cx)),
            ))
    }

    /// Shared interactive canvas pane with wheel zoom, drag pan, detection hit-testing, focus ring,
    /// keyboard hint, and optional top overlay.
    pub(super) fn play_canvas_pane(
        &self,
        t: &Theme,
        args: CanvasPaneArgs,
        window: &Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let (tt, fh) = (*t, self.fh(args.id, cx));
        let (focused, ring) = (fh.is_focused(window), self.ring(&fh, window));
        let (paint_cell, wheel_cell, bounds_cell) =
            (args.bounds_cell.clone(), args.bounds_cell.clone(), args.bounds_cell);
        let (hover_boxes, paint_boxes) = (args.boxes.clone(), args.boxes);
        let (dims, zoom, pan, is_b, pad_px, show_labels, image) =
            (args.dims, args.zoom, args.pan, args.is_b, args.pad_px, args.show_labels, args.image);

        div()
            .id(SharedString::from(args.id))
            .track_focus(&fh)
            .relative()
            .flex_1()
            .min_h_0()
            .bg(t.bg_inset)
            .cursor(if zoom > 1.0 { folo_ui::CursorStyle::OpenHand } else { folo_ui::CursorStyle::Arrow })
            .on_scroll_wheel(cx.listener(move |this, ev: &folo_ui::ScrollWheelEvent, w, cx| {
                let Some(b) = wheel_cell.get() else { return };
                let dy = f32::from(ev.delta.pixel_delta(w.line_height()).y);
                let nz = (this.play_zoom * (1.0 + dy * 0.0025).clamp(0.5, 2.0)).clamp(1.0, 12.0);
                this.play_pan =
                    crate::viz::zoom_about(b, dims, this.play_zoom, this.play_pan, ev.position, nz);
                (this.play_zoom, this.play_drag) = (nz, None);
                w.prevent_default();
                cx.stop_propagation();
                cx.notify();
            }))
            .on_mouse_down(
                folo_ui::MouseButton::Left,
                cx.listener(move |this, ev: &folo_ui::MouseDownEvent, w, _| {
                    w.focus(&fh);
                    this.play_drag = Some((ev.position, this.play_pan));
                }),
            )
            .on_mouse_up(folo_ui::MouseButton::Left, cx.listener(|this, _, _, _| this.play_drag = None))
            .on_mouse_up_out(folo_ui::MouseButton::Left, cx.listener(|this, _, _, _| this.play_drag = None))
            .on_mouse_move(cx.listener(move |this, ev: &MouseMoveEvent, _, cx| {
                if let Some(drag) = this.play_drag {
                    if ev.pressed_button == Some(folo_ui::MouseButton::Left) {
                        if this.play_zoom > 1.0 {
                            let (p, d) = stage::clamp_and_rebase_drag(
                                drag,
                                ev.position,
                                bounds_cell.get(),
                                dims,
                                this.play_zoom,
                            );
                            (this.play_pan, this.play_drag) = (p, Some(d));
                            cx.notify();
                            return;
                        }
                    } else {
                        this.play_drag = None;
                    }
                }
                let Some(b) = bounds_cell.get() else { return };
                let hit = b
                    .contains(&ev.position)
                    .then(|| {
                        let (x, y) =
                            to_image(b, dims, Fit::Contain, this.play_zoom, this.play_pan, ev.position);
                        hit_box(&hover_boxes, x, y)
                    })
                    .flatten();
                let (hover, from_stage) = this.hover_slot(is_b);
                if hit != *hover || (hit.is_some() && !*from_stage) {
                    (*hover, *from_stage, this.kb) = (hit, hit.is_some(), false);
                    cx.notify();
                }
            }))
            .on_hover(cx.listener(move |this, h: &bool, _, cx| {
                if !*h {
                    let (hover, from_stage) = this.hover_slot(is_b);
                    if std::mem::replace(from_stage, false) && hover.take().is_some() {
                        cx.notify();
                    }
                }
            }))
            .child(
                div().size_full().when(args.dim, |d| d.opacity(0.5)).child(
                    canvas(
                        |_, _, _| (),
                        move |b, _, window, cx| {
                            let (px_x, px_y) =
                                ((b.size.width / 2.).min(px(pad_px)), (b.size.height / 2.).min(px(pad_px)));
                            let inner = Bounds::new(
                                b.origin + folo_ui::point(px_x, px_y),
                                b.size - folo_ui::size(px_x * 2., px_y * 2.),
                            );
                            paint_cell.set(Some(inner));
                            paint_image_with_boxes(
                                &tt,
                                window,
                                cx,
                                inner,
                                Some(&image),
                                dims,
                                &paint_boxes,
                                Fit::Contain,
                                zoom,
                                pan,
                                show_labels,
                                false,
                                0.,
                            );
                        },
                    )
                    .size_full(),
                ),
            )
            .when(focused, |d| {
                d.child(
                    div()
                        .absolute()
                        .inset_0()
                        .when(ring, |d| d.border_2())
                        .when(!ring, |d| d.border_1())
                        .border_color(t.focus),
                )
            })
            .when(ring, |d| {
                self.hint_keys(args.hint);
                d
            })
            .children(args.overlay)
            .into_any_element()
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
