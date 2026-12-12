//! Playground Compare A/B UI: synchronized dual-canvas stage, Model B selector, export action bar,
//! and concise A vs B delta summary & per-model detection tabs.

use std::rc::Rc;
use std::sync::Arc;

use folo_ui::prelude::FluentBuilder;
use folo_ui::{
    AccessibleRole, AnyElement, Context, InteractiveElement, IntoElement, ParentElement, RenderImage,
    SharedString, StatefulInteractiveElement, Styled, Window, div, px,
};

use super::compare::{
    CompareClassFilter, CompareClassStatus, CompareSideTab, CompareSummary, format_latency_comparison,
    format_signed_delta, summarize_comparison,
};
use super::stage::CanvasPaneArgs;
use super::{
    BtnState, PlayDivExt, between, card_box, col, err_panel, label_med, muted_wrap, opt_tip, right_tnum, row,
    rule_v, section_bar, stage_frame, surface, tnum_sm, toolbar_bar,
};
use crate::api::{Model, PredictResponse};
use crate::app::{FoloApp, act};
use crate::screens::{loading_rows, th};
use crate::store::Load;
use crate::theme::{Theme, radius, theme, ty};
use crate::ui::*;
use crate::viz::{DrawBox, Fit};

struct PaneReadout {
    boxes: Vec<DrawBox>,
    count: Option<usize>,
    latency: Option<String>,
    loading: bool,
    error: Option<String>,
}

fn pane_readout(
    pred: &Load<PredictResponse>,
    pending: bool,
    sim: bool,
    to_boxes: impl FnOnce(&PredictResponse) -> Vec<DrawBox>,
) -> PaneReadout {
    match pred {
        Load::Ready(p) => {
            let boxes = to_boxes(p);
            let mut lat = latency_text(p.timing.total_ms, sim);
            if p.cold {
                lat.push_str(" (cold)");
            }
            PaneReadout { count: Some(boxes.len()), boxes, latency: Some(lat), loading: pending, error: None }
        }
        Load::Loading => {
            PaneReadout { boxes: Vec::new(), count: None, latency: None, loading: true, error: None }
        }
        Load::Failed(e) => PaneReadout {
            boxes: Vec::new(),
            count: None,
            latency: None,
            loading: false,
            error: Some(e.message.clone()),
        },
        Load::Idle => {
            PaneReadout { boxes: Vec::new(), count: None, latency: None, loading: false, error: None }
        }
    }
}

// A/B panes share their width. Use space beyond the fitted image for the
// biggest count changes, leaving the full canvas available at any zoom.
fn inspection_rows(height: f32, width: f32, (iw, ih): (f32, f32)) -> usize {
    if iw <= 0. || ih <= 0. || width < 440. {
        return 0;
    }
    let fitted = (width * 0.5 - 24.).max(0.) * ih / iw + 24.;
    let chrome = 160. + 72.; // page header & gutters, then toolbar & model headings
    ((height - chrome - fitted - 44.) / 32.).clamp(0., 5.) as usize
}

fn comparison_preview(
    t: &Theme,
    summary: &CompareSummary,
    limit: usize,
    delta_link: impl FnOnce() -> AnyElement,
) -> Option<AnyElement> {
    if limit == 0 || summary.count_a.is_none() || summary.count_b.is_none() || summary.classes.is_empty() {
        return None;
    }
    let total = summary.classes.len();
    let heading = if total > limit {
        format!("Showing {limit} of {total} classes")
    } else {
        "Detections by class".into()
    };
    let titles = row(12.)
        .h(px(36.))
        .child(row(8.).grow_min0().child(label_med(t, heading).min_w_0().ellipsis()).child(delta_link()))
        .child(right_tnum(t.text_tertiary, 72., "Model A"))
        .child(right_tnum(t.text_tertiary, 72., "Model B"))
        .child(right_tnum(t.text_tertiary, 70., "Change"));
    let rows = summary.classes.iter().take(limit).map(|r| {
        row(12.)
            .h(px(32.))
            .child(class_swatch(t, r.color_class, 8.))
            .child(text(ty::SM, t.text_primary).grow_min0().ellipsis().child(r.name.clone()))
            .child(right_tnum(t.text_secondary, 72., r.count_a.unwrap_or_default().to_string()))
            .child(right_tnum(t.text_secondary, 72., r.count_b.unwrap_or_default().to_string()))
            .child(right_tnum(
                if r.delta == Some(0) { t.text_tertiary } else { t.text_primary },
                70.,
                format_signed_delta(r.delta),
            ))
    });
    Some(
        col(0.)
            .flex_none()
            .bg(t.bg_panel)
            .rule_t(t)
            .px(px(16.))
            .pb(px(8.))
            .child(titles)
            .children(rows)
            .into_any_element(),
    )
}

#[test]
fn class_preview_never_takes_space_from_portrait_or_short_views() {
    assert_eq!(inspection_rows(620., 760., (640., 960.)), 0);
    assert_eq!(inspection_rows(620., 820., (640., 640.)), 0);
    assert_eq!(inspection_rows(800., 650., (640., 640.)), 5);
    assert_eq!(inspection_rows(800., 360., (640., 480.)), 0);
}

impl FoloApp {
    /// Show the selected pane's detections and highlight its first result.
    pub(crate) fn reveal_play_detections(&mut self, is_b: bool, window: &mut Window, cx: &mut Context<Self>) {
        let (tab, target) =
            if is_b { (CompareSideTab::ModelB, "det-b-0") } else { (CompareSideTab::ModelA, "det-0") };
        self.play_compare.side_tab = tab;
        self.play_side_scroll.scroll_to_bottom();
        self.focus_key_and_reveal(target, window, cx);
    }

    /// Compute the A/B summary once per render and only from responses for the current inputs.
    pub(super) fn play_comparison(&self) -> CompareSummary {
        let eff_class = self.play_effective_class();
        let fresh_a = self.pred_a_is_fresh().then(|| self.play_pred.ready()).flatten();
        let fresh_b = self.pred_b_is_fresh().then(|| self.play_compare.pred_b.ready()).flatten();
        let refs_a = fresh_a.map(|p| self.play_filter_a(&p.boxes, eff_class));
        let refs_b = fresh_b.map(|p| self.filter_detections_b(&p.boxes));
        summarize_comparison(refs_a.as_deref(), refs_b.as_deref(), fresh_a, fresh_b)
    }

    /// Side-by-side dual canvas stage for Playground Compare A/B mode with synchronized zoom and pan.
    pub(super) fn compare_stage(
        &mut self,
        summary: &CompareSummary,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let t = theme(cx);
        let img = self.play_image.as_ref().unwrap();
        let (dims, image, name) =
            ((img.width as f32, img.height as f32), img.image.clone(), img.name.clone());
        let size_text = format!("{} × {}", img.width, img.height);
        let file = super::batch::batch_tile_label(name.as_ref()).to_string();

        let (active_a, active_b) = (self.play_active(window, cx), self.play_active_b(window, cx));
        let sim = self.play_target.is_none() && !self.store.api.local_inference();
        let model_a = self
            .play_shown_model()
            .map(|m| m.name.clone())
            .or_else(|| self.play_model.clone())
            .unwrap_or_else(|| "Model A".into());
        let model_b = self
            .play_shown_model_b()
            .map(|m| m.name.clone())
            .or_else(|| self.play_compare.model_b.clone())
            .unwrap_or_else(|| "Model B".into());

        let state_a =
            pane_readout(&self.play_pred, self.play_pred_pending, sim, |p| self.visible_boxes(p, active_a));
        let state_b = pane_readout(&self.play_compare.pred_b, self.play_compare.pred_b_pending, sim, |p| {
            self.visible_boxes_b(p, active_b)
        });

        if let Some(b) = self.play_view.get() {
            self.play_pan =
                crate::viz::clamp_pan(b, dims.0, dims.1, Fit::Contain, self.play_zoom, self.play_pan);
        }
        let zoom_bar = self.play_zoom_bar(
            "Synchronized A/B view · scroll, + or − zoom · drag or arrows pan · 0 fits",
            self.play_zoom,
            window,
            cx,
        );
        let stage_w = self.play_stage_width(window);
        let toolbar = toolbar_bar(&t, 8.)
            .child(div().flex_none().child(icon("icons/git-compare-arrows.svg", 14., t.accent_text)))
            .child(
                div()
                    .id("play-cmp-file-name")
                    .min_w_0()
                    .flex_shrink()
                    .tooltip(crate::controls::tip(format!("{name} · {size_text}"), None))
                    .child(text(ty::SM, t.text_primary).mono().min_w_0().ellipsis().child(file)),
            )
            .when(stage_w >= 460., |d| {
                d.child(text(ty::SM, t.text_tertiary).flex_none().tnum().child(size_text))
            })
            .child(div().flex_1().min_w(px(8.)))
            .when(stage_w >= 540., |d| d.child(badge(&t, "Synced zoom", Tone::Neutral).flex_none()))
            .child(rule_v(&t))
            .child(zoom_bar.flex_none());

        let pane_a = self.compare_pane(&t, false, &model_a, state_a, image.clone(), dims, window, cx);
        let pane_b = self.compare_pane(&t, true, &model_b, state_b, image, dims, window, cx);
        let batch_strip =
            self.play_batch.is_active().then(|| self.play_batch_filmstrip(&t, stage_w, window, cx));
        let inspection =
            if self.play_zoom <= 1.0 && batch_strip.is_none() && self.store.health.error().is_none() {
                let available = f32::from(window.viewport_size().height);
                let rows = inspection_rows(available, stage_w, dims);
                comparison_preview(&t, summary, rows, || {
                    self.play_ctx(window, cx).link(&t, "play-all-deltas", "View Delta", 0., |a, w, cx| {
                        a.play_compare.side_tab = CompareSideTab::Summary;
                        a.focus_key_and_reveal("play-compare-tab", w, cx);
                    })
                })
            } else {
                None
            };
        stage_frame(&t)
            .child(toolbar)
            .child(
                div()
                    .flex_1()
                    .min_h_0()
                    .flex()
                    .child(pane_a)
                    .child(div().w_fix(1.).h_full().bg(t.line_default))
                    .child(pane_b),
            )
            .children(inspection)
            .children(self.play_batch_failed_banner(&t, window, cx))
            .children(batch_strip)
            .into_any_element()
    }

    #[allow(clippy::too_many_arguments)]
    fn compare_pane(
        &self,
        t: &Theme,
        is_b: bool,
        model_name: &str,
        state: PaneReadout,
        image: Arc<RenderImage>,
        dims: (f32, f32),
        window: &Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let (side, tone, canvas_id, header_id, retry_key) = if is_b {
            ("B", Tone::Info, "stage-canvas-b", "play-pane-b-model", "play-pane-b-retry")
        } else {
            ("A", Tone::Accent, "stage-canvas", "play-pane-a-model", "play-pane-a-retry")
        };
        let status = if state.loading {
            "Detecting…".into()
        } else if state.error.is_some() {
            "Failed".into()
        } else {
            let mut parts = Vec::new();
            if let Some(n) = state.count {
                parts.push(if n == 1 { "1 box".into() } else { format!("{n} boxes") });
            }
            if let Some(lat) = state.latency {
                parts.push(lat);
            }
            parts.join(" · ")
        };
        let tip_str = if status.is_empty() {
            format!("{side} · {model_name}")
        } else {
            format!("{side} · {model_name} · {status}")
        };
        // A narrow pane has room for identity plus a count. Timing stays available
        // in the tooltip and Delta. During inspection mirror the active label here
        // even when its outlined box has too few visible pixels to fit a chip.
        let active = state.boxes.iter().find(|item| item.highlight);
        let readout = match (state.loading, state.error.is_some(), active) {
            (false, false, Some(b)) if self.play_boxes && self.play_labels => {
                let name = b.label.as_deref().unwrap_or_default();
                b.score.map_or_else(|| name.to_string(), |score| format!("{name} {score:.2}"))
            }
            (false, false, _) if self.play_stage_width(window) < 760. => state
                .count
                .map_or_else(String::new, |n| if n == 1 { "1 box".into() } else { format!("{n} boxes") }),
            _ => status,
        };
        // The pane and results rail scroll independently. Jump straight to a
        // focusable detection so its highlight is also visible on the image.
        let readout_width = px(self.play_stage_width(window) * 0.23);
        let inspect = if state.count.is_some_and(|n| n > 0) && !state.loading && state.error.is_none() {
            let (key, label) = if is_b {
                ("play-inspect-b", "Inspect Model B detections")
            } else {
                ("play-inspect-a", "Inspect Model A detections")
            };
            let link = row(2.)
                .id(key)
                .accessible(label, AccessibleRole::Button)
                .h(px(22.))
                .px(px(4.))
                .flex_none()
                .max_w(readout_width)
                .child(text(ty::SM, t.text_secondary).tnum().min_w_0().ellipsis().child(readout))
                .child(icon("icons/chevron-right.svg", 12., t.text_secondary).flex_none())
                .tooltip(crate::controls::tip(label, None));
            self.play_ctx(window, cx)
                .bind(super::hover_bg(t, link), key, radius::SM, move |app, w, cx| {
                    app.reveal_play_detections(is_b, w, cx);
                })
                .into_any_element()
        } else {
            text(ty::SM, if state.error.is_some() { t.danger_text } else { t.text_tertiary })
                .max_w(readout_width)
                .tnum()
                .ellipsis()
                .child(readout)
                .into_any_element()
        };
        let header = row(6.)
            .id(header_id)
            .h(px(30.))
            .flex_none()
            .px(px(10.))
            .bg(t.bg_raised)
            .rule_b(t)
            .tooltip(crate::controls::tip(tip_str, None))
            .child(badge(t, side, tone).flex_none())
            .child(text(ty::SM, t.text_primary).med().grow_min0().ellipsis().child(model_name.to_string()))
            .child(inspect);
        let retry_overlay = state.error.map(|msg| {
            let retry = self.play_ctx(window, cx).retry(retry_key, move |a, _, cx| {
                if is_b { a.rerun_predict_b(cx) } else { a.rerun_predict(cx) }
            });
            surface(t.danger_muted, t.line_default, radius::MD)
                .absolute()
                .top(px(8.))
                .left(px(8.))
                .right(px(8.))
                .pad_xy(10., 6.)
                .flex()
                .items_center()
                .justify_between()
                .gap(px(8.))
                .on_mouse_down(folo_ui::MouseButton::Left, |_, _, cx| cx.stop_propagation())
                .child(text(ty::SM, t.danger_text).grow_min0().ellipsis().child(msg))
                .child(retry)
                .into_any_element()
        });
        let (dim, bounds_cell) = if is_b {
            (
                self.play_compare.pred_b_dim && self.play_compare.pred_b_pending,
                self.play_compare.view_b.clone(),
            )
        } else {
            (self.play_pred_dim && self.play_pred_pending, self.play_view.clone())
        };
        let hint = if self.play_zoom > 1.0 {
            "Synced A/B · Arrows pan · Shift ×4 · + − zoom · 0 fits"
        } else {
            "Synced A/B · + − zoom · arrows pan when zoomed · 0 fits"
        };
        let canvas_pane = self.play_canvas_pane(
            t,
            CanvasPaneArgs {
                id: canvas_id,
                is_b,
                image,
                dims,
                boxes: if self.play_boxes { state.boxes } else { Vec::new() },
                show_labels: self.play_labels,
                dim,
                pad_px: 10.,
                zoom: self.play_zoom,
                pan: self.play_pan,
                bounds_cell,
                hint,
                overlay: retry_overlay,
            },
            window,
            cx,
        );
        div().grow_min0().h_full().col().child(header).child(canvas_pane).into_any_element()
    }

    /// Model B picker and Swap A/B button shown inside the Playground side rail when Compare mode is active.
    pub(super) fn play_model_b_controls(
        &mut self,
        t: &Theme,
        models: &[Model],
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        self.ensure_play_model_b();
        let model_b = self.play_shown_model_b().cloned();
        let select_b = self.play_model_select(
            "play-model-b",
            models,
            model_b.as_ref(),
            "No models".into(),
            window,
            cx,
            |this, id, cx| this.pick_play_model_b(id, cx),
        );
        let same = self.play_model.is_some() && self.play_model == self.play_compare.model_b;
        let swap = self.play_ctx(window, cx).sec_st(
            "play-swap-ab",
            "Swap A/B",
            "icons/git-compare-arrows.svg",
            if same { BtnState::Off("Pick two different models to swap") } else { BtnState::Plain },
            |a, _, cx| a.swap_play_models(cx),
        );
        col(6.)
            .child(
                between(8.)
                    .child(row(6.).child(badge(t, "B", Tone::Info)).child(label_med(t, "Model B")))
                    .child(swap),
            )
            .child(select_b)
            .when_some(model_b.as_ref(), |d, m| d.child(self.play_model_meta(t, m)))
            .when(same && models.len() <= 1, |d| {
                d.child(muted_wrap(t, "Only one model in this workspace. Train another to compare."))
            })
            .into_any_element()
    }

    /// Export action bar (Export PNG, Export JSON, Copy JSON) shared between Single and Compare modes.
    pub(super) fn play_export_bar(
        &self,
        t: &Theme,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let (has_img, has_json) = (self.play_image.is_some(), self.has_play_export_json());
        let (json_lbl, json_tip, copy_lbl, copy_tip) = if self.play_compare_on() {
            (
                "Export A/B JSON",
                "Save A/B comparison, per-class diff (Both / Only A / Only B), and detections as JSON",
                "Copy A/B JSON",
                "Copy A/B comparison and per-class diff as JSON",
            )
        } else {
            (
                "Export JSON",
                "Save detections payload as formatted JSON",
                "Copy JSON",
                "Copy visible detections as JSON",
            )
        };
        let batch_row = self.play_batch.is_active().then(|| self.play_batch_export_row(window, cx));
        let bar = self.play_ctx(window, cx).sec_bar(
            6.,
            [
                (
                    "play-export-png",
                    "Export PNG",
                    "icons/download.svg",
                    opt_tip(has_img, "Save annotated image as PNG", "Open an image first"),
                    act(|a, _, cx| a.export_play_png(cx)),
                ),
                (
                    "play-export-json",
                    json_lbl,
                    "icons/file-text.svg",
                    opt_tip(has_json, json_tip, "Run a prediction first"),
                    act(|a, _, cx| a.export_play_json(cx)),
                ),
                (
                    "play-copy-json",
                    copy_lbl,
                    "icons/copy.svg",
                    opt_tip(has_json, copy_tip, "Run a prediction first"),
                    act(|a, _, cx| a.copy_play_json(cx)),
                ),
            ],
        );
        section_bar(t, 8.).col().gap(px(6.)).child(bar).children(batch_row).into_any_element()
    }

    /// Compare A/B results section in the Playground side rail.
    pub(super) fn play_compare_results(
        &mut self,
        t: &Theme,
        summary: &CompareSummary,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        if self.play_image.is_none() {
            return if self.play_batch.is_active() {
                section_bar(t, 8.).child(self.play_batch_export_row(window, cx)).into_any_element()
            } else {
                div().into_any_element()
            };
        }
        let eff_class = self.play_effective_class();
        let class_scope_bar = eff_class.map(|cid| {
            let cname = self.play_class_name(cid).unwrap_or_else(|| format!("class {cid}"));
            let clear = self.play_ctx(window, cx).sec("play-cmp-class-clear", "Clear", "", |a, w, cx| {
                a.set_play_single_class(None, cx);
                a.focus_key("play-boxes", w, cx);
            });
            section_bar(t, 6.)
                .bg(t.bg_inset)
                .flex()
                .items_center()
                .justify_between()
                .gap(px(6.))
                .child(
                    row(6.).grow_min0().child(class_swatch(t, cid, 8.)).child(
                        text(ty::XS, t.text_secondary)
                            .min_w_0()
                            .ellipsis()
                            .child(format!("Class filter: {cname} (A & B by name)")),
                    ),
                )
                .child(clear)
        });
        let tab_idx = match self.play_compare.side_tab {
            CompareSideTab::Summary => 0,
            CompareSideTab::ModelA => 1,
            CompareSideTab::ModelB => 2,
        };
        let fmt_cnt = |n: Option<usize>| n.map_or("—".into(), |v| v.to_string());
        let tabs = self.segmented_fill(
            "play-compare-tab",
            &[
                "Delta",
                &format!("A ({})", fmt_cnt(summary.count_a)),
                &format!("B ({})", fmt_cnt(summary.count_b)),
            ],
            tab_idx,
            window,
            cx,
            Rc::new(|this, i, _, cx| {
                this.play_compare.side_tab = match i {
                    1 => CompareSideTab::ModelA,
                    2 => CompareSideTab::ModelB,
                    _ => CompareSideTab::Summary,
                };
                cx.notify();
            }),
        );
        let body = match self.play_compare.side_tab {
            CompareSideTab::Summary => self.compare_summary_body(t, summary, window, cx),
            CompareSideTab::ModelA => self.compare_side_list(t, false, window, cx),
            CompareSideTab::ModelB => self.compare_side_list(t, true, window, cx),
        };
        if eff_class.is_none() && self.fh("play-cmp-class-clear", cx).is_focused(window) {
            window.focus(&self.fh("play-boxes", cx));
        }
        let hdr = if self.play_pred_pending || self.play_compare.pred_b_pending {
            "Updating…".into()
        } else {
            format!("Δ {}", format_signed_delta(summary.count_delta))
        };
        div()
            .col()
            .child(
                panel_header(t, "Compare A/B")
                    .h(px(32.))
                    .child(text(ty::SM, t.text_tertiary).tnum().child(hdr)),
            )
            .child(self.play_overlay_chips(t, false, window, cx))
            .children(class_scope_bar)
            .child(self.play_export_bar(t, window, cx))
            .child(div().pad_xy(12., 8.).child(tabs))
            .child(body)
            .into_any_element()
    }

    fn compare_summary_body(
        &mut self,
        t: &Theme,
        summary: &CompareSummary,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let fmt_opt = |n: Option<usize>| n.map_or("—".to_string(), |v| v.to_string());
        let fmt_lat = |ms: Option<f64>, cold: Option<bool>| {
            ms.map_or("—".into(), |v| {
                if cold == Some(true) { format!("{v:.1} ms (cold)") } else { format!("{v:.1} ms") }
            })
        };
        let lat_color = if summary.latency_delta_ms.is_some()
            && (summary.cold_a == Some(true) || summary.cold_b == Some(true))
        {
            t.warning_text
        } else {
            t.text_secondary
        };
        let active_filter = self.play_compare.class_filter;
        let both_ready = summary.count_a.is_some() && summary.count_b.is_some();
        let shown = if both_ready {
            summary.filtered_classes(active_filter)
        } else {
            summary.classes.iter().collect()
        };
        let class_rows: Vec<AnyElement> = shown
            .into_iter()
            .map(|r| {
                // More detections could be false positives. Counts alone do not indicate quality.
                let d_color =
                    if matches!(r.delta, Some(0) | None) { t.text_tertiary } else { t.text_primary };
                let pill = r.status.map(|st| {
                    badge(
                        t,
                        st.label(),
                        match st {
                            CompareClassStatus::Both => Tone::Neutral,
                            CompareClassStatus::OnlyA => Tone::Accent,
                            CompareClassStatus::OnlyB => Tone::Info,
                        },
                    )
                });
                row(6.)
                    .h(px(28.))
                    .px(px(6.))
                    .child(class_swatch(t, r.color_class, 8.))
                    .child(text(ty::SM, t.text_primary).grow_min0().ellipsis().child(r.name.clone()))
                    .children(pill)
                    .child(right_tnum(t.text_secondary, 24., fmt_opt(r.count_a)))
                    .child(right_tnum(t.text_secondary, 24., fmt_opt(r.count_b)))
                    .child(right_tnum(d_color, 28., format_signed_delta(r.delta)))
                    .into_any_element()
            })
            .collect();

        let pending = self.play_pred_pending || self.play_compare.pred_b_pending;
        let buckets = [
            ("play-cmp-cls-all", CompareClassFilter::All, "All", summary.classes.len()),
            ("play-cmp-cls-both", CompareClassFilter::Both, "Both", summary.shared_classes.len()),
            ("play-cmp-cls-a", CompareClassFilter::OnlyA, "Only A", summary.only_a_classes.len()),
            ("play-cmp-cls-b", CompareClassFilter::OnlyB, "Only B", summary.only_b_classes.len()),
        ];
        let filter_bar = if both_ready || pending {
            for (k, _, _, _) in buckets {
                let _ = self.passing_stop(k, true, cx);
            }
            let chips = buckets.into_iter().map(|(key, bucket, name, count)| {
                if both_ready {
                    self.play_ctx(window, cx).chip(
                        key,
                        format!("{name} {count}"),
                        active_filter == bucket,
                        None,
                        None,
                        move |a, _, cx| {
                            a.play_compare.class_filter = bucket;
                            cx.notify();
                        },
                    )
                } else {
                    let fh = self.fh(key, cx);
                    let ring = self.ring(&fh, window);
                    let (bg, border, ink) = if active_filter == bucket {
                        (t.accent_muted, t.accent_line, t.accent_text)
                    } else {
                        (t.bg_raised, t.line_control, t.text_tertiary)
                    };
                    surface(bg, border, radius::FULL)
                        .id(SharedString::from(key))
                        .relative()
                        .h(px(26.))
                        .px(px(10.))
                        .flex()
                        .items_center()
                        .opacity(0.6)
                        .track_focus(&fh)
                        .tooltip(crate::controls::tip("Waiting for both models…", None))
                        .when(ring, |d| d.child(crate::app::focus_ring(t, radius::FULL)))
                        .child(text(ty::SM, ink).whitespace_nowrap().child(format!("{name} —")))
                        .into_any_element()
                }
            });
            Some(div().flex().flex_wrap().gap(px(5.)).children(chips).into_any_element())
        } else {
            let anchors: Vec<_> = buckets
                .into_iter()
                .filter_map(|(k, _, _, _)| self.passing_stop(k, false, cx))
                .map(|fh| div().track_focus(&fh).into_any_element())
                .collect();
            (!anchors.is_empty()).then(|| div().flex().children(anchors).into_any_element())
        };

        let retry_cards: Vec<AnyElement> = [
            (false, self.play_pred.error().map(|e| e.message.clone())),
            (true, self.play_compare.pred_b.error().map(|e| e.message.clone())),
        ]
        .into_iter()
        .filter_map(|(is_b, msg)| {
            let msg = msg?;
            let (key, lbl, side) = if is_b {
                ("play-cmp-retry-b", "Retry B", "B")
            } else {
                ("play-cmp-retry-a", "Retry A", "A")
            };
            let btn = self.play_ctx(window, cx).sec(key, lbl, "icons/refresh-cw.svg", move |a, _, cx| {
                if is_b { a.rerun_predict_b(cx) } else { a.rerun_predict(cx) }
            });
            Some(
                col(6.)
                    .pad(10.)
                    .rounded(px(radius::MD))
                    .bg(t.danger_muted)
                    .child(
                        text(ty::SM, t.danger_text).whitespace_normal().child(format!("Model {side}: {msg}")),
                    )
                    .child(btn)
                    .into_any_element(),
            )
        })
        .collect();

        let no_filtered = !summary.classes.is_empty() && both_ready && class_rows.is_empty();
        let ab_row = |ink, a: String, b: String| {
            between(0.).child(tnum_sm(ink, format!("A: {a}"))).child(tnum_sm(ink, format!("B: {b}")))
        };
        col(10.)
            .px(px(12.))
            .pb(px(12.))
            .children(retry_cards)
            .child(
                card_box(t.bg_inset, t.line_subtle, 10., 8.)
                    .child(between(0.).child(label_med(t, "Detections")).child(badge(
                        t,
                        format!("Δ {}", format_signed_delta(summary.count_delta)),
                        Tone::Neutral,
                    )))
                    .child(ab_row(t.text_primary, fmt_opt(summary.count_a), fmt_opt(summary.count_b)))
                    .child(div().h(px(1.)).bg(t.line_subtle))
                    .child(
                        between(0.)
                            .child(label_med(t, "Latency"))
                            .child(tnum_sm(lat_color, format_latency_comparison(summary))),
                    )
                    .child(ab_row(
                        t.text_tertiary,
                        fmt_lat(summary.latency_a_ms, summary.cold_a),
                        fmt_lat(summary.latency_b_ms, summary.cold_b),
                    )),
            )
            .children(filter_bar)
            .child(
                col(2.)
                    .when(!class_rows.is_empty(), |d| {
                        d.child(
                            row(6.)
                                .h(px(20.))
                                .px(px(6.))
                                .child(th(t, "Class").flex_1())
                                .child(th(t, "A").w(px(24.)).text_right())
                                .child(th(t, "B").w(px(24.)).text_right())
                                .child(th(t, "Δ").w(px(28.)).text_right()),
                        )
                    })
                    .children(class_rows)
                    .when(summary.classes.is_empty(), |d| {
                        let msg = if self.play_pred.is_loading() || self.play_compare.pred_b.is_loading() {
                            "Running both models…"
                        } else {
                            "No detections above the confidence threshold on either model."
                        };
                        d.child(muted_wrap(t, msg).px(px(4.)))
                    })
                    .when(no_filtered, |d| {
                        let msg = match active_filter {
                            CompareClassFilter::Both => "No classes detected by both models.",
                            CompareClassFilter::OnlyA => "No classes detected only by Model A.",
                            CompareClassFilter::OnlyB => "No classes detected only by Model B.",
                            CompareClassFilter::All => "No classes detected.",
                        };
                        d.child(muted_wrap(t, msg).px(px(4.)))
                    }),
            )
            .into_any_element()
    }

    fn compare_side_list(
        &self,
        t: &Theme,
        is_b: bool,
        window: &Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        match if is_b { &self.play_compare.pred_b } else { &self.play_pred } {
            Load::Loading => loading_rows(t, if is_b { "detb" } else { "deta" }, 4).into_any_element(),
            Load::Failed(e) => {
                let (msg, hint) = (e.message.clone(), e.hint.clone());
                let retry = self.play_ctx(window, cx).sec(
                    if is_b { "play-retry-b" } else { "play-retry" },
                    "Retry",
                    "icons/refresh-cw.svg",
                    move |a, _, cx| if is_b { a.rerun_predict_b(cx) } else { a.rerun_predict(cx) },
                );
                err_panel(t, 12., 8., msg, hint, retry)
            }
            Load::Idle => div().into_any_element(),
            Load::Ready(p) => {
                let vis = if is_b {
                    self.filter_detections_b(&p.boxes)
                } else {
                    self.play_filter_a(&p.boxes, self.play_effective_class())
                };
                let active = if is_b { self.play_active_b(window, cx) } else { self.play_active(window, cx) };
                let (col_hdr, rows) = self.play_det_rows(t, is_b, &vis, active, 64., true, window, cx);
                col(1.)
                    .px(px(8.))
                    .pb(px(12.))
                    .children(col_hdr)
                    .children(rows)
                    .when(vis.is_empty(), |d| {
                        d.child(muted_wrap(t, "Nothing above the confidence threshold.").pad(8.))
                    })
                    .into_any_element()
            }
        }
    }
}
