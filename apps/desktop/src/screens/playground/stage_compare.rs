//! Playground Compare A/B dual-canvas stage: Model A vs Model B side-by-side with shared zoom/pan,
//! per-pane header readouts, loading/error states, and independent detection hover.

use std::sync::Arc;

use folo_ui::prelude::FluentBuilder;
use folo_ui::{
    AnyElement, Context, FontWeight, InteractiveElement, IntoElement, ParentElement, RenderImage,
    StatefulInteractiveElement, Styled, Window, div, px,
};

use super::{BtnState, CanvasPaneArgs, row, rule_v, stage_frame, surface};
use crate::api::PredictResponse;
use crate::app::{FoloApp, act};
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

impl FoloApp {
    /// Side-by-side dual canvas stage for Playground Compare A/B mode with synchronized zoom and pan.
    pub(super) fn compare_stage(&mut self, window: &mut Window, cx: &mut Context<Self>) -> AnyElement {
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
        let toolbar = row(8.)
            .h(px(40.))
            .flex_none()
            .px(px(12.))
            .bg(t.bg_panel)
            .border_b_1()
            .border_color(t.line_subtle)
            .child(div().flex_none().child(icon("icons/git-compare-arrows.svg", 14., t.accent_text)))
            .child(
                div()
                    .id("play-cmp-file-name")
                    .min_w_0()
                    .flex_shrink()
                    .tooltip(crate::controls::tip(format!("{name} · {size_text}"), None))
                    .child(
                        text(ty::SM, t.text_primary)
                            .font_family(crate::theme::MONO)
                            .min_w_0()
                            .ellipsis()
                            .child(file),
                    ),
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
        stage_frame(&t)
            .child(toolbar)
            .child(
                div()
                    .flex_1()
                    .min_h_0()
                    .flex()
                    .child(pane_a)
                    .child(div().w(px(1.)).h_full().bg(t.line_default).flex_none())
                    .child(pane_b),
            )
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
                parts.push(if n == 1 { "1 det".into() } else { format!("{n} dets") });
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
        let header = row(6.)
            .id(header_id)
            .h(px(30.))
            .flex_none()
            .px(px(10.))
            .bg(t.bg_raised)
            .border_b_1()
            .border_color(t.line_subtle)
            .tooltip(crate::controls::tip(tip_str, None))
            .child(badge(t, side, tone).flex_none())
            .child(
                text(ty::SM, t.text_primary)
                    .font_weight(FontWeight::MEDIUM)
                    .flex_1()
                    .min_w_0()
                    .ellipsis()
                    .child(model_name.to_string()),
            )
            .child(
                text(ty::SM, if state.error.is_some() { t.danger_text } else { t.text_tertiary })
                    .flex_none()
                    .tnum()
                    .child(status),
            );
        let retry_overlay = state.error.map(|msg| {
            let retry = self.sec_btn(
                retry_key,
                "Retry",
                "icons/refresh-cw.svg",
                BtnState::Plain,
                window,
                cx,
                act(move |this, _, cx| if is_b { this.rerun_predict_b(cx) } else { this.rerun_predict(cx) }),
            );
            surface(t.danger_muted, t.line_default, radius::MD)
                .absolute()
                .top(px(8.))
                .left(px(8.))
                .right(px(8.))
                .px(px(10.))
                .py(px(6.))
                .flex()
                .items_center()
                .justify_between()
                .gap(px(8.))
                .on_mouse_down(folo_ui::MouseButton::Left, |_, _, cx| cx.stop_propagation())
                .child(text(ty::SM, t.danger_text).flex_1().min_w_0().ellipsis().child(msg))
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
        div()
            .flex_1()
            .min_w_0()
            .h_full()
            .flex()
            .flex_col()
            .child(header)
            .child(canvas_pane)
            .into_any_element()
    }
}
