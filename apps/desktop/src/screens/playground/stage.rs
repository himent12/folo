//! The stage: the image with its boxes, zoom and pan, and dropping or opening an image.

use folo_ui::prelude::FluentBuilder;
use folo_ui::{
    AnyElement, Bounds, Context, InteractiveElement, IntoElement, ParentElement, Styled, Window, div, px,
};

use super::{BtnState, CanvasPaneArgs, col, row, rule_v, stage_frame, surface, wrap_row};
use crate::app::{FoloApp, IMAGE_FORMATS, act};
use crate::controls::Btn;
use crate::store::Load;
use crate::theme::{radius, theme, ty};
use crate::ui::*;
use crate::viz::Fit;

impl FoloApp {
    pub(super) fn stage(&mut self, window: &mut Window, cx: &mut Context<Self>) -> AnyElement {
        let t = theme(cx);
        let no_models = self.store.models.ready().is_some_and(|m| m.is_empty());
        if self.play_image.is_none() {
            return self.stage_empty(&t, no_models, window, cx);
        }
        if self.play_stage_excluded_by_qa() {
            let zero_match = self.play_batch_qa_zero_match();
            let stage_w = self.play_stage_width(window);
            let batch_strip = self.play_batch_filmstrip(&t, stage_w, window, cx);
            let err_banner = (!zero_match).then(|| self.play_batch_failed_banner(&t, window, cx)).flatten();
            let (icon_path, title, subtitle) = if zero_match {
                (
                    "icons/list-filter.svg",
                    "No batch images match this QA filter",
                    "Lower confidence, switch QA filter chips, or click Show all below to inspect images.",
                )
            } else if self.is_play_image_loading() {
                (
                    "icons/image.svg",
                    "Loading matching image…",
                    "Switching to the next batch image that matches the active QA filter.",
                )
            } else {
                (
                    "icons/image.svg",
                    "Could not load matching image",
                    "Retry loading this image or step to the next matching batch image below.",
                )
            };
            return stage_frame(&t)
                .child(
                    div()
                        .flex_1()
                        .min_h_0()
                        .bg(t.bg_panel)
                        .flex()
                        .items_center()
                        .justify_center()
                        .child(empty_state(&t, icon_path, title, subtitle, Tone::Neutral)),
                )
                .children(err_banner)
                .child(batch_strip)
                .into_any_element();
        }
        if self.play_compare.enabled && !no_models {
            return self.compare_stage(window, cx);
        }
        let active = self.play_active(window, cx);
        let img = self.play_image.as_ref().unwrap();
        let (dims, image, name) =
            ((img.width as f32, img.height as f32), img.image.clone(), img.name.clone());
        let size_text = format!("{} × {}", img.width, img.height);
        let (prefix_all, file) = match name.rsplit_once(" / ") {
            Some((p, f)) => (Some(p.to_string()), f.to_string()),
            None => (None, name.to_string()),
        };
        let file_w = f32::from(crate::charts::mono_width(window, &file, ty::SM.size));
        let full_w = file_w
            + prefix_all.as_ref().map_or(0., |p| {
                f32::from(crate::charts::text_width(window, &format!("{p} / "), ty::SM.size))
            })
            + 6.;
        let stage_w = self.play_stage_width(window);
        let bar_gap = if stage_w < 520. { 8. } else { 10. };
        let sim = self.play_target.is_none() && !self.store.api.local_inference();
        let latency_label = self.play_pred.ready().map(|p| latency_text(p.timing.total_ms, sim));
        let (boxes, count, loading) = match &self.play_pred {
            Load::Ready(p) => {
                let b = self.visible_boxes(p, active);
                let n = b.len();
                (b, Some(n), false)
            }
            Load::Loading => (Vec::new(), None, true),
            _ => (Vec::new(), None, false),
        };
        let count_label = count.map(|n| {
            let noun = if n == 1 { "detection" } else { "detections" };
            let ov = self.play_thresholds.override_count();
            if ov > 0 {
                format!("{n} {noun} · {} {}", ov, if ov == 1 { "override" } else { "overrides" })
            } else {
                format!("{n} {noun} ≥ {}", fmt_conf(self.play_conf))
            }
        });
        let mut measure = |s: &str| f32::from(crate::charts::text_width(window, s, ty::SM.size));
        let min_file = file_w.min(52.);
        let mut avail = (stage_w - (189. + 4. * bar_gap)).max(0.);
        let mut take_fit = |needed: bool, cost: f32| {
            let show = needed && avail - cost >= min_file;
            if show {
                avail -= cost;
            }
            show
        };
        let show_loading = take_fit(loading, if loading { measure("Detecting…") + bar_gap } else { 0. });
        let lat_cost = latency_label.as_deref().map_or(0., |s| measure(s) + 1. + 2. * bar_gap);
        let show_latency = take_fit(latency_label.is_some(), lat_cost);
        let cnt_cost = count_label.as_deref().map_or(0., |s| measure(s) + 1. + 2. * bar_gap);
        let show_count =
            take_fit((show_latency || latency_label.is_none()) && count_label.is_some(), cnt_cost);
        const SIZE_W: f32 = 68.;
        let (show_prefix, show_size) = match prefix_all {
            None => (false, file_w + SIZE_W <= avail),
            Some(_) if full_w + SIZE_W <= avail => (true, true),
            Some(_) if full_w <= avail => (true, false),
            Some(_) => (false, false),
        };
        let prefix = prefix_all.clone().filter(|_| show_prefix);
        let file_budget =
            (avail - if show_size { SIZE_W } else { 0. } - if show_prefix { full_w - file_w } else { 0. })
                .clamp(0., 520.);
        let mut tip_parts =
            vec![if prefix_all.is_some() && !show_prefix { name.to_string() } else { file.clone() }];
        if !show_size {
            tip_parts.push(size_text.clone());
        }
        if loading && !show_loading {
            tip_parts.push("Detecting…".into());
        }
        if !show_latency && let Some(lat) = latency_label.as_ref() {
            tip_parts.push(lat.clone());
        }
        if !show_count && let Some(cnt) = count_label.as_ref() {
            tip_parts.push(cnt.clone());
        }
        let file_tip = file_w > file_budget || tip_parts.len() > 1 || (prefix_all.is_some() && !show_prefix);

        if let Some(b) = self.play_view.get() {
            self.play_pan =
                crate::viz::clamp_pan(b, dims.0, dims.1, Fit::Contain, self.play_zoom, self.play_pan);
        }
        let (zoom, pan) = (self.play_zoom, self.play_pan);
        let zoom_bar = self.play_zoom_bar(
            "Scroll, + or − zoom · drag, or arrows when zoomed, pan · 0 fits the image",
            zoom,
            window,
            cx,
        );
        let batch_active = self.play_batch.is_active();
        let hint = match (zoom > 1.0, batch_active) {
            (true, true) => "Arrows pan · Shift ×4 · [ ] batch · + − zoom · 0 fits",
            (true, false) => "Arrows pan · Shift ×4 · + − zoom · 0 fits",
            (false, true) => "← → or [ ] batch · + − zoom · arrows pan when zoomed · 0 fits",
            (false, false) => "+ − zoom · arrows pan when zoomed · 0 fits",
        };
        let canvas_pane = self.play_canvas_pane(
            &t,
            CanvasPaneArgs {
                id: "stage-canvas",
                is_b: false,
                image,
                dims,
                boxes: if self.play_boxes { boxes } else { Vec::new() },
                show_labels: self.play_labels,
                dim: self.play_pred_dim && self.play_pred_pending,
                pad_px: 16.,
                zoom,
                pan,
                bounds_cell: self.play_view.clone(),
                hint,
                overlay: None,
            },
            window,
            cx,
        );
        let batch_strip = batch_active.then(|| self.play_batch_filmstrip(&t, stage_w, window, cx));
        stage_frame(&t)
            .child(
                row(bar_gap)
                    .h(px(40.))
                    .flex_none()
                    .px(px(12.))
                    .bg(t.bg_panel)
                    .border_b_1()
                    .border_color(t.line_subtle)
                    .child(div().flex_none().child(icon("icons/image.svg", 14., t.text_tertiary)))
                    .child(
                        row(6.)
                            .min_w_0()
                            .flex_shrink()
                            .when_some(prefix, |d, p| {
                                d.child(
                                    text(ty::SM, t.text_tertiary).min_w_0().flex_shrink().ellipsis().child(p),
                                )
                                .child(text(ty::SM, t.text_tertiary).flex_none().child("/"))
                            })
                            .child(
                                self.disclose(
                                    div().id("play-file-name"),
                                    "play-file-name",
                                    tip_parts.join(" · "),
                                    file_tip,
                                    28.,
                                    true,
                                    window,
                                    cx,
                                )
                                .flex_none()
                                .child(
                                    text(ty::SM, t.text_primary)
                                        .font_family(crate::theme::MONO)
                                        .w(px(file_w.min(file_budget).ceil()))
                                        .ellipsis()
                                        .child(file),
                                ),
                            ),
                    )
                    .when(show_size, |d| {
                        d.child(text(ty::SM, t.text_tertiary).flex_none().tnum().child(size_text))
                    })
                    .child(div().flex_1().min_w(px(8.)))
                    .when(show_loading, |d| {
                        d.child(text(ty::SM, t.text_tertiary).flex_none().child("Detecting…"))
                    })
                    .when_some(latency_label.filter(|_| show_latency), |d, lat| {
                        d.child(rule_v(&t))
                            .child(text(ty::SM, t.text_secondary).flex_none().tnum().child(lat))
                    })
                    .when_some(count_label.filter(|_| show_count), |d, cnt| {
                        d.child(rule_v(&t)).child(
                            row(6.).flex_none().child(text(ty::SM, t.text_secondary).tnum().child(cnt)),
                        )
                    })
                    .child(rule_v(&t))
                    .child(zoom_bar.flex_none()),
            )
            .child(canvas_pane)
            .children(self.play_batch_failed_banner(&t, window, cx))
            .children(batch_strip)
            .into_any_element()
    }

    fn stage_empty(
        &mut self,
        t: &crate::theme::Theme,
        no_models: bool,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let no_datasets = self.store.datasets.ready().is_some_and(|d| d.is_empty());
        let datasets_failed = self.store.datasets.error().is_some();
        let datasets_loading = self.store.datasets.ready().is_none() && !datasets_failed;
        let models_failed = self.store.models.error().is_some();
        let samples = self.play_sample_dataset().is_some_and(|ds_id| match self.store.images.get(&ds_id) {
            Some(Load::Ready(v)) => !super::samples::pick_val_samples(v, 1).is_empty(),
            Some(Load::Failed(_)) => false,
            _ => true,
        });
        self.sync_disabled_focus("play-pick", !(!models_failed && no_models && datasets_loading), window, cx);
        let (headline, body, label, ic, state, action) = if models_failed {
            (
                "The model list didn't load",
                "Check the connection, then try again.".into(),
                "Retry",
                "icons/refresh-cw.svg",
                BtnState::Plain,
                act(|this, _, cx| this.retry_models(cx)),
            )
        } else if no_models && datasets_failed {
            (
                "The dataset list didn't load",
                "Check the connection, then try again.".into(),
                "Retry datasets",
                "icons/refresh-cw.svg",
                BtnState::Plain,
                act(|this, _, cx| this.retry_datasets(cx)),
            )
        } else if no_models && datasets_loading {
            (
                "Train a model to start detecting",
                "The Playground runs your trained models. Start a run, then come back with an image.".into(),
                "New run",
                "icons/plus.svg",
                BtnState::Off("Loading datasets…"),
                act(|_, _, _| {}),
            )
        } else if no_models && no_datasets {
            (
                "Add a dataset to get started",
                "Then train a model on it and come back with an image.".into(),
                "Add dataset",
                "icons/plus.svg",
                BtnState::Plain,
                act(|this, w, cx| {
                    this.navigate(crate::app::Route::Datasets, w, cx);
                    this.add_dataset_folder(cx);
                }),
            )
        } else if no_models {
            (
                "Train a model to start detecting",
                "The Playground runs your trained models. Start a run, then come back with an image.".into(),
                "New run",
                "icons/plus.svg",
                BtnState::Plain,
                act(|this, w, cx| this.open_new_run(None, w, cx)),
            )
        } else {
            let sub = if samples {
                format!("{IMAGE_FORMATS} · or pick a validation image on the right")
            } else {
                IMAGE_FORMATS.into()
            };
            (
                "Drop an image to detect objects",
                sub,
                "Choose images",
                "icons/image-up.svg",
                BtnState::Plain,
                act(|this, w, cx| this.pick_image(w, cx)),
            )
        };
        let pick = self.play_btn("play-pick", label, Btn::Primary, ic, state, window, cx, action);
        let demo_batch_btn = (!no_models && !models_failed && samples).then(|| {
            let lbl =
                if self.server_mode == crate::app::ServerMode::Mock { "Demo batch" } else { "Val batch" };
            self.sec_btn(
                "play-empty-batch",
                lbl,
                "icons/images.svg",
                BtnState::Tip("Load sample validation images into the batch filmstrip".into(), None),
                window,
                cx,
                act(|this, w, cx| this.load_play_demo_batch(w, cx)),
            )
        });
        let zone =
            surface(t.bg_panel, if self.play_drop_hover { t.accent_line } else { t.line_strong }, radius::LG)
                .id("drop-zone")
                .flex_1()
                .min_w_0()
                .when(!no_models, |d| d.border_dashed())
                .flex()
                .items_center()
                .justify_center()
                .on_drag_move(cx.listener(
                    |this, _: &folo_ui::DragMoveEvent<folo_ui::ExternalPaths>, _, cx| {
                        if !this.play_drop_hover {
                            this.play_drop_hover = true;
                            cx.notify();
                        }
                    },
                ))
                .child(
                    col(16.)
                        .items_center()
                        .child(crate::app::logo(t, 40.))
                        .child(
                            col(4.)
                                .items_center()
                                .child(text(ty::LG, t.text_primary).child(headline))
                                .child(text(ty::SM, t.text_secondary).child(body)),
                        )
                        .child(wrap_row(10.).justify_center().child(pick).children(demo_batch_btn).when(
                            !no_models && !models_failed,
                            |d| {
                                d.child(
                                    row(6.)
                                        .child(text(ty::SM, t.text_tertiary).child("or press"))
                                        .child(shortcut(t, &["Ctrl", "O"])),
                                )
                            },
                        )),
                )
                .max_h(px(420.));
        let stage_w = self.play_stage_width(window);
        let batch_strip =
            self.play_batch.is_active().then(|| self.play_batch_filmstrip(t, stage_w, window, cx));
        let err_banner = self.play_batch_failed_banner(t, window, cx);
        col(10.).flex_1().min_w_0().children(batch_strip).children(err_banner).child(zone).into_any_element()
    }
}

/// Active Playground pointer drag anchor: `(origin_pointer, origin_pan)`.
pub(super) type PlayDrag = (folo_ui::Point<folo_ui::Pixels>, (f32, f32));

/// Applies a held-drag pointer move to Playground pan, clamps to the canvas bounds, and rebases
/// any clamped axis so reversing direction past a pan limit moves immediately without a dead zone.
pub(super) fn clamp_and_rebase_drag(
    (from, pan0): PlayDrag,
    pos: folo_ui::Point<folo_ui::Pixels>,
    bounds: Option<Bounds<folo_ui::Pixels>>,
    dims: (f32, f32),
    zoom: f32,
) -> ((f32, f32), PlayDrag) {
    let raw = (pan0.0 + f32::from(pos.x - from.x), pan0.1 + f32::from(pos.y - from.y));
    let next = bounds.map_or(raw, |b| crate::viz::clamp_pan(b, dims.0, dims.1, Fit::Contain, zoom, raw));
    let (cx, cy) = ((next.0 - raw.0).abs() > 1e-4, (next.1 - raw.1).abs() > 1e-4);
    let next_from = folo_ui::point(if cx { pos.x } else { from.x }, if cy { pos.y } else { from.y });
    let next_pan0 = (if cx { next.0 } else { pan0.0 }, if cy { next.1 } else { pan0.1 });
    (next, (next_from, next_pan0))
}
