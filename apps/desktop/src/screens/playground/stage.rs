//! The stage: the image with its boxes, zoom and pan, shared interactive canvas pane, and empty/drop states.

use std::cell::Cell;
use std::rc::Rc;
use std::sync::Arc;

use folo_ui::prelude::FluentBuilder;
use folo_ui::{
    AnyElement, Bounds, Context, Div, InteractiveElement, IntoElement, MouseMoveEvent, ParentElement, Pixels,
    RenderImage, SharedString, StatefulInteractiveElement, Styled, Window, canvas, div, px,
};

use super::{
    BtnState, PlayDivExt, center_box, col, ell_sm, pick_val_samples, row, rule_v, stage_frame, surface,
    tnum_sm, toolbar_bar, wrap_row,
};
use crate::app::{FoloApp, IMAGE_FORMATS, act};
use crate::controls::Btn;
use crate::store::Load;
use crate::theme::{Theme, radius, theme, ty};
use crate::ui::*;
use crate::viz::{DrawBox, Fit, hit_box, paint_image_with_boxes, to_image};

/// Active Playground pointer drag anchor: `(origin_pointer, origin_pan)`.
pub(super) type PlayDrag = (folo_ui::Point<Pixels>, (f32, f32));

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

/// Applies a held-drag pointer move to Playground pan, clamps to the canvas bounds, and rebases
/// any clamped axis so reversing direction past a pan limit moves immediately without a dead zone.
pub(super) fn clamp_and_rebase_drag(
    (from, pan0): PlayDrag,
    pos: folo_ui::Point<Pixels>,
    bounds: Option<Bounds<Pixels>>,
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

impl FoloApp {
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
        let help = self.help_icon("play-view-help", help_tip, window, cx);
        let readout = self.zoom_readout(
            "play-fit",
            zoom,
            window,
            cx,
            act(|this, _, cx| {
                (this.play_zoom, this.play_pan, this.play_drag) = (1.0, (0., 0.), None);
                cx.notify();
            }),
        );
        let mut u = self.play_ctx(window, cx);
        let out = u.ico("play-zoom-out", "icons/zoom-out.svg", "Zoom out (−)", |a, _, cx| {
            a.play_zoom_by(1.0 / 1.4, cx)
        });
        let zin =
            u.ico("play-zoom-in", "icons/zoom-in.svg", "Zoom in (+)", |a, _, cx| a.play_zoom_by(1.4, cx));
        row(2.).child(div().pr(px(4.)).child(help)).child(out).child(readout).child(zin)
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
        // Keep the compact thumbnail rules out of the interactive A/B workspace.
        // The image renderer still separates colliding chips and prioritizes focus.
        let reveal_labels = self.play_compare.enabled;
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
                            let (p, d) = clamp_and_rebase_drag(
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
                                reveal_labels,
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

    pub(super) fn stage(
        &mut self,
        comparison: Option<&super::compare::CompareSummary>,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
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
                .child(center_box().flex_1().min_h_0().bg(t.bg_panel).child(empty_state(
                    &t,
                    icon_path,
                    title,
                    subtitle,
                    Tone::Neutral,
                )))
                .children(err_banner)
                .child(batch_strip)
                .into_any_element();
        }
        if let Some(summary) = comparison {
            return self.compare_stage(summary, window, cx);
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
                format!("{n} {noun} · {ov} {}", if ov == 1 { "override" } else { "overrides" })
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
        let file_el = self
            .disclose(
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
                    .mono()
                    .w(px(file_w.min(file_budget).ceil()))
                    .ellipsis()
                    .child(file),
            );
        stage_frame(&t)
            .child(
                toolbar_bar(&t, bar_gap)
                    .child(div().flex_none().child(icon("icons/image.svg", 14., t.text_tertiary)))
                    .child(
                        row(6.)
                            .min_w_0()
                            .flex_shrink()
                            .when_some(prefix, |d, p| {
                                d.child(ell_sm(t.text_tertiary, p).flex_shrink())
                                    .child(text(ty::SM, t.text_tertiary).flex_none().child("/"))
                            })
                            .child(file_el),
                    )
                    .when(show_size, |d| d.child(tnum_sm(t.text_tertiary, size_text).flex_none()))
                    .child(div().flex_1().min_w(px(8.)))
                    .when(show_loading, |d| {
                        d.child(text(ty::SM, t.text_tertiary).flex_none().child("Detecting…"))
                    })
                    .when_some(latency_label.filter(|_| show_latency), |d, lat| {
                        d.child(rule_v(&t)).child(tnum_sm(t.text_secondary, lat).flex_none())
                    })
                    .when_some(count_label.filter(|_| show_count), |d, cnt| {
                        d.child(rule_v(&t)).child(row(6.).flex_none().child(tnum_sm(t.text_secondary, cnt)))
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
        t: &Theme,
        no_models: bool,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let no_datasets = self.store.datasets.ready().is_some_and(|d| d.is_empty());
        let datasets_failed = self.store.datasets.error().is_some();
        let datasets_loading = self.store.datasets.ready().is_none() && !datasets_failed;
        let models_failed = self.store.models.error().is_some();
        let samples = self.play_sample_dataset().is_some_and(|ds_id| match self.store.images.get(&ds_id) {
            Some(Load::Ready(v)) => !pick_val_samples(v, 1).is_empty(),
            Some(Load::Failed(_)) => false,
            _ => true,
        });
        self.sync_disabled_focus("play-pick", !(!models_failed && no_models && datasets_loading), window, cx);
        let (headline, body, label, ic, state, action): (
            &str,
            String,
            &str,
            &str,
            BtnState,
            crate::app::Action,
        ) = if models_failed {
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
        let (pick, demo_batch_btn) = {
            let mut u = self.play_ctx(window, cx);
            let pick = u.btn("play-pick", label, Btn::Primary, ic, state, move |a, w, cx| action(a, w, cx));
            let demo = (!no_models && !models_failed && samples).then(|| {
                let lbl = if u.app.server_mode == crate::app::ServerMode::Mock {
                    "Demo batch"
                } else {
                    "Val batch"
                };
                u.sec_st(
                    "play-empty-batch",
                    lbl,
                    "icons/images.svg",
                    BtnState::Tip("Load sample validation images into the batch filmstrip".into(), None),
                    |a, w, cx| a.load_play_demo_batch(w, cx),
                )
            });
            (pick, demo)
        };
        let zone =
            surface(t.bg_panel, if self.play_drop_hover { t.accent_line } else { t.line_strong }, radius::LG)
                .id("drop-zone")
                .grow_min0()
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
        col(10.).grow_min0().children(batch_strip).children(err_banner).child(zone).into_any_element()
    }
}
