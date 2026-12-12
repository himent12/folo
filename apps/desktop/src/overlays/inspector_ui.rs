//! Image inspector chrome: top header bar, right-hand metadata/labels sidebar, and interactive stage.

use std::cell::Cell;
use std::rc::Rc;
use std::sync::Arc;

use folo_ui::prelude::FluentBuilder;
use folo_ui::{
    AnyElement, Context, InteractiveElement, IntoElement, MouseButton, MouseDownEvent, MouseMoveEvent,
    ParentElement, RenderImage, ScrollWheelEvent, SharedString, StatefulInteractiveElement, Styled, Window,
    canvas, div, px,
};

use crate::api::{ImageInfo, Label, ScoredBox};
use crate::app::{FoloApp, Route, SampleView, act};
use crate::controls::Btn;
use crate::store::ImgKind;
use crate::theme::{Theme, radius, ty};
use crate::ui::*;
use crate::viz::{DrawBox, Fit, hit_box, paint_image_with_boxes, to_image, zoom_about};

use super::{hstack, vstack};

thread_local! {
    /// Latched once an active left-button press engages drag-panning past the click deadzone.
    static STAGE_PANNED: Cell<bool> = const { Cell::new(false) };
}

pub(super) fn interrupt_stage_drag(was_dragging: bool) {
    if was_dragging {
        STAGE_PANNED.with(|p| p.set(true));
    }
}

impl FoloApp {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn inspector_header(
        &mut self,
        t: &Theme,
        ds_id: &str,
        img_id: &str,
        sample_run: Option<&str>,
        counter: String,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let insp = self.inspector.as_ref().unwrap();
        let (zoom, show_boxes, show_labels) = (insp.zoom, insp.boxes, insp.labels);
        let prev = self.icon_button(
            "insp-prev",
            "icons/chevron-left.svg",
            "Previous (←)",
            window,
            cx,
            act(|this, _, cx| this.step_inspector(-1, cx)),
        );
        let next = self.icon_button(
            "insp-next",
            "icons/chevron-right.svg",
            "Next (→)",
            window,
            cx,
            act(|this, _, cx| this.step_inspector(1, cx)),
        );
        let close = self.icon_button(
            "insp-close",
            "icons/x.svg",
            "Close (Esc)",
            window,
            cx,
            act(|this, w, cx| this.close_inspector(w, cx)),
        );
        let boxes_toggle = self
            .chip(
                "insp-boxes-toggle",
                "Boxes",
                show_boxes,
                None,
                None,
                window,
                cx,
                act(|this, _, cx| this.toggle_inspector_boxes(cx)),
            )
            .tooltip(crate::controls::tip("Toggle bounding boxes", Some("B")));
        let labels_tip = if show_boxes { "Toggle label chips" } else { "Show boxes and label chips" };
        let labels_toggle = self
            .chip(
                "insp-labels-toggle",
                "Labels",
                show_boxes && show_labels,
                None,
                None,
                window,
                cx,
                act(|this, _, cx| this.toggle_inspector_labels(cx)),
            )
            .tooltip(crate::controls::tip(labels_tip, Some("L")));
        let pg_label =
            if window.viewport_size().width < px(1060.) { "Playground" } else { "Try in Playground" };
        let pg_blocked = self.open_image_blocked();
        let (pg_ds, pg_img) = (ds_id.to_string(), img_id.to_string());
        let sample_model = sample_run.and_then(|run| self.store.run(run)).and_then(|r| r.model_id.clone());
        let mut playground_btn = self.action_button(
            "insp-playground",
            pg_label,
            Btn::Secondary,
            Some("icons/scan-eye.svg"),
            pg_blocked,
            window,
            cx,
            act(move |this, w, cx| {
                if let Some(mid) = sample_model.as_deref()
                    && this.store.model(mid).is_some()
                {
                    this.pick_play_model(mid.to_string(), cx);
                }
                this.close_inspector(w, cx);
                this.navigate(Route::Playground, w, cx);
                this.play_dataset_image(&pg_ds, &pg_img, cx);
            }),
        );
        if pg_blocked.is_none() {
            playground_btn =
                playground_btn.tooltip(crate::controls::tip("Run a model on this image in Playground", None));
        }
        if zoom <= 1.0 && self.fh("insp-fit", cx).is_focused(window) {
            self.focus_key("insp-zoom-in", window, cx);
        }
        let zoom_ctrls = hstack(2.)
            .child(self.icon_button(
                "insp-zoom-out",
                "icons/zoom-out.svg",
                "Zoom out",
                window,
                cx,
                act(|this, _, cx| this.zoom_by(1.0 / 1.4, cx)),
            ))
            .child(self.zoom_readout(
                "insp-fit",
                zoom,
                window,
                cx,
                act(|this, _, cx| {
                    this.reset_inspector_view(false);
                    cx.notify();
                }),
            ))
            .child(self.icon_button(
                "insp-zoom-in",
                "icons/zoom-in.svg",
                "Zoom in",
                window,
                cx,
                act(|this, _, cx| this.zoom_by(1.4, cx)),
            ));
        let sep = || div().w(px(1.)).h(px(16.)).bg(t.line_subtle);
        hstack(8.)
            .h(px(48.))
            .flex_none()
            .px(px(12.))
            .bg(t.bg_overlay)
            .border_b_1()
            .border_color(t.line_subtle)
            .child(prev)
            .child(next)
            .child(text(ty::SM, t.text_secondary).tnum().whitespace_nowrap().child(counter))
            .child(div().flex_1())
            .child(boxes_toggle)
            .child(labels_toggle)
            .child(sep())
            .child(playground_btn)
            .child(sep())
            .child(zoom_ctrls)
            .child(sep())
            .child(close)
            .into_any_element()
    }

    #[allow(clippy::too_many_arguments)]
    fn inspector_box_row(
        &self,
        t: &Theme,
        idx: usize,
        key: String,
        class: u32,
        coords: (f32, f32, f32, f32),
        score: Option<f32>,
        dims: (f32, f32),
        classes: &[String],
        hover: Option<usize>,
        window: &Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let hot = hover == Some(idx);
        let full_name = classes.get(class as usize).cloned().unwrap_or_default();
        let long = crate::ui::may_overflow(&full_name, ty::SM.size, 70.);
        let row = self
            .disclose(
                div().id(SharedString::from(key.clone())),
                &key,
                full_name.clone(),
                long,
                30.,
                false,
                window,
                cx,
            )
            .h(px(30.))
            .px(px(8.))
            .flex()
            .items_center()
            .gap(px(8.))
            .rounded(px(radius::SM))
            .cursor_pointer()
            .when(hot, |d| d.bg(t.bg_active).child(crate::ui::select_bar(t)))
            .hover(|s| s.bg(t.bg_hover))
            .active(|s| s.bg(t.bg_active))
            .on_hover(cx.listener(move |this, h: &bool, _, cx| {
                if let Some(insp) = this.inspector.as_mut() {
                    if *h {
                        insp.hover_from_stage = false;
                        if insp.hover_box != Some(idx) {
                            insp.hover_box = Some(idx);
                            cx.notify();
                        }
                    } else if !insp.hover_from_stage && insp.hover_box == Some(idx) {
                        insp.hover_box = None;
                        cx.notify();
                    }
                }
            }))
            .child(crate::ui::class_swatch(t, class, 8.))
            .child(text(ty::SM, t.text_primary).w(px(70.)).ellipsis().child(full_name))
            .when_some(score, |d, s| {
                d.child(text(ty::SM, t.text_primary).tnum().w(px(32.)).child(format!("{s:.2}")))
            })
            .child(
                text(ty::SM, if hot { t.text_secondary } else { t.text_tertiary })
                    .tnum()
                    .flex_1()
                    .text_right()
                    .child(format!(
                        "{:.0}, {:.0} · {:.0}×{:.0}",
                        coords.0,
                        coords.1,
                        coords.2 - coords.0,
                        coords.3 - coords.1
                    )),
            );
        self.bind(
            row,
            &key,
            radius::SM,
            window,
            cx,
            act(move |this, _, cx| this.focus_inspector_box(idx, dims, coords, cx)),
        )
        .into_any_element()
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn inspector_sidebar(
        &self,
        t: &Theme,
        meta: &ImageInfo,
        dims: (f32, f32),
        classes: &[String],
        show_truth: bool,
        preds: Option<&[ScoredBox]>,
        sample_view: Option<SampleView>,
        conf: f32,
        sample_line: Option<(String, String)>,
        hover: Option<usize>,
        window: &Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let n_labels = if show_truth { meta.boxes.len() } else { 0 };
        let mut box_order: Vec<(usize, &crate::api::BBox)> =
            if show_truth { meta.boxes.iter().enumerate().collect() } else { Vec::new() };
        box_order.sort_by(|(_, a), (_, b)| {
            let area = |x: &crate::api::BBox| (x.x2 - x.x1) * (x.y2 - x.y1);
            a.class.cmp(&b.class).then(area(b).total_cmp(&area(a)))
        });
        let insp_chrome = self.scroll_chrome(self.insp_list_scroll.clone(), t.bg_overlay, 0., 0., cx);
        let mut box_rows: Vec<AnyElement> = box_order
            .into_iter()
            .map(|(i, b)| {
                self.inspector_box_row(
                    t,
                    i,
                    format!("insp-box-{i}"),
                    b.class,
                    (b.x1, b.y1, b.x2, b.y2),
                    None,
                    dims,
                    classes,
                    hover,
                    window,
                    cx,
                )
            })
            .collect();
        let empty_note = |msg: SharedString| {
            div().p(px(8.)).child(text(ty::SM, t.text_tertiary).child(msg)).into_any_element()
        };
        let section_hdr = |pad_x: f32, title: &'static str, meta: &'static str| {
            div()
                .px(px(pad_x))
                .pt(px(12.))
                .pb(px(4.))
                .flex()
                .justify_between()
                .child(overline(t, title))
                .child(text(ty::SM, t.text_tertiary).child(meta))
        };
        if let Some(ps) = preds {
            if show_truth {
                if meta.boxes.is_empty() {
                    box_rows.push(empty_note("No labels: a background image.".into()));
                }
                box_rows.push(section_hdr(8., "Predictions", "score · x, y · w×h").into_any_element());
            }
            if ps.is_empty() {
                box_rows.push(empty_note(format!("No predictions ≥ {conf:.2}.").into()));
            }
            for (j, p) in ps.iter().enumerate() {
                box_rows.push(self.inspector_box_row(
                    t,
                    n_labels + j,
                    format!("insp-pred-{j}"),
                    p.class,
                    (p.x1, p.y1, p.x2, p.y2),
                    Some(p.score),
                    dims,
                    classes,
                    hover,
                    window,
                    cx,
                ));
            }
        }
        let sample_view_seg = sample_view.map(|view| {
            let views = [SampleView::Both, SampleView::Predictions, SampleView::Truth];
            let sel = views.iter().position(|v| *v == view).unwrap_or(0);
            self.segmented_fill(
                "insp-sample-view",
                &["Both", "Predicted", "Truth"],
                sel,
                window,
                cx,
                Rc::new(move |this, i, _, cx| {
                    if let Some(insp) = this.inspector.as_mut()
                        && let Some((run, _)) = insp.sample.clone()
                    {
                        insp.sample = Some((run, views[i.min(views.len() - 1)]));
                        (insp.hover_box, insp.hover_from_stage, insp.focused_box) = (None, false, None);
                        cx.notify();
                    }
                }),
            )
        });
        div()
            .w(px(300.))
            .flex_none()
            .flex()
            .flex_col()
            .bg(t.bg_overlay)
            .border_l_1()
            .border_color(t.line_subtle)
            .child(
                vstack(10.)
                    .p(px(16.))
                    .border_b_1()
                    .border_color(t.line_subtle)
                    .child({
                        let long = meta.file.chars().count() as f32 * 0.6 * ty::BASE.size > 268.;
                        self.disclose(
                            div().id("insp-file"),
                            "insp-file",
                            meta.file.clone(),
                            long,
                            24.,
                            true,
                            window,
                            cx,
                        )
                        .child(
                            text(ty::BASE, t.text_primary)
                                .font_family(crate::theme::MONO)
                                .ellipsis()
                                .child(meta.file.clone()),
                        )
                    })
                    .child(
                        div()
                            .flex()
                            .flex_wrap()
                            .gap(px(6.))
                            .child(badge(t, meta.split.label(), Tone::Neutral))
                            .child(badge(t, format!("{} × {}", meta.width, meta.height), Tone::Neutral))
                            .when(show_truth, |d| {
                                let label = if preds.is_some() {
                                    counted(meta.boxes.len() as u64, "label", "labels")
                                } else {
                                    counted(meta.boxes.len() as u64, "box", "boxes")
                                };
                                d.child(badge(t, label, Tone::Neutral))
                            })
                            .when_some(preds.map(<[ScoredBox]>::len), |d, m| {
                                d.child(badge(
                                    t,
                                    counted(m as u64, "prediction", "predictions"),
                                    Tone::Neutral,
                                ))
                            }),
                    )
                    .when_some(sample_line, |d, (run, how)| {
                        d.child(
                            vstack(6.)
                                .child(text(ty::SM, t.text_secondary).ellipsis().child(run))
                                .children(sample_view_seg)
                                .child(text(ty::SM, t.text_tertiary).whitespace_normal().child(how)),
                        )
                    }),
            )
            .child(section_hdr(
                16.,
                if show_truth { "Labels" } else { "Predictions" },
                if show_truth { "top-left x, y · w×h (px)" } else { "score · x, y · w×h" },
            ))
            .child(
                div()
                    .relative()
                    .flex_shrink()
                    .min_h_0()
                    .flex()
                    .flex_col()
                    .child(
                        div()
                            .id("insp-boxes")
                            .flex_shrink()
                            .min_h_0()
                            .overflow_y_scroll()
                            .track_scroll(&self.insp_list_scroll)
                            .px(px(8.))
                            .children(box_rows)
                            .when(show_truth && preds.is_none() && meta.boxes.is_empty(), |d| {
                                d.child(empty_note("No labels: a background image.".into()))
                            }),
                    )
                    .children(insp_chrome),
            )
            .when(window.viewport_size().height < px(748.), |d| {
                let expanded = self.inspector.as_ref().is_some_and(|i| i.shortcuts_open);
                d.child(
                    div()
                        .flex()
                        .flex_none()
                        .px(px(12.))
                        .py(px(8.))
                        .border_t_1()
                        .border_color(t.line_subtle)
                        .child(self.button(
                            "insp-keys",
                            if expanded { "Hide shortcuts" } else { "Show shortcuts" },
                            Btn::Secondary,
                            Some("icons/keyboard.svg"),
                            window,
                            cx,
                            act(|this, _, cx| {
                                if let Some(i) = this.inspector.as_mut() {
                                    i.shortcuts_open = !i.shortcuts_open;
                                }
                                cx.notify();
                            }),
                        )),
                )
            })
            .when(
                window.viewport_size().height >= px(748.)
                    || self.inspector.as_ref().is_some_and(|i| i.shortcuts_open),
                |d| d.child(inspector_key_hints(t)),
            )
            .into_any_element()
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn inspector_stage(
        &mut self,
        t: &Theme,
        ds_id: &str,
        img_id: &str,
        img: Option<Arc<RenderImage>>,
        dims: (f32, f32),
        boxes: &[DrawBox],
        window: &Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let insp = self.inspector.as_ref().unwrap();
        let (zoom, pan, show_boxes, show_labels, hovering_stage_box) =
            (insp.zoom, insp.pan, insp.boxes, insp.labels, insp.hover_from_stage);
        let full_failed = self.image_failed(ds_id, img_id, ImgKind::Full);
        let thumb_failed = img.is_some() && self.image_failed(ds_id, img_id, ImgKind::Thumb);
        let unavailable = (full_failed || thumb_failed).then(|| {
            let (ds, id) = (ds_id.to_string(), img_id.to_string());
            let retry = self.button(
                "insp-retry-image",
                "Retry",
                Btn::Secondary,
                Some("icons/refresh-cw.svg"),
                window,
                cx,
                act(move |this, _, cx| this.retry_failed_image(&ds, &id, cx)),
            );
            let msg = if !full_failed {
                "Thumbnail unavailable: the grid can't show it"
            } else if img.is_some() {
                "Full-size image unavailable: showing the thumbnail"
            } else {
                "Image unavailable"
            };
            div().absolute().bottom(px(40.)).left_0().right_0().flex().justify_center().child(
                hstack(12.)
                    .px(px(12.))
                    .py(px(8.))
                    .rounded(px(radius::MD))
                    .bg(t.bg_overlay)
                    .child(text(ty::SM, t.text_secondary).child(msg))
                    .child(retry),
            )
        });
        let bounds_cell = self.insp_view.clone();
        if let (Some(b), Some(i)) = (bounds_cell.get(), self.inspector.as_mut()) {
            i.pan = crate::viz::clamp_pan(b, dims.0, dims.1, Fit::Contain, i.zoom, i.pan);
        }
        let (paint_cell, wheel_cell, up_cell) =
            (bounds_cell.clone(), bounds_cell.clone(), bounds_cell.clone());
        let paint_boxes = Rc::new(if show_boxes { boxes.to_vec() } else { Vec::new() });
        let (hit_boxes, up_boxes) = (paint_boxes.clone(), paint_boxes.clone());
        let stage_hit = move |b: folo_ui::Bounds<folo_ui::Pixels>,
                              insp: &crate::app::Inspector,
                              boxes: &[DrawBox],
                              pos: folo_ui::Point<folo_ui::Pixels>| {
            (insp.boxes && b.contains(&pos)).then(|| {
                let (x, y) = to_image(b, dims, Fit::Contain, insp.zoom, insp.pan, pos);
                hit_box(boxes, x, y)
            })?
        };
        let tt = *t;
        div()
            .id("insp-stage")
            .relative()
            .flex_1()
            .min_w_0()
            .bg(t.bg_inset)
            .cursor(if zoom > 1.0 {
                folo_ui::CursorStyle::OpenHand
            } else if hovering_stage_box {
                folo_ui::CursorStyle::PointingHand
            } else {
                folo_ui::CursorStyle::Arrow
            })
            .on_scroll_wheel(cx.listener(move |this, ev: &ScrollWheelEvent, w, cx| {
                let (Some(b), Some(insp)) = (wheel_cell.get(), this.inspector.as_mut()) else { return };
                let dy = f32::from(ev.delta.pixel_delta(w.line_height()).y);
                let new_zoom = (insp.zoom * (1.0 + dy * 0.0025).clamp(0.5, 2.0)).clamp(1.0, 12.0);
                insp.pan = zoom_about(b, dims, insp.zoom, insp.pan, ev.position, new_zoom);
                insp.zoom = new_zoom;
                let was_dragging = insp.drag_from.take().is_some();
                insp.focused_box = None;
                interrupt_stage_drag(was_dragging);
                w.prevent_default();
                cx.stop_propagation();
                cx.notify();
            }))
            .on_hover(cx.listener(|this, h: &bool, _, cx| {
                if !*h
                    && let Some(insp) = this.inspector.as_mut()
                    && insp.hover_from_stage
                {
                    insp.hover_from_stage = false;
                    if insp.hover_box.take().is_some() {
                        cx.notify();
                    }
                }
            }))
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(move |this, ev: &MouseDownEvent, _, cx| {
                    STAGE_PANNED.with(|p| p.set(false));
                    if let Some(insp) = this.inspector.as_mut() {
                        insp.drag_from = Some((ev.position, insp.pan));
                        cx.notify();
                    }
                }),
            )
            .on_mouse_up(
                MouseButton::Left,
                cx.listener(|this, _, _, cx| {
                    if let Some(insp) = this.inspector.as_mut() {
                        insp.drag_from = None;
                        cx.notify();
                    }
                }),
            )
            .on_mouse_up_out(
                MouseButton::Left,
                cx.listener(|this, _, _, cx| {
                    STAGE_PANNED.with(|p| p.set(false));
                    if let Some(insp) = this.inspector.as_mut()
                        && insp.drag_from.take().is_some()
                    {
                        cx.notify();
                    }
                }),
            )
            .on_click(cx.listener(move |this, ev: &folo_ui::ClickEvent, _, cx| {
                let folo_ui::ClickEvent::Mouse(m) = ev else { return };
                let panned = STAGE_PANNED.with(|p| p.replace(false));
                let (dx, dy) = (
                    f32::from(m.up.position.x - m.down.position.x),
                    f32::from(m.up.position.y - m.down.position.y),
                );
                if panned || dx * dx + dy * dy > 16.0 {
                    return;
                }
                let hit = this.inspector.as_ref().and_then(|insp| {
                    let b = up_cell.get()?;
                    let idx = stage_hit(b, insp, &up_boxes, m.up.position)?;
                    let bx = &up_boxes[idx];
                    Some((idx, (bx.x1, bx.y1, bx.x2, bx.y2), b))
                });
                if let Some((idx, coords, b)) = hit {
                    this.focus_inspector_box(idx, dims, coords, cx);
                    if let Some(insp) = this.inspector.as_mut() {
                        let next_hit = stage_hit(b, insp, &up_boxes, m.up.position);
                        (insp.hover_box, insp.hover_from_stage) = (next_hit, next_hit.is_some());
                    }
                }
            }))
            .on_mouse_move(cx.listener(move |this, ev: &MouseMoveEvent, _, cx| {
                let Some(insp) = this.inspector.as_mut() else { return };
                if insp.drag_from.is_some() && ev.pressed_button != Some(MouseButton::Left) {
                    insp.drag_from = None;
                    cx.notify();
                }
                if let Some((from, pan0)) = insp.drag_from {
                    if insp.zoom > 1.0 {
                        let (dx, dy) = (f32::from(ev.position.x - from.x), f32::from(ev.position.y - from.y));
                        if STAGE_PANNED.with(Cell::get)
                            || dx * dx + dy * dy > 16.0
                            || (insp.pan.0 - pan0.0).abs() > 0.5
                            || (insp.pan.1 - pan0.1).abs() > 0.5
                        {
                            STAGE_PANNED.with(|p| p.set(true));
                            (insp.pan, insp.focused_box) = ((pan0.0 + dx, pan0.1 + dy), None);
                            cx.notify();
                        }
                    }
                    return;
                }
                if !insp.boxes {
                    if insp.hover_from_stage && insp.hover_box.take().is_some() {
                        insp.hover_from_stage = false;
                        cx.notify();
                    }
                    return;
                }
                let Some(b) = bounds_cell.get() else { return };
                let hit = stage_hit(b, insp, &hit_boxes, ev.position);
                if hit != insp.hover_box || insp.hover_from_stage != hit.is_some() {
                    (insp.hover_box, insp.hover_from_stage, this.kb) = (hit, hit.is_some(), false);
                    cx.notify();
                }
            }))
            .child(
                canvas(
                    |_, _, _| (),
                    move |b, _, window, cx| {
                        let (pad_x, pad_y) =
                            ((b.size.width / 2.).min(px(24.)), (b.size.height / 2.).min(px(24.)));
                        let inner = folo_ui::Bounds::new(
                            b.origin + folo_ui::point(pad_x, pad_y),
                            b.size - folo_ui::size(pad_x * 2., pad_y * 2.),
                        );
                        paint_cell.set(Some(inner));
                        window.with_content_mask(Some(folo_ui::ContentMask { bounds: b }), |window| {
                            paint_image_with_boxes(
                                &tt,
                                window,
                                cx,
                                inner,
                                img.as_ref(),
                                dims,
                                &paint_boxes,
                                Fit::Contain,
                                zoom,
                                pan,
                                show_labels,
                                false,
                                0.,
                            );
                        });
                    },
                )
                .size_full(),
            )
            .children(unavailable)
            .into_any_element()
    }
}

fn inspector_key_hints(t: &Theme) -> AnyElement {
    let rows: [(AnyElement, &'static str); 6] = [
        (
            vstack(4.)
                .child(shortcut(t, &["←", "→"]))
                .child(shortcut(t, &["PgUp", "PgDn"]))
                .into_any_element(),
            "previous / next",
        ),
        (
            div()
                .flex()
                .gap(px(4.))
                .child(kbd(t, "Scroll"))
                .child(shortcut(t, &["+", "−"]))
                .into_any_element(),
            "zoom",
        ),
        (kbd(t, "0").into_any_element(), "fit"),
        (shortcut(t, &["B", "L"]).into_any_element(), "boxes / labels"),
        (kbd(t, "Click").into_any_element(), "zoom to label (again to fit)"),
        (kbd(t, "Drag").into_any_element(), "pan (arrows too, when zoomed)"),
    ];
    vstack(6.)
        .p(px(12.))
        .border_t_1()
        .border_color(t.line_subtle)
        .children(rows.into_iter().map(|(keys, what)| {
            div()
                .flex()
                .items_center()
                .child(div().w(px(96.)).flex_none().flex().flex_wrap().items_center().gap(px(4.)).child(keys))
                .child(text(ty::SM, t.text_tertiary).flex_1().min_w_0().whitespace_normal().child(what))
        }))
        .into_any_element()
}
