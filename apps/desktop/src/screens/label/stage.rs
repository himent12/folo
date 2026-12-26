//! Interactive bounding-box canvas stage for Agent Labeling: renders working draft boxes,
//! 8 resize handles on the selected box, and live click-drag preview; supports click-to-select,
//! drag-to-move, drag-handle-to-resize, click-drag-to-draw, and wheel zoom.

use std::rc::Rc;

use folo_ui::{
    AnyElement, BorderStyle, Bounds, Context, CursorStyle, InteractiveElement, IntoElement, MouseButton,
    MouseDownEvent, MouseMoveEvent, ParentElement, ScrollWheelEvent, StatefulInteractiveElement, Styled,
    Window, canvas, div, point, px, quad, size,
};

use super::{cls_name, sm, vstack};
use crate::api::{ApiError, BBox, LabelImage, LabelImageStatus, LabelJob};
use crate::app::FoloApp;
use crate::label::{EditTool, SelectedBox, TransformKind, handle_points, hit_resize_handle};
use crate::store::ImgKind;
use crate::theme::{Theme, radius, tokens};
use crate::viz::{DrawBox, Fit, hit_box, image_rect, paint_image_with_boxes, to_image, zoom_about};

const HANDLE_HIT_RADIUS_PX: f32 = 8.0;

// Prefer the selected box on exact ties (including imported coordinates) and on ties at the
// editor's tenth-pixel precision, since moving a duplicate can change the low bits of an f32 span.
fn label_hit(boxes: &[DrawBox], selected: Option<usize>, x: f32, y: f32) -> Option<usize> {
    let hit = hit_box(boxes, x, y)?;
    let Some(index) = selected.filter(|&i| i != hit) else { return Some(hit) };
    let Some(b) = boxes.get(index) else { return Some(hit) };
    if !(b.x1 <= x && x <= b.x2 && b.y1 <= y && y <= b.y2) {
        return Some(hit);
    }
    let smallest = &boxes[hit];
    let area = |b: &DrawBox| (b.x2 - b.x1) * (b.y2 - b.y1);
    let span = |lo: f32, hi: f32| f64::from((hi * 10.).round()) - f64::from((lo * 10.).round());
    let grid_area = |b: &DrawBox| span(b.x1, b.x2) * span(b.y1, b.y2);
    let tied = area(b) == area(smallest) || grid_area(b) == grid_area(smallest);
    Some(if tied { index } else { hit })
}

impl FoloApp {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn label_stage(
        &mut self,
        t: &Theme,
        job: &LabelJob,
        active: &LabelImage,
        draft_boxes: &[BBox],
        draft_rev: &str,
        sel_box: Option<usize>,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let img = self
            .label_image_px(&job.id, &active.id, ImgKind::Full, cx)
            .or_else(|| self.label_image_px(&job.id, &active.id, ImgKind::Thumb, cx));
        const RETRY: &str = "label-retry-image";
        let failed = img.is_none() && self.label_image_failed(&job.id, &active.id, ImgKind::Full);
        if !failed && self.fh(RETRY, cx).is_focused(window) {
            self.focus_key("label-stage", window, cx);
        }
        if img.is_none() {
            self.label.stage_view.set(None);
            self.label.editor.clear_drag();
            let mut message =
                vstack(8.).size_full().items_center().justify_center().rounded(px(radius::MD)).bg(t.bg_app);
            if failed {
                let (jid, iid) = (job.id.clone(), active.id.clone());
                let retry = self.kit(window, cx).sec(
                    RETRY,
                    "Retry image",
                    Some("icons/refresh-cw.svg"),
                    move |this, w, cx| {
                        this.focus_key("label-stage", w, cx);
                        this.retry_label_pixels(&jid, &iid, cx);
                    },
                );
                message = message
                    .child(sm(t.text_primary, "Image unavailable"))
                    .child(sm(
                        t.text_secondary,
                        "Retry to edit or approve this image, or skip to the next one.",
                    ))
                    .child(retry);
            } else {
                message = message.child(sm(t.text_secondary, "Loading image…"));
            }
            return message.into_any_element();
        }
        let dims = (active.width.max(1) as f32, active.height.max(1) as f32);
        let class_filter = self.label.class_filter;
        let is_drawing = self.label.editor.drawing.is_some();
        let transform_preview = self.label.editor.preview_transform(dims.0, dims.1);
        let is_transforming = self.label.editor.transforming.is_some();
        let hover = if is_drawing || is_transforming { None } else { self.label.hover_box.or(sel_box) };
        let mut draw: Vec<DrawBox> = if self.label.show_boxes {
            draft_boxes
                .iter()
                .enumerate()
                .map(|(i, orig)| {
                    let (b, live_transform) = match transform_preview {
                        Some((ti, tb)) if ti == i => (tb, true),
                        _ => (*orig, false),
                    };
                    let name = cls_name(&job.classes, b.class);
                    let label = if live_transform {
                        format!("{name} {:.0}×{:.0}", b.x2 - b.x1, b.y2 - b.y1)
                    } else {
                        name
                    };
                    DrawBox {
                        label: Some(label.into()),
                        highlight: live_transform
                            || (!is_drawing && (sel_box == Some(i) || self.label.hover_box == Some(i))),
                        dim: is_drawing
                            || (transform_preview.is_some() && !live_transform)
                            || class_filter.is_some_and(|c| c != b.class)
                            || hover.is_some_and(|h| h != i),
                        ..DrawBox::new(b.class, b.x1, b.y1, b.x2, b.y2)
                    }
                })
                .collect()
        } else {
            Vec::new()
        };
        let draw_hit = Rc::new(draw.clone());
        let draw_hover = Rc::clone(&draw_hit);

        if let Some(prev) = self.label.editor.preview_box(dims.0, dims.1) {
            let label = format!(
                "{} {:.0}×{:.0}",
                cls_name(&job.classes, prev.class),
                prev.x2 - prev.x1,
                prev.y2 - prev.y1
            );
            draw.push(DrawBox {
                label: Some(label.into()),
                highlight: true,
                ..DrawBox::new(prev.class, prev.x1, prev.y1, prev.x2, prev.y2)
            });
        }

        let locked = active.status == LabelImageStatus::Labeling;
        let show_handles = self.label.show_boxes
            && !locked
            && !self.label.mutating
            && !is_drawing
            && self.label.editor.tool == EditTool::Select;
        let handle_box = show_handles
            .then(|| {
                transform_preview
                    .map(|(_, tb)| tb)
                    .or_else(|| sel_box.and_then(|i| draft_boxes.get(i).copied()))
            })
            .flatten();

        let (t_copy, zoom, pan, show_labels) = (*t, self.label.zoom, self.label.pan, self.label.show_labels);
        let (view_cell, view_click, view_hover, view_wheel) = (
            self.label.stage_view.clone(),
            self.label.stage_view.clone(),
            self.label.stage_view.clone(),
            self.label.stage_view.clone(),
        );
        let canvas_el = canvas(
            move |b, _, _| view_cell.set(Some(b)),
            move |b, _, window, cx| {
                paint_image_with_boxes(
                    &t_copy,
                    window,
                    cx,
                    b,
                    img.as_ref(),
                    dims,
                    &draw,
                    Fit::Contain,
                    zoom,
                    pan,
                    show_labels,
                    true,
                    0.,
                );
                if let Some(hb) = handle_box {
                    let rect = image_rect(b, dims.0, dims.1, Fit::Contain, zoom, pan);
                    let clip = b.intersect(&rect);
                    if clip.size.width > px(0.) && clip.size.height > px(0.) {
                        let halo: folo_ui::Hsla = folo_ui::rgba(tokens::CLASS_HALO).into();
                        let (half, sz) = (px(3.5), size(px(7.), px(7.)));
                        for (_, pt) in handle_points(hb, rect, dims) {
                            let r = Bounds::new(point(pt.x - half, pt.y - half), sz);
                            window.paint_quad(quad(
                                r,
                                px(1.),
                                t_copy.accent_solid,
                                px(1.),
                                halo,
                                BorderStyle::Solid,
                            ));
                        }
                    }
                }
            },
        )
        .size_full();

        let (active_id_click, draft_rev_click, n_classes) =
            (active.id.clone(), draft_rev.to_string(), job.classes.len());
        let sel_pair =
            show_handles.then(|| sel_box.and_then(|i| draft_boxes.get(i).copied().map(|b| (i, b)))).flatten();

        let cursor = match &self.label.editor.transforming {
            Some(tr) => match tr.kind {
                TransformKind::Move => CursorStyle::ClosedHand,
                TransformKind::Resize(h) => h.cursor(),
            },
            None if is_drawing || self.label.editor.tool == EditTool::Draw => CursorStyle::Crosshair,
            None if show_handles && sel_box.is_some() => self.label.editor.hover_handle.map_or(
                if self.label.editor.hover_move { CursorStyle::OpenHand } else { CursorStyle::PointingHand },
                |h| h.cursor(),
            ),
            None => CursorStyle::PointingHand,
        };

        div()
            .id("label-stage")
            .relative()
            .size_full()
            .rounded(px(radius::MD))
            .bg(t.bg_app)
            .border_1()
            .border_color(if is_drawing || is_transforming { t.accent_line } else { t.line_subtle })
            .overflow_hidden()
            .cursor(cursor)
            .on_scroll_wheel(cx.listener(move |this, ev: &ScrollWheelEvent, w, cx| {
                let Some(b) = view_wheel.get() else { return };
                let dy = f32::from(ev.delta.pixel_delta(w.line_height()).y);
                if !dy.is_finite() || dy == 0.0 || (dy < 0.0 && this.label.zoom <= 1.0 + 1e-4) {
                    return;
                }
                let new_zoom = (this.label.zoom * (1.0 + dy * 0.0025).clamp(0.5, 2.0)).clamp(1.0, 12.0);
                this.label.pan = zoom_about(b, dims, this.label.zoom, this.label.pan, ev.position, new_zoom);
                this.label.zoom = new_zoom;
                w.prevent_default();
                cx.stop_propagation();
                cx.notify();
            }))
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(move |this, ev: &MouseDownEvent, window, cx| {
                    let Some(b) = view_click.get() else { return };
                    this.focus_key("label-stage", window, cx);
                    this.label.editor.end_nudge();
                    let (ix, iy) =
                        to_image(b, dims, Fit::Contain, this.label.zoom, this.label.pan, ev.position);
                    let px_pos = (f32::from(ev.position.x), f32::from(ev.position.y));
                    let can_edit = !locked && !this.label.mutating;
                    if this.label.editor.tool == EditTool::Select {
                        if let Some((si, sb)) = sel_pair
                            && can_edit
                            && let Some(h) = hit_resize_handle(
                                sb,
                                image_rect(b, dims.0, dims.1, Fit::Contain, this.label.zoom, this.label.pan),
                                dims,
                                ev.position,
                                HANDLE_HIT_RADIUS_PX,
                            )
                        {
                            this.label.editor.begin_transform(si, (ix, iy), px_pos, TransformKind::Resize(h));
                            cx.notify();
                            return;
                        }
                        if let Some(index) = label_hit(&draw_hit, sel_box, ix, iy) {
                            this.label.selected_box = Some(SelectedBox {
                                image_id: active_id_click.clone(),
                                index,
                                revision: draft_rev_click.clone(),
                            });
                            if can_edit {
                                this.label.editor.begin_transform(
                                    index,
                                    (ix, iy),
                                    px_pos,
                                    TransformKind::Move,
                                );
                            }
                            cx.notify();
                            return;
                        }
                    }
                    if locked {
                        if this.label.editor.tool == EditTool::Select
                            && this.label.selected_box.take().is_some()
                        {
                            cx.notify();
                            return;
                        }
                        this.label.review_error = Some(ApiError::new(
                            "label_job_active",
                            "The agent is labeling this image right now.",
                        ));
                        cx.notify();
                        return;
                    }
                    if this.label.mutating || n_classes == 0 {
                        return;
                    }
                    let cls = this.label.editor.clamped_draw_class(n_classes);
                    this.label.editor.begin_draw((ix, iy), px_pos, cls);
                    cx.notify();
                }),
            )
            .on_mouse_move(cx.listener(move |this, ev: &MouseMoveEvent, _, cx| {
                if this.label.editor.drawing.is_some()
                    || this.label.editor.transforming.is_some()
                    || this.label.editor.tool == EditTool::Draw
                {
                    return;
                }
                let Some(b) = view_hover.get() else { return };
                let can_edit = !locked && !this.label.mutating;
                let (next_handle, next_move, hit) = if b.contains(&ev.position) {
                    let rect = image_rect(b, dims.0, dims.1, Fit::Contain, this.label.zoom, this.label.pan);
                    let handle = sel_pair.and_then(|(_, sb)| {
                        can_edit
                            .then(|| hit_resize_handle(sb, rect, dims, ev.position, HANDLE_HIT_RADIUS_PX))
                            .flatten()
                    });
                    let (ix, iy) =
                        to_image(b, dims, Fit::Contain, this.label.zoom, this.label.pan, ev.position);
                    let hit = label_hit(&draw_hover, sel_box, ix, iy);
                    (
                        handle,
                        can_edit && handle.is_none() && sel_pair.is_some_and(|(si, _)| hit == Some(si)),
                        hit,
                    )
                } else {
                    (None, false, None)
                };
                if (next_handle, next_move, hit)
                    != (this.label.editor.hover_handle, this.label.editor.hover_move, this.label.hover_box)
                {
                    (this.label.editor.hover_handle, this.label.editor.hover_move, this.label.hover_box) =
                        (next_handle, next_move, hit);
                    cx.notify();
                }
            }))
            .on_hover(cx.listener(|this, h: &bool, _, cx| {
                if !*h {
                    let changed = this.label.hover_box.take().is_some()
                        | this.label.editor.hover_handle.take().is_some()
                        | std::mem::take(&mut this.label.editor.hover_move);
                    if changed {
                        cx.notify();
                    }
                }
            }))
            .child(canvas_el)
            .into_any_element()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_break_ties_between_boxes_under_the_pointer() {
        let boxes = [
            DrawBox::new(0, 20.1, 20., 100.2, 100.),
            DrawBox::new(1, 32.1, 32., 112.2, 112.),
            DrawBox::new(2, 55., 55., 65., 65.),
        ];
        assert_eq!(label_hit(&boxes, Some(1), 44., 70.), Some(1));
        assert_eq!(label_hit(&boxes, Some(0), 44., 70.), Some(0));
        assert_eq!(label_hit(&boxes, Some(1), 60., 60.), Some(2));
        assert_eq!(label_hit(&boxes, Some(1), 25., 45.), Some(0));
        assert_eq!(label_hit(&boxes, Some(1), 115., 115.), None);
        assert_eq!(label_hit(&boxes, None, 44., 70.), hit_box(&boxes, 44., 70.));

        // Imported boxes can have identical spans before their endpoints are snapped.
        let imported =
            [DrawBox::new(0, 50.0625, 30., 100.1875, 90.), DrawBox::new(1, 51.125, 30., 101.25, 90.)];
        assert_eq!(label_hit(&imported, Some(1), 75., 60.), Some(1));
        assert_eq!(label_hit(&imported, None, 75., 60.), Some(0));
    }
}
