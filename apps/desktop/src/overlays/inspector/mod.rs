//! The image inspector over a dataset grid: image with labels (and run predictions),
//! zoom/pan, box/label toggles, click-to-zoom labels, Playground handoff, and stepping.

mod header;
mod sidebar;
mod stage;

use folo_ui::{
    AnyElement, Bounds, Context, InteractiveElement, IntoElement, KeyDownEvent, ParentElement, Pixels,
    Styled, Window, div, px,
};

use crate::app::{FoloApp, SampleView, act};
use crate::store::ImgKind;
use crate::theme::{radius, theme, ty};
use crate::ui::*;
use crate::viz::{DrawBox, Fit};

use super::{fill_layer, hstack, overlay_panel};

/// Computes `(zoom, pan)` to center and frame `box_xyxy` inside `bounds` (~45% fit, clamped `1.5×..=8×`).
pub fn focus_box_transform(
    bounds: Bounds<Pixels>,
    (w, h): (f32, f32),
    (x1, y1, x2, y2): (f32, f32, f32, f32),
) -> (f32, (f32, f32)) {
    let (bw, bh) = (f32::from(bounds.size.width), f32::from(bounds.size.height));
    if !w.is_finite() || !h.is_finite() || w <= 0. || h <= 0. || bw <= 0. || bh <= 0. {
        return (1.0, (0., 0.));
    }
    let (bx1, bx2) = (x1.min(x2).clamp(0., w), x1.max(x2).clamp(0., w));
    let (by1, by2) = (y1.min(y2).clamp(0., h), y1.max(y2).clamp(0., h));
    let base_s = (bw / w).min(bh / h);
    if !base_s.is_finite() || base_s <= 0. {
        return (1.0, (0., 0.));
    }
    let zoom = ((bw * 0.45) / ((bx2 - bx1).max(1.) * base_s))
        .min((bh * 0.45) / ((by2 - by1).max(1.) * base_s))
        .clamp(1.5, 8.0);
    let s = base_s * zoom;
    let raw = ((w - bx1 - bx2) * 0.5 * s, (h - by1 - by2) * 0.5 * s);
    (zoom, crate::viz::clamp_pan(bounds, w, h, Fit::Contain, zoom, raw))
}

impl FoloApp {
    pub(super) fn reset_inspector_view(&mut self, clear_hover: bool) {
        let mut was_dragging = false;
        if let Some(i) = self.inspector.as_mut() {
            i.zoom = 1.0;
            i.pan = (0., 0.);
            was_dragging = i.drag_from.take().is_some();
            i.focused_box = None;
            if clear_hover {
                i.hover_box = None;
                i.hover_from_stage = false;
            }
        }
        stage::interrupt_stage_drag(was_dragging);
    }

    fn land_inspector(&mut self, cx: &mut Context<Self>) {
        if let Some(i) = self.inspector.as_ref()
            && i.want.is_none()
            && let Some((image, class, empty, query, sort, len)) = &i.shown
        {
            let cur_len = self.store.images.get(&i.dataset).and_then(|l| l.ready()).map_or(0, Vec::len);
            if (*class, *empty, query.as_str(), *sort, *len)
                != (
                    self.class_filter(&i.dataset),
                    self.empty_only(&i.dataset),
                    self.img_query(&i.dataset),
                    self.img_sort(&i.dataset),
                    cur_len,
                )
            {
                let image = image.clone();
                let i = self.inspector.as_mut().unwrap();
                i.want = Some(image);
                i.shown = None;
            }
        }
        let Some((ds, want)) =
            self.inspector.as_ref().and_then(|i| Some((i.dataset.clone(), i.want.clone()?)))
        else {
            return;
        };
        let Some(all) = self.store.images.get(&ds).and_then(|l| l.ready()) else { return };
        let in_all = all.iter().position(|m| m.id == want);
        let shown = self.filtered_indices(&ds).iter().position(|&i| all[i].id == want);
        let index = match (shown, in_all) {
            (Some(i), _) => i,
            (None, Some(i)) => {
                self.ds_split = None;
                self.ds_class.take_if(|(of, _)| *of == ds);
                if self.empty_only(&ds) {
                    self.ds_empty_of = None;
                }
                if self.ds_img_dataset.as_deref() == Some(ds.as_str()) && !self.ds_img_query.is_empty() {
                    self.ds_img_query.clear();
                    self.ds_img_search.update(cx, |inp, cx| inp.set_text("", cx));
                }
                self.filtered_indices(&ds).iter().position(|&raw| raw == i).unwrap_or(i)
            }
            (None, None) if self.images_pending(&ds) || self.failed_image_page(&ds).is_some() => return,
            (None, None) => 0,
        };
        if let Some(i) = self.inspector.as_mut() {
            i.index = index;
            i.want = None;
        }
    }

    pub(super) fn inspector_view(
        &mut self,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> Option<AnyElement> {
        let t = theme(cx);
        self.land_inspector(cx);
        let insp = self.inspector.as_ref()?;
        let ds_id = insp.dataset.clone();
        let n = self.filtered_indices(&ds_id).len();
        if n == 0 || insp.want.is_some() {
            return self.inspector_waiting(&t, &ds_id, window, cx);
        }
        let index = insp.index.min(n - 1);
        let (hover, focused_box, sample_ctx, sample_snap) =
            (insp.hover_box, insp.focused_box, insp.sample.clone(), insp.sample_snapshot.clone());
        let meta = self.filtered_image(&ds_id, index)?.clone();
        let shown_key = (
            meta.id.clone(),
            self.class_filter(&ds_id),
            self.empty_only(&ds_id),
            self.img_query(&ds_id).to_string(),
            self.img_sort(&ds_id),
            self.store.images.get(&ds_id).and_then(|l| l.ready()).map_or(0, Vec::len),
        );
        if let Some(i) = self.inspector.as_mut() {
            i.shown = Some(shown_key);
        }
        let sample_set = match sample_snap {
            Some(snap) => Some((snap.epoch, snap.conf, snap.samples)),
            None => sample_ctx.as_ref().and_then(|(run, _)| {
                let s = self.store.samples.get(run)?.ready()?;
                Some((s.epoch, self.sample_conf, s.samples.clone()))
            }),
        };
        let sample_preds = sample_set.as_ref().and_then(|(epoch, _, samples)| {
            let smp = samples.iter().find(|x| x.image_id == meta.id)?;
            Some((*epoch, smp.pred.clone(), smp.truth.clone()))
        });
        let sample_view = sample_ctx.as_ref().map(|(_, v)| *v);
        let has_sample = sample_preds.is_some();
        let show_truth = !has_sample || sample_view != Some(SampleView::Predictions);
        let show_preds = has_sample && sample_view != Some(SampleView::Truth);
        let conf = sample_set.as_ref().map_or(self.sample_conf, |(_, c, _)| *c);
        let preds: Option<Vec<crate::api::ScoredBox>> = sample_preds
            .as_ref()
            .filter(|_| show_preds)
            .map(|(_, ps, _)| ps.iter().filter(|p| p.score >= conf).cloned().collect());
        let truth_boxes: &[crate::api::BBox] = if !show_truth {
            &[]
        } else {
            sample_preds.as_ref().map_or(meta.boxes.as_slice(), |(_, _, truth)| truth.as_slice())
        };
        let n_labels = truth_boxes.len();
        let focused =
            (0..n_labels).find(|i| self.fh(format!("insp-box-{i}"), cx).is_focused(window)).or_else(|| {
                (0..preds.as_ref().map_or(0, Vec::len))
                    .find(|j| self.fh(format!("insp-pred-{j}"), cx).is_focused(window))
                    .map(|j| n_labels + j)
            });
        let hover = if self.kb { focused.or(hover) } else { hover.or(focused) }.or(focused_box);
        let classes = self
            .store
            .dataset
            .get(&ds_id)
            .and_then(|l| l.ready())
            .or_else(|| self.store.dataset_summary(&ds_id))
            .map(|d| d.classes.clone())
            .unwrap_or_default();
        let img = self
            .image(&ds_id, &meta.id, ImgKind::Full, cx)
            .or_else(|| self.image(&ds_id, &meta.id, ImgKind::Thumb, cx));
        let dims = (meta.width as f32, meta.height as f32);
        let make_box = |idx: usize, class: u32, (x1, y1, x2, y2), score: Option<f32>, truth: bool| DrawBox {
            label: classes.get(class as usize).cloned().map(Into::into),
            score,
            highlight: hover == Some(idx),
            dim: hover.is_some_and(|h| h != idx),
            truth,
            ..DrawBox::new(class, x1, y1, x2, y2)
        };
        let mut boxes: Vec<DrawBox> = truth_boxes
            .iter()
            .enumerate()
            .map(|(i, b)| {
                make_box(i, b.class, (b.x1, b.y1, b.x2, b.y2), None, preds.is_some() && hover != Some(i))
            })
            .collect();
        if let Some(ps) = &preds {
            boxes.extend(ps.iter().enumerate().map(|(j, p)| {
                make_box(n_labels + j, p.class, (p.x1, p.y1, p.x2, p.y2), Some(p.score), false)
            }));
        }
        let sample_line = sample_ctx.as_ref().map(|(run, view)| {
            let name = self.store.run(run).map_or_else(|| run.clone(), |r| r.name.clone());
            match (&sample_preds, view) {
                (Some((epoch, _, _)), SampleView::Both) => (
                    format!("{name} · epoch {epoch}"),
                    format!("Predictions ≥ {conf:.2} solid · labels dashed"),
                ),
                (Some((epoch, _, _)), SampleView::Predictions) => {
                    (format!("{name} · epoch {epoch}"), format!("Predictions ≥ {conf:.2} only"))
                }
                (Some((epoch, _, _)), SampleView::Truth) => {
                    (format!("{name} · epoch {epoch}"), "Ground-truth labels only".to_string())
                }
                (None, _) => (name, "Not one of this run's samples: labels only".to_string()),
            }
        });
        let stage = self.inspector_stage(&t, &ds_id, &meta.id, img, dims, &boxes, window, cx);
        let side_meta = if has_sample {
            crate::api::ImageInfo { boxes: truth_boxes.to_vec(), ..meta.clone() }
        } else {
            meta.clone()
        };
        let side = self.inspector_sidebar(
            &t,
            &side_meta,
            dims,
            &classes,
            show_truth,
            preds.as_deref(),
            sample_view.filter(|_| has_sample),
            conf,
            sample_line,
            hover,
            window,
            cx,
        );
        let counter = match sample_set.as_ref().and_then(|(epoch, _, samples)| {
            Some((samples.iter().position(|x| x.image_id == meta.id)?, samples.len(), *epoch))
        }) {
            Some((at, len, epoch)) => format!("Sample {} of {len} · epoch {epoch}", at + 1),
            None => format!("{} of {}", int(index as u64 + 1), int(n as u64)),
        };
        let header = self.inspector_header(
            &t,
            &ds_id,
            &meta.id,
            sample_ctx.as_ref().map(|(run, _)| run.as_str()),
            counter,
            window,
            cx,
        );
        Some(crate::ui::appear(
            fill_layer()
                .child(self.scrim(
                    &t,
                    "insp-scrim",
                    window,
                    cx,
                    act(|this, w, cx| this.close_inspector(w, cx)),
                ))
                .child(
                    div()
                        .id("inspector")
                        .track_focus(&self.inspector_focus)
                        .absolute()
                        .top(px(24.))
                        .left(px(24.))
                        .right(px(24.))
                        .bottom(px(24.))
                        .occlude()
                        .capture_any_mouse_down(Self::guard_presses(cx))
                        .flex()
                        .flex_col()
                        .rounded(px(radius::XL))
                        .border_1()
                        .border_color(t.line_default)
                        .shadow(t.shadow_lg())
                        .overflow_hidden()
                        .on_key_down(cx.listener(|this, ev: &KeyDownEvent, _, cx| {
                            this.inspector_key_down(ev, cx);
                        }))
                        .child(self.inspector_focus_guard())
                        .child(header)
                        .child(div().flex_1().min_h_0().flex().child(stage).child(side)),
                ),
            "inspector-in",
        ))
    }

    fn inspector_focus_guard(&self) -> AnyElement {
        let insp_focus = self.inspector_focus.clone();
        folo_ui::canvas(
            |_, _, _| {},
            move |_, _, window, cx| {
                if window.focused(cx).is_none_or(|f| !window.is_focus_mounted(&f)) {
                    window.focus(&insp_focus);
                }
            },
        )
        .absolute()
        .into_any_element()
    }

    fn inspector_waiting_root(&self, cx: &mut Context<Self>) -> folo_ui::Stateful<folo_ui::Div> {
        fill_layer()
            .id("inspector")
            .track_focus(&self.inspector_focus)
            .on_key_down(cx.listener(|this, ev: &KeyDownEvent, _, cx| {
                this.inspector_key_down(ev, cx);
            }))
            .child(self.inspector_focus_guard())
    }

    fn inspector_waiting(
        &mut self,
        t: &crate::theme::Theme,
        ds_id: &str,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> Option<AnyElement> {
        let close_act = act(|this, w, cx| this.close_inspector(w, cx));
        if let Some(failed) = self.failed_image_page(ds_id).cloned() {
            let retry_id = ds_id.to_string();
            let msg = format!(
                "Couldn't load remaining images from offset {}: {}",
                int(failed.offset as u64),
                failed.error.message
            );
            let retry = self.button(
                "insp-page-retry",
                "Retry",
                crate::controls::Btn::Primary,
                Some("icons/refresh-cw.svg"),
                window,
                cx,
                act(move |this, _, cx| this.retry_failed_image_page(&retry_id, cx)),
            );
            let close = self.button(
                "insp-page-close",
                "Close",
                crate::controls::Btn::Secondary,
                None,
                window,
                cx,
                close_act.clone(),
            );
            let card = overlay_panel(t, "insp-page-error")
                .w(px(420.))
                .p(px(20.))
                .capture_any_mouse_down(Self::guard_presses(cx))
                .gap(px(12.))
                .child(
                    hstack(8.)
                        .child(icon("icons/circle-alert.svg", 16., t.warning_text))
                        .child(text(ty::MD, t.text_primary).child("Couldn't open this image")),
                )
                .child(text(ty::SM, t.text_secondary).whitespace_normal().child(msg))
                .child(div().flex().justify_end().gap(px(8.)).child(close).child(retry));
            return Some(
                self.inspector_waiting_root(cx)
                    .child(self.scrim(t, "insp-scrim", window, cx, close_act))
                    .child(fill_layer().flex().items_center().justify_center().child(card))
                    .into_any_element(),
            );
        }
        if self.store.images.get(ds_id).is_some_and(|l| !l.is_loading()) && !self.images_pending(ds_id) {
            self.close_inspector(window, cx);
            return None;
        }
        Some(
            self.inspector_waiting_root(cx)
                .child(self.scrim(t, "insp-scrim", window, cx, close_act))
                .into_any_element(),
        )
    }

    fn inspector_key_down(&mut self, ev: &KeyDownEvent, cx: &mut Context<Self>) {
        let mods = &ev.keystroke.modifiers;
        if mods.control || mods.alt || mods.platform {
            return;
        }
        let zoomed = self.inspector.as_ref().is_some_and(|i| i.zoom > 1.0);
        let d = if mods.shift { 128. } else { 32. };
        let pan = |this: &mut Self, dx: f32, dy: f32| {
            let dims = this
                .inspector
                .as_ref()
                .and_then(|i| this.filtered_image(&i.dataset, i.index))
                .map(|m| (m.width as f32, m.height as f32));
            let view = this.insp_view.get();
            let mut was_dragging = false;
            if let Some(i) = this.inspector.as_mut() {
                let next = (i.pan.0 + dx, i.pan.1 + dy);
                i.pan = match (view, dims) {
                    (Some(b), Some((w, h))) => crate::viz::clamp_pan(b, w, h, Fit::Contain, i.zoom, next),
                    _ => next,
                };
                was_dragging = i.drag_from.take().is_some();
                i.focused_box = None;
            }
            stage::interrupt_stage_drag(was_dragging);
        };
        match ev.keystroke.key.as_str() {
            "left" if zoomed => pan(self, d, 0.),
            "right" if zoomed => pan(self, -d, 0.),
            "up" if zoomed => pan(self, 0., d),
            "down" if zoomed => pan(self, 0., -d),
            "left" | "pageup" => self.step_inspector(-1, cx),
            "right" | "pagedown" => self.step_inspector(1, cx),
            "+" | "=" => self.zoom_by(1.4, cx),
            "-" => self.zoom_by(1.0 / 1.4, cx),
            "0" => self.reset_inspector_view(false),
            k if k.eq_ignore_ascii_case("b") => self.toggle_inspector_boxes(cx),
            k if k.eq_ignore_ascii_case("l") => self.toggle_inspector_labels(cx),
            _ => return,
        }
        cx.stop_propagation();
        cx.notify();
    }

    /// Toggles bounding box overlays in the inspector (`B`).
    pub fn toggle_inspector_boxes(&mut self, cx: &mut Context<Self>) {
        if let Some(i) = self.inspector.as_mut() {
            i.boxes = !i.boxes;
            if !i.boxes {
                i.hover_box = None;
                i.hover_from_stage = false;
                i.focused_box = None;
            }
            cx.notify();
        }
    }

    /// Toggles label chips on bounding boxes in the inspector (`L`).
    pub fn toggle_inspector_labels(&mut self, cx: &mut Context<Self>) {
        if let Some(i) = self.inspector.as_mut() {
            if !i.boxes {
                i.boxes = true;
                i.labels = true;
            } else {
                i.labels = !i.labels;
            }
            cx.notify();
        }
    }

    /// Zooms and centers the inspector stage onto a box (or fits back to `1×` if clicked again).
    pub fn focus_inspector_box(
        &mut self,
        box_idx: usize,
        dims: (f32, f32),
        coords: (f32, f32, f32, f32),
        cx: &mut Context<Self>,
    ) {
        let bounds = self.insp_view.get();
        let Some(insp) = self.inspector.as_mut() else { return };
        stage::interrupt_stage_drag(insp.drag_from.take().is_some());
        insp.hover_from_stage = false;
        if insp.focused_box == Some(box_idx) && insp.zoom > 1.0 {
            insp.zoom = 1.0;
            insp.pan = (0., 0.);
            insp.focused_box = None;
            insp.hover_box = Some(box_idx);
        } else {
            insp.boxes = true;
            insp.hover_box = Some(box_idx);
            insp.focused_box = Some(box_idx);
            if let Some(b) = bounds {
                (insp.zoom, insp.pan) = focus_box_transform(b, dims, coords);
            }
        }
        cx.notify();
    }

    pub fn step_inspector(&mut self, d: i32, cx: &mut Context<Self>) {
        self.land_inspector(cx);
        let next_sample = self.inspector.as_ref().and_then(|i| {
            let samples: &[crate::api::Sample] = match i.sample_snapshot.as_ref() {
                Some(snap) => snap.samples.as_slice(),
                None => self.store.samples.get(&i.sample.as_ref()?.0)?.ready()?.samples.as_slice(),
            };
            if samples.is_empty() {
                return None;
            }
            let cur =
                i.want.clone().or_else(|| self.filtered_image(&i.dataset, i.index).map(|m| m.id.clone()))?;
            let at = samples.iter().position(|x| x.image_id == cur)?;
            Some(samples[(at as i32 + d).rem_euclid(samples.len() as i32) as usize].image_id.clone())
        });
        if let Some(id) = next_sample {
            if let Some(i) = self.inspector.as_mut() {
                i.want = Some(id);
                i.shown = None;
            }
            self.reset_inspector_view(true);
            cx.notify();
            return;
        }
        let next_step = self.inspector.as_ref().and_then(|i| {
            let n = self.filtered_indices(&i.dataset).len();
            if n == 0 {
                return None;
            }
            let next_index = (i.index as i32 + d).rem_euclid(n as i32) as usize;
            Some((next_index, self.filtered_image(&i.dataset, next_index).map(|m| m.id.clone())))
        });
        if let Some((next_index, next_id)) = next_step {
            if let Some(i) = self.inspector.as_mut() {
                i.index = next_index;
                match (next_id, i.shown.as_mut()) {
                    (Some(id), Some(shown)) => shown.0 = id,
                    (None, _) => i.shown = None,
                    _ => {}
                }
            }
            self.reset_inspector_view(true);
            cx.notify();
        }
    }

    pub fn zoom_by(&mut self, f: f32, cx: &mut Context<Self>) {
        if let Some(i) = self.inspector.as_mut() {
            (i.zoom, i.pan) = crate::viz::zoom_step(i.zoom, i.pan, f);
            let was_dragging = i.drag_from.take().is_some();
            i.focused_box = None;
            stage::interrupt_stage_drag(was_dragging);
            cx.notify();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::focus_box_transform;
    use crate::viz::{Fit, to_image};
    use folo_ui::{Bounds, point, px, size};

    #[test]
    fn focus_box_transform_centers_and_clamps_zoom() {
        let bounds = Bounds::new(point(px(24.), px(24.)), size(px(800.), px(600.)));
        let dims = (640., 480.);
        let (z, pan) = focus_box_transform(bounds, dims, (160., 140., 260., 220.));
        assert!((1.5..=8.0).contains(&z), "zoom={z}");
        let center_pt =
            point(bounds.origin.x + bounds.size.width * 0.5, bounds.origin.y + bounds.size.height * 0.5);
        let (ix, iy) = to_image(bounds, dims, Fit::Contain, z, pan, center_pt);
        assert!((ix - 210.).abs() < 0.5 && (iy - 180.).abs() < 0.5, "mapped=({ix}, {iy})");
        assert_eq!(focus_box_transform(bounds, dims, (318., 238., 322., 242.)).0, 8.0);
        let (z_huge, pan_huge) = focus_box_transform(bounds, dims, (0., 0., 640., 480.));
        assert!(z_huge == 1.5 && pan_huge.0.abs() < 0.01 && pan_huge.1.abs() < 0.01);
        assert_eq!(focus_box_transform(bounds, (0., 480.), (0., 0., 10., 10.)), (1.0, (0., 0.)));
    }

    #[test]
    fn clicking_stage_box_zooms_and_toggles_fit_while_drag_pans() {
        use crate::app::tests::{drive, open};
        use crate::viz::{Fit, image_rect};
        use folo_ui::{
            Modifiers, MouseButton, MouseDownEvent, MouseMoveEvent, MouseUpEvent, Pixels, PlatformInput,
            Point, point, px,
        };

        let (mut app, window) = open();
        let ds_id = drive(&mut app, window, |this, w, cx| {
            let ds = this.store.datasets.ready().unwrap()[0].clone();
            this.navigate(crate::app::Route::Dataset(ds.id.clone()), w, cx);
            this.open_inspector(ds.id.clone(), 0, w, cx);
            ds.id
        });
        for _ in 0..4 {
            app.frame(window.into());
            app.run_until_idle();
        }
        let box0_screen = |app: &mut folo_ui::HeadlessApp, zoom_override: Option<(f32, (f32, f32))>| {
            drive(app, window, |this, _, _| {
                let insp = this.inspector.as_ref().unwrap();
                let (z, p) = zoom_override.unwrap_or((insp.zoom, insp.pan));
                let img = this.filtered_image(&ds_id, 0).expect("dataset image loaded");
                let b = &img.boxes[0];
                let view = this.insp_view.get().expect("inspector stage measured");
                let rect = image_rect(view, img.width as f32, img.height as f32, Fit::Contain, z, p);
                let (sx, sy) = (
                    f32::from(rect.size.width) / img.width as f32,
                    f32::from(rect.size.height) / img.height as f32,
                );
                (
                    point(
                        rect.left() + px((b.x1 + b.x2) * 0.5 * sx),
                        rect.top() + px((b.y1 + b.y2) * 0.5 * sy),
                    ),
                    view,
                )
            })
        };
        let mv = |position, pressed_button| {
            PlatformInput::MouseMove(MouseMoveEvent {
                position,
                pressed_button,
                modifiers: Modifiers::none(),
            })
        };
        let dn = |position| {
            PlatformInput::MouseDown(MouseDownEvent {
                button: MouseButton::Left,
                position,
                modifiers: Modifiers::none(),
                click_count: 1,
                first_mouse: false,
            })
        };
        let up = |position| {
            PlatformInput::MouseUp(MouseUpEvent {
                button: MouseButton::Left,
                position,
                modifiers: Modifiers::none(),
                click_count: 1,
            })
        };
        let click = |app: &mut folo_ui::HeadlessApp, p: Point<Pixels>| {
            for ev in [mv(p, None), dn(p), up(p)] {
                app.simulate_input(window.into(), ev);
                app.run_until_idle();
                app.frame(window.into());
            }
        };

        let (click_pt, stage_bounds) = box0_screen(&mut app, Some((1.0, (0., 0.))));
        click(&mut app, click_pt);
        let (zoom1, pan1) = drive(&mut app, window, |this, _, _| {
            let insp = this.inspector.as_ref().unwrap();
            assert!(insp.zoom > 1.0 && insp.focused_box == Some(0));
            (insp.zoom, insp.pan)
        });

        let center = point(
            stage_bounds.left() + stage_bounds.size.width * 0.5,
            stage_bounds.top() + stage_bounds.size.height * 0.5,
        );
        let dragged = point(center.x + px(30.), center.y + px(20.));
        app.simulate_input(window.into(), dn(center));
        app.simulate_input(window.into(), mv(dragged, Some(MouseButton::Left)));
        app.frame(window.into());
        app.simulate_input(window.into(), up(dragged));
        app.frame(window.into());
        drive(&mut app, window, |this, _, _| {
            let insp = this.inspector.as_ref().unwrap();
            assert!(insp.zoom == zoom1 && insp.pan != pan1 && insp.focused_box.is_none());
        });

        let (box0_pt, _) = box0_screen(&mut app, None);
        app.simulate_input(window.into(), mv(box0_pt, None));
        app.frame(window.into());
        for ev in [
            dn(box0_pt),
            mv(point(box0_pt.x + px(24.), box0_pt.y), Some(MouseButton::Left)),
            mv(box0_pt, Some(MouseButton::Left)),
            up(box0_pt),
        ] {
            app.simulate_input(window.into(), ev);
        }
        app.frame(window.into());
        drive(&mut app, window, |this, _, _| {
            assert_eq!(this.inspector.as_ref().unwrap().focused_box, None);
        });

        click(&mut app, box0_pt);
        drive(&mut app, window, |this, _, _| {
            let insp = this.inspector.as_ref().unwrap();
            assert!(insp.focused_box == Some(0) && insp.hover_from_stage == insp.hover_box.is_some());
        });
        click(&mut app, center);
        drive(&mut app, window, |this, _, _| {
            let insp = this.inspector.as_ref().unwrap();
            assert!(
                insp.zoom == 1.0
                    && insp.focused_box.is_none()
                    && insp.hover_from_stage == insp.hover_box.is_some()
            );
        });

        app.simulate_input(window.into(), dn(box0_pt));
        for _ in 0..2 {
            app.simulate_input(
                window.into(),
                PlatformInput::ScrollWheel(folo_ui::ScrollWheelEvent {
                    position: box0_pt,
                    delta: folo_ui::ScrollDelta::Pixels(point(px(0.), px(60.))),
                    modifiers: Modifiers::none(),
                    touch_phase: folo_ui::TouchPhase::Moved,
                }),
            );
        }
        app.simulate_input(window.into(), up(box0_pt));
        app.frame(window.into());
        drive(&mut app, window, |this, _, _| {
            assert_eq!(this.inspector.as_ref().unwrap().focused_box, None);
        });
    }
}
