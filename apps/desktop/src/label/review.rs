//! Interactive review actions, keyboard shortcuts, guarded navigation, stage drag handlers,
//! and sequence accelerators (`U` next unlabeled, `Ctrl+D` duplicate box, `P` copy previous frame).

use folo_ui::{Context, KeyDownEvent, Window};

use super::editor::{
    EditTool, LabelEditor, MIN_BOX_PX, PendingImageSwitch, PendingRouteNav, clamp_box_coords,
};
use super::{
    LabelImageFilter, SelectedBox, is_unlabeled_image, next_unlabeled_image_id, previous_labeled_frame,
};
use crate::api::*;
use crate::app::FoloApp;
use crate::ui::{Tone, counted};

const DUP_TOLERANCE_PX: f32 = 0.15;

/// Computes a smart edge-aware offset duplicate of `orig` clamped inside `[0, img_w] × [0, img_h]`.
pub fn duplicate_box_coords(orig: BBox, img_w: f32, img_h: f32) -> Option<BBox> {
    if ![orig.x1, orig.y1, orig.x2, orig.y2, img_w, img_h].iter().all(|v| v.is_finite())
        || img_w < MIN_BOX_PX
        || img_h < MIN_BOX_PX
    {
        return None;
    }
    let (x1, x2) = (orig.x1.min(orig.x2).clamp(0.0, img_w), orig.x1.max(orig.x2).clamp(0.0, img_w));
    let (y1, y2) = (orig.y1.min(orig.y2).clamp(0.0, img_h), orig.y1.max(orig.y2).clamp(0.0, img_h));
    if (x2 - x1) < MIN_BOX_PX || (y2 - y1) < MIN_BOX_PX {
        return None;
    }
    let delta = (img_w.min(img_h) * 0.025).clamp(8.0, 24.0);
    let shift = |lo: f32, hi: f32, lim: f32| {
        if hi + delta <= lim {
            (lo + delta, hi + delta)
        } else if lo - delta >= 0.0 {
            (lo - delta, hi - delta)
        } else if lim - hi >= 1.0 {
            (lo + (lim - hi), lim)
        } else if lo >= 1.0 {
            (0.0, hi - lo)
        } else {
            (lo, hi)
        }
    };
    let ((nx1, nx2), (ny1, ny2)) = (shift(x1, x2, img_w), shift(y1, y2, img_h));
    let (cx1, cy1, cx2, cy2) = clamp_box_coords((nx1, ny1), (nx2, ny2), img_w, img_h)?;
    Some(BBox { class: orig.class, x1: cx1, y1: cy1, x2: cx2, y2: cy2 })
}

fn boxes_near_duplicate(a: BBox, b: BBox) -> bool {
    a.class == b.class
        && (a.x1 - b.x1).abs() <= DUP_TOLERANCE_PX
        && (a.y1 - b.y1).abs() <= DUP_TOLERANCE_PX
        && (a.x2 - b.x2).abs() <= DUP_TOLERANCE_PX
        && (a.y2 - b.y2).abs() <= DUP_TOLERANCE_PX
}

/// Scales `src_boxes` from `src_dims` to `dst_dims`, clamps them to image bounds, drops boxes
/// smaller than `MIN_BOX_PX` or with out-of-range classes, and skips exact duplicates.
pub fn copy_scaled_boxes(
    src_boxes: &[BBox],
    src_dims: (u32, u32),
    dst_dims: (u32, u32),
    existing: &[BBox],
    num_classes: usize,
) -> Vec<BBox> {
    let (dw, dh) = (dst_dims.0.max(1) as f32, dst_dims.1.max(1) as f32);
    let sx = if src_dims.0 == dst_dims.0 { 1.0 } else { dw / src_dims.0.max(1) as f32 };
    let sy = if src_dims.1 == dst_dims.1 { 1.0 } else { dh / src_dims.1.max(1) as f32 };
    let mut added = Vec::new();
    for &b in src_boxes {
        if num_classes > 0 && (b.class as usize) >= num_classes {
            continue;
        }
        let Some((x1, y1, x2, y2)) = clamp_box_coords((b.x1 * sx, b.y1 * sy), (b.x2 * sx, b.y2 * sy), dw, dh)
        else {
            continue;
        };
        let cand = BBox { class: b.class, x1, y1, x2, y2 };
        if !existing.iter().chain(&added).any(|&e| boxes_near_duplicate(e, cand)) {
            added.push(cand);
        }
    }
    added
}

impl FoloApp {
    pub(super) fn label_image_by_id(&self, job_id: &str, image_id: &str) -> Option<&LabelImage> {
        self.label.images.get(job_id)?.ready()?.iter().find(|i| i.id == image_id)
    }

    pub(super) fn clear_box_selection(&mut self) {
        (self.label.selected_box, self.label.hover_box) = (None, None);
    }

    fn clear_selection_and_notify(&mut self, cx: &mut Context<Self>) {
        self.clear_box_selection();
        self.label.review_error = None;
        cx.notify();
    }

    fn select_draft_box(&mut self, image_id: &str, index: usize, cx: &mut Context<Self>) {
        let revision = self.label.editor.draft_revision();
        self.label.selected_box = Some(SelectedBox { image_id: image_id.to_string(), index, revision });
        (self.label.hover_box, self.label.review_error) = (None, None);
        cx.notify();
    }

    pub(super) fn prepare_editable_image(
        &mut self,
        job_id: &str,
        image_id: &str,
        cx: &mut Context<Self>,
    ) -> Option<LabelImage> {
        if self.label.mutating || !self.label_pixels_ready(job_id, image_id) {
            return None;
        }
        let im = self.ensure_label_editor_synced(job_id, image_id)?;
        if im.status == LabelImageStatus::Labeling {
            self.label.review_error =
                Some(ApiError::new("label_job_active", "The agent is labeling this image right now."));
            cx.notify();
            return None;
        }
        Some(im)
    }

    fn prepare_selected_box(
        &mut self,
        job_id: &str,
        image_id: &str,
        verb: &str,
        cx: &mut Context<Self>,
    ) -> Option<(SelectedBox, LabelImage)> {
        if self.label.mutating {
            return None;
        }
        let sel = self.label.selected_box.clone()?;
        if sel.image_id != image_id {
            self.label.selected_box = None;
            cx.notify();
            return None;
        }
        let im = self.prepare_editable_image(job_id, image_id, cx)?;
        if sel.index >= self.label.editor.draft.len() || self.label.editor.draft_revision() != sel.revision {
            self.clear_box_selection();
            self.label.review_error = Some(ApiError::new(
                "label_boxes_changed",
                format!("This image's boxes changed; reselect the box before {verb}."),
            ));
            cx.notify();
            return None;
        }
        Some((sel, im))
    }

    /// Guard both activation and rendering so a stale control cannot rebind a dirty editor.
    pub(crate) fn label_edit_blocked(&self, job_id: &str, im: &LabelImage) -> Option<&'static str> {
        let ed = &self.label.editor;
        if !ed.is_for(job_id, &im.id) || self.label.selected_image.as_deref() != Some(&im.id) {
            Some("Select an image first")
        } else if let Some(reason) = self.label_frame_lock(job_id, im) {
            Some(reason)
        } else if self.label.mutating {
            Some("Saving…")
        } else if ed.changed_elsewhere {
            Some("Resolve the server changes first")
        } else if ed.pending_switch.is_some() {
            Some("Choose whether to stay on this image first")
        } else if ed.drawing.is_some() || ed.transforming.is_some() {
            Some("Finish the current drag first")
        } else if self.label.confirm_delete_job.is_some() || self.label.confirm_delete_image.is_some() {
            Some("Finish or cancel deletion first")
        } else if self.label.add_folder.is_some()
            || self.label.export_ds.is_some()
            || self.label.new_job.is_some()
        {
            Some("Finish or cancel the open form first")
        } else {
            None
        }
    }

    /// A box edit or an approval requires a visible frame that the agent is not modifying.
    pub(crate) fn label_frame_lock(&self, job_id: &str, im: &LabelImage) -> Option<&'static str> {
        if im.status == LabelImageStatus::Labeling {
            Some("Agent is labeling this image")
        } else if !self.label_pixels_ready(job_id, &im.id) {
            Some("Load the image to edit or review it")
        } else {
            None
        }
    }

    /// Additional constraints for inserting a new, minimum-size box.
    pub(crate) fn label_add_box_blocked(&self, job_id: &str, im: &LabelImage) -> Option<&'static str> {
        self.label_edit_blocked(job_id, im).or_else(|| {
            if im.width.min(im.height) < MIN_BOX_PX as u32 {
                Some("Image is too small for a box")
            } else if self.label_job_by_id(job_id).is_none_or(|j| j.classes.is_empty()) {
                Some("No drawing classes available")
            } else {
                None
            }
        })
    }

    /// Insert an editable box at the centre of the current view, even when zoomed.
    pub(crate) fn add_label_box(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let crate::app::Route::LabelJob(job_id) = &self.route else { return };
        let Some(image_id) = self.label.selected_image.clone() else { return };
        let Some(im) = self.label_image_by_id(job_id, &image_id) else { return };
        if self.label_add_box_blocked(job_id, im).is_some() {
            return;
        }
        let (w, h) = (im.width as f32, im.height as f32);
        let (x, y) = self
            .label
            .stage_view
            .get()
            .and_then(|b| self.stage_image_point(b.center()))
            .unwrap_or((w * 0.5, h * 0.5));
        let span = |centre: f32, limit: f32| {
            let size = (limit * 0.25 / self.label.zoom).round().clamp(MIN_BOX_PX, limit);
            let start = (centre - size * 0.5).round().clamp(0., limit - size);
            (start, start + size)
        };
        let ((x1, x2), (y1, y2)) = (span(x, w), span(y, h));
        let class = self.label.editor.draw_class;
        let index = self.label.editor.add_box(BBox { class, x1, y1, x2, y2 });
        self.focus_label_box(&image_id, index, window, cx);
    }

    fn focus_label_box(&mut self, image: &str, index: usize, window: &mut Window, cx: &mut Context<Self>) {
        self.label.show_boxes = true;
        self.label.editor.tool = EditTool::Select;
        self.label.editor.end_nudge();
        self.label.boxes_scroll.scroll_to_item(index);
        self.select_draft_box(image, index, cx);
        self.focus_key_and_reveal("label-stage", window, cx);
    }

    /// Only the focused canvas owns box keys. Unselected horizontal arrows still step images.
    pub(crate) fn label_canvas_key(
        &mut self,
        ev: &KeyDownEvent,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let key = ev.keystroke.key.as_str();
        let m = ev.keystroke.modifiers;
        if m.alt
            || m.platform
            || self.modal_open()
            || self.palette.is_some()
            || self.menu_open.is_some()
            || self.any_text_input_focused(window, cx)
        {
            return;
        }
        let crate::app::Route::LabelJob(job_id) = &self.route else { return };
        let Some(image_id) = self.label.selected_image.clone() else { return };
        let Some(im) = self.label_image_by_id(job_id, &image_id) else { return };
        if !m.control && !m.shift && matches!(key, "n" | "N" | "[" | "]") {
            cx.stop_propagation();
            if ev.is_held || self.label_edit_blocked(job_id, im).is_some() {
                return;
            }
            let n = self.label.editor.draft.len();
            if matches!(key, "n" | "N") {
                self.add_label_box(window, cx);
            } else if n > 0 {
                let idx = self.label.selected_box.as_ref().map(|s| s.index);
                let next =
                    if key == "[" { (idx.unwrap_or(0) + n - 1) % n } else { idx.map_or(0, |i| (i + 1) % n) };
                self.focus_label_box(&image_id, next, window, cx);
            }
            return;
        }
        let step = if m.shift { 10 } else { 1 };
        let delta = match key {
            "left" => (-step, 0),
            "right" => (step, 0),
            "up" => (0, -step),
            "down" => (0, step),
            _ => return,
        };
        if self.label.selected_box.is_none()
            && !ev.is_held
            && !m.shift
            && !m.control
            && self.label.editor.drawing.is_none()
            && self.label.editor.pending_switch.is_none()
        {
            return;
        }
        cx.stop_propagation();
        if !self.label.show_boxes || self.label_edit_blocked(job_id, im).is_some() {
            self.label.editor.end_nudge();
            return;
        }
        let job_id = job_id.clone();
        let Some((sel, im)) = self.prepare_selected_box(&job_id, &image_id, "editing", cx) else { return };
        let dims = (im.width as f32, im.height as f32);
        if self.label.editor.nudge(sel.index, delta, m.control, ev.is_held, dims) {
            self.select_draft_box(&image_id, sel.index, cx);
        }
    }

    fn guard_dirty_switch(&mut self, switch: PendingImageSwitch, cx: &mut Context<Self>) -> bool {
        if self.label.editor.is_dirty() {
            self.label.editor.pending_switch = Some(switch);
            cx.notify();
            return true;
        }
        false
    }

    /// True when the open `Route::LabelJob` has an unsaved box draft whose image is still loaded.
    pub(crate) fn label_route_has_renderable_dirty_draft(&self) -> bool {
        let crate::app::Route::LabelJob(job_id) = &self.route else { return false };
        self.label_on()
            && !self.label.removed.contains(job_id)
            && self.label_job_by_id(job_id).is_some()
            && self.label.editor.is_dirty()
            && self.label.editor.job_id.as_deref() == Some(job_id.as_str())
            && self
                .label
                .editor
                .image_id
                .as_deref()
                .is_some_and(|id| self.label_image_by_id(job_id, id).is_some())
    }

    /// Ensures `self.label.editor` is bound to `(job_id, image_id)` and returns the server snapshot.
    pub(crate) fn ensure_label_editor_synced(&mut self, job_id: &str, image_id: &str) -> Option<LabelImage> {
        let im = self.label_image_by_id(job_id, image_id)?.clone();
        let n_classes = self.label_job_by_id(job_id).map_or(0, |j| j.classes.len());
        self.label.editor.sync_image(job_id, &im, n_classes, self.label.mutating);
        Some(im)
    }

    fn active_label_image_id(&self, job_id: &str) -> Option<String> {
        if let Some(dirty_id) = self.dirty_editor_image_id(job_id) {
            return Some(dirty_id.to_string());
        }
        let shown = self.current_filtered_label_images(job_id);
        self.label
            .selected_image
            .as_deref()
            .and_then(|sel| shown.iter().find(|im| im.id == sel).map(|im| im.id.clone()))
            .or_else(|| shown.first().map(|im| im.id.clone()))
    }

    /// Handles Ctrl-modified review shortcuts (`Ctrl+Z`, `Ctrl+Shift+Z`/`Ctrl+Y`, `Ctrl+S`, `Ctrl+D`).
    pub(crate) fn handle_label_review_shortcut(
        &mut self,
        job_id: &str,
        key: &str,
        shift: bool,
        cx: &mut Context<Self>,
    ) -> bool {
        if self.label.confirm_delete_job.is_some() || self.label.confirm_delete_image.is_some() {
            return false;
        }
        let Some(active_id) = self.active_label_image_id(job_id) else { return false };
        match (key, shift) {
            ("z" | "Z", false) => self.undo_label_edit(job_id, &active_id, cx),
            ("z" | "Z", true) | ("y" | "Y", false) => self.redo_label_edit(job_id, &active_id, cx),
            ("s" | "S", false) if self.label.editor.is_dirty_for(job_id, &active_id) => {
                self.save_label_edits(job_id, &active_id, false, cx)
            }
            ("s" | "S", false) => {}
            ("d" | "D", false)
                if self.label.selected_box.as_ref().is_some_and(|s| s.image_id == active_id) =>
            {
                self.duplicate_selected_label_box(job_id, &active_id, cx)
            }
            ("d" | "D", false) => {}
            _ => return false,
        }
        true
    }

    /// Handles top-level review keyboard shortcuts while `Route::LabelJob(job_id)` is open.
    pub(crate) fn handle_label_review_key(
        &mut self,
        job_id: &str,
        key: &str,
        cx: &mut Context<Self>,
    ) -> bool {
        if self.label.confirm_delete_job.is_some() || self.label.confirm_delete_image.is_some() {
            return false;
        }
        if matches!(key, "u" | "U") {
            let has_images =
                self.label.images.get(job_id).and_then(|l| l.ready()).is_some_and(|l| !l.is_empty());
            if has_images {
                self.request_jump_next_unlabeled(job_id, cx);
            }
            return has_images;
        }
        let Some(active_id) = self.active_label_image_id(job_id) else { return false };
        let n_classes = self.label_job_by_id(job_id).map_or(0, |j| j.classes.len());
        let has_selected_box = self.label.selected_box.as_ref().is_some_and(|s| s.image_id == active_id);
        match key {
            "left" => self.request_step_label_image(job_id, -1, cx),
            "right" | "s" | "S" => self.request_step_label_image(job_id, 1, cx),
            "p" | "P" => self.copy_prev_frame_label_boxes(job_id, &active_id, cx),
            "a" | "A" => self.approve_label_image(job_id, &active_id, cx),
            "d" | "D" => {
                self.label.editor.cancel_draw();
                self.label.editor.cancel_transform();
                self.label.editor.tool = match self.label.editor.tool {
                    EditTool::Select => EditTool::Draw,
                    EditTool::Draw => EditTool::Select,
                };
            }
            "delete" | "backspace" if has_selected_box => {
                self.delete_selected_label_box(job_id, &active_id, cx)
            }
            "b" | "B" => {
                self.label.show_boxes = !self.label.show_boxes;
                if !self.label.show_boxes {
                    self.label.editor.cancel_transform();
                }
            }
            "l" | "L" => self.label.show_labels = !self.label.show_labels,
            "+" | "=" => {
                (self.label.zoom, self.label.pan) =
                    crate::viz::zoom_step(self.label.zoom, self.label.pan, 1.4)
            }
            "-" => {
                (self.label.zoom, self.label.pan) =
                    crate::viz::zoom_step(self.label.zoom, self.label.pan, 1.0 / 1.4)
            }
            "0" => (self.label.zoom, self.label.pan) = (1.0, (0., 0.)),
            k if k.len() == 1 && k.as_bytes()[0].is_ascii_digit() => {
                let d = (k.as_bytes()[0] - b'0') as usize;
                if (1..=n_classes).contains(&d) {
                    self.set_label_draw_class(job_id, &active_id, (d - 1) as u32, cx);
                } else {
                    return false;
                }
            }
            _ => return false,
        }
        true
    }

    /// Guards image selection when unsaved box edits exist, prompting Save / Discard / Stay.
    pub fn request_select_label_image(&mut self, image_id: String, cx: &mut Context<Self>) {
        if self.label.selected_image.as_deref() != Some(image_id.as_str())
            && !self.guard_dirty_switch(PendingImageSwitch::SelectImage(image_id.clone()), cx)
        {
            self.select_label_image(image_id, cx);
        }
    }

    /// Guards stepping to prev/next image when unsaved box edits exist.
    pub fn request_step_label_image(&mut self, job_id: &str, delta: i32, cx: &mut Context<Self>) {
        let shown = self.current_filtered_label_images(job_id);
        let cur_in = self.label.selected_image.as_deref().is_some_and(|s| shown.iter().any(|im| im.id == s));
        if !shown.is_empty()
            && !(shown.len() == 1 && cur_in)
            && !self.guard_dirty_switch(PendingImageSwitch::Step(delta), cx)
        {
            self.step_label_image(job_id, delta, cx);
        }
    }

    /// Guards status filter changes when unsaved box edits exist.
    pub fn request_label_img_filter(
        &mut self,
        job_id: &str,
        filter: LabelImageFilter,
        cx: &mut Context<Self>,
    ) {
        if self.label.img_filter != filter
            && !self.guard_dirty_switch(PendingImageSwitch::SetFilter(filter), cx)
        {
            self.label.img_filter = filter;
            self.reconcile_selected_label_image(job_id);
            cx.notify();
        }
    }

    /// Guards class filter changes when unsaved box edits exist.
    pub fn request_label_class_filter(&mut self, job_id: &str, class: Option<u32>, cx: &mut Context<Self>) {
        if self.label.class_filter != class
            && !self.guard_dirty_switch(PendingImageSwitch::SetClassFilter(class), cx)
        {
            self.label.class_filter = class;
            self.reconcile_selected_label_image(job_id);
            cx.notify();
        }
    }

    /// Resolves a pending image/filter/route switch: either saves edits first or discards them and continues.
    pub fn resolve_pending_label_switch(&mut self, job_id: &str, save_first: bool, cx: &mut Context<Self>) {
        if self.label.mutating {
            return;
        }
        let Some(switch) = self.label.editor.pending_switch.take() else { return };
        if save_first {
            if let Some(active_id) = self.label.editor.image_id.clone() {
                return self.save_label_edits_inner(job_id, &active_id, false, false, Some(switch), cx);
            }
        } else {
            self.label.editor.discard();
            self.clear_box_selection();
        }
        self.execute_pending_label_switch(job_id, switch, cx);
    }

    pub(super) fn execute_pending_label_switch(
        &mut self,
        job_id: &str,
        switch: PendingImageSwitch,
        cx: &mut Context<Self>,
    ) {
        let nav = match switch {
            PendingImageSwitch::SelectImage(id) => return self.select_label_image(id, cx),
            PendingImageSwitch::JumpToImage { image_id, clear_filters } => {
                return self.jump_to_label_image(job_id, image_id, clear_filters, cx);
            }
            PendingImageSwitch::Step(delta) => return self.step_label_image(job_id, delta, cx),
            PendingImageSwitch::SetFilter(f) => {
                self.label.img_filter = f;
                self.reconcile_selected_label_image(job_id);
                return cx.notify();
            }
            PendingImageSwitch::SetClassFilter(c) => {
                self.label.class_filter = c;
                self.reconcile_selected_label_image(job_id);
                return cx.notify();
            }
            PendingImageSwitch::Navigate(r) => PendingRouteNav::Navigate(r),
            PendingImageSwitch::Back => PendingRouteNav::Back,
            PendingImageSwitch::Forward => PendingRouteNav::Forward,
            PendingImageSwitch::CloseWindow => PendingRouteNav::CloseWindow,
        };
        self.label.pending_nav = Some(nav);
        cx.notify();
    }

    /// Saves the local draft boxes using `expect_rev` so concurrent remote edits return 409.
    pub fn save_label_edits(&mut self, job_id: &str, image_id: &str, advance: bool, cx: &mut Context<Self>) {
        self.save_label_edits_inner(job_id, image_id, advance, false, None, cx);
    }

    /// Explicitly overwrites remote changes with the local draft after a conflict warning.
    pub fn save_label_edits_overwrite(&mut self, job_id: &str, image_id: &str, cx: &mut Context<Self>) {
        self.save_label_edits_inner(job_id, image_id, false, true, None, cx);
    }

    fn save_label_edits_inner(
        &mut self,
        job_id: &str,
        image_id: &str,
        advance: bool,
        overwrite: bool,
        then_switch: Option<PendingImageSwitch>,
        cx: &mut Context<Self>,
    ) {
        let Some(im) = self.prepare_editable_image(job_id, image_id, cx) else { return };
        self.label.editor.pending_switch = None;
        let expect = Some(if overwrite {
            self.label.editor.base_revision()
        } else {
            self.label.editor.expect_rev.clone()
        });
        let next_after = advance.then(|| self.next_image_after(job_id, image_id)).flatten();
        let req = UpdateLabelImage {
            boxes: Some(self.label.editor.draft.clone()),
            reviewed: Some(advance || im.reviewed),
            expect,
        };
        self.send_label_image_update(job_id, image_id, req, next_after, then_switch, false, cx);
    }

    /// Sets the active drawing class and, when a box is selected, reclassifies it in the local draft.
    pub fn set_label_draw_class(&mut self, job_id: &str, image_id: &str, class: u32, cx: &mut Context<Self>) {
        if (class as usize) >= self.label_job_by_id(job_id).map_or(0, |j| j.classes.len()) {
            return;
        }
        self.label.editor.draw_class = class;
        if self.label.selected_box.as_ref().is_some_and(|s| s.image_id == image_id) {
            self.reclassify_selected_label_box(job_id, image_id, class, cx);
        } else {
            cx.notify();
        }
    }

    /// Deletes the currently selected box from the local draft of `image_id` (undoable via `Ctrl+Z`).
    pub fn delete_selected_label_box(&mut self, job_id: &str, image_id: &str, cx: &mut Context<Self>) {
        let Some((sel, _)) = self.prepare_selected_box(job_id, image_id, "deleting", cx) else { return };
        if self.label.editor.delete_box(sel.index) {
            self.clear_selection_and_notify(cx);
        }
    }

    /// Reclassifies the currently selected box in the local draft of `image_id` (undoable via `Ctrl+Z`).
    pub fn reclassify_selected_label_box(
        &mut self,
        job_id: &str,
        image_id: &str,
        class: u32,
        cx: &mut Context<Self>,
    ) {
        let Some((sel, _)) = self.prepare_selected_box(job_id, image_id, "reclassifying", cx) else { return };
        self.label.editor.draw_class = class;
        if self.label.editor.reclassify_box(sel.index, class) {
            self.select_draft_box(image_id, sel.index, cx);
        }
    }

    fn apply_label_history(&mut self, job_id: &str, image_id: &str, undo: bool, cx: &mut Context<Self>) {
        if self.prepare_editable_image(job_id, image_id, cx).is_some()
            && if undo { self.label.editor.undo() } else { self.label.editor.redo() }
        {
            self.clear_selection_and_notify(cx);
        }
    }

    /// Undoes the last bounding-box edit on `image_id` (`Ctrl+Z`).
    pub fn undo_label_edit(&mut self, job_id: &str, image_id: &str, cx: &mut Context<Self>) {
        self.apply_label_history(job_id, image_id, true, cx);
    }

    /// Redoes the last undone bounding-box edit on `image_id` (`Ctrl+Shift+Z` / `Ctrl+Y`).
    pub fn redo_label_edit(&mut self, job_id: &str, image_id: &str, cx: &mut Context<Self>) {
        self.apply_label_history(job_id, image_id, false, cx);
    }

    /// Reverts unsaved box edits back to the last saved/server boxes (undoable via `Ctrl+Z`).
    pub fn discard_label_edits(&mut self, job_id: &str, image_id: &str, cx: &mut Context<Self>) {
        if !self.label.mutating
            && self.ensure_label_editor_synced(job_id, image_id).is_some()
            && self.label.editor.discard()
        {
            self.clear_selection_and_notify(cx);
        }
    }

    fn stage_image_point(&self, pos: folo_ui::Point<folo_ui::Pixels>) -> Option<(f32, f32)> {
        let b = self.label.stage_view.get()?;
        let im = self.label_image_by_id(
            self.label.editor.job_id.as_deref()?,
            self.label.editor.image_id.as_deref()?,
        )?;
        let dims = (im.width.max(1) as f32, im.height.max(1) as f32);
        Some(crate::viz::to_image(b, dims, crate::viz::Fit::Contain, self.label.zoom, self.label.pan, pos))
    }

    fn update_stage_gesture(
        &mut self,
        pos: folo_ui::Point<folo_ui::Pixels>,
        is_draw: bool,
        cx: &mut Context<Self>,
    ) {
        if let Some(img_pt) = self.stage_image_point(pos) {
            let px_pt = (f32::from(pos.x), f32::from(pos.y));
            let changed = if is_draw {
                self.label.editor.update_draw(img_pt, px_pt)
            } else {
                self.label.editor.update_transform(img_pt, px_pt)
            };
            if changed {
                cx.notify();
            }
        }
    }

    fn finish_stage_gesture(&mut self, is_draw: bool, cx: &mut Context<Self>) {
        let cancel = |ed: &mut LabelEditor| {
            if is_draw {
                ed.cancel_draw();
            } else {
                ed.cancel_transform();
            }
        };
        let (Some(job_id), Some(image_id)) =
            (self.label.editor.job_id.clone(), self.label.editor.image_id.clone())
        else {
            return cancel(&mut self.label.editor);
        };
        let Some((w, h, locked)) = self.label_image_by_id(&job_id, &image_id).map(|im| {
            (im.width.max(1) as f32, im.height.max(1) as f32, im.status == LabelImageStatus::Labeling)
        }) else {
            return cancel(&mut self.label.editor);
        };
        let was_moved = if is_draw {
            self.label.editor.drawing.as_ref().is_some_and(|d| d.moved)
        } else {
            self.label.editor.transforming.as_ref().is_some_and(|t| t.moved)
        };
        if self.label.mutating || locked || !self.label_pixels_ready(&job_id, &image_id) {
            cancel(&mut self.label.editor);
            if locked && was_moved {
                self.label.review_error =
                    Some(ApiError::new("label_job_active", "The agent is labeling this image right now."));
            }
            return cx.notify();
        }
        let committed = if is_draw {
            self.label.editor.finish_draw(w, h)
        } else {
            self.label.editor.finish_transform(w, h)
        };
        if let Some(idx) = committed {
            self.select_draft_box(&image_id, idx, cx);
        } else if is_draw && !was_moved {
            if self.label.selected_box.take().is_some() {
                cx.notify();
            }
        } else if was_moved {
            cx.notify();
        }
    }

    /// Commits an in-progress click-drag box draw on the review stage.
    pub(crate) fn finish_label_box_draw(&mut self, cx: &mut Context<Self>) {
        self.finish_stage_gesture(true, cx);
    }

    /// Updates an in-progress click-drag box Move or Resize from a window-level pointer move event.
    pub(crate) fn update_label_box_transform(
        &mut self,
        pos: folo_ui::Point<folo_ui::Pixels>,
        cx: &mut Context<Self>,
    ) {
        self.update_stage_gesture(pos, false, cx);
    }

    /// Commits an in-progress box Move or Resize as one undoable edit and updates box selection rev.
    pub(crate) fn finish_label_box_transform(&mut self, cx: &mut Context<Self>) {
        self.finish_stage_gesture(false, cx);
    }

    /// Updates an in-progress click-drag box draw from a window-level pointer move event.
    pub(crate) fn update_label_box_draw(
        &mut self,
        pos: folo_ui::Point<folo_ui::Pixels>,
        cx: &mut Context<Self>,
    ) {
        self.update_stage_gesture(pos, true, cx);
    }

    /// Jumps to the next unlabeled (`Pending` or `Failed`) image in `job_id`'s sequence (`U`).
    pub fn request_jump_next_unlabeled(&mut self, job_id: &str, cx: &mut Context<Self>) {
        if self.label.mutating {
            return;
        }
        let Some(all) =
            self.label.images.get(job_id).and_then(|l| l.ready()).filter(|a| !a.is_empty()).cloned()
        else {
            return;
        };
        let active_id = self.active_label_image_id(job_id);
        if let Some(target_id) = next_unlabeled_image_id(&all, active_id.as_deref()) {
            let clear_filters =
                !self.current_filtered_label_images(job_id).iter().any(|im| im.id == target_id);
            if !self.guard_dirty_switch(
                PendingImageSwitch::JumpToImage { image_id: target_id.clone(), clear_filters },
                cx,
            ) {
                self.jump_to_label_image(job_id, target_id, clear_filters, cx);
            }
            return;
        }
        if let Some(cur) = active_id.as_deref().and_then(|cid| all.iter().find(|im| im.id == cid))
            && is_unlabeled_image(cur)
        {
            self.toast(
                Tone::Info,
                "Already on the only unlabeled image",
                Some(format!("{} is the last remaining unlabeled image.", cur.file).into()),
                cx,
            );
        } else if all.iter().any(|im| im.status == LabelImageStatus::Labeling) {
            self.toast(
                Tone::Info,
                "No pending images",
                Some("Remaining images are currently being labeled by the agent.".into()),
                cx,
            );
        } else {
            self.toast(
                Tone::Success,
                "All images are labeled",
                Some(
                    format!("All {} in this job have labels.", counted(all.len() as u64, "image", "images"))
                        .into(),
                ),
                cx,
            );
        }
    }

    fn jump_to_label_image(
        &mut self,
        job_id: &str,
        image_id: String,
        clear_filters: bool,
        cx: &mut Context<Self>,
    ) {
        if clear_filters {
            (self.label.img_filter, self.label.class_filter) = (LabelImageFilter::All, None);
        }
        let target_file = self.label_image_by_id(job_id, &image_id).map(|im| im.file.clone());
        self.select_label_image(image_id, cx);
        if clear_filters && let Some(file) = target_file {
            self.toast(
                Tone::Info,
                "Switched filter to All",
                Some(format!("Jumped to unlabeled image {file}.").into()),
                cx,
            );
        }
    }

    /// Duplicates the currently selected box on `image_id` with smart edge-aware offset (`Ctrl+D`).
    pub fn duplicate_selected_label_box(&mut self, job_id: &str, image_id: &str, cx: &mut Context<Self>) {
        let Some((sel, im)) = self.prepare_selected_box(job_id, image_id, "duplicating", cx) else { return };
        let (w, h) = (im.width.max(1) as f32, im.height.max(1) as f32);
        if let Some(new_idx) = self.label.editor.duplicate_box(sel.index, w, h) {
            self.select_draft_box(image_id, new_idx, cx);
        }
    }

    /// Copies boxes from the nearest preceding labeled image onto `image_id` (`P`).
    pub fn copy_prev_frame_label_boxes(&mut self, job_id: &str, image_id: &str, cx: &mut Context<Self>) {
        let Some(im) = self.prepare_editable_image(job_id, image_id, cx) else { return };
        let Some(all) = self.label.images.get(job_id).and_then(|l| l.ready()).cloned() else { return };
        let Some(cur_idx) = all.iter().position(|i| i.id == image_id) else { return };
        if cur_idx == 0 {
            return self.toast(
                Tone::Info,
                "No previous frame",
                Some("This is the first image in the job sequence.".into()),
                cx,
            );
        }
        let Some(prev) = previous_labeled_frame(&all, image_id) else {
            return self.toast(
                Tone::Info,
                "No previous labeled boxes",
                Some("No earlier labeled image in this sequence has boxes to copy.".into()),
                cx,
            );
        };
        let n_classes = self.label_job_by_id(job_id).map_or(0, |j| j.classes.len());
        let added = copy_scaled_boxes(
            &prev.boxes,
            (prev.width, prev.height),
            (im.width, im.height),
            &self.label.editor.draft,
            n_classes,
        );
        if added.is_empty() {
            let (title, body) = if self.label.editor.draft.is_empty() {
                (
                    "No compatible boxes to copy",
                    format!(
                        "Boxes from {} were too small after scaling or outside this job's classes.",
                        prev.file
                    ),
                )
            } else {
                ("Boxes already present", format!("All boxes from {} are already on this image.", prev.file))
            };
            return self.toast(Tone::Info, title, Some(body.into()), cx);
        }
        let count = self.label.editor.add_boxes_atomic(added);
        if count > 0 {
            let new_idx = self.label.editor.draft.len() - 1;
            let detail = if (prev.width, prev.height) != (im.width, im.height) {
                format!("From {} ({}×{} → {}×{})", prev.file, prev.width, prev.height, im.width, im.height)
            } else {
                format!("From {}", prev.file)
            };
            self.select_draft_box(image_id, new_idx, cx);
            self.toast(
                Tone::Success,
                format!("Copied {}", counted(count as u64, "box", "boxes")),
                Some(detail.into()),
                cx,
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bb(class: u32, x1: f32, y1: f32, x2: f32, y2: f32) -> BBox {
        BBox { class, x1, y1, x2, y2 }
    }

    fn img(id: &str, status: LabelImageStatus, w: u32, h: u32, boxes: Vec<BBox>) -> LabelImage {
        LabelImage {
            id: id.into(),
            file: format!("{id}.jpg"),
            width: w,
            height: h,
            status,
            boxes,
            source: (status == LabelImageStatus::Labeled).then_some(LabelSource::Agent),
            error: None,
            reviewed: false,
        }
    }

    #[test]
    fn sequence_duplicate_scale_and_navigation_helpers() {
        assert_eq!(
            duplicate_box_coords(bb(1, 100.0, 80.0, 200.0, 160.0), 640.0, 480.0),
            Some(bb(1, 112.0, 92.0, 212.0, 172.0))
        );
        let dup_corner = duplicate_box_coords(bb(2, 535.0, 395.0, 635.0, 475.0), 640.0, 480.0).unwrap();
        assert_eq!(dup_corner, bb(2, 523.0, 383.0, 623.0, 463.0));
        assert!(
            dup_corner.x1 >= 0.0 && dup_corner.x2 <= 640.0 && dup_corner.y1 >= 0.0 && dup_corner.y2 <= 480.0
        );
        let full = bb(0, 0.0, 0.0, 640.0, 480.0);
        assert_eq!(duplicate_box_coords(full, 640.0, 480.0), Some(full));
        assert_eq!(duplicate_box_coords(bb(0, f32::NAN, 0.0, 50.0, 50.0), 640.0, 480.0), None);
        assert_eq!(duplicate_box_coords(bb(0, 10.0, 10.0, 12.0, 50.0), 640.0, 480.0), None);

        let src = vec![
            bb(0, 64.0, 48.0, 320.0, 240.0),
            bb(1, 10.0, 10.0, 16.0, 16.0),
            bb(5, 100.0, 100.0, 200.0, 200.0),
            bb(0, 64.0, 48.0, 320.0, 240.0),
        ];
        assert_eq!(
            copy_scaled_boxes(&src, (640, 480), (1280, 960), &[], 2),
            vec![bb(0, 128.0, 96.0, 640.0, 480.0), bb(1, 20.0, 20.0, 32.0, 32.0)]
        );
        let down = copy_scaled_boxes(&src, (640, 480), (320, 240), &[], 2);
        assert_eq!(down, vec![bb(0, 32.0, 24.0, 160.0, 120.0)]);
        assert!(copy_scaled_boxes(&src, (640, 480), (320, 240), &down, 2).is_empty());

        let b0 = bb(0, 10.0, 10.0, 80.0, 80.0);
        let list = vec![
            img("i0", LabelImageStatus::Pending, 640, 480, vec![]),
            img("i1", LabelImageStatus::Labeled, 640, 480, vec![b0]),
            img("i2", LabelImageStatus::Labeled, 640, 480, vec![]),
            img("i3", LabelImageStatus::Failed, 640, 480, vec![]),
            img("i4", LabelImageStatus::Pending, 640, 480, vec![]),
        ];
        for (cur, want) in [(Some("i1"), Some("i3")), (Some("i3"), Some("i4")), (Some("i4"), Some("i0"))] {
            assert_eq!(next_unlabeled_image_id(&list, cur).as_deref(), want);
        }
        for (cur, want) in [("i3", Some("i1")), ("i0", None), ("i1", None)] {
            assert_eq!(previous_labeled_frame(&list, cur).map(|im| im.id.as_str()), want);
        }
        assert_eq!(
            next_unlabeled_image_id(&[img("a", LabelImageStatus::Labeled, 640, 480, vec![b0])], Some("a")),
            None
        );
    }
}
