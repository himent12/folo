//! Interactive bounding-box editor and guarded-navigation actions for Agent Labeling.

use folo_ui::Context;

use super::editor::{EditTool, PendingImageSwitch, PendingRouteNav};
use super::state::{LabelImageFilter, SelectedBox};
use crate::api::*;
use crate::app::FoloApp;

impl FoloApp {
    pub(super) fn label_image_by_id(&self, job_id: &str, image_id: &str) -> Option<&LabelImage> {
        self.label.images.get(job_id)?.ready()?.iter().find(|i| i.id == image_id)
    }

    pub(super) fn clear_box_selection(&mut self) {
        self.label.selected_box = None;
        self.label.hover_box = None;
    }

    pub(super) fn clear_selection_and_notify(&mut self, cx: &mut Context<Self>) {
        self.clear_box_selection();
        self.label.review_error = None;
        cx.notify();
    }

    pub(super) fn select_draft_box(&mut self, image_id: &str, index: usize, cx: &mut Context<Self>) {
        let revision = self.label.editor.draft_revision();
        self.label.selected_box = Some(SelectedBox { image_id: image_id.to_string(), index, revision });
        self.label.hover_box = None;
        self.label.review_error = None;
        cx.notify();
    }

    /// Guards an edit against `mutating` and agent-locked (`Labeling`) images, syncing the editor.
    pub(super) fn prepare_editable_image(
        &mut self,
        job_id: &str,
        image_id: &str,
        cx: &mut Context<Self>,
    ) -> Option<LabelImage> {
        if self.label.mutating {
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

    /// Validates that `selected_box` still matches `(job_id, image_id)` and current draft revision.
    pub(super) fn prepare_selected_box(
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

    /// Records `switch` and returns `true` when unsaved edits block immediate navigation/filtering.
    pub(super) fn guard_dirty_switch(&mut self, switch: PendingImageSwitch, cx: &mut Context<Self>) -> bool {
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
        if !self.label_on()
            || self.label.removed.contains(job_id)
            || self.label_job_by_id(job_id).is_none()
            || !self.label.editor.is_dirty()
            || self.label.editor.job_id.as_deref() != Some(job_id.as_str())
        {
            return false;
        }
        self.label
            .editor
            .image_id
            .as_deref()
            .is_some_and(|img_id| self.label_image_by_id(job_id, img_id).is_some())
    }

    /// Ensures `self.label.editor` is bound to `(job_id, image_id)` and returns the server snapshot.
    pub(crate) fn ensure_label_editor_synced(&mut self, job_id: &str, image_id: &str) -> Option<LabelImage> {
        let im = self.label_image_by_id(job_id, image_id)?.clone();
        let n_classes = self.label_job_by_id(job_id).map_or(0, |j| j.classes.len());
        self.label.editor.sync_image(job_id, &im, n_classes, self.label.mutating);
        Some(im)
    }

    /// Resolves the active image id in `job_id`'s review workspace (keeping a dirty image active).
    pub(super) fn active_label_image_id(&self, job_id: &str) -> Option<String> {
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
            ("s" | "S", false) => {
                if self.label.editor.is_dirty_for(job_id, &active_id) {
                    self.save_label_edits(job_id, &active_id, false, cx);
                }
            }
            ("d" | "D", false) => {
                if self.label.selected_box.as_ref().is_some_and(|s| s.image_id == active_id) {
                    self.duplicate_selected_label_box(job_id, &active_id, cx);
                }
            }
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
                self.label.images.get(job_id).and_then(|l| l.ready()).is_some_and(|list| !list.is_empty());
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
            "a" | "A" => self.approve_label_image(job_id, &active_id, true, cx),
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
                    crate::viz::zoom_step(self.label.zoom, self.label.pan, 1.4);
            }
            "-" => {
                (self.label.zoom, self.label.pan) =
                    crate::viz::zoom_step(self.label.zoom, self.label.pan, 1.0 / 1.4);
            }
            "0" => {
                self.label.zoom = 1.0;
                self.label.pan = (0., 0.);
            }
            k if k.len() == 1 && k.as_bytes()[0].is_ascii_digit() => {
                let d = (k.as_bytes()[0] - b'0') as usize;
                if d >= 1 && d <= n_classes {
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
        if self.label.selected_image.as_deref() == Some(image_id.as_str())
            || self.guard_dirty_switch(PendingImageSwitch::SelectImage(image_id.clone()), cx)
        {
            return;
        }
        self.select_label_image(image_id, cx);
    }

    /// Guards stepping to prev/next image when unsaved box edits exist.
    pub fn request_step_label_image(&mut self, job_id: &str, delta: i32, cx: &mut Context<Self>) {
        let shown = self.current_filtered_label_images(job_id);
        let cur_in_shown =
            self.label.selected_image.as_deref().is_some_and(|sel| shown.iter().any(|im| im.id == sel));
        if shown.is_empty()
            || (shown.len() == 1 && cur_in_shown)
            || self.guard_dirty_switch(PendingImageSwitch::Step(delta), cx)
        {
            return;
        }
        self.step_label_image(job_id, delta, cx);
    }

    /// Guards status filter changes when unsaved box edits exist.
    pub fn request_label_img_filter(
        &mut self,
        job_id: &str,
        filter: LabelImageFilter,
        cx: &mut Context<Self>,
    ) {
        if self.label.img_filter == filter
            || self.guard_dirty_switch(PendingImageSwitch::SetFilter(filter), cx)
        {
            return;
        }
        self.label.img_filter = filter;
        self.reconcile_selected_label_image(job_id);
        cx.notify();
    }

    /// Guards class filter changes when unsaved box edits exist.
    pub fn request_label_class_filter(&mut self, job_id: &str, class: Option<u32>, cx: &mut Context<Self>) {
        if self.label.class_filter == class
            || self.guard_dirty_switch(PendingImageSwitch::SetClassFilter(class), cx)
        {
            return;
        }
        self.label.class_filter = class;
        self.reconcile_selected_label_image(job_id);
        cx.notify();
    }

    /// Resolves a pending image/filter/route switch: either saves edits first or discards them and continues.
    pub fn resolve_pending_label_switch(&mut self, job_id: &str, save_first: bool, cx: &mut Context<Self>) {
        if self.label.mutating {
            return;
        }
        let Some(switch) = self.label.editor.pending_switch.take() else { return };
        if save_first {
            if let Some(active_id) = self.label.editor.image_id.clone() {
                self.save_label_edits_inner(job_id, &active_id, false, false, Some(switch), cx);
                return;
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
                cx.notify();
                return;
            }
            PendingImageSwitch::SetClassFilter(c) => {
                self.label.class_filter = c;
                self.reconcile_selected_label_image(job_id);
                cx.notify();
                return;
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
        let boxes = self.label.editor.draft.clone();
        let next_after = if advance { self.next_image_after(job_id, image_id) } else { None };
        let req = UpdateLabelImage { boxes: Some(boxes), reviewed: Some(advance || im.reviewed), expect };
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
        if self.prepare_editable_image(job_id, image_id, cx).is_none() {
            return;
        }
        let changed = if undo { self.label.editor.undo() } else { self.label.editor.redo() };
        if changed {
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
        if self.label.mutating || self.ensure_label_editor_synced(job_id, image_id).is_none() {
            return;
        }
        if self.label.editor.discard() {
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
        let cancel = |ed: &mut super::editor::LabelEditor| {
            if is_draw {
                ed.cancel_draw();
            } else {
                ed.cancel_transform();
            }
        };
        let (Some(job_id), Some(image_id)) =
            (self.label.editor.job_id.clone(), self.label.editor.image_id.clone())
        else {
            cancel(&mut self.label.editor);
            return;
        };
        let Some((w, h, locked)) = self.label_image_by_id(&job_id, &image_id).map(|im| {
            (im.width.max(1) as f32, im.height.max(1) as f32, im.status == LabelImageStatus::Labeling)
        }) else {
            cancel(&mut self.label.editor);
            return;
        };
        let was_moved = if is_draw {
            self.label.editor.drawing.as_ref().is_some_and(|d| d.moved)
        } else {
            self.label.editor.transforming.as_ref().is_some_and(|t| t.moved)
        };
        if self.label.mutating || locked {
            cancel(&mut self.label.editor);
            if locked && was_moved {
                self.label.review_error =
                    Some(ApiError::new("label_job_active", "The agent is labeling this image right now."));
            }
            cx.notify();
            return;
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
}
