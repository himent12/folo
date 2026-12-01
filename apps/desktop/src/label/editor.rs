//! Interactive bounding-box editor state machine for Agent Labeling: local working copy (`draft`)
//! over server `base`, bounded undo/redo history, active tool/class, live drag preview, and
//! unsaved-changes / concurrent-SSE guards.

use crate::api::{BBox, LabelImage, label_box_revision};
use crate::app::Route;

use super::editor_geom::{BoxTransform, ResizeHandle, TransformKind};
use super::state::LabelImageFilter;

/// Maximum undo snapshots kept per open image.
pub const MAX_HISTORY: usize = 100;

/// Minimum width and height (in image pixels) for a drawn bounding box to be committed.
pub const MIN_BOX_PX: f32 = 4.0;

/// Minimum pointer drag distance (in logical screen pixels) before a press counts as a box draw
/// rather than a click.
pub const DRAG_THRESHOLD_PX: f32 = 3.0;

/// Canvas pointer tool for the labeling review stage.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum EditTool {
    #[default]
    Select,
    Draw,
}

/// Active click-drag box creation on the review canvas.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BoxDraft {
    pub start_img: (f32, f32),
    pub cur_img: (f32, f32),
    pub start_px: (f32, f32),
    pub cur_px: (f32, f32),
    pub class: u32,
    pub moved: bool,
}

/// Deferred navigation/filter action awaiting user choice when unsaved box edits exist.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum PendingImageSwitch {
    SelectImage(String),
    JumpToImage { image_id: String, clear_filters: bool },
    Step(i32),
    SetFilter(LabelImageFilter),
    SetClassFilter(Option<u32>),
    Navigate(Route),
    Back,
    Forward,
    CloseWindow,
}

/// Deferred route navigation executed on the next render frame (when `&mut Window` is available).
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum PendingRouteNav {
    Navigate(Route),
    Back,
    Forward,
    CloseWindow,
}

/// Exact structural equality for bounding-box lists (bit-exact floats).
pub fn same_boxes(a: &[BBox], b: &[BBox]) -> bool {
    a.len() == b.len()
        && a.iter().zip(b).all(|(x, y)| {
            x.class == y.class
                && x.x1.to_bits() == y.x1.to_bits()
                && x.y1.to_bits() == y.y1.to_bits()
                && x.x2.to_bits() == y.x2.to_bits()
                && x.y2.to_bits() == y.y2.to_bits()
        })
}

/// Normalizes and clamps two image-space corner points to `[0, img_w] × [0, img_h]`, rounding to
/// 0.1 px and returning `None` if non-finite or smaller than [`MIN_BOX_PX`] on either axis.
pub fn clamp_box_coords(
    p0: (f32, f32),
    p1: (f32, f32),
    img_w: f32,
    img_h: f32,
) -> Option<(f32, f32, f32, f32)> {
    if ![p0.0, p0.1, p1.0, p1.1, img_w, img_h].iter().all(|v| v.is_finite())
        || img_w < MIN_BOX_PX
        || img_h < MIN_BOX_PX
    {
        return None;
    }
    let (x1, x2) = (p0.0.min(p1.0).clamp(0.0, img_w), p0.0.max(p1.0).clamp(0.0, img_w));
    let (y1, y2) = (p0.1.min(p1.1).clamp(0.0, img_h), p0.1.max(p1.1).clamp(0.0, img_h));
    if (x2 - x1) < MIN_BOX_PX || (y2 - y1) < MIN_BOX_PX {
        return None;
    }
    let r = |v: f32| (v * 10.0).round() / 10.0;
    let (x1, y1, x2, y2) = (r(x1), r(y1), r(x2), r(y2));
    ((x2 - x1) >= MIN_BOX_PX && (y2 - y1) >= MIN_BOX_PX).then_some((x1, y1, x2, y2))
}

/// Local draft, undo/redo stacks, active drawing class/tool, and live drag preview.
#[derive(Clone, Debug, Default)]
pub struct LabelEditor {
    pub job_id: Option<String>,
    pub image_id: Option<String>,
    pub base: Vec<BBox>,
    pub expect_rev: String,
    pub draft: Vec<BBox>,
    pub draft_gen: u64,
    pub undo: Vec<Vec<BBox>>,
    pub redo: Vec<Vec<BBox>>,
    pub tool: EditTool,
    pub draw_class: u32,
    pub drawing: Option<BoxDraft>,
    pub transforming: Option<BoxTransform>,
    pub hover_handle: Option<ResizeHandle>,
    pub hover_move: bool,
    pub changed_elsewhere: bool,
    pub pending_switch: Option<PendingImageSwitch>,
}

impl LabelEditor {
    pub(super) fn clear_drag(&mut self) {
        self.drawing = None;
        self.transforming = None;
        self.hover_handle = None;
        self.hover_move = false;
    }

    fn set_clean_boxes(&mut self, boxes: Vec<BBox>, clear_history: bool) {
        self.expect_rev = label_box_revision(&boxes);
        self.base = boxes.clone();
        self.draft = boxes;
        self.draft_gen += 1;
        if clear_history {
            self.undo.clear();
            self.redo.clear();
        } else {
            self.pending_switch = None;
        }
        self.clear_drag();
        self.changed_elsewhere = false;
    }

    fn load_boxes(&mut self, boxes: Vec<BBox>) {
        self.set_clean_boxes(boxes, true);
    }

    fn reconcile_clean(&mut self, clear_switch: bool) {
        if !self.is_dirty() {
            self.changed_elsewhere = false;
            if clear_switch {
                self.pending_switch = None;
            }
            self.expect_rev = label_box_revision(&self.base);
        }
    }

    /// Clears all draft, history, and drag state (on job switch, route exit, or backend reset).
    pub fn reset(&mut self) {
        self.job_id = None;
        self.image_id = None;
        self.base.clear();
        self.expect_rev.clear();
        self.draft.clear();
        self.draft_gen += 1;
        self.undo.clear();
        self.redo.clear();
        self.tool = EditTool::Select;
        self.clear_drag();
        self.changed_elsewhere = false;
        self.pending_switch = None;
    }

    /// True when bound to `(job_id, image_id)`.
    pub fn is_for(&self, job_id: &str, image_id: &str) -> bool {
        self.job_id.as_deref() == Some(job_id) && self.image_id.as_deref() == Some(image_id)
    }

    /// True when the local working copy differs from the server's `base`.
    pub fn is_dirty(&self) -> bool {
        self.image_id.is_some() && !same_boxes(&self.draft, &self.base)
    }

    /// True when bound to `(job_id, image_id)` and holding unsaved edits.
    pub fn is_dirty_for(&self, job_id: &str, image_id: &str) -> bool {
        self.is_for(job_id, image_id) && !same_boxes(&self.draft, &self.base)
    }

    pub fn can_undo(&self) -> bool {
        !self.undo.is_empty()
    }

    pub fn can_redo(&self) -> bool {
        !self.redo.is_empty()
    }

    /// The revision of `base`, sent as `UpdateLabelImage::expect` so stale overwrites are caught.
    pub fn base_revision(&self) -> String {
        label_box_revision(&self.base)
    }

    /// The revision of the current `draft`, used to bind box selection safely.
    pub fn draft_revision(&self) -> String {
        label_box_revision(&self.draft)
    }

    /// Active drawing class clamped to `0..num_classes`.
    pub fn clamped_draw_class(&self, num_classes: usize) -> u32 {
        if num_classes == 0 { 0 } else { self.draw_class.min((num_classes - 1) as u32) }
    }

    /// Synchronizes the editor with the currently displayed server `image`.
    pub fn sync_image(&mut self, job_id: &str, image: &LabelImage, num_classes: usize, saving: bool) {
        self.draw_class = self.clamped_draw_class(num_classes);
        if !self.is_for(job_id, &image.id) {
            self.job_id = Some(job_id.to_string());
            self.image_id = Some(image.id.clone());
            self.load_boxes(image.boxes.clone());
            self.pending_switch = None;
            return;
        }
        if same_boxes(&self.base, &image.boxes) {
            return;
        }
        if same_boxes(&self.draft, &self.base) {
            self.load_boxes(image.boxes.clone());
        } else if !saving {
            self.base = image.boxes.clone();
            self.changed_elsewhere = !same_boxes(&self.draft, &self.base);
            if !self.changed_elsewhere {
                self.expect_rev = label_box_revision(&self.base);
            }
        }
    }

    fn push_edit(&mut self, next: Vec<BBox>) -> bool {
        if same_boxes(&self.draft, &next) {
            return false;
        }
        self.clear_drag();
        self.undo.push(std::mem::replace(&mut self.draft, next));
        self.draft_gen += 1;
        if self.undo.len() > MAX_HISTORY {
            self.undo.remove(0);
        }
        self.redo.clear();
        self.pending_switch = None;
        self.reconcile_clean(false);
        true
    }

    fn edit_draft(&mut self, f: impl FnOnce(&mut Vec<BBox>)) -> bool {
        let mut next = self.draft.clone();
        f(&mut next);
        self.push_edit(next)
    }

    /// Appends a newly drawn box to `draft` and returns its index.
    pub fn add_box(&mut self, bbox: BBox) -> usize {
        self.edit_draft(|next| next.push(bbox));
        self.draft.len() - 1
    }

    /// Appends `boxes` to `draft` as one atomic undo step and returns how many were added.
    pub fn add_boxes_atomic(&mut self, boxes: Vec<BBox>) -> usize {
        let added = boxes.len();
        if added > 0 && self.edit_draft(|next| next.extend(boxes)) { added } else { 0 }
    }

    /// Duplicates `draft[index]` with smart edge-aware offset, pushing one undo step.
    pub fn duplicate_box(&mut self, index: usize, img_w: f32, img_h: f32) -> Option<usize> {
        let dup = super::sequence::duplicate_box_coords(*self.draft.get(index)?, img_w, img_h)?;
        Some(self.add_box(dup))
    }

    /// Updates `draft[index].class = class`. Returns `true` if the class actually changed.
    pub fn reclassify_box(&mut self, index: usize, class: u32) -> bool {
        self.draft.get(index).is_some_and(|b| b.class != class)
            && self.edit_draft(|next| next[index].class = class)
    }

    /// Replaces `draft[index]` with `next_box` (used by Move and Resize), pushing one undo step.
    pub fn update_box(&mut self, index: usize, next_box: BBox) -> bool {
        index < self.draft.len() && self.edit_draft(|next| next[index] = next_box)
    }

    /// Deletes `draft[index]`. Returns `true` if a box was removed.
    pub fn delete_box(&mut self, index: usize) -> bool {
        index < self.draft.len()
            && self.edit_draft(|next| {
                next.remove(index);
            })
    }

    fn step_history(&mut self, undo: bool) -> bool {
        self.clear_drag();
        let (from, to) =
            if undo { (&mut self.undo, &mut self.redo) } else { (&mut self.redo, &mut self.undo) };
        let Some(target) = from.pop() else { return false };
        to.push(std::mem::replace(&mut self.draft, target));
        self.draft_gen += 1;
        if to.len() > MAX_HISTORY {
            to.remove(0);
        }
        self.reconcile_clean(true);
        true
    }

    /// Steps back one edit (`Ctrl+Z`).
    pub fn undo(&mut self) -> bool {
        self.step_history(true)
    }

    /// Steps forward one edit (`Ctrl+Shift+Z` / `Ctrl+Y`).
    pub fn redo(&mut self) -> bool {
        self.step_history(false)
    }

    /// Reverts `draft` back to `base` (undoable for normal edits; clears history on conflict).
    pub fn discard(&mut self) -> bool {
        self.clear_drag();
        self.pending_switch = None;
        let was_conflict = std::mem::take(&mut self.changed_elsewhere);
        self.expect_rev = label_box_revision(&self.base);
        let base = self.base.clone();
        if was_conflict {
            let changed = !same_boxes(&self.draft, &base);
            self.draft = base;
            self.draft_gen += 1;
            self.undo.clear();
            self.redo.clear();
            changed
        } else {
            self.push_edit(base)
        }
    }

    /// Marks the current draft as saved while preserving the undo stack.
    pub fn commit_saved(&mut self, saved_boxes: Vec<BBox>) {
        self.set_clean_boxes(saved_boxes, false);
    }

    /// Begins a Move or Resize drag on `draft[index]`.
    pub fn begin_transform(
        &mut self,
        index: usize,
        start_img: (f32, f32),
        start_px: (f32, f32),
        kind: TransformKind,
    ) -> bool {
        let Some(&orig) = self.draft.get(index) else { return false };
        self.drawing = None;
        self.transforming = Some(BoxTransform::new(index, orig, start_img, start_px, kind, self.draft_gen));
        true
    }

    /// Updates an active Move or Resize drag; returns `true` when active.
    pub fn update_transform(&mut self, cur_img: (f32, f32), cur_px: (f32, f32)) -> bool {
        let Some(t) = self.transforming.as_mut() else { return false };
        if t.start_draft_gen != self.draft_gen {
            self.transforming = None;
            return false;
        }
        t.update(cur_img, cur_px);
        true
    }

    /// Live preview `(index, transformed_box)` while moving or resizing past threshold.
    pub fn preview_transform(&self, img_w: f32, img_h: f32) -> Option<(usize, BBox)> {
        let t = self.transforming.as_ref()?;
        (t.moved && t.start_draft_gen == self.draft_gen && t.index < self.draft.len())
            .then(|| (t.index, t.apply(img_w, img_h)))
    }

    /// Commits an active Move or Resize drag as a single undoable edit.
    pub fn finish_transform(&mut self, img_w: f32, img_h: f32) -> Option<usize> {
        let t = self.transforming.take()?;
        if !t.moved || t.start_draft_gen != self.draft_gen || t.index >= self.draft.len() {
            return None;
        }
        self.update_box(t.index, t.apply(img_w, img_h)).then_some(t.index)
    }

    /// Cancels an active Move or Resize drag without modifying `draft` or undo history.
    pub fn cancel_transform(&mut self) -> bool {
        self.hover_handle = None;
        self.hover_move = false;
        self.transforming.take().is_some()
    }

    /// Begins a click-drag box gesture on the canvas.
    pub fn begin_draw(&mut self, start_img: (f32, f32), start_px: (f32, f32), class: u32) {
        self.drawing =
            Some(BoxDraft { start_img, cur_img: start_img, start_px, cur_px: start_px, class, moved: false });
    }

    /// Updates an active click-drag box gesture; returns `true` if state changed.
    pub fn update_draw(&mut self, cur_img: (f32, f32), cur_px: (f32, f32)) -> bool {
        let Some(d) = self.drawing.as_mut() else { return false };
        d.cur_img = cur_img;
        d.cur_px = cur_px;
        let (dx, dy) = (cur_px.0 - d.start_px.0, cur_px.1 - d.start_px.1);
        if dx * dx + dy * dy >= DRAG_THRESHOLD_PX * DRAG_THRESHOLD_PX {
            d.moved = true;
        }
        true
    }

    fn draft_bbox(d: &BoxDraft, img_w: f32, img_h: f32) -> Option<BBox> {
        let (x1, y1, x2, y2) = clamp_box_coords(d.start_img, d.cur_img, img_w, img_h)?;
        Some(BBox { class: d.class, x1, y1, x2, y2 })
    }

    /// Returns the live preview `BBox` while dragging, if moved past threshold and >= `MIN_BOX_PX`.
    pub fn preview_box(&self, img_w: f32, img_h: f32) -> Option<BBox> {
        Self::draft_bbox(self.drawing.as_ref().filter(|d| d.moved)?, img_w, img_h)
    }

    /// Finishes an active drag gesture, committing the box if it meets minimum size.
    pub fn finish_draw(&mut self, img_w: f32, img_h: f32) -> Option<usize> {
        let d = self.drawing.take().filter(|d| d.moved)?;
        Some(self.add_box(Self::draft_bbox(&d, img_w, img_h)?))
    }

    /// Cancels an active drag gesture without modifying `draft`.
    pub fn cancel_draw(&mut self) -> bool {
        self.drawing.take().is_some()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::{LabelImageStatus, LabelSource};

    fn sample_image(id: &str, boxes: Vec<BBox>) -> LabelImage {
        LabelImage {
            id: id.into(),
            file: format!("{id}.jpg"),
            width: 640,
            height: 480,
            status: LabelImageStatus::Labeled,
            boxes,
            source: Some(LabelSource::Agent),
            error: None,
            reviewed: false,
        }
    }

    #[test]
    fn clamp_box_coords_orders_clamps_rounds_and_rejects_tiny_or_non_finite() {
        let got = clamp_box_coords((700.0, 500.0), (-20.0, 10.24), 640.0, 480.0).unwrap();
        assert_eq!(got, (0.0, 10.2, 640.0, 480.0));
        assert_eq!(clamp_box_coords((10.0, 10.0), (13.0, 50.0), 640.0, 480.0), None);
        assert_eq!(clamp_box_coords((10.0, 10.0), (50.0, 13.5), 640.0, 480.0), None);
        assert!(clamp_box_coords((10.0, 10.0), (14.0, 14.0), 640.0, 480.0).is_some());
        assert_eq!(clamp_box_coords((f32::NAN, 10.0), (50.0, 50.0), 640.0, 480.0), None);
        assert_eq!(clamp_box_coords((10.0, 10.0), (50.0, f32::INFINITY), 640.0, 480.0), None);
        assert_eq!(clamp_box_coords((10.0, 10.0), (50.0, 50.0), 2.0, 480.0), None);
    }

    #[test]
    fn draw_relabel_delete_undo_redo_and_discard_state_machine() {
        let mut ed = LabelEditor::default();
        let b0 = BBox { class: 0, x1: 10.0, y1: 20.0, x2: 110.0, y2: 120.0 };
        ed.sync_image("lb_1", &sample_image("li_1", vec![b0]), 3, false);
        assert!(!ed.is_dirty() && !ed.can_undo() && !ed.can_redo());

        ed.begin_draw((50.0, 50.0), (100.0, 100.0), 1);
        ed.update_draw((51.0, 51.0), (101.0, 101.0));
        assert!(ed.preview_box(640.0, 480.0).is_none());
        assert_eq!(ed.finish_draw(640.0, 480.0), None);
        assert!(!ed.is_dirty());

        ed.begin_draw((200.0, 100.0), (200.0, 100.0), 2);
        ed.update_draw((320.0, 240.0), (260.0, 170.0));
        assert_eq!(
            ed.preview_box(640.0, 480.0).expect("live preview"),
            BBox { class: 2, x1: 200.0, y1: 100.0, x2: 320.0, y2: 240.0 }
        );
        assert_eq!(ed.finish_draw(640.0, 480.0), Some(1));
        assert!(ed.is_dirty() && ed.draft.len() == 2);

        assert!(ed.reclassify_box(1, 1) && ed.draft[1].class == 1);
        assert!(!ed.reclassify_box(1, 1), "no-op reclassify does not push undo");
        assert!(ed.delete_box(0) && ed.draft.len() == 1 && ed.draft[0].class == 1);

        assert!(ed.undo() && ed.draft.len() == 2 && ed.draft[1].class == 1);
        assert!(ed.undo() && ed.draft[1].class == 2);
        assert!(ed.undo() && ed.draft.len() == 1 && !ed.is_dirty() && !ed.can_undo() && ed.can_redo());

        assert!(ed.redo() && ed.draft.len() == 2 && ed.is_dirty());
        assert!(ed.redo() && ed.draft[1].class == 1);

        assert!(ed.discard() && !ed.is_dirty() && ed.draft.len() == 1);
        assert!(ed.undo(), "Discard can be undone");
        assert!(ed.is_dirty() && ed.draft.len() == 2);

        let saved = ed.draft.clone();
        ed.commit_saved(saved);
        assert!(!ed.is_dirty() && ed.can_undo());
    }

    #[test]
    fn remote_sse_update_preserves_dirty_draft_and_flags_conflict() {
        let mut ed = LabelEditor::default();
        let b0 = BBox { class: 0, x1: 10.0, y1: 10.0, x2: 100.0, y2: 100.0 };
        let b_remote = BBox { class: 2, x1: 30.0, y1: 30.0, x2: 150.0, y2: 150.0 };
        ed.sync_image("lb_1", &sample_image("li_1", vec![b0]), 3, false);

        ed.sync_image("lb_1", &sample_image("li_1", vec![b_remote]), 3, false);
        assert_eq!(ed.draft, vec![b_remote]);
        assert!(!ed.changed_elsewhere);

        ed.add_box(BBox { class: 1, x1: 200.0, y1: 200.0, x2: 300.0, y2: 300.0 });
        assert!(ed.is_dirty());
        let remote_v2 = vec![b0, b_remote];
        ed.sync_image("lb_1", &sample_image("li_1", remote_v2.clone()), 3, false);
        assert!(ed.changed_elsewhere);
        assert_eq!(ed.base, remote_v2);
        assert_eq!(ed.draft.len(), 2);
        assert_eq!(ed.draft[1].class, 1, "user draft box stays intact");
        assert_eq!(ed.base_revision(), label_box_revision(&remote_v2));
    }

    #[test]
    fn move_resize_undo_redo_cancel_and_bounded_history_cap() {
        let mut ed = LabelEditor::default();
        let b0 = BBox { class: 0, x1: 40.0, y1: 50.0, x2: 140.0, y2: 130.0 };
        ed.sync_image("lb_1", &sample_image("li_1", vec![b0]), 4, false);

        assert!(ed.begin_transform(0, (80.0, 80.0), (80.0, 80.0), TransformKind::Move));
        ed.update_transform((110.0, 100.0), (110.0, 100.0));
        let (idx, prev) = ed.preview_transform(640.0, 480.0).expect("move preview");
        assert_eq!((idx, prev), (0, BBox { class: 0, x1: 70.0, y1: 70.0, x2: 170.0, y2: 150.0 }));
        assert_eq!(ed.finish_transform(640.0, 480.0), Some(0));
        assert!(ed.draft[0] == prev && ed.is_dirty() && ed.undo.len() == 1);

        assert!(ed.begin_transform(
            0,
            (170.0, 150.0),
            (170.0, 150.0),
            TransformKind::Resize(ResizeHandle::Se)
        ));
        ed.update_transform((220.0, 210.0), (220.0, 210.0));
        assert_eq!(ed.finish_transform(640.0, 480.0), Some(0));
        assert_eq!(ed.draft[0], BBox { class: 0, x1: 70.0, y1: 70.0, x2: 220.0, y2: 210.0 });
        assert_eq!(ed.undo.len(), 2);

        assert!(ed.begin_transform(0, (70.0, 70.0), (70.0, 70.0), TransformKind::Resize(ResizeHandle::Nw)));
        ed.update_transform((10.0, 10.0), (10.0, 10.0));
        assert!(ed.cancel_transform() && ed.draft[0].x1 == 70.0 && ed.undo.len() == 2);

        assert!(ed.undo() && ed.draft[0] == prev);
        assert!(ed.undo() && ed.draft[0] == b0 && !ed.is_dirty());
        assert!(ed.redo() && ed.draft[0] == prev);

        for step in 1..=(MAX_HISTORY + 25) {
            let x1 = (step % 200) as f32;
            assert!(ed.update_box(0, BBox { class: 0, x1, y1: 50.0, x2: x1 + 80.0, y2: 130.0 }));
        }
        assert_eq!(ed.undo.len(), MAX_HISTORY);

        ed.sync_image("lb_1", &sample_image("li_2", vec![b0]), 4, false);
        assert!(!ed.can_undo() && !ed.can_redo() && !ed.is_dirty());
    }
}
