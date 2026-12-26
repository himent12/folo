//! Interactive bounding-box editor state machine and geometry helpers for Agent Labeling:
//! local working copy (`draft`) over server `base`, bounded undo/redo history, active tool/class,
//! click-drag draw/move/resize transforms, handle hit-testing, and unsaved-change guards.

use folo_ui::{Bounds, CursorStyle, Pixels, Point, point, px};

use super::LabelImageFilter;
use crate::api::{BBox, LabelImage, label_box_revision};
use crate::app::Route;

/// Maximum undo snapshots kept per open image.
pub const MAX_HISTORY: usize = 100;
/// Minimum width and height (in image pixels) for a drawn bounding box to be committed.
pub const MIN_BOX_PX: f32 = 4.0;
/// Minimum pointer drag distance (in logical screen pixels) before a press counts as a drag.
pub const DRAG_THRESHOLD_PX: f32 = 3.0;
const MIN_BOX_TENTHS: i64 = (MIN_BOX_PX as i64) * 10;

/// Canvas pointer tool for the labeling review stage.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum EditTool {
    #[default]
    Select,
    Draw,
}

/// The 8 interactive resize handles around a selected bounding box.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ResizeHandle {
    Nw,
    N,
    Ne,
    E,
    Se,
    S,
    Sw,
    W,
}

impl ResizeHandle {
    /// Cursor shown when hovering or dragging this handle.
    pub fn cursor(self) -> CursorStyle {
        match self {
            Self::Nw | Self::Se => CursorStyle::ResizeUpLeftDownRight,
            Self::Ne | Self::Sw => CursorStyle::ResizeUpRightDownLeft,
            Self::N | Self::S => CursorStyle::ResizeUpDown,
            Self::E | Self::W => CursorStyle::ResizeLeftRight,
        }
    }
}

/// Kind of interactive transform currently in progress on a selected box.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum TransformKind {
    Move,
    Resize(ResizeHandle),
}

/// Shared pointer drag coordinates for box creation and box transforms.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DragCoords {
    pub start_img: (f32, f32),
    pub cur_img: (f32, f32),
    pub start_px: (f32, f32),
    pub cur_px: (f32, f32),
    pub moved: bool,
}

impl DragCoords {
    fn new(start_img: (f32, f32), start_px: (f32, f32)) -> Self {
        Self { start_img, cur_img: start_img, start_px, cur_px: start_px, moved: false }
    }

    fn update(&mut self, cur_img: (f32, f32), cur_px: (f32, f32)) {
        (self.cur_img, self.cur_px) = (cur_img, cur_px);
        let (dx, dy) = (cur_px.0 - self.start_px.0, cur_px.1 - self.start_px.1);
        self.moved |= dx * dx + dy * dy >= DRAG_THRESHOLD_PX * DRAG_THRESHOLD_PX;
    }

    fn delta_img(self) -> (f32, f32) {
        (self.cur_img.0 - self.start_img.0, self.cur_img.1 - self.start_img.1)
    }
}

/// Active click-drag box creation on the review canvas.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BoxDraft {
    pub drag: DragCoords,
    pub class: u32,
}

/// In-progress click-drag move or resize gesture on `draft[index]`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BoxTransform {
    pub index: usize,
    pub orig: BBox,
    pub drag: DragCoords,
    pub kind: TransformKind,
    pub start_draft_gen: u64,
}

fn apply_transform(orig: BBox, kind: TransformKind, delta: (f32, f32), img_w: f32, img_h: f32) -> BBox {
    match kind {
        TransformKind::Move => apply_box_move(orig, delta.0, delta.1, img_w, img_h),
        TransformKind::Resize(handle) => apply_box_resize(orig, handle, delta, img_w, img_h),
    }
}

impl BoxTransform {
    /// Starts a new transform gesture on `draft[index]`.
    pub fn new(
        index: usize,
        orig: BBox,
        start_img: (f32, f32),
        start_px: (f32, f32),
        kind: TransformKind,
        start_draft_gen: u64,
    ) -> Self {
        Self { index, orig, drag: DragCoords::new(start_img, start_px), kind, start_draft_gen }
    }

    /// Updates pointer coordinates; marks `moved` once travel passes `DRAG_THRESHOLD_PX`.
    pub fn update(&mut self, cur_img: (f32, f32), cur_px: (f32, f32)) {
        self.drag.update(cur_img, cur_px);
    }

    /// Computes the clamped preview/final bounding box using pointer delta from mouse-down.
    pub fn apply(&self, img_w: f32, img_h: f32) -> BBox {
        apply_transform(self.orig, self.kind, self.drag.delta_img(), img_w, img_h)
    }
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
    Shortcuts,
    Back,
    Forward,
    RlLab,
    CloseWindow,
}

/// Deferred route navigation executed on the next render frame (when `&mut Window` is available).
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum PendingRouteNav {
    Navigate(Route),
    Shortcuts,
    Back,
    Forward,
    RlLab,
    CloseWindow,
}

/// Exact structural equality for bounding-box lists (bit-exact floats).
pub fn same_boxes(a: &[BBox], b: &[BBox]) -> bool {
    a.len() == b.len()
        && a.iter().zip(b).all(|(x, y)| {
            x.class == y.class
                && [x.x1, x.y1, x.x2, x.y2].map(f32::to_bits) == [y.x1, y.y1, y.x2, y.y2].map(f32::to_bits)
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
    let axis = |lo: f32, hi: f32| {
        let a = (lo * 10.).round() as i64;
        let b = (hi * 10.).round() as i64;
        let snapped = (from_tenths(a), from_tenths(b));
        // A stored four-pixel span can subtract to 3.999998 in f32. Check its grid units
        // directly, but don't round a genuinely short freehand drag up to the minimum.
        let raw_ok = hi - lo >= MIN_BOX_PX || (lo, hi) == snapped;
        (raw_ok && b - a >= to_tenths(MIN_BOX_PX)).then_some(snapped)
    };
    let (x1, x2) = axis(x1, x2)?;
    let (y1, y2) = axis(y1, y2)?;
    Some((x1, y1, x2, y2))
}

fn to_tenths(v: f32) -> i64 {
    (f64::from(v) * 10.0).round() as i64
}

fn from_tenths(t: i64) -> f32 {
    (t as f64 / 10.0) as f32
}

fn move_axis(orig_lo: f32, orig_hi: f32, delta: f32, max_t: i64) -> (f32, f32) {
    let o1 = to_tenths(orig_lo).clamp(0, max_t);
    let span = (to_tenths(orig_hi).clamp(o1, max_t) - o1).clamp(0, max_t);
    let mut a = o1.saturating_add(to_tenths(delta)).clamp(0, max_t - span);
    let mut b = a + span;
    if (orig_hi - orig_lo) >= 1.0 && (from_tenths(b) - from_tenths(a)) < 1.0 {
        if b < max_t {
            b += 1;
        } else if a > 0 {
            a -= 1;
        }
    }
    (from_tenths(a), from_tenths(b))
}

fn resize_axis(lo: &mut i64, hi: &mut i64, delta: i64, min_span: i64, max_t: i64, mv_lo: bool, mv_hi: bool) {
    if mv_lo {
        *lo = lo.saturating_add(delta).clamp(0, (*hi - min_span).max(0));
    } else if mv_hi {
        *hi = hi.saturating_add(delta).clamp((*lo + min_span).min(max_t), max_t);
    }
}

/// Translates `orig` by `(dx, dy)` preserving its dimensions and clamping inside `[0, img_w] × [0, img_h]`.
pub fn apply_box_move(orig: BBox, dx: f32, dy: f32, img_w: f32, img_h: f32) -> BBox {
    if ![dx, dy, img_w, img_h].iter().all(|v| v.is_finite()) || img_w <= 0.0 || img_h <= 0.0 {
        return orig;
    }
    let (x1, x2) = move_axis(orig.x1, orig.x2, dx, to_tenths(img_w).max(0));
    let (y1, y2) = move_axis(orig.y1, orig.y2, dy, to_tenths(img_h).max(0));
    BBox { class: orig.class, x1, y1, x2, y2 }
}

/// Resizes `orig` by applying pointer `delta = (dx, dy)` to the edge(s) owned by `handle`.
pub fn apply_box_resize(orig: BBox, handle: ResizeHandle, delta: (f32, f32), img_w: f32, img_h: f32) -> BBox {
    use ResizeHandle::*;
    if ![delta.0, delta.1, img_w, img_h].iter().all(|v| v.is_finite())
        || img_w < MIN_BOX_PX
        || img_h < MIN_BOX_PX
    {
        return orig;
    }
    let (max_w, max_h) = (to_tenths(img_w), to_tenths(img_h));
    let (mut x1, mut x2) = (to_tenths(orig.x1).clamp(0, max_w), to_tenths(orig.x2).clamp(0, max_w));
    let (mut y1, mut y2) = (to_tenths(orig.y1).clamp(0, max_h), to_tenths(orig.y2).clamp(0, max_h));
    let (w, e) = (matches!(handle, Nw | W | Sw), matches!(handle, Ne | E | Se));
    let (n, s) = (matches!(handle, Nw | N | Ne), matches!(handle, Sw | S | Se));
    resize_axis(&mut x1, &mut x2, to_tenths(delta.0), MIN_BOX_TENTHS.min(max_w), max_w, w, e);
    resize_axis(&mut y1, &mut y2, to_tenths(delta.1), MIN_BOX_TENTHS.min(max_h), max_h, n, s);
    if x2 <= x1 || y2 <= y1 {
        return orig;
    }
    BBox {
        class: orig.class,
        x1: from_tenths(x1),
        y1: from_tenths(y1),
        x2: from_tenths(x2),
        y2: from_tenths(y2),
    }
}

/// Screen-space center positions of the 8 resize handles for `bbox` painted inside `rect`.
pub fn handle_points(
    bbox: BBox,
    rect: Bounds<Pixels>,
    dims: (f32, f32),
) -> [(ResizeHandle, Point<Pixels>); 8] {
    let (sx, sy) =
        (f32::from(rect.size.width) / dims.0.max(1.0), f32::from(rect.size.height) / dims.1.max(1.0));
    let (x1, x2) = (f32::from(rect.left()) + bbox.x1 * sx, f32::from(rect.left()) + bbox.x2 * sx);
    let (y1, y2) = (f32::from(rect.top()) + bbox.y1 * sy, f32::from(rect.top()) + bbox.y2 * sy);
    let (mx, my) = ((x1 + x2) * 0.5, (y1 + y2) * 0.5);
    [
        (ResizeHandle::Nw, point(px(x1), px(y1))),
        (ResizeHandle::Ne, point(px(x2), px(y1))),
        (ResizeHandle::Se, point(px(x2), px(y2))),
        (ResizeHandle::Sw, point(px(x1), px(y2))),
        (ResizeHandle::N, point(px(mx), px(y1))),
        (ResizeHandle::E, point(px(x2), px(my))),
        (ResizeHandle::S, point(px(mx), px(y2))),
        (ResizeHandle::W, point(px(x1), px(my))),
    ]
}

/// Returns the closest resize handle within `radius_px` logical pixels of `pos` (biasing corners).
pub fn hit_resize_handle(
    bbox: BBox,
    rect: Bounds<Pixels>,
    dims: (f32, f32),
    pos: Point<Pixels>,
    radius_px: f32,
) -> Option<ResizeHandle> {
    if rect.size.width <= px(0.) || rect.size.height <= px(0.) {
        return None;
    }
    let (r2, px_, py_) = (radius_px * radius_px, f32::from(pos.x), f32::from(pos.y));
    let handles = handle_points(bbox, rect, dims);
    // A small box still needs a draggable centre. Keep the full resize
    // radius outside the bounds, even on an image fitted to a small pane.
    let (_, nw) = handles[0];
    let (_, se) = handles[2];
    let centre_x = (nw.x + se.x) * 0.5;
    let centre_y = (nw.y + se.y) * 0.5;
    if (pos.x - centre_x).abs() < (se.x - nw.x) * 0.25 && (pos.y - centre_y).abs() < (se.y - nw.y) * 0.25 {
        return None;
    }
    handles
        .into_iter()
        .enumerate()
        .filter_map(|(i, (handle, pt))| {
            let (dx, dy) = (px_ - f32::from(pt.x), py_ - f32::from(pt.y));
            let d2 = dx * dx + dy * dy;
            (d2 <= r2).then_some((handle, if i < 4 { d2 * 0.85 } else { d2 }))
        })
        .min_by(|a, b| a.1.total_cmp(&b.1))
        .map(|(h, _)| h)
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
    // Only OS repeats of the same gesture may reuse the last undo snapshot.
    repeat: Option<(usize, TransformKind, i8, i8)>,
}

impl LabelEditor {
    /// Cancel transient gestures while keeping the draft and its undo history.
    pub(crate) fn clear_drag(&mut self) {
        self.end_nudge();
        (self.drawing, self.transforming, self.hover_handle, self.hover_move) = (None, None, None, false);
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
        let next_gen = self.draft_gen + 1;
        *self = Self { draw_class: self.draw_class, draft_gen: next_gen, ..Self::default() };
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

    /// True when the undo stack is non-empty.
    pub fn can_undo(&self) -> bool {
        !self.undo.is_empty()
    }

    /// True when the redo stack is non-empty.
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
            self.set_clean_boxes(image.boxes.clone(), true);
            self.pending_switch = None;
            return;
        }
        if same_boxes(&self.base, &image.boxes) {
            return;
        }
        if same_boxes(&self.draft, &self.base) {
            self.set_clean_boxes(image.boxes.clone(), true);
        } else if !saving {
            self.base = image.boxes.clone();
            self.changed_elsewhere = !same_boxes(&self.draft, &self.base);
            if !self.changed_elsewhere {
                self.expect_rev = label_box_revision(&self.base);
            }
        }
    }

    fn push_history(stack: &mut Vec<Vec<BBox>>, snap: Vec<BBox>) {
        stack.push(snap);
        if stack.len() > MAX_HISTORY {
            stack.remove(0);
        }
    }

    fn push_edit(&mut self, next: Vec<BBox>) -> bool {
        if same_boxes(&self.draft, &next) {
            return false;
        }
        self.clear_drag();
        let prev = std::mem::replace(&mut self.draft, next);
        Self::push_history(&mut self.undo, prev);
        self.draft_gen += 1;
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
        let dup = super::review::duplicate_box_coords(*self.draft.get(index)?, img_w, img_h)?;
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

    /// End the current key gesture when focus, selection, or editability changes.
    pub(crate) fn end_nudge(&mut self) {
        self.repeat = None;
    }

    /// Move or resize one selected box. A held arrow is a single undoable gesture.
    pub(super) fn nudge(
        &mut self,
        index: usize,
        delta: (i8, i8),
        resize: bool,
        held: bool,
        dims: (f32, f32),
    ) -> bool {
        let Some(&orig) = self.draft.get(index) else { return false };
        let (dx, dy) = delta;
        let kind = if resize {
            TransformKind::Resize(if dx != 0 { ResizeHandle::E } else { ResizeHandle::S })
        } else {
            TransformKind::Move
        };
        let gesture = (index, kind, dx, dy);
        if held && self.repeat != Some(gesture) {
            return false;
        }
        if !held {
            self.end_nudge();
        }
        let next = apply_transform(orig, kind, (f32::from(dx), f32::from(dy)), dims.0, dims.1);
        if next == orig {
            return false;
        }
        if held {
            self.draft[index] = next;
            self.draft_gen += 1;
            self.reconcile_clean(false);
        } else {
            self.update_box(index, next);
            self.repeat = Some(gesture);
        }
        true
    }

    /// Deletes `draft[index]`. Returns `true` if a box was removed.
    pub fn delete_box(&mut self, index: usize) -> bool {
        index < self.draft.len() && self.edit_draft(|next| _ = next.remove(index))
    }

    fn step_history(&mut self, undo: bool) -> bool {
        self.clear_drag();
        let (from, to) =
            if undo { (&mut self.undo, &mut self.redo) } else { (&mut self.redo, &mut self.undo) };
        let Some(target) = from.pop() else { return false };
        Self::push_history(to, std::mem::replace(&mut self.draft, target));
        self.draft_gen += 1;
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

    fn active_transform(&self, t: &BoxTransform) -> bool {
        t.drag.moved && t.start_draft_gen == self.draft_gen && t.index < self.draft.len()
    }

    /// Live preview `(index, transformed_box)` while moving or resizing past threshold.
    pub fn preview_transform(&self, img_w: f32, img_h: f32) -> Option<(usize, BBox)> {
        let t = self.transforming.as_ref().filter(|t| self.active_transform(t))?;
        Some((t.index, t.apply(img_w, img_h)))
    }

    /// Commits an active Move or Resize drag as a single undoable edit.
    pub fn finish_transform(&mut self, img_w: f32, img_h: f32) -> Option<usize> {
        let t = self.transforming.take().filter(|t| self.active_transform(t))?;
        self.update_box(t.index, t.apply(img_w, img_h)).then_some(t.index)
    }

    /// Cancels an active Move or Resize drag without modifying `draft` or undo history.
    pub fn cancel_transform(&mut self) -> bool {
        (self.hover_handle, self.hover_move) = (None, false);
        self.transforming.take().is_some()
    }

    /// Begins a click-drag box gesture on the canvas.
    pub fn begin_draw(&mut self, start_img: (f32, f32), start_px: (f32, f32), class: u32) {
        self.drawing = Some(BoxDraft { drag: DragCoords::new(start_img, start_px), class });
    }

    /// Updates an active click-drag box gesture; returns `true` if state changed.
    pub fn update_draw(&mut self, cur_img: (f32, f32), cur_px: (f32, f32)) -> bool {
        let Some(d) = self.drawing.as_mut() else { return false };
        d.drag.update(cur_img, cur_px);
        true
    }

    fn draft_bbox(d: &BoxDraft, img_w: f32, img_h: f32) -> Option<BBox> {
        let (x1, y1, x2, y2) = clamp_box_coords(d.drag.start_img, d.drag.cur_img, img_w, img_h)?;
        Some(BBox { class: d.class, x1, y1, x2, y2 })
    }

    /// Returns the live preview `BBox` while dragging, if moved past threshold and >= `MIN_BOX_PX`.
    pub fn preview_box(&self, img_w: f32, img_h: f32) -> Option<BBox> {
        Self::draft_bbox(self.drawing.as_ref().filter(|d| d.drag.moved)?, img_w, img_h)
    }

    /// Finishes an active drag gesture, committing the box if it meets minimum size.
    pub fn finish_draw(&mut self, img_w: f32, img_h: f32) -> Option<usize> {
        let d = self.drawing.take().filter(|d| d.drag.moved)?;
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
    use folo_ui::size;

    fn bb(class: u32, x1: f32, y1: f32, x2: f32, y2: f32) -> BBox {
        BBox { class, x1, y1, x2, y2 }
    }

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
            provenance: None,
        }
    }

    #[test]
    fn nudges_clamp_move_resize_and_handle_hit_geometry() {
        let mut ed = LabelEditor::default();
        ed.sync_image("job", &sample_image("img", vec![bb(1, 0., 0., 6., 7.)]), 2, false);
        let dims = (12., 12.);
        assert!(
            !ed.nudge(0, (-10, 0), false, false, dims)
                && !ed.nudge(0, (10, 0), false, true, dims)
                && !ed.can_undo()
        );
        assert!(ed.nudge(0, (10, 0), false, false, dims) && ed.draft[0] == bb(1, 6., 0., 12., 7.));
        assert!(!ed.nudge(0, (10, 0), false, true, dims));
        assert!(ed.nudge(0, (0, 10), true, false, dims) && ed.nudge(0, (-10, 0), true, false, dims));
        assert_eq!((ed.draft[0], ed.undo.len()), (bb(1, 6., 0., 10., 12.), 3));
        assert!(ed.undo() && !ed.nudge(0, (-10, 0), true, true, dims) && ed.redo());

        assert_eq!(clamp_box_coords((700., 500.), (-20., 10.24), 640., 480.), Some((0., 10.2, 640., 480.)));
        assert!(clamp_box_coords((10., 10.), (14., 14.), 640., 480.).is_some());
        for (p0, p1, w) in [
            ((10., 10.), (13., 50.), 640.),
            ((10., 10.), (50., 13.5), 640.),
            ((10.04, 10.), (13.96, 20.), 640.),
            ((10., 10.04), (20., 13.96), 640.),
            ((f32::NAN, 10.), (50., 50.), 640.),
            ((10., 10.), (50., f32::INFINITY), 640.),
            ((10., 10.), (50., 50.), 2.),
        ] {
            assert_eq!(clamp_box_coords(p0, p1, w, 480.), None);
        }

        let b = bb(1, 50., 60., 150., 140.);
        for (dx, dy, want) in [
            (25., -10., bb(1, 75., 50., 175., 130.)),
            (-200., -300., bb(1, 0., 0., 100., 80.)),
            (900., 900., bb(1, 540., 400., 640., 480.)),
            (1e30, -1e30, bb(1, 540., 0., 640., 80.)),
            (f32::NAN, 10., b),
        ] {
            assert_eq!(apply_box_move(b, dx, dy, 640., 480.), want);
        }
        assert_eq!(
            apply_box_move(bb(0, 10., 12., 12., 14.5), 5., 3., 640., 480.),
            bb(0, 15., 15., 17., 17.5)
        );
        let m1 = apply_box_move(bb(0, 0., 0., 1., 1.), 1.1, 1.1, 640., 480.);
        assert!(m1.x2 - m1.x1 >= 1.0 && m1.y2 - m1.y1 >= 1.0);

        let r = bb(2, 100., 100., 200., 200.);
        for (h, d, want) in [
            (ResizeHandle::Se, (60., 40.), bb(2, 100., 100., 260., 240.)),
            (ResizeHandle::Nw, (200., 200.), bb(2, 200. - MIN_BOX_PX, 200. - MIN_BOX_PX, 200., 200.)),
            (ResizeHandle::E, (999., 50.), bb(2, 100., 100., 640., 200.)),
            (ResizeHandle::N, (50., -150.), bb(2, 100., 0., 200., 200.)),
        ] {
            assert_eq!(apply_box_resize(r, h, d, 640., 480.), want);
        }
        let mut tr =
            BoxTransform::new(0, r, (150., 104.), (150., 104.), TransformKind::Resize(ResizeHandle::N), 1);
        tr.update((180., 104.), (180., 104.));
        assert_eq!(tr.apply(640., 480.), r);
        for x1 in [0.2_f32, 0.7, 1.2, 4.4, 4.9] {
            let c = apply_box_resize(bb(0, x1, 10., x1 + 50., 60.), ResizeHandle::E, (-100., 0.), 640., 480.);
            assert!((c.x2 - (x1 + MIN_BOX_PX)).abs() < 1e-3);
        }
        assert_eq!(
            apply_box_resize(bb(0, 10., 20., 50., 22.), ResizeHandle::E, (20., 0.), 640., 480.),
            bb(0, 10., 20., 70., 22.)
        );

        let rect = Bounds::new(point(px(0.), px(0.)), size(px(640.), px(480.)));
        let (small, hb) = (bb(0, 50., 50., 62., 62.), bb(0, 100., 100., 300., 200.));
        for (bx, p, want) in [
            (small, (56., 56.), None),
            (small, (54., 58.), None),
            (small, (63., 56.), Some(ResizeHandle::E)),
            (hb, (101., 99.), Some(ResizeHandle::Nw)),
            (hb, (200., 201.), Some(ResizeHandle::S)),
            (hb, (302., 150.), Some(ResizeHandle::E)),
            (hb, (200., 150.), None),
        ] {
            assert_eq!(hit_resize_handle(bx, rect, (640., 480.), point(px(p.0), px(p.1)), 8.0), want);
        }
    }

    #[test]
    fn editor_draw_transform_undo_redo_conflict_and_history_cap() {
        let (mut ed, b0) = (LabelEditor::default(), bb(0, 10., 20., 110., 120.));
        ed.sync_image("lb_1", &sample_image("li_1", vec![b0]), 3, false);
        assert!(!ed.is_dirty() && !ed.can_undo() && !ed.can_redo());

        ed.begin_draw((50., 50.), (100., 100.), 1);
        ed.update_draw((51., 51.), (101., 101.));
        assert!(
            ed.preview_box(640., 480.).is_none() && ed.finish_draw(640., 480.).is_none() && !ed.is_dirty()
        );

        ed.begin_draw((200., 100.), (200., 100.), 2);
        ed.update_draw((320., 240.), (260., 170.));
        assert_eq!(
            (ed.preview_box(640., 480.), ed.finish_draw(640., 480.)),
            (Some(bb(2, 200., 100., 320., 240.)), Some(1))
        );
        assert!(ed.is_dirty() && ed.draft.len() == 2);
        assert!(ed.reclassify_box(1, 1) && ed.draft[1].class == 1 && !ed.reclassify_box(1, 1));
        assert!(ed.delete_box(0) && ed.draft.len() == 1 && ed.draft[0].class == 1);
        assert!(ed.undo() && ed.draft.len() == 2 && ed.draft[1].class == 1);
        assert!(ed.undo() && ed.draft[1].class == 2);
        assert!(ed.undo() && ed.draft.len() == 1 && !ed.is_dirty() && !ed.can_undo() && ed.can_redo());
        assert!(ed.redo() && ed.draft.len() == 2 && ed.is_dirty() && ed.redo() && ed.draft[1].class == 1);
        assert!(
            ed.discard()
                && !ed.is_dirty()
                && ed.draft.len() == 1
                && ed.undo()
                && ed.is_dirty()
                && ed.draft.len() == 2
        );
        let saved = ed.draft.clone();
        ed.commit_saved(saved);
        assert!(!ed.is_dirty() && ed.can_undo());

        let b_remote = bb(2, 30., 30., 150., 150.);
        ed.sync_image("lb_1", &sample_image("li_1", vec![b_remote]), 3, false);
        assert!(ed.draft == vec![b_remote] && !ed.changed_elsewhere);
        ed.add_box(bb(1, 200., 200., 300., 300.));
        let remote_v2 = vec![b0, b_remote];
        ed.sync_image("lb_1", &sample_image("li_1", remote_v2.clone()), 3, false);
        assert!(
            ed.changed_elsewhere && ed.base == remote_v2 && ed.draft.len() == 2 && ed.draft[1].class == 1
        );
        assert_eq!(ed.base_revision(), label_box_revision(&remote_v2));

        let (m0, prev) = (bb(0, 40., 50., 140., 130.), bb(0, 70., 70., 170., 150.));
        ed.sync_image("lb_1", &sample_image("li_move", vec![m0]), 4, false);
        assert!(ed.begin_transform(0, (80., 80.), (80., 80.), TransformKind::Move));
        ed.update_transform((110., 100.), (110., 100.));
        assert_eq!(
            (ed.preview_transform(640., 480.), ed.finish_transform(640., 480.)),
            (Some((0, prev)), Some(0))
        );
        assert!(ed.draft[0] == prev && ed.is_dirty() && ed.undo.len() == 1);

        assert!(ed.begin_transform(0, (170., 150.), (170., 150.), TransformKind::Resize(ResizeHandle::Se)));
        ed.update_transform((220., 210.), (220., 210.));
        assert_eq!(
            (ed.finish_transform(640., 480.), ed.draft[0], ed.undo.len()),
            (Some(0), bb(0, 70., 70., 220., 210.), 2)
        );
        assert!(ed.begin_transform(0, (70., 70.), (70., 70.), TransformKind::Resize(ResizeHandle::Nw)));
        ed.update_transform((10., 10.), (10., 10.));
        assert!(ed.cancel_transform() && ed.draft[0].x1 == 70. && ed.undo.len() == 2);
        assert!(
            ed.undo()
                && ed.draft[0] == prev
                && ed.undo()
                && ed.draft[0] == m0
                && !ed.is_dirty()
                && ed.redo()
                && ed.draft[0] == prev
        );

        for step in 1..=(MAX_HISTORY + 25) {
            let x1 = (step % 200) as f32;
            assert!(ed.update_box(0, bb(0, x1, 50., x1 + 80., 130.)));
        }
        assert_eq!(ed.undo.len(), MAX_HISTORY);
        ed.sync_image("lb_1", &sample_image("li_2", vec![m0]), 4, false);
        assert!(!ed.can_undo() && !ed.can_redo() && !ed.is_dirty());
    }
}
