//! Geometry and pointer-handle helpers for interactive bounding-box Move and Resize in Agent Labeling.

use folo_ui::{Bounds, CursorStyle, Pixels, Point, point, px};

use super::editor::{DRAG_THRESHOLD_PX, MIN_BOX_PX};
use crate::api::BBox;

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

/// In-progress click-drag move or resize gesture on `draft[index]`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BoxTransform {
    pub index: usize,
    pub orig: BBox,
    pub start_img: (f32, f32),
    pub cur_img: (f32, f32),
    pub start_px: (f32, f32),
    pub cur_px: (f32, f32),
    pub kind: TransformKind,
    pub start_draft_gen: u64,
    pub moved: bool,
}

impl BoxTransform {
    pub fn new(
        index: usize,
        orig: BBox,
        start_img: (f32, f32),
        start_px: (f32, f32),
        kind: TransformKind,
        start_draft_gen: u64,
    ) -> Self {
        Self {
            index,
            orig,
            start_img,
            cur_img: start_img,
            start_px,
            cur_px: start_px,
            kind,
            start_draft_gen,
            moved: false,
        }
    }

    /// Updates pointer coordinates; marks `moved` once travel passes `DRAG_THRESHOLD_PX`.
    pub fn update(&mut self, cur_img: (f32, f32), cur_px: (f32, f32)) {
        self.cur_img = cur_img;
        self.cur_px = cur_px;
        let (dx, dy) = (cur_px.0 - self.start_px.0, cur_px.1 - self.start_px.1);
        if dx * dx + dy * dy >= DRAG_THRESHOLD_PX * DRAG_THRESHOLD_PX {
            self.moved = true;
        }
    }

    /// Computes the clamped preview/final bounding box using pointer delta from mouse-down.
    pub fn apply(&self, img_w: f32, img_h: f32) -> BBox {
        let (dx, dy) = (self.cur_img.0 - self.start_img.0, self.cur_img.1 - self.start_img.1);
        match self.kind {
            TransformKind::Move => apply_box_move(self.orig, dx, dy, img_w, img_h),
            TransformKind::Resize(handle) => apply_box_resize(self.orig, handle, (dx, dy), img_w, img_h),
        }
    }
}

const MIN_BOX_TENTHS: i64 = (MIN_BOX_PX as i64) * 10;

fn to_tenths(v: f32) -> i64 {
    (f64::from(v) * 10.0).round() as i64
}

fn from_tenths(t: i64) -> f32 {
    (t as f64 / 10.0) as f32
}

fn move_axis(orig_lo: f32, orig_hi: f32, delta: f32, max_t: i64) -> (f32, f32) {
    let o1 = to_tenths(orig_lo).clamp(0, max_t);
    let o2 = to_tenths(orig_hi).clamp(o1, max_t);
    let span = (o2 - o1).clamp(0, max_t);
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
    if ![delta.0, delta.1, img_w, img_h].iter().all(|v| v.is_finite())
        || img_w < MIN_BOX_PX
        || img_h < MIN_BOX_PX
    {
        return orig;
    }
    let (max_w, max_h) = (to_tenths(img_w), to_tenths(img_h));
    let (mut x1, mut x2) = (to_tenths(orig.x1).clamp(0, max_w), to_tenths(orig.x2).clamp(0, max_w));
    let (mut y1, mut y2) = (to_tenths(orig.y1).clamp(0, max_h), to_tenths(orig.y2).clamp(0, max_h));
    resize_axis(
        &mut x1,
        &mut x2,
        to_tenths(delta.0),
        MIN_BOX_TENTHS.min(max_w),
        max_w,
        matches!(handle, ResizeHandle::Nw | ResizeHandle::W | ResizeHandle::Sw),
        matches!(handle, ResizeHandle::Ne | ResizeHandle::E | ResizeHandle::Se),
    );
    resize_axis(
        &mut y1,
        &mut y2,
        to_tenths(delta.1),
        MIN_BOX_TENTHS.min(max_h),
        max_h,
        matches!(handle, ResizeHandle::Nw | ResizeHandle::N | ResizeHandle::Ne),
        matches!(handle, ResizeHandle::Sw | ResizeHandle::S | ResizeHandle::Se),
    );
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
    let sx = f32::from(rect.size.width) / dims.0.max(1.0);
    let sy = f32::from(rect.size.height) / dims.1.max(1.0);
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
    handle_points(bbox, rect, dims)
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

#[cfg(test)]
mod tests {
    use super::*;
    use folo_ui::size;

    #[test]
    fn apply_box_move_preserves_size_and_clamps_to_image_bounds() {
        let b = BBox { class: 1, x1: 50.0, y1: 60.0, x2: 150.0, y2: 140.0 };
        assert_eq!(
            apply_box_move(b, 25.0, -10.0, 640.0, 480.0),
            BBox { class: 1, x1: 75.0, y1: 50.0, x2: 175.0, y2: 130.0 }
        );
        assert_eq!(
            apply_box_move(b, -200.0, -300.0, 640.0, 480.0),
            BBox { class: 1, x1: 0.0, y1: 0.0, x2: 100.0, y2: 80.0 }
        );
        assert_eq!(
            apply_box_move(b, 900.0, 900.0, 640.0, 480.0),
            BBox { class: 1, x1: 540.0, y1: 400.0, x2: 640.0, y2: 480.0 }
        );
        let tiny = BBox { class: 0, x1: 10.0, y1: 12.0, x2: 12.0, y2: 14.5 };
        assert_eq!(
            apply_box_move(tiny, 5.0, 3.0, 640.0, 480.0),
            BBox { class: 0, x1: 15.0, y1: 15.0, x2: 17.0, y2: 17.5 }
        );
        let one_px = BBox { class: 0, x1: 0.0, y1: 0.0, x2: 1.0, y2: 1.0 };
        let moved_one = apply_box_move(one_px, 1.1, 1.1, 640.0, 480.0);
        assert!(moved_one.x2 - moved_one.x1 >= 1.0, "moved 1px box width must stay >= 1.0: {moved_one:?}");
        assert!(moved_one.y2 - moved_one.y1 >= 1.0, "moved 1px box height must stay >= 1.0: {moved_one:?}");
        assert_eq!(
            apply_box_move(b, 1e30, -1e30, 640.0, 480.0),
            BBox { class: 1, x1: 540.0, y1: 0.0, x2: 640.0, y2: 80.0 }
        );
        assert_eq!(apply_box_move(b, f32::NAN, 10.0, 640.0, 480.0), b);
    }

    #[test]
    fn apply_box_resize_clamps_and_enforces_min_size_across_handles() {
        let b = BBox { class: 2, x1: 100.0, y1: 100.0, x2: 200.0, y2: 200.0 };
        assert_eq!(
            apply_box_resize(b, ResizeHandle::Se, (60.0, 40.0), 640.0, 480.0),
            BBox { class: 2, x1: 100.0, y1: 100.0, x2: 260.0, y2: 240.0 }
        );
        assert_eq!(
            apply_box_resize(b, ResizeHandle::Nw, (200.0, 200.0), 640.0, 480.0),
            BBox { class: 2, x1: 200.0 - MIN_BOX_PX, y1: 200.0 - MIN_BOX_PX, x2: 200.0, y2: 200.0 }
        );
        assert_eq!(
            apply_box_resize(b, ResizeHandle::E, (999.0, 50.0), 640.0, 480.0),
            BBox { class: 2, x1: 100.0, y1: 100.0, x2: 640.0, y2: 200.0 }
        );
        assert_eq!(
            apply_box_resize(b, ResizeHandle::N, (50.0, -150.0), 640.0, 480.0),
            BBox { class: 2, x1: 100.0, y1: 0.0, x2: 200.0, y2: 200.0 }
        );
        let mut tr = BoxTransform::new(
            0,
            b,
            (150.0, 104.0),
            (150.0, 104.0),
            TransformKind::Resize(ResizeHandle::N),
            1,
        );
        tr.update((180.0, 104.0), (180.0, 104.0));
        assert_eq!(tr.apply(640.0, 480.0), b, "horizontal drag on N must not move top edge");
        for x1 in [0.2_f32, 0.7, 1.2, 4.4, 4.9] {
            let frac = BBox { class: 0, x1, y1: 10.0, x2: x1 + 50.0, y2: 60.0 };
            let clamped = apply_box_resize(frac, ResizeHandle::E, (-100.0, 0.0), 640.0, 480.0);
            assert!(
                (clamped.x2 - (x1 + MIN_BOX_PX)).abs() < 1e-3,
                "x1={x1} must hold at MIN_BOX_PX: {clamped:?}"
            );
        }
        let thin = BBox { class: 0, x1: 10.0, y1: 20.0, x2: 50.0, y2: 22.0 };
        assert_eq!(
            apply_box_resize(thin, ResizeHandle::E, (20.0, 0.0), 640.0, 480.0),
            BBox { class: 0, x1: 10.0, y1: 20.0, x2: 70.0, y2: 22.0 }
        );
    }

    #[test]
    fn hit_resize_handle_detects_corners_and_edges() {
        let b = BBox { class: 0, x1: 100.0, y1: 100.0, x2: 300.0, y2: 200.0 };
        let rect = Bounds::new(point(px(0.), px(0.)), size(px(640.), px(480.)));
        assert_eq!(
            hit_resize_handle(b, rect, (640., 480.), point(px(101.), px(99.)), 8.0),
            Some(ResizeHandle::Nw)
        );
        assert_eq!(
            hit_resize_handle(b, rect, (640., 480.), point(px(200.), px(201.)), 8.0),
            Some(ResizeHandle::S)
        );
        assert_eq!(
            hit_resize_handle(b, rect, (640., 480.), point(px(302.), px(150.)), 8.0),
            Some(ResizeHandle::E)
        );
        assert_eq!(hit_resize_handle(b, rect, (640., 480.), point(px(200.), px(150.)), 8.0), None);
    }
}
