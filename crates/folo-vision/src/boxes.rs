//! Axis-aligned box types ([`Xyxy`], [`Cxcywh`]), overlap measures ([`IouKind`], [`iou`], [`ciou_eps`]), and
//! [`Letterbox`] coordinate transforms.
//!
//! Degenerate/inverted boxes (`x2 < x1` or `y2 < y1`) have zero width/height and area; every overlap function
//! returns a finite value (`0` for non-finite or empty union).

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

/// Element count above which the pairwise and elementwise helpers switch to rayon.
const PAR_THRESHOLD: usize = 1 << 15;

/// A box as corners: `(x1, y1)` top-left, `(x2, y2)` bottom-right.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Xyxy {
    /// Left edge.
    pub x1: f32,
    /// Top edge.
    pub y1: f32,
    /// Right edge.
    pub x2: f32,
    /// Bottom edge.
    pub y2: f32,
}

/// A box as centre and size.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Cxcywh {
    /// Centre x.
    pub cx: f32,
    /// Centre y.
    pub cy: f32,
    /// Width.
    pub w: f32,
    /// Height.
    pub h: f32,
}

impl Xyxy {
    /// Convert an expanded DFL box to image coordinates before suppression.
    /// Preserve the centre when a short prediction leaves less than half a pixel.
    #[inline]
    pub fn remove_dfl_margin(self, margin: u32) -> Self {
        if margin == 0 {
            return self;
        }
        let inset = |side: f32| ((side - 0.5) * 0.5).clamp(0.0, margin as f32);
        let (dx, dy) = (inset(self.width()), inset(self.height()));
        Self::new(self.x1 + dx, self.y1 + dy, self.x2 - dx, self.y2 - dy)
    }

    /// A box from its corners.
    #[inline]
    pub const fn new(x1: f32, y1: f32, x2: f32, y2: f32) -> Self {
        Self { x1, y1, x2, y2 }
    }

    /// From a `[x1, y1, x2, y2]` array.
    #[inline]
    pub const fn from_array(a: [f32; 4]) -> Self {
        Self::new(a[0], a[1], a[2], a[3])
    }

    /// As a `[x1, y1, x2, y2]` array.
    #[inline]
    pub const fn to_array(self) -> [f32; 4] {
        [self.x1, self.y1, self.x2, self.y2]
    }

    /// Width, clamped at zero for inverted boxes.
    #[inline]
    pub fn width(&self) -> f32 {
        (self.x2 - self.x1).max(0.0)
    }

    /// Height, clamped at zero for inverted boxes.
    #[inline]
    pub fn height(&self) -> f32 {
        (self.y2 - self.y1).max(0.0)
    }

    /// Area; zero for empty or inverted boxes.
    #[inline]
    pub fn area(&self) -> f32 {
        self.width() * self.height()
    }

    /// Centre point `(cx, cy)`.
    #[inline]
    pub fn center(&self) -> (f32, f32) {
        ((self.x1 + self.x2) * 0.5, (self.y1 + self.y2) * 0.5)
    }

    /// Convert to centre + size (preserves negative extents on inverted boxes).
    #[inline]
    pub fn to_cxcywh(self) -> Cxcywh {
        Cxcywh {
            cx: (self.x1 + self.x2) * 0.5,
            cy: (self.y1 + self.y2) * 0.5,
            w: self.x2 - self.x1,
            h: self.y2 - self.y1,
        }
    }

    /// Clip to the image rectangle `[0, width] x [0, height]`.
    #[inline]
    pub fn clip(self, width: f32, height: f32) -> Self {
        Self {
            x1: self.x1.clamp(0.0, width),
            y1: self.y1.clamp(0.0, height),
            x2: self.x2.clamp(0.0, width),
            y2: self.y2.clamp(0.0, height),
        }
    }

    /// Multiply x coordinates by `sx` and y coordinates by `sy`.
    #[inline]
    pub fn scale(self, sx: f32, sy: f32) -> Self {
        Self { x1: self.x1 * sx, y1: self.y1 * sy, x2: self.x2 * sx, y2: self.y2 * sy }
    }

    /// Shift by `(dx, dy)`.
    #[inline]
    pub fn translate(self, dx: f32, dy: f32) -> Self {
        Self { x1: self.x1 + dx, y1: self.y1 + dy, x2: self.x2 + dx, y2: self.y2 + dy }
    }

    /// Whether all four coordinates are finite (neither `NaN` nor `±Inf`).
    #[inline]
    pub(crate) fn is_finite(&self) -> bool {
        self.x1.is_finite() && self.y1.is_finite() && self.x2.is_finite() && self.y2.is_finite()
    }

    #[inline]
    pub(crate) fn collapsed_f64(&self) -> (f64, f64, f64, f64) {
        (self.x1 as f64, self.y1 as f64, self.x2.max(self.x1) as f64, self.y2.max(self.y1) as f64)
    }

    /// Area of the intersection with `other` (zero when disjoint or non-finite).
    #[inline]
    pub fn intersection(&self, other: &Xyxy) -> f32 {
        if !self.is_finite() || !other.is_finite() {
            return 0.0;
        }
        (self.x2.min(other.x2) - self.x1.max(other.x1)).max(0.0)
            * (self.y2.min(other.y2) - self.y1.max(other.y1)).max(0.0)
    }

    /// Whether the point lies strictly inside the box by more than `eps` on every side.
    #[inline]
    pub fn contains_point(&self, x: f32, y: f32, eps: f32) -> bool {
        (x - self.x1).min(y - self.y1).min(self.x2 - x).min(self.y2 - y) > eps
    }
}

impl Cxcywh {
    /// A box from its centre and size.
    #[inline]
    pub const fn new(cx: f32, cy: f32, w: f32, h: f32) -> Self {
        Self { cx, cy, w, h }
    }

    /// Convert to corners.
    #[inline]
    pub fn to_xyxy(self) -> Xyxy {
        let (hw, hh) = (self.w * 0.5, self.h * 0.5);
        Xyxy { x1: self.cx - hw, y1: self.cy - hh, x2: self.cx + hw, y2: self.cy + hh }
    }

    /// Area; zero for negative sizes.
    #[inline]
    pub fn area(&self) -> f32 {
        self.w.max(0.0) * self.h.max(0.0)
    }
}

impl From<Cxcywh> for Xyxy {
    fn from(b: Cxcywh) -> Self {
        b.to_xyxy()
    }
}

impl From<Xyxy> for Cxcywh {
    fn from(b: Xyxy) -> Self {
        b.to_cxcywh()
    }
}

/// Which overlap measure to compute.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum IouKind {
    /// Intersection over union, in `[0, 1]`.
    #[default]
    Iou,
    /// Generalised IoU: `IoU - (C - U) / C`; in `[-1, 1]`.
    Giou,
    /// Distance IoU: `IoU - rho² / c²`; in `[-1, 1]`.
    Diou,
    /// Complete IoU: DIoU minus `alpha * v`; in `[-1.5, 1]`.
    Ciou,
}

/// Plain IoU in `f64` for COCO/diagnostics matching (`0.0` for disjoint, degenerate, or non-finite boxes).
#[inline]
pub(crate) fn iou_f64(a: &Xyxy, b: &Xyxy) -> f64 {
    if !a.is_finite() || !b.is_finite() {
        return 0.0;
    }
    let (ax1, ay1, ax2, ay2) = (a.x1 as f64, a.y1 as f64, a.x2 as f64, a.y2 as f64);
    let (bx1, by1, bx2, by2) = (b.x1 as f64, b.y1 as f64, b.x2 as f64, b.y2 as f64);
    let (w, h) = (ax2.min(bx2) - ax1.max(bx1), ay2.min(by2) - ay1.max(by1));
    if w <= 0.0 || h <= 0.0 {
        return 0.0;
    }
    let inter = w * h;
    let union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter;
    if union > 0.0 { (inter / union).min(1.0) } else { 0.0 }
}

/// Plain IoU of two boxes. `0` when the union is empty or any coordinate is non-finite.
#[inline]
pub fn box_iou(a: &Xyxy, b: &Xyxy) -> f32 {
    if !a.is_finite() || !b.is_finite() {
        return 0.0;
    }
    let inter = a.intersection(b);
    let union = a.area() + b.area() - inter;
    if union > 0.0 { inter / union } else { 0.0 }
}

/// Overlap measure `kind` between two boxes. Symmetric, finite, and safe on degenerate/extreme boxes.
/// Inverted boxes collapse to zero extent at `(x1, y1)`; non-finite coordinates yield `0.0`.
#[inline]
pub fn iou(a: &Xyxy, b: &Xyxy, kind: IouKind) -> f32 {
    if !a.is_finite() || !b.is_finite() {
        return 0.0;
    }
    let (ax1, ay1, ax2, ay2) = a.collapsed_f64();
    let (bx1, by1, bx2, by2) = b.collapsed_f64();
    let inter = (ax2.min(bx2) - ax1.max(bx1)).max(0.0) * (ay2.min(by2) - ay1.max(by1)).max(0.0);
    let (wa, ha, wb, hb) =
        ((ax2 - ax1).max(0.0), (ay2 - ay1).max(0.0), (bx2 - bx1).max(0.0), (by2 - by1).max(0.0));
    let union = wa * ha + wb * hb - inter;
    let iou = if union > 0.0 { (inter / union) as f32 } else { 0.0 };
    if kind == IouKind::Iou {
        return iou;
    }
    let (cw, ch) = ((ax2.max(bx2) - ax1.min(bx1)).max(0.0), (ay2.max(by2) - ay1.min(by1)).max(0.0));
    match kind {
        IouKind::Iou => iou,
        IouKind::Giou => {
            let c_area = cw * ch;
            if c_area > 0.0 { (iou as f64 - (c_area - union) / c_area) as f32 } else { iou }
        }
        IouKind::Diou | IouKind::Ciou => {
            let c2 = cw * cw + ch * ch;
            let (dx, dy) = (((bx1 - ax1) + (bx2 - ax2)) * 0.5, ((by1 - ay1) + (by2 - ay2)) * 0.5);
            let dist = if c2 > 0.0 { ((dx * dx + dy * dy) / c2).min(1.0) as f32 } else { 0.0 };
            if kind == IouKind::Diou {
                return iou - dist;
            }
            let d = (wb.atan2(hb) - wa.atan2(ha)) as f32;
            let v = (4.0 / (std::f32::consts::PI * std::f32::consts::PI)) * d * d;
            let denom = v - iou + 1.0;
            let alpha = if denom > 0.0 { v / denom } else { 0.0 };
            iou - (dist + v * alpha)
        }
    }
}

/// CIoU in the exact form of `docs/MODEL.md` §7.2 (Ultralytics `bbox_iou(..., CIoU=True)` with `eps = 1e-7`).
/// Symmetric in `a` and `b`, and guarded against negative extents or `f32` overflow on extreme boxes.
#[inline]
pub fn ciou_eps(a: &Xyxy, b: &Xyxy) -> f32 {
    let normal = |b: &Xyxy| {
        b.x2 >= b.x1 && b.y2 >= b.y1 && b.x1.abs().max(b.y1.abs()).max(b.x2.abs()).max(b.y2.abs()) <= 1e15
    };
    if normal(a) && normal(b) {
        const EPS: f32 = 1e-7;
        let ((w1, h1), (w2, h2)) = ((a.x2 - a.x1, a.y2 - a.y1 + EPS), (b.x2 - b.x1, b.y2 - b.y1 + EPS));
        let inter = (a.x2.min(b.x2) - a.x1.max(b.x1)).max(0.0) * (a.y2.min(b.y2) - a.y1.max(b.y1)).max(0.0);
        let iou = inter / (w1 * h1 + w2 * h2 - inter + EPS);
        let (cw, ch) = (a.x2.max(b.x2) - a.x1.min(b.x1), a.y2.max(b.y2) - a.y1.min(b.y1));
        let c2 = cw * cw + ch * ch + EPS;
        let (dx, dy) = (b.x1 + b.x2 - a.x1 - a.x2, b.y1 + b.y2 - a.y1 - a.y2);
        let rho2 = (dx * dx + dy * dy) / 4.0;
        let at = |w: f32, h: f32| if h != 0.0 { (w / h).atan() } else { w.atan2(h) };
        let d = at(w2, h2) - at(w1, h1);
        let v = (4.0 / (std::f32::consts::PI * std::f32::consts::PI)) * d * d;
        let alpha = v / (v - iou + (1.0 + EPS)).max(EPS);
        return iou - (rho2 / c2 + v * alpha);
    }
    const EPS: f64 = 1e-7;
    let (ax1, ay1, ax2, ay2) = a.collapsed_f64();
    let (bx1, by1, bx2, by2) = b.collapsed_f64();
    let ((w1, h1), (w2, h2)) = (
        ((ax2 - ax1).max(0.0), (ay2 - ay1).max(0.0) + EPS),
        ((bx2 - bx1).max(0.0), (by2 - by1).max(0.0) + EPS),
    );
    let inter = (ax2.min(bx2) - ax1.max(bx1)).max(0.0) * (ay2.min(by2) - ay1.max(by1)).max(0.0);
    let iou = (inter / ((w1 * h1 + w2 * h2 - inter).max(0.0) + EPS)).clamp(0.0, 1.0);
    let (cw, ch) = ((ax2.max(bx2) - ax1.min(bx1)).max(0.0), (ay2.max(by2) - ay1.min(by1)).max(0.0));
    let (dx, dy) = (((bx1 - ax1) + (bx2 - ax2)) * 0.5, ((by1 - ay1) + (by2 - ay2)) * 0.5);
    let dist = ((dx * dx + dy * dy) / (cw * cw + ch * ch + EPS)).min(1.0);
    let d = w2.atan2(h2) - w1.atan2(h1);
    let v = (4.0 / (std::f64::consts::PI * std::f64::consts::PI)) * d * d;
    let alpha = v / (v - iou + (1.0 + EPS)).max(EPS);
    (iou - (dist + v * alpha)) as f32
}

/// Elementwise overlap: `out[i] = iou(a[i], b[i], kind)`.
///
/// # Panics
/// If the three slices differ in length.
pub fn iou_elementwise_into(a: &[Xyxy], b: &[Xyxy], kind: IouKind, out: &mut [f32]) {
    assert_eq!(a.len(), b.len(), "iou_elementwise: length mismatch");
    assert_eq!(a.len(), out.len(), "iou_elementwise: output length mismatch");
    if a.len() >= PAR_THRESHOLD {
        out.par_iter_mut().zip(a.par_iter().zip(b.par_iter())).for_each(|(o, (x, y))| *o = iou(x, y, kind));
    } else {
        for ((o, x), y) in out.iter_mut().zip(a).zip(b) {
            *o = iou(x, y, kind);
        }
    }
}

/// Elementwise overlap of two equal-length slices.
pub fn iou_elementwise(a: &[Xyxy], b: &[Xyxy], kind: IouKind) -> Vec<f32> {
    let mut out = vec![0.0; a.len()];
    iou_elementwise_into(a, b, kind, &mut out);
    out
}

/// Pairwise overlap matrix, row-major `[a.len(), b.len()]`: `out[i * b.len() + j] = iou(a[i], b[j], kind)`.
///
/// # Panics
/// If `out.len() != a.len() * b.len()`.
pub fn iou_matrix_into(a: &[Xyxy], b: &[Xyxy], kind: IouKind, out: &mut [f32]) {
    assert_eq!(out.len(), a.len() * b.len(), "iou_matrix: output length mismatch");
    if b.is_empty() {
        return;
    }
    let row = |(ra, orow): (&Xyxy, &mut [f32])| {
        if !ra.is_finite() {
            orow.fill(0.0);
        } else {
            for (o, rb) in orow.iter_mut().zip(b) {
                *o = iou(ra, rb, kind);
            }
        }
    };
    if out.len() >= PAR_THRESHOLD {
        a.par_iter().zip(out.par_chunks_mut(b.len())).for_each(row);
    } else {
        a.iter().zip(out.chunks_mut(b.len())).for_each(row);
    }
}

/// Pairwise overlap matrix, row-major `[a.len(), b.len()]`.
pub fn iou_matrix(a: &[Xyxy], b: &[Xyxy], kind: IouKind) -> Vec<f32> {
    let mut out = vec![0.0; a.len() * b.len()];
    iou_matrix_into(a, b, kind, &mut out);
    out
}

/// The resize + pad that maps an original image into a letterboxed network input (`original * gain + pad`).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Letterbox {
    /// Uniform scale factor from original to letterboxed pixels.
    pub gain: f32,
    /// Left padding in letterboxed pixels.
    pub pad_x: f32,
    /// Top padding in letterboxed pixels.
    pub pad_y: f32,
    /// Width of the resized (unpadded) image inside the letterbox.
    pub resized_w: u32,
    /// Height of the resized (unpadded) image inside the letterbox.
    pub resized_h: u32,
}

impl Letterbox {
    /// Fit a `src_w x src_h` image into `dst_w x dst_h`, keeping aspect ratio and centring it
    /// (Ultralytics `LetterBox` rounding: `f64` ties-to-even).
    ///
    /// # Panics
    /// If any size is zero.
    pub fn fit(src_w: u32, src_h: u32, dst_w: u32, dst_h: u32) -> Self {
        assert!(src_w > 0 && src_h > 0 && dst_w > 0 && dst_h > 0, "Letterbox::fit: zero-sized image");
        let gain = (dst_h as f64 / src_h as f64).min(dst_w as f64 / src_w as f64);
        let (new_w, new_h) =
            ((src_w as f64 * gain).round_ties_even(), (src_h as f64 * gain).round_ties_even());
        Self {
            gain: gain as f32,
            pad_x: ((dst_w as f64 - new_w) / 2.0 - 0.1).round_ties_even().max(0.0) as f32,
            pad_y: ((dst_h as f64 - new_h) / 2.0 - 0.1).round_ties_even().max(0.0) as f32,
            resized_w: new_w as u32,
            resized_h: new_h as u32,
        }
    }

    /// Map a box from original-image pixels into letterboxed pixels.
    #[inline]
    pub fn forward(&self, b: Xyxy) -> Xyxy {
        b.scale(self.gain, self.gain).translate(self.pad_x, self.pad_y)
    }

    /// Map a box from letterboxed pixels back to original-image pixels (unclipped).
    #[inline]
    pub fn inverse(&self, b: Xyxy) -> Xyxy {
        let inv = 1.0 / self.gain;
        b.translate(-self.pad_x, -self.pad_y).scale(inv, inv)
    }

    /// Map a box back to original pixels and clip it to `src_w x src_h`.
    #[inline]
    pub fn inverse_clipped(&self, b: Xyxy, src_w: u32, src_h: u32) -> Xyxy {
        self.inverse(b).clip(src_w as f32, src_h as f32)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ALL_KINDS: [IouKind; 4] = [IouKind::Iou, IouKind::Giou, IouKind::Diou, IouKind::Ciou];
    const fn bx(x1: f32, y1: f32, x2: f32, y2: f32) -> Xyxy {
        Xyxy::new(x1, y1, x2, y2)
    }
    fn close(a: f32, b: f32, tol: f32) -> bool {
        (a - b).abs() <= tol
    }

    #[test]
    fn conversions_degenerate_and_letterbox() {
        let b = bx(10., 20., 50., 80.);
        let c = b.to_cxcywh();
        assert_eq!(
            (c, c.to_xyxy(), Xyxy::from(c), Xyxy::from_array(b.to_array())),
            (Cxcywh::new(30., 50., 40., 60.), b, b, b)
        );
        assert_eq!((b.area(), c.area(), bx(10., 10., 5., 20.).area()), (2400., 2400., 0.));
        assert_eq!(bx(-5., -5., 700., 300.).clip(640., 480.), bx(0., 0., 640., 300.));

        let lb = Letterbox::fit(1280, 720, 640, 640);
        assert_eq!((lb.gain, lb.pad_x, lb.pad_y, lb.resized_w, lb.resized_h), (0.5, 0., 140., 640, 360));
        let box0 = bx(100., 200., 300., 400.);
        let f = lb.forward(box0);
        assert_eq!((f, lb.inverse(f)), (bx(50., 240., 150., 340.), box0));
        let lb2 = Letterbox::fit(1280, 854, 640, 640);
        assert_eq!((lb2.pad_y, lb2.inverse_clipped(bx(-10., 0., 700., 640.), 1280, 854).x2), (106., 1280.));
        let lb3 = Letterbox::fit(1280, 853, 640, 640);
        assert_eq!((lb3.resized_w, lb3.resized_h, lb3.pad_y), (640, 426, 107.));
    }

    #[test]
    fn iou_hand_computed_variants() {
        let (a, b, u, vb) = (bx(0., 0., 2., 2.), bx(1., 0., 3., 2.), bx(0., 0., 1., 1.), bx(2., 0., 3., 1.));
        assert!(close(box_iou(&a, &b), 1. / 3., 1e-7) && box_iou(&u, &vb) == 0.);
        for (x, y, k, want) in [
            (a, b, IouKind::Giou, 1. / 3.),
            (a, b, IouKind::Diou, 1. / 3. - 1. / 13.),
            (a, b, IouKind::Ciou, 1. / 3. - 1. / 13.),
            (u, vb, IouKind::Giou, -1. / 3.),
            (u, vb, IouKind::Diou, -0.4),
        ] {
            assert!(close(iou(&x, &y, k), want, 1e-7));
        }
        let (p, q) = (bx(0., 0., 2., 2.), bx(0., 0., 2., 4.));
        let d = (0.5f64).atan() - std::f64::consts::FRAC_PI_4;
        let v = 4. / (std::f64::consts::PI * std::f64::consts::PI) * d * d;
        let want = (0.5 - (1. / 20. + v * (v / (v + 0.5)))) as f32;
        assert!(
            close(iou(&p, &q, IouKind::Ciou), want, 1e-6) && close(iou(&q, &p, IouKind::Ciou), want, 1e-6)
        );
    }

    #[test]
    fn identical_degenerate_and_nonfinite_cases() {
        let (a, pt, ln, inv) =
            (bx(3., 4., 9., 12.), bx(5., 5., 5., 5.), bx(0., 5., 10., 5.), bx(10., 10., 0., 0.));
        assert!(ALL_KINDS.iter().all(|&k| iou(&a, &a, k) == 1.0));
        let cases = [
            (pt, pt),
            (pt, ln),
            (ln, a),
            (inv, a),
            (inv, inv),
            (pt, a),
            (bx(100., 0., 0., 10.), bx(0., 0., 1., 10.)),
            (bx(0., 0., 1., 10.), bx(5., 500., -300., 0.)),
            (bx(100., 0., 100., 0.), bx(100., 0., 100.000_01, 0.)),
            (bx(0., 0., 1e-25, 1e-25), bx(2e-25, 0., 3e-25, 1e-25)),
            (bx(0., 0., 1e25, 1e25), bx(0.5e25, 0., 1.5e25, 1e25)),
        ];
        for (x, y) in cases {
            for (k, lo) in
                [(IouKind::Iou, 0.), (IouKind::Giou, -1.), (IouKind::Diou, -1.), (IouKind::Ciou, -1.5)]
            {
                let v = iou(&x, &y, k);
                assert!(v.is_finite() && (lo..=1.).contains(&v) && v == iou(&y, &x, k));
            }
            let ce = ciou_eps(&x, &y);
            assert!(ce.is_finite() && (-1.5..=1.).contains(&ce) && (ce - ciou_eps(&y, &x)).abs() <= 1e-3);
        }
        assert!(cases[..cases.len() - 1].iter().all(|(x, y)| box_iou(x, y) == 0.0));
        let huge = bx(0., 0., 1e25, 1e25);
        assert_eq!(
            (iou(&huge, &huge, IouKind::Iou), iou_matrix(&[huge], &[huge], IouKind::Iou)),
            (1.0, vec![1.0])
        );

        let v = bx(0., 0., 10., 10.);
        for bad in [
            bx(f32::NAN, 1., 9., 9.),
            bx(1., f32::NAN, 9., 9.),
            bx(1., 1., f32::NAN, 9.),
            bx(1., 1., 9., f32::NAN),
            bx(f32::INFINITY, 1., 9., 9.),
            bx(1., 1., 9., f32::NEG_INFINITY),
        ] {
            assert_eq!(
                (
                    v.intersection(&bad),
                    bad.intersection(&v),
                    box_iou(&v, &bad),
                    box_iou(&bad, &v),
                    box_iou(&bad, &bad)
                ),
                (0., 0., 0., 0., 0.)
            );
            for k in ALL_KINDS {
                assert_eq!((iou(&v, &bad, k), iou(&bad, &v, k)), (0.0, 0.0));
                assert_eq!(iou_matrix(&[v, bad], &[bad, v], k), [0.0, 1.0, 0.0, 0.0]);
            }
        }
    }

    #[test]
    fn matrix_and_elementwise_agree_with_scalar() {
        let a: Vec<_> =
            (0..7).map(|i| bx(i as f32, i as f32 * 0.5, i as f32 * 1.3 + 4., i as f32 * 0.5 + 3.)).collect();
        let b: Vec<_> = (0..5).map(|i| bx(2. * i as f32, 1., 2. * i as f32 + 3., 4. + i as f32)).collect();
        for k in ALL_KINDS {
            let (m, e) = (iou_matrix(&a, &b, k), iou_elementwise(&a[..5], &b, k));
            assert!(a.iter().enumerate().all(|(i, x)| b.iter().enumerate().all(|(j, y)| close(
                m[i * b.len() + j],
                iou(x, y, k),
                1e-6
            ))));
            assert!((0..5).all(|i| e[i] == iou(&a[i], &b[i], k)));
        }
        assert!(iou_matrix(&a, &[], IouKind::Iou).is_empty());
    }
}
