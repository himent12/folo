//! Projective transforms, and warps with perspective.
//!
//! A destination row is a straight line across the source here too, but its source positions are not evenly spaced:
//! each one takes a division. The columns that a tile spans still follow from linear inequalities.

use super::general::WarpRow;
use super::{Affine, Plane};
use crate::simd::bilinear::{Curve, Window, sample_curve};
use std::ops::Range;

/// A 3x3 projective matrix `[a, b, c, d, e, f, g, h, i]`, row by row, mapping `(x, y)` to
/// `((a x + b y + c) / w, (d x + e y + f) / w)` with `w = g x + h y + i`.
///
/// Points with `w <= 0` lie behind the viewer and have no image.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Projective(pub [f64; 9]);

impl From<Affine> for Projective {
    crate::short_fns!(fn from(Affine([a, b, c, d, e, f]): Affine) -> Self => Projective([a, b, c, d, e, f, 0.0, 0.0, 1.0]););
}

impl From<&Affine> for Projective {
    crate::short_fns!(fn from(m: &Affine) -> Self => (*m).into(););
}

impl Projective {
    crate::short_fns! {
        pub fn tilt(px: f64, py: f64) -> Self => Projective([1.0, 0.0, 0.0, 0.0, 1.0, 0.0, px, py, 1.0]) => "The transform that tilts the plane about the origin: `w = px * x + py * y + 1`.";
        pub fn then(&self, other: &Projective) -> Projective => { let (m, o) = (self.0, other.0); Projective(std::array::from_fn(|i| (0..3).map(|k| o[i / 3 * 3 + k] * m[k * 3 + i % 3]).sum())) } => "`other ∘ self`: apply `self` first, then `other`.";
        pub fn as_affine(&self) -> Option<Affine> => { let [a, b, c, d, e, f, g, h, i] = self.0; ([g, h, i] == [0.0, 0.0, 1.0]).then_some(Affine([a, b, c, d, e, f])) } => "The same transform as an affine one, or `None` if it has perspective.";
    }

    /// The inverse transform, or `None` when the matrix is singular. A point behind the viewer of one is behind that
    /// of the other.
    pub fn inverse(&self) -> Option<Projective> {
        if let Some(affine) = self.as_affine() {
            return affine.inverse().map(Into::into);
        }
        let [a, b, c, d, e, f, g, h, i] = self.0;
        let cofactors = [
            e * i - f * h,
            c * h - b * i,
            b * f - c * e,
            f * g - d * i,
            a * i - c * g,
            c * d - a * f,
            d * h - e * g,
            b * g - a * h,
            a * e - b * d,
        ];
        let det = a * cofactors[0] + b * cofactors[3] + c * cofactors[6];
        let inverse = cofactors.map(|v| v / det);
        (det.abs() >= 1e-12 && inverse.iter().all(|v| v.is_finite())).then_some(Projective(inverse))
    }

    crate::short_fns! {
        #[inline] pub(crate) fn homogeneous(&self, x: f64, y: f64) -> [f64; 3] => { let [a, b, c, d, e, f, g, h, i] = self.0; [a * x + b * y + c, d * x + e * y + f, g * x + h * y + i] } => "The point's image before the division: `[x w, y w, w]`.";
        #[inline] pub fn apply(&self, x: f64, y: f64) -> Option<(f64, f64)> => { let [u, v, w] = self.homogeneous(x, y); (w > 0.0).then_some((u / w, v / w)) } => "Applies the transform to a point. `None` if it lies behind the viewer.";
        pub fn is_identity(&self) -> bool => self.as_affine().is_some_and(|m| m.is_identity()) => "Whether this is (numerically) the identity.";
    }
}

crate::pub_structs! {
    /// A warp with perspective, with all that its rows share worked out.
    pub(super) struct ProjectiveWarp<'p, 'a> {
        plane: &'p Plane<'a>, inv: Projective, width: usize, bounds: [i64; 4] => "Smallest rectangle `[x0, y0, x1, y1]` around the tiles.",
        disjoint: bool => "Whether no tile covers another, so that each can be read on its own.",
    }
}

impl<'p, 'a> ProjectiveWarp<'p, 'a> {
    crate::short_fns!(pub(super) fn new(plane: &'p Plane<'a>, inv: &Projective, width: usize) -> Self => { ProjectiveWarp { plane, inv: *inv, width, bounds: plane.bounds(), disjoint: plane.disjoint() } };);

    /// The columns of `curve`, as a closed interval of real numbers, whose positions lie in `[x0, y0, x1, y1]`.
    fn within(&self, curve: &Curve, [x0, y0, x1, y1]: [f64; 4]) -> [f64; 2] {
        let (mut lo, mut hi) = (0.0f64, self.width as f64 - 1.0);
        // `U / W - 0.5 >= x0` is `U - (x0 + 0.5) W >= 0` before the viewer, and linear. Two opposite ones together
        // leave no point behind the viewer.
        for (axis, limit, sign) in [(0, x0, 1.0), (0, x1, -1.0), (1, y0, 1.0), (1, y1, -1.0)] {
            let side = |v: [f64; 3]| sign * (v[axis] - (limit + 0.5) * v[2]);
            let (at_0, gain) = (side(curve.start), side(curve.step));
            if gain > 0.0 {
                lo = lo.max(-at_0 / gain);
            } else if gain < 0.0 {
                hi = hi.min(-at_0 / gain);
            } else if at_0 < 0.0 {
                hi = -1.0;
            }
        }
        [lo, hi]
    }
}

impl WarpRow for ProjectiveWarp<'_, '_> {
    fn row(&self, y: usize, flip_lr: bool, [r, g, b]: [&mut [u8]; 3]) -> Range<usize> {
        let [a, b_y, c, d, e, f, g_x, h, i] = self.inv.0;
        let yc = y as f64 + 0.5;
        let curve = Curve {
            start: [a * 0.5 + b_y * yc + c, d * 0.5 + e * yc + f, g_x * 0.5 + h * yc + i],
            step: [a, d, g_x],
        };
        // The curve's column at destination column `x` is `first + dir * x`.
        let (first, dir) = if flip_lr { (self.width as f64 - 1.0, -1.0) } else { (0.0, 1.0) };
        let columns = |[lo, hi]: [f64; 2]| if flip_lr { [first - hi, first - lo] } else { [lo, hi] };

        // The columns whose top left tap lies in the rectangle, or could with rounding, and one more on each side.
        let [x0, y0, x1, y1] = self.bounds.map(|v| v as f64);
        let [lo, hi] = columns(self.within(&curve, [x0 - 1.001, y0 - 1.001, x1 + 0.001, y1 + 0.001]));
        let start = (lo.ceil() - 1.0).clamp(0.0, self.width as f64) as usize;
        let reach = start..((hi.floor() + 2.0).clamp(0.0, self.width as f64) as usize).max(start);

        let pixels = |cols: Range<usize>, planes: &mut [&mut [u8]; 3]| {
            for x in cols {
                let at = curve.at(first + dir * x as f64);
                let px = at.map_or(self.plane.fill, |[u, v]| self.plane.sample(u, v));
                planes.iter_mut().zip(px).for_each(|(p, v)| p[x] = v);
            }
        };
        let mut planes = [r, g, b];
        let (mut inside, mut n) = ([(0usize, 0usize, 0usize); 4], 0);
        for (i, t) in self.plane.tiles.iter().enumerate().filter(|_| self.disjoint) {
            let window = window(t);
            // Whole columns in the window, less one on each side for the rounding.
            let limits = [window.lo[0], window.lo[1], window.hi[0], window.hi[1]].map(|v| v as f64);
            if limits[0] < limits[2] && limits[1] < limits[3] {
                let [lo, hi] = columns(self.within(&curve, limits));
                let (start, end) = (lo.ceil() + 1.0, hi.floor());
                if start < end {
                    inside[n] = (start as usize, end as usize, i);
                    n += 1;
                }
            }
        }
        inside[..n].sort_unstable();
        let mut done = reach.start;
        for &(start, end, i) in &inside[..n] {
            pixels(done..start, &mut planes);
            let window = window(self.plane.tiles.get(i));
            done = done.max(start);
            while done < end {
                let part = planes.each_mut().map(|p| &mut p[done..end]);
                done += sample_curve(&window, &curve, first + dir * done as f64, dir, part);
                // It stops at a pixel outside the window, and leaves short spans alone.
                let next = end.min(done + 8);
                pixels(done..next, &mut planes);
                done = next;
            }
        }
        pixels(done..reach.end, &mut planes);
        reach
    }
}

/// The part of a tile whose pixels take all their taps from it.
fn window<'a>(t: &super::Tile<'a>) -> Window<'a> {
    let at = [t.dst[0] - t.src[0], t.dst[1] - t.src[1]];
    // Loads run two bytes past the lower right tap, so the last row of an image is left out.
    let bottom = (t.dst[3] - 1).min(t.img.height as i64 - 2 + at[1]);
    Window { img: t.img, at, lo: [t.dst[0], t.dst[1]], hi: [t.dst[2] - 1, bottom] }
}
