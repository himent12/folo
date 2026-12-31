//! Affine and projective transforms and a fast bilinear warp for 8-bit RGB images.
//!
//! Coordinates are continuous with pixel `i` covering `[i, i + 1)`, so the same matrix maps both pixel positions
//! and box corners. The warp inverts the matrix, steps the source position along each destination row in 16.16
//! fixed point and samples with 11-bit bilinear weights; rows run in parallel.
//!
//! The source is a [`Plane`] of inline tiles, read from the tiles themselves: no mosaic canvas is painted. Warps without
//! rotation or shear take the faster path of `rows.rs`, other affine ones that of `general.rs`, to the same bytes, and
//! those with perspective that of `projective.rs`.

mod general;
mod projective;
mod rows;

use crate::buffers::ScratchU8;
use crate::image::Image;
use crate::par::for_bands;
use crate::simd::bilinear::{WBITS, WONE, bilerp_px};
use crate::simd::hsv::{HsvTables, rgb_row_to_planar_fused};
use crate::simd::{PlanarDst, assert_image_data, for_planar_bands, rgb_len};
use general::{LineWarp, warp_general, warp_general_fused};
pub use projective::Projective;
use projective::ProjectiveWarp;
use rows::{rows_fit, warp_rows, warp_rows_fused};

/// A 2x3 affine matrix `[a, b, c, d, e, f]` mapping `(x, y)` to `(a x + b y + c, d x + e y + f)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Affine(pub [f64; 6]);

impl Default for Affine {
    fn default() -> Self {
        Affine::IDENTITY
    }
}

impl Affine {
    /// The identity transform.
    pub const IDENTITY: Affine = Affine([1.0, 0.0, 0.0, 0.0, 1.0, 0.0]);

    /// Translation by `(tx, ty)`.
    pub fn translate(tx: f64, ty: f64) -> Self {
        Affine([1.0, 0.0, tx, 0.0, 1.0, ty])
    }

    /// Scale about the origin.
    pub fn scale(sx: f64, sy: f64) -> Self {
        Affine([sx, 0.0, 0.0, 0.0, sy, 0.0])
    }

    /// Rotation about the origin by `degrees`, counter-clockwise on screen (y points down), as OpenCV does.
    pub fn rotate(degrees: f64) -> Self {
        let (s, c) = degrees.to_radians().sin_cos();
        Affine([c, s, 0.0, -s, c, 0.0])
    }

    /// Shear: `x += tan(sx_deg) * y`, `y += tan(sy_deg) * x`.
    pub fn shear(sx_deg: f64, sy_deg: f64) -> Self {
        Affine([1.0, sx_deg.to_radians().tan(), 0.0, sy_deg.to_radians().tan(), 1.0, 0.0])
    }

    /// `other ∘ self`: apply `self` first, then `other`.
    pub fn then(&self, other: &Affine) -> Affine {
        let ([a, b, c, d, e, f], [p, q, r, s, t, u]) = (self.0, other.0);
        Affine([
            p * a + q * d,
            p * b + q * e,
            p * c + q * f + r,
            s * a + t * d,
            s * b + t * e,
            s * c + t * f + u,
        ])
    }

    /// Determinant of the linear part (area scale factor).
    pub fn det(&self) -> f64 {
        let [a, b, _, d, e, _] = self.0;
        a * e - b * d
    }

    /// The inverse transform, or `None` when the matrix is singular.
    pub fn inverse(&self) -> Option<Affine> {
        let [a, b, c, d, e, f] = self.0;
        let det = self.det();
        if det.abs() < 1e-12 {
            return None;
        }
        let (ia, ib, id, ie) = (e / det, -b / det, -d / det, a / det);
        Some(Affine([ia, ib, -(ia * c + ib * f), id, ie, -(id * c + ie * f)]))
    }

    /// Applies the transform to a point.
    #[inline]
    pub fn apply(&self, x: f64, y: f64) -> (f64, f64) {
        let [a, b, c, d, e, f] = self.0;
        (a * x + b * y + c, d * x + e * y + f)
    }

    /// Whether this is (numerically) the identity.
    pub fn is_identity(&self) -> bool {
        self.0.iter().zip(Affine::IDENTITY.0).all(|(a, b)| (a - b).abs() < 1e-9)
    }
}

/// Fraction bits of source positions.
const FRAC: u32 = 16;
const FONE: f64 = (1u32 << FRAC) as f64;

/// An image placed on a [`Plane`]: plane pixel `(x, y)` in `[x0, x1) x [y0, y1)` is `(x - x0 + sx, y - y0 + sy)`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Tile<'a> {
    pub img: &'a Image,
    pub dst: [i64; 4],
    pub src: [i64; 2],
}

/// Inline storage for up to 4 tiles on a [`Plane`], avoiding a heap `Vec` allocation per image.
#[derive(Clone, Debug)]
pub(crate) struct PlaneTiles<'a> {
    items: [Option<Tile<'a>>; 4],
    len: usize,
}

impl<'a> PlaneTiles<'a> {
    #[inline]
    pub(crate) const fn new() -> Self {
        PlaneTiles { items: [None; 4], len: 0 }
    }

    #[inline]
    pub(crate) const fn single(tile: Tile<'a>) -> Self {
        PlaneTiles { items: [Some(tile), None, None, None], len: 1 }
    }

    #[inline]
    pub(crate) fn push(&mut self, tile: Tile<'a>) {
        assert!(self.len < 4, "PlaneTiles holds at most 4 tiles");
        self.items[self.len] = Some(tile);
        self.len += 1;
    }

    #[inline]
    pub(crate) fn iter(&self) -> impl Iterator<Item = &Tile<'a>> {
        self.items[..self.len].iter().map(|t| t.as_ref().expect("len matches populated slots"))
    }

    #[inline]
    fn get(&self, idx: usize) -> &Tile<'a> {
        self.items[idx].as_ref().expect("tile index in bounds")
    }
}

/// A warp's source: tiles on an endless plane of colour `fill`, of which `width x height` from the origin is the
/// source image. A plane pixel no tile covers is `fill`.
#[derive(Clone, Debug)]
pub(crate) struct Plane<'a> {
    pub width: u32,
    pub height: u32,
    pub fill: [u8; 3],
    pub tiles: PlaneTiles<'a>,
}

#[inline]
fn tile_span(t: &Tile<'_>, y: i64, x0: i64, x1: i64) -> Option<(i64, i64)> {
    let (a, b) = (t.dst[0].max(x0), t.dst[2].min(x1));
    (y >= t.dst[1] && y < t.dst[3] && a < b).then_some((a, b))
}

#[inline]
fn copy_tile_span(t: &Tile<'_>, y: i64, a: i64, b: i64, x0: i64, out: &mut [u8]) {
    let (sx, sy) = ((a - t.dst[0] + t.src[0]) as usize, (y - t.dst[1] + t.src[1]) as usize);
    let len = (b - a) as usize * 3;
    out[(a - x0) as usize * 3..][..len].copy_from_slice(&t.img.data[sy * t.img.stride() + sx * 3..][..len]);
}

impl<'a> Plane<'a> {
    pub fn image(img: &'a Image, fill: [u8; 3]) -> Self {
        let tile = Tile { img, dst: [0, 0, img.width as i64, img.height as i64], src: [0, 0] };
        Plane { width: img.width, height: img.height, fill, tiles: PlaneTiles::single(tile) }
    }

    /// Writes plane row `y`, columns `x0 .. x0 + out.len() / 3`, into `out`, filling only uncovered gaps.
    pub(crate) fn row(&self, y: i64, x0: i64, out: &mut [u8]) {
        let x1 = x0 + (out.len() / 3) as i64;
        let (mut spans, mut n) = ([(0i64, 0i64, 0usize); 4], 0usize);
        for (idx, t) in self.tiles.iter().enumerate() {
            if let Some((a, b)) = tile_span(t, y, x0, x1) {
                spans[n] = (a, b, idx);
                n += 1;
            }
        }
        if n == 0 {
            fill_rgb(out, self.fill);
            return;
        }
        spans[..n].sort_unstable_by_key(|s| s.0);
        if spans[..n].windows(2).any(|w| w[0].1 > w[1].0) {
            fill_rgb(out, self.fill);
            for t in self.tiles.iter() {
                if let Some((a, b)) = tile_span(t, y, x0, x1) {
                    copy_tile_span(t, y, a, b, x0, out);
                }
            }
            return;
        }
        let mut cursor = x0;
        for &(a, b, idx) in &spans[..n] {
            if a > cursor {
                fill_rgb(&mut out[(cursor - x0) as usize * 3..(a - x0) as usize * 3], self.fill);
            }
            copy_tile_span(self.tiles.get(idx), y, a, b, x0, out);
            cursor = b;
        }
        if cursor < x1 {
            fill_rgb(&mut out[(cursor - x0) as usize * 3..], self.fill);
        }
    }

    /// Borrows a contiguous slice straight from a single tile when one covers all of `[x0, x0 + len / 3)` at row `y`.
    #[inline]
    pub(crate) fn row_ref_direct(&self, y: i64, x0: i64, len: usize) -> Option<&'a [u8]> {
        if len == 0 {
            return Some(&[]);
        }
        let x1 = x0 + (len / 3) as i64;
        for t in self.tiles.iter() {
            let [tx0, ty0, tx1, ty1] = t.dst;
            if y >= ty0 && y < ty1 && tx0 <= x0 && tx1 >= x1 {
                let (sx, sy) = ((x0 - tx0 + t.src[0]) as usize, (y - ty0 + t.src[1]) as usize);
                return Some(&t.img.data[sy * t.img.stride() + sx * 3..][..len]);
            }
        }
        None
    }

    /// The pixel at `(x, y)`, of the last tile that covers it.
    #[inline]
    fn px(&self, x: i64, y: i64) -> [u8; 3] {
        let tile = self.tiles.iter().filter(|t| {
            let [x0, y0, x1, y1] = t.dst;
            x >= x0 && x < x1 && y >= y0 && y < y1
        });
        tile.last().map_or(self.fill, |t| {
            let (sx, sy) = ((x - t.dst[0] + t.src[0]) as usize, (y - t.dst[1] + t.src[1]) as usize);
            let at = sy * t.img.stride() + sx * 3;
            [t.img.data[at], t.img.data[at + 1], t.img.data[at + 2]]
        })
    }

    /// The colour at a 16.16 fixed-point position, each tap from whichever tile covers it.
    #[inline]
    fn sample(&self, fu: i64, fv: i64) -> [u8; 3] {
        let (ix, iy) = (fu >> FRAC, fv >> FRAC);
        let near = self
            .tiles
            .iter()
            .any(|t| ix + 1 >= t.dst[0] && ix < t.dst[2] && iy + 1 >= t.dst[1] && iy < t.dst[3]);
        if !near {
            return self.fill;
        }
        let taps = [(ix, iy), (ix + 1, iy), (ix, iy + 1), (ix + 1, iy + 1)];
        bilerp_px(taps.map(|(x, y)| self.px(x, y)), weight(fu), weight(fv))
    }

    /// Smallest rectangle `[x0, y0, x1, y1]` around the tiles.
    fn bounds(&self) -> [i64; 4] {
        let around =
            |a: [i64; 4], b: [i64; 4]| [a[0].min(b[0]), a[1].min(b[1]), a[2].max(b[2]), a[3].max(b[3])];
        self.tiles.iter().map(|t| t.dst).reduce(around).unwrap_or([0; 4])
    }

    /// Whether no tile covers another, so that each can be read on its own.
    fn disjoint(&self) -> bool {
        (0..self.tiles.len).all(|i| !self.overlapped(i))
    }

    /// Whether tile `i` shares a pixel with another one, so that it cannot be read on its own.
    fn overlapped(&self, i: usize) -> bool {
        let t = self.tiles.get(i).dst;
        let hits = |u: [i64; 4]| (0..2).all(|axis| t[axis] < u[axis + 2] && u[axis] < t[axis + 2]);
        self.tiles.iter().enumerate().any(|(j, u)| j != i && hits(u.dst))
    }

    /// The `width x height` source image itself, written in one pass without pre-filling pixels covered by tiles.
    pub fn render(&self) -> Image {
        let stride = (self.width as usize).checked_mul(3).expect("plane row stride overflow");
        let total = stride.checked_mul(self.height as usize).expect("plane image size overflow");
        let mut img = Image { width: self.width, height: self.height, data: crate::buffers::scratch(total) };
        if !img.data.is_empty() {
            for_bands(&mut img.data, stride, |y0, band| {
                for (i, row) in band.chunks_exact_mut(stride).enumerate() {
                    self.row((y0 + i) as i64, 0, row);
                }
            });
        }
        img
    }
}

#[inline]
fn fill_rgb(out: &mut [u8], fill: [u8; 3]) {
    if fill[0] == fill[1] && fill[1] == fill[2] {
        out.fill(fill[0]);
    } else {
        out.as_chunks_mut::<3>().0.fill(fill);
    }
}

/// Contiguous sub-range `[x0, x1) ⊆ [0, width)` where `lo <= f0 + x * df < hi_excl`.
#[inline]
fn linear_range(f0: i128, df: i128, lo: i128, hi_excl: i128, width: usize) -> (usize, usize) {
    if lo >= hi_excl || width == 0 {
        return (0, 0);
    }
    if df == 0 {
        return if f0 >= lo && f0 < hi_excl { (0, width) } else { (0, 0) };
    }
    let w = width as i128;
    let (x0, x1) = if df > 0 {
        (
            if f0 >= lo { 0 } else { (lo - f0 + df - 1) / df },
            if f0 >= hi_excl { 0 } else { (hi_excl - f0 + df - 1) / df },
        )
    } else {
        let ad = -df;
        (if f0 < hi_excl { 0 } else { (f0 - hi_excl) / ad + 1 }, if f0 < lo { 0 } else { (f0 - lo) / ad + 1 })
    };
    let a = x0.clamp(0, w) as usize;
    (a, x1.clamp(a as i128, w) as usize)
}

/// Warps `src` by `m` (source → destination) into a `width x height` image; uncovered pixels get `border`.
pub fn warp_affine(src: &Image, m: &Affine, width: u32, height: u32, border: [u8; 3]) -> Image {
    warp_projective(src, &m.into(), width, height, border)
}

/// [`warp_affine`] with a projective transform. Pixels behind the viewer get `border` too.
pub fn warp_projective(src: &Image, m: &Projective, width: u32, height: u32, border: [u8; 3]) -> Image {
    warp_plane(&Plane::image(src, border), m, width, height)
}

/// Warps `plane` by `m` into a `width x height` image without rendering the plane.
pub(crate) fn warp_plane(plane: &Plane, m: &Projective, width: u32, height: u32) -> Image {
    plane.tiles.iter().for_each(|t| assert_image_data(t.img));
    let (w, h) = (width as usize, height as usize);
    if w == 0 || h == 0 {
        return Image { width, height, data: Vec::new() };
    }
    let mut out = crate::buffers::scratch(rgb_len(w, h));
    let Some(inv) = m.inverse() else {
        fill_rgb(&mut out, plane.fill);
        return Image { width, height, data: out };
    };
    match inv.as_affine() {
        Some(inv) if rows_fit(&inv, w) => warp_rows(plane, &inv, w, &mut out),
        Some(inv) => warp_general(&LineWarp::new(plane, &inv, w), plane.fill, w, &mut out),
        None => warp_general(&ProjectiveWarp::new(plane, &inv, w), plane.fill, w, &mut out),
    }
    Image { width, height, data: out }
}

/// Single-pass L1-fused `warp_plane → optional HSV → optional flips → planar (u8 or f32/255)`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn warp_plane_fused(
    plane: &Plane,
    m: &Projective,
    width: u32,
    height: u32,
    hsv: Option<&HsvTables>,
    flip_ud: bool,
    flip_lr: bool,
    dst: &mut PlanarDst<'_>,
) {
    plane.tiles.iter().for_each(|t| assert_image_data(t.img));
    let (w, h) = (width as usize, height as usize);
    if w == 0 || h == 0 {
        return;
    }
    let fill_post = hsv.map_or(plane.fill, |t| t.apply_pixel(plane.fill));
    if m.is_identity() && (plane.width, plane.height) == (width, height) {
        for_planar_bands(dst, w, h, |dy0, band| {
            let mut scratch = ScratchU8::empty();
            for bi in 0..band.rows(w) {
                let src_y = if flip_ud { h - 1 - (dy0 + bi) } else { dy0 + bi } as i64;
                let mut drow = band.row_slices(bi, w);
                let row = match plane.row_ref_direct(src_y, 0, w * 3) {
                    Some(direct) => direct,
                    None => {
                        let buf = scratch.ensure(w * 3);
                        plane.row(src_y, 0, buf);
                        buf
                    }
                };
                rgb_row_to_planar_fused(row, hsv, flip_lr, &mut drow);
            }
        });
        return;
    }
    let Some(inv) = m.inverse() else {
        (0..h).for_each(|dy| dst.row_slices(dy, w).fill_range(0, w, fill_post));
        return;
    };
    match inv.as_affine() {
        Some(inv) if rows_fit(&inv, w) => {
            warp_rows_fused(plane, &inv, w, h, fill_post, hsv, flip_ud, flip_lr, dst);
        }
        Some(inv) => {
            let warp = LineWarp::new(plane, &inv, w);
            warp_general_fused(&warp, w, h, fill_post, hsv, flip_ud, flip_lr, dst);
        }
        None => {
            let warp = ProjectiveWarp::new(plane, &inv, w);
            warp_general_fused(&warp, w, h, fill_post, hsv, flip_ud, flip_lr, dst);
        }
    }
}

/// Advances a 16.16 fixed-point position `f0` by `x * df` using widened `i128` arithmetic.
#[inline]
pub(crate) fn step_fp(f0: i64, x: usize, df: i64) -> i64 {
    (f0 as i128 + x as i128 * df as i128) as i64
}

/// The 11-bit bilinear weight of a 16.16 fixed-point position.
#[inline]
fn weight(f: i64) -> u32 {
    ((f >> (FRAC - WBITS)) & (WONE as i64 - 1)) as u32
}

#[cfg(test)]
mod tests;
