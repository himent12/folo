//! Affine transforms and a fast bilinear warp for 8-bit RGB images.
//!
//! Coordinates are continuous with pixel `i` covering `[i, i + 1)`, so the same matrix maps both pixel positions
//! and box corners. The warp inverts the matrix, steps the source position along each destination row in 16.16
//! fixed point and samples with 11-bit bilinear weights; rows run in parallel.
//!
//! When the source position does not move vertically along a destination row (no rotation or shear), every pixel of
//! a destination row reads the same two source rows, so the warp blends those two rows once into `u32` sums and
//! interpolates along them, reading its source as a [`Plane`] of inline tiles without painting a mosaic canvas.

use crate::buffers::{ScratchU8, ScratchU32, scratch_u8};
use crate::image::Image;
use crate::par::{for_bands, for_rows};
use crate::simd::bilinear::{
    ROUND, SHIFT, WBITS, WONE, vblend_rgb_to_rgba32, vshift_rgb_to_rgba32, warp_general_interior_to_rgb,
    warp_hinterp_interior_to_rgb,
};
use crate::simd::hsv::{HsvTables, rgb_row_to_planar_fused, warp_interior_to_planar_fused};
use crate::simd::{PlanarDst, assert_image_data, for_planar_bands};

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

const FRAC: u32 = 16;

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

    #[inline]
    fn single_tile(&self) -> Option<&Tile<'a>> {
        (self.len == 1).then(|| self.get(0))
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
            self.overlay_tiles(y, x0, out);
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

    #[inline]
    fn overlay_tiles(&self, y: i64, x0: i64, out: &mut [u8]) {
        let x1 = x0 + (out.len() / 3) as i64;
        for t in self.tiles.iter() {
            if let Some((a, b)) = tile_span(t, y, x0, x1) {
                copy_tile_span(t, y, a, b, x0, out);
            }
        }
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

fn with_plane_image(plane: &Plane, f: impl FnOnce(&Image)) {
    match plane.tiles.single_tile() {
        Some(t)
            if t.dst == [0, 0, plane.width as i64, plane.height as i64]
                && t.src == [0, 0]
                && (t.img.width, t.img.height) == (plane.width, plane.height) =>
        {
            f(t.img)
        }
        _ => {
            let rendered = plane.render();
            f(&rendered);
            crate::buffers::recycle(rendered.data);
        }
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
    warp_plane(&Plane::image(src, border), m, width, height)
}

/// Warps `plane` by `m` into a `width x height` image without rendering the plane when the row path applies.
pub(crate) fn warp_plane(plane: &Plane, m: &Affine, width: u32, height: u32) -> Image {
    plane.tiles.iter().for_each(|t| assert_image_data(t.img));
    let (w, h) = (width as usize, height as usize);
    if w == 0 || h == 0 {
        return Image { width, height, data: Vec::new() };
    }
    let mut out = crate::buffers::scratch(w * h * 3);
    let Some(inv) = m.inverse() else {
        fill_rgb(&mut out, plane.fill);
        return Image { width, height, data: out };
    };
    if rows_fit(&inv, w, h) {
        warp_rows(plane, &inv, w, &mut out);
    } else {
        with_plane_image(plane, |img| warp_general(img, &inv, w, plane.fill, &mut out));
    }
    Image { width, height, data: out }
}

/// Single-pass L1-fused `warp_plane → optional HSV → optional flips → planar (u8 or f32/255)`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn warp_plane_fused(
    plane: &Plane,
    m: &Affine,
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
    if rows_fit(&inv, w, h) {
        warp_rows_fused(plane, &inv, w, h, fill_post, hsv, flip_ud, flip_lr, dst);
    } else {
        with_plane_image(plane, |img| {
            warp_general_fused(img, &inv, w, h, plane.fill, hsv, flip_ud, flip_lr, dst)
        });
    }
}

#[derive(Clone, Copy)]
struct SrcView<'a> {
    data: &'a [u8],
    w: i64,
    h: i64,
    stride: usize,
    border: [u8; 3],
}

impl<'a> SrcView<'a> {
    fn new(src: &'a Image, border: [u8; 3]) -> Self {
        assert_image_data(src);
        SrcView { data: &src.data, w: src.width as i64, h: src.height as i64, stride: src.stride(), border }
    }

    #[inline]
    fn px(&self, x: i64, y: i64) -> [u8; 3] {
        if x >= 0 && y >= 0 && x < self.w && y < self.h {
            let o = y as usize * self.stride + x as usize * 3;
            [self.data[o], self.data[o + 1], self.data[o + 2]]
        } else {
            self.border
        }
    }
}

#[inline(always)]
fn bilerp_px(c: [[u8; 3]; 4], wx: u32, wy: u32) -> [u8; 3] {
    let (iwx, iwy) = (WONE - wx, WONE - wy);
    std::array::from_fn(|ch| {
        let t = c[0][ch] as u32 * iwx + c[1][ch] as u32 * wx;
        let u = c[2][ch] as u32 * iwx + c[3][ch] as u32 * wx;
        ((t * iwy + u * wy + ROUND) >> SHIFT) as u8
    })
}

#[inline]
fn warp_general_scalar_span(src: SrcView<'_>, mut fu: i64, mut fv: i64, du: i64, dv: i64, row: &mut [u8]) {
    for px in row.as_chunks_mut::<3>().0.iter_mut() {
        let (ix, iy) = (fu >> FRAC, fv >> FRAC);
        let (wx, wy) = (
            ((fu >> (FRAC - WBITS)) & (WONE as i64 - 1)) as u32,
            ((fv >> (FRAC - WBITS)) & (WONE as i64 - 1)) as u32,
        );
        (fu, fv) = (fu + du, fv + dv);
        *px = if ix >= 0 && iy >= 0 && ix + 1 < src.w && iy + 1 < src.h {
            let o = iy as usize * src.stride + ix as usize * 3;
            let (r0, r1) = (&src.data[o..o + 6], &src.data[o + src.stride..o + src.stride + 6]);
            bilerp_px(
                [[r0[0], r0[1], r0[2]], [r0[3], r0[4], r0[5]], [r1[0], r1[1], r1[2]], [r1[3], r1[4], r1[5]]],
                wx,
                wy,
            )
        } else if ix < -1 || iy < -1 || ix >= src.w || iy >= src.h {
            src.border
        } else {
            bilerp_px(
                [src.px(ix, iy), src.px(ix + 1, iy), src.px(ix, iy + 1), src.px(ix + 1, iy + 1)],
                wx,
                wy,
            )
        };
    }
}

/// Advances a 16.16 fixed-point position `f0` by `x * df` using widened `i128` arithmetic.
#[inline]
pub(crate) fn step_fp(f0: i64, x: usize, df: i64) -> i64 {
    (f0 as i128 + x as i128 * df as i128) as i64
}

fn warp_general_row(src: SrcView<'_>, inv: &Affine, y: usize, width: usize, row: &mut [u8]) {
    let [a, b, c, d, e, f] = inv.0;
    let (fone, yc) = ((1i64 << FRAC) as f64, y as f64 + 0.5);
    let fu0 = ((a * 0.5 + b * yc + c - 0.5) * fone).round() as i64;
    let fv0 = ((d * 0.5 + e * yc + f - 0.5) * fone).round() as i64;
    let (du, dv) = ((a * fone).round() as i64, (d * fone).round() as i64);

    if src.w >= 2
        && src.h >= 3
        && width >= 6
        && i64::try_from(fu0 as i128 + du as i128 * (width - 1) as i128).is_ok()
        && i64::try_from(fv0 as i128 + dv as i128 * (width - 1) as i128).is_ok()
    {
        let (ux0, ux1) = linear_range(fu0 as i128, du as i128, 0, (src.w as i128 - 1) << FRAC, width);
        let (vy0, vy1) = linear_range(fv0 as i128, dv as i128, 0, (src.h as i128 - 2) << FRAC, width);
        let (x0, x1) = (ux0.max(vy0), ux1.min(vy1));
        if x1 >= x0 + 6 {
            if x0 > 0 {
                warp_general_scalar_span(src, fu0, fv0, du, dv, &mut row[..x0 * 3]);
            }
            warp_general_interior_to_rgb(
                src.data,
                src.w as usize,
                src.h as usize,
                src.stride,
                step_fp(fu0, x0, du),
                step_fp(fv0, x0, dv),
                du,
                dv,
                &mut row[x0 * 3..x1 * 3],
            );
            if x1 < width {
                warp_general_scalar_span(
                    src,
                    step_fp(fu0, x1, du),
                    step_fp(fv0, x1, dv),
                    du,
                    dv,
                    &mut row[x1 * 3..],
                );
            }
            return;
        }
    }
    warp_general_scalar_span(src, fu0, fv0, du, dv, row);
}

fn warp_general(src: &Image, inv: &Affine, width: usize, border: [u8; 3], out: &mut [u8]) {
    let view = SrcView::new(src, border);
    for_rows(out, width * 3, |y, row| warp_general_row(view, inv, y, width, row));
}

#[allow(clippy::too_many_arguments)]
fn warp_general_fused(
    src: &Image,
    inv: &Affine,
    width: usize,
    height: usize,
    border: [u8; 3],
    hsv: Option<&HsvTables>,
    flip_ud: bool,
    flip_lr: bool,
    dst: &mut PlanarDst<'_>,
) {
    let view = SrcView::new(src, border);
    for_planar_bands(dst, width, height, |dy0, band| {
        let mut row_rgb = scratch_u8(width * 3);
        for bi in 0..band.rows(width) {
            let src_y = if flip_ud { height - 1 - (dy0 + bi) } else { dy0 + bi };
            warp_general_row(view, inv, src_y, width, &mut row_rgb);
            rgb_row_to_planar_fused(&row_rgb, hsv, flip_lr, &mut band.row_slices(bi, width));
        }
    });
}

struct PlaneRowCache {
    top: ScratchU8,
    bot: ScratchU8,
    v: ScratchU32,
    top_key: Option<(i64, i64, usize)>,
    bot_key: Option<(i64, i64, usize)>,
    v_key: Option<(i64, u32, i64, usize)>,
}

impl PlaneRowCache {
    fn new() -> Self {
        PlaneRowCache {
            top: ScratchU8::empty(),
            bot: ScratchU8::empty(),
            v: ScratchU32::empty(),
            top_key: None,
            bot_key: None,
            v_key: None,
        }
    }

    #[inline]
    fn swap_rows(&mut self) {
        std::mem::swap(&mut self.top, &mut self.bot);
        std::mem::swap(&mut self.top_key, &mut self.bot_key);
    }

    #[inline]
    fn ensure_top(&mut self, plane: &Plane, iy: i64, lo: i64, n: usize) {
        let want = Some((iy, lo, n));
        if self.top_key != want {
            if self.bot_key == want {
                self.swap_rows();
            } else {
                plane.row(iy, lo, self.top.ensure(n));
                self.top_key = want;
            }
        }
    }

    #[inline]
    fn prepare(&mut self, plane: &Plane, iy: i64, wy: u32, lo: i64, cols: usize) -> &[u32] {
        let key = (iy, wy, lo, cols);
        if self.v_key == Some(key) {
            return &self.v[..cols * 4];
        }
        let n = cols * 3;
        if self.v.len() < cols * 4 {
            self.v.ensure(cols * 4);
        }
        let top_direct = plane.row_ref_direct(iy, lo, n);
        if wy == 0 {
            if top_direct.is_none() {
                self.ensure_top(plane, iy, lo, n);
            }
            vshift_rgb_to_rgba32(top_direct.unwrap_or_else(|| &self.top[..n]), &mut self.v[..cols * 4]);
        } else {
            let (bot_direct, bot_want) = (plane.row_ref_direct(iy + 1, lo, n), Some((iy + 1, lo, n)));
            if bot_direct.is_none() && self.top_key == bot_want && self.bot_key != bot_want {
                self.swap_rows();
            }
            if top_direct.is_none() {
                self.ensure_top(plane, iy, lo, n);
            }
            if bot_direct.is_none() && self.bot_key != bot_want {
                plane.row(iy + 1, lo, self.bot.ensure(n));
                self.bot_key = bot_want;
            }
            vblend_rgb_to_rgba32(
                top_direct.unwrap_or_else(|| &self.top[..n]),
                bot_direct.unwrap_or_else(|| &self.bot[..n]),
                wy,
                &mut self.v[..cols * 4],
            );
        }
        self.v_key = Some(key);
        &self.v[..cols * 4]
    }
}

fn rows_fit(inv: &Affine, width: usize, height: usize) -> bool {
    let [a, b, c, d, ..] = inv.0;
    let fone = (1i64 << FRAC) as f64;
    let du = (a * fone).round() as i64 as i128;
    (d * fone).round() as i64 == 0
        && du.abs() <= 4 << FRAC
        && (0..height).all(|y| {
            let fu0 = ((a * 0.5 + b * (y as f64 + 0.5) + c - 0.5) * fone).round() as i64 as i128;
            i64::try_from(fu0 + du * (width.max(1) as i128 - 1)).is_ok()
        })
}

struct RowSpan {
    iy: i64,
    wy: u32,
    lo: i64,
    cols: usize,
    x_start: usize,
    x_end: usize,
    rel_fu0: i64,
}

#[inline]
fn compute_row_span(inv: &Affine, du: i64, pw: i64, ph: i64, width: usize, src_y: usize) -> Option<RowSpan> {
    let [a, b, c, d, e, f] = inv.0;
    let (fone, yc) = ((1i64 << FRAC) as f64, src_y as f64 + 0.5);
    let fu0 = ((a * 0.5 + b * yc + c - 0.5) * fone).round() as i64;
    let fv = ((d * 0.5 + e * yc + f - 0.5) * fone).round() as i64;
    let (iy, wy) = (fv >> FRAC, ((fv >> (FRAC - WBITS)) & (WONE as i64 - 1)) as u32);
    let last_fu = fu0 as i128 + du as i128 * (width as i128 - 1);
    let (ix_a, ix_b) = (fu0 >> FRAC, (last_fu >> FRAC) as i64);
    let (lo, hi) = (ix_a.min(ix_b).max(-1), (ix_a.max(ix_b) + 1).min(pw));
    if iy < -1 || iy >= ph || hi <= lo {
        return None;
    }
    let (x_start, x_end) =
        linear_range(fu0 as i128, du as i128, (lo as i128) << FRAC, (hi as i128) << FRAC, width);
    (x_start < x_end).then(|| RowSpan {
        iy,
        wy,
        lo,
        cols: (hi - lo + 1) as usize,
        x_start,
        x_end,
        rel_fu0: (fu0 as i128 + du as i128 * x_start as i128 - ((lo as i128) << FRAC)) as i64,
    })
}

fn warp_rows(plane: &Plane, inv: &Affine, width: usize, out: &mut [u8]) {
    let (du, pw, ph, fill) = (
        (inv.0[0] * (1i64 << FRAC) as f64).round() as i64,
        plane.width as i64,
        plane.height as i64,
        plane.fill,
    );
    for_bands(out, width * 3, |y0, band| {
        let mut cache = PlaneRowCache::new();
        for (i, row) in band.chunks_exact_mut(width * 3).enumerate() {
            let Some(sp) = compute_row_span(inv, du, pw, ph, width, y0 + i) else {
                fill_rgb(row, fill);
                continue;
            };
            let v = cache.prepare(plane, sp.iy, sp.wy, sp.lo, sp.cols);
            if sp.x_start > 0 {
                fill_rgb(&mut row[..sp.x_start * 3], fill);
            }
            warp_hinterp_interior_to_rgb(v, sp.rel_fu0, du, &mut row[sp.x_start * 3..sp.x_end * 3]);
            if sp.x_end < width {
                fill_rgb(&mut row[sp.x_end * 3..], fill);
            }
        }
    });
}

#[allow(clippy::too_many_arguments)]
fn warp_rows_fused(
    plane: &Plane,
    inv: &Affine,
    width: usize,
    height: usize,
    fill_post: [u8; 3],
    hsv: Option<&HsvTables>,
    flip_ud: bool,
    flip_lr: bool,
    dst: &mut PlanarDst<'_>,
) {
    let (du, pw, ph) =
        ((inv.0[0] * (1i64 << FRAC) as f64).round() as i64, plane.width as i64, plane.height as i64);
    for_planar_bands(dst, width, height, |dy0, band| {
        let mut cache = PlaneRowCache::new();
        for bi in 0..band.rows(width) {
            let src_y = if flip_ud { height - 1 - (dy0 + bi) } else { dy0 + bi };
            let mut drow = band.row_slices(bi, width);
            let Some(sp) = compute_row_span(inv, du, pw, ph, width, src_y) else {
                drow.fill_range(0, width, fill_post);
                continue;
            };
            let v = cache.prepare(plane, sp.iy, sp.wy, sp.lo, sp.cols);
            if flip_lr {
                drow.fill_range(0, width - sp.x_end, fill_post);
                drow.fill_range(width - sp.x_start, width, fill_post);
            } else {
                drow.fill_range(0, sp.x_start, fill_post);
                drow.fill_range(sp.x_end, width, fill_post);
            }
            warp_interior_to_planar_fused(
                v, sp.rel_fu0, du, width, sp.x_start, sp.x_end, hsv, flip_lr, &mut drow,
            );
        }
    });
}

#[cfg(test)]
mod tests;
