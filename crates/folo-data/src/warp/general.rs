//! Warps with rotation or shear.
//!
//! A destination row runs across the source in a straight line. Where that line stays inside one tile it is sampled
//! eight pixels at a time, and the few pixels between tiles or at their edges are put together one by one.

use super::{Affine, FONE, FRAC, Plane, fill_rgb, linear_range, step_fp, weight};
use crate::buffers::{ScratchU8, scratch_u8};
use crate::par::for_bands;
use crate::simd::bilinear::{Line, bilerp_px, sample_line};
use crate::simd::hsv::{HsvTables, hsv_planar_inplace};
use crate::simd::planar::{planar_to_rgb, u8_to_f32_div255};
use crate::simd::{PlanarDst, PlanarRow, for_planar_bands, split_planes};
use std::ops::Range;

/// A warp of any kind, with all that its rows share worked out.
struct LineWarp<'p, 'a> {
    plane: &'p Plane<'a>,
    inv: Affine,
    width: usize,
    /// Smallest rectangle `[x0, y0, x1, y1]` around the tiles.
    bounds: [i64; 4],
    /// Whether no tile covers another, so that each can be read on its own.
    disjoint: bool,
}

impl<'p, 'a> LineWarp<'p, 'a> {
    fn new(plane: &'p Plane<'a>, inv: &Affine, width: usize) -> Self {
        let bounds = plane
            .tiles
            .iter()
            .map(|t| t.dst)
            .reduce(|a, b| [a[0].min(b[0]), a[1].min(b[1]), a[2].max(b[2]), a[3].max(b[3])]);
        let disjoint = (0..plane.tiles.len).all(|i| !plane.overlapped(i));
        LineWarp { plane, inv: *inv, width, bounds: bounds.unwrap_or([0; 4]), disjoint }
    }

    /// Samples destination row `y`, mirrored if `flip_lr`. Returns the columns that the tiles reach; the others are
    /// left alone, to become `fill`.
    fn row(&self, y: usize, flip_lr: bool, [r, g, b]: [&mut [u8]; 3]) -> Range<usize> {
        let ([a, b_y, c, d, e, f], yc) = (self.inv.0, y as f64 + 0.5);
        let mut line = Line {
            u: ((a * 0.5 + b_y * yc + c - 0.5) * FONE).round() as i64,
            v: ((d * 0.5 + e * yc + f - 0.5) * FONE).round() as i64,
            du: (a * FONE).round() as i64,
            dv: (d * FONE).round() as i64,
        };
        let last = |f0: i64, df: i64| f0 as i128 + (self.width - 1) as i128 * df as i128;
        // Mirroring negates the steps, and the least one has no negative.
        let fits = [last(line.u, line.du), last(line.v, line.dv)].iter().all(|&f| i64::try_from(f).is_ok())
            && (!flip_lr || (line.du != i64::MIN && line.dv != i64::MIN));
        if flip_lr {
            line = Line {
                u: step_fp(line.u, self.width - 1, line.du),
                v: step_fp(line.v, self.width - 1, line.dv),
                du: line.du.wrapping_neg(),
                dv: line.dv.wrapping_neg(),
            };
        }
        if !fits {
            // Positions wrap around, so the pixels inside a tile need not be neighbours.
            self.pixels(line, 0..self.width, [r, g, b]);
            return 0..self.width;
        }
        // The columns whose top left tap lies in the rectangle.
        let within = |[x0, y0, x1, y1]: [i64; 4]| {
            let axis = |f0: i64, df: i64, lo: i64, hi: i64| {
                linear_range(f0 as i128, df as i128, (lo as i128) << FRAC, (hi as i128) << FRAC, self.width)
            };
            let (u, v) = (axis(line.u, line.du, x0, x1), axis(line.v, line.dv, y0, y1));
            let start = u.0.max(v.0);
            start..start.max(u.1.min(v.1))
        };
        let [x0, y0, x1, y1] = self.bounds;
        let reach = within([x0 - 1, y0 - 1, x1, y1]);
        let (mut inside, mut n) = ([(0usize, 0usize, 0usize); 4], 0);
        for (i, t) in self.plane.tiles.iter().enumerate().filter(|_| self.disjoint) {
            // Loads run two bytes past the lower right tap, so the last row of an image is left to `pixels`.
            let bottom = (t.dst[3] - 1).min(t.img.height as i64 - 2 + t.dst[1] - t.src[1]);
            let cols = within([t.dst[0], t.dst[1], t.dst[2] - 1, bottom]);
            if !cols.is_empty() {
                inside[n] = (cols.start, cols.end, i);
                n += 1;
            }
        }
        inside[..n].sort_unstable();
        let mut done = reach.start;
        for &(start, end, i) in &inside[..n] {
            self.pixels(line, done..start, [&mut *r, &mut *g, &mut *b]);
            let t = self.plane.tiles.get(i);
            let from = Line {
                u: step_fp(line.u, start, line.du) - ((t.dst[0] - t.src[0]) << FRAC),
                v: step_fp(line.v, start, line.dv) - ((t.dst[1] - t.src[1]) << FRAC),
                ..line
            };
            sample_line(t.img, from, [&mut r[start..end], &mut g[start..end], &mut b[start..end]]);
            done = end;
        }
        self.pixels(line, done..reach.end, [r, g, b]);
        reach
    }

    /// Samples pixels `cols` one by one, each tap from whichever tile covers it.
    fn pixels(&self, line: Line, cols: Range<usize>, [r, g, b]: [&mut [u8]; 3]) {
        let (mut fu, mut fv) = (step_fp(line.u, cols.start, line.du), step_fp(line.v, cols.start, line.dv));
        for x in cols {
            let (ix, iy) = (fu >> FRAC, fv >> FRAC);
            let near = self
                .plane
                .tiles
                .iter()
                .any(|t| ix + 1 >= t.dst[0] && ix < t.dst[2] && iy + 1 >= t.dst[1] && iy < t.dst[3]);
            let px = if near {
                let taps = [(ix, iy), (ix + 1, iy), (ix, iy + 1), (ix + 1, iy + 1)];
                bilerp_px(taps.map(|(x, y)| self.plane.px(x, y)), weight(fu), weight(fv))
            } else {
                self.plane.fill
            };
            (r[x], g[x], b[x]) = (px[0], px[1], px[2]);
            (fu, fv) = (fu.wrapping_add(line.du), fv.wrapping_add(line.dv));
        }
    }
}

pub(super) fn warp_general(plane: &Plane, inv: &Affine, width: usize, out: &mut [u8]) {
    let warp = LineWarp::new(plane, inv, width);
    for_bands(out, width * 3, |y0, band| {
        let mut planes = scratch_u8(3 * width);
        let (r, g, b) = split_planes(&mut planes, width);
        for (i, row) in band.chunks_exact_mut(width * 3).enumerate() {
            let Range { start, end } = warp.row(y0 + i, false, [&mut *r, &mut *g, &mut *b]);
            fill_rgb(&mut row[..start * 3], plane.fill);
            planar_to_rgb(&r[start..end], &g[start..end], &b[start..end], &mut row[start * 3..end * 3]);
            fill_rgb(&mut row[end * 3..], plane.fill);
        }
    });
}

#[allow(clippy::too_many_arguments)]
pub(super) fn warp_general_fused(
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
    let warp = LineWarp::new(plane, inv, width);
    for_planar_bands(dst, width, height, |dy0, band| {
        let mut bytes = ScratchU8::empty();
        for bi in 0..band.rows(width) {
            let src_y = if flip_ud { height - 1 - (dy0 + bi) } else { dy0 + bi };
            let mut drow = band.row_slices(bi, width);
            let reach = match &mut drow {
                PlanarRow::U8 { r, g, b } => {
                    let reach = warp.row(src_y, flip_lr, [&mut **r, &mut **g, &mut **b]);
                    if let Some(t) = hsv {
                        let at = reach.clone();
                        hsv_planar_inplace(&mut r[at.clone()], &mut g[at.clone()], &mut b[at], t);
                    }
                    reach
                }
                PlanarRow::F32Div255 { r, g, b } => {
                    let (r8, g8, b8) = split_planes(bytes.ensure(3 * width), width);
                    let reach = warp.row(src_y, flip_lr, [&mut *r8, &mut *g8, &mut *b8]);
                    let [r8, g8, b8] = [r8, g8, b8].map(|p| &mut p[reach.clone()]);
                    if let Some(t) = hsv {
                        hsv_planar_inplace(r8, g8, b8, t);
                    }
                    for (bytes, floats) in [(r8, r), (g8, g), (b8, b)] {
                        u8_to_f32_div255(bytes, &mut floats[reach.clone()]);
                    }
                    reach
                }
            };
            drow.fill_range(0, reach.start, fill_post);
            drow.fill_range(reach.end, width, fill_post);
        }
    });
}
