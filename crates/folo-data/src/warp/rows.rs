//! Warps without rotation or shear.
//!
//! Every destination row then reads the same source columns with the same weights. [`RowWarp`] works those out once;
//! each source row is interpolated along x once, and a destination row blends two of them.

use super::{FONE, FRAC, Plane, fill_rgb, linear_range, step_fp, weight};
use crate::buffers::ScratchU8;
use crate::par::for_bands;
use crate::simd::bilinear::{Columns, RowPair, Scale, blend_to_planar_f32, blend_to_planar_u8, blend_to_rgb};
use crate::simd::hsv::{HsvTables, hsv_planar_inplace};
use crate::simd::planar::u8_to_f32_div255;
use crate::simd::{PlanarDst, PlanarRow, for_planar_bands, split_planes};
use crate::warp::Affine;
use std::ops::Range;

/// Most source pixels between neighbouring destination pixels, a scale of 1/32.
const MAX_STEP: u64 = 32;

crate::short_fns! {
    #[inline] fn upright_columns(inv: &Affine) -> (i64, i64) => { let [a, _, c, ..] = inv.0; (((a * 0.5 + c - 0.5) * FONE).round() as i64, (a * FONE).round() as i64) } => "Source x of the first destination column's centre and the step per column, in 16.16 fixed point.";
    pub(super) fn rows_fit(inv: &Affine, width: usize) -> bool => { let [_, b, _, d, ..] = inv.0; let (fu0, du) = upright_columns(inv); b == 0.0 && (d * FONE).round() as i64 == 0 && du.unsigned_abs() <= MAX_STEP << FRAC && width <= 1 << 24 && i64::try_from(fu0 as i128 + du as i128 * (width.max(1) as i128 - 1)).is_ok() } => "Whether [`RowWarp`] can make this warp: no rotation or shear, neighbouring columns at most [`MAX_STEP`] source\npixels apart, and every position in range.";
}

crate::pub_structs! {
    /// A warp without rotation or shear, with all that its rows share worked out.
    struct RowWarp<'p, 'a> {
        plane: &'p Plane<'a>, inv: Affine, reach: Range<usize> => "Destination columns that the plane reaches. The others are `fill`.",
        columns: Columns => "The source columns of `reach`, counted from plane column `first`.", first: i64,
        inside: [Range<usize>; 4] => "For each tile, the blocks of `columns` that read nothing but its pixels. None when tiles overlap.",
    }
}

impl<'p, 'a> RowWarp<'p, 'a> {
    /// The warp by `inv` (destination → source), its rows mirrored if `flip_lr`. [`rows_fit`] must hold.
    fn new(plane: &'p Plane<'a>, inv: &Affine, width: usize, flip_lr: bool) -> Self {
        let (fu0, du) = upright_columns(inv);
        let (ix_a, ix_b) = (fu0 >> FRAC, step_fp(fu0, width - 1, du) >> FRAC);
        let (first, end) = (ix_a.min(ix_b).max(-1), (ix_a.max(ix_b) + 1).min(plane.width as i64));
        let (x0, x1) =
            linear_range(fu0 as i128, du as i128, (first as i128) << FRAC, (end as i128) << FRAC, width);
        let columns = Columns::new(x1 - x0, |i| {
            let fu = step_fp(fu0, if flip_lr { x1 - 1 - i } else { x0 + i }, du);
            (((fu >> FRAC) - first) as u32, weight(fu))
        });
        let mut inside = [const { 0..0 }; 4];
        for (i, t) in plane.tiles.iter().enumerate().filter(|&(i, _)| !plane.overlapped(i)) {
            let within = |&b: &usize| {
                let (lo, hi) = columns.source(b);
                lo + first >= t.dst[0] && hi + first < t.dst[2]
            };
            let start = (0..columns.blocks()).find(within).unwrap_or(0);
            inside[i] = start..start + (start..columns.blocks()).take_while(within).count();
        }
        let reach = if flip_lr { width - x1..width - x0 } else { x0..x1 };
        RowWarp { plane, inv: *inv, reach, columns, first, inside }
    }

    /// The two resampled source rows of destination row `y` and the weight of the second, or `None` when the plane
    /// does not reach the row. `step` (1 or -1) leads to the row that comes next.
    #[inline]
    fn rows<'r>(&self, y: usize, step: i64, pair: &'r mut RowPair) -> Option<(&'r [u32], &'r [u32], u32)> {
        let [.., d, e, f] = self.inv.0;
        let fv = ((d * 0.5 + e * (y as f64 + 0.5) + f - 0.5) * FONE).round() as i64;
        let (iy, wy) = (fv >> FRAC, weight(fv));
        if self.reach.is_empty() || iy < -1 || iy >= self.plane.height as i64 {
            return None;
        }
        // The source rows that the next destination row adds lie this far on, and at least one.
        let dv = ((e * FONE) as i64).saturating_mul(step);
        let ahead = (fv.saturating_add(dv) >> FRAC) - iy;
        let ahead = if ahead == 0 { dv.signum() } else { ahead };
        let make = |y, out: &mut [u32]| self.resample(y, ahead, out);
        let (top, bot) = pair.get(&self.columns, iy, iy + i64::from(wy > 0), make);
        Some((top, bot, wy))
    }

    /// Interpolates plane row `y` along x, with row `y + ahead` to follow.
    fn resample(&self, y: i64, ahead: i64, out: &mut [u32]) {
        let (mut spans, mut n) =
            ([const { TileRow { blocks: 0..0, x0: 0, x1: 0, image: 0, data: &[], ahead: 0 } }; 4], 0);
        for (t, blocks) in self.plane.tiles.iter().zip(&self.inside) {
            if y >= t.dst[1] && y < t.dst[3] {
                let (x0, stride) = (t.dst[0] - self.first, t.img.stride());
                spans[n] = TileRow {
                    blocks: blocks.clone(),
                    x0,
                    x1: t.dst[2] - self.first,
                    image: x0 - t.src[0],
                    data: &t.img.data[(y - t.dst[1] + t.src[1]) as usize * stride..],
                    ahead: ahead.saturating_mul(stride as i64) as isize,
                };
                n += 1;
            }
        }
        let spans = &spans[..n];
        // Blocks that read more than one tile, or `fill`. A later tile covers an earlier one.
        let edges = |blocks: Range<usize>, spans: &[TileRow<'_>], out: &mut [u32]| {
            for b in blocks {
                let (lo, hi) = self.columns.source(b);
                if spans.iter().all(|t| hi < t.x0 || lo >= t.x1) {
                    Columns::fill(b..b + 1, self.plane.fill, out);
                    continue;
                }
                self.columns.resample_with(b..b + 1, out, |col| {
                    let tile = spans.iter().rfind(|t| col >= t.x0 && col < t.x1);
                    tile.map_or(self.plane.fill, |t| {
                        let at = (col - t.image) as usize * 3;
                        [t.data[at], t.data[at + 1], t.data[at + 2]]
                    })
                });
            }
        };
        let mut done = 0;
        while let Some(t) = spans
            .iter()
            .filter(|t| t.blocks.start >= done && !t.blocks.is_empty())
            .min_by_key(|t| t.blocks.start)
        {
            edges(done..t.blocks.start, spans, out);
            self.columns.resample(t.blocks.clone(), t.data, t.image, t.ahead, out);
            done = t.blocks.end;
        }
        edges(done..self.columns.blocks(), spans, out);
    }
}

crate::pub_structs! {
    /// A tile where it crosses one row of a [`RowWarp`], in the warp's source columns.
    struct TileRow<'a> {
        blocks: Range<usize> => "The blocks that read nothing but this tile.", x0: i64 => "The columns `x0..x1` it covers.", x1: i64,
        image: i64 => "The column where its image starts, `data` being the image from this row on.", data: &'a [u8],
        ahead: isize => "How many bytes further the next row wanted lies.",
    }
}

pub(super) fn warp_rows(plane: &Plane, inv: &Affine, width: usize, out: &mut [u8]) {
    let warp = RowWarp::new(plane, inv, width, false);
    let (x0, x1) = (warp.reach.start * 3, warp.reach.end * 3);
    for_bands(out, width * 3, |y0, band| {
        let mut pair = RowPair::new();
        for (i, row) in band.chunks_exact_mut(width * 3).enumerate() {
            let Some((top, bot, wy)) = warp.rows(y0 + i, 1, &mut pair) else {
                fill_rgb(row, plane.fill);
                continue;
            };
            fill_rgb(&mut row[..x0], plane.fill);
            blend_to_rgb(top, bot, wy, &mut row[x0..x1]);
            fill_rgb(&mut row[x1..], plane.fill);
        }
    });
}

#[allow(clippy::too_many_arguments)]
pub(super) fn warp_rows_fused(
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
    let warp = RowWarp::new(plane, inv, width, flip_lr);
    let Range { start, end } = warp.reach;
    for_planar_bands(dst, width, height, |dy0, band| {
        let (mut pair, mut bytes) = (RowPair::new(), ScratchU8::empty());
        for bi in 0..band.rows(width) {
            let src_y = if flip_ud { height - 1 - (dy0 + bi) } else { dy0 + bi };
            let mut drow = band.row_slices(bi, width);
            let Some((top, bot, wy)) = warp.rows(src_y, if flip_ud { -1 } else { 1 }, &mut pair) else {
                drow.fill_range(0, width, fill_post);
                continue;
            };
            drow.fill_range(0, start, fill_post);
            drow.fill_range(end, width, fill_post);
            match (drow.slice_mut(start..end), hsv) {
                (PlanarRow::U8 { r, g, b }, _) => {
                    blend_to_planar_u8(top, bot, wy, r, g, b);
                    if let Some(t) = hsv {
                        hsv_planar_inplace(r, g, b, t);
                    }
                }
                (PlanarRow::F32Div255 { r, g, b }, None) => {
                    blend_to_planar_f32(top, bot, wy, Scale::Div255, r, g, b);
                }
                (PlanarRow::F32Div255 { r, g, b }, Some(t)) => {
                    let n = end - start;
                    let (r8, g8, b8) = split_planes(bytes.ensure(3 * n), n);
                    blend_to_planar_u8(top, bot, wy, r8, g8, b8);
                    hsv_planar_inplace(r8, g8, b8, t);
                    for (bytes, floats) in [(r8, r), (g8, g), (b8, b)] {
                        u8_to_f32_div255(bytes, floats);
                    }
                }
            }
        }
    });
}
