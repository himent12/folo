//! AVX2+FMA polyphase input transform, 25-stage GEMM loop, output reconstruction, and `KC`-blocked
//! ordinary-tap direct recovery for suspect tiles.

use std::arch::x86_64::*;
use std::ops::Range;
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};

use smallvec::SmallVec;

use super::super::winograd::TileBlock;
use super::{
    Grid, MAX_CH, MAX_TILES, PlanesSrc, PolyphaseFilter, STAGES, WeightsSrc, plane_stride, with_locked_cells,
};
use crate::cpu::gemm::{KC, MR, gemm_packed_a_strided_b_serial};
use crate::storage::StorageCell;

// When a transformed product grows across many aligned channels, even
// moderate individual terms can round in the same direction. Recompute
// the affected 2x2 outputs in ordinary tap order using KC-blocked FMA
// summation matching `gemm_rows`. Cap the work per grid.
// The total number of suspect tiles, not which worker saw them, decides
// whether to use the ordinary convolution for the whole grid.
pub(super) struct Direct<'a> {
    pub(super) grid: &'a Grid,
    pub(super) planes: PlanesSrc<'a>,
    pub(super) weights: WeightsSrc<'a>,
    pub(super) count: AtomicUsize,
    pub(super) limit: usize,
}

impl Direct<'_> {
    #[cold]
    pub(super) fn tile(&self, o: usize, t: usize, bias: f32) -> Option<[f32; 4]> {
        let (c, hw) = (self.grid.c, self.grid.h * self.grid.w);
        match (self.planes, self.weights) {
            (PlanesSrc::Slices(p), WeightsSrc::Slice(w)) => {
                // SAFETY: `Direct::tile` is only called from AVX2+FMA `Grid::output`.
                Some(unsafe { self.tile_slices(p, w, o, t, bias) })
            }
            (PlanesSrc::Locked { parts, img }, WeightsSrc::Locked { w, start: ws, end: we, gen_id: wg }) => {
                let mut cells: SmallVec<[(&StorageCell, u64); 9]> = SmallVec::with_capacity(parts.len() + 1);
                for p in parts {
                    cells.push((p.x.cell(), p.gen_id));
                }
                cells.push((w.cell(), wg));
                with_locked_cells(&cells, |slices| {
                    let wd = slices[parts.len()].get(ws..we)?;
                    // Nano's down2 may repair hundreds of tiles. Initialize
                    // only the 16 plane pointers it needs on each repair.
                    let mut planes = SmallVec::<[&[f32]; MAX_CH]>::new();
                    for (p, &data) in parts.iter().zip(&slices[..parts.len()]) {
                        let start = p.offset.checked_add(img.checked_mul(p.img_stride)?)?;
                        let end = start.checked_add(p.c.checked_mul(hw)?)?;
                        let slice = data.get(start..end)?;
                        planes.extend(slice.chunks_exact(hw));
                    }
                    debug_assert_eq!(planes.len(), c);
                    // SAFETY: `Direct::tile` is only called from AVX2+FMA `Grid::output`.
                    Some(unsafe { self.tile_slices(&planes[..c], wd, o, t, bias) })
                })
            }
            _ => unreachable!("planes and weights sources are always paired"),
        }
    }

    #[cold]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn tile_slices(
        &self,
        planes: &[&[f32]],
        weights: &[f32],
        o: usize,
        t: usize,
        bias: f32,
    ) -> [f32; 4] {
        let Grid { c, h, w, .. } = *self.grid;
        let (y, x) = (t / (w / 4) * 4, t % (w / 4) * 4);
        let k_total = c * 9;
        let weights = &weights[o * k_total..(o + 1) * k_total];
        let mut z = [0.0f32; 4];
        let mut kb = 0;
        while kb < k_total {
            let ke = (kb + KC).min(k_total);
            let mut part = [0.0f32; 4];
            // KC may split a channel's nine taps. Keep the original loop for
            // those fragments and for tiles touching the zero-padded edges.
            let remainder = |range: Range<usize>, part: &mut [f32; 4]| {
                let start = range.start;
                for (off, &g) in weights[range].iter().enumerate() {
                    let i = start + off;
                    let (row, col) = (y + i % 9 / 3, x + i % 3);
                    let plane = planes[i / 9];
                    for (j, sum) in part.iter_mut().enumerate() {
                        let (r, k) = (row + j / 2 * 2, col + j % 2 * 2);
                        if r != 0 && r <= h && k != 0 && k <= w {
                            *sum = g.mul_add(plane[(r - 1) * w + k - 1], *sum);
                        }
                    }
                }
            };
            let first = kb.div_ceil(9);
            let last = ke / 9;
            if x > 0 && y > 0 && first < last {
                remainder(kb..first * 9, &mut part);
                // Each shuffle picks columns (0,2), (1,3) or (2,4) from
                // two rows. The four lanes follow the same nine FMAs.
                // SAFETY: the 5x5 patch starts at (y-1,x-1). Its last row
                // and column are y+3 < h and x+3 < w as the grid is tiled
                // in steps of four. Each load stays within one patch row.
                unsafe {
                    let mut acc = _mm_loadu_ps(part.as_ptr());
                    let base = (y - 1) * w + x - 1;
                    let filters = weights.as_chunks::<9>().0;
                    for (plane, f) in planes[first..last].iter().zip(&filters[first..last]) {
                        let row = |r: usize| {
                            let p = plane[base + r * w..][..5].as_ptr();
                            (_mm_loadu_ps(p), _mm_loadu_ps(p.add(1)))
                        };
                        let rows: [_; 5] = std::array::from_fn(row);
                        for r in 0..3 {
                            let ((top, top1), (bottom, bottom1)) = (rows[r], rows[r + 2]);
                            let left = _mm_shuffle_ps::<0x88>(top, bottom);
                            let mid = _mm_shuffle_ps::<0xdd>(top, bottom);
                            let right = _mm_shuffle_ps::<0xdd>(top1, bottom1);
                            acc = _mm_fmadd_ps(_mm_set1_ps(f[3 * r]), left, acc);
                            acc = _mm_fmadd_ps(_mm_set1_ps(f[3 * r + 1]), mid, acc);
                            acc = _mm_fmadd_ps(_mm_set1_ps(f[3 * r + 2]), right, acc);
                        }
                    }
                    _mm_storeu_ps(part.as_mut_ptr(), acc);
                }
                remainder(last * 9..ke, &mut part);
            } else {
                remainder(kb..ke, &mut part);
            }
            if kb == 0 {
                z = part;
            } else {
                for j in 0..4 {
                    z[j] += part[j];
                }
            }
            kb = ke;
        }
        let v = _mm256_setr_ps(z[0], z[1], z[2], z[3], 0., 0., 0., 0.);
        let s = crate::cpu::elementwise::silu8(_mm256_add_ps(v, _mm256_set1_ps(bias)));
        // SAFETY: z has exactly four f32 elements.
        unsafe { _mm_storeu_ps(z.as_mut_ptr(), _mm256_castps256_ps128(s)) };
        z
    }
}

impl Grid {
    #[inline]
    pub(super) fn run_gemms(
        &self,
        filter: &PolyphaseFilter,
        v: &[f32],
        o_range: Range<usize>,
        tb: usize,
        m: &mut [f32],
    ) {
        let (o0, o1) = (o_range.start, o_range.end);
        let (c, mo, pm) = (self.c, o1 - o0, self.o.div_ceil(MR));
        debug_assert!(o0.is_multiple_of(MR));
        let (p0, p1) = (o0 / MR, o1.div_ceil(MR));
        let us = pm * MR * c;
        let vs = plane_stride(c, tb);
        let ms = plane_stride(mo, tb);
        for xi in 0..STAGES {
            // g1 occurs twice on each axis. Do not duplicate the
            // corresponding filter panels or merge the distinct inputs.
            const MAP: [usize; 5] = [0, 1, 2, 1, 3];
            let ui = 4 * MAP[xi / 5] + MAP[xi % 5];
            let a = &filter.packed[ui * us + p0 * MR * c..ui * us + p1 * MR * c];
            let b = &v[xi * vs..xi * vs + c * tb];
            let dst = &mut m[xi * ms..xi * ms + mo * tb];
            gemm_packed_a_strided_b_serial(mo, tb, c, a, b, tb, dst, tb);
        }
    }

    // SAFETY: AVX2/FMA available, `planes` holds `self.c` contiguous `H×W` slices, and `v` holds all
    // STAGES planes of this padded block with disjoint ownership of rows `c_range` inside each plane.
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn input(
        &self,
        planes: &[&[f32]],
        c_range: Range<usize>,
        blk: TileBlock<'_>,
        v: *mut f32,
        peaks: &[AtomicU32; MAX_CH],
    ) {
        let (tb, w, tw) = (blk.tb, self.w, self.w / 4);
        let stride = plane_stride(self.c, tb);
        let zero = _mm256_setzero_ps();
        let order = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
        // Shuffles gather tiles [0,2,4,6,1,3,5,7]. On full eight-tile
        // runs leave this order in GEMM and deinterleave the two outputs
        // once. Rows with a tail need contiguous lanes for masked stores.
        let grouped = tw.is_multiple_of(8);
        let lanes = |v| if grouped { v } else { _mm256_permutevar8x32_ps(v, order) };
        let prev = if grouped {
            _mm256_setr_epi32(0, 4, 5, 6, 0, 1, 2, 3)
        } else {
            _mm256_setr_epi32(0, 0, 4, 1, 5, 2, 6, 3)
        };
        for c in c_range {
            let x = planes[c];
            let mut peak = zero;
            for (ty, tx, n, pos) in blk.segments(tw) {
                for k in (0..n).step_by(8) {
                    let len = (n - k).min(8);
                    debug_assert!(len == 8 || !grouped);
                    let col = (tx + k) * 4;
                    let mut rows = [[zero; 5]; 5];
                    for (j, row) in rows.iter_mut().enumerate() {
                        let y = ty * 4 + j;
                        if y == 0 {
                            continue;
                        }
                        let start = (y - 1) * w + col;
                        let mut tail = [0.; 32];
                        let src = if len == 8 {
                            &x[start..start + 32]
                        } else {
                            tail[..len * 4].copy_from_slice(&x[start..start + len * 4]);
                            &tail
                        };
                        // SAFETY: the input run or zero-extended tail contains 32 floats.
                        let [a, b, c_v, d] =
                            std::array::from_fn(|i| unsafe { _mm256_loadu_ps(src.as_ptr().add(8 * i)) });
                        // Gather four phases. The last phase of the previous
                        // tile supplies the fifth input, or zero in column 0.
                        let ab0 = _mm256_shuffle_ps::<0x44>(a, b);
                        let ab1 = _mm256_shuffle_ps::<0xee>(a, b);
                        let cd0 = _mm256_shuffle_ps::<0x44>(c_v, d);
                        let cd1 = _mm256_shuffle_ps::<0xee>(c_v, d);
                        let d1 = lanes(_mm256_shuffle_ps::<0x88>(ab0, cd0));
                        let d2 = lanes(_mm256_shuffle_ps::<0xdd>(ab0, cd0));
                        let d3 = lanes(_mm256_shuffle_ps::<0x88>(ab1, cd1));
                        let right = _mm256_shuffle_ps::<0xdd>(ab1, cd1);
                        let d4 = lanes(right);
                        let left = if col == 0 { 0. } else { x[start - 1] };
                        let d0 =
                            _mm256_blend_ps::<1>(_mm256_permutevar8x32_ps(right, prev), _mm256_set1_ps(left));
                        *row = [_mm256_sub_ps(d0, d2), d1, d2, d3, _mm256_sub_ps(d4, d2)];
                    }
                    let mask = _mm256_cmpgt_epi32(
                        _mm256_set1_epi32(len as i32),
                        _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7),
                    );
                    for i in 0..5 {
                        let mid = rows[2][i];
                        let col_v = [
                            _mm256_sub_ps(rows[0][i], mid),
                            rows[1][i],
                            mid,
                            rows[3][i],
                            _mm256_sub_ps(rows[4][i], mid),
                        ];
                        for (j, val) in col_v.into_iter().enumerate() {
                            let mag = _mm256_andnot_ps(_mm256_set1_ps(-0.0), val);
                            // An inactive lane can still contain a left halo.
                            let mag =
                                if len == 8 { mag } else { _mm256_and_ps(mag, _mm256_castsi256_ps(mask)) };
                            peak = _mm256_max_ps(peak, mag);
                            let offset = (j * 5 + i) * stride + c * tb + pos + k;
                            // SAFETY: each V row owns tb floats, pos+k+len <= blk.n() <= tb.
                            // Only the active prefix of a short segment is written.
                            unsafe {
                                let ptr = v.add(offset);
                                if len == 8 {
                                    _mm256_storeu_ps(ptr, val)
                                } else {
                                    _mm256_maskstore_ps(ptr, mask, val)
                                }
                            }
                        }
                    }
                }
            }
            let mut lane_peaks = [0f32; 8];
            // SAFETY: lane_peaks has exactly eight elements.
            unsafe { _mm256_storeu_ps(lane_peaks.as_mut_ptr(), peak) };
            // Nonnegative float bits order like unsigned integers. Workers
            // join before the peaks are consumed. Only write on a new high.
            let bits = lane_peaks.into_iter().fold(0., f32::max).to_bits();
            if bits > peaks[c].load(Ordering::Relaxed) {
                peaks[c].fetch_max(bits, Ordering::Relaxed);
            }
            if blk.n() < tb {
                let tail_n = tb - blk.n();
                for j in 0..STAGES {
                    let base = j * stride + c * tb + blk.n();
                    // SAFETY: `c` is owned exclusively by this task and `base + tail_n <= STAGES * stride`.
                    unsafe { std::slice::from_raw_parts_mut(v.add(base), tail_n).fill(0.) };
                }
            }
        }
    }

    // SAFETY: AVX2/FMA available, `m` contains all STAGES planes of this padded block for output channels
    // `o0..o0 + bias.len()`. Only this worker writes its 2×2 tiles of those channels in `out`.
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn output(
        &self,
        m: &[f32],
        bias: &[f32],
        o0: usize,
        blk: TileBlock<'_>,
        out: *mut f32,
        direct: &Direct<'_>,
    ) -> bool {
        let (tb, tw, ow, oh) = (blk.tb, self.w / 4, self.w / 2, self.h / 2);
        let mo = bias.len();
        let stride = plane_stride(mo, tb);
        let mut nonfinite = _mm256_setzero_si256();
        let exponent = _mm256_set1_epi32(0x7f800000);
        let sign_mask = _mm256_set1_ps(-0.0);
        // For an aligned channel dot of magnitude M the linear prefix
        // estimate for accumulated roundoff is u M (C+1)/2.
        let cutoff = _mm256_set1_ps(3e-5 * 4. / (f32::EPSILON * (self.c + 1) as f32));
        let mut buf = [0f32; 4 * MAX_TILES];
        for (lo, &b) in bias.iter().enumerate() {
            let oc = o0 + lo;
            let bv = _mm256_set1_ps(b);
            for k in (0..tb).step_by(8) {
                let load = |r: usize, c: usize| {
                    let off = (r * 5 + c) * stride + lo * tb + k;
                    // SAFETY: the last eight-lane load ends at tb, a multiple of NR.
                    unsafe { _mm256_loadu_ps(m.as_ptr().add(off)) }
                };
                // Screen all 25 transformed products (both shared and unshared) against coherent
                // channel accumulation that differs between C-wide and 9*C-wide KC reduction orders.
                let mut peak = _mm256_setzero_ps();
                let pairs: [[__m256; 2]; 5] = std::array::from_fn(|i| {
                    let mut load_and_peak = |col: usize| {
                        let v = load(i, col);
                        peak = _mm256_max_ps(peak, _mm256_andnot_ps(sign_mask, v));
                        v
                    };
                    let p0 = load_and_peak(0);
                    let p1 = load_and_peak(1);
                    let mid = load_and_peak(2);
                    let p3 = load_and_peak(3);
                    let p4 = load_and_peak(4);
                    [_mm256_add_ps(mid, _mm256_add_ps(p0, p1)), _mm256_add_ps(mid, _mm256_add_ps(p3, p4))]
                });
                for j in 0..2 {
                    let mut sum_col = |col: usize| {
                        let sides = _mm256_add_ps(pairs[j * 3][col], pairs[j * 3 + 1][col]);
                        let z = _mm256_add_ps(_mm256_add_ps(pairs[2][col], sides), bv);
                        // Test before SiLU. A finite input difference or partial
                        // product can overflow even with finite cached filters.
                        let bits = _mm256_and_si256(_mm256_castps_si256(z), exponent);
                        nonfinite = _mm256_or_si256(nonfinite, _mm256_cmpeq_epi32(bits, exponent));
                        z
                    };
                    let [a, b_v] = crate::cpu::elementwise::silu8_x2([sum_col(0), sum_col(1)]);
                    let (lo_v, hi_v) = (_mm256_unpacklo_ps(a, b_v), _mm256_unpackhi_ps(a, b_v));
                    let (first, second) = if tw.is_multiple_of(8) {
                        // Swap the middle two output pairs in each register.
                        let swap = |v| _mm256_castpd_ps(_mm256_permute4x64_pd::<0xd8>(_mm256_castps_pd(v)));
                        (swap(lo_v), swap(hi_v))
                    } else {
                        (
                            _mm256_permute2f128_ps::<0x20>(lo_v, hi_v),
                            _mm256_permute2f128_ps::<0x31>(lo_v, hi_v),
                        )
                    };
                    // SAFETY: row j holds 2*tb floats. k+8 <= tb <= MAX_TILES.
                    unsafe {
                        let dst = buf.as_mut_ptr().add(j * 2 * tb + 2 * k);
                        _mm256_storeu_ps(dst, first);
                        _mm256_storeu_ps(dst.add(8), second);
                    }
                }
                let mut mask = _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_GT_OQ>(peak, cutoff)) as u32;
                if mask != 0 {
                    let hits = mask.count_ones() as usize;
                    if direct.count.fetch_add(hits, Ordering::Relaxed) + hits > direct.limit {
                        return false;
                    }
                    while mask != 0 {
                        let lane = mask.trailing_zeros() as usize;
                        mask &= mask - 1;
                        let pos = k + if tw.is_multiple_of(8) { lane % 4 * 2 + lane / 4 } else { lane };
                        if pos < blk.n() {
                            let Some(z) = direct.tile(oc, blk.t0 + pos, b) else {
                                return false;
                            };
                            buf[2 * pos..2 * pos + 2].copy_from_slice(&z[..2]);
                            buf[2 * (tb + pos)..2 * (tb + pos) + 2].copy_from_slice(&z[2..]);
                        }
                    }
                }
            }
            for (ty, tx, n, pos) in blk.segments(tw) {
                // SAFETY: pos+n <= tb, 2*ty+1 < oh and 2*(tx+n) <= ow.
                // Each segment corresponds to a distinct span of both rows.
                unsafe {
                    let dst = out.add((oc * oh + 2 * ty) * ow + 2 * tx);
                    dst.copy_from_nonoverlapping(buf.as_ptr().add(pos * 2), n * 2);
                    dst.add(ow).copy_from_nonoverlapping(buf.as_ptr().add((pos + tb) * 2), n * 2);
                }
            }
        }
        _mm256_movemask_epi8(nonfinite) == 0
    }
}
