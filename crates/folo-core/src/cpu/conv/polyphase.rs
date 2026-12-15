//! Two stride-two outputs from five input samples and three filter taps.
//!
//! For a padded row d and kernel g define
//! `V = [d0-d2, d1, d2, d3, d4-d2]`, `U = [g0, g1, g0+g2, g1, g2]`.
//! The first three and last three products of U and V give the two outputs,
//! sharing the center product. Apply this identity independently down and
//! across. Each 2x2 tile then uses 25 channel dot products instead of 36.
//! Only four filter entries per axis are distinct, so cache just 16 planes.

use super::winograd::{TileBlock, Tiles, try_transform_weights_g};
use crate::cpu::elementwise::SendPtr;
use crate::cpu::gemm::{MR, NR, gemm_packed_a_strided_b_serial, with_scratch};
use crate::cpu::{alloc_uninit, contiguous_f32, derived_key, has_avx2_fma, recycle, run_par};
use crate::ops::with_views_of;
use crate::{DType, Result, Tensor};
use std::arch::x86_64::*;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};

const STAGES: usize = 25;
const MAX_TILES: usize = 128;
const _: () =
    assert!(NR.is_multiple_of(8) && MAX_TILES.is_multiple_of(NR) && super::winograd::SEG.is_multiple_of(8));

/// Try a 3×3 stride-two SiLU convolution with one pixel of zero padding,
/// unit dilation and one group. For batch-one CPU F32 inference only.
/// Returns `None` for unsupported or small shapes, excessive transformed
/// product scales, or a nonfinite filter transform or reconstructed value.
/// Callers must then run the ordinary convolution. The different summation
/// order can cause small numerical differences.
pub fn try_downsample_silu(x: &Tensor, weight: &Tensor, bias: &Tensor) -> Result<Option<Tensor>> {
    let ts = [x, weight, bias];
    if !has_avx2_fma()
        || crate::is_grad_enabled()
        || ts.iter().any(|t| !t.device().is_cpu() || t.dtype() != DType::F32)
    {
        return Ok(None);
    }
    let ([1, c, h, w], [o, cin, 3, 3]) = (x.dims(), weight.dims()) else { return Ok(None) };
    let (c, h, w, o) = (*c, *h, *w, *o);
    let Some(hw) = h.checked_mul(w) else { return Ok(None) };
    if *cin != c
        || bias.dims() != [o]
        // At least two full eight-tile input runs per row amortize transpose costs.
        || h < 4
        || w < 64
        || !h.is_multiple_of(4)
        || !w.is_multiple_of(4)
        || hw.checked_mul(c.max(o)).is_none_or(|v| v > isize::MAX as usize / size_of::<f32>())
        || !worth_transforming(c, o, hw)
    {
        return Ok(None);
    }
    with_views_of(ts, |[input, wt, b]| {
        let f = contiguous_f32(&wt, "downsample_silu")?;
        let filter =
            wt.derived(derived_key("stride 2, 3x3, 16 filter planes", wt.layout), || Filter::new(&f, o, c));
        let Some(u) = filter.as_ref() else { return Ok(None) };
        let a = contiguous_f32(&input, "downsample_silu")?;
        let b = contiguous_f32(&b, "downsample_silu")?;
        let mut out = alloc_uninit(o * (hw / 4));
        let grid = Grid { c, o, h, w };
        if !grid.compute(&a, &f, u, &b, &mut out) {
            recycle(out);
            return Ok(None);
        }
        Tensor::from_vec(out, [1, o, h / 2, w / 2]).map(Some)
    })
}

// A finite transform can still lose a small term to a large neighbor.
// Screen each output channel against the absolute scale of its transformed
// dots over the complete K reduction. Keep the bounds in packed A order.
struct Filter {
    packed: Vec<f32>,
    max_abs: Vec<f32>,
}

impl Filter {
    fn new(w: &[f32], o: usize, c: usize) -> Option<Self> {
        let packed = try_transform_weights_g::<4, 16>(w, o, c, true, |[a, b, d]| [a, b, a + d, d])?;
        let stride = o.div_ceil(MR) * MR * c;
        let mut max_abs = vec![0f32; stride];
        for plane in packed.chunks_exact(stride) {
            for (m, v) in max_abs.iter_mut().zip(plane) {
                *m = m.max(v.abs());
            }
        }
        Some(Self { packed, max_abs })
    }

    // For every plane and tile, sum_c |U_oc * V_c| <=
    // sum_c max_plane |U_oc| * max_plane,tile |V_c|. Reject the grid if
    // even one roundoff unit at this scale can exceed the absolute term
    // of the parity tolerance. This is a cancellation screen, not a
    // worst-case bound on all the additions of the two convolutions.
    fn in_range(&self, peaks: &[f32]) -> bool {
        const UNIT: f64 = f32::EPSILON as f64 * 0.5;
        self.max_abs.chunks_exact(MR * peaks.len()).all(|panel| {
            let mut mass = [0f64; MR];
            for (row, &x) in panel.as_chunks::<MR>().0.iter().zip(peaks) {
                for i in 0..MR {
                    mass[i] += f64::from(row[i]) * f64::from(x);
                }
            }
            mass.into_iter().all(|m| m * UNIT <= 3e-5)
        })
    }
}

struct Grid {
    c: usize,
    o: usize,
    h: usize,
    w: usize,
}

// When a shared product grows across many aligned channels, even
// moderate individual terms can round in the same direction. Recompute
// the affected 2x2 outputs in ordinary tap order. Cap the work per grid.
// The total number of suspect tiles, not which worker saw them, decides
// whether to use the ordinary convolution for the whole grid.
struct Direct<'a> {
    grid: &'a Grid,
    input: &'a [f32],
    weights: &'a [f32],
    count: AtomicUsize,
    limit: usize,
}

impl Direct<'_> {
    #[cold]
    #[target_feature(enable = "avx2,fma")]
    fn tile(&self, o: usize, t: usize, bias: f32) -> [f32; 4] {
        let Grid { c, h, w, .. } = *self.grid;
        let (y, x) = (t / (w / 4) * 4, t % (w / 4) * 4);
        let weights = &self.weights[o * c * 9..(o + 1) * c * 9];
        debug_assert!(c * 9 <= crate::cpu::gemm::KC);
        let mut z = [0.; 4];
        for (i, &g) in weights.iter().enumerate() {
            let (row, col) = (y + i % 9 / 3, x + i % 3);
            let base = i / 9 * h * w;
            for (j, sum) in z.iter_mut().enumerate() {
                let (r, k) = (row + j / 2 * 2, col + j % 2 * 2);
                if r != 0 && k != 0 {
                    *sum = g.mul_add(self.input[base + (r - 1) * w + k - 1], *sum);
                }
            }
        }
        let v = _mm256_setr_ps(z[0], z[1], z[2], z[3], 0., 0., 0., 0.);
        let s = crate::cpu::elementwise::silu8(_mm256_add_ps(v, _mm256_set1_ps(bias)));
        // SAFETY: z has exactly four f32 elements.
        unsafe { _mm_storeu_ps(z.as_mut_ptr(), _mm256_castps256_ps128(s)) };
        z
    }
}

impl Grid {
    fn compute(&self, x: &[f32], weights: &[f32], filter: &Filter, bias: &[f32], out: &mut [f32]) -> bool {
        let Self { c, o, h, w } = *self;
        assert!(has_avx2_fma() && h > 0 && w > 0 && h.is_multiple_of(4) && w.is_multiple_of(4));
        assert!((1..=128).contains(&c) && (1..=128).contains(&o));
        assert_eq!(h.checked_mul(w).and_then(|n| n.checked_mul(c)), Some(x.len()));
        assert_eq!((h / 2).checked_mul(w / 2).and_then(|n| n.checked_mul(o)), Some(out.len()));
        assert_eq!(bias.len(), o);
        let threads = rayon::current_num_threads();
        let tiles = h * w / 16;
        let cache = ((1 << 18) / (STAGES * (c + o))).max(NR) / NR * NR;
        let spread = tiles.div_ceil(threads).next_multiple_of(NR);
        let tb = cache.min(spread).clamp(NR, MAX_TILES);
        let (vs, ms) = (plane_stride(c, tb), plane_stride(o, tb));
        let us = o.div_ceil(MR) * MR * c;
        assert_eq!(filter.max_abs.len(), us);
        // Limit scalar recomputation to one in 256 output tiles.
        let direct = Direct {
            grid: self,
            input: x,
            weights,
            count: AtomicUsize::new(0),
            limit: (o * tiles / 256).max(1),
        };
        let output = SendPtr(out.as_mut_ptr());
        let output = &output;
        let failed = AtomicBool::new(false);
        // Use a single scale per channel across the entire grid so the
        // choice of convolution is independent of worker and tile counts.
        let peaks = [const { AtomicU32::new(0) }; 128];
        run_par(tiles.div_ceil(tb), threads > 1, |block| {
            let t0 = block * tb;
            let blk = TileBlock { ts: Tiles::All(tiles), t0, t1: (t0 + tb).min(tiles), tb };
            with_scratch(STAGES * (vs + ms), |buf| {
                let (v, m) = buf.split_at_mut(STAGES * vs);
                // SAFETY: the entire padded block is private to this task.
                // AVX2/FMA and the contiguous input dimensions are checked above.
                unsafe { self.input(x, blk, v, &peaks) };
                // Complete every output tile even when the caller will discard it.
                for xi in 0..STAGES {
                    // g1 occurs twice on each axis. Do not duplicate the
                    // corresponding filter panels or merge the distinct inputs.
                    const MAP: [usize; 5] = [0, 1, 2, 1, 3];
                    let ui = 4 * MAP[xi / 5] + MAP[xi % 5];
                    let a = &filter.packed[ui * us..(ui + 1) * us];
                    let b = &v[xi * vs..xi * vs + c * tb];
                    let dst = &mut m[xi * ms..xi * ms + o * tb];
                    gemm_packed_a_strided_b_serial(o, tb, c, a, b, tb, dst, tb);
                }
                // SAFETY: only this task writes tiles t0..t1, each consisting
                // of two non-overlapping 2-pixel rows per output channel.
                // The scope waits for every worker before reading the result.
                let finite = unsafe { self.output(m, bias, blk, output.0, &direct) };
                if !finite {
                    failed.store(true, Ordering::Relaxed);
                }
            });
        });
        let peaks = peaks.map(|p| f32::from_bits(p.into_inner()));
        !failed.load(Ordering::Relaxed) && filter.in_range(&peaks[..c])
    }

    // SAFETY: AVX2/FMA available, x is a full C×H×W image and v holds all
    // STAGES planes of the padded block. Tile rows have W/4 tiles. Each
    // input patch starts at (4*ty-1,4*tx-1) in original coordinates.
    #[target_feature(enable = "avx2,fma")]
    unsafe fn input(&self, image: &[f32], blk: TileBlock<'_>, v: &mut [f32], peaks: &[AtomicU32; 128]) {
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
        for (c, x) in image.chunks_exact(self.h * w).enumerate() {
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
                        let [a, b, c, d] =
                            std::array::from_fn(|i| unsafe { _mm256_loadu_ps(src.as_ptr().add(8 * i)) });
                        // Gather four phases. The last phase of the previous
                        // tile supplies the fifth input, or zero in column 0.
                        let ab0 = _mm256_shuffle_ps::<0x44>(a, b);
                        let ab1 = _mm256_shuffle_ps::<0xee>(a, b);
                        let cd0 = _mm256_shuffle_ps::<0x44>(c, d);
                        let cd1 = _mm256_shuffle_ps::<0xee>(c, d);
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
                        let col = [
                            _mm256_sub_ps(rows[0][i], mid),
                            rows[1][i],
                            mid,
                            rows[3][i],
                            _mm256_sub_ps(rows[4][i], mid),
                        ];
                        for (j, val) in col.into_iter().enumerate() {
                            let mag = _mm256_andnot_ps(_mm256_set1_ps(-0.0), val);
                            // An inactive lane can still contain a left halo.
                            let mag =
                                if len == 8 { mag } else { _mm256_and_ps(mag, _mm256_castsi256_ps(mask)) };
                            peak = _mm256_max_ps(peak, mag);
                            let offset = (j * 5 + i) * stride + c * tb + pos + k;
                            // SAFETY: each V row owns tb floats, pos+k+len <= blk.n() <= tb.
                            // Only the active prefix of a short segment is written.
                            unsafe {
                                let ptr = v.as_mut_ptr().add(offset);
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
            let mut lanes = [0f32; 8];
            // SAFETY: lanes has exactly eight elements.
            unsafe { _mm256_storeu_ps(lanes.as_mut_ptr(), peak) };
            // Nonnegative float bits order like unsigned integers. Workers
            // join before the peaks are consumed. Only write on a new high.
            let bits = lanes.into_iter().fold(0., f32::max).to_bits();
            if bits > peaks[c].load(Ordering::Relaxed) {
                peaks[c].fetch_max(bits, Ordering::Relaxed);
            }
            if blk.n() < tb {
                for j in 0..STAGES {
                    let base = j * stride + c * tb;
                    v[base + blk.n()..base + tb].fill(0.);
                }
            }
        }
    }

    // SAFETY: AVX2/FMA available, m contains all STAGES planes of this
    // padded block. Only this worker writes its 2×2 tiles of the full
    // O × (H/2) × (W/2) output. Write every tile even on overflow.
    #[target_feature(enable = "avx2,fma")]
    unsafe fn output(
        &self,
        m: &[f32],
        bias: &[f32],
        blk: TileBlock<'_>,
        out: *mut f32,
        direct: &Direct<'_>,
    ) -> bool {
        let (tb, tw, ow, oh) = (blk.tb, self.w / 4, self.w / 2, self.h / 2);
        let stride = plane_stride(self.o, tb);
        let mut nonfinite = _mm256_setzero_si256();
        let exponent = _mm256_set1_epi32(0x7f800000);
        // For an aligned channel dot of magnitude M the linear prefix
        // estimate for accumulated roundoff is u M (C+1)/2.
        let cutoff = _mm256_set1_ps(3e-5 * 4. / (f32::EPSILON * (self.c + 1) as f32));
        let mut valid = true;
        let mut buf = [0f32; 4 * MAX_TILES];
        for (o, &b) in bias.iter().enumerate() {
            let bv = _mm256_set1_ps(b);
            for k in (0..tb).step_by(8) {
                let load = |r: usize, c: usize| {
                    let off = (r * 5 + c) * stride + o * tb + k;
                    // SAFETY: the last eight-lane load ends at tb, a multiple of NR.
                    unsafe { _mm256_loadu_ps(m.as_ptr().add(off)) }
                };
                // Only the middle row or column of products is shared.
                let mut peak = _mm256_setzero_ps();
                for i in 0..5 {
                    let magnitude = |x| _mm256_andnot_ps(_mm256_set1_ps(-0.), x);
                    peak = _mm256_max_ps(peak, magnitude(load(i, 2)));
                    if i != 2 {
                        peak = _mm256_max_ps(peak, magnitude(load(2, i)));
                    }
                }
                let pairs: [[__m256; 2]; 5] = std::array::from_fn(|i| {
                    let mid = load(i, 2);
                    [
                        _mm256_add_ps(mid, _mm256_add_ps(load(i, 0), load(i, 1))),
                        _mm256_add_ps(mid, _mm256_add_ps(load(i, 3), load(i, 4))),
                    ]
                });
                for j in 0..2 {
                    let mut finish = |col: usize| {
                        let sides = _mm256_add_ps(pairs[j * 3][col], pairs[j * 3 + 1][col]);
                        let z = _mm256_add_ps(_mm256_add_ps(pairs[2][col], sides), bv);
                        // Test before SiLU. A finite input difference or partial
                        // product can overflow even with finite cached filters.
                        let bits = _mm256_and_si256(_mm256_castps_si256(z), exponent);
                        nonfinite = _mm256_or_si256(nonfinite, _mm256_cmpeq_epi32(bits, exponent));
                        crate::cpu::elementwise::silu8(z)
                    };
                    let (a, b) = (finish(0), finish(1));
                    let (lo, hi) = (_mm256_unpacklo_ps(a, b), _mm256_unpackhi_ps(a, b));
                    let (first, second) = if tw.is_multiple_of(8) {
                        // Swap the middle two output pairs in each register.
                        let swap = |v| _mm256_castpd_ps(_mm256_permute4x64_pd::<0xd8>(_mm256_castps_pd(v)));
                        (swap(lo), swap(hi))
                    } else {
                        (_mm256_permute2f128_ps::<0x20>(lo, hi), _mm256_permute2f128_ps::<0x31>(lo, hi))
                    };
                    // SAFETY: row j holds 2*tb floats. k+8 <= tb <= MAX_TILES.
                    unsafe {
                        let dst = buf.as_mut_ptr().add(j * 2 * tb + 2 * k);
                        _mm256_storeu_ps(dst, first);
                        _mm256_storeu_ps(dst.add(8), second);
                    }
                }
                let mut mask = _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_GT_OQ>(peak, cutoff)) as u32;
                if mask != 0 && valid {
                    // Longer reductions use several KC blocks. Return to
                    // regular GEMM for those or for a dense set of hits.
                    let hits = mask.count_ones() as usize;
                    if self.c * 9 > crate::cpu::gemm::KC
                        || direct.count.fetch_add(hits, Ordering::Relaxed) + hits > direct.limit
                    {
                        valid = false;
                        continue;
                    }
                    while mask != 0 {
                        let lane = mask.trailing_zeros() as usize;
                        mask &= mask - 1;
                        let pos = k + if tw.is_multiple_of(8) { lane % 4 * 2 + lane / 4 } else { lane };
                        let z = direct.tile(o, blk.t0 + pos, b);
                        buf[2 * pos..2 * pos + 2].copy_from_slice(&z[..2]);
                        buf[2 * (tb + pos)..2 * (tb + pos) + 2].copy_from_slice(&z[2..]);
                    }
                }
            }
            for (ty, tx, n, pos) in blk.segments(tw) {
                // SAFETY: pos+n <= tb, 2*ty+1 < oh and 2*(tx+n) <= ow.
                // Each segment corresponds to a distinct span of both rows.
                unsafe {
                    let dst = out.add((o * oh + 2 * ty) * ow + 2 * tx);
                    dst.copy_from_nonoverlapping(buf.as_ptr().add(pos * 2), n * 2);
                    dst.add(ow).copy_from_nonoverlapping(buf.as_ptr().add((pos + tb) * 2), n * 2);
                }
            }
        }
        valid && _mm256_movemask_epi8(nonfinite) == 0
    }
}

// Offset adjacent transform planes by one cache line, avoiding the
// power-of-two strides that otherwise map 25 streams to the same sets.
fn plane_stride(channels: usize, tb: usize) -> usize {
    channels * tb + 16
}

// Setup and work distribution dominate on small maps. Thresholds are
// expressed in input pixels, separately for the three FOLO-n channel pairs.
fn worth_transforming(c: usize, o: usize, hw: usize) -> bool {
    match (c, o) {
        (16, 32) => hw >= 48 * 1024,
        (64, 64) => hw >= 12 * 1024,
        (128, 128) => hw >= 6 * 1024,
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Conv2dParams, UnaryOp, no_grad, rng::Rng};

    /// All 25 × 9 pairs of spatial basis vectors, with nine output
    /// channels for the kernel taps. Check the entire canvas, so this
    /// exercises both sides of every interior overlap and the padded edges.
    #[test]
    fn basis_vectors_land_at_the_requested_stride() {
        if !has_avx2_fma() {
            return;
        }
        let grid = Grid { c: 1, o: 9, h: 8, w: 8 };
        let mut f = [0f32; 81];
        for i in 0..9 {
            f[10 * i] = 1.;
        }
        let u = Filter::new(&f, 9, 1).unwrap();
        // Include all 5×5 tile positions and impulses on the outer edges.
        for p in 0..64 {
            let mut x = [0.; 64];
            x[p] = 1.;
            let mut y = [f32::NAN; 144];
            assert!(grid.compute(&x, &f, &u, &[0.; 9], &mut y));
            for (i, &value) in y.iter().enumerate() {
                let (tap, oy, ox) = (i / 16, (i / 4) % 4, i % 4);
                let hit = 2 * oy + tap / 3 == p / 8 + 1 && 2 * ox + tap % 3 == p % 8 + 1;
                let expected = if hit { 1. / (1. + (-1f32).exp()) } else { 0. };
                assert!((value - expected).abs() < 2e-6, "input {p}, tap {tap}, ({oy},{ox}) = {value}");
            }
        }
    }

    #[test]
    fn matches_fused_convolution_across_workers_row_tails_and_weight_updates() -> Result<()> {
        if !has_avx2_fma() {
            return Ok(());
        }
        let mut rng = Rng::seed(2316);
        // The second case spans 39 tiles per row with a partial final block.
        for (c, o, h, w) in [(16, 32, 192, 320), (64, 64, 92, 156), (128, 128, 80, 80)] {
            let x = Tensor::randn([1, c, h, w + 1], 0., 0.5, &mut rng).narrow(3, 1, w)?;
            let weight = Tensor::randn([o, c, 3, 3], 0., 0.04, &mut rng);
            let bias = Tensor::randn([o + 1], 0., 0.3, &mut rng).narrow(0, 1, o)?;
            let p = Conv2dParams { stride: [2; 2], padding: [1; 2], ..Default::default() };
            let run = |workers| {
                rayon::ThreadPoolBuilder::new().num_threads(workers).build().unwrap().install(|| {
                    let _ng = no_grad();
                    try_downsample_silu(&x, &weight, &bias)?
                        .expect("eligible downsampling grid")
                        .to_vec::<f32>()
                })
            };
            assert!(try_downsample_silu(&x, &weight, &bias)?.is_none());
            let _ng = no_grad();
            let expected = x.conv2d_act(&weight, Some(&bias), &p, Some(UnaryOp::Silu))?.to_vec::<f32>()?;
            let actual = run(4)?;
            assert_eq!(actual.len(), expected.len());
            assert!(actual.iter().zip(expected).all(|(a, b)| (a - b).abs() < 3e-5 + 1e-5 * b.abs()));
            if c == 64 {
                assert!(run(1)?.iter().zip(&actual).all(|(a, b)| a.to_bits() == b.to_bits()));
                weight.copy_from(&Tensor::zeros([o, c, 3, 3]))?;
                bias.copy_from(&Tensor::zeros([o]))?;
                assert!(run(4)?.iter().all(|&v| v == 0.));
            }
        }
        Ok(())
    }

    #[test]
    fn admission_uses_all_channels_across_worker_partitions() {
        if !has_avx2_fma() {
            return;
        }
        // Two distant peaks land in different blocks with four workers.
        // Their combined scale must make the same decision as one worker.
        let grid = Grid { c: 2, o: 1, h: 16, w: 128 };
        let mut w = [0.; 18];
        w[4] = 1.;
        w[13] = 1.;
        let filter = Filter::new(&w, 1, 2).unwrap();
        let mut x = vec![0.; 2 * 16 * 128];
        x[0] = 300.;
        x[16 * 128 + 14 * 128] = 300.;
        for workers in [1, 4] {
            let pool = rayon::ThreadPoolBuilder::new().num_threads(workers).build().unwrap();
            let mut y = vec![0.; 8 * 64];
            assert!(!pool.install(|| grid.compute(&x, &w, &filter, &[0.], &mut y)));
        }
    }

    #[test]
    fn finite_cancellation_in_inputs_and_weights_falls_back() -> Result<()> {
        if !has_avx2_fma() {
            return Ok(());
        }
        let _ng = no_grad();
        let x = Tensor::zeros([1, 64, 96, 160]);
        let w = Tensor::zeros([64, 64, 3, 3]);
        let bias = Tensor::zeros([64]);
        let p = Conv2dParams { stride: [2; 2], padding: [1; 2], ..Default::default() };
        let check = || -> Result<()> {
            assert!(try_downsample_silu(&x, &w, &bias)?.is_none());
            let plain = x.conv2d_act(&w, Some(&bias), &p, Some(UnaryOp::Silu))?;
            let y = plain.with_f32_slice(|a| a[2])?;
            assert!((y - 1. / (1. + (-1f32).exp())).abs() < 2e-6);
            Ok(())
        };
        let big = (1 << 26) as f32;
        x.update_f32(|a| {
            a[3] = 1.;
            a[5] = big;
        })?;
        w.update_f32(|g| g[3] = 1.)?;
        // A rounded 1 - 2^26 would lose the 1 from the requested dot.
        check()?;
        // An unrelated channel's large value must not disable the transform.
        w.update_f32(|g| {
            g[3] = 0.;
            g[12] = 1.;
        })?;
        assert!(try_downsample_silu(&x, &w, &bias)?.is_some());
        // Update the same cached storage. This time 2^26 + 1 rounds away
        // the right tap, even though all inputs have magnitude <= 1.
        x.update_f32(|a| {
            a[3] = 0.;
            a[5] = 1.;
        })?;
        w.update_f32(|g| {
            g[12] = 0.;
            g[3] = big;
            g[5] = 1.;
        })?;
        check()?;
        // Also catch accumulation across channels. No individual product
        // has a large enough magnitude to trip a per-channel check here.
        x.update_f32(|a| {
            for ch in a.as_chunks_mut::<{ 96 * 160 }>().0 {
                ch[3] = 1.75e-6;
                ch[5] = 64.;
            }
        })?;
        w.update_f32(|g| {
            g.fill(0.);
            for row in &mut g.as_chunks_mut::<9>().0[..64] {
                row[3] = 1.;
            }
        })?;
        assert!(try_downsample_silu(&x, &w, &bias)?.is_none());
        let plain = x.conv2d_act(&w, Some(&bias), &p, Some(UnaryOp::Silu))?;
        assert!(plain.with_f32_slice(|a| a[2])? > 5e-5);
        Ok(())
    }

    #[test]
    fn repeated_small_terms_use_ordinary_tap_order() -> Result<()> {
        if !has_avx2_fma() {
            return Ok(());
        }
        let _ng = no_grad();
        let p = Conv2dParams { stride: [2; 2], padding: [1; 2], ..Default::default() };
        for (c, o, h, w) in [(16, 32, 160, 320), (16, 32, 180, 300), (64, 64, 96, 160), (128, 128, 80, 80)] {
            let x = Tensor::zeros([1, c, h, w]);
            let wt = Tensor::zeros([o, c, 3, 3]);
            let bias = Tensor::zeros([o]);
            x.update_f32(|a| {
                for ch in a.chunks_exact_mut(h * w) {
                    for j in 0..8 {
                        // One affected lane per run so a wrong grouped
                        // permutation cannot repair the right set by chance.
                        let off = 4 * j * w + 4 * j;
                        ch[off + 3] = 14e-6;
                        ch[off + 5] = 448. / c as f32;
                    }
                }
            })?;
            wt.update_f32(|a| {
                for row in a[..c * 9].as_chunks_mut::<9>().0 {
                    row[3] = 1.;
                }
            })?;
            let result = try_downsample_silu(&x, &wt, &bias)?;
            if c > 16 {
                assert!(result.is_none());
            } else {
                let reference = x.conv2d_act(&wt, Some(&bias), &p, Some(UnaryOp::Silu))?.to_vec::<f32>()?;
                let actual = result.unwrap().to_vec::<f32>()?;
                for j in 0..8 {
                    let i = 2 * j * (w / 2) + 2 * j + 2;
                    assert_eq!(actual[i], reference[i]);
                    assert!(actual[i] > 0.0001);
                }
                // A dense set of suspect values must take the whole
                // operation back to GEMM even with just 16 channels.
                x.update_f32(|a| a.fill(28.))?;
                assert!(try_downsample_silu(&x, &wt, &bias)?.is_none());
            }
        }
        Ok(())
    }

    #[test]
    fn unsupported_shapes_and_transform_overflow_fall_back() -> Result<()> {
        let _ng = no_grad();
        let x = Tensor::zeros([1, 64, 96, 160]);
        let w = Tensor::zeros([64, 64, 3, 3]);
        let b = Tensor::zeros([64]);
        for bad in [
            Tensor::zeros([1, 64, 48, 48]),
            Tensor::zeros([2, 64, 96, 160]),
            Tensor::zeros([1, 64, 95, 160]),
            Tensor::zeros([1, 64, 384, 32]),
            x.to_dtype(DType::F16)?,
        ] {
            assert!(try_downsample_silu(&bad, &w, &b)?.is_none());
        }
        if !has_avx2_fma() {
            return Ok(());
        }
        assert!(try_downsample_silu(&x, &Tensor::full([64, 64, 3, 3], 2e38), &b)?.is_none());
        // A transformed activation can overflow even when the ordinary
        // convolution with a zero filter gives an all-zero result.
        x.update_f32(|v| {
            v[3] = 2e38;
            v[5] = -2e38;
        })?;
        assert!(try_downsample_silu(&x, &w, &b)?.is_none());
        Ok(())
    }
}
