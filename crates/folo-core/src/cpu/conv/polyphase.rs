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
use std::sync::atomic::{AtomicBool, Ordering};

const STAGES: usize = 25;
const MAX_TILES: usize = 128;
const _: () =
    assert!(NR.is_multiple_of(8) && MAX_TILES.is_multiple_of(NR) && super::winograd::SEG.is_multiple_of(8));

/// Try a 3×3 stride-two SiLU convolution with one pixel of zero padding,
/// unit dilation and one group. For batch-one CPU F32 inference only.
/// Returns `None` when unsupported, too small, or a transform overflows.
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
        let filter = wt.derived(derived_key("stride 2, 3x3, 16 filter planes", wt.layout), || {
            try_transform_weights_g::<4, 16>(&f, o, c, true, |[a, b, d]| [a, b, a + d, d])
        });
        let Some(u) = filter.as_deref() else { return Ok(None) };
        let a = contiguous_f32(&input, "downsample_silu")?;
        let b = contiguous_f32(&b, "downsample_silu")?;
        let mut out = alloc_uninit(o * (hw / 4));
        let grid = Grid { c, o, h, w };
        if !grid.compute(&a, u, &b, &mut out) {
            recycle(out);
            return Ok(None);
        }
        Tensor::from_vec(out, [1, o, h / 2, w / 2]).map(Some)
    })
}

struct Grid {
    c: usize,
    o: usize,
    h: usize,
    w: usize,
}

impl Grid {
    fn compute(&self, x: &[f32], u: &[f32], bias: &[f32], out: &mut [f32]) -> bool {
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
        let output = SendPtr(out.as_mut_ptr());
        let output = &output;
        let failed = AtomicBool::new(false);
        run_par(tiles.div_ceil(tb), threads > 1, |block| {
            let t0 = block * tb;
            let blk = TileBlock { ts: Tiles::All(tiles), t0, t1: (t0 + tb).min(tiles), tb };
            with_scratch(STAGES * (vs + ms), |buf| {
                let (v, m) = buf.split_at_mut(STAGES * vs);
                // SAFETY: the entire padded block is private to this task.
                // AVX2/FMA and the contiguous input dimensions are checked above.
                unsafe { self.input(x, blk, v) };
                for xi in 0..STAGES {
                    // g1 occurs twice on each axis. Do not duplicate the
                    // corresponding filter panels or merge the distinct inputs.
                    const MAP: [usize; 5] = [0, 1, 2, 1, 3];
                    let ui = 4 * MAP[xi / 5] + MAP[xi % 5];
                    let a = &u[ui * us..(ui + 1) * us];
                    let b = &v[xi * vs..xi * vs + c * tb];
                    let dst = &mut m[xi * ms..xi * ms + o * tb];
                    gemm_packed_a_strided_b_serial(o, tb, c, a, b, tb, dst, tb);
                }
                // SAFETY: only this task writes tiles t0..t1, each consisting
                // of two non-overlapping 2-pixel rows per output channel.
                // The scope waits for every worker before reading the result.
                if !unsafe { self.output(m, bias, blk, output.0) } {
                    failed.store(true, Ordering::Relaxed);
                }
            });
        });
        !failed.load(Ordering::Relaxed)
    }

    // SAFETY: AVX2/FMA available, x is a full C×H×W image and v holds all
    // STAGES planes of the padded block. Tile rows have W/4 tiles. Each
    // input patch starts at (4*ty-1,4*tx-1) in original coordinates.
    #[target_feature(enable = "avx2,fma")]
    unsafe fn input(&self, image: &[f32], blk: TileBlock<'_>, v: &mut [f32]) {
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
    unsafe fn output(&self, m: &[f32], bias: &[f32], blk: TileBlock<'_>, out: *mut f32) -> bool {
        let (tb, tw, ow, oh) = (blk.tb, self.w / 4, self.w / 2, self.h / 2);
        let stride = plane_stride(self.o, tb);
        let mut nonfinite = _mm256_setzero_si256();
        let exponent = _mm256_set1_epi32(0x7f800000);
        let mut buf = [0f32; 4 * MAX_TILES];
        for (o, &b) in bias.iter().enumerate() {
            let bv = _mm256_set1_ps(b);
            for k in (0..tb).step_by(8) {
                let load = |r: usize, c: usize| {
                    let off = (r * 5 + c) * stride + o * tb + k;
                    // SAFETY: the last eight-lane load ends at tb, a multiple of NR.
                    unsafe { _mm256_loadu_ps(m.as_ptr().add(off)) }
                };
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
        _mm256_movemask_epi8(nonfinite) == 0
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
        let u = try_transform_weights_g::<4, 16>(&f, 9, 1, true, |[a, b, d]| [a, b, a + d, d]).unwrap();
        // Include all 5×5 tile positions and impulses on the outer edges.
        for p in 0..64 {
            let mut x = [0.; 64];
            x[p] = 1.;
            let mut y = [f32::NAN; 144];
            assert!(grid.compute(&x, &u, &[0.; 9], &mut y));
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
