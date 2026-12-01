//! Fused cache-tiled AVX2 backward for softmax and log_softmax.

use super::{COL_TILE, dispatch_softmax_grid};
#[cfg(target_arch = "x86_64")]
use super::{avx2_tile_loop, has_avx2, hsum16};
use crate::cpu::elementwise::exp_scalar;
#[cfg(target_arch = "x86_64")]
use crate::cpu::elementwise::exp8;
use crate::cpu::reduce::{REDUCE_BLOCK, tree_combine};

/// 16-lane `sum(g)` (`!DOT`) or `sum(g * y)` (`DOT`), matching `reduce::sum_slice` bit-for-bit.
fn reduce_block<const DOT: bool>(g: &[f32], y: &[f32]) -> f32 {
    if DOT {
        debug_assert_eq!(g.len(), y.len());
    }
    #[cfg(target_arch = "x86_64")]
    if has_avx2() {
        // SAFETY: AVX2 was detected above.
        return unsafe { reduce_block_avx2::<DOT>(g, y) };
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if g.len() >= 16 {
        return super::wasm_simd::reduce_block_wasm::<DOT>(g, y);
    }
    let (mut acc, (gc, gr)) = ([0f32; 16], g.as_chunks::<16>());
    for (idx, gs) in gc.iter().enumerate() {
        for i in 0..16 {
            acc[i] += if DOT { gs[i] * y[idx * 16 + i] } else { gs[i] };
        }
    }
    let off = gc.len() * 16;
    for (i, &gv) in gr.iter().enumerate() {
        acc[i] += if DOT { gv * y[off + i] } else { gv };
    }
    acc.into_iter().sum()
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn reduce_block_avx2<const DOT: bool>(g: &[f32], y: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let ((gc, gr), mut a0, mut a1) = (g.as_chunks::<16>(), _mm256_setzero_ps(), _mm256_setzero_ps());
    for (idx, gs) in gc.iter().enumerate() {
        // SAFETY: `gs` is 16 floats; when `DOT`, `y.len() == g.len()`.
        unsafe {
            let gp = gs.as_ptr();
            let (t0, t1) = if DOT {
                let yp = y.as_ptr().add(idx * 16);
                (
                    _mm256_mul_ps(_mm256_loadu_ps(gp), _mm256_loadu_ps(yp)),
                    _mm256_mul_ps(_mm256_loadu_ps(gp.add(8)), _mm256_loadu_ps(yp.add(8))),
                )
            } else {
                (_mm256_loadu_ps(gp), _mm256_loadu_ps(gp.add(8)))
            };
            (a0, a1) = (_mm256_add_ps(a0, t0), _mm256_add_ps(a1, t1));
        }
    }
    if DOT {
        let mut rprod = [0f32; 16];
        gr.iter().zip(&y[gc.len() * 16..]).enumerate().for_each(|(i, (&gv, &yv))| rprod[i] = gv * yv);
        hsum16(a0, a1, &rprod[..gr.len()])
    } else {
        hsum16(a0, a1, gr)
    }
}

fn reduce_row_blocked<const DOT: bool>(g: &[f32], y: &[f32]) -> f32 {
    if g.len() <= REDUCE_BLOCK {
        return reduce_block::<DOT>(g, y);
    }
    let parts: Vec<f32> = if DOT {
        g.chunks(REDUCE_BLOCK)
            .zip(y.chunks(REDUCE_BLOCK))
            .map(|(gc, yc)| reduce_block::<true>(gc, yc))
            .collect()
    } else {
        g.chunks(REDUCE_BLOCK).map(|gc| reduce_block::<false>(gc, &[])).collect()
    };
    tree_combine(parts, |a, b| a + b).unwrap_or(0.0)
}

fn softmax_bwd_row<const LOG: bool>(y: &[f32], g: &[f32], out: &mut [f32]) {
    debug_assert!(y.len() == g.len() && y.len() == out.len());
    let red = if LOG { reduce_row_blocked::<false>(g, &[]) } else { reduce_row_blocked::<true>(g, y) };
    // SAFETY: AVX2 detected when selected.
    let done = crate::cpu::simd_done!(
        x86: y.len() >= 16 && has_avx2() => unsafe { softmax_bwd_row_apply_avx2::<LOG>(y, g, out, red) },
        wasm: y.len() >= 8 => super::wasm_simd::softmax_bwd_row_apply_wasm::<LOG>(y, g, out, red),
    );
    for ((o, &yv), &gv) in out[done..].iter_mut().zip(&y[done..]).zip(&g[done..]) {
        *o = if LOG { gv - exp_scalar(yv) * red } else { yv * (gv - red) };
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn softmax_bwd_row_apply_avx2<const LOG: bool>(y: &[f32], g: &[f32], out: &mut [f32], red: f32) -> usize {
    use std::arch::x86_64::*;
    let ((yc, _), (gc, _), (oc, _), rv) =
        (y.as_chunks::<16>(), g.as_chunks::<16>(), out.as_chunks_mut::<16>(), _mm256_set1_ps(red));
    for ((ys, gs), os) in yc.iter().zip(gc).zip(oc.iter_mut()) {
        // SAFETY: `ys`, `gs`, `os` are 16 floats.
        unsafe {
            for off in [0usize, 8] {
                let (yv, gv) = (_mm256_loadu_ps(ys.as_ptr().add(off)), _mm256_loadu_ps(gs.as_ptr().add(off)));
                let res = if LOG {
                    _mm256_sub_ps(gv, _mm256_mul_ps(exp8(yv), rv))
                } else {
                    _mm256_mul_ps(yv, _mm256_sub_ps(gv, rv))
                };
                _mm256_storeu_ps(os.as_mut_ptr().add(off), res);
            }
        }
    }
    oc.len() * 16
}

/// # Safety
/// `dst_base` points to `d * inner` floats and no other task writes columns `c0..c0 + tw` of this plane.
unsafe fn softmax_bwd_col_tile<const LOG: bool>(
    y: &[f32],
    g: &[f32],
    dst_base: *mut f32,
    d: usize,
    inner: usize,
    c0: usize,
    tw: usize,
) {
    #[cfg(target_arch = "x86_64")]
    if has_avx2() {
        // SAFETY: AVX2 detected; caller guarantees disjoint column strip.
        return unsafe { softmax_bwd_col_tile_avx2::<LOG>(y, g, dst_base, d, inner, c0, tw) };
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if tw >= 4 {
        // SAFETY: caller guarantees disjoint column strip.
        return unsafe {
            super::wasm_simd::softmax_bwd_col_tile_wasm::<LOG>(y, g, dst_base, d, inner, c0, tw)
        };
    }
    let mut red = [0f32; COL_TILE];
    for r in 0..d {
        let off = r * inner + c0;
        let (yrow, grow) = (&y[off..off + tw], &g[off..off + tw]);
        for j in 0..tw {
            red[j] += if LOG { grow[j] } else { grow[j] * yrow[j] };
        }
    }
    for r in 0..d {
        let off = r * inner + c0;
        let (yrow, grow) = (&y[off..off + tw], &g[off..off + tw]);
        // SAFETY: disjoint column strip `c0..c0 + tw` of row `r`.
        let drow = unsafe { std::slice::from_raw_parts_mut(dst_base.add(off), tw) };
        for j in 0..tw {
            drow[j] = if LOG { grow[j] - exp_scalar(yrow[j]) * red[j] } else { yrow[j] * (grow[j] - red[j]) };
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn softmax_bwd_col_tile_avx2<const LOG: bool>(
    y: &[f32],
    g: &[f32],
    dst_base: *mut f32,
    d: usize,
    inner: usize,
    c0: usize,
    tw: usize,
) {
    use std::arch::x86_64::*;
    let mut red = [0f32; COL_TILE];
    // SAFETY: `j + 8 <= tw <= COL_TILE`; caller guarantees disjoint ownership of `c0..c0 + tw` in `dst_base`.
    unsafe {
        for r in 0..d {
            let off = r * inner + c0;
            let (yrow, grow) = (&y[off..off + tw], &g[off..off + tw]);
            avx2_tile_loop!(tw, j => {
                let (rp, gv) = (red.as_mut_ptr().add(j), _mm256_loadu_ps(grow.as_ptr().add(j)));
                let t = if LOG { gv } else { _mm256_mul_ps(gv, _mm256_loadu_ps(yrow.as_ptr().add(j))) };
                _mm256_storeu_ps(rp, _mm256_add_ps(_mm256_loadu_ps(rp), t));
            }; jj => red[jj] += if LOG { grow[jj] } else { grow[jj] * yrow[jj] });
        }
        for r in 0..d {
            let off = r * inner + c0;
            let (yrow, grow, dptr) = (&y[off..off + tw], &g[off..off + tw], dst_base.add(off));
            avx2_tile_loop!(tw, j => {
                let (yv, gv, rv) = (_mm256_loadu_ps(yrow.as_ptr().add(j)), _mm256_loadu_ps(grow.as_ptr().add(j)), _mm256_loadu_ps(red.as_ptr().add(j)));
                let res = if LOG { _mm256_sub_ps(gv, _mm256_mul_ps(exp8(yv), rv)) } else { _mm256_mul_ps(yv, _mm256_sub_ps(gv, rv)) };
                _mm256_storeu_ps(dptr.add(j), res);
            }; jj => *dptr.add(jj) = if LOG { grow[jj] - exp_scalar(yrow[jj]) * red[jj] } else { yrow[jj] * (grow[jj] - red[jj]) });
        }
    }
}

/// Fused backward of `softmax` (`!log`) or `log_softmax` (`log`) along the middle dim of `[outer, d, inner]`.
pub(crate) fn softmax_backward(y: &[f32], g: &[f32], dims: (usize, usize, usize), log: bool) -> Vec<f32> {
    debug_assert_eq!(y.len(), g.len());
    let (_, d, inner) = dims;
    dispatch_softmax_grid(
        y.len(),
        dims,
        &|o, dst| {
            let (yr, gr) = (&y[o * d..(o + 1) * d], &g[o * d..(o + 1) * d]);
            if log { softmax_bwd_row::<true>(yr, gr, dst) } else { softmax_bwd_row::<false>(yr, gr, dst) }
        },
        &|o, c0, tw, dst_base| {
            let (yp, gp) = (&y[o * d * inner..(o + 1) * d * inner], &g[o * d * inner..(o + 1) * d * inner]);
            // SAFETY: caller guarantees disjoint column strip `c0..c0 + tw`.
            unsafe {
                if log {
                    softmax_bwd_col_tile::<true>(yp, gp, dst_base, d, inner, c0, tw);
                } else {
                    softmax_bwd_col_tile::<false>(yp, gp, dst_base, d, inner, c0, tw);
                }
            }
        },
    )
}
