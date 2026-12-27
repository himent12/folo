//! Fused CPU `F32` `no_grad` LayerScale residual (`out[b, c, i] = x[b, c, i] + gamma[c] * delta[b, c, i]`).
//!
//! Mutates uniquely owned contiguous `delta` in place when safe (zero intermediate or output
//! allocations), falling back to a single pooled buffer when `delta` is shared or aliased. Uses
//! 4×8-unrolled AVX2+FMA on x86-64 with a portable scalar fallback everywhere else.

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

use folo_core::{DType, Tensor};
use rayon::prelude::*;

#[cfg(target_arch = "x86_64")]
use crate::model::attn_simd::has_avx2_fma;
use crate::model::attn_simd::{BorrowedF32, is_cpu_f32};

/// Element threshold above which LayerScale residual fans out across Rayon workers.
const LAYERSCALE_PAR_MIN: usize = 65_536;

/// Result of attempting the fused CPU LayerScale residual path.
pub(super) enum ResidualOutcome {
    /// Computed on the fused CPU `F32` `no_grad` path.
    Computed(Tensor),
    /// Inputs were ineligible (training, GPU, `F16`, or non-contiguous); returns `delta` untouched.
    Fallback(Tensor),
}

/// Try the fused CPU `F32` `no_grad` LayerScale residual: `out[b, c, i] = x[b, c, i] + gamma[c] * delta[b, c, i]`.
///
/// Mutates `delta` in place when `delta_exclusive` is true (caller guarantees no other `Tensor` handle
/// clones `delta`'s inner `Arc`) and storage is uniquely owned and non-aliasing (zero heap allocations);
/// otherwise allocates a single pooled output buffer. Returns [`ResidualOutcome::Fallback`] without
/// modifying `delta` when inputs are not eligible (training, GPU, `F16`, or non-contiguous).
pub(super) fn try_layerscale_residual_cpu(
    x: &Tensor,
    delta: Tensor,
    gamma: &Tensor,
    out_dtype: DType,
    delta_exclusive: bool,
) -> folo_core::Result<ResidualOutcome> {
    let Ok((b, c, h, w)) = x.dims4() else {
        return Ok(ResidualOutcome::Fallback(delta));
    };
    let Some(hw) = h.checked_mul(w) else {
        return Ok(ResidualOutcome::Fallback(delta));
    };
    let Some(total) = b.checked_mul(c).and_then(|bc| bc.checked_mul(hw)) else {
        return Ok(ResidualOutcome::Fallback(delta));
    };
    let eligible = !folo_core::is_grad_enabled()
        && out_dtype == DType::F32
        && total > 0
        && is_cpu_f32(x, &[b, c, h, w])
        && is_cpu_f32(&delta, &[b, c, h, w])
        && is_cpu_f32(gamma, &[c])
        && x.is_contiguous()
        && delta.is_contiguous()
        && gamma.is_contiguous();
    if !eligible {
        return Ok(ResidualOutcome::Fallback(delta));
    }

    let can_inplace = delta_exclusive
        && delta.storage_ref_count() == 1
        && !delta.requires_grad()
        && delta.layout().is_non_overlapping()
        && !delta.same_storage(x)
        && !delta.same_storage(gamma);

    if can_inplace {
        let g_borrow = BorrowedF32::prepare(gamma, &[x])?;
        x.with_f32_slice(|xs| {
            g_borrow.with_slice(|gs| {
                delta.update_f32(|ds| {
                    layerscale_residual_inplace_slices(xs, ds, gs, b, c, hw);
                })
            })
        })??;
        return Ok(ResidualOutcome::Computed(delta));
    }

    let d_borrow = BorrowedF32::prepare(&delta, &[x])?;
    let g_borrow = BorrowedF32::prepare(gamma, &[x, &delta])?;
    let mut out = folo_core::cpu::take_buffer(total);
    x.with_f32_slice(|xs| {
        d_borrow.with_slice(|ds| {
            g_borrow.with_slice(|gs| {
                layerscale_residual_out_slices(xs, ds, gs, &mut out, b, c, hw);
                Ok(())
            })
        })
    })??;
    Ok(ResidualOutcome::Computed(Tensor::from_vec(out, [b, c, h, w])?))
}

/// Fused in-place LayerScale residual over contiguous NCHW slices: `ds[b, c, i] = xs[b, c, i] + gs[c] * ds[b, c, i]`.
pub(super) fn layerscale_residual_inplace_slices(
    xs: &[f32],
    ds: &mut [f32],
    gs: &[f32],
    b: usize,
    c: usize,
    hw: usize,
) {
    let total = b * c * hw;
    assert!(xs.len() >= total && ds.len() >= total && gs.len() >= c);
    #[cfg(target_arch = "x86_64")]
    let use_avx2 = has_avx2_fma();

    let run_chunk = |base_plane: usize, x_chunk: &[f32], d_chunk: &mut [f32]| {
        for (pi, (xp, dp)) in x_chunk.chunks_exact(hw).zip(d_chunk.chunks_exact_mut(hw)).enumerate() {
            let g = gs[(base_plane + pi) % c];
            #[cfg(target_arch = "x86_64")]
            if use_avx2 {
                // SAFETY: AVX2+FMA checked above; `xp.len() == dp.len() == hw`.
                unsafe { layerscale_plane_inplace_avx2(xp, dp, g) };
                continue;
            }
            layerscale_plane_inplace_scalar(xp, dp, g);
        }
    };

    if total >= LAYERSCALE_PAR_MIN && rayon::current_num_threads() > 1 {
        let planes_per_task = (16_384 / hw.max(1)).max(1);
        let elems_per_task = planes_per_task * hw;
        ds[..total].par_chunks_mut(elems_per_task).enumerate().for_each(|(ti, d_chunk)| {
            let off = ti * elems_per_task;
            run_chunk(ti * planes_per_task, &xs[off..off + d_chunk.len()], d_chunk);
        });
    } else {
        run_chunk(0, &xs[..total], &mut ds[..total]);
    }
}

/// Fused out-of-place LayerScale residual over contiguous NCHW slices: `out[b, c, i] = xs[b, c, i] + gs[c] * ds[b, c, i]`.
pub(super) fn layerscale_residual_out_slices(
    xs: &[f32],
    ds: &[f32],
    gs: &[f32],
    out: &mut [f32],
    b: usize,
    c: usize,
    hw: usize,
) {
    let total = b * c * hw;
    assert!(xs.len() >= total && ds.len() >= total && out.len() >= total && gs.len() >= c);
    #[cfg(target_arch = "x86_64")]
    let use_avx2 = has_avx2_fma();

    let run_chunk = |base_plane: usize, x_chunk: &[f32], d_chunk: &[f32], o_chunk: &mut [f32]| {
        for (pi, ((xp, dp), op)) in x_chunk
            .chunks_exact(hw)
            .zip(d_chunk.chunks_exact(hw))
            .zip(o_chunk.chunks_exact_mut(hw))
            .enumerate()
        {
            let g = gs[(base_plane + pi) % c];
            #[cfg(target_arch = "x86_64")]
            if use_avx2 {
                // SAFETY: AVX2+FMA checked above; `xp.len() == dp.len() == op.len() == hw`.
                unsafe { layerscale_plane_out_avx2(xp, dp, op, g) };
                continue;
            }
            layerscale_plane_out_scalar(xp, dp, op, g);
        }
    };

    if total >= LAYERSCALE_PAR_MIN && rayon::current_num_threads() > 1 {
        let planes_per_task = (16_384 / hw.max(1)).max(1);
        let elems_per_task = planes_per_task * hw;
        out[..total].par_chunks_mut(elems_per_task).enumerate().for_each(|(ti, o_chunk)| {
            let off = ti * elems_per_task;
            run_chunk(
                ti * planes_per_task,
                &xs[off..off + o_chunk.len()],
                &ds[off..off + o_chunk.len()],
                o_chunk,
            );
        });
    } else {
        run_chunk(0, &xs[..total], &ds[..total], &mut out[..total]);
    }
}

#[inline]
fn layerscale_plane_inplace_scalar(xp: &[f32], dp: &mut [f32], g: f32) {
    for (d, &x) in dp.iter_mut().zip(xp) {
        *d = g.mul_add(*d, x);
    }
}

#[inline]
fn layerscale_plane_out_scalar(xp: &[f32], dp: &[f32], op: &mut [f32], g: f32) {
    for ((o, &x), &d) in op.iter_mut().zip(xp).zip(dp) {
        *o = g.mul_add(d, x);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn layerscale_plane_inplace_avx2(xp: &[f32], dp: &mut [f32], g: f32) {
    let len = dp.len();
    let (xptr, dptr) = (xp.as_ptr(), dp.as_mut_ptr());
    let vg = _mm256_set1_ps(g);
    let mut i = 0usize;
    // SAFETY: `i + 32 <= len` and `i + 8 <= len` guard every unaligned vector load/store; `xp.len() == len`.
    unsafe {
        while i + 32 <= len {
            let d0 = _mm256_fmadd_ps(vg, _mm256_loadu_ps(dptr.add(i)), _mm256_loadu_ps(xptr.add(i)));
            let d1 = _mm256_fmadd_ps(vg, _mm256_loadu_ps(dptr.add(i + 8)), _mm256_loadu_ps(xptr.add(i + 8)));
            let d2 =
                _mm256_fmadd_ps(vg, _mm256_loadu_ps(dptr.add(i + 16)), _mm256_loadu_ps(xptr.add(i + 16)));
            let d3 =
                _mm256_fmadd_ps(vg, _mm256_loadu_ps(dptr.add(i + 24)), _mm256_loadu_ps(xptr.add(i + 24)));
            _mm256_storeu_ps(dptr.add(i), d0);
            _mm256_storeu_ps(dptr.add(i + 8), d1);
            _mm256_storeu_ps(dptr.add(i + 16), d2);
            _mm256_storeu_ps(dptr.add(i + 24), d3);
            i += 32;
        }
        while i + 8 <= len {
            let d0 = _mm256_fmadd_ps(vg, _mm256_loadu_ps(dptr.add(i)), _mm256_loadu_ps(xptr.add(i)));
            _mm256_storeu_ps(dptr.add(i), d0);
            i += 8;
        }
        for j in i..len {
            let p = dptr.add(j);
            *p = g.mul_add(*p, *xptr.add(j));
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn layerscale_plane_out_avx2(xp: &[f32], dp: &[f32], op: &mut [f32], g: f32) {
    let len = op.len();
    let (xptr, dptr, optr) = (xp.as_ptr(), dp.as_ptr(), op.as_mut_ptr());
    let vg = _mm256_set1_ps(g);
    let mut i = 0usize;
    // SAFETY: `i + 32 <= len` and `i + 8 <= len` guard every vector load/store; all slices have length `len`.
    unsafe {
        while i + 32 <= len {
            let o0 = _mm256_fmadd_ps(vg, _mm256_loadu_ps(dptr.add(i)), _mm256_loadu_ps(xptr.add(i)));
            let o1 = _mm256_fmadd_ps(vg, _mm256_loadu_ps(dptr.add(i + 8)), _mm256_loadu_ps(xptr.add(i + 8)));
            let o2 =
                _mm256_fmadd_ps(vg, _mm256_loadu_ps(dptr.add(i + 16)), _mm256_loadu_ps(xptr.add(i + 16)));
            let o3 =
                _mm256_fmadd_ps(vg, _mm256_loadu_ps(dptr.add(i + 24)), _mm256_loadu_ps(xptr.add(i + 24)));
            _mm256_storeu_ps(optr.add(i), o0);
            _mm256_storeu_ps(optr.add(i + 8), o1);
            _mm256_storeu_ps(optr.add(i + 16), o2);
            _mm256_storeu_ps(optr.add(i + 24), o3);
            i += 32;
        }
        while i + 8 <= len {
            let o0 = _mm256_fmadd_ps(vg, _mm256_loadu_ps(dptr.add(i)), _mm256_loadu_ps(xptr.add(i)));
            _mm256_storeu_ps(optr.add(i), o0);
            i += 8;
        }
        for j in i..len {
            *optr.add(j) = g.mul_add(*dptr.add(j), *xptr.add(j));
        }
    }
}
