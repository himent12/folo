//! Fused CPU `F32` `no_grad` LayerScale residual (`out[b, c, i] = x[b, c, i] + gamma[c] * delta[b, c, i]`).
//!
//! Extracts uniquely owned tight backing buffers via [`Tensor::try_into_unique_cpu_f32`] so no
//! `StorageCell` lock is ever held across Rayon joins or nested cache drops. When both `x` and
//! `delta` are uniquely owned (`try_layerscale_residual_cpu_owned`), mutates `delta` in place in
//! parallel with zero locks and zero allocations. For borrowed `x` (`try_layerscale_residual_cpu`),
//! serial calls mutate uniquely owned `delta` in place under `x`'s single read lock, while parallel
//! calls read `x` per-chunk via non-blocking `try_with_views` + `storage_write_generation` checks
//! into a pooled output buffer (falling back cleanly to a single-lock serial pass on writer
//! contention). Uses 4×8-unrolled AVX2+FMA on x86-64 with a portable scalar fallback everywhere else.

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;
use std::ops::Range;
use std::sync::atomic::{AtomicBool, Ordering};

use folo_core::{DType, Tensor};
use rayon::prelude::*;

#[cfg(target_arch = "x86_64")]
use crate::model::attn_simd::has_avx2_fma;
use crate::model::attn_simd::is_cpu_f32;

/// Element threshold above which LayerScale residual fans out across Rayon workers.
pub(super) const LAYERSCALE_PAR_MIN: usize = 131_072;

/// Result of attempting the fused CPU LayerScale residual path with borrowed `x`.
pub(super) enum ResidualOutcome {
    /// Computed on the fused CPU `F32` `no_grad` path.
    Computed(Tensor),
    /// Inputs were ineligible (training, GPU, `F16`, or non-contiguous); returns `delta` untouched.
    Fallback(Tensor),
}

/// Result of attempting the fused CPU LayerScale residual path with owned `x` and `delta`.
pub(super) enum OwnedResidualOutcome {
    /// Computed on the fused CPU `F32` `no_grad` path.
    Computed(Tensor),
    /// Inputs were ineligible; returns both `x` and `delta` untouched.
    Fallback { x: Tensor, delta: Tensor },
}

fn check_layerscale_dims(
    x: &Tensor,
    delta: &Tensor,
    gamma: &Tensor,
    out_dtype: DType,
) -> Option<(usize, usize, usize, usize, usize, usize)> {
    let (b, c, h, w) = x.dims4().ok()?;
    let hw = h.checked_mul(w)?;
    let total = b.checked_mul(c).and_then(|bc| bc.checked_mul(hw))?;
    let eligible = !folo_core::is_grad_enabled()
        && out_dtype == DType::F32
        && total > 0
        && hw > 0
        && is_cpu_f32(x, &[b, c, h, w])
        && is_cpu_f32(delta, &[b, c, h, w])
        && is_cpu_f32(gamma, &[c])
        && x.is_contiguous()
        && delta.is_contiguous()
        && gamma.is_contiguous();
    eligible.then_some((b, c, h, w, hw, total))
}

fn try_serial_inplace_with_x(
    x: &Tensor,
    x_range: Range<usize>,
    ds: &mut [f32],
    gs: &[f32],
    b: usize,
    c: usize,
    hw: usize,
) -> bool {
    x.with_view(|view| {
        let Ok(cpu) = view.storage.as_cpu("layerscale") else {
            return false;
        };
        let Ok(data) = cpu.as_f32("layerscale") else {
            return false;
        };
        let Some(xs) = data.get(x_range) else {
            return false;
        };
        layerscale_residual_inplace_slices_serial(xs, ds, gs, b, c, hw);
        true
    })
}

#[allow(clippy::too_many_arguments)]
fn try_serial_out_with_x(
    x: &Tensor,
    x_range: Range<usize>,
    ds: &[f32],
    gs: &[f32],
    out: &mut [f32],
    b: usize,
    c: usize,
    hw: usize,
) -> bool {
    x.with_view(|view| {
        let Ok(cpu) = view.storage.as_cpu("layerscale") else {
            return false;
        };
        let Ok(data) = cpu.as_f32("layerscale") else {
            return false;
        };
        let Some(xs) = data.get(x_range) else {
            return false;
        };
        layerscale_residual_out_slices_serial(xs, ds, gs, out, b, c, hw);
        true
    })
}

/// Try the fused CPU `F32` `no_grad` LayerScale residual with owned `x` and `delta`:
/// `out[b, c, i] = x[b, c, i] + gamma[c] * delta[b, c, i]`.
///
/// When both `x` and `delta` have unique tight backing storage (e.g., the second LayerScale
/// `mid + gamma2 * ffn_out`), extracts both buffers via [`Tensor::try_into_unique_cpu_f32`] and
/// computes in parallel with zero locks and zero allocations, recycling `x`'s buffer afterwards.
pub(super) fn try_layerscale_residual_cpu_owned(
    x: Tensor,
    delta: Tensor,
    gamma: &Tensor,
    out_dtype: DType,
) -> folo_core::Result<OwnedResidualOutcome> {
    let Some((b, c, h, w, hw, _total)) = check_layerscale_dims(&x, &delta, gamma, out_dtype) else {
        return Ok(OwnedResidualOutcome::Fallback { x, delta });
    };

    match x.try_into_unique_cpu_f32() {
        Ok(x_vec) => {
            let gamma_vec = match folo_core::cpu::snapshot_f32(gamma) {
                Ok(g) => g,
                Err(err) => {
                    folo_core::cpu::recycle_buffer(x_vec);
                    return Err(err);
                }
            };
            let mut d_vec = match delta.try_into_unique_cpu_f32() {
                Ok(v) => v,
                Err(delta) => match folo_core::cpu::snapshot_f32(&delta) {
                    Ok(v) => v,
                    Err(err) => {
                        folo_core::cpu::recycle_buffer(x_vec);
                        return Err(err);
                    }
                },
            };
            layerscale_residual_inplace_slices(&x_vec, &mut d_vec, &gamma_vec, b, c, hw);
            folo_core::cpu::recycle_buffer(x_vec);
            Ok(OwnedResidualOutcome::Computed(Tensor::from_vec(d_vec, [b, c, h, w])?))
        }
        Err(x) => match try_layerscale_residual_cpu(&x, delta, gamma, out_dtype)? {
            ResidualOutcome::Computed(out) => Ok(OwnedResidualOutcome::Computed(out)),
            ResidualOutcome::Fallback(delta) => Ok(OwnedResidualOutcome::Fallback { x, delta }),
        },
    }
}

/// Try the fused CPU `F32` `no_grad` LayerScale residual with borrowed `x`:
/// `out[b, c, i] = x[b, c, i] + gamma[c] * delta[b, c, i]`.
///
/// Never holds `x`'s read guard across a Rayon join and never mutates shared, offset, or oversized
/// `delta` storage. Serial calls mutate uniquely owned `delta` in place under `x`'s single read
/// lock; parallel calls read `x` per-chunk via non-blocking [`Tensor::try_with_views`] verified by
/// [`Tensor::storage_write_generation`] into a pooled output buffer, falling back cleanly if a
/// concurrent writer intervenes.
pub(super) fn try_layerscale_residual_cpu(
    x: &Tensor,
    delta: Tensor,
    gamma: &Tensor,
    out_dtype: DType,
) -> folo_core::Result<ResidualOutcome> {
    let Some((b, c, h, w, hw, total)) = check_layerscale_dims(x, &delta, gamma, out_dtype) else {
        return Ok(ResidualOutcome::Fallback(delta));
    };
    let Some(x_range) = x.layout().contiguous_range() else {
        return Ok(ResidualOutcome::Fallback(delta));
    };

    // Copy tiny `gamma` (`[C]`) up front so its read lock is released before touching `x` or `delta`.
    let gamma_vec = folo_core::cpu::snapshot_f32(gamma)?;
    let use_par = total > LAYERSCALE_PAR_MIN && rayon::current_num_threads() > 1;

    if !use_par {
        match delta.try_into_unique_cpu_f32() {
            Ok(mut delta_vec) => {
                if try_serial_inplace_with_x(x, x_range, &mut delta_vec, &gamma_vec, b, c, hw) {
                    return Ok(ResidualOutcome::Computed(Tensor::from_vec(delta_vec, [b, c, h, w])?));
                }
                return Ok(ResidualOutcome::Fallback(Tensor::from_vec(delta_vec, [b, c, h, w])?));
            }
            Err(delta) => {
                let mut out = folo_core::cpu::snapshot_f32(&delta)?;
                if try_serial_inplace_with_x(x, x_range, &mut out, &gamma_vec, b, c, hw) {
                    return Ok(ResidualOutcome::Computed(Tensor::from_vec(out, [b, c, h, w])?));
                }
                folo_core::cpu::recycle_buffer(out);
                return Ok(ResidualOutcome::Fallback(delta));
            }
        }
    }

    enum DeltaBuf {
        Owned(Vec<f32>),
        Snapshotted { buf: Vec<f32>, orig: Tensor },
    }
    let delta_buf = match delta.try_into_unique_cpu_f32() {
        Ok(v) => DeltaBuf::Owned(v),
        Err(orig) => DeltaBuf::Snapshotted { buf: folo_core::cpu::snapshot_f32(&orig)?, orig },
    };
    let d_slice: &[f32] = match &delta_buf {
        DeltaBuf::Owned(v) | DeltaBuf::Snapshotted { buf: v, .. } => v.as_slice(),
    };

    // Allocate output outside any storage lock and keep `delta_buf` unmodified while reading `x`
    // locklessly so partial mutation can never occur if a concurrent writer intervenes.
    let mut out = folo_core::cpu::take_buffer(total);
    let before_gen = x.storage_write_generation();
    let ok = AtomicBool::new(true);
    let planes_per_task = (16_384 / hw.max(1)).max(1);
    let elems_per_task = planes_per_task * hw;

    out[..total].par_chunks_mut(elems_per_task).enumerate().for_each(|(ti, o_chunk)| {
        if !ok.load(Ordering::Relaxed) {
            return;
        }
        let off = ti * elems_per_task;
        let len = o_chunk.len();
        let chunk_ok = Tensor::try_with_views(&[x], |views| {
            if x.storage_write_generation() != before_gen {
                return false;
            }
            let Ok(cpu) = views[0].storage.as_cpu("layerscale") else {
                return false;
            };
            let Ok(data) = cpu.as_f32("layerscale") else {
                return false;
            };
            let Some(xs_all) = data.get(x_range.clone()) else {
                return false;
            };
            layerscale_chunk_out(
                ti * planes_per_task,
                &xs_all[off..off + len],
                &d_slice[off..off + len],
                &gamma_vec,
                o_chunk,
                c,
                hw,
            );
            true
        })
        .unwrap_or(false);
        if !chunk_ok {
            ok.store(false, Ordering::Relaxed);
        }
    });

    if ok.load(Ordering::Acquire) && x.storage_write_generation() == before_gen {
        match delta_buf {
            DeltaBuf::Owned(v) | DeltaBuf::Snapshotted { buf: v, .. } => folo_core::cpu::recycle_buffer(v),
        }
        return Ok(ResidualOutcome::Computed(Tensor::from_vec(out, [b, c, h, w])?));
    }

    // A concurrent writer intervened on `x`: read one consistent snapshot serially under `x`'s
    // single read lock with zero Rayon calls inside the lock (deadlock-free on FIFO pools).
    if try_serial_out_with_x(x, x_range, d_slice, &gamma_vec, &mut out, b, c, hw) {
        match delta_buf {
            DeltaBuf::Owned(v) | DeltaBuf::Snapshotted { buf: v, .. } => folo_core::cpu::recycle_buffer(v),
        }
        return Ok(ResidualOutcome::Computed(Tensor::from_vec(out, [b, c, h, w])?));
    }

    folo_core::cpu::recycle_buffer(out);
    let orig_delta = match delta_buf {
        DeltaBuf::Owned(v) => Tensor::from_vec(v, [b, c, h, w])?,
        DeltaBuf::Snapshotted { buf, orig } => {
            folo_core::cpu::recycle_buffer(buf);
            orig
        }
    };
    Ok(ResidualOutcome::Fallback(orig_delta))
}

#[inline]
fn layerscale_chunk_inplace(
    base_plane: usize,
    x_chunk: &[f32],
    d_chunk: &mut [f32],
    gs: &[f32],
    c: usize,
    hw: usize,
) {
    #[cfg(target_arch = "x86_64")]
    let use_avx2 = has_avx2_fma();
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
}

#[inline]
fn layerscale_chunk_out(
    base_plane: usize,
    x_chunk: &[f32],
    d_chunk: &[f32],
    gs: &[f32],
    o_chunk: &mut [f32],
    c: usize,
    hw: usize,
) {
    #[cfg(target_arch = "x86_64")]
    let use_avx2 = has_avx2_fma();
    for (pi, ((xp, dp), op)) in
        x_chunk.chunks_exact(hw).zip(d_chunk.chunks_exact(hw)).zip(o_chunk.chunks_exact_mut(hw)).enumerate()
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
}

fn layerscale_residual_inplace_slices_serial(
    xs: &[f32],
    ds: &mut [f32],
    gs: &[f32],
    b: usize,
    c: usize,
    hw: usize,
) {
    let total = b
        .checked_mul(c)
        .and_then(|bc| bc.checked_mul(hw))
        .expect("layerscale_residual_inplace_slices: total overflow");
    if total == 0 || hw == 0 {
        return;
    }
    assert!(xs.len() >= total && ds.len() >= total && gs.len() >= c);
    layerscale_chunk_inplace(0, &xs[..total], &mut ds[..total], gs, c, hw);
}

fn layerscale_residual_out_slices_serial(
    xs: &[f32],
    ds: &[f32],
    gs: &[f32],
    out: &mut [f32],
    b: usize,
    c: usize,
    hw: usize,
) {
    let total = b
        .checked_mul(c)
        .and_then(|bc| bc.checked_mul(hw))
        .expect("layerscale_residual_out_slices: total overflow");
    if total == 0 || hw == 0 {
        return;
    }
    assert!(xs.len() >= total && ds.len() >= total && out.len() >= total && gs.len() >= c);
    layerscale_chunk_out(0, &xs[..total], &ds[..total], gs, &mut out[..total], c, hw);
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
    let total = b
        .checked_mul(c)
        .and_then(|bc| bc.checked_mul(hw))
        .expect("layerscale_residual_inplace_slices: total overflow");
    if total == 0 || hw == 0 {
        return;
    }
    assert!(xs.len() >= total && ds.len() >= total && gs.len() >= c);

    if total > LAYERSCALE_PAR_MIN && rayon::current_num_threads() > 1 {
        let planes_per_task = (16_384 / hw.max(1)).max(1);
        let elems_per_task = planes_per_task * hw;
        ds[..total].par_chunks_mut(elems_per_task).enumerate().for_each(|(ti, d_chunk)| {
            let off = ti * elems_per_task;
            layerscale_chunk_inplace(ti * planes_per_task, &xs[off..off + d_chunk.len()], d_chunk, gs, c, hw);
        });
    } else {
        layerscale_chunk_inplace(0, &xs[..total], &mut ds[..total], gs, c, hw);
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
