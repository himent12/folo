//! Fused AVX2+FMA `layer_norm` and `rms_norm` forward and backward CPU kernels.
//!
//! Every reduction uses fixed [`REDUCE_BLOCK`] chunking and [`tree_combine`] within rows, and a fixed
//! `(outer, d)`-only block partition with pairwise [`col_sum_slice`] tree reduction for parameter gradients
//! (`dweight`, `dbias`), guaranteeing bitwise reproducibility across rayon thread counts.

#[cfg(not(target_arch = "wasm32"))]
pub(crate) mod conditioned;
mod rms;
#[cfg(test)]
mod tests;
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod wasm_simd;
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
use wasm_simd::{norm_apply_wasm_k, norm_bwd_sums_wasm_k, norm_bwd_write_wasm_k};

pub(crate) use rms::{rms_norm, rms_norm_backward};

use super::elementwise::SendPtr;
use super::reduce::{REDUCE_BLOCK, col_sum_slice, sum_row, sum_sq_diff_row, tree_combine};
use super::{CHUNK, PAR_MIN, alloc_uninit, alloc_zeroed, run_par};
#[cfg(target_arch = "x86_64")]
use super::{has_avx2_fma, simd_avx2};

/// Row-constant coefficients passed into backward write loops.
#[derive(Clone, Copy)]
pub(super) struct BwdCoeffs {
    pub mean: f32,
    pub rstd: f32,
    pub c1: f32,
    pub c2: f32,
}

/// Mutable backward output slices for a row or chunk.
pub(super) struct BwdOuts<'a> {
    pub dx: &'a mut [f32],
    pub dw: Option<&'a mut [f32]>,
    pub db: Option<&'a mut [f32]>,
}

/// Raw pointers for SIMD backward write kernels.
#[cfg(any(target_arch = "x86_64", all(target_arch = "wasm32", target_feature = "simd128")))]
#[derive(Clone, Copy)]
pub(super) struct BwdPtrs {
    pub x: *const f32,
    pub g: *const f32,
    pub w: *const f32,
    pub dx: *mut f32,
    pub dw: *mut f32,
    pub db: *mut f32,
}

#[cfg(any(target_arch = "x86_64", all(target_arch = "wasm32", target_feature = "simd128")))]
impl BwdPtrs {
    #[inline]
    pub(super) fn new(x: &[f32], g: &[f32], w: Option<&[f32]>, out: &mut BwdOuts<'_>) -> Self {
        Self {
            x: x.as_ptr(),
            g: g.as_ptr(),
            w: w.map_or(std::ptr::null(), <[f32]>::as_ptr),
            dx: out.dx.as_mut_ptr(),
            dw: out.dw.as_deref_mut().map_or(std::ptr::null_mut(), <[f32]>::as_mut_ptr),
            db: out.db.as_deref_mut().map_or(std::ptr::null_mut(), <[f32]>::as_mut_ptr),
        }
    }
}

#[inline]
fn chunk_range(c: usize, n_chunks: usize, d: usize) -> (usize, usize) {
    if n_chunks == 1 { (0, d) } else { (c * REDUCE_BLOCK, ((c + 1) * REDUCE_BLOCK).min(d)) }
}

fn tree_sum_vecs(parts: Vec<Vec<f32>>) -> Vec<f32> {
    tree_combine(parts, |mut a, b| {
        col_sum_slice(&mut a, &b);
        a
    })
    .unwrap_or_default()
}

/// Pairwise binary-tree sum of `f64` partials in a fixed order (deterministic cold-path fallback).
#[inline]
pub(super) fn chunked_sum_f64(row: &[f32], f: impl Fn(&[f32]) -> f64) -> f64 {
    if row.len() <= REDUCE_BLOCK {
        return f(row);
    }
    tree_combine(row.chunks(REDUCE_BLOCK).map(f).collect(), |a, b| a + b).unwrap_or(0.0)
}

#[cold]
fn ln_stats_f64(row: &[f32], eps: f32) -> (f32, f32) {
    let inv_d = 1.0 / row.len() as f64;
    let m64 = chunked_sum_f64(row, |c| c.iter().map(|&v| v as f64).sum()) * inv_d;
    let m32 = m64 as f32;
    let m_use = if m32.is_finite() { m32 as f64 } else { m64 };
    let v64 = chunked_sum_f64(row, |c| c.iter().map(|&v| (v as f64 - m_use).powi(2)).sum()) * inv_d;
    (m32, (1.0 / (v64 + eps as f64).sqrt()) as f32)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn sum_block_avx512(x: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let (chunks, rest) = x.as_chunks::<16>();
    let mut a = _mm512_setzero_ps();
    for c in chunks {
        // SAFETY: `c` is `&[f32; 16]`.
        a = _mm512_add_ps(a, unsafe { _mm512_loadu_ps(c.as_ptr()) });
    }
    let mut acc = [0.0f32; 16];
    // SAFETY: `acc` holds 16 `f32` lanes.
    unsafe { _mm512_storeu_ps(acc.as_mut_ptr(), a) };
    for (i, &v) in rest.iter().enumerate() {
        acc[i] += v;
    }
    acc.into_iter().sum()
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn sum_sq_diff_block_avx512(x: &[f32], mean: f32) -> f32 {
    use std::arch::x86_64::*;
    let (chunks, rest) = x.as_chunks::<16>();
    let vm = _mm512_set1_ps(mean);
    let mut a = _mm512_setzero_ps();
    for c in chunks {
        // SAFETY: `c` is `&[f32; 16]`.
        let d = _mm512_sub_ps(unsafe { _mm512_loadu_ps(c.as_ptr()) }, vm);
        a = _mm512_fmadd_ps(d, d, a);
    }
    let mut acc = [0.0f32; 16];
    // SAFETY: `acc` holds 16 `f32` lanes.
    unsafe { _mm512_storeu_ps(acc.as_mut_ptr(), a) };
    for (i, &v) in rest.iter().enumerate() {
        let d = v - mean;
        acc[i] += d * d;
    }
    acc.into_iter().sum()
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn blocked_sum_avx512(row: &[f32], block: impl Fn(&[f32]) -> f32 + Sync) -> f32 {
    if row.len() <= REDUCE_BLOCK {
        return block(row);
    }
    let n_chunks = row.len().div_ceil(REDUCE_BLOCK);
    let mut parts = vec![0.0f32; n_chunks];
    let pp = SendPtr(parts.as_mut_ptr());
    run_par(n_chunks, row.len() >= PAR_MIN, |c| {
        let (s, e) = (c * REDUCE_BLOCK, ((c + 1) * REDUCE_BLOCK).min(row.len()));
        // SAFETY: each chunk index `c` writes a distinct slot in `0..n_chunks`.
        unsafe { *pp.ptr().add(c) = block(&row[s..e]) };
    });
    tree_combine(parts, |a, b| a + b).unwrap_or(0.0)
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn ln_row_stats_avx512(row: &[f32], inv_d: f32, eps: f32) -> (f32, f32) {
    // SAFETY: caller verified `has_avx512f()`.
    let m = blocked_sum_avx512(row, |c| unsafe { sum_block_avx512(c) }) * inv_d;
    // SAFETY: caller verified `has_avx512f()`.
    let v = blocked_sum_avx512(row, |c| unsafe { sum_sq_diff_block_avx512(c, m) }) * inv_d;
    if !m.is_finite() || !v.is_finite() || (v < 1e-30 && eps < 1e-30) {
        return ln_stats_f64(row, eps);
    }
    (m, 1.0 / (v + eps).sqrt())
}

#[inline]
fn ln_row_stats(row: &[f32], inv_d: f32, eps: f32) -> (f32, f32) {
    #[cfg(target_arch = "x86_64")]
    if row.len() >= 16 && super::elementwise::has_avx512f() {
        return ln_row_stats_avx512(row, inv_d, eps);
    }
    let m = sum_row(row) * inv_d;
    let v = sum_sq_diff_row(row, m) * inv_d;
    if !m.is_finite() || !v.is_finite() || (v < 1e-30 && eps < 1e-30) {
        return ln_stats_f64(row, eps);
    }
    (m, 1.0 / (v + eps).sqrt())
}

// ---------- Shared forward apply kernels ----------

#[cfg(any(target_arch = "x86_64", all(target_arch = "wasm32", target_feature = "simd128")))]
macro_rules! dispatch_apply_bools {
    ($w:expr, $b:expr, $k:ident, $ln:ident, $($arg:expr),+) => {
        match ($w, $b) {
            (true, true) => $k::<$ln, true, true>($($arg),+),
            (true, false) => $k::<$ln, true, false>($($arg),+),
            (false, true) => $k::<$ln, false, true>($($arg),+),
            (false, false) => $k::<$ln, false, false>($($arg),+),
        }
    };
}

#[cfg(any(target_arch = "x86_64", all(target_arch = "wasm32", target_feature = "simd128")))]
macro_rules! dispatch_bwd_write_bools {
    ($w:expr, $dw:expr, $db:expr, $k:ident, $ln:ident, $p:expr, $n:expr, $c:expr) => {
        match ($w, $dw, $db) {
            (true, true, true) => $k::<$ln, true, true, true>($p, $n, $c),
            (true, true, false) => $k::<$ln, true, true, false>($p, $n, $c),
            (true, false, true) => $k::<$ln, true, false, true>($p, $n, $c),
            (true, false, false) => $k::<$ln, true, false, false>($p, $n, $c),
            (false, true, true) => $k::<$ln, false, true, true>($p, $n, $c),
            (false, true, false) => $k::<$ln, false, true, false>($p, $n, $c),
            (false, false, true) => $k::<$ln, false, false, true>($p, $n, $c),
            (false, false, false) => $k::<$ln, false, false, false>($p, $n, $c),
        }
    };
}

#[cfg(any(target_arch = "x86_64", all(target_arch = "wasm32", target_feature = "simd128")))]
macro_rules! define_norm_simd {
    (
        $v:ident, $lanes:literal, $k16:literal, [$(#[$meta:meta])*],
        apply: $apply_k:ident, sums: $sums_k:ident, write: $write_k:ident
    ) => {
        $(#[$meta])*
        pub(super) unsafe fn $apply_k<const LN: bool, const W: bool, const B: bool>(
            x: *const f32, y: *mut f32, w: *const f32, b: *const f32, n: usize, m: f32, r: f32,
        ) -> usize {
            let (vm, vr) = ($v!(splat m), $v!(splat r));
            // SAFETY: loops check `off + $lanes <= n`, pointer validity guaranteed by caller.
            unsafe {
                crate::cpu::simd_step_2x!(n, $lanes, |off| {
                    let xv = $v!(ld x.add(off));
                    let nh = if LN { $v!(mul $v!(sub xv, vm), vr) } else { $v!(mul xv, vr) };
                    let out = match (W, B) {
                        (true, true) => $v!(fmadd nh, $v!(ld w.add(off)), $v!(ld b.add(off))),
                        (true, false) => $v!(mul nh, $v!(ld w.add(off))),
                        (false, true) => $v!(add nh, $v!(ld b.add(off))),
                        (false, false) => nh,
                    };
                    $v!(st y.add(off), out);
                })
            }
        }

        $(#[$meta])*
        pub(super) unsafe fn $sums_k<const LN: bool, const W: bool>(
            x: &[f32], g: &[f32], w: &[f32], mean: f32, rstd: f32,
        ) -> (f32, f32, f32) {
            let (mut a, mut i) = ([[0.0f32; 16]; 3], 0usize);
            // SAFETY: caller asserted lengths >= x.len(), loops check `i + 16 <= n`, `a` holds `[f32; 16]` rows.
            unsafe {
                let (vm, vr, z) = ($v!(splat mean), $v!(splat rstd), $v!(zero));
                let (mut s1, mut s2, mut s3) = ([z; $k16], [z; $k16], [z; $k16]);
                while i + 16 <= x.len() {
                    for k in 0..$k16 {
                        let off = i + k * $lanes;
                        let xv = $v!(ld x.as_ptr().add(off));
                        let xh = if LN { $v!(mul $v!(sub xv, vm), vr) } else { $v!(mul xv, vr) };
                        let gv = $v!(ld g.as_ptr().add(off));
                        let gw = if W { $v!(mul gv, $v!(ld w.as_ptr().add(off))) } else { gv };
                        if LN {
                            s1[k] = $v!(add s1[k], gw);
                            s3[k] = $v!(add s3[k], xh);
                        }
                        s2[k] = $v!(fmadd gw, xh, s2[k]);
                    }
                    i += 16;
                }
                for k in 0..$k16 {
                    if LN {
                        $v!(st a[0].as_mut_ptr().add(k * $lanes), s1[k]);
                        $v!(st a[2].as_mut_ptr().add(k * $lanes), s3[k]);
                    }
                    $v!(st a[1].as_mut_ptr().add(k * $lanes), s2[k]);
                }
            }
            crate::cpu::norm::finish_bwd_sums16::<LN, W>(a, &x[i..], &g[i..], if W { &w[i..] } else { &[] }, mean, rstd)
        }

        $(#[$meta])*
        pub(super) unsafe fn $write_k<const LN: bool, const W: bool, const DW: bool, const DB: bool>(
            p: crate::cpu::norm::BwdPtrs, n: usize, c: crate::cpu::norm::BwdCoeffs,
        ) -> usize {
            let (vm, vr, vc1, vc2) = ($v!(splat c.mean), $v!(splat c.rstd), $v!(splat c.c1), $v!(splat c.c2));
            // SAFETY: loops check `off + $lanes <= n`, pointer validity guaranteed by caller.
            unsafe {
                crate::cpu::simd_step_2x!(n, $lanes, |off| {
                    let xv = $v!(ld p.x.add(off));
                    let xh = if LN { $v!(mul $v!(sub xv, vm), vr) } else { $v!(mul xv, vr) };
                    let gv = $v!(ld p.g.add(off));
                    let gw = if W { $v!(mul gv, $v!(ld p.w.add(off))) } else { gv };
                    let diff = if LN { $v!(sub gw, $v!(fmadd xh, vc2, vc1)) } else { $v!(fnmadd xh, vc2, gw) };
                    $v!(st p.dx.add(off), $v!(mul vr, diff));
                    if DW {
                        let dp = p.dw.add(off);
                        $v!(st dp, $v!(fmadd gv, xh, $v!(ld dp)));
                    }
                    if LN && DB {
                        let bp = p.db.add(off);
                        $v!(st bp, $v!(add $v!(ld bp), gv));
                    }
                })
            }
        }
    };
}
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
pub(super) use define_norm_simd;

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn norm_apply_avx512_k<const LN: bool, const W: bool, const B: bool>(
    x: *const f32,
    y: *mut f32,
    w: *const f32,
    b: *const f32,
    n: usize,
    m: f32,
    r: f32,
) -> usize {
    use std::arch::x86_64::*;
    let (vm, vr) = (_mm512_set1_ps(m), _mm512_set1_ps(r));
    // SAFETY: loops check `off + 16 <= n` (and `done + 8 <= n` for the 8-lane masked step);
    // pointer validity is guaranteed by caller.
    unsafe {
        let mut done = crate::cpu::simd_step_2x!(n, 16, |off| {
            let xv = _mm512_loadu_ps(x.add(off));
            let nh = if LN { _mm512_mul_ps(_mm512_sub_ps(xv, vm), vr) } else { _mm512_mul_ps(xv, vr) };
            let out = match (W, B) {
                (true, true) => _mm512_fmadd_ps(nh, _mm512_loadu_ps(w.add(off)), _mm512_loadu_ps(b.add(off))),
                (true, false) => _mm512_mul_ps(nh, _mm512_loadu_ps(w.add(off))),
                (false, true) => _mm512_add_ps(nh, _mm512_loadu_ps(b.add(off))),
                (false, false) => nh,
            };
            _mm512_storeu_ps(y.add(off), out);
        });
        if done + 8 <= n {
            // Pure AVX-512F 8-lane masked step matches AVX2's 8-wide FMA on 8..15 remainders bit-for-bit.
            const K8: __mmask16 = 0x00FF;
            let xv = _mm512_maskz_loadu_ps(K8, x.add(done));
            let nh = if LN { _mm512_mul_ps(_mm512_sub_ps(xv, vm), vr) } else { _mm512_mul_ps(xv, vr) };
            let out = match (W, B) {
                (true, true) => _mm512_fmadd_ps(
                    nh,
                    _mm512_maskz_loadu_ps(K8, w.add(done)),
                    _mm512_maskz_loadu_ps(K8, b.add(done)),
                ),
                (true, false) => _mm512_mul_ps(nh, _mm512_maskz_loadu_ps(K8, w.add(done))),
                (false, true) => _mm512_add_ps(nh, _mm512_maskz_loadu_ps(K8, b.add(done))),
                (false, false) => nh,
            };
            _mm512_mask_storeu_ps(y.add(done), K8, out);
            done += 8;
        }
        done
    }
}

#[cfg(target_arch = "x86_64")]
define_norm_simd!(
    simd_avx2, 8, 2, [#[target_feature(enable = "avx2,fma")]],
    apply: norm_apply_avx2_k, sums: norm_bwd_sums_avx2_k, write: norm_bwd_write_avx2_k
);

#[inline]
fn norm_apply<const LN: bool>(
    x: &[f32],
    y: &mut [f32],
    w: Option<&[f32]>,
    b: Option<&[f32]>,
    m: f32,
    r: f32,
) {
    let n = x.len();
    assert!(y.len() == n && w.is_none_or(|s| s.len() == n) && b.is_none_or(|s| s.len() == n));
    #[cfg(any(target_arch = "x86_64", all(target_arch = "wasm32", target_feature = "simd128")))]
    let (xp, yp, wp, bp) = (
        x.as_ptr(),
        y.as_mut_ptr(),
        w.map_or(std::ptr::null(), <[f32]>::as_ptr),
        b.map_or(std::ptr::null(), <[f32]>::as_ptr),
    );
    // SAFETY: lengths asserted above; feature detected on x86_64.
    #[cfg(target_arch = "x86_64")]
    let done = if n >= 16 && super::elementwise::has_avx512f() {
        unsafe {
            dispatch_apply_bools!(w.is_some(), b.is_some(), norm_apply_avx512_k, LN, xp, yp, wp, bp, n, m, r)
        }
    } else if n >= 8 && has_avx2_fma() {
        unsafe {
            dispatch_apply_bools!(w.is_some(), b.is_some(), norm_apply_avx2_k, LN, xp, yp, wp, bp, n, m, r)
        }
    } else {
        0
    };
    #[cfg(not(target_arch = "x86_64"))]
    let done = super::simd_done!(
        x86: false => 0usize,
        wasm: n >= 4 => unsafe { dispatch_apply_bools!(w.is_some(), b.is_some(), norm_apply_wasm_k, LN, xp, yp, wp, bp, n, m, r) },
    );
    for i in done..n {
        let mut v = if LN { (x[i] - m) * r } else { x[i] * r };
        if let Some(w) = w {
            v *= w[i];
        }
        if let Some(b) = b {
            v += b[i];
        }
        y[i] = v;
    }
}

/// Shared forward driver for `layer_norm` (`LN = true`) and `rms_norm` (`LN = false`).
pub(super) fn norm_forward<const LN: bool>(
    x: &[f32],
    w: Option<&[f32]>,
    b: Option<&[f32]>,
    outer: usize,
    d: usize,
    eps: f32,
    row_stats: impl Fn(&[f32], f32, f32) -> (f32, f32) + Sync,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let mut y = alloc_uninit(outer * d);
    let mut mean = if LN { alloc_uninit(outer) } else { Vec::new() };
    let mut rstd = alloc_uninit(outer);
    let (inv_d, y_ptr) = (1.0 / d as f32, SendPtr(y.as_mut_ptr()));

    if outer == 1 {
        let (m, r) = row_stats(x, inv_d, eps);
        if LN {
            mean[0] = m;
        }
        rstd[0] = r;
        let n_chunks = if d >= PAR_MIN { d.div_ceil(REDUCE_BLOCK) } else { 1 };
        run_par(n_chunks, d >= PAR_MIN, |c| {
            let (s, e) = chunk_range(c, n_chunks, d);
            // SAFETY: chunk ranges `s..e` are disjoint within `0..d`.
            let yd = unsafe { std::slice::from_raw_parts_mut(y_ptr.ptr().add(s), e - s) };
            norm_apply::<LN>(&x[s..e], yd, w.map(|v| &v[s..e]), b.map(|v| &v[s..e]), m, r);
        });
        return (y, mean, rstd);
    }

    let (m_ptr, r_ptr) = (SendPtr(mean.as_mut_ptr()), SendPtr(rstd.as_mut_ptr()));
    let chunk = if outer * d >= PAR_MIN { (CHUNK / d.max(1)).max(1) } else { outer };
    run_par(outer.div_ceil(chunk), outer * d >= PAR_MIN, |t| {
        for o in t * chunk..((t + 1) * chunk).min(outer) {
            let row = &x[o * d..(o + 1) * d];
            let (m, r) = row_stats(row, inv_d, eps);
            // SAFETY: tasks cover disjoint row ranges within `0..outer`.
            unsafe {
                norm_apply::<LN>(row, std::slice::from_raw_parts_mut(y_ptr.ptr().add(o * d), d), w, b, m, r);
                if LN {
                    *m_ptr.ptr().add(o) = m;
                }
                *r_ptr.ptr().add(o) = r;
            }
        }
    });
    (y, mean, rstd)
}

/// LayerNorm forward over `[outer, d]`, returning `(y [outer*d], mean [outer], rstd [outer])`.
pub(crate) fn layer_norm(
    x: &[f32],
    weight: Option<&[f32]>,
    bias: Option<&[f32]>,
    outer: usize,
    d: usize,
    eps: f32,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    assert_eq!(x.len(), outer.checked_mul(d).expect("layer_norm: outer * d overflow"));
    assert!(weight.is_none_or(|w| w.len() == d) && bias.is_none_or(|b| b.len() == d));
    if outer == 0 || d == 0 {
        return (Vec::new(), Vec::new(), Vec::new());
    }
    norm_forward::<true>(x, weight, bias, outer, d, eps, ln_row_stats)
}

// ---------- Shared backward reduction & write kernels ----------

/// Accumulate up to 16 elements into the 16-lane backward sum accumulators.
#[inline(always)]
fn acc_bwd_sum<const LN: bool, const W: bool>(
    a: &mut [[f32; 16]; 3],
    x: &[f32],
    g: &[f32],
    w: &[f32],
    mean: f32,
    rstd: f32,
) {
    for k in 0..x.len() {
        let xh = if LN { (x[k] - mean) * rstd } else { x[k] * rstd };
        let gw = if W { g[k] * w[k] } else { g[k] };
        if LN {
            (a[0][k], a[2][k]) = (a[0][k] + gw, a[2][k] + xh);
        }
        a[1][k] += gw * xh;
    }
}

/// Add the remaining `< 16` scalar elements into 16-lane accumulators and collapse in exact `0..16` order.
#[inline]
pub(super) fn finish_bwd_sums16<const LN: bool, const W: bool>(
    mut a: [[f32; 16]; 3],
    x: &[f32],
    g: &[f32],
    w: &[f32],
    mean: f32,
    rstd: f32,
) -> (f32, f32, f32) {
    acc_bwd_sum::<LN, W>(&mut a, x, g, w, mean, rstd);
    let sum = |lane: [f32; 16]| lane.into_iter().fold(0.0f32, |acc, v| acc + v);
    (if LN { sum(a[0]) } else { 0.0 }, sum(a[1]), if LN { sum(a[2]) } else { 0.0 })
}

#[inline(always)]
fn norm_bwd_sums_scalar_k<const LN: bool, const W: bool>(
    x: &[f32],
    g: &[f32],
    w: &[f32],
    mean: f32,
    rstd: f32,
) -> (f32, f32, f32) {
    let (mut a, mut i) = ([[0.0f32; 16]; 3], 0usize);
    while i + 16 <= x.len() {
        acc_bwd_sum::<LN, W>(
            &mut a,
            &x[i..i + 16],
            &g[i..i + 16],
            if W { &w[i..i + 16] } else { &[] },
            mean,
            rstd,
        );
        i += 16;
    }
    finish_bwd_sums16::<LN, W>(a, &x[i..], &g[i..], if W { &w[i..] } else { &[] }, mean, rstd)
}

#[inline]
fn norm_bwd_sums_block<const LN: bool>(
    x: &[f32],
    g: &[f32],
    w: Option<&[f32]>,
    m: f32,
    r: f32,
) -> (f32, f32, f32) {
    assert!(g.len() == x.len() && w.is_none_or(|s| s.len() == x.len()));
    macro_rules! call_w {
        ($f:ident) => {
            match w {
                Some(w) => $f::<LN, true>(x, g, w, m, r),
                None => $f::<LN, false>(x, g, &[], m, r),
            }
        };
    }
    #[cfg(target_arch = "x86_64")]
    if x.len() >= 16 && has_avx2_fma() {
        // SAFETY: lengths asserted above, AVX2+FMA detected.
        return unsafe { call_w!(norm_bwd_sums_avx2_k) };
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if x.len() >= 16 {
        // SAFETY: lengths asserted above.
        return unsafe { call_w!(norm_bwd_sums_wasm_k) };
    }
    call_w!(norm_bwd_sums_scalar_k)
}

fn norm_bwd_coeffs_row<const LN: bool>(
    x: &[f32],
    g: &[f32],
    w: Option<&[f32]>,
    m: f32,
    r: f32,
    inv_d: f32,
    par: bool,
) -> BwdCoeffs {
    let d = x.len();
    let (c1, c2, c3) = if d <= REDUCE_BLOCK {
        norm_bwd_sums_block::<LN>(x, g, w, m, r)
    } else {
        let n_chunks = d.div_ceil(REDUCE_BLOCK);
        let mut parts = vec![(0.0f32, 0.0f32, 0.0f32); n_chunks];
        let pp = SendPtr(parts.as_mut_ptr());
        run_par(n_chunks, par, |c| {
            let (s, e) = (c * REDUCE_BLOCK, ((c + 1) * REDUCE_BLOCK).min(d));
            // SAFETY: each `c` writes a distinct slot in `0..n_chunks`.
            unsafe {
                *pp.ptr().add(c) = norm_bwd_sums_block::<LN>(&x[s..e], &g[s..e], w.map(|v| &v[s..e]), m, r);
            }
        });
        tree_combine(parts, |a, b| (a.0 + b.0, a.1 + b.1, a.2 + b.2)).unwrap_or((0.0, 0.0, 0.0))
    };
    let c2_d = c2 * inv_d;
    BwdCoeffs { mean: m, rstd: r, c1: if LN { (c1 * inv_d) - (c3 * inv_d) * c2_d } else { 0.0 }, c2: c2_d }
}

#[inline]
fn norm_bwd_write_scalar<const LN: bool>(
    x: &[f32],
    g: &[f32],
    w: Option<&[f32]>,
    mut out: BwdOuts<'_>,
    c: BwdCoeffs,
) {
    for i in 0..x.len() {
        let xh = if LN { (x[i] - c.mean) * c.rstd } else { x[i] * c.rstd };
        let gv = g[i];
        let gw = w.map_or(gv, |w| gv * w[i]);
        out.dx[i] = if LN { c.rstd * (gw - (c.c1 + xh * c.c2)) } else { c.rstd * (gw - xh * c.c2) };
        if let Some(ref mut dw) = out.dw {
            dw[i] += gv * xh;
        }
        if LN && let Some(ref mut db) = out.db {
            db[i] += gv;
        }
    }
}

#[inline]
fn norm_bwd_write<const LN: bool>(
    x: &[f32],
    g: &[f32],
    w: Option<&[f32]>,
    #[allow(unused_mut)] mut out: BwdOuts<'_>,
    c: BwdCoeffs,
) {
    let n = x.len();
    assert!(
        g.len() == n
            && out.dx.len() == n
            && w.is_none_or(|s| s.len() == n)
            && out.dw.as_ref().is_none_or(|s| s.len() == n)
            && out.db.as_ref().is_none_or(|s| s.len() == n)
    );
    #[cfg(any(target_arch = "x86_64", all(target_arch = "wasm32", target_feature = "simd128")))]
    let (has_w, has_dw, has_db) = (w.is_some(), out.dw.is_some(), LN && out.db.is_some());
    // SAFETY: lengths asserted above, mutable slices are disjoint, feature detected on x86_64.
    let done = super::simd_done!(
        x86: n >= 8 && has_avx2_fma() => unsafe { dispatch_bwd_write_bools!(has_w, has_dw, has_db, norm_bwd_write_avx2_k, LN, BwdPtrs::new(x, g, w, &mut out), n, c) },
        wasm: n >= 4 => unsafe { dispatch_bwd_write_bools!(has_w, has_dw, has_db, norm_bwd_write_wasm_k, LN, BwdPtrs::new(x, g, w, &mut out), n, c) },
    );
    if done < n {
        norm_bwd_write_scalar::<LN>(
            &x[done..],
            &g[done..],
            w.map(|v| &v[done..]),
            BwdOuts {
                dx: &mut out.dx[done..],
                dw: out.dw.map(|v| &mut v[done..]),
                db: out.db.map(|v| &mut v[done..]),
            },
            c,
        );
    }
}

/// Shared backward driver for `layer_norm_backward` (`LN = true`) and `rms_norm_backward` (`LN = false`).
#[allow(clippy::too_many_arguments)]
pub(super) fn norm_backward<const LN: bool>(
    x: &[f32],
    grad: &[f32],
    w: Option<&[f32]>,
    mean: &[f32],
    rstd: &[f32],
    outer: usize,
    d: usize,
    need_w: bool,
    need_b: bool,
) -> (Vec<f32>, Option<Vec<f32>>, Option<Vec<f32>>) {
    let need_b = LN && need_b;
    if outer == 0 || d == 0 {
        return (Vec::new(), need_w.then(|| alloc_zeroed(d)), need_b.then(|| alloc_zeroed(d)));
    }
    let (total, inv_d) = (outer * d, 1.0 / d as f32);
    let mut dx = alloc_uninit(total);
    let dx_ptr = SendPtr(dx.as_mut_ptr());

    if outer == 1 {
        let par = d >= PAR_MIN;
        let c = norm_bwd_coeffs_row::<LN>(x, grad, w, if LN { mean[0] } else { 0.0 }, rstd[0], inv_d, par);
        let (mut dw, mut db) = (need_w.then(|| alloc_zeroed(d)), need_b.then(|| alloc_zeroed(d)));
        let (dw_ptr, db_ptr) =
            (dw.as_mut().map(|v| SendPtr(v.as_mut_ptr())), db.as_mut().map(|v| SendPtr(v.as_mut_ptr())));
        let n_chunks = if par { d.div_ceil(REDUCE_BLOCK) } else { 1 };
        run_par(n_chunks, par, |ci| {
            let (s, e) = chunk_range(ci, n_chunks, d);
            // SAFETY: chunks `s..e` are disjoint across `0..d`.
            let out = unsafe {
                BwdOuts {
                    dx: std::slice::from_raw_parts_mut(dx_ptr.ptr().add(s), e - s),
                    dw: dw_ptr.map(|p| std::slice::from_raw_parts_mut(p.ptr().add(s), e - s)),
                    db: db_ptr.map(|p| std::slice::from_raw_parts_mut(p.ptr().add(s), e - s)),
                }
            };
            norm_bwd_write::<LN>(&x[s..e], &grad[s..e], w.map(|v| &v[s..e]), out, c);
        });
        return (dx, dw, db);
    }

    let run_rows = |start: usize, end: usize, mut dw_b: Option<&mut [f32]>, mut db_b: Option<&mut [f32]>| {
        for o in start..end {
            let s = o * d;
            let (rx, rg, m, r) = (&x[s..s + d], &grad[s..s + d], if LN { mean[o] } else { 0.0 }, rstd[o]);
            let c = norm_bwd_coeffs_row::<LN>(rx, rg, w, m, r, inv_d, false);
            // SAFETY: caller ensures `start..end` owns disjoint rows of `dx`.
            let dxs = unsafe { std::slice::from_raw_parts_mut(dx_ptr.ptr().add(s), d) };
            norm_bwd_write::<LN>(
                rx,
                rg,
                w,
                BwdOuts { dx: dxs, dw: dw_b.as_deref_mut(), db: db_b.as_deref_mut() },
                c,
            );
        }
    };
    let rows_per = outer.div_ceil((total / CHUNK).clamp(1, 64)).max(1);
    let n_blocks = outer.div_ceil(rows_per);
    if n_blocks == 1 {
        let (mut dw, mut db) = (need_w.then(|| alloc_zeroed(d)), need_b.then(|| alloc_zeroed(d)));
        run_rows(0, outer, dw.as_deref_mut(), db.as_deref_mut());
        return (dx, dw, db);
    }
    let make_parts =
        |need: bool| if need { (0..n_blocks).map(|_| alloc_zeroed(d)).collect() } else { Vec::new() };
    let (mut dw_parts, mut db_parts) = (make_parts(need_w), make_parts(need_b));
    let ptrs = |parts: &mut [Vec<f32>]| parts.iter_mut().map(|v| SendPtr(v.as_mut_ptr())).collect::<Vec<_>>();
    let (dw_ptrs, db_ptrs) = (ptrs(&mut dw_parts), ptrs(&mut db_parts));
    run_par(n_blocks, total >= PAR_MIN, |b| {
        // SAFETY: block `b` owns distinct `dw_parts[b]`, `db_parts[b]`, and rows `b*rows_per..` of `dx`.
        let slice = |p: &[SendPtr<f32>], need: bool| {
            need.then(|| unsafe { std::slice::from_raw_parts_mut(p[b].ptr(), d) })
        };
        run_rows(
            b * rows_per,
            ((b + 1) * rows_per).min(outer),
            slice(&dw_ptrs, need_w),
            slice(&db_ptrs, need_b),
        );
    });
    (dx, need_w.then(|| tree_sum_vecs(dw_parts)), need_b.then(|| tree_sum_vecs(db_parts)))
}

/// LayerNorm backward over `[outer, d]`, returning `(dx, dweight, dbias)`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn layer_norm_backward(
    x: &[f32],
    grad: &[f32],
    weight: Option<&[f32]>,
    mean: &[f32],
    rstd: &[f32],
    outer: usize,
    d: usize,
    need_weight: bool,
    need_bias: bool,
) -> (Vec<f32>, Option<Vec<f32>>, Option<Vec<f32>>) {
    let total = outer.checked_mul(d).expect("layer_norm_backward: outer * d overflow");
    assert!(
        x.len() == total
            && grad.len() == total
            && mean.len() == outer
            && rstd.len() == outer
            && weight.is_none_or(|w| w.len() == d)
    );
    norm_backward::<true>(x, grad, weight, mean, rstd, outer, d, need_weight, need_bias)
}
