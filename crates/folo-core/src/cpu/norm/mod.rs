//! Fused AVX2+FMA `layer_norm` and `rms_norm` forward and backward CPU kernels.
//!
//! Every reduction uses fixed [`REDUCE_BLOCK`] chunking and [`tree_combine`] within rows, and a fixed
//! `(outer, d)`-only block partition with pairwise [`col_sum_slice`] tree reduction for parameter gradients
//! (`dweight`, `dbias`), guaranteeing bitwise reproducibility across rayon thread counts.

mod rms;
#[cfg(test)]
mod tests;
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod wasm_simd;

pub(crate) use rms::{rms_norm, rms_norm_backward};

use super::elementwise::SendPtr;
#[cfg(target_arch = "x86_64")]
use super::reduce::has_avx2_fma;
use super::reduce::{REDUCE_BLOCK, col_sum_slice, sum_row, sum_sq_diff_row, tree_combine};
use super::{CHUNK, PAR_MIN, alloc_uninit, alloc_zeroed, par_for};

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
fn run_tasks(n: usize, par: bool, f: &(impl Fn(usize) + Sync)) {
    if par && n > 1 {
        par_for(n, f);
    } else {
        (0..n).for_each(f);
    }
}

#[inline]
fn chunk_range(c: usize, n_chunks: usize, d: usize) -> (usize, usize) {
    if n_chunks == 1 { (0, d) } else { (c * REDUCE_BLOCK, ((c + 1) * REDUCE_BLOCK).min(d)) }
}

fn tree_sum_vecs(mut parts: Vec<Vec<f32>>) -> Vec<f32> {
    while parts.len() > 1 {
        let mut next = Vec::with_capacity(parts.len().div_ceil(2));
        let mut it = parts.into_iter();
        while let Some(mut a) = it.next() {
            if let Some(b) = it.next() {
                col_sum_slice(&mut a, &b);
            }
            next.push(a);
        }
        parts = next;
    }
    parts.pop().unwrap_or_default()
}

/// Pairwise binary-tree sum of `f64` partials in a fixed order (deterministic cold-path fallback).
#[inline]
pub(super) fn chunked_sum_f64(row: &[f32], f: impl Fn(&[f32]) -> f64) -> f64 {
    if row.len() <= REDUCE_BLOCK {
        return f(row);
    }
    let mut v: Vec<f64> = row.chunks(REDUCE_BLOCK).map(f).collect();
    while v.len() > 1 {
        let half = v.len().div_ceil(2);
        for i in 0..half {
            v[i] = if 2 * i + 1 < v.len() { v[2 * i] + v[2 * i + 1] } else { v[2 * i] };
        }
        v.truncate(half);
    }
    v.pop().unwrap_or(0.0)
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

#[inline]
fn ln_row_stats(row: &[f32], inv_d: f32, eps: f32) -> (f32, f32) {
    let m = sum_row(row) * inv_d;
    let v = sum_sq_diff_row(row, m) * inv_d;
    if !m.is_finite() || !v.is_finite() || (v < 1e-30 && eps < 1e-30) {
        return ln_stats_f64(row, eps);
    }
    (m, 1.0 / (v + eps).sqrt())
}

// ---------- Shared forward apply kernels ----------

#[cfg(target_arch = "x86_64")]
macro_rules! avx2_step16_8 {
    ($n:expr, |$off:ident| $body:block) => {{
        let mut i = 0usize;
        while i + 16 <= $n {
            {
                let $off = i;
                $body
            }
            {
                let $off = i + 8;
                $body
            }
            i += 16;
        }
        if i + 8 <= $n {
            let $off = i;
            $body
            i += 8;
        }
        i
    }};
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn norm_apply_avx2_k<const LN: bool, const W: bool, const B: bool>(
    x: *const f32,
    y: *mut f32,
    w: *const f32,
    b: *const f32,
    n: usize,
    m: f32,
    r: f32,
) -> usize {
    use std::arch::x86_64::*;
    let (vm, vr) = (_mm256_set1_ps(m), _mm256_set1_ps(r));
    // SAFETY: loops check `off + 8 <= n`, pointer validity guaranteed by caller, AVX2+FMA enabled.
    unsafe {
        avx2_step16_8!(n, |off| {
            let xv = _mm256_loadu_ps(x.add(off));
            let nh = if LN { _mm256_mul_ps(_mm256_sub_ps(xv, vm), vr) } else { _mm256_mul_ps(xv, vr) };
            let out = match (W, B) {
                (true, true) => _mm256_fmadd_ps(nh, _mm256_loadu_ps(w.add(off)), _mm256_loadu_ps(b.add(off))),
                (true, false) => _mm256_mul_ps(nh, _mm256_loadu_ps(w.add(off))),
                (false, true) => _mm256_add_ps(nh, _mm256_loadu_ps(b.add(off))),
                (false, false) => nh,
            };
            _mm256_storeu_ps(y.add(off), out);
        })
    }
}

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
    let done = super::simd_done!(
        x86: n >= 8 && has_avx2_fma() => {
            let (xp, yp) = (x.as_ptr(), y.as_mut_ptr());
            let (wp, bp) =
                (w.map_or(std::ptr::null(), <[f32]>::as_ptr), b.map_or(std::ptr::null(), <[f32]>::as_ptr));
            // SAFETY: lengths asserted above, AVX2+FMA detected.
            unsafe {
                match (w.is_some(), b.is_some()) {
                    (true, true) => norm_apply_avx2_k::<LN, true, true>(xp, yp, wp, bp, n, m, r),
                    (true, false) => norm_apply_avx2_k::<LN, true, false>(xp, yp, wp, bp, n, m, r),
                    (false, true) => norm_apply_avx2_k::<LN, false, true>(xp, yp, wp, bp, n, m, r),
                    (false, false) => norm_apply_avx2_k::<LN, false, false>(xp, yp, wp, bp, n, m, r),
                }
            }
        },
        wasm: n >= 4 => wasm_simd::norm_apply_wasm::<LN>(x, y, w, b, m, r),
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
        run_tasks(n_chunks, d >= PAR_MIN, &|c| {
            let (s, e) = chunk_range(c, n_chunks, d);
            // SAFETY: chunk ranges `s..e` are disjoint within `0..d`.
            let yd = unsafe { std::slice::from_raw_parts_mut(y_ptr.ptr().add(s), e - s) };
            norm_apply::<LN>(&x[s..e], yd, w.map(|v| &v[s..e]), b.map(|v| &v[s..e]), m, r);
        });
        return (y, mean, rstd);
    }

    let (m_ptr, r_ptr) = (SendPtr(mean.as_mut_ptr()), SendPtr(rstd.as_mut_ptr()));
    let chunk = if outer * d >= PAR_MIN { (CHUNK / d.max(1)).max(1) } else { outer };
    run_tasks(outer.div_ceil(chunk), outer * d >= PAR_MIN, &|t| {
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
    for k in 0..x.len() {
        let xh = if LN { (x[k] - mean) * rstd } else { x[k] * rstd };
        let gw = if W { g[k] * w[k] } else { g[k] };
        if LN {
            a[0][k] += gw;
            a[2][k] += xh;
        }
        a[1][k] += gw * xh;
    }
    let (mut c1, mut c2, mut c3) = (0.0f32, 0.0f32, 0.0f32);
    for k in 0..16 {
        if LN {
            c1 += a[0][k];
            c3 += a[2][k];
        }
        c2 += a[1][k];
    }
    (c1, c2, c3)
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
        for k in 0..16 {
            let xh = if LN { (x[i + k] - mean) * rstd } else { x[i + k] * rstd };
            let gw = if W { g[i + k] * w[i + k] } else { g[i + k] };
            if LN {
                a[0][k] += gw;
                a[2][k] += xh;
            }
            a[1][k] += gw * xh;
        }
        i += 16;
    }
    finish_bwd_sums16::<LN, W>(a, &x[i..], &g[i..], if W { &w[i..] } else { &[] }, mean, rstd)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn norm_bwd_sums_avx2_k<const LN: bool, const W: bool>(
    x: &[f32],
    g: &[f32],
    w: &[f32],
    mean: f32,
    rstd: f32,
) -> (f32, f32, f32) {
    use std::arch::x86_64::*;
    let (mut a, mut i) = ([[0.0f32; 16]; 3], 0usize);
    // SAFETY: caller asserted lengths >= x.len(), loops check `i + 16 <= n`, `a` holds `[f32; 16]` rows.
    unsafe {
        let (vm, vr, z) = (_mm256_set1_ps(mean), _mm256_set1_ps(rstd), _mm256_setzero_ps());
        let (mut s1, mut s2, mut s3) = ([z; 2], [z; 2], [z; 2]);
        while i + 16 <= x.len() {
            for k in 0..2 {
                let off = i + k * 8;
                let xv = _mm256_loadu_ps(x.as_ptr().add(off));
                let xh = if LN { _mm256_mul_ps(_mm256_sub_ps(xv, vm), vr) } else { _mm256_mul_ps(xv, vr) };
                let gv = _mm256_loadu_ps(g.as_ptr().add(off));
                let gw = if W { _mm256_mul_ps(gv, _mm256_loadu_ps(w.as_ptr().add(off))) } else { gv };
                if LN {
                    s1[k] = _mm256_add_ps(s1[k], gw);
                    s3[k] = _mm256_add_ps(s3[k], xh);
                }
                s2[k] = _mm256_fmadd_ps(gw, xh, s2[k]);
            }
            i += 16;
        }
        for k in 0..2 {
            if LN {
                _mm256_storeu_ps(a[0].as_mut_ptr().add(k * 8), s1[k]);
                _mm256_storeu_ps(a[2].as_mut_ptr().add(k * 8), s3[k]);
            }
            _mm256_storeu_ps(a[1].as_mut_ptr().add(k * 8), s2[k]);
        }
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
    #[cfg(target_arch = "x86_64")]
    if x.len() >= 16 && has_avx2_fma() {
        // SAFETY: lengths asserted above, AVX2+FMA detected.
        return unsafe {
            match w {
                Some(w) => norm_bwd_sums_avx2_k::<LN, true>(x, g, w, m, r),
                None => norm_bwd_sums_avx2_k::<LN, false>(x, g, &[], m, r),
            }
        };
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if x.len() >= 16 {
        return wasm_simd::norm_bwd_sums_wasm::<LN>(x, g, w, m, r);
    }
    match w {
        Some(w) => norm_bwd_sums_scalar_k::<LN, true>(x, g, w, m, r),
        None => norm_bwd_sums_scalar_k::<LN, false>(x, g, &[], m, r),
    }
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
        let mut p1 = if LN { vec![0.0f32; n_chunks] } else { Vec::new() };
        let mut p2 = vec![0.0f32; n_chunks];
        let mut p3 = if LN { vec![0.0f32; n_chunks] } else { Vec::new() };
        let (p1p, p2p, p3p) = (SendPtr(p1.as_mut_ptr()), SendPtr(p2.as_mut_ptr()), SendPtr(p3.as_mut_ptr()));
        run_tasks(n_chunks, par, &|c| {
            let (s, e) = (c * REDUCE_BLOCK, ((c + 1) * REDUCE_BLOCK).min(d));
            let (v1, v2, v3) = norm_bwd_sums_block::<LN>(&x[s..e], &g[s..e], w.map(|v| &v[s..e]), m, r);
            // SAFETY: each `c` writes a distinct slot in `0..n_chunks`.
            unsafe {
                if LN {
                    *p1p.ptr().add(c) = v1;
                    *p3p.ptr().add(c) = v3;
                }
                *p2p.ptr().add(c) = v2;
            }
        });
        let sum = |v| tree_combine(v, |a, b| a + b).unwrap_or(0.0);
        (if LN { sum(p1) } else { 0.0 }, sum(p2), if LN { sum(p3) } else { 0.0 })
    };
    let c2_d = c2 * inv_d;
    BwdCoeffs { mean: m, rstd: r, c1: if LN { (c1 * inv_d) - (c3 * inv_d) * c2_d } else { 0.0 }, c2: c2_d }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn norm_bwd_write_avx2_k<const LN: bool, const W: bool, const DW: bool, const DB: bool>(
    p: BwdPtrs,
    n: usize,
    c: BwdCoeffs,
) -> usize {
    use std::arch::x86_64::*;
    let (vm, vr, vc1, vc2) =
        (_mm256_set1_ps(c.mean), _mm256_set1_ps(c.rstd), _mm256_set1_ps(c.c1), _mm256_set1_ps(c.c2));
    // SAFETY: loops check `off + 8 <= n`, pointer validity guaranteed by caller, AVX2+FMA enabled.
    unsafe {
        avx2_step16_8!(n, |off| {
            let xv = _mm256_loadu_ps(p.x.add(off));
            let xh = if LN { _mm256_mul_ps(_mm256_sub_ps(xv, vm), vr) } else { _mm256_mul_ps(xv, vr) };
            let gv = _mm256_loadu_ps(p.g.add(off));
            let gw = if W { _mm256_mul_ps(gv, _mm256_loadu_ps(p.w.add(off))) } else { gv };
            let diff = if LN {
                _mm256_sub_ps(gw, _mm256_fmadd_ps(xh, vc2, vc1))
            } else {
                _mm256_fnmadd_ps(xh, vc2, gw)
            };
            _mm256_storeu_ps(p.dx.add(off), _mm256_mul_ps(vr, diff));
            if DW {
                let dp = p.dw.add(off);
                _mm256_storeu_ps(dp, _mm256_fmadd_ps(gv, xh, _mm256_loadu_ps(dp)));
            }
            if LN && DB {
                let bp = p.db.add(off);
                _mm256_storeu_ps(bp, _mm256_add_ps(_mm256_loadu_ps(bp), gv));
            }
        })
    }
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
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
pub(super) use dispatch_bwd_write_bools;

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
    let done = super::simd_done!(
        x86: n >= 8 && has_avx2_fma() => {
            let (has_w, has_dw, has_db) = (w.is_some(), out.dw.is_some(), LN && out.db.is_some());
            let ptrs = BwdPtrs::new(x, g, w, &mut out);
            // SAFETY: lengths asserted above, mutable slices are disjoint by Rust aliasing rules, AVX2+FMA detected.
            unsafe { dispatch_bwd_write_bools!(has_w, has_dw, has_db, norm_bwd_write_avx2_k, LN, ptrs, n, c) }
        },
        wasm: n >= 4 => wasm_simd::norm_bwd_write_wasm::<LN>(x, g, w, &mut out, c),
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
        run_tasks(n_chunks, par, &|ci| {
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
    let mut dw_parts: Vec<Vec<f32>> =
        if need_w { (0..n_blocks).map(|_| alloc_zeroed(d)).collect() } else { Vec::new() };
    let mut db_parts: Vec<Vec<f32>> =
        if need_b { (0..n_blocks).map(|_| alloc_zeroed(d)).collect() } else { Vec::new() };
    let dw_ptrs: Vec<_> = dw_parts.iter_mut().map(|v| SendPtr(v.as_mut_ptr())).collect();
    let db_ptrs: Vec<_> = db_parts.iter_mut().map(|v| SendPtr(v.as_mut_ptr())).collect();
    run_tasks(n_blocks, total >= PAR_MIN, &|b| {
        // SAFETY: block `b` owns distinct `dw_parts[b]`, `db_parts[b]`, and rows `b*rows_per..` of `dx`.
        let dw_b = need_w.then(|| unsafe { std::slice::from_raw_parts_mut(dw_ptrs[b].ptr(), d) });
        let db_b = need_b.then(|| unsafe { std::slice::from_raw_parts_mut(db_ptrs[b].ptr(), d) });
        run_rows(b * rows_per, ((b + 1) * rows_per).min(outer), dw_b, db_b);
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
