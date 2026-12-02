//! Vectorized CPU `f32` kernels (AVX2 + scalar fallback) for optimizers, Muon orthogonalisation,
//! gradient accumulation / clipping, and AMP unscaling.
//!
//! Every AVX2 kernel intentionally omits `fma` so every lane executes separate IEEE-754 multiply and
//! add/subtract instructions, matching the scalar reference bit-for-bit on all non-NaN IEEE-754 inputs
//! (same contract as `crate::ema`).

mod norm;
mod vec_ops;

#[cfg(test)]
mod tests;

pub(crate) use norm::{
    ScaledSumSq, check_finite_slice, check_sum_sq_f64_slice, scale_slice_f64, sum_sq_f64_slice,
    unscale_check_slice, unscale_check_sum_sq_slice,
};
pub(crate) use vec_ops::{
    BIG_THRESH, DOWN_SCALE, axpby_slice, muon_dw_polar_fused_slice, muon_dw_polar_step_slice,
    muon_momentum_nesterov_slice, ortho_normalize_batch, sum_sq_f32_slice,
};

/// Packed `f32` coefficients for a single AdamW parameter update (shared by SIMD and cautious CPU paths).
#[derive(Clone, Copy)]
pub(crate) struct AdamWParams {
    pub decay: Option<f32>,
    pub b1: f32,
    pub one_minus_b1: f32,
    pub b2: f32,
    pub one_minus_b2: f32,
    pub step_size: f32,
    pub bc2_sqrt: f32,
    pub eps: f32,
}

/// Packed `f32` coefficients for a single SGD parameter update (coupled or decoupled/cautious).
#[derive(Clone, Copy)]
pub(crate) struct SgdParams {
    pub lr: f32,
    pub mu: f32,
    pub wd: f32,
    pub nesterov: bool,
    pub cautious_wd: bool,
}

macro_rules! avx2_dispatch {
    ($call:expr) => {
        #[cfg(target_arch = "x86_64")]
        if std::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 checked above; caller verified all slice lengths.
            return unsafe { $call };
        }
    };
}
pub(super) use avx2_dispatch;

#[cfg(target_arch = "x86_64")]
macro_rules! avx2_unroll32 {
    ($i:ident, $n:expr, $step8:ident) => {
        while $i + 32 <= $n {
            // SAFETY: `$i + 32 <= $n` and caller verified all slices have length `$n`.
            unsafe {
                $step8!($i);
                $step8!($i + 8);
                $step8!($i + 16);
                $step8!($i + 24);
            }
            $i += 32;
        }
        while $i + 8 <= $n {
            // SAFETY: `$i + 8 <= $n` and caller verified all slices have length `$n`.
            unsafe { $step8!($i) };
            $i += 8;
        }
    };
}
#[cfg(target_arch = "x86_64")]
pub(super) use avx2_unroll32;

/// Coupled SGD update on contiguous CPU slices: `d = g + wd*p`, `b = mu*b + d`, `u = d + mu*b | b`, `p -= lr*u`.
pub(crate) fn sgd_coupled_slice(p: &mut [f32], g: &[f32], buf: Option<&mut [f32]>, c: SgdParams) {
    assert_eq!(p.len(), g.len());
    let has_wd = c.wd != 0.0;
    match buf {
        Some(b) if c.mu != 0.0 => {
            assert_eq!(p.len(), b.len());
            avx2_dispatch!(match (has_wd, c.nesterov) {
                (false, false) => sgd_coupled_avx2::<true, false, false>(p, g, b.as_mut_ptr(), c),
                (false, true) => sgd_coupled_avx2::<true, false, true>(p, g, b.as_mut_ptr(), c),
                (true, false) => sgd_coupled_avx2::<true, true, false>(p, g, b.as_mut_ptr(), c),
                (true, true) => sgd_coupled_avx2::<true, true, true>(p, g, b.as_mut_ptr(), c),
            });
            sgd_coupled_mom_scalar(p, g, b, c, has_wd);
        }
        _ => {
            avx2_dispatch!(if has_wd {
                sgd_coupled_avx2::<false, true, false>(p, g, std::ptr::null_mut(), c)
            } else {
                sgd_coupled_avx2::<false, false, false>(p, g, std::ptr::null_mut(), c)
            });
            sgd_coupled_nomom_scalar(p, g, c, has_wd);
        }
    }
}

#[inline]
pub(super) fn sgd_coupled_mom_scalar(p: &mut [f32], g: &[f32], b: &mut [f32], c: SgdParams, has_wd: bool) {
    let neg_lr = -c.lr;
    for ((p, &g), b) in p.iter_mut().zip(g).zip(b) {
        let d = if has_wd { g + c.wd * *p } else { g };
        *b = c.mu * *b + d;
        let u = if c.nesterov { d + c.mu * *b } else { *b };
        *p += neg_lr * u;
    }
}

#[inline]
pub(super) fn sgd_coupled_nomom_scalar(p: &mut [f32], g: &[f32], c: SgdParams, has_wd: bool) {
    let neg_lr = -c.lr;
    for (p, &g) in p.iter_mut().zip(g) {
        let d = if has_wd { g + c.wd * *p } else { g };
        *p += neg_lr * d;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn sgd_coupled_avx2<const HAS_MOM: bool, const HAS_WD: bool, const NESTEROV: bool>(
    p: &mut [f32],
    g: &[f32],
    b_ptr: *mut f32,
    c: SgdParams,
) {
    use std::arch::x86_64::*;

    let (n, p_ptr, g_ptr) = (p.len(), p.as_mut_ptr(), g.as_ptr());
    let (v_neg_lr, v_mu, v_wd) = (_mm256_set1_ps(-c.lr), _mm256_set1_ps(c.mu), _mm256_set1_ps(c.wd));
    let mut i = 0;

    macro_rules! step8 {
        ($off:expr) => {{
            let vp = _mm256_loadu_ps(p_ptr.add($off));
            let vg = _mm256_loadu_ps(g_ptr.add($off));
            let vd = if HAS_WD { _mm256_add_ps(vg, _mm256_mul_ps(v_wd, vp)) } else { vg };
            let vu = if HAS_MOM {
                let vb = _mm256_loadu_ps(b_ptr.add($off));
                let nb = _mm256_add_ps(_mm256_mul_ps(v_mu, vb), vd);
                _mm256_storeu_ps(b_ptr.add($off), nb);
                if NESTEROV { _mm256_add_ps(vd, _mm256_mul_ps(v_mu, nb)) } else { nb }
            } else {
                vd
            };
            _mm256_storeu_ps(p_ptr.add($off), _mm256_add_ps(vp, _mm256_mul_ps(v_neg_lr, vu)));
        }};
    }

    avx2_unroll32!(i, n, step8);
    if HAS_MOM {
        // SAFETY: when `HAS_MOM` is true, caller passed a valid mutable buffer of length `n`.
        let b_tail = unsafe { std::slice::from_raw_parts_mut(b_ptr.add(i), n - i) };
        sgd_coupled_mom_scalar(&mut p[i..], &g[i..], b_tail, c, HAS_WD);
    } else {
        sgd_coupled_nomom_scalar(&mut p[i..], &g[i..], c, HAS_WD);
    }
}

/// Decoupled / cautious SGD update on contiguous CPU slices: `p = p - lr*u - decay`.
pub(crate) fn sgd_decoupled_slice(p: &mut [f32], g: &[f32], buf: Option<&mut [f32]>, c: SgdParams) {
    assert_eq!(p.len(), g.len());
    let has_wd = c.wd != 0.0;
    match buf {
        Some(b) if c.mu != 0.0 => {
            assert_eq!(p.len(), b.len());
            avx2_dispatch!({
                let bp = b.as_mut_ptr();
                match (has_wd, c.cautious_wd, c.nesterov) {
                    (false, _, false) => sgd_decoupled_avx2::<true, false, false, false>(p, g, bp, c),
                    (false, _, true) => sgd_decoupled_avx2::<true, false, false, true>(p, g, bp, c),
                    (true, false, false) => sgd_decoupled_avx2::<true, true, false, false>(p, g, bp, c),
                    (true, false, true) => sgd_decoupled_avx2::<true, true, false, true>(p, g, bp, c),
                    (true, true, false) => sgd_decoupled_avx2::<true, true, true, false>(p, g, bp, c),
                    (true, true, true) => sgd_decoupled_avx2::<true, true, true, true>(p, g, bp, c),
                }
            });
            sgd_decoupled_mom_scalar(p, g, b, c, has_wd);
        }
        _ => {
            avx2_dispatch!({
                let bp = std::ptr::null_mut();
                match (has_wd, c.cautious_wd) {
                    (false, _) => sgd_decoupled_avx2::<false, false, false, false>(p, g, bp, c),
                    (true, false) => sgd_decoupled_avx2::<false, true, false, false>(p, g, bp, c),
                    (true, true) => sgd_decoupled_avx2::<false, true, true, false>(p, g, bp, c),
                }
            });
            sgd_decoupled_nomom_scalar(p, g, c, has_wd);
        }
    }
}

#[inline]
pub(super) fn sgd_decoupled_mom_scalar(p: &mut [f32], g: &[f32], b: &mut [f32], c: SgdParams, has_wd: bool) {
    for ((p, &g), b) in p.iter_mut().zip(g).zip(b) {
        *b = c.mu * *b + g;
        let u = if c.nesterov { g + c.mu * *b } else { *b };
        let decay = if has_wd && (!c.cautious_wd || u * *p > 0.0) { c.wd * *p } else { 0.0 };
        *p = *p - c.lr * u - decay;
    }
}

#[inline]
pub(super) fn sgd_decoupled_nomom_scalar(p: &mut [f32], g: &[f32], c: SgdParams, has_wd: bool) {
    for (p, &g) in p.iter_mut().zip(g) {
        let decay = if has_wd && (!c.cautious_wd || g * *p > 0.0) { c.wd * *p } else { 0.0 };
        *p = *p - c.lr * g - decay;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn sgd_decoupled_avx2<
    const HAS_MOM: bool,
    const HAS_WD: bool,
    const CAUTIOUS: bool,
    const NESTEROV: bool,
>(
    p: &mut [f32],
    g: &[f32],
    b_ptr: *mut f32,
    c: SgdParams,
) {
    use std::arch::x86_64::*;

    let (n, p_ptr, g_ptr) = (p.len(), p.as_mut_ptr(), g.as_ptr());
    let (v_lr, v_mu, v_wd, v_zero) =
        (_mm256_set1_ps(c.lr), _mm256_set1_ps(c.mu), _mm256_set1_ps(c.wd), _mm256_setzero_ps());
    let mut i = 0;

    macro_rules! step8 {
        ($off:expr) => {{
            let vp = _mm256_loadu_ps(p_ptr.add($off));
            let vg = _mm256_loadu_ps(g_ptr.add($off));
            let vu = if HAS_MOM {
                let vb = _mm256_loadu_ps(b_ptr.add($off));
                let nb = _mm256_add_ps(_mm256_mul_ps(v_mu, vb), vg);
                _mm256_storeu_ps(b_ptr.add($off), nb);
                if NESTEROV { _mm256_add_ps(vg, _mm256_mul_ps(v_mu, nb)) } else { nb }
            } else {
                vg
            };
            let sub = _mm256_sub_ps(vp, _mm256_mul_ps(v_lr, vu));
            let np = if HAS_WD {
                let raw = _mm256_mul_ps(v_wd, vp);
                let decay = if CAUTIOUS {
                    _mm256_and_ps(_mm256_cmp_ps::<_CMP_GT_OQ>(_mm256_mul_ps(vu, vp), v_zero), raw)
                } else {
                    raw
                };
                _mm256_sub_ps(sub, decay)
            } else {
                sub
            };
            _mm256_storeu_ps(p_ptr.add($off), np);
        }};
    }

    avx2_unroll32!(i, n, step8);
    if HAS_MOM {
        // SAFETY: when `HAS_MOM` is true, caller passed a valid mutable buffer of length `n`.
        let b_tail = unsafe { std::slice::from_raw_parts_mut(b_ptr.add(i), n - i) };
        sgd_decoupled_mom_scalar(&mut p[i..], &g[i..], b_tail, c, HAS_WD);
    } else {
        sgd_decoupled_nomom_scalar(&mut p[i..], &g[i..], c, HAS_WD);
    }
}

/// AdamW update on contiguous CPU slices (PyTorch evaluation order).
pub(crate) fn adamw_slice(p: &mut [f32], g: &[f32], m: &mut [f32], v: &mut [f32], c: AdamWParams) {
    assert_eq!(p.len(), g.len());
    assert_eq!(p.len(), m.len());
    assert_eq!(p.len(), v.len());
    avx2_dispatch!(if c.decay.is_some() {
        adamw_avx2::<true>(p, g, m, v, c)
    } else {
        adamw_avx2::<false>(p, g, m, v, c)
    });
    adamw_scalar(p, g, m, v, c);
}

#[inline]
pub(super) fn adamw_scalar(p: &mut [f32], g: &[f32], m: &mut [f32], v: &mut [f32], c: AdamWParams) {
    for (((p, &g), m), v) in p.iter_mut().zip(g).zip(m.iter_mut()).zip(v.iter_mut()) {
        if let Some(d) = c.decay {
            *p *= d;
        }
        *m = c.b1 * *m + c.one_minus_b1 * g;
        *v = c.b2 * *v + c.one_minus_b2 * (g * g);
        let denom = v.sqrt() / c.bc2_sqrt + c.eps;
        *p += -c.step_size * (*m / denom);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn adamw_avx2<const HAS_DECAY: bool>(
    p: &mut [f32],
    g: &[f32],
    m: &mut [f32],
    v: &mut [f32],
    c: AdamWParams,
) {
    use std::arch::x86_64::*;

    let n = p.len();
    let (v_decay, v_b1, v_1mb1) =
        (_mm256_set1_ps(c.decay.unwrap_or(1.0)), _mm256_set1_ps(c.b1), _mm256_set1_ps(c.one_minus_b1));
    let (v_b2, v_1mb2, v_neg_step) =
        (_mm256_set1_ps(c.b2), _mm256_set1_ps(c.one_minus_b2), _mm256_set1_ps(-c.step_size));
    let (v_bc2_sqrt, v_eps) = (_mm256_set1_ps(c.bc2_sqrt), _mm256_set1_ps(c.eps));
    let (p_ptr, g_ptr, m_ptr, v_ptr) = (p.as_mut_ptr(), g.as_ptr(), m.as_mut_ptr(), v.as_mut_ptr());
    let mut i = 0;

    macro_rules! step8 {
        ($off:expr) => {{
            let mut vp = _mm256_loadu_ps(p_ptr.add($off));
            let vg = _mm256_loadu_ps(g_ptr.add($off));
            let vm = _mm256_loadu_ps(m_ptr.add($off));
            let vv = _mm256_loadu_ps(v_ptr.add($off));
            if HAS_DECAY {
                vp = _mm256_mul_ps(vp, v_decay);
            }
            let nm = _mm256_add_ps(_mm256_mul_ps(v_b1, vm), _mm256_mul_ps(v_1mb1, vg));
            let nv = _mm256_add_ps(_mm256_mul_ps(v_b2, vv), _mm256_mul_ps(v_1mb2, _mm256_mul_ps(vg, vg)));
            let denom = _mm256_add_ps(_mm256_div_ps(_mm256_sqrt_ps(nv), v_bc2_sqrt), v_eps);
            let np = _mm256_add_ps(vp, _mm256_mul_ps(v_neg_step, _mm256_div_ps(nm, denom)));
            _mm256_storeu_ps(m_ptr.add($off), nm);
            _mm256_storeu_ps(v_ptr.add($off), nv);
            _mm256_storeu_ps(p_ptr.add($off), np);
        }};
    }

    avx2_unroll32!(i, n, step8);
    adamw_scalar(&mut p[i..], &g[i..], &mut m[i..], &mut v[i..], c);
}
