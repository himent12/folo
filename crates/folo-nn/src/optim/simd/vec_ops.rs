//! Vectorized linear-combination and Muon/ortho CPU kernels.

use super::avx2_dispatch;
#[cfg(target_arch = "x86_64")]
use super::avx2_unroll32;

/// Power-of-two magnitude threshold (`2^48`) above which Frobenius/Polar norms downscale before squaring.
pub(crate) const BIG_THRESH: f32 = f32::from_bits(0x5780_0000);
/// Power-of-two downscale factor (`2^-80`) paired with [`BIG_THRESH`].
pub(crate) const DOWN_SCALE: f32 = f32::from_bits(0x1780_0000);

/// In-place `dst[i] = a * dst[i] + b * src[i]` (with exact specialisations for `a == 1.0` and `b == 1.0`).
pub(crate) fn axpby_slice(dst: &mut [f32], src: &[f32], a: f32, b: f32) {
    assert_eq!(dst.len(), src.len());
    avx2_dispatch!(match (a == 1.0, b == 1.0) {
        (true, true) => axpby_avx2::<true, true>(dst, src, a, b),
        (true, false) => axpby_avx2::<true, false>(dst, src, a, b),
        (false, true) => axpby_avx2::<false, true>(dst, src, a, b),
        (false, false) => axpby_avx2::<false, false>(dst, src, a, b),
    });
    axpby_scalar(dst, src, a, b);
}

#[inline]
pub(super) fn axpby_scalar(dst: &mut [f32], src: &[f32], a: f32, b: f32) {
    match (a == 1.0, b == 1.0) {
        (true, true) => dst.iter_mut().zip(src).for_each(|(d, &s)| *d += s),
        (true, false) => dst.iter_mut().zip(src).for_each(|(d, &s)| *d += s * b),
        (false, true) => dst.iter_mut().zip(src).for_each(|(d, &s)| *d = *d * a + s),
        (false, false) => dst.iter_mut().zip(src).for_each(|(d, &s)| *d = *d * a + s * b),
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn axpby_avx2<const A_ONE: bool, const B_ONE: bool>(dst: &mut [f32], src: &[f32], a: f32, b: f32) {
    use std::arch::x86_64::*;

    let (n, dst_ptr, src_ptr) = (dst.len(), dst.as_mut_ptr(), src.as_ptr());
    let (va, vb) = (_mm256_set1_ps(a), _mm256_set1_ps(b));
    let mut i = 0;

    macro_rules! step8 {
        ($off:expr) => {{
            let vd = _mm256_loadu_ps(dst_ptr.add($off));
            let vs = _mm256_loadu_ps(src_ptr.add($off));
            let lhs = if A_ONE { vd } else { _mm256_mul_ps(vd, va) };
            let rhs = if B_ONE { vs } else { _mm256_mul_ps(vs, vb) };
            _mm256_storeu_ps(dst_ptr.add($off), _mm256_add_ps(lhs, rhs));
        }};
    }

    avx2_unroll32!(i, n, step8);
    axpby_scalar(&mut dst[i..], &src[i..], a, b);
}

/// Fused Muon momentum + Nesterov update on contiguous CPU slices:
/// ```text
/// gm = (1 - mu) * g
/// b  = mu * b + gm
/// u  = gm + mu * b
/// ```
pub(crate) fn muon_momentum_nesterov_slice(b: &mut [f32], g: &[f32], u: &mut [f32], mu: f32) {
    assert_eq!(b.len(), g.len());
    assert_eq!(b.len(), u.len());
    let one_minus_mu = 1.0 - mu;
    avx2_dispatch!(muon_momentum_nesterov_avx2(b, g, u, mu, one_minus_mu));
    muon_momentum_nesterov_scalar(b, g, u, mu, one_minus_mu);
}

#[inline]
pub(super) fn muon_momentum_nesterov_scalar(
    b: &mut [f32],
    g: &[f32],
    u: &mut [f32],
    mu: f32,
    one_minus_mu: f32,
) {
    for ((b, &g), u) in b.iter_mut().zip(g).zip(u) {
        let gm = one_minus_mu * g;
        let nb = mu * *b + gm;
        *b = nb;
        *u = gm + mu * nb;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn muon_momentum_nesterov_avx2(b: &mut [f32], g: &[f32], u: &mut [f32], mu: f32, one_minus_mu: f32) {
    use std::arch::x86_64::*;

    let (n, b_ptr, g_ptr, u_ptr) = (b.len(), b.as_mut_ptr(), g.as_ptr(), u.as_mut_ptr());
    let (v_mu, v_1mm) = (_mm256_set1_ps(mu), _mm256_set1_ps(one_minus_mu));
    let mut i = 0;

    macro_rules! step8 {
        ($off:expr) => {{
            let vb = _mm256_loadu_ps(b_ptr.add($off));
            let vg = _mm256_loadu_ps(g_ptr.add($off));
            let gm = _mm256_mul_ps(v_1mm, vg);
            let nb = _mm256_add_ps(_mm256_mul_ps(v_mu, vb), gm);
            let vu = _mm256_add_ps(gm, _mm256_mul_ps(v_mu, nb));
            _mm256_storeu_ps(b_ptr.add($off), nb);
            _mm256_storeu_ps(u_ptr.add($off), vu);
        }};
    }

    avx2_unroll32!(i, n, step8);
    muon_momentum_nesterov_scalar(&mut b[i..], &g[i..], &mut u[i..], mu, one_minus_mu);
}

/// Sum of squares in `f32` (`Σ (v * scale)²` when `scale != 1.0`, else `Σ v²`).
pub(crate) fn sum_sq_f32_slice(src: &[f32], scale: f32) -> f32 {
    avx2_dispatch!(if scale == 1.0 {
        sum_sq_f32_avx2::<false>(src, scale)
    } else {
        sum_sq_f32_avx2::<true>(src, scale)
    });
    sum_sq_f32_scalar(src, scale)
}

#[inline]
fn sum_sq_f32_scalar(src: &[f32], scale: f32) -> f32 {
    if scale == 1.0 {
        src.iter().fold(0.0f32, |sq, &v| sq + v * v)
    } else {
        src.iter().fold(0.0f32, |sq, &v| {
            let vs = v * scale;
            sq + vs * vs
        })
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn sum_sq_f32_avx2<const SCALED: bool>(src: &[f32], scale: f32) -> f32 {
    use std::arch::x86_64::*;

    let (n, ptr, vs) = (src.len(), src.as_ptr(), _mm256_set1_ps(scale));
    let (mut acc0, mut acc1, mut acc2, mut acc3) =
        (_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps());
    let mut i = 0;

    macro_rules! sq8 {
        ($off:expr) => {{
            let mut v = _mm256_loadu_ps(ptr.add($off));
            if SCALED {
                v = _mm256_mul_ps(v, vs);
            }
            _mm256_mul_ps(v, v)
        }};
    }

    while i + 32 <= n {
        // SAFETY: `i + 32 <= n`.
        unsafe {
            acc0 = _mm256_add_ps(acc0, sq8!(i));
            acc1 = _mm256_add_ps(acc1, sq8!(i + 8));
            acc2 = _mm256_add_ps(acc2, sq8!(i + 16));
            acc3 = _mm256_add_ps(acc3, sq8!(i + 24));
        }
        i += 32;
    }
    let mut acc = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n`.
        unsafe {
            acc = _mm256_add_ps(acc, sq8!(i));
        }
        i += 8;
    }
    let mut lanes = [0.0f32; 8];
    // SAFETY: `lanes` has 8 `f32` elements.
    unsafe { _mm256_storeu_ps(lanes.as_mut_ptr(), acc) };
    let vec_sum =
        ((lanes[0] + lanes[1]) + (lanes[2] + lanes[3])) + ((lanes[4] + lanes[5]) + (lanes[6] + lanes[7]));
    vec_sum + sum_sq_f32_scalar(&src[i..], scale)
}

/// Maximum absolute value over `src` (`0.0` when empty).
fn max_abs_f32_slice(src: &[f32]) -> f32 {
    avx2_dispatch!(max_abs_f32_avx2(src));
    src.iter().fold(0.0f32, |m, &v| m.max(v.abs()))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn max_abs_f32_avx2(src: &[f32]) -> f32 {
    use std::arch::x86_64::*;

    let (n, ptr) = (src.len(), src.as_ptr());
    let abs_mask = _mm256_set1_ps(f32::from_bits(0x7fff_ffff));
    let (mut m0, mut m1) = (_mm256_setzero_ps(), _mm256_setzero_ps());
    let mut i = 0;

    while i + 16 <= n {
        // SAFETY: `i + 16 <= n`.
        unsafe {
            m0 = _mm256_max_ps(_mm256_and_ps(_mm256_loadu_ps(ptr.add(i)), abs_mask), m0);
            m1 = _mm256_max_ps(_mm256_and_ps(_mm256_loadu_ps(ptr.add(i + 8)), abs_mask), m1);
        }
        i += 16;
    }
    let mut mv = _mm256_max_ps(m0, m1);
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n`.
        unsafe {
            mv = _mm256_max_ps(_mm256_and_ps(_mm256_loadu_ps(ptr.add(i)), abs_mask), mv);
        }
        i += 8;
    }
    let mut lanes = [0.0f32; 8];
    // SAFETY: `lanes` has 8 `f32` elements.
    unsafe { _mm256_storeu_ps(lanes.as_mut_ptr(), mv) };
    src[i..].iter().fold(lanes.into_iter().fold(0.0f32, f32::max), |out, &v| out.max(v.abs()))
}

/// In-place `buf[i] = (buf[i] * scale) / denom` (or `buf[i] / denom` when `scale == 1.0`).
fn scale_div_slice(buf: &mut [f32], scale: f32, denom: f32) {
    avx2_dispatch!(if scale == 1.0 {
        scale_div_avx2::<false>(buf, scale, denom)
    } else {
        scale_div_avx2::<true>(buf, scale, denom)
    });
    scale_div_scalar(buf, scale, denom);
}

#[inline]
fn scale_div_scalar(buf: &mut [f32], scale: f32, denom: f32) {
    if scale == 1.0 {
        buf.iter_mut().for_each(|v| *v /= denom);
    } else {
        buf.iter_mut().for_each(|v| *v = (*v * scale) / denom);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn scale_div_avx2<const SCALED: bool>(buf: &mut [f32], scale: f32, denom: f32) {
    use std::arch::x86_64::*;

    let (n, ptr) = (buf.len(), buf.as_mut_ptr());
    let (vs, vd) = (_mm256_set1_ps(scale), _mm256_set1_ps(denom));
    let mut i = 0;

    macro_rules! step8 {
        ($off:expr) => {{
            let mut v = _mm256_loadu_ps(ptr.add($off));
            if SCALED {
                v = _mm256_mul_ps(v, vs);
            }
            _mm256_storeu_ps(ptr.add($off), _mm256_div_ps(v, vd));
        }};
    }

    avx2_unroll32!(i, n, step8);
    scale_div_scalar(&mut buf[i..], scale, denom);
}

#[inline]
fn polar_lmo_row(dst: &mut [f32], u_row: &[f32], neg_lr: f32, ns_eps: f32) {
    let sc_big = if max_abs_f32_slice(u_row) > BIG_THRESH { DOWN_SCALE } else { 1.0 };
    let denom = sum_sq_f32_slice(u_row, sc_big).sqrt() + ns_eps * sc_big;
    if sc_big == 1.0 {
        for (d, &v) in dst.iter_mut().zip(u_row) {
            *d += neg_lr * (v / denom);
        }
    } else {
        for (d, &v) in dst.iter_mut().zip(u_row) {
            *d += neg_lr * ((v * sc_big) / denom);
        }
    }
}

/// Zero-allocation CPU per-channel Polar LMO update for depthwise conv weights from precomputed `u`.
pub(crate) fn muon_dw_polar_step_slice(
    p: &mut [f32],
    u: &[f32],
    rows: usize,
    cols: usize,
    lr: f32,
    ns_eps: f32,
) {
    assert_eq!(p.len(), rows * cols);
    assert_eq!(u.len(), rows * cols);
    let neg_lr = -lr;
    for r in 0..rows {
        let base = r * cols;
        polar_lmo_row(&mut p[base..base + cols], &u[base..base + cols], neg_lr, ns_eps);
    }
}

/// Fused zero-allocation CPU depthwise Muon momentum + (optional) Nesterov + Polar LMO parameter update.
#[allow(clippy::too_many_arguments)]
pub(crate) fn muon_dw_polar_fused_slice(
    p: &mut [f32],
    b: &mut [f32],
    g: &[f32],
    rows: usize,
    cols: usize,
    mu: f32,
    nesterov: bool,
    lr: f32,
    ns_eps: f32,
) {
    assert_eq!(p.len(), rows * cols);
    assert_eq!(b.len(), rows * cols);
    assert_eq!(g.len(), rows * cols);
    let (one_minus_mu, neg_lr) = (1.0 - mu, -lr);
    let mut stack_u = [0.0f32; 64];
    let mut heap_u: Vec<f32> = if nesterov && cols > stack_u.len() { vec![0.0f32; cols] } else { Vec::new() };

    for r in 0..rows {
        let base = r * cols;
        let b_row = &mut b[base..base + cols];
        let g_row = &g[base..base + cols];
        let u_row: &[f32] = if nesterov {
            let u_buf: &mut [f32] = if cols <= stack_u.len() { &mut stack_u[..cols] } else { &mut heap_u };
            muon_momentum_nesterov_slice(b_row, g_row, u_buf, mu);
            u_buf
        } else {
            axpby_slice(b_row, g_row, mu, one_minus_mu);
            b_row
        };
        polar_lmo_row(&mut p[base..base + cols], u_row, neg_lr, ns_eps);
    }
}

/// In-place per-batch Frobenius normalization for CPU `orthogonalize_many_geo`.
/// Returns `(norms, eps_scales)` (non-empty when `use_s4` is true).
pub(crate) fn ortho_normalize_batch(
    x: &mut [f32],
    batch: usize,
    stride: usize,
    use_s4: bool,
    ns_eps: f32,
) -> (Vec<f32>, Vec<f32>) {
    assert_eq!(x.len(), batch * stride);
    let mut norms = if use_s4 { Vec::with_capacity(batch) } else { Vec::new() };
    let mut eps_ss = if use_s4 { Vec::with_capacity(batch) } else { Vec::new() };
    for bi in 0..batch {
        let slice = &mut x[bi * stride..(bi + 1) * stride];
        if use_s4 {
            let sc = if max_abs_f32_slice(slice) > BIG_THRESH { DOWN_SCALE } else { 1.0 };
            let eps_s = sc * ns_eps;
            let norm = sum_sq_f32_slice(slice, sc).sqrt() + eps_s;
            scale_div_slice(slice, sc, norm);
            norms.push(norm);
            eps_ss.push(eps_s);
        } else {
            let norm = sum_sq_f32_slice(slice, 1.0).sqrt() + ns_eps;
            scale_div_slice(slice, 1.0, norm);
        }
    }
    (norms, eps_ss)
}
