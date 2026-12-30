//! Cautious (sign-agreement masked) AdamW, SGD and Muon updates.
//!
//! The rescaling factor `n / max(active, 1)` needs the number of agreeing coordinates first, so each update is two
//! passes: advance the state and count, then recompute the update and apply it.

use super::{AdamWParams, SgdParams, avx2_dispatch};

#[inline]
fn same_sign(u: f32, g: f32) -> bool {
    (u > 0.0 && g > 0.0) || (u < 0.0 && g < 0.0)
}

/// `u` where it agrees with `g`, else a zero (a NaN for a `u` that is not finite).
#[inline]
fn masked(u: f32, g: f32) -> f32 {
    u * if same_sign(u, g) { 1.0 } else { 0.0 }
}

#[inline]
pub(super) fn neg_step(n: usize, active: usize, step: f32) -> f32 {
    ((n as f32) / (active.max(1) as f32)) * (-step)
}

#[cfg(target_arch = "x86_64")]
macro_rules! same_sign_mask {
    ($u:expr, $g:expr) => {{
        let (u, g, zero) = ($u, $g, _mm256_setzero_ps());
        _mm256_or_ps(
            _mm256_and_ps(_mm256_cmp_ps::<_CMP_GT_OQ>(u, zero), _mm256_cmp_ps::<_CMP_GT_OQ>(g, zero)),
            _mm256_and_ps(_mm256_cmp_ps::<_CMP_LT_OQ>(u, zero), _mm256_cmp_ps::<_CMP_LT_OQ>(g, zero)),
        )
    }};
}

/// Add the number of lanes set in a mask to `count`, four `u64` lanes that no slice is long enough to wrap.
#[cfg(target_arch = "x86_64")]
macro_rules! add_lanes {
    ($count:expr, $mask:expr) => {{
        let ones = _mm256_and_si256(_mm256_castps_si256($mask), _mm256_set1_epi32(1));
        $count = _mm256_add_epi64($count, _mm256_sad_epu8(ones, _mm256_setzero_si256()));
    }};
}

/// `u * mask` with the lanes of `mask` as `1.0` and `0.0`, which keeps the NaNs of [`masked`].
#[cfg(target_arch = "x86_64")]
macro_rules! masked_ps {
    ($u:expr, $g:expr) => {{
        let u = $u;
        _mm256_mul_ps(u, _mm256_and_ps(same_sign_mask!(u, $g), _mm256_set1_ps(1.0)))
    }};
}

/// Cautious AdamW step on contiguous slices.
pub(crate) fn adamw_cautious_slice(p: &mut [f32], g: &[f32], m: &mut [f32], v: &mut [f32], c: AdamWParams) {
    let n = p.len();
    assert_eq!((n, n, n), (g.len(), m.len(), v.len()));
    if n > 0 {
        let active = adamw_advance(g, m, v, c);
        adamw_apply(p, g, m, v, c, neg_step(n, active, c.step_size));
    }
}

/// Update the moments and count the coordinates whose update agrees with `g`.
fn adamw_advance(g: &[f32], m: &mut [f32], v: &mut [f32], c: AdamWParams) -> usize {
    avx2_dispatch!(adamw_advance_avx2(g, m, v, c));
    adamw_advance_scalar(g, m, v, c)
}

#[inline]
pub(super) fn adamw_advance_scalar(g: &[f32], m: &mut [f32], v: &mut [f32], c: AdamWParams) -> usize {
    let mut active = 0;
    for ((&g, m), v) in g.iter().zip(m).zip(v) {
        *m = c.b1 * *m + c.one_minus_b1 * g;
        *v = c.b2 * *v + c.one_minus_b2 * (g * g);
        active += usize::from(same_sign(*m / (v.sqrt() / c.bc2_sqrt + c.eps), g));
    }
    active
}

/// # Safety
/// The CPU has AVX2, and `m` and `v` are as long as `g`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn adamw_advance_avx2(g: &[f32], m: &mut [f32], v: &mut [f32], c: AdamWParams) -> usize {
    use std::arch::x86_64::*;

    let (n, g_ptr, m_ptr, v_ptr) = (g.len(), g.as_ptr(), m.as_mut_ptr(), v.as_mut_ptr());
    let (b1, b1c) = (_mm256_set1_ps(c.b1), _mm256_set1_ps(c.one_minus_b1));
    let (b2, b2c) = (_mm256_set1_ps(c.b2), _mm256_set1_ps(c.one_minus_b2));
    let (bc2_sqrt, eps) = (_mm256_set1_ps(c.bc2_sqrt), _mm256_set1_ps(c.eps));
    // The update `m / (sqrt(v) / bc2_sqrt + eps)` has the sign of `m`, unless it rounds to zero or is NaN. With
    // `|m| >= 2^-64`, `0 <= v <= 2^64` and a denominator in `(0, 2^57]` it does neither, and needs no division.
    let plain = c.bc2_sqrt >= 2f32.powi(-24) && c.eps > 0.0 && c.eps <= 2f32.powi(32);
    let v_max = _mm256_set1_ps(if plain { 2f32.powi(64) } else { -1.0 });
    let (m_min, abs) = (_mm256_set1_ps(2f32.powi(-64)), _mm256_set1_ps(f32::from_bits(0x7fff_ffff)));
    let zero = _mm256_setzero_ps();
    let (mut count, mut i) = (_mm256_setzero_si256(), 0);
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n`, the length of all three slices.
        unsafe {
            let vg = _mm256_loadu_ps(g_ptr.add(i));
            let nm = _mm256_add_ps(_mm256_mul_ps(b1, _mm256_loadu_ps(m_ptr.add(i))), _mm256_mul_ps(b1c, vg));
            let g2 = _mm256_mul_ps(vg, vg);
            let nv = _mm256_add_ps(_mm256_mul_ps(b2, _mm256_loadu_ps(v_ptr.add(i))), _mm256_mul_ps(b2c, g2));
            _mm256_storeu_ps(m_ptr.add(i), nm);
            _mm256_storeu_ps(v_ptr.add(i), nv);
            let sure = _mm256_and_ps(
                _mm256_or_ps(
                    _mm256_cmp_ps::<_CMP_GE_OQ>(_mm256_and_ps(nm, abs), m_min),
                    _mm256_cmp_ps::<_CMP_EQ_OQ>(nm, zero),
                ),
                _mm256_and_ps(_mm256_cmp_ps::<_CMP_GE_OQ>(nv, zero), _mm256_cmp_ps::<_CMP_LE_OQ>(nv, v_max)),
            );
            let u = if _mm256_movemask_ps(sure) == 0xff {
                nm
            } else {
                _mm256_div_ps(nm, _mm256_add_ps(_mm256_div_ps(_mm256_sqrt_ps(nv), bc2_sqrt), eps))
            };
            add_lanes!(count, same_sign_mask!(u, vg));
        }
        i += 8;
    }
    lane_sum(count) + adamw_advance_scalar(&g[i..], &mut m[i..], &mut v[i..], c)
}

/// Sum of the lanes of an [`add_lanes!`] count.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn lane_sum(count: std::arch::x86_64::__m256i) -> usize {
    let mut lanes = [0u64; 4];
    // SAFETY: `lanes` holds 32 bytes.
    unsafe { std::arch::x86_64::_mm256_storeu_si256(lanes.as_mut_ptr().cast(), count) };
    lanes.iter().map(|&c| c as usize).sum()
}

fn adamw_apply(p: &mut [f32], g: &[f32], m: &[f32], v: &[f32], c: AdamWParams, neg_step: f32) {
    avx2_dispatch!(adamw_apply_avx2(p, g, m, v, c, neg_step));
    adamw_apply_scalar(p, g, m, v, c, neg_step);
}

#[inline]
pub(super) fn adamw_apply_scalar(
    p: &mut [f32],
    g: &[f32],
    m: &[f32],
    v: &[f32],
    c: AdamWParams,
    neg_step: f32,
) {
    for (((p, &g), &m), &v) in p.iter_mut().zip(g).zip(m).zip(v) {
        if let Some(d) = c.decay {
            *p *= d;
        }
        *p += masked(m / (v.sqrt() / c.bc2_sqrt + c.eps), g) * neg_step;
    }
}

/// # Safety
/// The CPU has AVX2, and all slices have one length.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn adamw_apply_avx2(p: &mut [f32], g: &[f32], m: &[f32], v: &[f32], c: AdamWParams, neg_step: f32) {
    use std::arch::x86_64::*;

    let (n, p_ptr) = (p.len(), p.as_mut_ptr());
    let (bc2_sqrt, eps) = (_mm256_set1_ps(c.bc2_sqrt), _mm256_set1_ps(c.eps));
    let (decay, step) = (_mm256_set1_ps(c.decay.unwrap_or(1.0)), _mm256_set1_ps(neg_step));
    let mut i = 0;
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n`, the length of all four slices.
        unsafe {
            let mut vp = _mm256_loadu_ps(p_ptr.add(i));
            if c.decay.is_some() {
                vp = _mm256_mul_ps(vp, decay);
            }
            let root = _mm256_sqrt_ps(_mm256_loadu_ps(v.as_ptr().add(i)));
            let denom = _mm256_add_ps(_mm256_div_ps(root, bc2_sqrt), eps);
            let u = _mm256_div_ps(_mm256_loadu_ps(m.as_ptr().add(i)), denom);
            let u = masked_ps!(u, _mm256_loadu_ps(g.as_ptr().add(i)));
            _mm256_storeu_ps(p_ptr.add(i), _mm256_add_ps(vp, _mm256_mul_ps(u, step)));
        }
        i += 8;
    }
    adamw_apply_scalar(&mut p[i..], &g[i..], &m[i..], &v[i..], c, neg_step);
}

/// Cautious coupled-SGD step on contiguous slices. The reference direction is `g + wd * p`.
pub(crate) fn sgd_coupled_cautious_slice(p: &mut [f32], g: &[f32], buf: Option<&mut [f32]>, c: SgdParams) {
    sgd_cautious_slice::<false>(p, g, buf, c);
}

/// Cautious decoupled-SGD step on contiguous slices.
pub(crate) fn sgd_decoupled_cautious_slice(p: &mut [f32], g: &[f32], buf: Option<&mut [f32]>, c: SgdParams) {
    sgd_cautious_slice::<true>(p, g, buf, c);
}

fn sgd_cautious_slice<const DECOUPLED: bool>(
    p: &mut [f32],
    g: &[f32],
    buf: Option<&mut [f32]>,
    c: SgdParams,
) {
    let n = p.len();
    assert_eq!(n, g.len());
    if n == 0 {
        return;
    }
    match buf {
        Some(b) if c.mu != 0.0 => {
            assert_eq!(n, b.len());
            let active = sgd_advance::<DECOUPLED, true>(p, g, b, c);
            sgd_apply::<DECOUPLED, true>(p, g, b, c, neg_step(n, active, c.lr));
        }
        _ => {
            let active = sgd_advance::<DECOUPLED, false>(p, g, &mut [], c);
            sgd_apply::<DECOUPLED, false>(p, g, &[], c, neg_step(n, active, c.lr));
        }
    }
}

/// Update the momentum buffer (with `MOM`) and count the coordinates whose update agrees with the reference
/// direction.
fn sgd_advance<const DECOUPLED: bool, const MOM: bool>(
    p: &[f32],
    g: &[f32],
    b: &mut [f32],
    c: SgdParams,
) -> usize {
    avx2_dispatch!(sgd_advance_avx2::<DECOUPLED, MOM>(p, g, b, c));
    sgd_advance_scalar::<DECOUPLED, MOM>(p, g, b, c)
}

#[inline]
pub(super) fn sgd_advance_scalar<const DECOUPLED: bool, const MOM: bool>(
    p: &[f32],
    g: &[f32],
    b: &mut [f32],
    c: SgdParams,
) -> usize {
    let mut active = 0;
    for (i, (&p, &g)) in p.iter().zip(g).enumerate() {
        let d = if !DECOUPLED && c.wd != 0.0 { g + c.wd * p } else { g };
        let u = if MOM {
            b[i] = c.mu * b[i] + d;
            if c.nesterov { d + c.mu * b[i] } else { b[i] }
        } else {
            d
        };
        active += usize::from(same_sign(u, d));
    }
    active
}

/// # Safety
/// The CPU has AVX2, `g` is as long as `p`, and so is `b` with `MOM`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn sgd_advance_avx2<const DECOUPLED: bool, const MOM: bool>(
    p: &[f32],
    g: &[f32],
    b: &mut [f32],
    c: SgdParams,
) -> usize {
    use std::arch::x86_64::*;

    let (n, b_ptr) = (p.len(), b.as_mut_ptr());
    let (wd, mu) = (_mm256_set1_ps(c.wd), _mm256_set1_ps(c.mu));
    let (mut count, mut i) = (_mm256_setzero_si256(), 0);
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n`, the length of `p`, `g` and (with `MOM`) `b`.
        unsafe {
            let mut d = _mm256_loadu_ps(g.as_ptr().add(i));
            if !DECOUPLED && c.wd != 0.0 {
                d = _mm256_add_ps(d, _mm256_mul_ps(wd, _mm256_loadu_ps(p.as_ptr().add(i))));
            }
            let mut u = d;
            if MOM {
                let nb = _mm256_add_ps(_mm256_mul_ps(mu, _mm256_loadu_ps(b_ptr.add(i))), d);
                _mm256_storeu_ps(b_ptr.add(i), nb);
                u = if c.nesterov { _mm256_add_ps(d, _mm256_mul_ps(mu, nb)) } else { nb };
            }
            add_lanes!(count, same_sign_mask!(u, d));
        }
        i += 8;
    }
    let rest = if MOM { &mut b[i..] } else { b };
    lane_sum(count) + sgd_advance_scalar::<DECOUPLED, MOM>(&p[i..], &g[i..], rest, c)
}

fn sgd_apply<const DECOUPLED: bool, const MOM: bool>(
    p: &mut [f32],
    g: &[f32],
    b: &[f32],
    c: SgdParams,
    neg_lr: f32,
) {
    avx2_dispatch!(sgd_apply_avx2::<DECOUPLED, MOM>(p, g, b, c, neg_lr));
    sgd_apply_scalar::<DECOUPLED, MOM>(p, g, b, c, neg_lr);
}

#[inline]
pub(super) fn sgd_apply_scalar<const DECOUPLED: bool, const MOM: bool>(
    p: &mut [f32],
    g: &[f32],
    b: &[f32],
    c: SgdParams,
    neg_lr: f32,
) {
    let has_wd = c.wd != 0.0;
    for (i, (p, &g)) in p.iter_mut().zip(g).enumerate() {
        let d = if !DECOUPLED && has_wd { g + c.wd * *p } else { g };
        let u = match (MOM, c.nesterov) {
            (false, _) => d,
            (true, false) => b[i],
            (true, true) => d + c.mu * b[i],
        };
        let u = masked(u, d);
        let decay = if !c.cautious_wd || u * *p > 0.0 { c.wd * *p } else { 0.0 };
        *p += u * neg_lr;
        if DECOUPLED && has_wd {
            *p += -decay;
        }
    }
}

/// # Safety
/// The CPU has AVX2, `g` is as long as `p`, and so is `b` with `MOM`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn sgd_apply_avx2<const DECOUPLED: bool, const MOM: bool>(
    p: &mut [f32],
    g: &[f32],
    b: &[f32],
    c: SgdParams,
    neg_lr: f32,
) {
    use std::arch::x86_64::*;

    let (n, p_ptr, has_wd) = (p.len(), p.as_mut_ptr(), c.wd != 0.0);
    let (wd, mu, step) = (_mm256_set1_ps(c.wd), _mm256_set1_ps(c.mu), _mm256_set1_ps(neg_lr));
    let mut i = 0;
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n`, the length of `p`, `g` and (with `MOM`) `b`.
        unsafe {
            let vp = _mm256_loadu_ps(p_ptr.add(i));
            let mut d = _mm256_loadu_ps(g.as_ptr().add(i));
            if !DECOUPLED && has_wd {
                d = _mm256_add_ps(d, _mm256_mul_ps(wd, vp));
            }
            let mut u = d;
            if MOM {
                let vb = _mm256_loadu_ps(b.as_ptr().add(i));
                u = if c.nesterov { _mm256_add_ps(d, _mm256_mul_ps(mu, vb)) } else { vb };
            }
            let u = masked_ps!(u, d);
            let mut np = _mm256_add_ps(vp, _mm256_mul_ps(u, step));
            if DECOUPLED && has_wd {
                let mut decay = _mm256_mul_ps(wd, vp);
                if c.cautious_wd {
                    let shrinks = _mm256_cmp_ps::<_CMP_GT_OQ>(_mm256_mul_ps(u, vp), _mm256_setzero_ps());
                    decay = _mm256_and_ps(shrinks, decay);
                }
                np = _mm256_add_ps(np, _mm256_xor_ps(decay, _mm256_set1_ps(-0.0)));
            }
            _mm256_storeu_ps(p_ptr.add(i), np);
        }
        i += 8;
    }
    let rest = if MOM { &b[i..] } else { b };
    sgd_apply_scalar::<DECOUPLED, MOM>(&mut p[i..], &g[i..], rest, c, neg_lr);
}

/// Cautious Muon update on contiguous slices: `p -= lr * (n / max(active, 1)) * o` where `o` agrees with `g`.
pub(crate) fn muon_cautious_apply_slice(p: &mut [f32], o: &[f32], g: &[f32], lr: f32) {
    let n = p.len();
    assert_eq!((n, n), (o.len(), g.len()));
    if n > 0 {
        let active = count_agreeing(o, g);
        apply_masked(p, o, g, neg_step(n, active, lr));
    }
}

fn count_agreeing(o: &[f32], g: &[f32]) -> usize {
    avx2_dispatch!(count_agreeing_avx2(o, g));
    count_agreeing_scalar(o, g)
}

#[inline]
pub(super) fn count_agreeing_scalar(o: &[f32], g: &[f32]) -> usize {
    o.iter().zip(g).filter(|&(&o, &g)| same_sign(o, g)).count()
}

/// # Safety
/// The CPU has AVX2, and `g` is as long as `o`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn count_agreeing_avx2(o: &[f32], g: &[f32]) -> usize {
    use std::arch::x86_64::*;

    let (mut count, mut i) = (_mm256_setzero_si256(), 0);
    while i + 8 <= o.len() {
        // SAFETY: `i + 8` is at most the length of both slices.
        let (vo, vg) = unsafe { (_mm256_loadu_ps(o.as_ptr().add(i)), _mm256_loadu_ps(g.as_ptr().add(i))) };
        add_lanes!(count, same_sign_mask!(vo, vg));
        i += 8;
    }
    lane_sum(count) + count_agreeing_scalar(&o[i..], &g[i..])
}

fn apply_masked(p: &mut [f32], o: &[f32], g: &[f32], neg_step: f32) {
    avx2_dispatch!(apply_masked_avx2(p, o, g, neg_step));
    apply_masked_scalar(p, o, g, neg_step);
}

#[inline]
pub(super) fn apply_masked_scalar(p: &mut [f32], o: &[f32], g: &[f32], neg_step: f32) {
    p.iter_mut().zip(o).zip(g).for_each(|((p, &o), &g)| *p += masked(o, g) * neg_step);
}

/// # Safety
/// The CPU has AVX2, and `o` and `g` are as long as `p`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn apply_masked_avx2(p: &mut [f32], o: &[f32], g: &[f32], neg_step: f32) {
    use std::arch::x86_64::*;

    let (n, p_ptr, step) = (p.len(), p.as_mut_ptr(), _mm256_set1_ps(neg_step));
    let mut i = 0;
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n`, the length of all three slices.
        unsafe {
            let u = masked_ps!(_mm256_loadu_ps(o.as_ptr().add(i)), _mm256_loadu_ps(g.as_ptr().add(i)));
            let np = _mm256_add_ps(_mm256_loadu_ps(p_ptr.add(i)), _mm256_mul_ps(u, step));
            _mm256_storeu_ps(p_ptr.add(i), np);
        }
        i += 8;
    }
    apply_masked_scalar(&mut p[i..], &o[i..], &g[i..], neg_step);
}
