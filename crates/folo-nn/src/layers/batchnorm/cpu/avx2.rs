//! AVX2+FMA loops of [`super::kernels`], bit for bit the portable ones.
//!
//! These are explicit `target_feature` functions: a generic loop handed to such a function as a closure is not
//! reliably inlined into it, and then runs as baseline SSE2 or scalar code.
//!
//! The activation loops interleave four vectors. One SiLU is a dependency chain of about 30 operations, far longer
//! than its throughput cost, and four chains side by side keep both FP ports busy, above all when another
//! hyperthread shares the core.

use std::arch::x86_64::*;

use super::kernels::{ACT_NONE, ACT_RELU, ACT_SILU, BWD_LANES, ChParams, SQ_LANES, SUM_LANES};

/// Vectors handled side by side, and the values in them.
const V: usize = 4;
const STEP: usize = 8 * V;

/// `[f(0), f(1), f(2), f(3)]` in the caller's target features.
macro_rules! each {
    ($i:ident => $e:expr) => {{
        let mut out = [_mm256_setzero_ps(); V];
        for ($i, o) in out.iter_mut().enumerate() {
            *o = $e;
        }
        out
    }};
}

/// `a · b + c`, rounded twice like the portable `f32` code. An FMA would round once and change bits.
#[inline]
#[target_feature(enable = "avx2,fma")]
fn unfused_mul_add(a: __m256, b: __m256, c: __m256) -> __m256 {
    _mm256_add_ps(_mm256_mul_ps(a, b), c)
}

/// `(e, 1/(1+e))` with `e = exp(−|z|)`, bit for bit as in [`folo_core::cpu::silu`]: the same constants and operation
/// order. Two shortcuts keep the bits: `n · LN2_HI` is exact (8 by 9 significant bits), so it may fuse, and the
/// exponent is applied with one shift, biased by 63 and scaled back by `2⁻⁶³`; like the scalar code's split
/// exponent, only the last multiplication can round (into the subnormal range).
#[inline]
#[target_feature(enable = "avx2,fma")]
fn exp_neg_abs_and_recip(z: [__m256; V]) -> ([__m256; V], [__m256; V]) {
    let c = |v: f32| _mm256_set1_ps(v);
    let (one, magic) = (c(1.0), c(12_582_912.0 + 190.0));
    let t = each!(i => _mm256_max_ps(_mm256_or_ps(z[i], c(-0.0)), c(-104.0)));
    let q = each!(i => unfused_mul_add(t[i], c(std::f32::consts::LOG2_E), magic));
    let n = each!(i => _mm256_sub_ps(q[i], magic));
    let r = each!(i => _mm256_fnmadd_ps(n[i], c(0.693_359_4), t[i]));
    let r = each!(i => _mm256_sub_ps(r[i], _mm256_mul_ps(n[i], c(-2.121_944_4e-4))));
    let y = each!(i => unfused_mul_add(c(8.290_312e-3), r[i], c(4.189_795_3e-2)));
    let y = each!(i => unfused_mul_add(y[i], r[i], c(1.666_763_6e-1)));
    let y = each!(i => unfused_mul_add(y[i], r[i], c(4.999_915e-1)));
    let y = each!(i => unfused_mul_add(y[i], r[i], c(9.999_997e-1)));
    let y = each!(i => unfused_mul_add(y[i], r[i], one));
    let scale = each!(i => _mm256_castsi256_ps(_mm256_slli_epi32::<23>(_mm256_castps_si256(q[i]))));
    let e = each!(i => _mm256_mul_ps(_mm256_mul_ps(y[i], scale[i]), c(f32::from_bits(64 << 23))));
    // 1/(1+e): a bit-trick estimate refined twice.
    let d = each!(i => _mm256_add_ps(one, e[i]));
    let guess = _mm256_set1_epi32(0x7EF3_11C3);
    let r0 = each!(i => _mm256_castsi256_ps(_mm256_sub_epi32(guess, _mm256_castps_si256(d[i]))));
    let e0 = each!(i => _mm256_sub_ps(one, _mm256_mul_ps(d[i], r0[i])));
    let u = each!(i => unfused_mul_add(r0[i], e0[i], r0[i]));
    let e2 = each!(i => _mm256_mul_ps(e0[i], e0[i]));
    let e4 = each!(i => unfused_mul_add(e2[i], e2[i], e2[i]));
    (e, each!(i => unfused_mul_add(u[i], e4[i], u[i])))
}

#[inline]
#[target_feature(enable = "avx2,fma")]
fn act<const ACT: u8>(z: [__m256; V]) -> [__m256; V] {
    match ACT {
        ACT_SILU => {
            let (e, rec) = exp_neg_abs_and_recip(z);
            // sigmoid(z) = 1/(1+e) for z >= 0, e/(1+e) below.
            let sig = each!(i => _mm256_blendv_ps(rec[i], _mm256_mul_ps(e[i], rec[i]), z[i]));
            each!(i => _mm256_mul_ps(z[i], sig[i]))
        }
        ACT_RELU => each!(i => _mm256_max_ps(z[i], _mm256_setzero_ps())),
        _ => z,
    }
}

#[inline]
#[target_feature(enable = "avx2,fma")]
fn act_grad<const ACT: u8>(z: [__m256; V], g: [__m256; V]) -> [__m256; V] {
    match ACT {
        ACT_SILU => {
            let (e, rec) = exp_neg_abs_and_recip(z);
            let er = each!(i => _mm256_mul_ps(e[i], rec[i]));
            let sig = each!(i => _mm256_blendv_ps(rec[i], er[i], z[i]));
            let slope = each!(i => unfused_mul_add(z[i], _mm256_mul_ps(er[i], rec[i]), sig[i]));
            each!(i => _mm256_mul_ps(g[i], slope[i]))
        }
        ACT_RELU => {
            each!(i => _mm256_and_ps(_mm256_cmp_ps::<_CMP_GT_OQ>(z[i], _mm256_setzero_ps()), g[i]))
        }
        _ => g,
    }
}

#[inline]
#[target_feature(enable = "avx2,fma")]
fn load(v: &[f32; STEP]) -> [__m256; V] {
    // SAFETY: `i < V`, so each load is within the `8 · V` values.
    each!(i => unsafe { _mm256_loadu_ps(v.as_ptr().add(8 * i)) })
}

#[inline]
#[target_feature(enable = "avx2,fma")]
fn store(out: &mut [f32; STEP], v: [__m256; V]) {
    for (i, v) in v.into_iter().enumerate() {
        // SAFETY: `i < V`, so each store is within the `8 · V` values.
        unsafe { _mm256_storeu_ps(out.as_mut_ptr().add(8 * i), v) };
    }
}

/// `z = (x − m)·s + b`.
#[inline]
#[target_feature(enable = "avx2,fma")]
fn affine(x: &[f32; STEP], p: ChParams) -> [__m256; V] {
    let (m, s, b) = (_mm256_set1_ps(p.m), _mm256_set1_ps(p.s), _mm256_set1_ps(p.b));
    let x = load(x);
    each!(i => unfused_mul_add(_mm256_sub_ps(x[i], m), s, b))
}

/// `v` padded with zeros to a whole step.
#[inline]
fn padded(v: &[f32]) -> [f32; STEP] {
    let mut out = [0.0; STEP];
    out[..v.len()].copy_from_slice(v);
    out
}

/// `dst = act((src − m)·s + b)`.
#[target_feature(enable = "avx2,fma")]
pub(super) fn normalize<const ACT: u8>(dst: &mut [f32], src: &[f32], p: ChParams) {
    let ((d, d_tail), (s, s_tail)) = (dst.as_chunks_mut::<STEP>(), src.as_chunks::<STEP>());
    for (d, s) in d.iter_mut().zip(s) {
        store(d, act::<ACT>(affine(s, p)));
    }
    if !s_tail.is_empty() {
        let mut out = [0.0; STEP];
        store(&mut out, act::<ACT>(affine(&padded(s_tail), p)));
        d_tail.copy_from_slice(&out[..s_tail.len()]);
    }
}

/// `o = act'((x − m)·s + b)·g`.
#[target_feature(enable = "avx2,fma")]
pub(super) fn activation_grad<const ACT: u8>(o: &mut [f32], g: &[f32], x: &[f32], p: ChParams) {
    let ((o, o_tail), (g, g_tail)) = (o.as_chunks_mut::<STEP>(), g.as_chunks::<STEP>());
    let (x, x_tail) = x.as_chunks::<STEP>();
    for ((o, g), x) in o.iter_mut().zip(g).zip(x) {
        store(o, act_grad::<ACT>(affine(x, p), load(g)));
    }
    if !x_tail.is_empty() {
        let mut out = [0.0; STEP];
        store(&mut out, act_grad::<ACT>(affine(&padded(x_tail), p), load(&padded(g_tail))));
        o_tail.copy_from_slice(&out[..x_tail.len()]);
    }
}

/// Writes the lane sums of `x` to `acc` and of `x²` to `sq` over whole blocks of [`SQ_LANES`] values; returns how many
/// values that was.
#[target_feature(enable = "avx2,fma")]
pub(super) fn sum_and_sq(p: &[f32], acc: &mut [f64; SUM_LANES], sq: &mut [f64; SQ_LANES]) -> usize {
    let (blocks, _) = p.as_chunks::<SQ_LANES>();
    let (mut a, mut s) = ([_mm256_setzero_pd(); 2], [_mm256_setzero_pd(); 4]);
    for b in blocks {
        for (q, s) in s.iter_mut().enumerate() {
            // SAFETY: `q < 4`, so the four values lie in the block of 16.
            let v = _mm256_cvtps_pd(unsafe { _mm_loadu_ps(b.as_ptr().add(4 * q)) });
            a[q % 2] = _mm256_add_pd(a[q % 2], v);
            *s = _mm256_fmadd_pd(v, v, *s);
        }
    }
    for (dst, v) in acc.as_chunks_mut::<4>().0.iter_mut().zip(a) {
        // SAFETY: `dst` holds four values.
        unsafe { _mm256_storeu_pd(dst.as_mut_ptr(), v) };
    }
    for (dst, v) in sq.as_chunks_mut::<4>().0.iter_mut().zip(s) {
        // SAFETY: `dst` holds four values.
        unsafe { _mm256_storeu_pd(dst.as_mut_ptr(), v) };
    }
    blocks.len() * SQ_LANES
}

/// Adds `d` to `s0` and `d · (x − m)·i` to `s1` over whole vectors; returns how many values that was. Multiply and
/// add stay apart: the sum is the same (the product is exact) and its dependency chain shorter.
#[target_feature(enable = "avx2,fma")]
pub(super) fn grad_sums(
    d: &[f32],
    x: &[f32],
    p: ChParams,
    s0: &mut [f64; BWD_LANES],
    s1: &mut [f64; BWD_LANES],
) -> usize {
    let (m, inv) = (_mm256_set1_ps(p.m), _mm256_set1_ps(p.i));
    // SAFETY: both arrays hold four values.
    let (mut a0, mut a1) = unsafe { (_mm256_loadu_pd(s0.as_ptr()), _mm256_loadu_pd(s1.as_ptr())) };
    let ((d, _), (x, _)) = (d.as_chunks::<8>(), x.as_chunks::<8>());
    for (d, x) in d.iter().zip(x) {
        // SAFETY: `x` and `d` hold eight values.
        let (x, d0, d1) = unsafe {
            let (lo, hi) = (_mm_loadu_ps(d.as_ptr()), _mm_loadu_ps(d.as_ptr().add(4)));
            (_mm256_loadu_ps(x.as_ptr()), _mm256_cvtps_pd(lo), _mm256_cvtps_pd(hi))
        };
        let xh = _mm256_mul_ps(_mm256_sub_ps(x, m), inv);
        let x0 = _mm256_cvtps_pd(_mm256_castps256_ps128(xh));
        let x1 = _mm256_cvtps_pd(_mm256_extractf128_ps::<1>(xh));
        a0 = _mm256_add_pd(_mm256_add_pd(a0, d0), d1);
        a1 = _mm256_add_pd(_mm256_add_pd(a1, _mm256_mul_pd(d0, x0)), _mm256_mul_pd(d1, x1));
    }
    // SAFETY: both arrays hold four values.
    unsafe {
        _mm256_storeu_pd(s0.as_mut_ptr(), a0);
        _mm256_storeu_pd(s1.as_mut_ptr(), a1);
    }
    8 * x.len().min(d.len())
}

/// `o = k·(n·d − Σd − x̂·Σd·x̂)` over whole vectors, with `d` read from `o` when there is an activation and from `g`
/// otherwise; returns how many values that was.
#[target_feature(enable = "avx2,fma")]
pub(super) fn backward_dx<const ACT: u8>(
    o: &mut [f32],
    g: &[f32],
    x: &[f32],
    p: ChParams,
    n: f32,
    (sg, sgx): (f32, f32),
) -> usize {
    let c = |v: f32| _mm256_set1_ps(v);
    let (m, inv, k, n, sg, sgx) = (c(p.m), c(p.i), c(p.k), c(n), c(sg), c(sgx));
    let ((o, _), (g, _), (x, _)) = (o.as_chunks_mut::<8>(), g.as_chunks::<8>(), x.as_chunks::<8>());
    let mut done = 0;
    for ((o, g), x) in o.iter_mut().zip(g).zip(x) {
        // SAFETY: `o`, `g` and `x` hold eight values.
        unsafe {
            let d = _mm256_loadu_ps(if ACT == ACT_NONE { g.as_ptr() } else { o.as_ptr() });
            let xh = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(x.as_ptr()), m), inv);
            let v = _mm256_sub_ps(_mm256_sub_ps(_mm256_mul_ps(n, d), sg), _mm256_mul_ps(xh, sgx));
            _mm256_storeu_ps(o.as_mut_ptr(), _mm256_mul_ps(k, v));
        }
        done += 8;
    }
    done
}
