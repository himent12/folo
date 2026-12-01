//! Bit-exact division-free minimax fast SiLU (`silu_q8`) for the CPU int8 epilogue.
//!
//! Computes `x / (1 + exp(-x))` using:
//! 1. Fused base-2 range reduction `x_c = max(x, -85.0)`, `u = max(x_c · (-log2(e)), -124.0)` (automatically `< 124`
//!    since `85 · log2(e) ≈ 122.63`), `z = u + (1.5·2^23 + 127)` so
//!    `n = z - magic` rounds to nearest-even and `bits(z) << 23` yields `2^n` in a single shift (zero `vroundps`,
//!    zero `vcvtps2dq`, zero `vpaddd`).
//! 2. Economised degree-5 minimax polynomial for `2^f` on `f ∈ [-0.5, 0.5]` evaluated in Estrin form (3-stage
//!    parallel FMA tree, 40% shorter critical path than Horner, relative error `< 2e-7`, `2^0 = 1`).
//! 3. Deterministic IEEE-754 bit-hack reciprocal seed `0x7EF3_11C3 - bits(1 + e)` followed by a 4-FMA factored
//!    Householder-6 step `r = r0 · (1 + e0) · (1 + e0^2 + e0^4)` (`e0 = 1 - d·r0`, truncation error `e0^6 <= 1.66e-8`,
//!    exact `r(1.0) == 1.0` and `r(2.0) == 0.5`, 33% lower latency than 3 Newton-Raphson steps), achieving
//!    `< 2.5e-7` hybrid error (`|err| / max(1, |ref|)`) with ZERO `vdivps` and ZERO platform-divergent `rcpps`.
//!
//! On each target, the scalar and SIMD paths (`AVX2`/`AVX-512` FMA on `x86_64`, non-FMA `wasm32` SIMD128 on Wasm)
//! execute the exact same IEEE-754 operations in the same order, producing bit-identical results on all non-NaN inputs
//! within that target (and preserving NaN classification on NaN inputs).

/// `max(a, b)` as `vmaxps` computes it (`b` when either is NaN).
#[inline(always)]
pub(super) fn maxps(a: f32, b: f32) -> f32 {
    if a > b { a } else { b }
}

/// `min(a, b)` as `vminps` computes it (`b` when either is NaN).
#[inline(always)]
pub(super) fn minps(a: f32, b: f32) -> f32 {
    if a < b { a } else { b }
}

// Chebyshev-economised degree-5 minimax coefficients for 2^f on f ∈ [-0.5, 0.5].
pub(super) const C5: f32 = 1.340_029e-3;
pub(super) const C4: f32 = 9.675_892e-3;
pub(super) const C3: f32 = 5.550_327_5e-2;
pub(super) const C2: f32 = 2.402_210_9e-1;
pub(super) const C1: f32 = 6.931_472e-1;
pub(super) const C0: f32 = 1.0;

pub(super) const NEG_LOG2_E: f32 = -std::f32::consts::LOG2_E;
/// `1.5 * 2^23 + 127` (`0x4B40_007F`): adding `u ∈ [-124, 124]` puts `n + 127 ∈ [3, 251]` in bits 0..8, so
/// `bits(z) << 23` is IEEE-754 `2^n` directly.
pub(super) const MAGIC_EXP: f32 = 12_583_039.0;
/// Bit-hack reciprocal seed constant (`max |1 - d·r0| ≈ 0.05051`, exact `r(1.0) == 1.0` & `r(2.0) == 0.5`).
pub(super) const RECIP_MAGIC: u32 = 0x7EF3_11C3;

/// `a * b + c` using hardware FMA on native targets (`x86_64`, `aarch64`, ...) and separate mul + add on
/// `wasm32` (baseline Wasm SIMD128 has no FMA instruction, so `f32::mul_add` lowers to a slow `libm::fmaf`
/// call and would diverge from `f32x4_add(f32x4_mul(a, b), c)`).
#[inline(always)]
pub(super) fn fmadd(a: f32, b: f32, c: f32) -> f32 {
    #[cfg(target_arch = "wasm32")]
    {
        a * b + c
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        a.mul_add(b, c)
    }
}

/// The epilogue's SiLU, `x / (1 + e^{−x})`, division-free and bit-exact within native FMA targets (scalar ==
/// AVX2/AVX-512) and within Wasm non-FMA targets (scalar == Wasm SIMD128) on all non-NaN inputs
/// (`|err| / max(1, |ref|) < 2.5e-7` on native FMA and `< 3e-7` on Wasm non-FMA over `[-86, 86]`, finite at
/// extremes, `silu_q8(0.0) == 0.0`, `silu_q8(-0.0) == -0.0`, `silu_q8(+∞) == +∞`, NaN stays NaN).
#[inline]
pub fn silu_q8(x: f32) -> f32 {
    // Clamping `x >= -85.0` bounds `x * (-log2(e)) <= 122.63 < 124.0` automatically, eliminating an upper clamp
    // on `u` while keeping `|silu(-85)| ≈ 1.03e-35 << 2.5e-7`.
    let x = maxps(-85.0, x);
    let u = maxps(x * NEG_LOG2_E, -124.0);
    let z = u + MAGIC_EXP;
    let n = z - MAGIC_EXP;
    let f = u - n;
    let f2 = f * f;
    let p01 = fmadd(C1, f, C0);
    let p23 = fmadd(C3, f, C2);
    let p45 = fmadd(C5, f, C4);
    let p2345 = fmadd(p45, f2, p23);
    let p = fmadd(p2345, f2, p01);
    let e = p * f32::from_bits(z.to_bits() << 23);
    let d = 1.0 + e;
    let r0 = f32::from_bits(RECIP_MAGIC.wrapping_sub(d.to_bits()));
    let e0 = fmadd(-d, r0, 1.0);
    let u2 = fmadd(r0, e0, r0);
    let e2 = e0 * e0;
    let t2 = fmadd(e2, e2, e2);
    let r = fmadd(u2, t2, u2);
    x * r
}

/// Shared 2-vector Estrin degree-5 SiLU body for x86-64 AVX2 (`__m256`) and AVX-512 (`__m512`), keeping both
/// FMA pipes saturated with <= 12 live vector registers and bit-identical to scalar [`silu_q8`].
#[cfg(target_arch = "x86_64")]
macro_rules! impl_silu_x2 {
    (
        $x:expr,
        set1_ps = $set1_ps:ident, set1_epi32 = $set1_epi32:ident,
        max_ps = $max_ps:ident, mul_ps = $mul_ps:ident, add_ps = $add_ps:ident,
        sub_ps = $sub_ps:ident, fmadd_ps = $fmadd_ps:ident, fnmadd_ps = $fnmadd_ps:ident,
        castps_si = $castps_si:ident, castsi_ps = $castsi_ps:ident,
        slli_epi32 = $slli_epi32:ident, sub_epi32 = $sub_epi32:ident
    ) => {{
        let [v0, v1] = $x;
        let min_x = $set1_ps(-85.0);
        let (x0, x1) = ($max_ps(min_x, v0), $max_ps(min_x, v1));
        let (nlog2e, u_lo) = ($set1_ps($crate::cpu::q8::silu::NEG_LOG2_E), $set1_ps(-124.0));
        let (u0, u1) = ($max_ps($mul_ps(x0, nlog2e), u_lo), $max_ps($mul_ps(x1, nlog2e), u_lo));
        let magic = $set1_ps($crate::cpu::q8::silu::MAGIC_EXP);
        let (z0, z1) = ($add_ps(u0, magic), $add_ps(u1, magic));
        let (f0, f1) = ($sub_ps(u0, $sub_ps(z0, magic)), $sub_ps(u1, $sub_ps(z1, magic)));
        let (f2_0, f2_1) = ($mul_ps(f0, f0), $mul_ps(f1, f1));
        let (c5, c4) = ($set1_ps($crate::cpu::q8::silu::C5), $set1_ps($crate::cpu::q8::silu::C4));
        let (p45_0, p45_1) = ($fmadd_ps(c5, f0, c4), $fmadd_ps(c5, f1, c4));
        let (c3, c2) = ($set1_ps($crate::cpu::q8::silu::C3), $set1_ps($crate::cpu::q8::silu::C2));
        let (p23_0, p23_1) = ($fmadd_ps(c3, f0, c2), $fmadd_ps(c3, f1, c2));
        let (c1, c0) = ($set1_ps($crate::cpu::q8::silu::C1), $set1_ps($crate::cpu::q8::silu::C0));
        let (p01_0, p01_1) = ($fmadd_ps(c1, f0, c0), $fmadd_ps(c1, f1, c0));
        let (p2345_0, p2345_1) = ($fmadd_ps(p45_0, f2_0, p23_0), $fmadd_ps(p45_1, f2_1, p23_1));
        let (p0, p1) = ($fmadd_ps(p2345_0, f2_0, p01_0), $fmadd_ps(p2345_1, f2_1, p01_1));
        let e0 = $mul_ps(p0, $castsi_ps($slli_epi32::<23>($castps_si(z0))));
        let e1 = $mul_ps(p1, $castsi_ps($slli_epi32::<23>($castps_si(z1))));
        let one = $set1_ps(1.0);
        let (d0, d1) = ($add_ps(one, e0), $add_ps(one, e1));
        let rmagic = $set1_epi32($crate::cpu::q8::silu::RECIP_MAGIC as i32);
        let r0_0 = $castsi_ps($sub_epi32(rmagic, $castps_si(d0)));
        let r0_1 = $castsi_ps($sub_epi32(rmagic, $castps_si(d1)));
        let (err0, err1) = ($fnmadd_ps(d0, r0_0, one), $fnmadd_ps(d1, r0_1, one));
        let (u2_0, u2_1) = ($fmadd_ps(r0_0, err0, r0_0), $fmadd_ps(r0_1, err1, r0_1));
        let (e2_0, e2_1) = ($mul_ps(err0, err0), $mul_ps(err1, err1));
        let (t2_0, t2_1) = ($fmadd_ps(e2_0, e2_0, e2_0), $fmadd_ps(e2_1, e2_1, e2_1));
        let (r0, r1) = ($fmadd_ps(u2_0, t2_0, u2_0), $fmadd_ps(u2_1, t2_1, u2_1));
        [$mul_ps(x0, r0), $mul_ps(x1, r1)]
    }};
}
#[cfg(target_arch = "x86_64")]
pub(super) use impl_silu_x2;

/// [`silu_q8`] on 8 lanes, bit-identical to scalar [`silu_q8`].
#[cfg(all(target_arch = "x86_64", test))]
#[target_feature(enable = "avx2,fma")]
#[inline]
pub(crate) fn silu_q8_avx2(x: std::arch::x86_64::__m256) -> std::arch::x86_64::__m256 {
    silu_q8_avx2_x2([x, x])[0]
}

/// [`silu_q8`] on 2 independent 8-lane vectors (16 floats), using Estrin degree-5 evaluation so both FMA pipes
/// stay saturated while peaking at <= 12 live YMM registers (zero stack spills on x86-64 AVX2); bit-identical
/// to scalar [`silu_q8`].
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
pub(crate) fn silu_q8_avx2_x2(x: [std::arch::x86_64::__m256; 2]) -> [std::arch::x86_64::__m256; 2] {
    use std::arch::x86_64::*;
    impl_silu_x2!(
        x,
        set1_ps = _mm256_set1_ps,
        set1_epi32 = _mm256_set1_epi32,
        max_ps = _mm256_max_ps,
        mul_ps = _mm256_mul_ps,
        add_ps = _mm256_add_ps,
        sub_ps = _mm256_sub_ps,
        fmadd_ps = _mm256_fmadd_ps,
        fnmadd_ps = _mm256_fnmadd_ps,
        castps_si = _mm256_castps_si256,
        castsi_ps = _mm256_castsi256_ps,
        slli_epi32 = _mm256_slli_epi32,
        sub_epi32 = _mm256_sub_epi32
    )
}

/// [`silu_q8`] on 4 independent 8-lane vectors (32 floats, one full `MR = 4` C4 channel group), evaluated as
/// two register-spill-free [`silu_q8_avx2_x2`] pairs; bit-identical to scalar [`silu_q8`].
#[cfg(all(target_arch = "x86_64", test))]
#[target_feature(enable = "avx2,fma")]
#[inline]
pub(crate) fn silu_q8_avx2_x4(x: [std::arch::x86_64::__m256; 4]) -> [std::arch::x86_64::__m256; 4] {
    let [y0, y1] = silu_q8_avx2_x2([x[0], x[1]]);
    let [y2, y3] = silu_q8_avx2_x2([x[2], x[3]]);
    [y0, y1, y2, y3]
}
