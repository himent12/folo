//! Bit-exact minimax fast SiLU (`silu_q8`) for the CPU int8 epilogue.
//!
//! Computes `x / (1 + exp(-x))` using:
//! 1. Fused base-2 range reduction `x_c = max(x, -85.0)`, `u = max(x_c · (-log2(e)), -124.0)` (automatically `< 124`
//!    since `85 · log2(e) ≈ 122.63`), `z = u + (1.5·2^23 + 127)` so
//!    `n = z - magic` rounds to nearest-even and `bits(z) << 23` yields `2^n` in a single shift (zero `vroundps`,
//!    zero `vcvtps2dq`, zero `vpaddd`).
//! 2. Economised degree-5 minimax polynomial for `2^f` on `f ∈ [-0.5, 0.5]` evaluated in Horner form across
//!    independent vector groups (`silu_q8_avx2_x2`, `silu_q8_avx2_x3`, `silu_q8_avx512_x2`) with a fused
//!    `d = fmadd(p, 2^n, 1.0)` denominator (`2^0 = 1`).
//! 3. Exact IEEE-754 hardware division `x_c / d` (`vdivps` / `f32x4_div`), eliminating the 6-op software
//!    Householder-6 reciprocal and overlapping cleanly with the Horner FMAs, achieving `< 2.5e-7` hybrid error
//!    (`|err| / max(1, |ref|)`) on native FMA targets (`< 3e-7` on Wasm non-FMA, tested in `tests/q8_fast/`).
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

/// The epilogue's SiLU, `x / (1 + e^{−x})`, bit-exact within native FMA targets (scalar == AVX2/AVX-512) and
/// within Wasm non-FMA targets (scalar == Wasm SIMD128) on all non-NaN inputs (`|err| / max(1, |ref|) < 2.5e-7`
/// native / `< 3e-7` Wasm over `[-86, 86]`, finite at extremes, `silu_q8(0.0) == 0.0`, `silu_q8(-0.0) == -0.0`,
/// `silu_q8(+∞) == +∞`, NaN stays NaN).
#[inline]
pub fn silu_q8(x: f32) -> f32 {
    // Clamping `x >= -85.0` bounds `x * (-log2(e)) <= 122.63 < 124.0` automatically, eliminating an upper clamp
    // on `u` while keeping `|silu(-85)| ≈ 1.03e-35 << 2.5e-7`.
    let x = maxps(-85.0, x);
    let u = maxps(x * NEG_LOG2_E, -124.0);
    let z = u + MAGIC_EXP;
    let f = u - (z - MAGIC_EXP);
    let p = fmadd(fmadd(fmadd(fmadd(fmadd(C5, f, C4), f, C3), f, C2), f, C1), f, C0);
    let d = fmadd(p, f32::from_bits(z.to_bits() << 23), 1.0);
    x / d
}

/// Shared 2- or 3-vector Horner degree-5 + IEEE-division SiLU body for x86-64 AVX2 (`__m256`) and AVX-512
/// (`__m512`), overlapping Horner FMAs with hardware `vdivps` at <= 14 live vector registers and bit-identical
/// to scalar [`silu_q8`].
#[cfg(target_arch = "x86_64")]
macro_rules! impl_silu_n {
    (
        [$($v:ident),+],
        set1_ps = $set1_ps:ident, max_ps = $max_ps:ident, mul_ps = $mul_ps:ident,
        add_ps = $add_ps:ident, sub_ps = $sub_ps:ident, fmadd_ps = $fmadd_ps:ident, div_ps = $div_ps:ident,
        castps_si = $castps_si:ident, castsi_ps = $castsi_ps:ident, slli_epi32 = $slli_epi32:ident
    ) => {{
        use $crate::cpu::q8::silu::*;
        let (min_x, nlog2e, u_lo, magic, one) =
            ($set1_ps(-85.0), $set1_ps(NEG_LOG2_E), $set1_ps(-124.0), $set1_ps(MAGIC_EXP), $set1_ps(1.0));
        $(let $v = $max_ps(min_x, $v);)+
        let ($($v,)+) = ($($v,)+);
        let ($($v,)+) = ($(($v, $max_ps($mul_ps($v, nlog2e), u_lo)),)+);
        let ($($v,)+) = ($(($v.0, $v.1, $add_ps($v.1, magic)),)+);
        let ($($v,)+) = ($(($v.0, $sub_ps($v.1, $sub_ps($v.2, magic)), $v.2),)+);
        let (c5, c4) = ($set1_ps(C5), $set1_ps(C4));
        let ($($v,)+) = ($(($v.0, $v.1, $v.2, $fmadd_ps(c5, $v.1, c4)),)+);
        let c3 = $set1_ps(C3);
        let ($($v,)+) = ($(($v.0, $v.1, $v.2, $fmadd_ps($v.3, $v.1, c3)),)+);
        let c2 = $set1_ps(C2);
        let ($($v,)+) = ($(($v.0, $v.1, $v.2, $fmadd_ps($v.3, $v.1, c2)),)+);
        let c1 = $set1_ps(C1);
        let ($($v,)+) = ($(($v.0, $v.1, $v.2, $fmadd_ps($v.3, $v.1, c1)),)+);
        let ($($v,)+) = ($(($v.0, $v.2, $fmadd_ps($v.3, $v.1, one)),)+);
        let ($($v,)+) = ($(
            ($v.0, $fmadd_ps($v.2, $castsi_ps($slli_epi32::<23>($castps_si($v.1))), one)),
        )+);
        [$($div_ps($v.0, $v.1)),+]
    }};
}
#[cfg(target_arch = "x86_64")]
pub(super) use impl_silu_n;

/// [`silu_q8`] on 8 lanes, bit-identical to scalar [`silu_q8`].
#[cfg(all(target_arch = "x86_64", test))]
#[target_feature(enable = "avx2,fma")]
#[inline]
pub(crate) fn silu_q8_avx2(x: std::arch::x86_64::__m256) -> std::arch::x86_64::__m256 {
    silu_q8_avx2_x2([x, x])[0]
}

/// [`silu_q8`] on 2 independent 8-lane vectors (16 floats), bit-identical to scalar [`silu_q8`].
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
pub(crate) fn silu_q8_avx2_x2([v0, v1]: [std::arch::x86_64::__m256; 2]) -> [std::arch::x86_64::__m256; 2] {
    use std::arch::x86_64::*;
    impl_silu_n!(
        [v0, v1],
        set1_ps = _mm256_set1_ps,
        max_ps = _mm256_max_ps,
        mul_ps = _mm256_mul_ps,
        add_ps = _mm256_add_ps,
        sub_ps = _mm256_sub_ps,
        fmadd_ps = _mm256_fmadd_ps,
        div_ps = _mm256_div_ps,
        castps_si = _mm256_castps_si256,
        castsi_ps = _mm256_castsi256_ps,
        slli_epi32 = _mm256_slli_epi32
    )
}

/// [`silu_q8`] on 3 independent 8-lane vectors (24 floats = one full `NR = 24` channel row), peaking at
/// <= 14 live YMM registers (zero stack spills on x86-64 AVX2) and bit-identical to scalar [`silu_q8`].
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
pub(crate) fn silu_q8_avx2_x3(
    [v0, v1, v2]: [std::arch::x86_64::__m256; 3],
) -> [std::arch::x86_64::__m256; 3] {
    use std::arch::x86_64::*;
    impl_silu_n!(
        [v0, v1, v2],
        set1_ps = _mm256_set1_ps,
        max_ps = _mm256_max_ps,
        mul_ps = _mm256_mul_ps,
        add_ps = _mm256_add_ps,
        sub_ps = _mm256_sub_ps,
        fmadd_ps = _mm256_fmadd_ps,
        div_ps = _mm256_div_ps,
        castps_si = _mm256_castps_si256,
        castsi_ps = _mm256_castsi256_ps,
        slli_epi32 = _mm256_slli_epi32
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
