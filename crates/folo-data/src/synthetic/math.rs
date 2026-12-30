//! Sine, cosine and powers of two for the synthetic shapes, from IEEE basic operations only (`+ - * /`, `round`).
//!
//! The platform's libm is not correctly rounded, and its last bits differ between systems. Worse, the compiler
//! folds a call whose argument it can see into the correctly rounded value, so whether a vertex came from the
//! compiler or from libm depended on inlining, that is on the build profile: release and debug builds drew a
//! square 1 ulp apart and wrote different images and labels for one seed. These functions give the same bits
//! wherever they run and however they are compiled. The generator uses no other approximation from libm: what it
//! still calls has a result IEEE 754 specifies (`sqrt` correctly rounded; `floor`, `ceil`, `round` and the remainder
//! of `rem_euclid` exact), the same everywhere.

use std::f64::consts::{FRAC_2_PI, LN_2};

/// `π/2` split in two (fdlibm's `pio2_1` / `pio2_1t`): the first has 33 significant bits, so `k * PIO2_HI` is exact
/// for the `|k| < 2^20` an argument below about 1.6 million gives.
const PIO2_HI: f64 = f64::from_bits(0x3FF9_21FB_5440_0000);
const PIO2_LO: f64 = f64::from_bits(0x3DD0_B461_1A62_6331);

/// `[n (n + 1), (n - 1) n]` for `n = 2, 4, ..., 22`: the ratios of neighbouring sine and cosine series terms.
const SIN_COS_DIVISORS: [[f64; 2]; 11] = {
    let mut d = [[0.0; 2]; 11];
    let mut i = 0;
    while i < 11 {
        let n = (2 * (i + 1)) as f64;
        d[i] = [n * (n + 1.0), (n - 1.0) * n];
        i += 1;
    }
    d
};

/// `x.round()` (halves away from zero, the sign of `x` kept), without the library call it is on x86-64 without SSE4.1.
#[inline(always)]
fn round(x: f64) -> f64 {
    // From 2^52 on, every number is whole.
    if x.is_nan() || x.abs() >= 4_503_599_627_370_496.0 {
        return x;
    }
    let whole = x as i64 as f64;
    let up = if (x - whole).abs() >= 0.5 { 1.0 } else { 0.0 };
    (whole.abs() + up).copysign(x)
}

/// `(sin x, cos x)` for finite `x`: for `|x| < 1e6` (the generator's stripes stay below 1000 at 8192 px) each within
/// an ulp of the true value, almost always the correctly rounded one (the work is done in `f64`); beyond, less
/// accurate, still the same bits everywhere.
pub(crate) fn sin_cos(x: f32) -> (f32, f32) {
    debug_assert!(x.is_finite(), "sin_cos({x})");
    let x = x as f64;
    // x = k π/2 + r with |r| <= π/4, then the Taylor series of both on r (the last term is below 1e-24).
    let k = round(x * FRAC_2_PI);
    let r = (x - k * PIO2_HI) - k * PIO2_LO;
    let r2 = r * r;
    let (mut s, mut ts) = (r, r);
    let (mut c, mut tc) = (1.0, 1.0);
    // Both series' term ratios first: the divisions do not depend on each other, so the CPU can overlap them.
    let ratios = SIN_COS_DIVISORS.map(|[ds, dc]| [-r2 / ds, -r2 / dc]);
    for [qs, qc] in ratios {
        ts *= qs;
        tc *= qc;
        s += ts;
        c += tc;
    }
    let (s, c) = match (k as i64).rem_euclid(4) {
        0 => (s, c),
        1 => (c, -s),
        2 => (-s, -c),
        _ => (-c, s),
    };
    (s as f32, c as f32)
}

/// `2^x` for `|x| <= 126`, within an ulp (almost always correctly rounded).
pub(crate) fn exp2(x: f32) -> f32 {
    debug_assert!(x.abs() <= 126.0, "exp2({x})");
    let x = x as f64;
    // 2^x = 2^k e^(f ln 2) with |f| <= 1/2; the series of e^y for |y| <= 0.35 (the last term is below 1e-24).
    let k = round(x);
    let y = (x - k) * LN_2;
    let (mut sum, mut term) = (1.0, 1.0);
    for i in 1..=18 {
        term *= y / i as f64;
        sum += term;
    }
    (sum * f64::from_bits(((1023 + k as i64) as u64) << 52)) as f32
}

/// `ln(2)` split into high (33 significant bits) and low parts so `k * LN2_HI` is exact for all `|k| <= 1074`.
const LN2_HI: f64 = f64::from_bits(0x3FE6_2E42_FEE0_0000);
const LN2_LO: f64 = f64::from_bits(0x3DEA_39EF_3579_3C76);

/// Natural logarithm `ln(x)` using IEEE basic operations only (`+ - * /` and bit extraction, zero `libm`).
/// Accurate to better than `1e-12` (within ~1-2 ULPs across the entire positive finite `f64` domain) and
/// bit-identical across OS, CPU, and build profiles.
pub(crate) fn ln(x: f64) -> f64 {
    if x.is_nan() || x < 0.0 {
        return f64::NAN;
    }
    if x == 0.0 {
        return f64::NEG_INFINITY;
    }
    if x.is_infinite() {
        return f64::INFINITY;
    }
    if x == 1.0 {
        return 0.0;
    }
    let mut v = x;
    let mut exp: i32 = 0;
    // Normalize subnormals by scaling by 2^54.
    if v < f64::from_bits(0x0010_0000_0000_0000) {
        v *= f64::from_bits(0x4350_0000_0000_0000);
        exp -= 54;
    }
    let bits = v.to_bits();
    exp += ((bits >> 52) & 0x7FF) as i32 - 1023;
    let mut m = f64::from_bits((bits & 0x000F_FFFF_FFFF_FFFF) | 0x3FF0_0000_0000_0000);
    // Reduce m to [sqrt(2)/2, sqrt(2)] so |u| = |(m-1)/(m+1)| <= 3 - 2*sqrt(2) ≈ 0.171573.
    if m >= std::f64::consts::SQRT_2 {
        m *= 0.5;
        exp += 1;
    }
    let u = (m - 1.0) / (m + 1.0);
    let u2 = u * u;
    let mut term = u;
    let mut sum = u;
    for i in 1..=12 {
        term *= u2;
        sum += term / (2 * i + 1) as f64;
    }
    let ln_m = 2.0 * sum;
    let k = exp as f64;
    k * LN2_HI + (ln_m + k * LN2_LO)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The correctly rounded `f32` of an `f64` reference, and the distance in ulps of `got` from it.
    fn ulps(got: f32, want: f64) -> u32 {
        let want = want as f32;
        if got == want { 0 } else { (got.to_bits() as i64 - want.to_bits() as i64).unsigned_abs() as u32 }
    }

    #[test]
    fn round_matches_std() {
        for i in -2000..2000 {
            let v = i as f64 * 0.25;
            for v in [v, v.next_up(), v.next_down(), v * 1e9, v * 1e13, v * 1e17, v * 1e38] {
                assert_eq!(round(v).to_bits(), v.round().to_bits(), "{v}");
            }
        }
        assert_eq!(round(-0.0).to_bits(), (-0.0f64).to_bits());
    }

    #[test]
    fn sine_and_cosine_are_within_an_ulp() {
        let mut exact = 0;
        let n = 20_000;
        for i in 0..n {
            let x = -30.0 + 60.0 * i as f32 / n as f32;
            let (s, c) = sin_cos(x);
            let (ws, wc) = (x as f64).sin_cos();
            assert!(ulps(s, ws) <= 1 && ulps(c, wc) <= 1, "{x}: {s} {c} against {ws} {wc}");
            exact += (ulps(s, ws) == 0 && ulps(c, wc) == 0) as u32;
        }
        assert!(exact > n * 99 / 100, "{exact} of {n} correctly rounded");
        assert_eq!(sin_cos(0.0), (0.0, 1.0));
    }

    #[test]
    fn powers_of_two_are_exact_at_integers_and_close_between() {
        for k in -20..=20 {
            assert_eq!(exp2(k as f32), (k as f64).exp2() as f32);
        }
        for i in 0..=3000 {
            let x = i as f32 / 1000.0;
            assert!(ulps(exp2(x), (x as f64).exp2()) <= 1, "{x}");
        }
    }

    #[test]
    fn natural_log_is_accurate_and_handles_edge_cases() {
        assert_eq!(ln(1.0), 0.0);
        assert_eq!(ln(0.0), f64::NEG_INFINITY);
        assert_eq!(ln(-0.0), f64::NEG_INFINITY);
        assert_eq!(ln(f64::INFINITY), f64::INFINITY);
        assert!(ln(-1.0).is_nan());
        assert!(ln(f64::NAN).is_nan());

        let samples = [
            f64::MIN_POSITIVE,
            f64::MIN_POSITIVE * 1e-10,
            1e-300,
            1e-12,
            1e-6,
            0.001,
            0.5,
            std::f64::consts::FRAC_1_SQRT_2,
            0.9999999,
            1.0000001,
            std::f64::consts::SQRT_2,
            2.0,
            std::f64::consts::E,
            10.0,
            255.0 * 255.0,
            1e12,
            1e300,
            f64::MAX,
        ];
        for &x in &samples {
            let got = ln(x);
            let want = x.ln();
            let err = (got - want).abs();
            let scale = want.abs().max(1.0);
            assert!(err / scale < 1e-12, "ln({x}): got={got} want={want} rel_err={}", err / scale);
        }
        for &mse in &[1e-10, 1e-8, 1e-6, 1e-4, 1e-3, 0.0625, 0.25, 1.0] {
            let got_ln = ln(mse);
            let want_ln = mse.ln();
            assert!((got_ln - want_ln).abs() < 1e-13, "ln({mse}): got={got_ln}, want={want_ln}");
        }
        for i in 1..=2000 {
            let x = i as f64 * 0.005;
            let got = ln(x);
            let want = x.ln();
            assert!((got - want).abs() < 1e-12, "ln({x}): got={got} want={want}");
        }
    }
}
