//! AVX2 vectorised `log`, `tanh`, `softplus` and backward kernels with bit-exact scalar twins.

#[cfg(target_arch = "x86_64")]
use super::simd::{avx2_v, exp_clamped8, exp_neg_abs8, has_avx2, recip_1_plus8};
use super::simd::{
    define_bias_inplace, define_bwd_slice, define_unary_slice, exp_clamped_scalar, exp_neg_abs_scalar,
    recip_1_plus_scalar, scalar_v,
};

pub(super) const SQRT2_HALF_BITS: i32 = 0x3F35_04F3;
pub(super) const LN_MAGIC: i32 = 0x3F80_0000 - SQRT2_HALF_BITS;
pub(super) const SUBNORMAL_SCALE: f32 = 16_777_216.0;
pub(super) const QNAN_BITS: u32 = 0x7FC0_0000;

pub(super) const LN_C2: f32 = -4.999_999e-1;
pub(super) const LN_C3: f32 = 3.333_333e-1;
pub(super) const LN_C4: f32 = -2.500_127e-1;
pub(super) const LN_C5: f32 = 2.000_130_1e-1;
pub(super) const LN_C6: f32 = -1.661_659_3e-1;
pub(super) const LN_C7: f32 = 1.420_033e-1;
pub(super) const LN_C8: f32 = -1.319_644e-1;
pub(super) const LN_C9: f32 = 1.276_082_8e-1;
pub(super) const LN_C10: f32 = -7.559_620_6e-2;

pub(super) const TANH_SMALL_CUTOFF: f32 = 0.625;
pub(super) const TANH_C1: f32 = -3.333_329_3e-1;
pub(super) const TANH_C2: f32 = 1.333_176e-1;
pub(super) const TANH_C3: f32 = -5.376_721e-2;
pub(super) const TANH_C4: f32 = 2.073_115_1e-2;
pub(super) const TANH_C5: f32 = -5.810_007e-3;

pub(super) const LN1P_C1: f32 = 3.333_322_4e-1;
pub(super) const LN1P_C2: f32 = 2.000_965_5e-1;
pub(super) const LN1P_C3: f32 = 1.402_164e-1;
pub(super) const LN1P_C4: f32 = 1.389_356_6e-1;

pub(super) const GELU_SQRT_2_OVER_PI: f32 = 0.797_884_6;
pub(super) const GELU_COEF: f32 = 0.044_715;
pub(super) const GELU_COEF_3: f32 = 0.134_145;
pub(super) const GELU_SAT_LIMIT: f32 = 10.0;

/// Generate division-free non-FMA `ln`, `tanh`, `tanh_deriv`, `softplus`, `gelu`, and `gelu_deriv` for any backend op macro.
macro_rules! define_log_tanh {
    (
        $v:ident, [$(#[$meta:meta])*],
        $exp_clamped:ident, $exp_neg_abs:ident, $recip_1_plus:ident,
        $ln:ident, $tanh:ident, $tanh_deriv:ident, $softplus:ident, $gelu:ident, $gelu_deriv:ident
    ) => {
        $(#[$meta])*
        pub(crate) fn $ln(x: $v!(ty)) -> $v!(ty) {
            use crate::cpu::elementwise::simd::{LN2_HI, LN2_LO};
            use crate::cpu::elementwise::simd_log_tanh::*;
            let is_sub = $v!(lt x, $v!(splat f32::MIN_POSITIVE));
            let x_norm = $v!(select is_sub, $v!(mul x, $v!(splat SUBNORMAL_SCALE)), x);
            let u_adj = $v!(iadd $v!(cast_i x_norm), $v!(isplat LN_MAGIC));
            let k = $v!(iadd $v!(isub $v!(ishr u_adj, 23), $v!(isplat 127)), $v!(mask_i is_sub, -24));
            let m = $v!(cast_f $v!(iadd $v!(iand u_adj, $v!(isplat 0x007F_FFFF)), $v!(isplat SQRT2_HALF_BITS)));
            let f = $v!(sub m, $v!(splat 1.0));
            let f2 = $v!(mul f, f);
            let f4 = $v!(mul f2, f2);
            let q0 = $v!(add $v!(mul $v!(splat LN_C3), f), $v!(splat LN_C2));
            let q1 = $v!(add $v!(mul $v!(splat LN_C5), f), $v!(splat LN_C4));
            let q2 = $v!(add $v!(mul $v!(splat LN_C7), f), $v!(splat LN_C6));
            let q3 = $v!(add $v!(mul $v!(splat LN_C9), f), $v!(splat LN_C8));
            let r0 = $v!(add $v!(mul q1, f2), q0);
            let r1 = $v!(add $v!(mul $v!(add $v!(mul $v!(splat LN_C10), f2), q3), f2), q2);
            let ln_m = $v!(add f, $v!(mul f2, $v!(add $v!(mul r1, f4), r0)));
            let kf = $v!(itof k);
            let mut res = $v!(add $v!(add $v!(mul kf, $v!(splat LN2_LO)), ln_m), $v!(mul kf, $v!(splat LN2_HI)));
            let zero = $v!(splat 0.0);
            res = $v!(select $v!(eq x, zero), $v!(splat f32::NEG_INFINITY), res);
            res = $v!(select $v!(lt x, zero), $v!(splat f32::from_bits(QNAN_BITS)), res);
            let pos_inf = $v!(splat f32::INFINITY);
            res = $v!(select $v!(eq x, pos_inf), pos_inf, res);
            $v!(select $v!(is_nan x), x, res)
        }

        $(#[$meta])*
        pub(crate) fn $tanh(x: $v!(ty)) -> $v!(ty) {
            use crate::cpu::elementwise::simd_log_tanh::*;
            let (ax, sign) = ($v!(abs x), $v!(sign x));
            let x2 = $v!(mul ax, ax);
            let mut q = $v!(splat TANH_C5);
            q = $v!(add $v!(mul q, x2), $v!(splat TANH_C4));
            q = $v!(add $v!(mul q, x2), $v!(splat TANH_C3));
            q = $v!(add $v!(mul q, x2), $v!(splat TANH_C2));
            q = $v!(add $v!(mul q, x2), $v!(splat TANH_C1));
            let poly = $v!(add ax, $v!(mul ax, $v!(mul x2, q)));
            let e = $exp_clamped($v!(max_b $v!(mul $v!(splat -2.0), ax), $v!(splat -104.0)));
            let large = $v!(sub $v!(splat 1.0), $v!(mul $v!(splat 2.0), $v!(mul e, $recip_1_plus(e))));
            let mag = $v!(select $v!(lt ax, $v!(splat TANH_SMALL_CUTOFF)), poly, large);
            $v!(select $v!(is_nan x), x, $v!(or_sign mag, sign))
        }

        $(#[$meta])*
        pub(crate) fn $tanh_deriv(x: $v!(ty)) -> $v!(ty) {
            let e = $exp_clamped($v!(max_b $v!(mul $v!(splat -2.0), $v!(abs x)), $v!(splat -104.0)));
            let rec = $recip_1_plus(e);
            let ds = $v!(min_b $v!(mul $v!(mul $v!(mul $v!(splat 4.0), e), rec), rec), $v!(splat 1.0));
            $v!(select $v!(is_nan x), x, ds)
        }

        $(#[$meta])*
        pub(crate) fn $softplus(x: $v!(ty)) -> $v!(ty) {
            use crate::cpu::elementwise::simd_log_tanh::*;
            let half = $v!(splat 0.5);
            let e = $exp_neg_abs(x);
            let u = $v!(mul e, $recip_1_plus($v!(mul half, e)));
            let z = $v!(mul half, u);
            let z2 = $v!(mul z, z);
            let mut p = $v!(splat LN1P_C4);
            p = $v!(add $v!(mul p, z2), $v!(splat LN1P_C3));
            p = $v!(add $v!(mul p, z2), $v!(splat LN1P_C2));
            p = $v!(add $v!(mul p, z2), $v!(splat LN1P_C1));
            let ln1p_e = $v!(add u, $v!(mul u, $v!(mul z2, p)));
            $v!(select $v!(is_nan x), x, $v!(add $v!(max_b x, $v!(splat 0.0)), ln1p_e))
        }

        $(#[$meta])*
        pub(crate) fn $gelu(x: $v!(ty)) -> $v!(ty) {
            use crate::cpu::elementwise::simd_log_tanh::*;
            let (zero, half, one, lim) =
                ($v!(splat 0.0), $v!(splat 0.5), $v!(splat 1.0), $v!(splat GELU_SAT_LIMIT));
            let xc = $v!(min_b $v!(max_b x, $v!(splat -GELU_SAT_LIMIT)), lim);
            let x2 = $v!(mul xc, xc);
            let x3 = $v!(mul x2, xc);
            let u = $v!(mul $v!(splat GELU_SQRT_2_OVER_PI), $v!(add xc, $v!(mul $v!(splat GELU_COEF), x3)));
            let t = $tanh(u);
            let raw = $v!(mul $v!(mul half, xc), $v!(add one, t));
            let sat = $v!(select $v!(ge x, zero), x, zero);
            let res = $v!(select $v!(ge $v!(abs x), lim), sat, raw);
            $v!(select $v!(is_nan x), x, res)
        }

        $(#[$meta])*
        pub(crate) fn $gelu_deriv(x: $v!(ty)) -> $v!(ty) {
            use crate::cpu::elementwise::simd_log_tanh::*;
            let (zero, half, one, lim) =
                ($v!(splat 0.0), $v!(splat 0.5), $v!(splat 1.0), $v!(splat GELU_SAT_LIMIT));
            let xc = $v!(min_b $v!(max_b x, $v!(splat -GELU_SAT_LIMIT)), lim);
            let x2 = $v!(mul xc, xc);
            let x3 = $v!(mul x2, xc);
            let u = $v!(mul $v!(splat GELU_SQRT_2_OVER_PI), $v!(add xc, $v!(mul $v!(splat GELU_COEF), x3)));
            let t = $tanh(u);
            let sech2 = $tanh_deriv(u);
            let du =
                $v!(mul $v!(splat GELU_SQRT_2_OVER_PI), $v!(add one, $v!(mul $v!(splat GELU_COEF_3), x2)));
            let raw = $v!(mul half, $v!(add $v!(add one, t), $v!(mul $v!(mul xc, sech2), du)));
            let sat = $v!(select $v!(ge x, zero), one, zero);
            let res = $v!(select $v!(ge $v!(abs x), lim), sat, raw);
            $v!(select $v!(is_nan x), x, res)
        }
    };
}
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
pub(super) use define_log_tanh;

define_log_tanh!(
    scalar_v, [#[inline(always)]],
    exp_clamped_scalar, exp_neg_abs_scalar, recip_1_plus_scalar,
    ln_scalar, tanh_scalar, tanh_deriv_scalar, softplus_scalar, gelu_scalar, gelu_deriv_scalar
);

#[inline(always)]
pub(crate) fn log_bwd_scalar(x: f32, g: f32) -> f32 {
    g / x
}

#[cfg(target_arch = "x86_64")]
define_log_tanh!(
    avx2_v, [#[target_feature(enable = "avx2")] #[inline]],
    exp_clamped8, exp_neg_abs8, recip_1_plus8,
    ln8, tanh8, tanh_deriv8, softplus8, gelu8, gelu_deriv8
);

define_unary_slice!(ln_slice, ln8, ln_scalar);
define_unary_slice!(tanh_slice, tanh8, tanh_scalar);
define_unary_slice!(softplus_slice, softplus8, softplus_scalar);
define_unary_slice!(gelu_slice, gelu8, gelu_scalar);

define_bwd_slice!(tanh_bwd_slice, tanh_bwd_broadcast_g, tanh_deriv8, tanh_deriv_scalar);
define_bwd_slice!(gelu_bwd_slice, gelu_bwd_broadcast_g, gelu_deriv8, gelu_deriv_scalar);
define_bwd_slice!(
    @raw log_bwd_slice, log_bwd_broadcast_g,
    |vx, vg| std::arch::x86_64::_mm256_div_ps(vg, vx),
    |sx, sg| sg / sx,
    exact
);

define_bias_inplace!(tanh_bias_inplace, has_avx2, "avx2", tanh8, tanh_scalar);
define_bias_inplace!(gelu_bias_inplace, has_avx2, "avx2", gelu8, gelu_scalar);
