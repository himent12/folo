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

pub(super) const GELU_TWO_SQRT_2_OVER_PI: f32 = 1.595_769_2;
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
            for c in [TANH_C4, TANH_C3, TANH_C2, TANH_C1] {
                q = $v!(add $v!(mul q, x2), $v!(splat c));
            }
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
            for c in [LN1P_C3, LN1P_C2, LN1P_C1] {
                p = $v!(add $v!(mul p, z2), $v!(splat c));
            }
            let ln1p_e = $v!(add u, $v!(mul u, $v!(mul z2, p)));
            $v!(select $v!(is_nan x), x, $v!(add $v!(max_b x, $v!(splat 0.0)), ln1p_e))
        }

        $(#[$meta])*
        pub(crate) fn $gelu(x: $v!(ty)) -> $v!(ty) {
            use crate::cpu::elementwise::simd_log_tanh::*;
            let (zero, one, lim) = ($v!(splat 0.0), $v!(splat 1.0), $v!(splat GELU_SAT_LIMIT));
            let xc = $v!(min_b $v!(max_b x, $v!(splat -GELU_SAT_LIMIT)), lim);
            // x / 2 * (1 + tanh(u)) = x * sigmoid(2u): one exponential, and nothing cancels for negative x.
            let poly = $v!(add one, $v!(mul $v!(splat GELU_COEF), $v!(mul xc, xc)));
            let e = $exp_neg_abs($v!(mul $v!(splat GELU_TWO_SQRT_2_OVER_PI), $v!(mul xc, poly)));
            let rec = $recip_1_plus(e);
            let raw = $v!(mul xc, $v!(select $v!(ge xc, zero), rec, $v!(mul e, rec)));
            let sat = $v!(select $v!(ge x, zero), x, zero);
            $v!(select $v!(is_nan x), x, $v!(select $v!(ge $v!(abs x), lim), sat, raw))
        }

        $(#[$meta])*
        pub(crate) fn $gelu_deriv(x: $v!(ty)) -> $v!(ty) {
            use crate::cpu::elementwise::simd_log_tanh::*;
            let (zero, one, lim) = ($v!(splat 0.0), $v!(splat 1.0), $v!(splat GELU_SAT_LIMIT));
            let xc = $v!(min_b $v!(max_b x, $v!(splat -GELU_SAT_LIMIT)), lim);
            let x2 = $v!(mul xc, xc);
            let scale = $v!(splat GELU_TWO_SQRT_2_OVER_PI);
            let poly = $v!(add one, $v!(mul $v!(splat GELU_COEF), x2));
            let e = $exp_neg_abs($v!(mul scale, $v!(mul xc, poly)));
            let rec = $recip_1_plus(e);
            let er = $v!(mul e, rec);
            // sigmoid(2u) + x * sigmoid'(2u) * (2u)'.
            let slope = $v!(mul scale, $v!(add one, $v!(mul $v!(splat GELU_COEF_3), x2)));
            let raw = $v!(add $v!(select $v!(ge xc, zero), rec, er), $v!(mul $v!(mul xc, $v!(mul er, rec)), slope));
            let sat = $v!(select $v!(ge x, zero), one, zero);
            $v!(select $v!(is_nan x), x, $v!(select $v!(ge $v!(abs x), lim), sat, raw))
        }
    };
}
#[cfg(any(target_arch = "x86_64", all(target_arch = "wasm32", target_feature = "simd128")))]
pub(super) use define_log_tanh;

/// Generate SIMD unary forward, optional unary backward, and bias+activation dispatchers for AVX2, AVX-512F, or Wasm SIMD128.
#[cfg(any(target_arch = "x86_64", all(target_arch = "wasm32", target_feature = "simd128")))]
macro_rules! define_simd_ops {
    (@bwd $v:ident, [$(#[$meta:meta])*], $gu_l:ident, $guard_u:expr,) => {};
    (@bwd $v:ident, [$(#[$meta:meta])*], $gu_l:ident, $guard_u:expr, $go2:ident, $try_bwd:ident) => {
        $(#[$meta])*
        fn hardswish_bwd_v(x: $v!(ty), g: $v!(ty)) -> $v!(ty) {
            let c3 = $v!(splat 3.0);
            let mid = $v!(mul $v!(mul g, $v!(add $v!(mul $v!(splat 2.0), x), c3)), $v!(splat 1.0 / 6.0));
            let r = $v!(select $v!(gt x, c3), g, mid);
            $v!(select $v!(lt x, $v!(splat -3.0)), $v!(zero), r)
        }

        pub(super) fn $try_bwd(op: UnaryOp, x: &[f32], $gu_l: &Layout, g: &[f32], lg: &Layout) -> Option<Vec<f32>> {
            if !($guard_u) { return None; }
            use UnaryOp::*;
            match op {
                Neg | RSubScalar(_) => $go2!(x, $gu_l, g, lg; _vx, vg => $v!(neg vg); _sx, sg => -sg),
                Abs => $go2!(x, $gu_l, g, lg; vx, vg => $v!(mul vg, sign_v(vx)); sx, sg => sg * sign(sx)),
                AddScalar(_) => $go2!(x, $gu_l, g, lg; _vx, vg => vg; _sx, sg => sg),
                MulScalar(c) => $go2!(x, $gu_l, g, lg; _vx, vg => $v!(mul vg, cv); _sx, sg => sg * c; c => cv),
                DivScalar(c) => $go2!(x, $gu_l, g, lg; _vx, vg => $v!(div vg, cv); _sx, sg => sg / c; c => cv),
                RDivScalar(c) => $go2!(x, $gu_l, g, lg; vx, vg => $v!(div $v!(neg $v!(mul vg, $v!(div cv, vx))), vx); sx, sg => -(sg * (c / sx)) / sx; c => cv),
                Sqrt => $go2!(x, $gu_l, g, lg; vx, vg => $v!(div $v!(mul vg, $v!(splat 0.5)), $v!(sqrt vx)); sx, sg => sg * 0.5 / sx.sqrt()),
                Rsqrt => $go2!(x, $gu_l, g, lg; vx, vg => $v!(div $v!(div $v!(mul $v!(splat -0.5), vg), $v!(sqrt vx)), vx); sx, sg => -0.5 * sg / sx.sqrt() / sx),
                Recip => $go2!(x, $gu_l, g, lg; vx, vg => $v!(div $v!(neg $v!(div vg, vx)), vx); sx, sg => -(sg / sx) / sx),
                Square => $go2!(x, $gu_l, g, lg; vx, vg => $v!(mul $v!(mul $v!(splat 2.0), vx), vg); sx, sg => 2.0 * sx * sg),
                Relu => $go2!(x, $gu_l, g, lg; vx, vg => $v!(and vg, $v!(gt vx, $v!(zero))); sx, sg => if sx > 0.0 { sg } else { 0.0 }),
                LeakyRelu(a) => $go2!(x, $gu_l, g, lg; vx, vg => $v!(select $v!(gt vx, $v!(zero)), vg, $v!(mul av, vg)); sx, sg => if sx > 0.0 { sg } else { a * sg }; a => av),
                Hardswish => $go2!(x, $gu_l, g, lg; vx, vg => hardswish_bwd_v(vx, vg); sx, sg => hardswish_bwd_scalar(sx, sg)),
                Clamp(lo, hi) => $go2!(x, $gu_l, g, lg; vx, vg => $v!(and vg, $v!(and $v!(ge vx, vlo), $v!(le vx, vhi))); sx, sg => if sx >= lo && sx <= hi { sg } else { 0.0 }; lo => vlo, hi => vhi),
                MaxScalar(c) => $go2!(x, $gu_l, g, lg; vx, vg => $v!(and vg, $v!(ge vx, cv)); sx, sg => if sx >= c { sg } else { 0.0 }; c => cv),
                MinScalar(c) => $go2!(x, $gu_l, g, lg; vx, vg => $v!(and vg, $v!(le vx, cv)); sx, sg => if sx <= c { sg } else { 0.0 }; c => cv),
                _ => None,
            }
        }
    };
    (
        $v:ident, [$(#[$meta:meta])*],
        guard_u: |$gu_l:ident| $guard_u:expr,
        guard_b: |$gb_v:ident| $guard_b:expr,
        go1: $go1:ident, $(go2: $go2:ident,)? go_bias: $go_bias:ident,
        unary: $try_unary:ident, $(bwd: $try_bwd:ident,)? bias_act: $try_bias_act:ident
    ) => {
        $(#[$meta])*
        fn hardswish_v(v: $v!(ty)) -> $v!(ty) {
            let c = $v!(min_c $v!(max_c $v!(add v, $v!(splat 3.0)), $v!(zero)), $v!(splat 6.0));
            $v!(mul $v!(mul v, c), $v!(splat 1.0 / 6.0))
        }

        $(#[$meta])*
        fn round_away_v(v: $v!(ty)) -> $v!(ty) {
            let r = $v!(trunc $v!(add $v!(abs v), $v!(splat f32::from_bits(0x3eff_ffff))));
            $v!(or_sign r, $v!(sign v))
        }

        $(#[$meta])*
        fn sign_v(v: $v!(ty)) -> $v!(ty) {
            let z = $v!(zero);
            $v!(select $v!(lt v, z), $v!(splat -1.0), $v!(select $v!(gt v, z), $v!(splat 1.0), z))
        }

        pub(super) fn $try_unary(op: UnaryOp, x: &[f32], $gu_l: &Layout) -> Option<Vec<f32>> {
            if !($guard_u) { return None; }
            use UnaryOp::*;
            match op {
                Neg => $go1!(x, $gu_l; v => $v!(neg v), s => -s),
                Abs => $go1!(x, $gu_l; v => $v!(abs v), s => s.abs()),
                Sqrt | PowScalar(0.5) => $go1!(x, $gu_l; v => $v!(sqrt v), s => s.sqrt()),
                Rsqrt => $go1!(x, $gu_l; v => $v!(div $v!(splat 1.0), $v!(sqrt v)), s => 1.0 / s.sqrt()),
                Recip => $go1!(x, $gu_l; v => $v!(div $v!(splat 1.0), v), s => 1.0 / s),
                Square | PowScalar(2.0) => $go1!(x, $gu_l; v => $v!(mul v, v), s => s * s),
                Relu => $go1!(x, $gu_l; v => $v!(max_c v, $v!(zero)), s => max_num(s, 0.0)),
                LeakyRelu(a) => $go1!(x, $gu_l; v => $v!(select $v!(gt v, $v!(zero)), v, $v!(mul av, v)), s => if s > 0.0 { s } else { a * s }; a => av),
                Hardswish => $go1!(x, $gu_l; v => hardswish_v(v), s => hardswish_scalar(s)),
                Clamp(lo, hi) if !lo.is_nan() && !hi.is_nan() => $go1!(x, $gu_l; v => $v!(min_c $v!(max_c v, vlo), vhi), s => min_num(max_num(s, lo), hi); lo => vlo, hi => vhi),
                Clamp(lo, hi) => $go1!(x, $gu_l; v => $v!(min_exact $v!(max_exact v, vlo), vhi), s => min_num(max_num(s, lo), hi); lo => vlo, hi => vhi),
                AddScalar(c) => $go1!(x, $gu_l; v => $v!(add v, cv), s => s + c; c => cv),
                MulScalar(c) => $go1!(x, $gu_l; v => $v!(mul v, cv), s => s * c; c => cv),
                RSubScalar(c) => $go1!(x, $gu_l; v => $v!(sub cv, v), s => c - s; c => cv),
                RDivScalar(c) => $go1!(x, $gu_l; v => $v!(div cv, v), s => c / s; c => cv),
                DivScalar(c) => $go1!(x, $gu_l; v => $v!(div v, cv), s => s / c; c => cv),
                MaxScalar(c) if !c.is_nan() => $go1!(x, $gu_l; v => $v!(max_c v, cv), s => max_num(s, c); c => cv),
                MaxScalar(c) => $go1!(x, $gu_l; v => $v!(max_exact v, cv), s => max_num(s, c); c => cv),
                MinScalar(c) if !c.is_nan() => $go1!(x, $gu_l; v => $v!(min_c v, cv), s => min_num(s, c); c => cv),
                MinScalar(c) => $go1!(x, $gu_l; v => $v!(min_exact v, cv), s => min_num(s, c); c => cv),
                Floor => $go1!(x, $gu_l; v => $v!(floor v), s => s.floor()),
                Ceil => $go1!(x, $gu_l; v => $v!(ceil v), s => s.ceil()),
                Round => $go1!(x, $gu_l; v => round_away_v(v), s => s.round()),
                Sign => $go1!(x, $gu_l; v => sign_v(v), s => sign(s)),
                _ => None,
            }
        }

        $crate::cpu::elementwise::simd_log_tanh::define_simd_ops!(
            @bwd $v, [$(#[$meta])*], $gu_l, $guard_u, $($go2,)? $($try_bwd)?
        );

        pub(super) fn $try_bias_act(op: Option<UnaryOp>, bias: f32, $gb_v: &mut [f32]) -> bool {
            if !($guard_b) { return false; }
            match op {
                None => $go_bias!($gb_v, bias; x => x, s => s),
                Some(UnaryOp::Relu) => $go_bias!($gb_v, bias; x => $v!(max_c x, $v!(zero)), s => max_num(s, 0.0)),
                Some(UnaryOp::LeakyRelu(a)) => $go_bias!($gb_v, bias; x => $v!(select $v!(gt x, $v!(zero)), x, $v!(mul av, x)), s => if s > 0.0 { s } else { a * s }; a => av),
                Some(UnaryOp::Hardswish) => $go_bias!($gb_v, bias; x => hardswish_v(x), s => hardswish_scalar(s)),
                _ => false,
            }
        }
    };
}
#[cfg(any(target_arch = "x86_64", all(target_arch = "wasm32", target_feature = "simd128")))]
pub(super) use define_simd_ops;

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

define_unary_slice!(ln_slice, ln16, ln8, ln_scalar);
define_unary_slice!(tanh_slice, tanh16, tanh8, tanh_scalar);
define_unary_slice!(softplus_slice, softplus16, softplus8, softplus_scalar);
define_unary_slice!(gelu_slice, gelu16, gelu8, gelu_scalar);

define_bwd_slice!(tanh_bwd_slice, tanh_bwd_broadcast_g, tanh_deriv16, tanh_deriv8, tanh_deriv_scalar);
define_bwd_slice!(gelu_bwd_slice, gelu_bwd_broadcast_g, gelu_deriv16, gelu_deriv8, gelu_deriv_scalar);
define_bwd_slice!(
    @raw log_bwd_slice, log_bwd_broadcast_g,
    |vx, vg| std::arch::x86_64::_mm512_div_ps(vg, vx),
    |vx, vg| std::arch::x86_64::_mm256_div_ps(vg, vx),
    |sx, sg| sg / sx,
    exact
);

define_bias_inplace!(tanh_bias_inplace, has_avx2, "avx2", tanh16, tanh8, tanh_scalar);
define_bias_inplace!(gelu_bias_inplace, has_avx2, "avx2", gelu16, gelu8, gelu_scalar);
