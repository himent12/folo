//! WebAssembly SIMD128 (`v128`, 4-lane `f32x4`) unary activations, math/scalar ops, unary backwards,
//! fused bias+activation epilogues, and `where_cond` (`F32` / `U8`), bitwise identical to scalar IEEE-754.

#![cfg(all(target_arch = "wasm32", target_feature = "simd128"))]

use std::arch::wasm32::*;

use super::wasm_simd::{
    max4_exact, min4_exact, run_bin_sv, run_bin_vs, run_bin_vv, run_inplace_chunks, run_unary_exact,
};
use super::where_cond::where3_with;
use super::{hardswish_bwd_scalar, hardswish_scalar, map1_with, map2_with, max_num, min_num, sign};
use crate::Layout;
use crate::backend::UnaryOp;

#[inline(always)]
fn hardswish4(v: v128) -> v128 {
    let clamped = f32x4_pmin(f32x4_splat(6.0), f32x4_pmax(f32x4_splat(0.0), f32x4_add(v, f32x4_splat(3.0))));
    f32x4_mul(f32x4_mul(v, clamped), f32x4_splat(1.0 / 6.0))
}

#[inline(always)]
fn hardswish_bwd4(x: v128, g: v128) -> v128 {
    let c3 = f32x4_splat(3.0);
    let mid = f32x4_mul(f32x4_mul(g, f32x4_add(f32x4_mul(f32x4_splat(2.0), x), c3)), f32x4_splat(1.0 / 6.0));
    let r = v128_bitselect(g, mid, f32x4_gt(x, c3));
    v128_bitselect(f32x4_splat(0.0), r, f32x4_lt(x, f32x4_splat(-3.0)))
}

#[inline(always)]
fn round_away4(v: v128) -> v128 {
    let s = v128_and(v, f32x4_splat(-0.0));
    let r = f32x4_trunc(f32x4_add(f32x4_abs(v), f32x4_splat(f32::from_bits(0x3eff_ffff))));
    v128_or(r, s)
}

#[inline(always)]
fn sign4(v: v128) -> v128 {
    let zero = f32x4_splat(0.0);
    let pos = v128_and(f32x4_gt(v, zero), f32x4_splat(1.0));
    let neg = v128_and(f32x4_lt(v, zero), f32x4_splat(-1.0));
    v128_or(pos, neg)
}

/// Wasm SIMD128 unary forward dispatch for activations, arithmetic/math, and scalar ops.
pub(super) fn try_unary_wasm(op: UnaryOp, x: &[f32], lx: &Layout) -> Option<Vec<f32>> {
    macro_rules! u {
        ($v:ident => $ve:expr, $s:ident => $se:expr $(; $($p:ident => $vp:ident),+)?) => {{
            $($(let $vp = f32x4_splat($p);)+)?
            Some(map1_with(x, lx, |src, dst| run_unary_exact(src, dst, |$v| $ve, |$s| $se), |$s| $se))
        }};
    }
    let zero = f32x4_splat(0.0);
    use UnaryOp::*;
    match op {
        Neg => u!(v => f32x4_neg(v), s => -s),
        Abs => u!(v => f32x4_abs(v), s => s.abs()),
        Sqrt | PowScalar(0.5) => u!(v => f32x4_sqrt(v), s => s.sqrt()),
        Rsqrt => u!(v => f32x4_div(f32x4_splat(1.0), f32x4_sqrt(v)), s => 1.0 / s.sqrt()),
        Recip => u!(v => f32x4_div(f32x4_splat(1.0), v), s => 1.0 / s),
        Square | PowScalar(2.0) => u!(v => f32x4_mul(v, v), s => s * s),
        Relu => u!(v => f32x4_pmax(zero, v), s => max_num(s, 0.0)),
        LeakyRelu(a) => {
            u!(v => v128_bitselect(v, f32x4_mul(av, v), f32x4_gt(v, zero)), s => if s > 0.0 { s } else { a * s }; a => av)
        }
        Hardswish => u!(v => hardswish4(v), s => hardswish_scalar(s)),
        Clamp(lo, hi) if !lo.is_nan() && !hi.is_nan() => {
            u!(v => f32x4_pmin(vhi, f32x4_pmax(vlo, v)), s => min_num(max_num(s, lo), hi); lo => vlo, hi => vhi)
        }
        Clamp(lo, hi) => {
            u!(v => min4_exact(max4_exact(v, vlo), vhi), s => min_num(max_num(s, lo), hi); lo => vlo, hi => vhi)
        }
        AddScalar(c) => u!(v => f32x4_add(v, cv), s => s + c; c => cv),
        MulScalar(c) => u!(v => f32x4_mul(v, cv), s => s * c; c => cv),
        RSubScalar(c) => u!(v => f32x4_sub(cv, v), s => c - s; c => cv),
        RDivScalar(c) => u!(v => f32x4_div(cv, v), s => c / s; c => cv),
        DivScalar(c) => u!(v => f32x4_div(v, cv), s => s / c; c => cv),
        MaxScalar(c) if !c.is_nan() => u!(v => f32x4_pmax(cv, v), s => max_num(s, c); c => cv),
        MaxScalar(c) => u!(v => max4_exact(v, cv), s => max_num(s, c); c => cv),
        MinScalar(c) if !c.is_nan() => u!(v => f32x4_pmin(cv, v), s => min_num(s, c); c => cv),
        MinScalar(c) => u!(v => min4_exact(v, cv), s => min_num(s, c); c => cv),
        Floor => u!(v => f32x4_floor(v), s => s.floor()),
        Ceil => u!(v => f32x4_ceil(v), s => s.ceil()),
        Round => u!(v => round_away4(v), s => s.round()),
        Sign => u!(v => sign4(v), s => sign(s)),
        _ => None,
    }
}

/// Wasm SIMD128 unary backward dispatch.
pub(super) fn try_unary_backward_wasm(
    op: UnaryOp,
    x: &[f32],
    lx: &Layout,
    g: &[f32],
    lg: &Layout,
) -> Option<Vec<f32>> {
    macro_rules! b {
        ($vx:ident, $vg:ident => $ve:expr; $sx:ident, $sg:ident => $se:expr $(; $($p:ident => $vp:ident),+)?) => {{
            $($(let $vp = f32x4_splat($p);)+)?
            let vop = |$vx: v128, $vg: v128| $ve;
            let sop = |$sx: f32, $sg: f32| $se;
            Some(map2_with(
                x, lx, g, lg,
                |a, b, o| run_bin_vv(a, b, o, &vop, &sop),
                |a, b, o| run_bin_vs(a, b, o, &vop, &sop),
                |a, b, o| run_bin_sv(a, b, o, &vop, &sop),
                &sop,
            ))
        }};
    }
    let zero = f32x4_splat(0.0);
    use UnaryOp::*;
    match op {
        Neg | RSubScalar(_) => b!(_x, g => f32x4_neg(g); _x, g => -g),
        Abs => b!(x, g => f32x4_mul(g, sign4(x)); x, g => g * sign(x)),
        AddScalar(_) => b!(_x, g => g; _x, g => g),
        MulScalar(c) => b!(_x, g => f32x4_mul(g, cv); _x, g => g * c; c => cv),
        DivScalar(c) => b!(_x, g => f32x4_div(g, cv); _x, g => g / c; c => cv),
        RDivScalar(c) => {
            b!(x, g => f32x4_div(f32x4_neg(f32x4_mul(g, f32x4_div(cv, x))), x); x, g => -(g * (c / x)) / x; c => cv)
        }
        Sqrt => {
            b!(x, g => f32x4_div(f32x4_mul(g, f32x4_splat(0.5)), f32x4_sqrt(x)); x, g => g * 0.5 / x.sqrt())
        }
        Rsqrt => {
            b!(x, g => f32x4_div(f32x4_div(f32x4_mul(f32x4_splat(-0.5), g), f32x4_sqrt(x)), x); x, g => -0.5 * g / x.sqrt() / x)
        }
        Recip => b!(x, g => f32x4_div(f32x4_neg(f32x4_div(g, x)), x); x, g => -(g / x) / x),
        Square => b!(x, g => f32x4_mul(f32x4_mul(f32x4_splat(2.0), x), g); x, g => 2.0 * x * g),
        Relu => b!(x, g => v128_and(g, f32x4_gt(x, zero)); x, g => if x > 0.0 { g } else { 0.0 }),
        LeakyRelu(a) => {
            b!(x, g => v128_bitselect(g, f32x4_mul(av, g), f32x4_gt(x, zero)); x, g => if x > 0.0 { g } else { a * g }; a => av)
        }
        Hardswish => b!(x, g => hardswish_bwd4(x, g); x, g => hardswish_bwd_scalar(x, g)),
        Clamp(lo, hi) => {
            b!(x, g => v128_and(g, v128_and(f32x4_ge(x, vlo), f32x4_le(x, vhi))); x, g => if x >= lo && x <= hi { g } else { 0.0 }; lo => vlo, hi => vhi)
        }
        MaxScalar(c) => {
            b!(x, g => v128_and(g, f32x4_ge(x, cv)); x, g => if x >= c { g } else { 0.0 }; c => cv)
        }
        MinScalar(c) => {
            b!(x, g => v128_and(g, f32x4_le(x, cv)); x, g => if x <= c { g } else { 0.0 }; c => cv)
        }
        _ => None,
    }
}

/// Wasm SIMD128 fused `v[i] = op(v[i] + bias)` for `None`, `Relu`, `LeakyRelu`, and `Hardswish`.
pub(super) fn try_bias_act_inplace_wasm(op: Option<UnaryOp>, bias: f32, v: &mut [f32]) -> bool {
    #[inline(always)]
    fn run(v: &mut [f32], bias: f32, vop: impl Fn(v128) -> v128, sop: impl Fn(f32) -> f32) {
        let bv = f32x4_splat(bias);
        run_inplace_chunks(v, |x| vop(f32x4_add(x, bv)))
            .iter_mut()
            .for_each(|slot| *slot = sop(*slot + bias));
    }
    let zero = f32x4_splat(0.0);
    match op {
        None => run(v, bias, |x| x, |s| s),
        Some(UnaryOp::Relu) => run(v, bias, |x| f32x4_pmax(zero, x), |s| max_num(s, 0.0)),
        Some(UnaryOp::LeakyRelu(a)) => {
            let av = f32x4_splat(a);
            run(
                v,
                bias,
                |x| v128_bitselect(x, f32x4_mul(av, x), f32x4_gt(x, zero)),
                |s| if s > 0.0 { s } else { a * s },
            );
        }
        Some(UnaryOp::Hardswish) => run(v, bias, hardswish4, hardswish_scalar),
        _ => return false,
    }
    true
}

/// Wasm SIMD128 `cond != 0.0 ? a : b` for `F32` conditions.
pub(super) fn where3_f32_wasm(
    c: &[f32],
    lc: &Layout,
    a: &[f32],
    la: &Layout,
    b: &[f32],
    lb: &Layout,
) -> Vec<f32> {
    let zero = f32x4_splat(0.0);
    where3_with(
        c,
        lc,
        a,
        la,
        b,
        lb,
        |c, a, b, o| {
            let ((cc, cr), (ac, ar), (bc, br), (oc, or)) =
                (c.as_chunks::<4>(), a.as_chunks::<4>(), b.as_chunks::<4>(), o.as_chunks_mut::<4>());
            for (((cv, av), bv), ov) in cc.iter().zip(ac).zip(bc).zip(oc) {
                // SAFETY: 4-float chunks.
                unsafe {
                    let m = f32x4_ne(v128_load(cv.as_ptr() as *const v128), zero);
                    v128_store(
                        ov.as_mut_ptr() as *mut v128,
                        v128_bitselect(
                            v128_load(av.as_ptr() as *const v128),
                            v128_load(bv.as_ptr() as *const v128),
                            m,
                        ),
                    );
                }
            }
            or.iter_mut()
                .zip(cr)
                .zip(ar)
                .zip(br)
                .for_each(|(((r, &cv), &av), &bv)| *r = if cv != 0.0 { av } else { bv });
        },
        |c, a, bv_s, o| {
            let bv = f32x4_splat(bv_s);
            run_bin_vv(
                c,
                a,
                o,
                |cv, av| v128_bitselect(av, bv, f32x4_ne(cv, zero)),
                |cv, av| if cv != 0.0 { av } else { bv_s },
            );
        },
        |c, av_s, b, o| {
            let av = f32x4_splat(av_s);
            run_bin_vv(
                c,
                b,
                o,
                |cv, bv| v128_bitselect(av, bv, f32x4_ne(cv, zero)),
                |cv, bv| if cv != 0.0 { av_s } else { bv },
            );
        },
        |c, av_s, bv_s, o| {
            let (av, bv) = (f32x4_splat(av_s), f32x4_splat(bv_s));
            run_unary_exact(
                c,
                o,
                |cv| v128_bitselect(av, bv, f32x4_ne(cv, zero)),
                |cv| if cv != 0.0 { av_s } else { bv_s },
            );
        },
        |v| v != 0.0,
    )
}

/// Wasm SIMD128 `cond != 0 ? a : b` for `U8` conditions.
pub(super) fn where3_u8_wasm(
    c: &[u8],
    lc: &Layout,
    a: &[f32],
    la: &Layout,
    b: &[f32],
    lb: &Layout,
) -> Vec<f32> {
    let zero_u = u8x16_splat(0);
    where3_with(
        c,
        lc,
        a,
        la,
        b,
        lb,
        |c, a, b, o| {
            let ((c16, cr), (a16, ar), (b16, br), (o16, or)) =
                (c.as_chunks::<16>(), a.as_chunks::<16>(), b.as_chunks::<16>(), o.as_chunks_mut::<16>());
            for (((cv, av), bv), ov) in c16.iter().zip(a16).zip(b16).zip(o16) {
                // SAFETY: `cv` is 16 bytes; `av`, `bv`, `ov` are 16 floats.
                unsafe {
                    let mb = u8x16_ne(v128_load(cv.as_ptr() as *const v128), zero_u);
                    let (mlo, mhi) = (i16x8_extend_low_i8x16(mb), i16x8_extend_high_i8x16(mb));
                    let masks = [
                        i32x4_extend_low_i16x8(mlo),
                        i32x4_extend_high_i16x8(mlo),
                        i32x4_extend_low_i16x8(mhi),
                        i32x4_extend_high_i16x8(mhi),
                    ];
                    let (ap, bp, dp) = (av.as_ptr(), bv.as_ptr(), ov.as_mut_ptr());
                    for (k, m) in masks.into_iter().enumerate() {
                        let off = k * 4;
                        v128_store(
                            dp.add(off) as *mut v128,
                            v128_bitselect(
                                v128_load(ap.add(off) as *const v128),
                                v128_load(bp.add(off) as *const v128),
                                m,
                            ),
                        );
                    }
                }
            }
            or.iter_mut()
                .zip(cr)
                .zip(ar)
                .zip(br)
                .for_each(|(((r, &cv), &av), &bv)| *r = if cv != 0 { av } else { bv });
        },
        |c, a, bv, o| {
            o.iter_mut().zip(c).zip(a).for_each(|((r, &cv), &av)| *r = if cv != 0 { av } else { bv })
        },
        |c, av, b, o| {
            o.iter_mut().zip(c).zip(b).for_each(|((r, &cv), &bv)| *r = if cv != 0 { av } else { bv })
        },
        |c, av, bv, o| o.iter_mut().zip(c).for_each(|(r, &cv)| *r = if cv != 0 { av } else { bv }),
        |v| v != 0,
    )
}
