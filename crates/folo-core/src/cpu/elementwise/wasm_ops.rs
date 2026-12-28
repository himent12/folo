//! WebAssembly SIMD128 (`v128`, 4-lane `f32x4`) unary activations, math/scalar ops, unary backwards,
//! fused bias+activation epilogues, and `where_cond` (`F32` / `U8`), bitwise identical to scalar IEEE-754.

#![cfg(all(target_arch = "wasm32", target_feature = "simd128"))]

use std::arch::wasm32::*;

use super::simd_log_tanh::define_simd_ops;
use super::wasm_simd::{
    max4_exact, min4_exact, run_bin_sv, run_bin_vs, run_bin_vv, run_inplace_chunks, run_unary_exact,
};
use super::where_cond::where3_with;
use super::{hardswish_bwd_scalar, hardswish_scalar, map1_with, map2_with, max_num, min_num, sign};
use crate::Layout;
use crate::backend::UnaryOp;

macro_rules! ops_wasm_v {
    (max_exact $a:expr, $b:expr) => (max4_exact($a, $b));
    (min_exact $a:expr, $b:expr) => (min4_exact($a, $b));
    (sign $a:expr) => (v128_and(f32x4_splat(-0.0), $a));
    (or_sign $a:expr, $s:expr) => (v128_or($a, $s));
    ($($t:tt)*) => (crate::cpu::simd_wasm!($($t)*));
}

macro_rules! wasm_go1 {
    ($x:expr, $lx:expr; $v:ident => $ve:expr, $s:ident => $se:expr $(; $($p:ident => $vp:ident),+)?) => {{
        $($(let $vp = f32x4_splat($p);)+)?
        Some(map1_with($x, $lx, |src, dst| run_unary_exact(src, dst, |$v| $ve, |$s| $se), |$s| $se))
    }};
}

macro_rules! wasm_go2 {
    ($x:expr, $lx:expr, $g:expr, $lg:expr; $vx:ident, $vg:ident => $ve:expr; $sx:ident, $sg:ident => $se:expr $(; $($p:ident => $vp:ident),+)?) => {{
        $($(let $vp = f32x4_splat($p);)+)?
        let (vop, sop) = (|$vx: v128, $vg: v128| $ve, |$sx: f32, $sg: f32| $se);
        Some(map2_with(
            $x, $lx, $g, $lg,
            |a, b, o| run_bin_vv(a, b, o, &vop, &sop),
            |a, b, o| run_bin_vs(a, b, o, &vop, &sop),
            |a, b, o| run_bin_sv(a, b, o, &vop, &sop),
            &sop,
        ))
    }};
}

macro_rules! wasm_go_bias {
    ($v:expr, $bias:expr; $vx:ident => $ve:expr, $sx:ident => $se:expr $(; $($p:ident => $vp:ident),+)?) => {{
        let bv = f32x4_splat($bias);
        $($(let $vp = f32x4_splat($p);)+)?
        run_inplace_chunks($v, |raw| { let $vx = f32x4_add(raw, bv); $ve })
            .iter_mut()
            .for_each(|slot| { let $sx = *slot + $bias; *slot = $se; });
        true
    }};
}

define_simd_ops!(
    ops_wasm_v, [#[inline(always)]],
    guard_u: |lx| true,
    guard_b: |v| true,
    go1: wasm_go1, go2: wasm_go2, go_bias: wasm_go_bias,
    unary: try_unary_wasm, bwd: try_unary_backward_wasm, bias_act: try_bias_act_inplace_wasm
);

/// Wasm SIMD128 `cond != 0.0 ? a : b` for `F32` conditions.
pub(super) fn where3_f32_wasm(
    c: &[f32],
    lc: &Layout,
    a: &[f32],
    la: &Layout,
    b: &[f32],
    lb: &Layout,
) -> Vec<f32> {
    let z = f32x4_splat(0.0);
    let sel = |t, f, cv| v128_bitselect(t, f, f32x4_ne(cv, z));
    let all = |c: &[f32], a: &[f32], b: &[f32], o: &mut [f32]| {
        let ((cc, cr), (ac, ar), (bc, br), (oc, or)) =
            (c.as_chunks::<4>(), a.as_chunks::<4>(), b.as_chunks::<4>(), o.as_chunks_mut::<4>());
        for (((cv, av), bv), ov) in cc.iter().zip(ac).zip(bc).zip(oc) {
            // SAFETY: 4-float chunks.
            unsafe {
                let (c4, a4, b4) = (
                    v128_load(cv.as_ptr() as *const v128),
                    v128_load(av.as_ptr() as *const v128),
                    v128_load(bv.as_ptr() as *const v128),
                );
                v128_store(ov.as_mut_ptr() as *mut v128, sel(a4, b4, c4));
            }
        }
        for (((r, &cv), &av), &bv) in or.iter_mut().zip(cr).zip(ar).zip(br) {
            *r = if cv != 0.0 { av } else { bv };
        }
    };
    where3_with(
        c,
        lc,
        a,
        la,
        b,
        lb,
        all,
        |c, a, bs, o| {
            let bv = f32x4_splat(bs);
            run_bin_vv(c, a, o, |cv, av| sel(av, bv, cv), |cv, av| if cv != 0.0 { av } else { bs });
        },
        |c, as_, b, o| {
            let av = f32x4_splat(as_);
            run_bin_vv(c, b, o, |cv, bv| sel(av, bv, cv), |cv, bv| if cv != 0.0 { as_ } else { bv });
        },
        |c, as_, bs, o| {
            let (av, bv) = (f32x4_splat(as_), f32x4_splat(bs));
            run_unary_exact(c, o, |cv| sel(av, bv, cv), |cv| if cv != 0.0 { as_ } else { bs });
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
    let zu = u8x16_splat(0);
    let all = |c: &[u8], a: &[f32], b: &[f32], o: &mut [f32]| {
        let ((c16, cr), (a16, ar), (b16, br), (o16, or)) =
            (c.as_chunks::<16>(), a.as_chunks::<16>(), b.as_chunks::<16>(), o.as_chunks_mut::<16>());
        for (((cv, av), bv), ov) in c16.iter().zip(a16).zip(b16).zip(o16) {
            // SAFETY: `cv` is 16 bytes; `av`, `bv`, `ov` are 16 floats.
            unsafe {
                let mb = u8x16_ne(v128_load(cv.as_ptr() as *const v128), zu);
                let (mlo, mhi) = (i16x8_extend_low_i8x16(mb), i16x8_extend_high_i8x16(mb));
                let (ap, bp, dp) = (av.as_ptr(), bv.as_ptr(), ov.as_mut_ptr());
                let ms = [
                    i32x4_extend_low_i16x8(mlo),
                    i32x4_extend_high_i16x8(mlo),
                    i32x4_extend_low_i16x8(mhi),
                    i32x4_extend_high_i16x8(mhi),
                ];
                for (k, m) in ms.into_iter().enumerate() {
                    let (a4, b4) =
                        (v128_load(ap.add(k * 4) as *const v128), v128_load(bp.add(k * 4) as *const v128));
                    v128_store(dp.add(k * 4) as *mut v128, v128_bitselect(a4, b4, m));
                }
            }
        }
        for (((r, &cv), &av), &bv) in or.iter_mut().zip(cr).zip(ar).zip(br) {
            *r = if cv != 0 { av } else { bv };
        }
    };
    where3_with(
        c,
        lc,
        a,
        la,
        b,
        lb,
        all,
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
