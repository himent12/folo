//! WebAssembly SIMD128 (`v128`, 4-lane `f32x4`) elementwise transcendental, chunk-loop, and binary kernels.

#![cfg(all(target_arch = "wasm32", target_feature = "simd128"))]

use std::arch::wasm32::*;

use super::simd::define_exp_silu;
use super::simd_log_tanh::define_log_tanh;
use super::{map2_with, mask, max_num, min_num};
use crate::Layout;
use crate::backend::BinaryOp;

macro_rules! wasm_v {
    (ty) => {
        std::arch::wasm32::v128
    };
    (splat $x:expr) => {
        std::arch::wasm32::f32x4_splat($x)
    };
    (isplat $x:expr) => {
        std::arch::wasm32::i32x4_splat($x)
    };
    (add $a:expr, $b:expr) => {
        std::arch::wasm32::f32x4_add($a, $b)
    };
    (sub $a:expr, $b:expr) => {
        std::arch::wasm32::f32x4_sub($a, $b)
    };
    (mul $a:expr, $b:expr) => {
        std::arch::wasm32::f32x4_mul($a, $b)
    };
    (abs $a:expr) => {
        std::arch::wasm32::f32x4_abs($a)
    };
    (sign $a:expr) => {
        std::arch::wasm32::v128_and(std::arch::wasm32::f32x4_splat(-0.0), $a)
    };
    (or_sign $a:expr, $s:expr) => {
        std::arch::wasm32::v128_or($a, $s)
    };
    (max_b $a:expr, $b:expr) => {
        std::arch::wasm32::f32x4_pmax($b, $a)
    };
    (min_b $a:expr, $b:expr) => {
        std::arch::wasm32::f32x4_pmin($b, $a)
    };
    (ge $a:expr, $b:expr) => {
        std::arch::wasm32::f32x4_ge($a, $b)
    };
    (lt $a:expr, $b:expr) => {
        std::arch::wasm32::f32x4_lt($a, $b)
    };
    (eq $a:expr, $b:expr) => {
        std::arch::wasm32::f32x4_eq($a, $b)
    };
    (is_nan $a:expr) => {
        std::arch::wasm32::f32x4_ne($a, $a)
    };
    (select $m:expr, $t:expr, $f:expr) => {
        std::arch::wasm32::v128_bitselect($t, $f, $m)
    };
    (cast_i $a:expr) => {
        $a
    };
    (cast_f $a:expr) => {
        $a
    };
    (iadd $a:expr, $b:expr) => {
        std::arch::wasm32::i32x4_add($a, $b)
    };
    (isub $a:expr, $b:expr) => {
        std::arch::wasm32::i32x4_sub($a, $b)
    };
    (iand $a:expr, $b:expr) => {
        std::arch::wasm32::v128_and($a, $b)
    };
    (ishr $a:expr, $k:literal) => {
        std::arch::wasm32::i32x4_shr($a, $k)
    };
    (ishl $a:expr, $k:literal) => {
        std::arch::wasm32::i32x4_shl($a, $k)
    };
    (itof $a:expr) => {
        std::arch::wasm32::f32x4_convert_i32x4($a)
    };
    (mask_i $m:expr, $val:expr) => {
        std::arch::wasm32::v128_and($m, std::arch::wasm32::i32x4_splat($val))
    };
}

define_exp_silu!(
    wasm_v, [#[inline(always)]],
    exp_clamped4, exp_neg_abs4, recip_1_plus4,
    exp4, sigmoid4, silu4, sigmoid_deriv4, silu_deriv4
);
define_log_tanh!(
    wasm_v, [#[inline(always)]],
    exp_clamped4, exp_neg_abs4, recip_1_plus4,
    ln4, tanh4, tanh_deriv4, softplus4, gelu4, gelu_deriv4
);

// ---------------------------------------------------------------------------
// Shared 2x4-unrolled + 4-wide chunk loops (returning remaining tails)
// ---------------------------------------------------------------------------

macro_rules! wasm_step8_4 {
    ($n:expr, $dp:expr, |$off:ident| $vexpr:expr) => {{
        let (n, dp, mut i) = ($n, $dp, 0usize);
        // SAFETY: caller asserted every input/output slice has length `>= n`; `off + 4 <= n`.
        unsafe {
            while i + 8 <= n {
                let r0 = {
                    let $off = i;
                    $vexpr
                };
                let r1 = {
                    let $off = i + 4;
                    $vexpr
                };
                v128_store(dp.add(i) as *mut v128, r0);
                v128_store(dp.add(i + 4) as *mut v128, r1);
                i += 8;
            }
            if i + 4 <= n {
                let r0 = {
                    let $off = i;
                    $vexpr
                };
                v128_store(dp.add(i) as *mut v128, r0);
                i += 4;
            }
        }
        i
    }};
}

#[inline]
fn run_1_chunks<'a, 'b>(
    x: &'a [f32],
    out: &'b mut [f32],
    op: impl Fn(v128) -> v128,
) -> (&'a [f32], &'b mut [f32]) {
    assert_eq!(x.len(), out.len());
    let i =
        wasm_step8_4!(out.len(), out.as_mut_ptr(), |off| op(v128_load(x.as_ptr().add(off) as *const v128)));
    (&x[i..], &mut out[i..])
}

#[inline]
fn run_2_chunks<'a, 'b, 'c>(
    a: &'a [f32],
    b: &'b [f32],
    out: &'c mut [f32],
    op: impl Fn(v128, v128) -> v128,
) -> (&'a [f32], &'b [f32], &'c mut [f32]) {
    assert!(a.len() == b.len() && a.len() == out.len());
    let (ap, bp) = (a.as_ptr(), b.as_ptr());
    let i = wasm_step8_4!(out.len(), out.as_mut_ptr(), |off| {
        op(v128_load(ap.add(off) as *const v128), v128_load(bp.add(off) as *const v128))
    });
    (&a[i..], &b[i..], &mut out[i..])
}

#[inline]
pub(super) fn run_inplace_chunks(v: &mut [f32], op: impl Fn(v128) -> v128) -> &mut [f32] {
    let n = v.len();
    let dp = v.as_mut_ptr();
    let i = wasm_step8_4!(n, dp, |off| op(v128_load(dp.add(off) as *const v128)));
    &mut v[i..]
}

#[inline]
pub(super) fn run_inplace_2_chunks<'a, 'b>(
    dst: &'a mut [f32],
    src: &'b [f32],
    op: impl Fn(v128, v128) -> v128,
) -> (&'a mut [f32], &'b [f32]) {
    let n = dst.len();
    assert_eq!(n, src.len());
    let (dp, sp) = (dst.as_mut_ptr(), src.as_ptr());
    let i = wasm_step8_4!(n, dp, |off| {
        op(v128_load(dp.add(off) as *const v128), v128_load(sp.add(off) as *const v128))
    });
    (&mut dst[i..], &src[i..])
}

#[inline]
fn pad_tail_1(src: &[f32], dst: &mut [f32], op: impl Fn(v128) -> v128) {
    if !src.is_empty() {
        let (mut pad, n) = ([0f32; 4], src.len());
        pad[..n].copy_from_slice(src);
        // SAFETY: 4-float stack pad.
        unsafe {
            let v = op(v128_load(pad.as_ptr() as *const v128));
            v128_store(pad.as_mut_ptr() as *mut v128, v);
        }
        dst.copy_from_slice(&pad[..n]);
    }
}

#[inline]
fn run_unary_slice(x: &[f32], out: &mut [f32], op: impl Fn(v128) -> v128) {
    let (xt, ot) = run_1_chunks(x, out, &op);
    pad_tail_1(xt, ot, op);
}

#[inline]
fn run_bwd_slice(x: &[f32], g: &[f32], out: &mut [f32], op: impl Fn(v128, v128) -> v128) {
    let (xt, gt, ot) = run_2_chunks(x, g, out, &op);
    if !xt.is_empty() {
        let (mut xp, mut gp) = ([0f32; 4], [0f32; 4]);
        xp[..xt.len()].copy_from_slice(xt);
        gp[..gt.len()].copy_from_slice(gt);
        // SAFETY: 4-float stack pads.
        unsafe {
            let v = op(v128_load(xp.as_ptr() as *const v128), v128_load(gp.as_ptr() as *const v128));
            v128_store(xp.as_mut_ptr() as *mut v128, v);
        }
        ot.copy_from_slice(&xp[..xt.len()]);
    }
}

#[inline]
fn run_bias_inplace(v: &mut [f32], bias: f32, op: impl Fn(v128) -> v128) {
    let b = f32x4_splat(bias);
    let f = |x| op(f32x4_add(x, b));
    let tail = run_inplace_chunks(v, f);
    if !tail.is_empty() {
        let (mut pad, n) = ([0f32; 4], tail.len());
        pad[..n].copy_from_slice(tail);
        // SAFETY: 4-float stack pad.
        unsafe {
            let v = f(v128_load(pad.as_ptr() as *const v128));
            v128_store(pad.as_mut_ptr() as *mut v128, v);
        }
        tail.copy_from_slice(&pad[..n]);
    }
}

macro_rules! wasm_exports {
    (unary: $($u:ident => $uop:ident),*; bwd: $($b:ident, $bc:ident => $d:ident),*; bias: $($bi:ident => $biop:ident),* $(,)?) => {
        $(pub(super) fn $u(x: &[f32], out: &mut [f32]) { run_unary_slice(x, out, $uop); })*
        $(
            pub(super) fn $b(x: &[f32], g: &[f32], out: &mut [f32]) { run_bwd_slice(x, g, out, |xv, gv| f32x4_mul(gv, $d(xv))); }
            pub(super) fn $bc(x: &[f32], g: f32, out: &mut [f32]) {
                let gv = f32x4_splat(g);
                run_unary_slice(x, out, |xv| f32x4_mul(gv, $d(xv)));
            }
        )*
        $(pub(super) fn $bi(v: &mut [f32], bias: f32) { run_bias_inplace(v, bias, $biop); })*
    };
}

wasm_exports!(
    unary:
        exp_slice => exp4, sigmoid_slice => sigmoid4, silu_slice => silu4,
        ln_slice => ln4, tanh_slice => tanh4, softplus_slice => softplus4, gelu_slice => gelu4;
    bwd:
        exp_bwd_slice, exp_bwd_broadcast_g => exp4,
        sigmoid_bwd_slice, sigmoid_bwd_broadcast_g => sigmoid_deriv4,
        silu_bwd_slice, silu_bwd_broadcast_g => silu_deriv4,
        softplus_bwd_slice, softplus_bwd_broadcast_g => sigmoid4,
        tanh_bwd_slice, tanh_bwd_broadcast_g => tanh_deriv4,
        gelu_bwd_slice, gelu_bwd_broadcast_g => gelu_deriv4;
    bias:
        silu_bias_inplace => silu4, sigmoid_bias_inplace => sigmoid4,
        tanh_bias_inplace => tanh4, gelu_bias_inplace => gelu4,
);

pub(super) fn log_bwd_slice(x: &[f32], g: &[f32], out: &mut [f32]) {
    run_bin_vv(x, g, out, |xv, gv| f32x4_div(gv, xv), |xs, gs| gs / xs);
}
pub(super) fn log_bwd_broadcast_g(x: &[f32], g: f32, out: &mut [f32]) {
    run_bin_vs(x, g, out, |xv, gv| f32x4_div(gv, xv), |xs, gs| gs / xs);
}

// ---------------------------------------------------------------------------
// 4-lane exact slice runners and binary ops
// ---------------------------------------------------------------------------

#[inline(always)]
pub(super) fn max4_exact(a: v128, b: v128) -> v128 {
    v128_bitselect(a, b, v128_or(f32x4_gt(a, b), f32x4_ne(b, b)))
}

#[inline(always)]
pub(super) fn min4_exact(a: v128, b: v128) -> v128 {
    v128_bitselect(a, b, v128_or(f32x4_lt(a, b), f32x4_ne(b, b)))
}

#[inline]
pub(super) fn run_unary_exact(
    x: &[f32],
    out: &mut [f32],
    vop: impl Fn(v128) -> v128,
    sop: impl Fn(f32) -> f32,
) {
    let (xt, ot) = run_1_chunks(x, out, vop);
    ot.iter_mut().zip(xt).for_each(|(o, &s)| *o = sop(s));
}

#[inline]
pub(super) fn run_bin_vv(
    a: &[f32],
    b: &[f32],
    out: &mut [f32],
    vop: impl Fn(v128, v128) -> v128,
    sop: impl Fn(f32, f32) -> f32,
) {
    let (at, bt, ot) = run_2_chunks(a, b, out, vop);
    ot.iter_mut().zip(at).zip(bt).for_each(|((o, &av), &bv)| *o = sop(av, bv));
}

#[inline]
pub(super) fn run_bin_vs(
    a: &[f32],
    b: f32,
    out: &mut [f32],
    vop: impl Fn(v128, v128) -> v128,
    sop: impl Fn(f32, f32) -> f32,
) {
    let bv = f32x4_splat(b);
    run_unary_exact(a, out, |av| vop(av, bv), |av| sop(av, b));
}

#[inline]
pub(super) fn run_bin_sv(
    a: f32,
    b: &[f32],
    out: &mut [f32],
    vop: impl Fn(v128, v128) -> v128,
    sop: impl Fn(f32, f32) -> f32,
) {
    let av = f32x4_splat(a);
    run_unary_exact(b, out, |bv| vop(av, bv), |bv| sop(a, bv));
}

/// Dispatch all Wasm SIMD128 binary ops (arithmetic, min/max, comparisons); returns `None` for `Pow`/`Atan2`.
pub(super) fn try_binary_wasm(
    op: BinaryOp,
    a: &[f32],
    la: &Layout,
    b: &[f32],
    lb: &Layout,
) -> Option<Vec<f32>> {
    let one = f32x4_splat(1.0);
    macro_rules! go2 {
        ($vop:expr, $sop:expr) => {{
            let (vop, sop) = ($vop, $sop);
            Some(map2_with(
                a,
                la,
                b,
                lb,
                |x, y, o| run_bin_vv(x, y, o, &vop, &sop),
                |x, y, o| run_bin_vs(x, y, o, &vop, &sop),
                |x, y, o| run_bin_sv(x, y, o, &vop, &sop),
                &sop,
            ))
        }};
    }
    macro_rules! cmp { ($vfn:ident, $op:tt) => { go2!(|x, y| v128_and($vfn(x, y), one), |x, y| mask(x $op y)) }; }
    use BinaryOp::*;
    match op {
        Add => go2!(|x, y| f32x4_add(x, y), |x, y| x + y),
        Sub => go2!(|x, y| f32x4_sub(x, y), |x, y| x - y),
        Mul => go2!(|x, y| f32x4_mul(x, y), |x, y| x * y),
        Div => go2!(|x, y| f32x4_div(x, y), |x, y| x / y),
        Maximum => go2!(max4_exact, max_num),
        Minimum => go2!(min4_exact, min_num),
        Eq => cmp!(f32x4_eq, ==),
        Ne => cmp!(f32x4_ne, !=),
        Gt => cmp!(f32x4_gt, >),
        Ge => cmp!(f32x4_ge, >=),
        Lt => cmp!(f32x4_lt, <),
        Le => cmp!(f32x4_le, <=),
        Pow | Atan2 => None,
    }
}
