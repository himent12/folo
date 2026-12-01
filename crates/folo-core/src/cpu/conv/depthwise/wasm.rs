//! WebAssembly SIMD128 (`v128`, 4-lane `f32x4`) depthwise convolution kernels: ring-buffered 3×3 stride-1,
//! general stride-1, even/odd deinterleaved stride-2 forward (with in-register bias + ReLU/SiLU fusion),
//! and stride-1 / stride-2 backward helpers.

#![cfg(all(target_arch = "wasm32", target_feature = "simd128"))]

use std::arch::wasm32::*;

use super::{DwPlan, dw_simd_plan_body};
use crate::backend::UnaryOp;
use crate::cpu::conv::ConvGeom;
use crate::cpu::gemm::BiasAct;

/// Dispatch the chosen overwriting Wasm SIMD128 depthwise plan.
#[allow(clippy::too_many_arguments)]
pub(super) fn run_wasm_plan(
    plan: DwPlan,
    xp: &[f32],
    wk: &[f32],
    op: &mut [f32],
    g: &ConvGeom,
    epi: Option<BiasAct<'_>>,
    pad: &mut Vec<f32>,
) {
    let zero = f32x4_splat(0.0);
    dw_simd_plan_body!(
        lanes: 4,
        vec_ty: v128,
        plan: plan, xp: xp, wk: wk, op: op, g: g,
        accumulate: false, epi: epi, pad: pad,
        splat: |v: f32| f32x4_splat(v),
        load: |p: *const f32| v128_load(p as *const v128),
        store: |p: *mut f32, v: v128| v128_store(p as *mut v128, v),
        fmadd: |w, x, a| f32x4_add(a, f32x4_mul(w, x)),
        init_acc: |_orow: &[f32], _x0: usize, _nv: usize, _acc: bool| [zero; 4],
        apply_epi: |a: v128, act: Option<UnaryOp>, bv: v128| {
            let x = f32x4_add(a, bv);
            match act {
                None => x,
                Some(UnaryOp::Silu) => crate::cpu::elementwise::silu4_wasm(x),
                Some(UnaryOp::Relu) => f32x4_pmax(zero, x),
                _ => unreachable!(),
            }
        }
    );
}

/// 8-lane Wasm SIMD128 dot product (`STRIDE = 1` or `2` on `b`), bitwise identical to `dot_scalar_strided`.
#[inline]
fn dot_wasm_strided<const S: usize>(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len();
    if S == 1 {
        assert_eq!(n, b.len());
    } else {
        assert!(n == 0 || (n - 1) * S < b.len(), "dot_stride2_wasm: x slice too short");
    }
    let vec_n = n.min(b.len() / S) / 8 * 8;
    let mut acc = [0f32; 8];
    // SAFETY: `k + 8 <= vec_n <= n` and `S * (k + 8) <= b.len()`.
    unsafe {
        let (mut s0, mut s1) = (f32x4_splat(0.0), f32x4_splat(0.0));
        for k in (0..vec_n).step_by(8) {
            let (ap, bp) = (a.as_ptr().add(k), b.as_ptr().add(S * k));
            let (b0, b1) = if S == 1 {
                (v128_load(bp as *const v128), v128_load(bp.add(4) as *const v128))
            } else {
                (
                    i32x4_shuffle::<0, 2, 4, 6>(
                        v128_load(bp as *const v128),
                        v128_load(bp.add(4) as *const v128),
                    ),
                    i32x4_shuffle::<0, 2, 4, 6>(
                        v128_load(bp.add(8) as *const v128),
                        v128_load(bp.add(12) as *const v128),
                    ),
                )
            };
            s0 = f32x4_add(s0, f32x4_mul(v128_load(ap as *const v128), b0));
            s1 = f32x4_add(s1, f32x4_mul(v128_load(ap.add(4) as *const v128), b1));
        }
        v128_store(acc.as_mut_ptr() as *mut v128, s0);
        v128_store(acc.as_mut_ptr().add(4) as *mut v128, s1);
    }
    let mut s: f32 = (vec_n..n).map(|k| a[k] * b[k * S]).sum();
    acc.into_iter().for_each(|v| s += v);
    s
}

pub(super) fn dot_wasm(a: &[f32], b: &[f32]) -> f32 {
    dot_wasm_strided::<1>(a, b)
}

pub(super) fn dot_stride2_wasm(g: &[f32], x: &[f32]) -> f32 {
    dot_wasm_strided::<2>(g, x)
}

/// 8-wide Wasm SIMD128 row update `dst[i] += wv * src[i]`, bitwise identical to scalar `*d += wv * s`.
pub(super) fn mul_add_row_wasm(dst: &mut [f32], src: &[f32], wv: f32) {
    assert_eq!(dst.len(), src.len());
    let w = f32x4_splat(wv);
    let step4 = |dp: *mut f32, sp: *const f32| unsafe {
        v128_store(
            dp as *mut v128,
            f32x4_add(v128_load(dp as *const v128), f32x4_mul(w, v128_load(sp as *const v128))),
        );
    };
    let ((d8, d_rem), (s8, s_rem)) = (dst.as_chunks_mut::<8>(), src.as_chunks::<8>());
    for (dc, sc) in d8.iter_mut().zip(s8) {
        // SAFETY: `dc` and `sc` are `[f32; 8]`.
        step4(dc.as_mut_ptr(), sc.as_ptr());
        unsafe { step4(dc.as_mut_ptr().add(4), sc.as_ptr().add(4)) };
    }
    let ((d4, d_tail), (s4, s_tail)) = (d_rem.as_chunks_mut::<4>(), s_rem.as_chunks::<4>());
    d4.iter_mut().zip(s4).for_each(|(dc, sc)| step4(dc.as_mut_ptr(), sc.as_ptr()));
    d_tail.iter_mut().zip(s_tail).for_each(|(d, &s)| *d += wv * s);
}

/// 4-wide Wasm SIMD128 stride-2 scatter update `dst[2 * k] += wv * src[k]`, preserving odd elements bit-for-bit.
pub(super) fn mul_add_stride2_wasm(dst: &mut [f32], src: &[f32], wv: f32) {
    let n = src.len();
    assert!(n == 0 || (n - 1) * 2 < dst.len(), "mul_add_stride2_wasm: dst slice too short");
    let vec_n = n.min(dst.len() / 2) / 4 * 4;
    let w = f32x4_splat(wv);
    // SAFETY: `k + 4 <= vec_n <= n` and `2 * (k + 4) <= dst.len()`.
    unsafe {
        for k in (0..vec_n).step_by(4) {
            let p = f32x4_mul(w, v128_load(src.as_ptr().add(k) as *const v128));
            let dptr = dst.as_mut_ptr().add(2 * k);
            let (d0, d1) = (v128_load(dptr as *const v128), v128_load(dptr.add(4) as *const v128));
            let even_up = f32x4_add(i32x4_shuffle::<0, 2, 4, 6>(d0, d1), p);
            let odd = i32x4_shuffle::<1, 3, 5, 7>(d0, d1);
            v128_store(dptr as *mut v128, i32x4_shuffle::<0, 4, 1, 5>(even_up, odd));
            v128_store(dptr.add(4) as *mut v128, i32x4_shuffle::<2, 6, 3, 7>(even_up, odd));
        }
    }
    for (k, &s) in src.iter().enumerate().skip(vec_n) {
        dst[2 * k] += wv * s;
    }
}
