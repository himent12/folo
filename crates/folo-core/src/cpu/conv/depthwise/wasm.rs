//! WebAssembly SIMD128 (`v128`, 4-lane `f32x4`) depthwise convolution kernels: ring-buffered 3×3 stride-1,
//! general stride-1, even/odd deinterleaved stride-2 forward (with in-register bias + ReLU/SiLU fusion),
//! and stride-1 / stride-2 backward helpers.

#![cfg(all(target_arch = "wasm32", target_feature = "simd128"))]

use std::arch::wasm32::*;

use super::{DW_SIMD_MAX_PAD, dw_iy};
use crate::backend::UnaryOp;
use crate::cpu::conv::ConvGeom;
use crate::cpu::conv::shifted::deinterleave_f32_even_odd;
use crate::cpu::gemm::BiasAct;

/// Overflow-checked SIMD128 depthwise plan.
#[derive(Clone, Copy)]
pub(super) enum DwPlan {
    K3S1 { owp: usize, wpd: usize },
    S1 { owp: usize, wpd: usize, pad_len: usize },
    S2 { owp: usize, pairs: usize },
    Fallback,
}

pub(super) fn plan_dw(g: &ConvGeom) -> DwPlan {
    const LANES: usize = 4;
    let (pw, dw) = (g.p.padding[1], g.p.dilation[1]);
    let Some(owp) = g.ow.checked_add(LANES - 1).map(|v| v / LANES * LANES) else {
        return DwPlan::Fallback;
    };
    if g.p.stride == [1, 1] {
        let wpd = dw
            .checked_mul(g.kw.saturating_sub(1))
            .and_then(|v| v.checked_add(owp))
            .and_then(|t| pw.checked_add(g.w).map(|r| t.max(r)));
        if let Some(wpd) = wpd {
            if g.kh == 3 && g.kw == 3 && g.p.dilation == [1, 1] {
                if wpd.checked_mul(3).is_some_and(|n| n <= DW_SIMD_MAX_PAD) {
                    return DwPlan::K3S1 { owp, wpd };
                }
            } else if let Some(pad_len) = g.h.checked_mul(wpd)
                && pad_len <= DW_SIMD_MAX_PAD
            {
                return DwPlan::S1 { owp, wpd, pad_len };
            }
        }
        return DwPlan::Fallback;
    }
    if g.p.stride[1] == 2 {
        let tp = dw.checked_mul(g.kw.saturating_sub(1)).map(|v| v / 2).and_then(|v| v.checked_add(owp));
        let rp = pw.checked_add(g.w).map(|v| v.div_ceil(2));
        if let (Some(tp), Some(rp)) = (tp, rp) {
            let pairs = tp.max(rp);
            if g.h
                .checked_add(1)
                .and_then(|r| r.checked_mul(2))
                .and_then(|r| r.checked_mul(pairs))
                .is_some_and(|n| n <= DW_SIMD_MAX_PAD)
            {
                return DwPlan::S2 { owp, pairs };
            }
        }
    }
    DwPlan::Fallback
}

/// Decode register-fused depthwise epilogue (`None | Silu | Relu`): `(in_reg, act, bias_val)`.
#[inline(always)]
fn dw_epi_params(epi: Option<BiasAct<'_>>) -> (bool, Option<UnaryOp>, f32) {
    let (reg, bias) = match epi {
        Some(e) if matches!(e.act, None | Some(UnaryOp::Silu | UnaryOp::Relu)) => {
            (true, e.bias.map_or(0.0, |b| b[0]))
        }
        _ => (false, 0.0),
    };
    let act = epi.and_then(|e| e.act);
    (reg, act, if act.is_none() && bias == 0.0 { -0.0 } else { bias })
}

/// Prepare the padded/deinterleaved scratch buffer for `plan`.
#[inline(always)]
fn prepare_dw_pad(plan: DwPlan, xp: &[f32], op_len: usize, g: &ConvGeom, pad: &mut Vec<f32>) {
    let (h, w, pw) = (g.h, g.w, g.p.padding[1]);
    pad.clear();
    match plan {
        DwPlan::K3S1 { owp, wpd } => {
            pad.resize(3 * wpd, 0.0);
            assert!(owp + 2 <= wpd && pw + w <= wpd && xp.len() >= h * w && op_len >= g.oh * g.ow);
        }
        DwPlan::S1 { wpd, pad_len, .. } => {
            pad.resize(pad_len, 0.0);
            if w > 0 {
                pad.chunks_exact_mut(wpd)
                    .zip(xp.chunks_exact(w))
                    .for_each(|(p, x)| p[pw..pw + w].copy_from_slice(x));
            }
        }
        DwPlan::S2 { pairs, .. } => {
            let rs = 2 * pairs;
            pad.resize((h + 1) * rs, 0.0);
            let (phases, tmp) = pad.split_at_mut(h * rs);
            if w > 0 {
                for (y, prow) in phases.chunks_exact_mut(rs).enumerate() {
                    tmp[pw..pw + w].copy_from_slice(&xp[y * w..(y + 1) * w]);
                    let (ev, od) = prow.split_at_mut(pairs);
                    deinterleave_f32_even_odd(tmp, ev, od);
                }
            }
        }
        DwPlan::Fallback => unreachable!(),
    }
}

/// Update the 3-row ring buffer for `DwPlan::K3S1` at output row `oy` and return the 3 optional input rows.
#[inline(always)]
fn fill_k3s1_ring(
    oy: usize,
    wpd: usize,
    g: &ConvGeom,
    xp: &[f32],
    pad: &mut [f32],
    loaded: &mut [usize; 3],
) -> [Option<usize>; 3] {
    let (h, w, [ph, pw]) = (g.h, g.w, g.p.padding);
    let iys = [0, 1, 2].map(|ky| dw_iy(oy, 1, ky, 1, ph, h));
    if w > 0 {
        for iy in iys.into_iter().flatten() {
            let slot = iy % 3;
            if loaded[slot] != iy {
                pad[slot * wpd + pw..slot * wpd + pw + w].copy_from_slice(&xp[iy * w..(iy + 1) * w]);
                loaded[slot] = iy;
            }
        }
    }
    iys
}

/// Shared body for SIMD depthwise forward plans (`K3S1`, `S1`, `S2`) parameterized by SIMD lane width and ops.
macro_rules! dw_simd_plan_body {
    (@store $lanes:expr, $orow:expr, $x0:expr, $nv:expr, $acc:expr, $reg:expr, $act:expr, $bv:expr, $store:expr, $apply_epi:expr) => {{
        let ow = $orow.len();
        for (v, &a) in $acc.iter().enumerate().take($nv) {
            let c = $x0 + $lanes * v;
            let r = if $reg { ($apply_epi)(a, $act, $bv) } else { a };
            if c + $lanes <= ow {
                // SAFETY: columns `c..c + $lanes` lie inside `orow`.
                unsafe { ($store)($orow.as_mut_ptr().add(c), r) };
            } else if c < ow {
                let mut tmp = [0f32; $lanes];
                // SAFETY: `tmp` holds `$lanes` floats.
                unsafe { ($store)(tmp.as_mut_ptr(), r) };
                $orow[c..].copy_from_slice(&tmp[..ow - c]);
            }
        }
    }};
    (
        lanes: $lanes:expr, vec_ty: $vty:ty,
        plan: $plan:expr, xp: $xp:expr, wk: $wk:expr, op: $op:expr, g: $g:expr,
        accumulate: $acc_flag:expr, epi: $epi:expr, pad: $pad:expr,
        splat: $splat:expr, load: $load:expr, store: $store:expr, fmadd: $fmadd:expr,
        init_acc: $init_acc:expr, apply_epi: $apply_epi:expr
    ) => {{
        let ([sh, _], [ph, _], [dh, dw]) = ($g.p.stride, $g.p.padding, $g.p.dilation);
        let (reg, act, bias) = dw_epi_params($epi);
        let bv: $vty = ($splat)(bias);
        prepare_dw_pad($plan, $xp, $op.len(), $g, $pad);
        macro_rules! for_row_blocks {
            ($orow:expr, $owp:expr, |$x0:ident, $nv:ident, $acc:ident| $body:block) => {{
                let mut $x0 = 0;
                while $x0 < $owp {
                    let $nv = (($owp - $x0) / $lanes).min(4);
                    let mut $acc: [$vty; 4] = ($init_acc)($orow, $x0, $nv, $acc_flag);
                    $body
                    dw_simd_plan_body!(@store $lanes, $orow, $x0, $nv, $acc, reg, act, bv, $store, $apply_epi);
                    $x0 += $lanes * $nv;
                }
            }};
        }
        match $plan {
            DwPlan::K3S1 { owp, wpd } => {
                let mut loaded = [usize::MAX; 3];
                let wv: [$vty; 9] = std::array::from_fn(|i| ($splat)($wk[i]));
                for oy in 0..$g.oh {
                    let iys = fill_k3s1_ring(oy, wpd, $g, $xp, $pad, &mut loaded);
                    let orow = &mut $op[oy * $g.ow..(oy + 1) * $g.ow];
                    macro_rules! k3_row {
                        ($p:expr, $k:expr, $acc:ident, $x0:expr, $nv:expr) => {
                            let (w0, w1, w2) = (wv[$k * 3], wv[$k * 3 + 1], wv[$k * 3 + 2]);
                            // SAFETY: `x0 + $lanes * nv + 2 <= owp + 2 <= wpd` asserted in `prepare_dw_pad`.
                            unsafe {
                                for (v, a) in $acc.iter_mut().enumerate().take($nv) {
                                    let r = $p.add($x0 + $lanes * v);
                                    *a = ($fmadd)(w0, ($load)(r), *a);
                                    *a = ($fmadd)(w1, ($load)(r.add(1)), *a);
                                    *a = ($fmadd)(w2, ($load)(r.add(2)), *a);
                                }
                            }
                        };
                    }
                    if let [Some(y0), Some(y1), Some(y2)] = iys {
                        let [p0, p1, p2] = [y0, y1, y2].map(|y| $pad[(y % 3) * wpd..].as_ptr());
                        for_row_blocks!(orow, owp, |x0, nv, acc| {
                            k3_row!(p0, 0, acc, x0, nv);
                            k3_row!(p1, 1, acc, x0, nv);
                            k3_row!(p2, 2, acc, x0, nv);
                        });
                    } else {
                        for_row_blocks!(orow, owp, |x0, nv, acc| {
                            for (ky, iy) in iys.into_iter().enumerate() {
                                if let Some(iy) = iy {
                                    k3_row!($pad[(iy % 3) * wpd..].as_ptr(), ky, acc, x0, nv);
                                }
                            }
                        });
                    }
                }
            }
            DwPlan::S1 { owp, wpd, .. } | DwPlan::S2 { owp, pairs: wpd } => {
                let is_s2 = matches!($plan, DwPlan::S2 { .. });
                let (stride_h, row_stride) = if is_s2 { (sh, 2 * wpd) } else { (1, wpd) };
                for oy in 0..$g.oh {
                    let orow = &mut $op[oy * $g.ow..(oy + 1) * $g.ow];
                    for_row_blocks!(orow, owp, |x0, nv, acc| {
                        for ky in 0..$g.kh {
                            let Some(iy) = dw_iy(oy, stride_h, ky, dh, ph, $g.h) else { continue };
                            let row = &$pad[iy * row_stride..(iy + 1) * row_stride];
                            for kx in 0..$g.kw {
                                let (wv, kxd) = (($splat)($wk[ky * $g.kw + kx]), kx * dw);
                                let (prow, base) = if is_s2 {
                                    let (ev, od) = row.split_at(wpd);
                                    (if kxd & 1 == 0 { ev } else { od }, x0 + (kxd >> 1))
                                } else {
                                    (row, x0 + kxd)
                                };
                                assert!(base + $lanes * nv <= wpd);
                                for (v, a) in acc.iter_mut().enumerate().take(nv) {
                                    // SAFETY: `base + $lanes * nv <= wpd` (asserted), inside `prow`.
                                    *a = ($fmadd)(
                                        wv,
                                        unsafe { ($load)(prow.as_ptr().add(base + $lanes * v)) },
                                        *a,
                                    );
                                }
                            }
                        }
                    });
                }
            }
            DwPlan::Fallback => unreachable!(),
        }
        if let (false, Some(e)) = (reg, $epi) {
            e.apply(0, $op);
        }
    }};
}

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
    let n = dst.len();
    assert_eq!(n, src.len());
    let (w, dp, sp) = (f32x4_splat(wv), dst.as_mut_ptr(), src.as_ptr());
    // SAFETY: `off + 4 <= n`, lengths asserted above.
    let done = unsafe {
        crate::cpu::simd_step_2x!(n, 4, |off| {
            let p = dp.add(off) as *mut v128;
            v128_store(
                p,
                f32x4_add(v128_load(p as *const v128), f32x4_mul(w, v128_load(sp.add(off) as *const v128))),
            );
        })
    };
    dst[done..].iter_mut().zip(&src[done..]).for_each(|(d, &s)| *d += wv * s);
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
