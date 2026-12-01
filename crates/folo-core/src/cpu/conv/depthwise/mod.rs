//! Depthwise convs (groups = channels): direct kernels per output plane, with AVX2+FMA and Wasm SIMD128 fast
//! paths for stride-1 (ring-buffered 3×3 and general stride-1), stride-2 (even/odd deinterleave), and
//! stride-1/stride-2 backward kernels, plus TLS scratch reuse.

#[cfg(target_arch = "x86_64")]
pub(super) mod avx2;
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod wasm;

#[cfg(any(target_arch = "x86_64", all(target_arch = "wasm32", target_feature = "simd128")))]
use std::cell::RefCell;

use smallvec::SmallVec;

use super::{ChannelEpilogue, ConvGeom, ConvInput, valid_cols};
#[cfg(any(target_arch = "x86_64", all(target_arch = "wasm32", target_feature = "simd128")))]
use crate::backend::UnaryOp;
#[cfg(any(target_arch = "x86_64", all(target_arch = "wasm32", target_feature = "simd128")))]
use crate::cpu::gemm::BiasAct;
use crate::cpu::par_chunks;

#[cfg(any(target_arch = "x86_64", all(target_arch = "wasm32", target_feature = "simd128")))]
const DW_SIMD_MAX_PAD: usize = 1 << 22;
#[cfg(any(target_arch = "x86_64", all(target_arch = "wasm32", target_feature = "simd128")))]
const DW_TLS_CAP: usize = 1 << 18;
const DW_TASK_OUTPUTS: usize = 1 << 14;

#[cfg(any(target_arch = "x86_64", all(target_arch = "wasm32", target_feature = "simd128")))]
thread_local! {
    static DW_PAD_TLS: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
}

/// Overflow-checked SIMD depthwise plan shared by AVX2 (`LANES = 8`) and Wasm SIMD128 (`LANES = 4`).
#[cfg(any(target_arch = "x86_64", all(target_arch = "wasm32", target_feature = "simd128")))]
#[derive(Clone, Copy)]
pub(super) enum DwPlan {
    K3S1 { owp: usize, wpd: usize },
    S1 { owp: usize, wpd: usize, pad_len: usize },
    S2 { owp: usize, pairs: usize },
    Fallback,
}

#[cfg(any(target_arch = "x86_64", all(target_arch = "wasm32", target_feature = "simd128")))]
fn plan_dw<const LANES: usize>(g: &ConvGeom) -> DwPlan {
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

/// Overflow-safe vertical input row `oy * sh + ky * dh - ph`, or `None` if outside `0..h`.
#[inline(always)]
pub(in super::super) fn dw_iy(
    oy: usize,
    sh: usize,
    ky: usize,
    dh: usize,
    ph: usize,
    h: usize,
) -> Option<usize> {
    oy.checked_mul(sh)
        .and_then(|v| ky.checked_mul(dh).and_then(|d| v.checked_add(d)))
        .and_then(|v| v.checked_sub(ph))
        .filter(|&iy| iy < h)
}

/// Decode register-fused depthwise epilogue (`None | Silu | Relu`): `(in_reg, act, bias_val)`.
#[cfg(any(target_arch = "x86_64", all(target_arch = "wasm32", target_feature = "simd128")))]
#[inline(always)]
pub(super) fn dw_epi_params(epi: Option<BiasAct<'_>>) -> (bool, Option<UnaryOp>, f32) {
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
#[cfg(any(target_arch = "x86_64", all(target_arch = "wasm32", target_feature = "simd128")))]
#[inline(always)]
pub(super) fn prepare_dw_pad(plan: DwPlan, xp: &[f32], op_len: usize, g: &ConvGeom, pad: &mut Vec<f32>) {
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
                    super::shifted::deinterleave_f32_even_odd(tmp, ev, od);
                }
            }
        }
        DwPlan::Fallback => unreachable!(),
    }
}

/// Update the 3-row ring buffer for `DwPlan::K3S1` at output row `oy` and return the 3 optional input rows.
#[cfg(any(target_arch = "x86_64", all(target_arch = "wasm32", target_feature = "simd128")))]
#[inline(always)]
pub(super) fn fill_k3s1_ring(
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
#[cfg(any(target_arch = "x86_64", all(target_arch = "wasm32", target_feature = "simd128")))]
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
        use $crate::cpu::conv::depthwise::{DwPlan, dw_epi_params, dw_iy, fill_k3s1_ring, prepare_dw_pad};
        let ([sh, _], [ph, _], [dh, dw]) = ($g.p.stride, $g.p.padding, $g.p.dilation);
        let (reg, act, bias) = dw_epi_params($epi);
        let bv: $vty = ($splat)(bias);
        prepare_dw_pad($plan, $xp, $op.len(), $g, $pad);
        match $plan {
            DwPlan::K3S1 { owp, wpd } => {
                let mut loaded = [usize::MAX; 3];
                let wv: [$vty; 9] = std::array::from_fn(|i| ($splat)($wk[i]));
                for oy in 0..$g.oh {
                    let iys = fill_k3s1_ring(oy, wpd, $g, $xp, $pad, &mut loaded);
                    let orow = &mut $op[oy * $g.ow..(oy + 1) * $g.ow];
                    if let [Some(y0), Some(y1), Some(y2)] = iys {
                        let p0 = $pad[(y0 % 3) * wpd..(y0 % 3 + 1) * wpd].as_ptr();
                        let p1 = $pad[(y1 % 3) * wpd..(y1 % 3 + 1) * wpd].as_ptr();
                        let p2 = $pad[(y2 % 3) * wpd..(y2 % 3 + 1) * wpd].as_ptr();
                        let mut x0 = 0;
                        while x0 < owp {
                            let nv = ((owp - x0) / $lanes).min(4);
                            let mut acc: [$vty; 4] = ($init_acc)(orow, x0, nv, $acc_flag);
                            // SAFETY: `x0 + $lanes * nv + 2 <= owp + 2 <= wpd` asserted in `prepare_dw_pad`.
                            unsafe {
                                for (v, a) in acc.iter_mut().enumerate().take(nv) {
                                    let r0 = p0.add(x0 + $lanes * v);
                                    *a = ($fmadd)(wv[0], ($load)(r0), *a);
                                    *a = ($fmadd)(wv[1], ($load)(r0.add(1)), *a);
                                    *a = ($fmadd)(wv[2], ($load)(r0.add(2)), *a);
                                }
                                for (v, a) in acc.iter_mut().enumerate().take(nv) {
                                    let r1 = p1.add(x0 + $lanes * v);
                                    *a = ($fmadd)(wv[3], ($load)(r1), *a);
                                    *a = ($fmadd)(wv[4], ($load)(r1.add(1)), *a);
                                    *a = ($fmadd)(wv[5], ($load)(r1.add(2)), *a);
                                }
                                for (v, a) in acc.iter_mut().enumerate().take(nv) {
                                    let r2 = p2.add(x0 + $lanes * v);
                                    *a = ($fmadd)(wv[6], ($load)(r2), *a);
                                    *a = ($fmadd)(wv[7], ($load)(r2.add(1)), *a);
                                    *a = ($fmadd)(wv[8], ($load)(r2.add(2)), *a);
                                }
                            }
                            dw_simd_plan_body!(@store $lanes, orow, x0, nv, acc, reg, act, bv, $store, $apply_epi);
                            x0 += $lanes * nv;
                        }
                    } else {
                        let mut x0 = 0;
                        while x0 < owp {
                            let nv = ((owp - x0) / $lanes).min(4);
                            let mut acc: [$vty; 4] = ($init_acc)(orow, x0, nv, $acc_flag);
                            for (ky, iy) in iys.into_iter().enumerate() {
                                let Some(iy) = iy else { continue };
                                let p = $pad[(iy % 3) * wpd..(iy % 3 + 1) * wpd].as_ptr();
                                let (w0, w1, w2) = (wv[ky * 3], wv[ky * 3 + 1], wv[ky * 3 + 2]);
                                // SAFETY: `x0 + $lanes * nv + 2 <= owp + 2 <= wpd` asserted in `prepare_dw_pad`.
                                unsafe {
                                    for (v, a) in acc.iter_mut().enumerate().take(nv) {
                                        let r = p.add(x0 + $lanes * v);
                                        *a = ($fmadd)(w0, ($load)(r), *a);
                                        *a = ($fmadd)(w1, ($load)(r.add(1)), *a);
                                        *a = ($fmadd)(w2, ($load)(r.add(2)), *a);
                                    }
                                }
                            }
                            dw_simd_plan_body!(@store $lanes, orow, x0, nv, acc, reg, act, bv, $store, $apply_epi);
                            x0 += $lanes * nv;
                        }
                    }
                }
            }
            DwPlan::S1 { owp, wpd, .. } => {
                for oy in 0..$g.oh {
                    let orow = &mut $op[oy * $g.ow..(oy + 1) * $g.ow];
                    let mut x0 = 0;
                    while x0 < owp {
                        let nv = ((owp - x0) / $lanes).min(4);
                        let mut acc: [$vty; 4] = ($init_acc)(orow, x0, nv, $acc_flag);
                        for ky in 0..$g.kh {
                            let Some(iy) = dw_iy(oy, 1, ky, dh, ph, $g.h) else { continue };
                            let prow = &$pad[iy * wpd..(iy + 1) * wpd];
                            for kx in 0..$g.kw {
                                let wv = ($splat)($wk[ky * $g.kw + kx]);
                                let base = x0 + kx * dw;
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
                        dw_simd_plan_body!(@store $lanes, orow, x0, nv, acc, reg, act, bv, $store, $apply_epi);
                        x0 += $lanes * nv;
                    }
                }
            }
            DwPlan::S2 { owp, pairs } => {
                let row_stride = 2 * pairs;
                for oy in 0..$g.oh {
                    let orow = &mut $op[oy * $g.ow..(oy + 1) * $g.ow];
                    let mut x0 = 0;
                    while x0 < owp {
                        let nv = ((owp - x0) / $lanes).min(4);
                        let mut acc: [$vty; 4] = ($init_acc)(orow, x0, nv, $acc_flag);
                        for ky in 0..$g.kh {
                            let Some(iy) = dw_iy(oy, sh, ky, dh, ph, $g.h) else { continue };
                            let (ev, od) = $pad[iy * row_stride..(iy + 1) * row_stride].split_at(pairs);
                            for kx in 0..$g.kw {
                                let (wv, kxd) = (($splat)($wk[ky * $g.kw + kx]), kx * dw);
                                let (prow, base) = (if kxd & 1 == 0 { ev } else { od }, x0 + (kxd >> 1));
                                assert!(base + $lanes * nv <= pairs);
                                for (v, a) in acc.iter_mut().enumerate().take(nv) {
                                    // SAFETY: `base + $lanes * nv <= pairs` (asserted), inside `prow`.
                                    *a = ($fmadd)(
                                        wv,
                                        unsafe { ($load)(prow.as_ptr().add(base + $lanes * v)) },
                                        *a,
                                    );
                                }
                            }
                        }
                        dw_simd_plan_body!(@store $lanes, orow, x0, nv, acc, reg, act, bv, $store, $apply_epi);
                        x0 += $lanes * nv;
                    }
                }
            }
            DwPlan::Fallback => unreachable!(),
        }
        if let (false, Some(e)) = (reg, $epi) {
            e.apply(0, $op);
        }
    }};
}
#[cfg(any(target_arch = "x86_64", all(target_arch = "wasm32", target_feature = "simd128")))]
pub(super) use dw_simd_plan_body;

/// 8-lane dot product (stride 1 or stride 2 on `b`) matching AVX2/Wasm SIMD reduction order.
#[inline]
fn dot_scalar_strided<const S: usize>(a: &[f32], b: &[f32]) -> f32 {
    let vec_n = a.len().min(b.len() / S) / 8 * 8;
    let mut acc = [0f32; 8];
    for k in (0..vec_n).step_by(8) {
        for lane in 0..8 {
            acc[lane] += a[k + lane] * b[(k + lane) * S];
        }
    }
    let mut s: f32 = (vec_n..a.len()).map(|j| a[j] * b[j * S]).sum();
    acc.into_iter().for_each(|v| s += v);
    s
}

pub(in super::super) fn precompute_kx_cols(g: &ConvGeom) -> SmallVec<[(isize, std::ops::Range<usize>); 8]> {
    let (sw, pw, dw) = (g.p.stride[1] as isize, g.p.padding[1] as isize, g.p.dilation[1] as isize);
    (0..g.kw)
        .map(|kx| {
            let d = kx as isize * dw - pw;
            (d, valid_cols(g.ow, sw, d, g.w as isize))
        })
        .collect()
}

/// Output columns `ox` in `0..ow` with `0 <= ox * sw + tap - pw < w`, using overflow-safe unsigned arithmetic.
#[inline]
fn valid_cols_u(ow: usize, sw: usize, tap: usize, pw: usize, w: usize) -> std::ops::Range<usize> {
    if ow == 0 || w == 0 {
        return 0..0;
    }
    let max_ox_end = (usize::MAX / sw).saturating_add(1);
    let (lo, hi) = if tap >= pw {
        let shift = tap - pw;
        if shift >= w {
            return 0..0;
        }
        (0, (w - shift).div_ceil(sw))
    } else {
        let need = pw - tap;
        (need.div_ceil(sw), need.checked_add(w).map_or(max_ox_end, |lim| lim.div_ceil(sw)))
    };
    let hi = hi.min(max_ox_end).min(ow);
    lo.min(hi)..hi
}

/// One output plane of a depthwise conv: `op += conv(xp, wk)`.
#[inline(always)]
pub(super) fn depthwise_plane(xp: &[f32], wk: &[f32], op: &mut [f32], g: &ConvGeom) {
    let ([sh, sw], [ph, pw], [dh, dw]) = (g.p.stride, g.p.padding, g.p.dilation);
    for oy in 0..g.oh {
        let orow = &mut op[oy * g.ow..(oy + 1) * g.ow];
        for ky in 0..g.kh {
            let Some(iy) = dw_iy(oy, sh, ky, dh, ph, g.h) else { continue };
            let xrow = &xp[iy * g.w..(iy + 1) * g.w];
            for kx in 0..g.kw {
                let wv = wk[ky * g.kw + kx];
                let Some(tap) = kx.checked_mul(dw) else { continue };
                let r = valid_cols_u(g.ow, sw, tap, pw, g.w);
                if r.is_empty() {
                    continue;
                }
                if sw == 1 {
                    let s0 = if tap >= pw { r.start + (tap - pw) } else { r.start - (pw - tap) };
                    orow[r.clone()]
                        .iter_mut()
                        .zip(&xrow[s0..s0 + r.len()])
                        .for_each(|(o, &xv)| *o += wv * xv);
                } else if tap >= pw {
                    let shift = tap - pw;
                    r.for_each(|ox| orow[ox] += wv * xrow[ox * sw + shift]);
                } else {
                    let need = pw - tap;
                    r.for_each(|ox| orow[ox] += wv * xrow[ox * sw - need]);
                }
            }
        }
    }
}

fn run_dw_tasks(
    out: &mut [f32],
    chunk_len: usize,
    total: usize,
    work: usize,
    per_task: usize,
    f: &(impl Fn(usize, &mut [f32]) + Sync),
) {
    if total <= per_task || work < crate::cpu::PAR_MIN {
        f(0, out);
    } else {
        par_chunks(out, per_task * chunk_len, f);
    }
}

#[inline]
fn input_plane<'a>(x: ConvInput<'a>, img: usize, mut ic: usize, hw: usize) -> &'a [f32] {
    for p in x.parts {
        if ic < p.c {
            let start = p.offset + img * p.img_stride + ic * hw;
            return &p.data[start..start + hw];
        }
        ic -= p.c;
    }
    unreachable!("depthwise: input channel out of bounds")
}

pub(in super::super) fn depthwise_forward(
    x: ConvInput<'_>,
    wt: &[f32],
    out: &mut [f32],
    g: &ConvGeom,
    accumulate: bool,
    epi: Option<ChannelEpilogue<'_>>,
) {
    let (mult, hw, ohw, khw) = (g.o / g.c, g.h * g.w, g.ohw(), g.kh * g.kw);
    if g.n == 0 || g.o == 0 || ohw == 0 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    let avx2 = std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma");
    #[cfg(target_arch = "x86_64")]
    let avx2_plan = if avx2 { plan_dw::<8>(g) } else { DwPlan::Fallback };
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    let wasm_plan = if !accumulate { plan_dw::<4>(g) } else { DwPlan::Fallback };
    let total = g.n * g.o;
    let work = total.saturating_mul(ohw).saturating_mul(khw);
    let per_task = DW_TASK_OUTPUTS.div_ceil(ohw).min(total.div_ceil(4 * rayon::current_num_threads())).max(1);
    run_dw_tasks(out, ohw, total, work, per_task, &|t, ops| {
        let run_planes = |ops: &mut [f32], pad: &mut Vec<f32>| {
            let _ = pad;
            for (p, op) in ops.chunks_mut(ohw).enumerate() {
                let (img, oc) = ((t * per_task + p) / g.o, (t * per_task + p) % g.o);
                let (xp, wk) = (input_plane(x, img, oc / mult, hw), &wt[oc * khw..(oc + 1) * khw]);
                #[cfg(target_arch = "x86_64")]
                if !matches!(avx2_plan, DwPlan::Fallback) && wk.iter().all(|v| v.is_finite()) {
                    // SAFETY: AVX2+FMA detected and `avx2_plan` checked padded dimensions.
                    unsafe {
                        avx2::run_avx2_plan(
                            avx2_plan,
                            xp,
                            wk,
                            op,
                            g,
                            accumulate,
                            epi.map(|e| e.rows_from(oc)),
                            pad,
                        )
                    };
                    continue;
                }
                #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
                if !matches!(wasm_plan, DwPlan::Fallback) && wk.iter().all(|v| v.is_finite()) {
                    wasm::run_wasm_plan(wasm_plan, xp, wk, op, g, epi.map(|e| e.rows_from(oc)), pad);
                    continue;
                }
                if !accumulate {
                    op.fill(0.0);
                }
                #[cfg(target_arch = "x86_64")]
                if avx2 {
                    // SAFETY: AVX2+FMA detected above.
                    unsafe { avx2::depthwise_plane_avx2(xp, wk, op, g) };
                } else {
                    depthwise_plane(xp, wk, op, g);
                }
                #[cfg(not(target_arch = "x86_64"))]
                depthwise_plane(xp, wk, op, g);
                if let Some(e) = epi {
                    e.apply(oc, op);
                }
            }
        };
        #[cfg(any(target_arch = "x86_64", all(target_arch = "wasm32", target_feature = "simd128")))]
        super::with_tls_scratch(&DW_PAD_TLS, DW_TLS_CAP, |pad| run_planes(ops, pad));
        #[cfg(not(any(target_arch = "x86_64", all(target_arch = "wasm32", target_feature = "simd128"))))]
        run_planes(ops, &mut Vec::new());
    });
}

#[cfg(test)]
pub(in super::super) fn depthwise_forward_scalar(
    x: ConvInput<'_>,
    wt: &[f32],
    out: &mut [f32],
    g: &ConvGeom,
    accumulate: bool,
    epi: Option<ChannelEpilogue<'_>>,
) {
    let (mult, hw, ohw, khw) = (g.o / g.c, g.h * g.w, g.ohw(), g.kh * g.kw);
    for (plane, op) in out.chunks_mut(ohw).enumerate() {
        let (img, oc) = (plane / g.o, plane % g.o);
        if !accumulate {
            op.fill(0.0);
        }
        depthwise_plane(input_plane(x, img, oc / mult, hw), &wt[oc * khw..(oc + 1) * khw], op, g);
        if let Some(e) = epi {
            e.apply(oc, op);
        }
    }
}

#[inline(always)]
fn has_avx2() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::is_x86_feature_detected!("avx2")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

#[inline(always)]
fn mul_add_dispatch(xrow: &mut [f32], src: &[f32], sw: usize, base: usize, wv: f32, avx2: bool) {
    let _ = avx2;
    if sw == 1 {
        let dst = &mut xrow[base..base + src.len()];
        #[cfg(target_arch = "x86_64")]
        if avx2 && dst.len() >= 8 {
            // SAFETY: AVX2 detected by caller.
            return unsafe { avx2::mul_add_row_avx2(dst, src, wv) };
        }
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        if dst.len() >= 4 {
            return wasm::mul_add_row_wasm(dst, src, wv);
        }
        dst.iter_mut().zip(src).for_each(|(xv, &gv)| *xv += wv * gv);
    } else if sw == 2 {
        #[cfg(target_arch = "x86_64")]
        if avx2 && src.len() >= 8 {
            // SAFETY: AVX2 detected by caller.
            return unsafe { avx2::mul_add_stride2_avx2(&mut xrow[base..], src, wv) };
        }
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        if src.len() >= 4 {
            return wasm::mul_add_stride2_wasm(&mut xrow[base..], src, wv);
        }
        src.iter().enumerate().for_each(|(k, &gv)| xrow[base + k * 2] += wv * gv);
    } else {
        src.iter().enumerate().for_each(|(k, &gv)| xrow[base + k * sw] += wv * gv);
    }
}

#[inline(always)]
fn dot_dispatch(gs: &[f32], xrow: &[f32], sw: usize, base: usize, avx2: bool) -> f32 {
    let _ = avx2;
    if sw == 1 {
        let xs = &xrow[base..base + gs.len()];
        #[cfg(target_arch = "x86_64")]
        if avx2 && gs.len() >= 8 {
            // SAFETY: AVX2 detected by caller.
            return unsafe { avx2::dot_avx2(gs, xs) };
        }
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        if gs.len() >= 8 {
            return wasm::dot_wasm(gs, xs);
        }
        dot_scalar_strided::<1>(gs, xs)
    } else if sw == 2 {
        let xs = &xrow[base..];
        #[cfg(target_arch = "x86_64")]
        if avx2 && gs.len() >= 8 {
            // SAFETY: AVX2 detected by caller.
            return unsafe { avx2::dot_stride2_avx2(gs, xs) };
        }
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        if gs.len() >= 8 {
            return wasm::dot_stride2_wasm(gs, xs);
        }
        dot_scalar_strided::<2>(gs, xs)
    } else {
        gs.iter().enumerate().map(|(k, &gv)| gv * xrow[base + k * sw]).sum()
    }
}

pub(in super::super) fn depthwise_backward_input(gy: &[f32], wt: &[f32], gx: &mut [f32], g: &ConvGeom) {
    let (mult, hw, ohw, khw) = (g.o / g.c, g.h * g.w, g.ohw(), g.kh * g.kw);
    if g.n == 0 || g.c == 0 || hw == 0 || ohw == 0 {
        return;
    }
    let ([sh, sw], [ph, _], [dh, _]) = (g.p.stride, g.p.padding, g.p.dilation);
    let (kx_cols, avx2, total) = (precompute_kx_cols(g), has_avx2(), g.n * g.c);
    let work = g.n.saturating_mul(g.o).saturating_mul(ohw).saturating_mul(khw);
    let per_task = DW_TASK_OUTPUTS.div_ceil(hw).min(total.div_ceil(4 * rayon::current_num_threads())).max(1);
    run_dw_tasks(gx, hw, total, work, per_task, &|t, gxps| {
        for (p, gxp) in gxps.chunks_mut(hw).enumerate() {
            let (img, ic) = ((t * per_task + p) / g.c, (t * per_task + p) % g.c);
            for oc in ic * mult..(ic + 1) * mult {
                let (gp, wk) = (&gy[(img * g.o + oc) * ohw..][..ohw], &wt[oc * khw..(oc + 1) * khw]);
                for oy in 0..g.oh {
                    let grow = &gp[oy * g.ow..(oy + 1) * g.ow];
                    for ky in 0..g.kh {
                        let Some(iy) = dw_iy(oy, sh, ky, dh, ph, g.h) else { continue };
                        let xrow = &mut gxp[iy * g.w..(iy + 1) * g.w];
                        for (kx, (d, r)) in kx_cols.iter().enumerate().filter(|(_, (_, r))| !r.is_empty()) {
                            let base = (r.start as isize * sw as isize + *d) as usize;
                            mul_add_dispatch(xrow, &grow[r.clone()], sw, base, wk[ky * g.kw + kx], avx2);
                        }
                    }
                }
            }
        }
    });
}

pub(in super::super) fn depthwise_backward_weight(x: &[f32], gy: &[f32], gw: &mut [f32], g: &ConvGeom) {
    let (mult, hw, ohw, khw) = (g.o / g.c, g.h * g.w, g.ohw(), g.kh * g.kw);
    if g.n == 0 || g.o == 0 || khw == 0 || ohw == 0 || hw == 0 {
        gw.fill(0.0);
        return;
    }
    let ([sh, sw], [ph, _], [dh, _]) = (g.p.stride, g.p.padding, g.p.dilation);
    let (kx_cols, avx2) = (precompute_kx_cols(g), has_avx2());
    let work = g.n.saturating_mul(g.o).saturating_mul(ohw).saturating_mul(khw);
    let per_task =
        DW_TASK_OUTPUTS.div_ceil(g.n * ohw).min(g.o.div_ceil(4 * rayon::current_num_threads())).max(1);
    run_dw_tasks(gw, khw, g.o, work, per_task, &|t, gks| {
        for (p, gk) in gks.chunks_mut(khw).enumerate() {
            gk.fill(0.0);
            let oc = t * per_task + p;
            let ic = oc / mult;
            for img in 0..g.n {
                let (xp, gp) = (&x[(img * g.c + ic) * hw..][..hw], &gy[(img * g.o + oc) * ohw..][..ohw]);
                for ky in 0..g.kh {
                    for (kx, (d, cols)) in kx_cols.iter().enumerate().filter(|(_, (_, c))| !c.is_empty()) {
                        let base = (cols.start as isize * sw as isize + *d) as usize;
                        let mut acc = 0f32;
                        for oy in 0..g.oh {
                            let Some(iy) = dw_iy(oy, sh, ky, dh, ph, g.h) else { continue };
                            let xrow = &xp[iy * g.w..(iy + 1) * g.w];
                            acc += dot_dispatch(
                                &gp[oy * g.ow..(oy + 1) * g.ow][cols.clone()],
                                xrow,
                                sw,
                                base,
                                avx2,
                            );
                        }
                        gk[ky * g.kw + kx] += acc;
                    }
                }
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Tensor;
    use crate::backend::{Conv2dParams, UnaryOp};
    use crate::cpu::conv::ConvPart;
    use crate::cpu::conv::kernel_tests::geom;
    use crate::cpu::gemm::BiasAct;
    use crate::rng::Rng;

    #[test]
    fn depthwise_k3s1_s2_and_relu_silu_match_scalar() {
        let mut rng = Rng::seed(77);
        for (n, c, hw, k, s, pad, dil) in [
            (1, 8, [17, 19], [3, 3], 1, 1, 1),
            (2, 16, [40, 40], [3, 3], 1, 1, 1),
            (1, 8, [3, 5], [3, 3], 1, 0, 1),
            (1, 8, [33, 35], [3, 3], 2, 1, 1),
            (2, 12, [41, 39], [5, 5], 2, 2, 1),
            (1, 6, [17, 21], [3, 3], 2, 2, 2),
            (1, 8, [25, 27], [5, 5], 1, 2, 1),
        ] {
            let g = geom(
                n,
                c,
                hw,
                c,
                k,
                Conv2dParams { stride: [s, s], padding: [pad, pad], dilation: [dil, dil], groups: c },
            );
            let (x, wt, bias): (Vec<f32>, Vec<f32>, Vec<f32>) = (
                (0..n * c * hw[0] * hw[1]).map(|_| rng.normal()).collect(),
                (0..c * k[0] * k[1]).map(|_| rng.normal() * 0.3).collect(),
                (0..c).map(|_| rng.normal() * 0.2).collect(),
            );
            let part = [ConvPart::contiguous(&x, c, hw[0] * hw[1])];
            let input = ConvInput { parts: &part };
            for act in [None, Some(UnaryOp::Relu), Some(UnaryOp::Silu)] {
                for acc in [false, true] {
                    let init: Vec<f32> = (0..n * c * g.ohw()).map(|_| rng.normal() * 0.5).collect();
                    let (mut got, mut want) = (init.clone(), init);
                    let epi = Some(BiasAct { bias: Some(&bias), act });
                    depthwise_forward(input, &wt, &mut got, &g, acc, epi);
                    depthwise_forward_scalar(input, &wt, &mut want, &g, acc, epi);
                    for (i, (&a, &b)) in got.iter().zip(&want).enumerate() {
                        assert!(
                            (a - b).abs() <= 1e-4 * b.abs().max(1.0),
                            "dw ({n},{c},{hw:?}) k={k:?} s={s} at {i}: {a} vs {b}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn depthwise_s2_backward_grad_check_and_nonfinite_weight() {
        let mut rng = Rng::seed(88);
        let (x, w, b, w5) = (
            Tensor::randn([2, 8, 19, 21], 0.0, 1.0, &mut rng).requires_grad_(),
            Tensor::randn([8, 1, 3, 3], 0.0, 0.4, &mut rng).requires_grad_(),
            Tensor::randn([8], 0.0, 0.2, &mut rng).requires_grad_(),
            Tensor::randn([8, 1, 5, 5], 0.0, 0.3, &mut rng).requires_grad_(),
        );
        crate::testing::grad_check(|xs| xs[0].conv2d(&xs[1], Some(&xs[2]), 2, 1, 1, 8), &[x.clone(), w, b])
            .unwrap();
        crate::testing::grad_check(|xs| xs[0].conv2d(&xs[1], None, 2, 2, 1, 8), &[x, w5]).unwrap();

        let g = geom(
            1,
            2,
            [6, 6],
            2,
            [3, 3],
            Conv2dParams { stride: [2, 2], padding: [1, 1], dilation: [1, 1], groups: 2 },
        );
        let (xdata, mut wt) = (vec![1.0f32; 72], vec![0.5f32; 18]);
        wt[0] = f32::INFINITY;
        let part = [ConvPart::contiguous(&xdata, 2, 36)];
        let (mut got, mut want) = (vec![0.0; 2 * g.ohw()], vec![0.0; 2 * g.ohw()]);
        depthwise_forward(ConvInput { parts: &part }, &wt, &mut got, &g, false, None);
        depthwise_forward_scalar(ConvInput { parts: &part }, &wt, &mut want, &g, false, None);
        got.iter().zip(&want).for_each(|(a, b)| assert_eq!(a.to_bits(), b.to_bits()));

        let p_big = Conv2dParams {
            stride: [1, 1],
            padding: [1usize << (usize::BITS - 2), 0],
            dilation: [1usize << (usize::BITS - 1), 1],
            groups: 2,
        };
        let [oh_b, ow_b] = p_big.output_hw(3, 1, 2, 1).unwrap();
        let g_big = ConvGeom { n: 1, c: 2, h: 3, w: 1, o: 2, kh: 2, kw: 1, oh: oh_b, ow: ow_b, p: p_big };
        let (x_big, wt_big) = (vec![1.0f32; 6], vec![f32::INFINITY, 1.0, 1.0, 1.0]);
        let part_big = [ConvPart::contiguous(&x_big, 2, 3)];
        let mut out_big = vec![0.0; 2 * oh_b * ow_b];
        depthwise_forward(ConvInput { parts: &part_big }, &wt_big, &mut out_big, &g_big, false, None);
        assert_eq!(out_big, vec![0.0; 2 * oh_b * ow_b]);

        #[cfg(target_arch = "x86_64")]
        if std::is_x86_feature_detected!("avx2") {
            let (mut g_s2, mut x_s2) = (vec![0.0f32; 16], vec![0.0f32; 31]);
            (g_s2[0], x_s2[0], g_s2[8], x_s2[16], g_s2[9], x_s2[18]) =
                (1.0, (1u32 << 24) as f32, 1.0, -((1u32 << 24) as f32), 1.0, 0.5);
            // SAFETY: AVX2 detected above.
            let got = unsafe { avx2::dot_stride2_avx2(&g_s2, &x_s2) };
            assert_eq!(got.to_bits(), dot_scalar_strided::<2>(&g_s2, &x_s2).to_bits());
        }
    }
}
