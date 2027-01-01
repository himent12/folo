//! Depthwise convs (groups = channels), one pair of planes at a time. `taps.rs` has the AVX2+FMA kernels of the forward
//! and both gradients, over a zero-padded copy of each plane. `wasm.rs` has the Wasm SIMD128 forward. The loops here and
//! in `avx2.rs` visit only taps inside the input: they take the other machines, strides and paddings, and the values
//! that padding would turn into NaN.

#[cfg(target_arch = "x86_64")]
pub(super) mod avx2;
#[cfg(target_arch = "x86_64")]
mod taps;
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod wasm;

#[cfg(any(target_arch = "x86_64", all(target_arch = "wasm32", target_feature = "simd128")))]
use std::cell::RefCell;

use smallvec::SmallVec;

use super::{ChannelEpilogue, ConvGeom, ConvInput};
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

/// For each kernel column, the output columns whose tap is inside the input, and the input column the first of them
/// reads (0 if there are none). Safe for every geometry [`crate::backend::Conv2dParams::output_hw`] accepts.
pub(in super::super) fn precompute_kx_cols(g: &ConvGeom) -> SmallVec<[(usize, std::ops::Range<usize>); 8]> {
    let (sw, pw, dw) = (g.p.stride[1], g.p.padding[1], g.p.dilation[1]);
    (0..g.kw)
        .map(|kx| {
            let cols = valid_cols_u(g.ow, sw, kx * dw, pw, g.w);
            (if cols.is_empty() { 0 } else { cols.start * sw + kx * dw - pw }, cols)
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

/// How many of `total` planes, `outputs` floats of work each, one task takes.
fn planes_per_task(total: usize, outputs: usize) -> usize {
    DW_TASK_OUTPUTS.div_ceil(outputs).min(total.div_ceil(4 * rayon::current_num_threads())).max(1)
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
    let avx2 = crate::cpu::has_avx2_fma();
    #[cfg(target_arch = "x86_64")]
    let bands = if avx2 { taps::Bands::new(g) } else { None };
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    let wasm_plan = if !accumulate { wasm::plan_dw(g) } else { wasm::DwPlan::Fallback };
    let total = g.n * g.o;
    let work = total.saturating_mul(ohw).saturating_mul(khw);
    let per_task = planes_per_task(total, ohw);
    run_dw_tasks(out, ohw, total, work, per_task, &|t, ops| {
        let run_planes = |ops: &mut [f32], pad: &mut Vec<f32>| {
            let _ = &pad;
            #[cfg(target_arch = "x86_64")]
            if let Some(bands) = &bands {
                pad.clear();
                pad.resize(bands.len, 0.0);
            }
            for (p, op) in ops.chunks_mut(ohw).enumerate() {
                let (img, oc) = ((t * per_task + p) / g.o, (t * per_task + p) % g.o);
                let (xp, wk) = (input_plane(x, img, oc / mult, hw), &wt[oc * khw..(oc + 1) * khw]);
                #[cfg(target_arch = "x86_64")]
                if let Some(bands) = &bands
                    && wk.iter().all(|v| v.is_finite())
                {
                    // SAFETY: AVX2+FMA detected.
                    unsafe { bands.forward(xp, wk, op, g, accumulate, epi.map(|e| e.rows_from(oc)), pad) };
                    continue;
                }
                #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
                if !matches!(wasm_plan, wasm::DwPlan::Fallback) && wk.iter().all(|v| v.is_finite()) {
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

/// `Σ gs[k] · xrow[base + k · sw]`. A long row is summed in pieces, so no running sum takes more than 256 products:
/// each further one loses more of its low bits, 4e-5 of a constant row of 32768 with eight sums and 3e-4 with one.
fn dot_row(gs: &[f32], xrow: &[f32], sw: usize, base: usize, avx2: bool) -> f32 {
    // `dot_dispatch` has eight running sums for strides 1 and 2, and one for the others.
    let piece = if sw <= 2 { 8 * 256 } else { 256 };
    if gs.len() <= piece {
        return dot_dispatch(gs, xrow, sw, base, avx2);
    }
    dot_long_row(gs, xrow, sw, base, avx2, piece)
}

/// Apart from [`dot_row`], so that the short rows of every feature map do not pay for the split.
#[cold]
fn dot_long_row(gs: &[f32], xrow: &[f32], sw: usize, base: usize, avx2: bool, piece: usize) -> f32 {
    let pieces = gs.chunks(piece).enumerate();
    pieces.map(|(i, gs)| dot_dispatch(gs, xrow, sw, base + i * piece * sw, avx2)).sum()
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

/// True if [`depthwise_backward_input`] writes every element of `gx`, so it need not be zeroed first.
pub(in super::super) fn depthwise_input_overwrites(g: &ConvGeom) -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        crate::cpu::has_avx2_fma() && taps::InputGrad::new(g).is_some()
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = g;
        false
    }
}

/// The input gradient, written into `gx`, which holds zeros unless [`depthwise_input_overwrites`].
pub(in super::super) fn depthwise_backward_input(gy: &[f32], wt: &[f32], gx: &mut [f32], g: &ConvGeom) {
    let (hw, ohw, khw) = (g.h * g.w, g.ohw(), g.kh * g.kw);
    if g.n == 0 || g.c == 0 || hw == 0 || g.o == 0 || ohw == 0 || khw == 0 {
        // Nothing to add, and `gx` already holds zeros: none of these shapes is overwritten.
        debug_assert!(!depthwise_input_overwrites(g) || gx.is_empty());
        return;
    }
    let mult = g.o / g.c;
    let ([sh, sw], [ph, _], [dh, _]) = (g.p.stride, g.p.padding, g.p.dilation);
    let (kx_cols, avx2, total) = (precompute_kx_cols(g), has_avx2(), g.n * g.c);
    let work = g.n.saturating_mul(g.o).saturating_mul(ohw).saturating_mul(khw);
    let per_task = planes_per_task(total, hw);
    #[cfg(target_arch = "x86_64")]
    let grad = crate::cpu::has_avx2_fma().then(|| taps::InputGrad::new(g)).flatten();
    run_dw_tasks(gx, hw, total, work, per_task, &|t, gxps| {
        let run = |gxps: &mut [f32], pad: &mut Vec<f32>| {
            let _ = &pad;
            #[cfg(target_arch = "x86_64")]
            if let Some(grad) = &grad {
                pad.clear();
                pad.resize(grad.len, 0.0);
            }
            for (p, gxp) in gxps.chunks_mut(hw).enumerate() {
                let (img, ic) = ((t * per_task + p) / g.c, (t * per_task + p) % g.c);
                let gy = &gy[(img * g.o + ic * mult) * ohw..][..mult * ohw];
                let wt = &wt[ic * mult * khw..][..mult * khw];
                #[cfg(target_arch = "x86_64")]
                if let Some(grad) = &grad {
                    // SAFETY: AVX2+FMA detected.
                    if wt.iter().all(|v| v.is_finite()) && unsafe { grad.plane(gy, wt, gxp, g, pad) } {
                        continue;
                    }
                    // Not written yet, or not finite.
                    gxp.fill(0.0);
                }
                for (gp, wk) in gy.chunks_exact(ohw).zip(wt.chunks_exact(khw)) {
                    for oy in 0..g.oh {
                        let grow = &gp[oy * g.ow..(oy + 1) * g.ow];
                        for ky in 0..g.kh {
                            let Some(iy) = dw_iy(oy, sh, ky, dh, ph, g.h) else { continue };
                            let xrow = &mut gxp[iy * g.w..(iy + 1) * g.w];
                            for (kx, (base, r)) in
                                kx_cols.iter().enumerate().filter(|(_, (_, r))| !r.is_empty())
                            {
                                mul_add_dispatch(xrow, &grow[r.clone()], sw, *base, wk[ky * g.kw + kx], avx2);
                            }
                        }
                    }
                }
            }
        };
        #[cfg(target_arch = "x86_64")]
        super::with_tls_scratch(&DW_PAD_TLS, DW_TLS_CAP, |pad| run(gxps, pad));
        #[cfg(not(target_arch = "x86_64"))]
        run(gxps, &mut Vec::new());
    });
}

/// The weight gradient of one pair of channels. Taps outside the input are skipped, not multiplied by zero, so
/// infinities and NaNs reach only the weights that see them, and no geometry needs scratch.
pub(in super::super) struct PlaneWgrad<'a> {
    g: &'a ConvGeom,
    kx_cols: SmallVec<[(usize, std::ops::Range<usize>); 8]>,
    avx2: bool,
    #[cfg(target_arch = "x86_64")]
    k3_avx2: bool,
}

impl<'a> PlaneWgrad<'a> {
    pub(in super::super) fn new(g: &'a ConvGeom) -> Self {
        PlaneWgrad {
            g,
            kx_cols: precompute_kx_cols(g),
            avx2: has_avx2(),
            #[cfg(target_arch = "x86_64")]
            k3_avx2: crate::cpu::has_avx2_fma()
                && (g.kh, g.kw) == (3, 3)
                && g.p.stride[1] == 1
                && g.p.dilation[1] == 1,
        }
    }

    /// Add `Σ gp[oy, ox] · xp[iy, ix]` of every tap to the `[KH, KW]` kernel `gk`.
    pub(in super::super) fn add(&self, xp: &[f32], gp: &[f32], gk: &mut [f32]) {
        let g = self.g;
        #[cfg(target_arch = "x86_64")]
        if self.k3_avx2 {
            // SAFETY: AVX2+FMA detected by `new`.
            let sums = unsafe { avx2::wgrad_k3_avx2(xp, gp, g) };
            return gk.iter_mut().zip(sums).for_each(|(v, s)| *v += s);
        }
        let ([sh, sw], ph, dh) = (g.p.stride, g.p.padding[0], g.p.dilation[0]);
        for ky in 0..g.kh {
            for (kx, (base, cols)) in self.kx_cols.iter().enumerate().filter(|(_, (_, c))| !c.is_empty()) {
                let mut acc = 0f32;
                for oy in 0..g.oh {
                    let Some(iy) = dw_iy(oy, sh, ky, dh, ph, g.h) else { continue };
                    let xrow = &xp[iy * g.w..(iy + 1) * g.w];
                    acc += dot_row(&gp[oy * g.ow..(oy + 1) * g.ow][cols.clone()], xrow, sw, *base, self.avx2);
                }
                gk[ky * g.kw + kx] += acc;
            }
        }
    }
}

pub(in super::super) fn depthwise_backward_weight(x: &[f32], gy: &[f32], gw: &mut [f32], g: &ConvGeom) {
    let (mult, hw, ohw, khw) = (g.o / g.c, g.h * g.w, g.ohw(), g.kh * g.kw);
    if g.n == 0 || g.o == 0 || khw == 0 || ohw == 0 || hw == 0 {
        gw.fill(0.0);
        return;
    }
    let plane = PlaneWgrad::new(g);
    let work = g.n.saturating_mul(g.o).saturating_mul(ohw).saturating_mul(khw);
    let per_task = planes_per_task(g.o, g.n * ohw);
    #[cfg(target_arch = "x86_64")]
    let bands = crate::cpu::has_avx2_fma().then(|| taps::Bands::new(g)).flatten();
    run_dw_tasks(gw, khw, g.o, work, per_task, &|t, gks| {
        let run = |gks: &mut [f32], pad: &mut Vec<f32>| {
            let _ = &pad;
            #[cfg(target_arch = "x86_64")]
            if let Some(bands) = &bands {
                pad.clear();
                pad.resize(bands.len, 0.0);
            }
            for (p, gk) in gks.chunks_mut(khw).enumerate() {
                let oc = t * per_task + p;
                let images = (0..g.n).map(|img| {
                    (&x[(img * g.c + oc / mult) * hw..][..hw], &gy[(img * g.o + oc) * ohw..][..ohw])
                });
                #[cfg(target_arch = "x86_64")]
                if let Some(bands) = &bands {
                    // SAFETY: AVX2+FMA detected.
                    unsafe { bands.weight_grad(images.clone(), gk, g, pad) };
                    // Padding times an infinity is NaN, and no sum with an infinity or a NaN in it is finite.
                    if gk.iter().all(|v| v.is_finite()) {
                        continue;
                    }
                }
                gk.fill(0.0);
                images.for_each(|(xp, gp)| plane.add(xp, gp, gk));
            }
        };
        #[cfg(target_arch = "x86_64")]
        super::with_tls_scratch(&DW_PAD_TLS, DW_TLS_CAP, |pad| run(gks, pad));
        #[cfg(not(target_arch = "x86_64"))]
        run(gks, &mut Vec::new());
    });
}

#[cfg(test)]
mod tests;
