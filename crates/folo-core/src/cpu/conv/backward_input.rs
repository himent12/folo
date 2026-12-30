//! The input gradient: at stride 1 the forward conv of the output gradient with the flipped, channel-swapped
//! kernel; at stride 2 one dense GEMM per stride phase ([`backward_input_phases`]); pointwise convs as `Wᵀ · gy`;
//! the rest through an unfolded gradient and col2im.

use smallvec::SmallVec;

#[cfg(target_arch = "x86_64")]
use super::depthwise::avx2::{add_row_avx2, add_stride2_avx2};
use super::depthwise::{depthwise_backward_input, depthwise_input_overwrites, dw_iy, precompute_kx_cols};
use super::{ConvGeom, conv2d_forward, for_each_image, scratch_limit};
use crate::backend::Conv2dParams;
use crate::cpu::elementwise::SendPtr;
use crate::cpu::gemm::{ColumnMap, MR, NR, RowPtrs, Strided, gemm_ex, gemm_rows, with_scratch};
#[cfg(target_arch = "x86_64")]
use crate::cpu::has_avx2;
use crate::cpu::{run_par, run_par_chunks};

/// The gradient is itself a stride-1 conv the forward kernels take: dense, or depthwise with one output per input.
pub(super) fn transposed_dx(g: &ConvGeom) -> bool {
    (!g.is_depthwise() || g.o == g.c)
        && g.p.stride == [1, 1]
        && g.p.dilation[0] * (g.kh - 1) >= g.p.padding[0]
        && g.p.dilation[1] * (g.kw - 1) >= g.p.padding[1]
}

/// The input positions of one axis with residue `at` modulo the stride `s`. Position `s * r + at`, `r < len`, gets
/// its gradient from output position `r + shift` through kernel tap `tap`, for every `(tap, shift)` in `taps`.
pub(super) struct Phase {
    pub(super) at: usize,
    pub(super) len: usize,
    pub(super) taps: SmallVec<[(usize, isize); 4]>,
}

/// The phases of an axis of `n` inputs and `n_out` outputs, and the zeros its shifts read before and after the
/// output gradient. `None` if a shift does not fit an `isize`.
pub(super) fn axis_phases(g: &ConvGeom, axis: usize) -> Option<(SmallVec<[Phase; 2]>, [usize; 2])> {
    let (n, k, s) = ([g.h, g.w][axis], [g.kh, g.kw][axis], g.p.stride[axis]);
    let n_out = isize::try_from([g.oh, g.ow][axis]).ok()?;
    let (step, p) = (isize::try_from(s).ok()?, isize::try_from(g.p.padding[axis]).ok()?);
    let mut pad = [0isize; 2];
    let mut phases = SmallVec::new();
    for at in 0..s.min(n) {
        let len = (n - at).div_ceil(s);
        let mut taps = SmallVec::new();
        for tap in 0..k {
            let offset = isize::try_from(tap.checked_mul(g.p.dilation[axis])?).ok()?;
            let first = p.checked_add_unsigned(at)?.checked_sub(offset)?;
            if first.rem_euclid(step) == 0 {
                let q = first.div_euclid(step);
                let after = q.checked_add_unsigned(len)?.checked_sub(n_out)?;
                pad = [pad[0].max(q.checked_neg()?), pad[1].max(after)];
                taps.push((tap, q));
            }
        }
        phases.push(Phase { at, len, taps });
    }
    Some((phases, pad.map(|v| v as usize)))
}

/// True if [`backward_input_phases`] takes `g` (with finite weights). Strides 1 and 2 only: with more phases each GEMM
/// gets too small.
pub(super) fn uses_phases(g: &ConvGeom) -> bool {
    let small = |s: usize| s == 1 || s == 2;
    if g.is_depthwise() || g.is_pointwise() || !g.p.stride.into_iter().all(small) || transposed_dx(g) {
        return false;
    }
    // Extreme dilations pad far more than there is to read.
    let padded = |axis: usize, n_out: usize| {
        let (_, [before, after]) = axis_phases(g, axis)?;
        n_out.checked_add(before)?.checked_add(after)
    };
    let plane = padded(0, g.oh).zip(padded(1, g.ow)).and_then(|(h, w)| h.checked_mul(w));
    plane.is_some_and(|plane| plane <= scratch_limit(g))
}

/// True if [`conv2d_backward_input`] writes every element of `gx`, so it need not be zeroed first.
pub(crate) fn backward_input_overwrites(g: &ConvGeom) -> bool {
    transposed_dx(g) || uses_phases(g) || (g.is_depthwise() && depthwise_input_overwrites(g))
}

/// Gradient with respect to the input, written into `gx` (`[N, C, H, W]`, zeroed unless
/// [`backward_input_overwrites`]).
pub(crate) fn conv2d_backward_input(gy: &[f32], wt: &[f32], gx: &mut [f32], g: &ConvGeom) {
    if g.is_depthwise() && !transposed_dx(g) {
        return depthwise_backward_input(gy, wt, gx, g);
    }
    let (cg, og, groups, hw) = (g.cg(), g.og(), g.p.groups, g.h * g.w);
    if g.is_pointwise() && !g.is_depthwise() {
        for_each_image(gx, g.c * hw, g.n, 0, |img, gx_img, threads| {
            for grp in 0..groups {
                let a = Strided::lhs(wt, grp * og * cg, 1, cg);
                let b = Strided::rhs(gy, (img * g.o + grp * og) * hw, hw, 1);
                gemm_ex(
                    cg,
                    hw,
                    og,
                    &a,
                    &b,
                    &mut gx_img[grp * cg * hw..(grp + 1) * cg * hw],
                    hw,
                    false,
                    threads,
                    None,
                );
            }
        });
        return;
    }
    if uses_phases(g) {
        if wt.iter().all(|v| v.is_finite()) {
            return backward_input_phases(gy, wt, gx, g);
        }
        // The padding would turn an infinite weight into NaN at the border; col2im adds to `gx` and pads nothing.
        gx.fill(0.0);
    }
    if !transposed_dx(g) {
        return backward_input_col2im(gy, wt, gx, g);
    }
    let khw = g.kh * g.kw;
    let mut flipped = crate::cpu::alloc_uninit(g.c * og * khw);
    let block = |(b, dst): (usize, &mut [f32])| {
        let rows = dst.len() / (og * khw);
        for oi in 0..og {
            for r in 0..rows {
                let (grp, ci) = ((b * 8 + r) / cg, (b * 8 + r) % cg);
                let src = &wt[((grp * og + oi) * cg + ci) * khw..][..khw];
                dst[(r * og + oi) * khw..][..khw]
                    .iter_mut()
                    .enumerate()
                    .for_each(|(t, v)| *v = src[khw - 1 - t]);
            }
        }
    };
    let flen = flipped.len();
    run_par_chunks(&mut flipped, 8 * og * khw, flen >= crate::cpu::PAR_MIN, |i, c| block((i, c)));
    let [dh, dw] = g.p.dilation;
    let tg = ConvGeom {
        n: g.n,
        c: g.o,
        h: g.oh,
        w: g.ow,
        o: g.c,
        kh: g.kh,
        kw: g.kw,
        oh: g.h,
        ow: g.w,
        p: Conv2dParams {
            stride: [1, 1],
            padding: [dh * (g.kh - 1) - g.p.padding[0], dw * (g.kw - 1) - g.p.padding[1]],
            dilation: [dh, dw],
            groups,
        },
    };
    conv2d_forward(gy, &flipped, gx, &tg, false, None);
    crate::cpu::recycle(flipped);
}

/// Floats of padded gradient and results a band of rows may touch (256 KiB: it stays in L2).
const BAND_FLOATS: usize = 1 << 16;
/// Smallest amount of work (flops) worth a task of its own.
const TASK_FLOPS: usize = 1 << 20;

/// Rows per band of `rows` rows of `wq` columns: from `least` to `most`, the fewest that pad the micro-kernel's
/// `NR`-wide tiles hardly more than one band of all rows would.
fn band_rows(rows: usize, wq: usize, least: usize, most: usize) -> usize {
    let (most, least) = (most.clamp(1, rows), least.clamp(1, most.clamp(1, rows)));
    let tiles = |band: usize| rows / band * (band * wq).div_ceil(NR) + (rows % band * wq).div_ceil(NR);
    let few = (rows * wq).div_ceil(NR) * 17 / 16;
    (least..=most)
        .find(|&band| tiles(band) <= few)
        .or_else(|| (least.div_ceil(2)..=most).rev().min_by_key(|&band| tiles(band)))
        .unwrap_or(most)
}

/// The input gradient at strides 1 and 2 without col2im. Inputs whose row and column have the same residues modulo
/// the stride all see the same kernel taps, so each such phase of `gx` is a dense product: `gx_phase[ci, (r, t)] =
/// Σ w[oi, ci, ky, kx] · gy[oi, r + shift(ky), t + shift(kx)]`, over rows of the zero-padded output gradient read in
/// place. It runs in bands of rows that stay in L2, whose phases are interleaved into `gx` as soon as they are done.
fn backward_input_phases(gy: &[f32], wt: &[f32], gx: &mut [f32], g: &ConvGeom) {
    let (cg, og, hw, khw, ohw) = (g.cg(), g.og(), g.h * g.w, g.kh * g.kw, g.ohw());
    let [(ys, [top, bottom]), (xs, [left, right])] =
        [0, 1].map(|axis| axis_phases(g, axis).expect("checked by uses_phases"));
    let (hq, wq) = (top + g.oh + bottom, left + g.ow + right);
    // An odd number of cache lines between planes, so that their rows do not alias in L1.
    let pitch = ((hq * wq).div_ceil(NR) | 1) * NR;

    // Each phase's weights as `[C][O/groups * taps]`, all groups of one phase after the other.
    let mut weights = crate::cpu::alloc_uninit(g.c * og * khw);
    let mut starts: SmallVec<[usize; 4]> = SmallVec::new();
    let mut start = 0;
    for (y, x) in ys.iter().flat_map(|y| xs.iter().map(move |x| (y, x))) {
        let taps = y.taps.len() * x.taps.len();
        let row = og * taps;
        starts.push(start);
        if taps > 0 {
            let dst = &mut weights[start..start + g.c * row];
            let par = dst.len() >= crate::cpu::PAR_MIN;
            run_par_chunks(dst, row, par, |ic, dst| {
                let (grp, ci) = (ic / cg, ic % cg);
                for (oi, dst) in dst.chunks_exact_mut(taps).enumerate() {
                    let src = &wt[((grp * og + oi) * cg + ci) * khw..][..khw];
                    let ky_kx = y.taps.iter().flat_map(|t| x.taps.iter().map(move |u| t.0 * g.kw + u.0));
                    dst.iter_mut().zip(ky_kx).for_each(|(v, t)| *v = src[t]);
                }
            });
        }
        start += g.c * row;
    }

    let flops = 2usize.saturating_mul(g.o * ohw).saturating_mul(g.kdim());
    let (rows, width) = (ys[0].len, xs[0].len);
    let cached = (BAND_FLOATS / ((og + xs.len() * cg) * wq)).clamp(1, rows);
    for_each_image(gx, g.c * hw, g.n, og * pitch, |img, gx_img, threads| {
        let par = threads > 1 && flops >= crate::cpu::gemm::PAR_FLOPS;
        // Cut rows into bands first, then channels when that leaves too few tasks for the threads.
        let want = if par { (4 * threads).min(flops / g.p.groups / TASK_FLOPS).max(1) } else { 1 };
        let band = band_rows(rows, wq, rows.div_ceil(want), cached);
        let bands = rows.div_ceil(band);
        let mc = cg.div_ceil(want.div_ceil(bands)).next_multiple_of(MR).min(cg);
        let tiles = cg.div_ceil(mc);
        let mut padded = crate::cpu::alloc_uninit(og * pitch + wq + NR);
        let gptr = SendPtr(gx_img.as_mut_ptr());
        for grp in 0..g.p.groups {
            let planes = &gy[(img * g.o + grp * og) * ohw..][..og * ohw];
            padded[og * pitch..].fill(0.0);
            run_par_chunks(
                &mut padded[..og * pitch],
                pitch,
                par && og * pitch >= crate::cpu::PAR_MIN,
                |oi, dst| {
                    dst[..top * wq].fill(0.0);
                    let body = dst[top * wq..].chunks_exact_mut(wq);
                    for (dst, src) in body.zip(planes[oi * ohw..][..ohw].chunks_exact(g.ow)) {
                        dst[..left].fill(0.0);
                        dst[left..left + g.ow].copy_from_slice(src);
                        dst[left + g.ow..].fill(0.0);
                    }
                    dst[(top + g.oh) * wq..].fill(0.0);
                },
            );
            let padded = &padded[..];
            run_par(bands * tiles, par, |t| {
                let gptr = &gptr;
                let (r0, c0) = (t / tiles * band, t % tiles * mc);
                let m = mc.min(cg - c0);
                let mut ptrs: Vec<*const f32> = Vec::with_capacity(g.kdim() / cg * og);
                with_scratch(xs.len() * m * band * width, |tmp| {
                    for (yi, y) in ys.iter().enumerate() {
                        let n = band.min(y.len.saturating_sub(r0));
                        if n == 0 {
                            continue;
                        }
                        for ((xi, x), out) in xs.iter().enumerate().zip(tmp.chunks_mut(m * band * width)) {
                            ptrs.clear();
                            let mut last = 0;
                            for oi in 0..og {
                                for &(_, sy) in &y.taps {
                                    let row = oi * pitch + ((top + r0) as isize + sy) as usize * wq;
                                    ptrs.extend(x.taps.iter().map(|&(_, sx)| {
                                        let at = row + (left as isize + sx) as usize;
                                        last = last.max(at);
                                        &raw const padded[at]
                                    }));
                                }
                            }
                            let k = ptrs.len();
                            let a = starts[yi * xs.len() + xi] + (grp * cg + c0) * k;
                            // The GEMM reads `n` rows of `wq` floats from every pointer: the shifts keep them inside
                            // the padded plane but for the columns past the last one, which the slack covers.
                            assert!(
                                last + n * wq <= padded.len(),
                                "conv input gradient: rows past the padding"
                            );
                            let b = RowPtrs { rows: &ptrs, n: n * wq, pack: false };
                            let map = ColumnMap { wp: wq, ow: x.len };
                            let out = &mut out[..m * n * x.len];
                            gemm_rows(m, k, &Strided::lhs(&weights, a, k, 1), &b, out, map, 1, None);
                        }
                        for ci in 0..m {
                            for r in 0..n {
                                let iy = g.p.stride[0] * (r0 + r) + y.at;
                                // SAFETY: row `iy` of channel `c0 + ci` belongs to this task alone.
                                let dst = unsafe {
                                    let at = ((grp * cg + c0 + ci) * g.h + iy) * g.w;
                                    std::slice::from_raw_parts_mut(gptr.0.add(at), g.w)
                                };
                                let src = |xi: usize| {
                                    let len = xs[xi].len;
                                    &tmp[xi * m * band * width + (ci * n + r) * len..][..len]
                                };
                                if xs.len() == 1 {
                                    dst.copy_from_slice(src(0));
                                } else {
                                    interleave(src(0), src(1), dst);
                                }
                            }
                        }
                    }
                });
            });
        }
        crate::cpu::recycle(padded);
    });
    crate::cpu::recycle(weights);
}

/// `dst = [even[0], odd[0], even[1], odd[1], ...]`, where `even` may have one element more.
pub(super) fn interleave(even: &[f32], odd: &[f32], dst: &mut [f32]) {
    let n = odd.len();
    assert!(even.len() == dst.len().div_ceil(2) && n == dst.len() / 2, "interleave: bad lengths");
    #[cfg(target_arch = "x86_64")]
    let done = if n >= 8 && has_avx2() {
        // SAFETY: AVX2 detected, lengths checked above.
        unsafe { interleave_avx2(even, odd, dst) }
    } else {
        0
    };
    #[cfg(not(target_arch = "x86_64"))]
    let done = 0;
    let (pairs, last) = dst.as_chunks_mut::<2>();
    for (d, (&e, &o)) in pairs[done..].iter_mut().zip(even[done..].iter().zip(&odd[done..])) {
        *d = [e, o];
    }
    if let (Some(d), Some(&e)) = (last.first_mut(), even.last()) {
        *d = e;
    }
}

/// [`interleave`] for the leading whole vectors of `odd`: returns how many pairs it wrote.
///
/// # Safety
/// The CPU supports AVX2, `even` is as long as `odd` or longer, and `dst` holds both.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn interleave_avx2(even: &[f32], odd: &[f32], dst: &mut [f32]) -> usize {
    use std::arch::x86_64::*;
    let whole = odd.len() / 8 * 8;
    for i in (0..whole).step_by(8) {
        // SAFETY: `i + 8 <= odd.len() <= even.len()` and `2 * (i + 8) <= dst.len()`.
        unsafe {
            let (e, o) = (_mm256_loadu_ps(even.as_ptr().add(i)), _mm256_loadu_ps(odd.as_ptr().add(i)));
            let (lo, hi) = (_mm256_unpacklo_ps(e, o), _mm256_unpackhi_ps(e, o));
            let d = dst.as_mut_ptr().add(2 * i);
            _mm256_storeu_ps(d, _mm256_permute2f128_ps::<0x20>(lo, hi));
            _mm256_storeu_ps(d.add(8), _mm256_permute2f128_ps::<0x31>(lo, hi));
        }
    }
    whole
}

fn backward_input_col2im(gy: &[f32], wt: &[f32], gx: &mut [f32], g: &ConvGeom) {
    let (cg, og, kdim, ohw, hw) = (g.cg(), g.og(), g.kdim(), g.ohw(), g.h * g.w);
    for_each_image(gx, g.c * hw, g.n, kdim * ohw, |img, gx_img, threads| {
        let mut col = crate::cpu::alloc_uninit(kdim * ohw);
        for grp in 0..g.p.groups {
            let a = Strided::lhs(wt, grp * og * kdim, 1, kdim);
            let b = Strided::rhs(gy, (img * g.o + grp * og) * ohw, ohw, 1);
            gemm_ex(kdim, ohw, og, &a, &b, &mut col, ohw, false, threads, None);
            col2im(&col, &mut gx_img[grp * cg * hw..(grp + 1) * cg * hw], g, threads > 1);
        }
        crate::cpu::recycle(col);
    });
}

fn col2im(col: &[f32], gx: &mut [f32], g: &ConvGeom, parallel: bool) {
    let (khw, ohw, hw) = (g.kh * g.kw, g.ohw(), g.h * g.w);
    if hw == 0 || ohw == 0 || g.cg() == 0 {
        return;
    }
    let ([sh, sw], [ph, _], [dh, _]) = (g.p.stride, g.p.padding, g.p.dilation);
    let kx_cols = precompute_kx_cols(g);
    #[cfg(target_arch = "x86_64")]
    let avx2 = has_avx2();
    let plane = |(ci, gxp): (usize, &mut [f32])| {
        for r in 0..khw {
            let (ky, (base, cols)) = (r / g.kw, &kx_cols[r % g.kw]);
            let base = *base;
            if cols.is_empty() {
                continue;
            }
            let crow = &col[(ci * khw + r) * ohw..(ci * khw + r + 1) * ohw];
            for oy in 0..g.oh {
                let Some(iy) = dw_iy(oy, sh, ky, dh, ph, g.h) else { continue };
                let dst = &mut gxp[iy * g.w..(iy + 1) * g.w];
                let sslice = &crow[oy * g.ow..(oy + 1) * g.ow][cols.clone()];
                if sw == 1 {
                    let dslice = &mut dst[base..base + cols.len()];
                    #[cfg(target_arch = "x86_64")]
                    if avx2 && dslice.len() >= 8 {
                        // SAFETY: AVX2 detected above.
                        unsafe { add_row_avx2(dslice, sslice) };
                        continue;
                    }
                    dslice.iter_mut().zip(sslice).for_each(|(dv, &sv)| *dv += sv);
                } else if sw == 2 {
                    #[cfg(target_arch = "x86_64")]
                    if avx2 && sslice.len() >= 8 {
                        // SAFETY: AVX2 detected above.
                        unsafe { add_stride2_avx2(&mut dst[base..], sslice) };
                        continue;
                    }
                    sslice.iter().enumerate().for_each(|(k, &v)| dst[base + k * 2] += v);
                } else {
                    sslice.iter().enumerate().for_each(|(k, &v)| dst[base + k * sw] += v);
                }
            }
        }
    };
    run_par_chunks(gx, hw, parallel, |i, c| plane((i, c)));
}
