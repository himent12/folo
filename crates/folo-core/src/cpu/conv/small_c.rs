//! Direct forward conv for few input channels (the 3-channel stem): per output row taps are gathered
//! into L1 and every output channel is that many FMAs per pixel, bit for bit the GEMM path's result.

use std::cell::RefCell;

use super::shifted::deinterleave_f32_padded;
use super::{ChannelEpilogue, ConvGeom, ConvInput, valid_cols, with_tls_scratch};
#[cfg(target_arch = "x86_64")]
use crate::backend::UnaryOp;
use crate::cpu::elementwise::SendPtr;
use crate::cpu::par_for;

const MAX_RETAINED_FLOATS: usize = 1 << 20;
const SMALL_C: usize = 4;
const SMALL_C_TILE: usize = 32;
const SMALL_C_MAX_K: usize = 256;
const SMALL_C_PAR_FLOPS: usize = 1 << 21;

thread_local! {
    static SMALL_C_SCRATCH: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
}

/// Whether [`super::conv2d_forward_parts`] (overwriting) takes [`small_c_forward`].
pub(super) fn uses_small_c(g: &ConvGeom) -> bool {
    g.p.groups == 1 && g.c <= SMALL_C && !g.is_pointwise() && g.ohw() > 0 && g.kdim() <= SMALL_C_MAX_K
}

/// Direct forward conv for few input channels, bit-exact with the shifted-rows GEMM path.
pub(super) fn small_c_forward(
    x: ConvInput<'_>,
    wt: &[f32],
    out: &mut [f32],
    g: &ConvGeom,
    epi: Option<ChannelEpilogue<'_>>,
) {
    let (hw, ohw, k) = (g.h * g.w, g.ohw(), g.kdim());
    assert!(out.len() >= g.n * g.o * ohw, "small_c: output buffer too short");
    assert!(wt.len() >= g.o * k, "small_c: weight buffer too short");
    let owp = g.ow.div_ceil(SMALL_C_TILE) * SMALL_C_TILE;
    let planes: Vec<Vec<&[f32]>> = (0..g.n).map(|img| x.planes(img, hw)).collect();
    #[cfg(target_arch = "x86_64")]
    let avx2 = std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma");
    let (rows, threads) = (g.n * g.oh, rayon::current_num_threads().max(1));
    #[cfg(target_arch = "x86_64")]
    let fast_s2k3p1_avx2 = avx2
        && g.p.stride == [2, 2]
        && g.kh == 3
        && g.kw == 3
        && g.p.padding == [1, 1]
        && g.p.dilation == [1, 1]
        && epi.is_none_or(|e| matches!(e.act, None | Some(UnaryOp::Silu)));
    let band = if rows >= 8 { (rows / (2 * threads)).clamp(4, 16) } else { (rows / threads).max(1) };
    let optr = SendPtr(out.as_mut_ptr());
    let task = |t: usize| {
        let optr = &optr;
        let (r0, r1) = (t * band, ((t + 1) * band).min(rows));
        #[cfg(target_arch = "x86_64")]
        if fast_s2k3p1_avx2 {
            let owp16 = g.ow.next_multiple_of(16);
            let ch_stride = 2 * owp16 + 1;
            let slot_len = g.c * ch_stride;
            let silu = epi.is_some_and(|e| e.act == Some(UnaryOp::Silu));
            let bias_slice = epi.and_then(|e| e.bias);
            with_tls_scratch(&SMALL_C_SCRATCH, MAX_RETAINED_FLOATS, |v| {
                if v.len() < 3 * slot_len {
                    v.resize(3 * slot_len, 0.0);
                }
                let buf = &mut v[..3 * slot_len];
                let (mut ord, mut prev_img, mut prev_oy) = ([0usize, 1, 2], usize::MAX, usize::MAX);
                let fill_slot = |buf: &mut [f32], slot: usize, img: usize, iy: isize| {
                    let sbase = slot * slot_len;
                    for (ci, plane) in planes[img].iter().enumerate().take(g.c) {
                        let (ev, od) = buf[sbase + ci * ch_stride..][..ch_stride].split_at_mut(owp16);
                        od[0] = 0.0;
                        if iy < 0 || iy >= g.h as isize {
                            ev.fill(0.0);
                            od[1..].fill(0.0);
                        } else {
                            let srow = &plane[iy as usize * g.w..(iy as usize + 1) * g.w];
                            deinterleave_f32_padded(srow, &mut ev[..g.ow], &mut od[1..1 + g.ow]);
                            ev[g.ow..].fill(0.0);
                            od[1 + g.ow..].fill(0.0);
                        }
                    }
                };
                for r in r0..r1 {
                    let (img, oy) = (r / g.oh, r % g.oh);
                    if img == prev_img && oy == prev_oy + 1 {
                        ord.rotate_left(2);
                        fill_slot(buf, ord[1], img, (2 * oy) as isize);
                        fill_slot(buf, ord[2], img, (2 * oy + 1) as isize);
                    } else {
                        ord = [0, 1, 2];
                        for (s, dy) in [(0, -1), (1, 0), (2, 1)] {
                            fill_slot(buf, s, img, (2 * oy) as isize + dy);
                        }
                    }
                    (prev_img, prev_oy) = (img, oy);
                    let mut oc = 0;
                    macro_rules! run_oc {
                        ($n:literal, $b:expr, $add_b:expr) => {{
                            // SAFETY: AVX2+FMA detected; `$n` output rows at `(img, oc..oc+$n, oy)` are disjointly owned.
                            unsafe {
                                let dsts =
                                    std::array::from_fn(|j| optr.0.add((img * g.o + oc + j) * ohw + oy * g.ow));
                                small_c_s2k3p1_rows_avx2::<$n>(
                                    &wt[oc * k..(oc + $n) * k],
                                    buf,
                                    ord,
                                    slot_len,
                                    ch_stride,
                                    g.c,
                                    g.ow,
                                    owp16,
                                    dsts,
                                    $add_b,
                                    $b,
                                    silu,
                                );
                            }
                            oc += $n;
                        }};
                    }
                    while oc + 4 <= g.o {
                        let mut b4: [f32; 4] =
                            bias_slice.map_or([0.0; 4], |b| std::array::from_fn(|j| b[oc + j]));
                        let add_bias = silu || b4.iter().any(|&v| v != 0.0);
                        if add_bias && !silu {
                            b4.iter_mut().filter(|v| **v == 0.0).for_each(|v| *v = -0.0);
                        }
                        run_oc!(4, b4, add_bias);
                    }
                    while oc < g.o {
                        let bv = bias_slice.map_or(0.0, |b| b[oc]);
                        run_oc!(1, [bv], silu || bv != 0.0);
                    }
                }
            });
            return;
        }
        with_tls_scratch(&SMALL_C_SCRATCH, MAX_RETAINED_FLOATS, |v| {
            let need = k * owp + owp;
            if v.len() < need {
                v.resize(need, 0.0);
            }
            let (gat, orow) = v[..need].split_at_mut(k * owp);
            for r in r0..r1 {
                let (img, oy) = (r / g.oh, r % g.oh);
                small_c_gather(&planes[img], g, oy, owp, gat);
                for oc in 0..g.o {
                    let w = &wt[oc * k..(oc + 1) * k];
                    // SAFETY: row `oy` of `(img, oc)` is inside `out` and owned exclusively by this task.
                    let dst = unsafe {
                        std::slice::from_raw_parts_mut(optr.0.add((img * g.o + oc) * ohw + oy * g.ow), g.ow)
                    };
                    #[cfg(target_arch = "x86_64")]
                    if avx2 {
                        let fused_ok = epi.is_none_or(|e| matches!(e.act, None | Some(UnaryOp::Silu)));
                        let (add_bias, bias_val, silu) = if fused_ok {
                            let bv = epi.and_then(|e| e.bias).map_or(0.0, |b| b[oc]);
                            let silu = epi.is_some_and(|e| e.act == Some(UnaryOp::Silu));
                            (silu || bv != 0.0, bv, silu)
                        } else {
                            (false, 0.0, false)
                        };
                        // SAFETY: AVX2+FMA detected above.
                        unsafe { small_c_row_avx2(w, gat, owp, dst, add_bias, bias_val, silu) };
                        if let (false, Some(e)) = (fused_ok, epi) {
                            e.apply(oc, dst);
                        }
                        continue;
                    }
                    small_c_row(w, gat, owp, orow);
                    dst.copy_from_slice(&orow[..g.ow]);
                    if let Some(e) = epi {
                        e.apply(oc, dst);
                    }
                }
            }
        });
    };
    let tasks = rows.div_ceil(band);
    if 2 * g.n * g.o * ohw * k >= SMALL_C_PAR_FLOPS {
        par_for(tasks, &task);
    } else {
        (0..tasks).for_each(task);
    }
}

/// The `K x owp` taps of output row `oy`.
fn small_c_gather(planes: &[&[f32]], g: &ConvGeom, oy: usize, owp: usize, gat: &mut [f32]) {
    let (sh, sw) = (g.p.stride[0] as isize, g.p.stride[1] as isize);
    let (ph, pw) = (g.p.padding[0] as isize, g.p.padding[1] as isize);
    let (dh, dw) = (g.p.dilation[0] as isize, g.p.dilation[1] as isize);
    let fast_s2k3p1 = sw == 2 && g.kw == 3 && pw == 1 && dw == 1;
    let mut rows = gat.chunks_exact_mut(owp);
    for plane in planes {
        for ky in 0..g.kh {
            let iy = oy as isize * sh - ph + ky as isize * dh;
            let src =
                (0..g.h as isize).contains(&iy).then(|| &plane[iy as usize * g.w..(iy as usize + 1) * g.w]);
            if fast_s2k3p1 {
                let (d0, d1, d2) = (rows.next().unwrap(), rows.next().unwrap(), rows.next().unwrap());
                let Some(src) = src else {
                    d0.fill(0.0);
                    d1.fill(0.0);
                    d2.fill(0.0);
                    continue;
                };
                let ow = g.ow;
                deinterleave_f32_padded(src, &mut d1[..ow], &mut d2[..ow]);
                d0[0] = 0.0;
                if ow > 1 {
                    d0[1..ow].copy_from_slice(&d2[..ow - 1]);
                }
                d0[ow..].fill(0.0);
                d1[ow..].fill(0.0);
                d2[ow..].fill(0.0);
                continue;
            }
            for kx in 0..g.kw {
                let dst = rows.next().unwrap();
                let Some(src) = src else {
                    dst.fill(0.0);
                    continue;
                };
                let d = kx as isize * dw - pw;
                let r = valid_cols(g.ow, sw, d, g.w as isize);
                dst[..r.start].fill(0.0);
                dst[r.end..].fill(0.0);
                if r.is_empty() {
                } else if sw == 1 {
                    let s0 = (r.start as isize + d) as usize;
                    dst[r.clone()].copy_from_slice(&src[s0..s0 + r.len()]);
                } else {
                    for ox in r {
                        dst[ox] = src[(ox as isize * sw + d) as usize];
                    }
                }
            }
        }
    }
}

/// One output row of one channel from the gathered taps (portable multiply-then-add matching GEMM).
fn small_c_row(w: &[f32], gat: &[f32], owp: usize, orow: &mut [f32]) {
    for (t, o) in orow.as_chunks_mut::<SMALL_C_TILE>().0.iter_mut().enumerate() {
        let mut acc = [0f32; SMALL_C_TILE];
        for (kk, &wv) in w.iter().enumerate() {
            let src = &gat[kk * owp + t * SMALL_C_TILE..][..SMALL_C_TILE];
            acc.iter_mut().zip(src).for_each(|(a, &v)| *a += wv * v);
        }
        *o = acc;
    }
}

/// Apply optional bias + SiLU to `N` AVX2 vectors and store `8 * N` floats (or `ow - x0` tail) to `dst + x0`.
///
/// # Safety
/// The CPU supports AVX2+FMA; `dst.add(x0)` is writable for `(ow - x0).min(8 * N)` floats and `tmp.len() >= 8 * N`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn finish_and_store_avx2<const N: usize>(
    mut vs: [std::arch::x86_64::__m256; N],
    add_bias: bool,
    vb: std::arch::x86_64::__m256,
    silu: bool,
    dst: *mut f32,
    x0: usize,
    ow: usize,
    tmp: &mut [f32],
) {
    use std::arch::x86_64::*;
    if add_bias {
        vs.iter_mut().for_each(|v| *v = _mm256_add_ps(*v, vb));
    }
    if silu {
        vs.iter_mut().for_each(|v| *v = crate::cpu::elementwise::silu8(*v));
    }
    // SAFETY: caller guarantees `dst + x0` holds `(ow - x0).min(8 * N)` floats and `tmp` holds `8 * N`.
    unsafe {
        if x0 + 8 * N <= ow {
            let o = dst.add(x0);
            vs.iter().enumerate().for_each(|(i, &v)| _mm256_storeu_ps(o.add(8 * i), v));
        } else {
            vs.iter().enumerate().for_each(|(i, &v)| _mm256_storeu_ps(tmp.as_mut_ptr().add(8 * i), v));
            std::ptr::copy_nonoverlapping(tmp.as_ptr(), dst.add(x0), ow - x0);
        }
    }
}

/// `O` output channels (`O = 4` or `1`) of one `s=2, k=3, p=1` row computed simultaneously from the 3 rotating
/// `(ev, od)` slots (16 output columns per register tile), bit-exact with the GEMM path.
///
/// # Safety
/// The CPU supports AVX2 and FMA; `dsts[0..O]` each point to `ow` disjoint writable floats.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn small_c_s2k3p1_rows_avx2<const O: usize>(
    wt: &[f32],
    buf: &[f32],
    ord: [usize; 3],
    slot_len: usize,
    ch_stride: usize,
    c: usize,
    ow: usize,
    owp16: usize,
    dsts: [*mut f32; O],
    add_bias: bool,
    bias: [f32; O],
    silu: bool,
) {
    use std::arch::x86_64::*;
    let k = c * 9;
    assert!(
        wt.len() >= O * k
            && buf.len() >= 3 * slot_len
            && owp16.is_multiple_of(16)
            && ow <= owp16
            && ch_stride > 2 * owp16
            && slot_len >= c * ch_stride
            && ord.iter().all(|&s| s < 3)
    );
    // SAFETY: `wt.len() >= O * k` asserted above.
    let ws: [*const f32; O] = std::array::from_fn(|j| unsafe { wt.as_ptr().add(j * k) });
    let vbs: [__m256; O] = std::array::from_fn(|j| _mm256_set1_ps(bias[j]));
    let bptr = buf.as_ptr();
    let ord_off = ord.map(|s| s * slot_len);
    let mut tmp = [0f32; 16];
    for x0 in (0..owp16).step_by(16) {
        let mut acc = [[_mm256_setzero_ps(); 2]; O];
        // SAFETY: extents asserted above; `x0 + 16 <= owp16` and `od` holds `owp16 + 1` floats.
        unsafe {
            macro_rules! tap {
                ($src:expr, $koff:expr) => {{
                    let (g0, g1) = (_mm256_loadu_ps($src), _mm256_loadu_ps($src.add(8)));
                    for j in 0..O {
                        let a = _mm256_broadcast_ss(&*ws[j].add($koff));
                        acc[j][0] = _mm256_fmadd_ps(a, g0, acc[j][0]);
                        acc[j][1] = _mm256_fmadd_ps(a, g1, acc[j][1]);
                    }
                }};
            }
            macro_rules! row_ky {
                ($ky:expr, $ci_off:expr, $kk:expr) => {{
                    let base = bptr.add(ord_off[$ky] + $ci_off);
                    let (ev, od) = (base.add(x0), base.add(owp16 + x0));
                    tap!(od, $kk);
                    tap!(ev, $kk + 1);
                    tap!(od.add(1), $kk + 2);
                }};
            }
            for ci in 0..c {
                let (ci_off, kk) = (ci * ch_stride, ci * 9);
                row_ky!(0, ci_off, kk);
                row_ky!(1, ci_off, kk + 3);
                row_ky!(2, ci_off, kk + 6);
            }
            for j in 0..O {
                finish_and_store_avx2(acc[j], add_bias, vbs[j], silu, dsts[j], x0, ow, &mut tmp);
            }
        }
    }
}

/// AVX2+FMA gathered-tap row dot with optional bias + SiLU fused in registers, stored directly to `dst`.
///
/// # Safety
/// The CPU supports AVX2 and FMA.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn small_c_row_avx2(
    w: &[f32],
    gat: &[f32],
    owp: usize,
    dst: &mut [f32],
    add_bias: bool,
    bias_val: f32,
    silu: bool,
) {
    use std::arch::x86_64::*;
    assert!(gat.len() >= w.len() * owp && dst.len() <= owp && owp.is_multiple_of(SMALL_C_TILE));
    let (ow, vb, mut tmp) = (dst.len(), _mm256_set1_ps(bias_val), [0f32; SMALL_C_TILE]);
    for x0 in (0..owp).step_by(SMALL_C_TILE) {
        let mut c = [_mm256_setzero_ps(); 4];
        // SAFETY: row `kk` of `gat` holds `owp` floats, `x0 + SMALL_C_TILE <= owp`, and `dst` holds `ow`.
        unsafe {
            for (kk, wv) in w.iter().enumerate() {
                let (p, a) = (gat.as_ptr().add(kk * owp + x0), _mm256_broadcast_ss(wv));
                for (i, ci) in c.iter_mut().enumerate() {
                    *ci = _mm256_fmadd_ps(a, _mm256_loadu_ps(p.add(8 * i)), *ci);
                }
            }
            finish_and_store_avx2(c, add_bias, vb, silu, dst.as_mut_ptr(), x0, ow, &mut tmp);
        }
    }
}

#[cfg(test)]
mod small_c_tests {
    use super::*;
    use crate::backend::{Conv2dParams, UnaryOp};
    use crate::cpu::conv::kernel_tests::{data, geom};
    use crate::cpu::conv::shifted::ShiftedRows;
    use crate::cpu::conv::{ConvPart, conv2d_forward};
    use crate::cpu::gemm::{BiasAct, RowPtrs, Strided, gemm_rows};

    fn gemm_path(x: &[f32], wt: &[f32], out: &mut [f32], g: &ConvGeom, epi: Option<ChannelEpilogue<'_>>) {
        let (kdim, ohw, hw) = (g.kdim(), g.ohw(), g.h * g.w);
        let part = [ConvPart::contiguous(x, g.c, hw)];
        let x = ConvInput { parts: &part };
        for (img, out_img) in out.chunks_mut(g.o * ohw).enumerate() {
            let planes = x.planes(img, hw);
            let sr = ShiftedRows::new(&planes, g, true);
            gemm_rows(
                g.o,
                kdim,
                &Strided::lhs(wt, 0, kdim, 1),
                &RowPtrs { rows: &sr.rows, n: sr.n },
                out_img,
                sr.map,
                rayon::current_num_threads(),
                epi,
            );
        }
    }

    #[test]
    fn small_c_matches_the_gemm_path_bit_for_bit() {
        let p = |stride, padding, dilation| Conv2dParams { stride, padding, dilation, groups: 1 };
        let cases = [
            (1, 3, [640, 640], 16, [3, 3], p([2, 2], [1, 1], [1, 1])),
            (2, 3, [320, 384], 16, [3, 3], p([2, 2], [1, 1], [1, 1])),
            (2, 3, [33, 35], 7, [3, 3], p([2, 2], [1, 1], [1, 1])),
            (1, 3, [17, 19], 1, [3, 3], p([2, 2], [1, 1], [1, 1])),
            (1, 1, [37, 29], 5, [3, 3], p([1, 1], [1, 1], [1, 1])),
            (3, 2, [19, 23], 7, [5, 3], p([2, 1], [2, 0], [1, 2])),
            (1, 4, [33, 65], 9, [3, 3], p([3, 2], [0, 1], [1, 1])),
            (2, 3, [8, 8], 4, [3, 3], p([1, 1], [3, 3], [1, 1])),
            (1, 3, [70, 70], 33, [7, 7], p([2, 2], [3, 3], [1, 1])),
            (1, 3, [5, 200], 2, [1, 3], p([1, 4], [0, 1], [1, 1])),
            (1, 2, [1, 1], 2, [5, 5], p([1, 1], [2, 2], [1, 1])),
            (2, 1, [4, 3], 3, [5, 7], p([1, 1], [2, 3], [1, 1])),
            (1, 3, [3, 2], 2, [3, 5], p([2, 2], [1, 3], [1, 1])),
        ];
        for (i, (n, c, hw, o, k, prm)) in cases.into_iter().enumerate() {
            let g = geom(n, c, hw, o, k, prm);
            assert!(uses_small_c(&g), "case {i}");
            let (x, wt) = (data(n * c * hw[0] * hw[1], 1 + i as u32), data(o * g.kdim(), 100 + i as u32));
            let bias: Vec<f32> = (0..o).map(|c| c as f32 * 0.25 - 1.0).collect();
            let b = Some(&bias[..]);
            for epi in [
                None,
                Some(BiasAct { bias: None, act: Some(UnaryOp::Silu) }),
                Some(BiasAct { bias: b, act: None }),
                Some(BiasAct { bias: b, act: Some(UnaryOp::Silu) }),
                Some(BiasAct { bias: b, act: Some(UnaryOp::Relu) }),
            ] {
                let (mut want, mut got) = (vec![f32::NAN; n * o * g.ohw()], vec![f32::NAN; n * o * g.ohw()]);
                gemm_path(&x, &wt, &mut want, &g, epi);
                conv2d_forward(&x, &wt, &mut got, &g, false, epi);
                assert!(got.iter().zip(&want).all(|(a, b)| a.to_bits() == b.to_bits()), "case {i} ({g:?})");
            }
        }

        // Mixed zero/non-zero biases with identity activation must preserve `-0.0` accumulators.
        let g = geom(1, 1, [2, 2], 4, [3, 3], p([2, 2], [1, 1], [1, 1]));
        let x = [0.0f32, 0.0, 0.0, 0.25];
        let mut wt = vec![0.0f32; 4 * 9];
        (wt[8], wt[17]) = (-f32::from_bits(1), -f32::from_bits(1));
        for bias in [[0.0f32, 1.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]] {
            let epi = Some(BiasAct { bias: Some(&bias), act: None });
            let (mut want, mut got) = (vec![f32::NAN; 4 * g.ohw()], vec![f32::NAN; 4 * g.ohw()]);
            gemm_path(&x, &wt, &mut want, &g, epi);
            conv2d_forward(&x, &wt, &mut got, &g, false, epi);
            assert!(got.iter().zip(&want).all(|(a, b)| a.to_bits() == b.to_bits()));
        }
    }
}
