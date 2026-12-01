//! Pooling and nearest upsampling on contiguous NCHW planes.

mod max_avx2;
#[cfg(test)]
mod tests;
mod upsample;
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod wasm_simd;

use max_avx2::{IdxDst, max_pairs, max_pairs_idx, max_strided, max_strided_idx, step_idx, step_val};
use upsample::duplicate_row2;
pub(crate) use upsample::{upsample_nearest2d, upsample_nearest2d_backward};

use rayon::prelude::*;

use super::{PAR_MIN, alloc_uninit, alloc_zeroed, par_chunks};
use crate::backend::Pool2dParams;
use crate::cpu::reduce::sum_slice;

pub(super) const POOL_TASK: usize = 1 << 12;
const PAD_SLACK: usize = 16;

/// `(planes, h, w)` of an NCHW tensor.
pub(crate) type Planes = (usize, usize, usize);

#[cfg(target_arch = "x86_64")]
#[inline(always)]
pub(super) fn has_avx2() -> bool {
    std::is_x86_feature_detected!("avx2")
}

/// Shared parallel/sequential per-plane driver with thread-local scratch `S`.
pub(super) fn par_planes_init<S>(
    out: &mut [f32],
    np: usize,
    plane_len: usize,
    task_elems: usize,
    par_total: usize,
    init: impl Fn() -> S + Sync + Send,
    work: impl Fn(&mut S, usize, &mut [f32]) + Sync,
) {
    if par_total >= PAR_MIN && np > 1 {
        let per = (POOL_TASK / task_elems.max(1)).max(1);
        out.par_chunks_mut(per * plane_len).enumerate().for_each_init(init, |sc, (t, ch)| {
            ch.chunks_exact_mut(plane_len).enumerate().for_each(|(c, o)| work(sc, t * per + c, o));
        });
    } else {
        let mut sc = init();
        out.chunks_exact_mut(plane_len).enumerate().for_each(|(pl, o)| work(&mut sc, pl, o));
    }
}

fn par_planes_pair_init<S>(
    out: &mut [f32],
    idx: &mut [i64],
    np: usize,
    plane_len: usize,
    batched: bool,
    init: impl Fn() -> S + Sync + Send,
    work: impl Fn(&mut S, usize, &mut [f32], &mut [i64]) + Sync,
) {
    if out.len() >= PAR_MIN && np > 1 {
        let per = if batched { (POOL_TASK / plane_len.max(1)).max(1) } else { 1 };
        out.par_chunks_mut(per * plane_len)
            .zip(idx.par_chunks_mut(per * plane_len))
            .enumerate()
            .for_each_init(init, |sc, (t, (oc, ic))| {
                oc.chunks_exact_mut(plane_len)
                    .zip(ic.chunks_exact_mut(plane_len))
                    .enumerate()
                    .for_each(|(c, (o, ix))| work(sc, t * per + c, o, ix));
            });
    } else {
        let mut sc = init();
        out.chunks_exact_mut(plane_len)
            .zip(idx.chunks_exact_mut(plane_len))
            .enumerate()
            .for_each(|(pl, (o, ix))| work(&mut sc, pl, o, ix));
    }
}

/// Elementwise row op: `0`: `dst += src`, `1`: `dst += src * k` (non-FMA), `2`: `dst *= k`, `3`: `dst += k`.
#[inline]
fn row_ew<const OP: u8>(dst: &mut [f32], src: &[f32], k: f32) {
    if OP <= 1 {
        assert_eq!(dst.len(), src.len());
    }
    // SAFETY: AVX2 detected when selected.
    let done = super::simd_done!(
        x86: dst.len() >= 8 && has_avx2() => unsafe { row_ew_avx2::<OP>(dst, src, k) },
        wasm: dst.len() >= 4 => wasm_simd::row_ew_wasm::<OP>(dst, src, k),
    );
    match OP {
        0 => dst[done..].iter_mut().zip(&src[done..]).for_each(|(d, &s)| *d += s),
        1 => dst[done..].iter_mut().zip(&src[done..]).for_each(|(d, &s)| *d += s * k),
        2 => dst[done..].iter_mut().for_each(|d| *d *= k),
        _ => dst[done..].iter_mut().for_each(|d| *d += k),
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn row_ew_avx2<const OP: u8>(dst: &mut [f32], src: &[f32], k: f32) -> usize {
    use std::arch::x86_64::*;
    let (kv, (dc, _)) = (_mm256_set1_ps(k), dst.as_chunks_mut::<8>());
    for (idx, d) in dc.iter_mut().enumerate() {
        // SAFETY: `d` is 8 floats; when `OP <= 1`, `src.len() == dst.len()`.
        unsafe {
            let dv = _mm256_loadu_ps(d.as_ptr());
            let out = match OP {
                0 => _mm256_add_ps(dv, _mm256_loadu_ps(src.as_ptr().add(idx * 8))),
                1 => _mm256_add_ps(dv, _mm256_mul_ps(_mm256_loadu_ps(src.as_ptr().add(idx * 8)), kv)),
                2 => _mm256_mul_ps(dv, kv),
                _ => _mm256_add_ps(dv, kv),
            };
            _mm256_storeu_ps(d.as_mut_ptr(), out);
        }
    }
    dc.len() * 8
}

#[inline]
fn sum_pairs(src: &[f32], dst: &mut [f32]) {
    assert!(src.len() >= 2 * dst.len());
    // SAFETY: AVX2 detected when selected and bounds asserted above.
    let done = super::simd_done!(
        x86: dst.len() >= 8 && has_avx2() => unsafe { sum_pairs_avx2(src, dst) },
        wasm: dst.len() >= 4 => wasm_simd::sum_pairs_wasm(src, dst),
    );
    dst[done..].iter_mut().zip(src[2 * done..].as_chunks::<2>().0).for_each(|(d, p)| *d = p[0] + p[1]);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn sum_pairs_avx2(src: &[f32], dst: &mut [f32]) -> usize {
    use std::arch::x86_64::*;
    let n = dst.len();
    let ((dc, _), (sc, _)) = (dst.as_chunks_mut::<8>(), src[..2 * n].as_chunks::<16>());
    for (d, s) in dc.iter_mut().zip(sc) {
        // SAFETY: `s` is 16 floats and `d` is 8 floats.
        unsafe {
            let h = _mm256_hadd_ps(_mm256_loadu_ps(s.as_ptr()), _mm256_loadu_ps(s.as_ptr().add(8)));
            _mm256_storeu_ps(
                d.as_mut_ptr(),
                _mm256_castsi256_ps(_mm256_permute4x64_epi64::<0xD8>(_mm256_castps_si256(h))),
            );
        }
    }
    dc.len() * 8
}

#[derive(Clone, Copy)]
struct PadExtents {
    hp: usize,
    wp: usize,
    h_eff: usize,
    w_eff: usize,
    ph: usize,
    pw: usize,
}

#[inline]
fn padded_extents(h: usize, w: usize, p: &Pool2dParams, [oh, ow]: [usize; 2]) -> Option<PadExtents> {
    if h == 0 || w == 0 || oh == 0 || ow == 0 {
        return None;
    }
    let ext = |o: usize, s: usize, k: usize| (o - 1).checked_mul(s)?.checked_add(k);
    let bound = |n: usize| n.saturating_mul(2).saturating_add(PAD_SLACK);
    let (hp, wp) = (ext(oh, p.stride[0], p.kernel[0])?, ext(ow, p.stride[1], p.kernel[1])?);
    (hp <= bound(h) && wp <= bound(w)).then(|| PadExtents {
        hp,
        wp,
        h_eff: h.min(hp.saturating_sub(p.padding[0])),
        w_eff: w.min(wp.saturating_sub(p.padding[1])),
        ph: p.padding[0],
        pw: p.padding[1],
    })
}

#[inline]
fn clipped_range(o: usize, s: usize, pad: usize, k: usize, n: usize) -> std::ops::Range<usize> {
    (o * s).saturating_sub(pad)..(o * s + k).saturating_sub(pad).min(n)
}

fn clipped_ranges(
    h: usize,
    w: usize,
    p: &Pool2dParams,
    [oh, ow]: [usize; 2],
) -> (Vec<std::ops::Range<usize>>, Vec<std::ops::Range<usize>>) {
    (
        (0..ow).map(|ox| clipped_range(ox, p.stride[1], p.padding[1], p.kernel[1], w)).collect(),
        (0..oh).map(|oy| clipped_range(oy, p.stride[0], p.padding[0], p.kernel[0], h)).collect(),
    )
}

#[inline(always)]
fn beats(a: f32, b: f32, bi: i64) -> bool {
    a > b || bi < 0 || a.is_nan() && !b.is_nan()
}

/// Shared two-pass padded separable pooling driver for `max_pool2d_values` and `avg_pool2d`.
fn separable_padded_pool(
    x: &[f32],
    (np, h, w): Planes,
    [oh, ow]: [usize; 2],
    ext: PadExtents,
    pad_val: f32,
    horiz: impl Fn(&[f32], &mut [f32]) + Sync,
    vert: impl Fn(&[f32], usize, &mut [f32]) + Sync,
) -> Vec<f32> {
    let mut out = alloc_uninit(np * oh * ow);
    let out_len = out.len();
    par_planes_init(
        &mut out,
        np,
        oh * ow,
        oh * ow,
        out_len,
        || (Vec::new(), Vec::new()),
        |(row, rv), pl, o| {
            let xp = &x[pl * h * w..(pl + 1) * h * w];
            row.clear();
            row.resize(ext.wp, pad_val);
            rv.clear();
            rv.resize(ext.hp * ow, pad_val);
            for yy in 0..ext.h_eff {
                if ext.w_eff > 0 {
                    row[ext.pw..ext.pw + ext.w_eff].copy_from_slice(&xp[yy * w..yy * w + ext.w_eff]);
                }
                horiz(row, &mut rv[(yy + ext.ph) * ow..(yy + ext.ph + 1) * ow]);
            }
            o.chunks_exact_mut(ow).enumerate().for_each(|(oy, orow)| vert(rv, oy, orow));
        },
    );
    out
}

/// Max pooling with the argmax of each window (flat index into its input plane).
pub(crate) fn max_pool2d(
    x: &[f32],
    (np, h, w): Planes,
    p: &Pool2dParams,
    [oh, ow]: [usize; 2],
) -> (Vec<f32>, Vec<i64>) {
    let (mut out, mut idx) = (alloc_uninit(np * oh * ow), vec![0i64; np * oh * ow]);
    if h * w == 0 {
        out.fill(f32::NEG_INFINITY);
        return (out, idx);
    }
    if out.is_empty() {
        return (out, idx);
    }
    let ([kh, kw], [sh, sw], [ph, pw]) = (p.kernel, p.stride, p.padding);
    if let Some(ext) = padded_extents(h, w, p, [oh, ow])
        && h.checked_mul(w).is_some_and(|hw| hw <= i32::MAX as usize)
    {
        let mut row_idx = vec![-1i32; ext.wp];
        if ext.w_eff > 0 {
            row_idx[pw..pw + ext.w_eff].iter_mut().enumerate().for_each(|(xx, d)| *d = xx as i32);
        }
        par_planes_pair_init(
            &mut out,
            &mut idx,
            np,
            oh * ow,
            true,
            || (Vec::new(), Vec::new(), Vec::new()),
            |(row, rv, ri), pl, o, ix| {
                let xp = &x[pl * h * w..(pl + 1) * h * w];
                row.clear();
                row.resize(ext.wp, f32::NEG_INFINITY);
                rv.clear();
                rv.resize(ext.hp * ow, f32::NEG_INFINITY);
                ri.clear();
                ri.resize(ext.hp * ow, -1i32);
                for yy in 0..ext.h_eff {
                    if ext.w_eff > 0 {
                        row[pw..pw + ext.w_eff].copy_from_slice(&xp[yy * w..yy * w + ext.w_eff]);
                    }
                    let (base, dst_v, dst_i) = (
                        (yy * w) as i32,
                        &mut rv[(yy + ph) * ow..(yy + ph + 1) * ow],
                        &mut ri[(yy + ph) * ow..(yy + ph + 1) * ow],
                    );
                    if sw == 1 {
                        let dst = &mut IdxDst { v: dst_v, i32: dst_i, i64: &mut [] };
                        max_strided_idx::<true>(row, &row_idx, kw, 1, base, dst);
                    } else if sw == 2 && kw == 2 {
                        max_pairs_idx(row, &row_idx, base, dst_v, dst_i);
                    } else {
                        for ox in 0..ow {
                            let (mut m, mut mi) = (row[ox * sw], row_idx[ox * sw]);
                            (1..kw).for_each(|t| {
                                step_idx(&mut m, &mut mi, row[ox * sw + t], row_idx[ox * sw + t])
                            });
                            (dst_v[ox], dst_i[ox]) = (m, if mi >= 0 { base + mi } else { -1 });
                        }
                    }
                }
                for oy in 0..oh {
                    let r0 = oy * sh * ow;
                    let dst = &mut IdxDst {
                        v: &mut o[oy * ow..(oy + 1) * ow],
                        i32: &mut [],
                        i64: &mut ix[oy * ow..(oy + 1) * ow],
                    };
                    max_strided_idx::<false>(&rv[r0..], &ri[r0..], kh, ow, 0, dst);
                }
            },
        );
        return (out, idx);
    }
    let (xs, ys) = clipped_ranges(h, w, p, [oh, ow]);
    par_planes_pair_init(
        &mut out,
        &mut idx,
        np,
        oh * ow,
        false,
        || (Vec::new(), Vec::new()),
        |(rv, ri), pl, o, ix| {
            let xp = &x[pl * h * w..(pl + 1) * h * w];
            rv.resize(h * ow, 0.0);
            ri.resize(h * ow, 0);
            for yy in 0..h {
                let row = &xp[yy * w..(yy + 1) * w];
                for (ox, r) in xs.iter().enumerate() {
                    let (mut best, mut bi) = (f32::NEG_INFINITY, -1i64);
                    for xx in r.clone() {
                        if beats(row[xx], best, bi) {
                            (best, bi) = (row[xx], xx as i64);
                        }
                    }
                    (rv[yy * ow + ox], ri[yy * ow + ox]) = (best, bi);
                }
            }
            for (oy, r) in ys.iter().enumerate() {
                for ox in 0..ow {
                    let (mut best, mut bi) = (f32::NEG_INFINITY, -1i64);
                    for yy in r.clone() {
                        let (v, i) = (rv[yy * ow + ox], ri[yy * ow + ox]);
                        if i >= 0 && beats(v, best, bi) {
                            (best, bi) = (v, yy as i64 * w as i64 + i);
                        }
                    }
                    (o[oy * ow + ox], ix[oy * ow + ox]) = (best, bi.max(0));
                }
            }
        },
    );
    (out, idx)
}

/// [`max_pool2d`]'s values alone (inference), bit for bit.
pub(crate) fn max_pool2d_values(
    x: &[f32],
    (np, h, w): Planes,
    p: &Pool2dParams,
    [oh, ow]: [usize; 2],
) -> Vec<f32> {
    if np * oh * ow == 0 {
        return alloc_uninit(0);
    }
    let Some(ext) = padded_extents(h, w, p, [oh, ow]) else {
        return max_pool2d(x, (np, h, w), p, [oh, ow]).0;
    };
    let ([kh, kw], [sh, sw]) = (p.kernel, p.stride);
    separable_padded_pool(
        x,
        (np, h, w),
        [oh, ow],
        ext,
        f32::NEG_INFINITY,
        |row, r| {
            if sw == 1 {
                max_strided::<true>(row, kw, 1, r);
            } else if sw == 2 && kw == 2 {
                max_pairs(row, r);
            } else {
                for (ox, b) in r.iter_mut().enumerate() {
                    let mut m = row[ox * sw];
                    (1..kw).for_each(|t| step_val(&mut m, row[ox * sw + t]));
                    *b = m;
                }
            }
        },
        |rv, oy, orow| max_strided::<false>(&rv[oy * sh * ow..], kh, ow, orow),
    )
}

pub(crate) fn max_pool2d_backward(g: &[f32], idx: &[i64], (np, h, w): Planes, ohw: usize) -> Vec<f32> {
    let mut gx = alloc_zeroed(np * h * w);
    if !gx.is_empty() {
        par_chunks(&mut gx, h * w, &|pl, gp| {
            g[pl * ohw..(pl + 1) * ohw]
                .iter()
                .zip(&idx[pl * ohw..(pl + 1) * ohw])
                .for_each(|(&v, &i)| gp[i as usize] += v);
        });
    }
    gx
}

/// Separable horizontal + vertical average pooling (padding zeros count toward `kh * kw`).
pub(crate) fn avg_pool2d(x: &[f32], (np, h, w): Planes, p: &Pool2dParams, [oh, ow]: [usize; 2]) -> Vec<f32> {
    if np * oh * ow == 0 {
        return alloc_uninit(0);
    }
    if h * w == 0 {
        return alloc_zeroed(np * oh * ow);
    }
    let ([kh, kw], [sh, sw], inv) = (p.kernel, p.stride, 1.0 / (p.kernel[0] * p.kernel[1]) as f32);
    if let Some(ext) = padded_extents(h, w, p, [oh, ow]) {
        return separable_padded_pool(
            x,
            (np, h, w),
            [oh, ow],
            ext,
            0.0,
            |row, r| {
                if sw == 1 {
                    r.copy_from_slice(&row[..ow]);
                    (1..kw).for_each(|t| row_ew::<0>(r, &row[t..t + ow], 0.0));
                } else if sw == 2 && kw == 2 {
                    sum_pairs(&row[..2 * ow], r);
                } else {
                    r.iter_mut().enumerate().for_each(|(ox, b)| *b = row[ox * sw]);
                    (1..kw).for_each(|t| r.iter_mut().enumerate().for_each(|(ox, b)| *b += row[ox * sw + t]));
                }
            },
            |rv, oy, orow| {
                orow.copy_from_slice(&rv[oy * sh * ow..(oy * sh + 1) * ow]);
                (1..kh).for_each(|t| row_ew::<0>(orow, &rv[(oy * sh + t) * ow..(oy * sh + t + 1) * ow], 0.0));
                row_ew::<2>(orow, &[], inv);
            },
        );
    }
    let (xs, ys) = clipped_ranges(h, w, p, [oh, ow]);
    let mut out = alloc_uninit(np * oh * ow);
    let out_len = out.len();
    par_planes_init(&mut out, np, oh * ow, POOL_TASK, out_len, Vec::new, |rv, pl, o| {
        let xp = &x[pl * h * w..(pl + 1) * h * w];
        rv.resize(h * ow, 0.0);
        for yy in 0..h {
            let row = &xp[yy * w..(yy + 1) * w];
            xs.iter()
                .enumerate()
                .for_each(|(ox, xr)| rv[yy * ow + ox] = row[xr.clone()].iter().copied().sum());
        }
        for (oy, yr) in ys.iter().enumerate() {
            let orow = &mut o[oy * ow..(oy + 1) * ow];
            orow.fill(0.0);
            yr.clone().for_each(|yy| row_ew::<0>(orow, &rv[yy * ow..(yy + 1) * ow], 0.0));
            row_ew::<2>(orow, &[], inv);
        }
    });
    out
}

/// Separable vertical + horizontal backward of [`avg_pool2d`].
pub(crate) fn avg_pool2d_backward(
    g: &[f32],
    (np, h, w): Planes,
    p: &Pool2dParams,
    [oh, ow]: [usize; 2],
) -> Vec<f32> {
    let mut gx = alloc_zeroed(np * h * w);
    if gx.is_empty() || oh * ow == 0 {
        return gx;
    }
    let ([kh, kw], [sh, sw], [ph, pw]) = (p.kernel, p.stride, p.padding);
    let (inv, fast_dup2) = (1.0 / (kh * kw) as f32, sw == 2 && kw == 2 && pw == 0 && 2 * ow == w);
    let xs: Vec<_> = if fast_dup2 || sw == 1 {
        Vec::new()
    } else {
        (0..ow).map(|ox| clipped_range(ox, sw, pw, kw, w)).collect()
    };
    let ys: Vec<_> = (0..oh).map(|oy| clipped_range(oy, sh, ph, kh, h)).collect();
    let gx_len = gx.len();
    par_planes_init(&mut gx, np, h * w, h * w, gx_len, Vec::new, |rv, pl, gp| {
        let gs = &g[pl * oh * ow..(pl + 1) * oh * ow];
        rv.clear();
        rv.resize(h * ow, 0.0);
        for (oy, yr) in ys.iter().enumerate() {
            let grow = &gs[oy * ow..(oy + 1) * ow];
            yr.clone().for_each(|yy| row_ew::<1>(&mut rv[yy * ow..(yy + 1) * ow], grow, inv));
        }
        for yy in 0..h {
            let (rrow, gprow) = (&rv[yy * ow..(yy + 1) * ow], &mut gp[yy * w..(yy + 1) * w]);
            if fast_dup2 {
                duplicate_row2(rrow, gprow);
            } else if sw == 1 {
                for t in (pw.saturating_sub(ow - 1)..kw.min(w.saturating_add(pw))).rev() {
                    let (ox_s, ox_e, xx_s) = if t >= pw {
                        (0, ow.min(w.saturating_sub(t - pw)), t - pw)
                    } else {
                        (pw - t, ow.min(w.saturating_add(pw - t)), 0)
                    };
                    if ox_s < ox_e {
                        row_ew::<0>(&mut gprow[xx_s..xx_s + ox_e - ox_s], &rrow[ox_s..ox_e], 0.0);
                    }
                }
            } else {
                for (ox, xr) in xs.iter().enumerate() {
                    gprow[xr.clone()].iter_mut().for_each(|d| *d += rrow[ox]);
                }
            }
        }
    });
    gx
}

#[inline]
fn adaptive_range(i: usize, input: usize, output: usize) -> std::ops::Range<usize> {
    (i * input / output)..((i + 1) * input).div_ceil(output)
}

fn adaptive_ranges(
    h: usize,
    w: usize,
    [oh, ow]: [usize; 2],
) -> (Vec<std::ops::Range<usize>>, Vec<std::ops::Range<usize>>) {
    (
        (0..oh).map(|oy| adaptive_range(oy, h, oh)).collect(),
        (0..ow).map(|ox| adaptive_range(ox, w, ow)).collect(),
    )
}

#[cold]
fn adaptive_bin_mean_f64(
    xp: &[f32],
    w: usize,
    ys: std::ops::Range<usize>,
    xs: std::ops::Range<usize>,
) -> f32 {
    let denom = (ys.len() * xs.len()) as f64;
    let s: f64 = ys.flat_map(|yy| xp[yy * w + xs.start..yy * w + xs.end].iter().map(|&v| v as f64)).sum();
    (s / denom) as f32
}

pub(crate) fn adaptive_avg_pool2d(x: &[f32], (np, h, w): Planes, [oh, ow]: [usize; 2]) -> Vec<f32> {
    let mut out = alloc_uninit(np * oh * ow);
    if out.is_empty() || h * w == 0 {
        return out;
    }
    if oh == 1 && ow == 1 {
        let inv = 1.0 / (h * w) as f32;
        par_planes_init(
            &mut out,
            np,
            1,
            h * w,
            x.len(),
            || (),
            |_, pl, o| {
                let xp = &x[pl * h * w..(pl + 1) * h * w];
                let s = sum_slice(xp);
                o[0] = if s.is_finite() { s * inv } else { adaptive_bin_mean_f64(xp, w, 0..h, 0..w) };
            },
        );
        return out;
    }
    let (y_ranges, x_ranges) = adaptive_ranges(h, w, [oh, ow]);
    par_planes_init(&mut out, np, oh * ow, h * w, x.len(), Vec::new, |row_sum, pl, o| {
        let xp = &x[pl * h * w..(pl + 1) * h * w];
        row_sum.resize(w, 0.0);
        for (oy, ys) in y_ranges.iter().enumerate() {
            row_sum.copy_from_slice(&xp[ys.start * w..(ys.start + 1) * w]);
            ((ys.start + 1)..ys.end).for_each(|yy| row_ew::<0>(row_sum, &xp[yy * w..(yy + 1) * w], 0.0));
            let (orow, ylen) = (&mut o[oy * ow..(oy + 1) * ow], ys.len());
            for (ox, xs) in x_ranges.iter().enumerate() {
                let s = if xs.len() >= 16 {
                    sum_slice(&row_sum[xs.clone()])
                } else {
                    row_sum[xs.clone()].iter().sum()
                };
                orow[ox] = if s.is_finite() {
                    s / (ylen * xs.len()) as f32
                } else {
                    adaptive_bin_mean_f64(xp, w, ys.clone(), xs.clone())
                };
            }
        }
    });
    out
}

pub(crate) fn adaptive_avg_pool2d_backward(g: &[f32], (np, h, w): Planes, [oh, ow]: [usize; 2]) -> Vec<f32> {
    if np * h * w == 0 {
        return alloc_uninit(0);
    }
    if oh == 0 || ow == 0 {
        return alloc_zeroed(np * h * w);
    }
    if oh == 1 && ow == 1 {
        let (mut gx, inv) = (alloc_uninit(np * h * w), 1.0 / (h * w) as f32);
        let gx_len = gx.len();
        par_planes_init(&mut gx, np, h * w, h * w, gx_len, || (), |_, pl, gp| gp.fill(g[pl] * inv));
        return gx;
    }
    let mut gx = alloc_zeroed(np * h * w);
    let (y_ranges, x_ranges) = adaptive_ranges(h, w, [oh, ow]);
    let (disjoint_x, gx_len) = (x_ranges.windows(2).all(|p| p[0].end <= p[1].start), gx.len());
    par_planes_init(&mut gx, np, h * w, h * w, gx_len, Vec::new, |row_g, pl, gp| {
        let gs = &g[pl * oh * ow..(pl + 1) * oh * ow];
        if disjoint_x {
            row_g.resize(w, 0.0);
        }
        for (oy, ys) in y_ranges.iter().enumerate() {
            let (ylen, grow) = (ys.len(), &gs[oy * ow..(oy + 1) * ow]);
            if disjoint_x {
                x_ranges
                    .iter()
                    .enumerate()
                    .for_each(|(ox, xs)| row_g[xs.clone()].fill(grow[ox] / (ylen * xs.len()) as f32));
                ys.clone().for_each(|yy| row_ew::<0>(&mut gp[yy * w..(yy + 1) * w], row_g, 0.0));
            } else {
                for (ox, xs) in x_ranges.iter().enumerate() {
                    let v = grow[ox] / (ylen * xs.len()) as f32;
                    ys.clone()
                        .for_each(|yy| row_ew::<3>(&mut gp[yy * w + xs.start..yy * w + xs.end], &[], v));
                }
            }
        }
    });
    gx
}
