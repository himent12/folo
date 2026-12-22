//! Nearest-neighbour 2D upsampling, backward, and `2×2` space-to-depth with specialized AVX2 fast paths.

use rayon::prelude::*;

#[cfg(target_arch = "x86_64")]
use super::max_avx2::{dup_row2_avx2, upsample2x2_bwd_row_avx2};
use super::{Planes, par_planes_init};
#[cfg(target_arch = "x86_64")]
use crate::cpu::has_avx2;
use crate::cpu::{PAR_MIN, alloc_uninit, alloc_zeroed};

/// Write `dst[2*i] = dst[2*i + 1] = src[i]` (and also `d1` when `TWO_ROWS = true`).
#[inline]
fn dup_row2<const TWO_ROWS: bool>(src: &[f32], d0: &mut [f32], d1: &mut [f32]) {
    assert!(d0.len() == 2 * src.len() && (!TWO_ROWS || d1.len() == 2 * src.len()));
    // SAFETY: AVX2 detected when selected and lengths asserted above.
    let done = crate::cpu::simd_done!(
        x86: src.len() >= 8 && has_avx2() => unsafe { dup_row2_avx2::<TWO_ROWS>(src, d0, d1) },
        wasm: src.len() >= 4 => unsafe { super::wasm_simd::dup_row2_wasm::<TWO_ROWS>(src, d0, d1) },
    );
    for (i, &v) in src[done..].iter().enumerate() {
        let off = 2 * (done + i);
        (d0[off], d0[off + 1]) = (v, v);
        if TWO_ROWS {
            (d1[off], d1[off + 1]) = (v, v);
        }
    }
}

/// Write `dst[2*i] = dst[2*i + 1] = src[i]` for `i < src.len()`.
#[inline]
pub(super) fn duplicate_row2(src: &[f32], dst: &mut [f32]) {
    dup_row2::<false>(src, dst, &mut []);
}

pub(crate) fn upsample_nearest2d(x: &[f32], (np, h, w): Planes, [sh, sw]: [usize; 2]) -> Vec<f32> {
    let (oh, ow) = (h * sh, w * sw);
    let mut out = alloc_uninit(np * oh * ow);
    if out.is_empty() || h * w == 0 {
        return out;
    }
    let out_len = out.len();
    par_planes_init(
        &mut out,
        oh * ow,
        oh * ow,
        out_len,
        || (),
        |_, pl, o| {
            let xp = &x[pl * h * w..(pl + 1) * h * w];
            if sh == 2 && sw == 2 {
                for y in 0..h {
                    let (d0, d1) = o[2 * y * ow..(2 * y + 2) * ow].split_at_mut(ow);
                    dup_row2::<true>(&xp[y * w..(y + 1) * w], d0, d1);
                }
                return;
            }
            for y in 0..h {
                let first = &mut o[y * sh * ow..(y * sh + 1) * ow];
                for (xx, &v) in xp[y * w..(y + 1) * w].iter().enumerate() {
                    first[xx * sw..(xx + 1) * sw].fill(v);
                }
                for r in 1..sh {
                    let (head, tail) = o.split_at_mut((y * sh + r) * ow);
                    tail[..ow].copy_from_slice(&head[y * sh * ow..(y * sh + 1) * ow]);
                }
            }
        },
    );
    out
}

pub(crate) fn upsample_nearest2d_backward(g: &[f32], (np, h, w): Planes, [sh, sw]: [usize; 2]) -> Vec<f32> {
    let (oh, ow) = (h * sh, w * sw);
    if np * h * w == 0 {
        return alloc_uninit(0);
    }
    let fast2 = sh == 2 && sw == 2;
    let mut gx = if fast2 { alloc_uninit(np * h * w) } else { alloc_zeroed(np * h * w) };
    par_planes_init(
        &mut gx,
        h * w,
        h * w,
        g.len(),
        || (),
        |_, pl, gp| {
            let gs = &g[pl * oh * ow..(pl + 1) * oh * ow];
            if fast2 {
                for y in 0..h {
                    let (r0, r1) =
                        (&gs[2 * y * ow..(2 * y + 1) * ow], &gs[(2 * y + 1) * ow..(2 * y + 2) * ow]);
                    let dst = &mut gp[y * w..(y + 1) * w];
                    // SAFETY: AVX2 detected when selected.
                    let done = crate::cpu::simd_done!(
                        x86: w >= 8 && has_avx2() => unsafe { upsample2x2_bwd_row_avx2(r0, r1, dst) },
                        wasm: w >= 4 => unsafe { super::wasm_simd::upsample2x2_bwd_row_wasm(r0, r1, dst) },
                    );
                    for x in done..w {
                        dst[x] = (r0[2 * x] + r0[2 * x + 1]) + (r1[2 * x] + r1[2 * x + 1]);
                    }
                }
            } else {
                for oy in 0..oh {
                    let (row, dst) = (&gs[oy * ow..(oy + 1) * ow], &mut gp[(oy / sh) * w..(oy / sh + 1) * w]);
                    for (xx, d) in dst.iter_mut().enumerate() {
                        *d += row[xx * sw..(xx + 1) * sw].iter().sum::<f32>();
                    }
                }
            }
        },
    );
    gx
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn deinterleave_row_avx2(src: &[f32], even: &mut [f32], odd: &mut [f32]) -> usize {
    use std::arch::x86_64::*;
    let ((sc, _), (ec, _), (oc, _)) =
        (src.as_chunks::<16>(), even.as_chunks_mut::<8>(), odd.as_chunks_mut::<8>());
    for ((s, e), o) in sc.iter().zip(ec.iter_mut()).zip(oc.iter_mut()) {
        // SAFETY: `s` holds 16 floats and `e`, `o` each hold 8 floats.
        unsafe {
            let v0 = _mm256_loadu_ps(s.as_ptr());
            let v1 = _mm256_loadu_ps(s.as_ptr().add(8));
            let ev_raw = _mm256_shuffle_ps::<0x88>(v0, v1);
            let od_raw = _mm256_shuffle_ps::<0xDD>(v0, v1);
            let ev = _mm256_castsi256_ps(_mm256_permute4x64_epi64::<0xD8>(_mm256_castps_si256(ev_raw)));
            let od = _mm256_castsi256_ps(_mm256_permute4x64_epi64::<0xD8>(_mm256_castps_si256(od_raw)));
            _mm256_storeu_ps(e.as_mut_ptr(), ev);
            _mm256_storeu_ps(o.as_mut_ptr(), od);
        }
    }
    ec.len() * 8
}

/// Deinterleave `src` (length `2 * ow`) into `even[ox] = src[2*ox]` and `odd[ox] = src[2*ox + 1]`.
#[inline]
fn deinterleave_row(src: &[f32], even: &mut [f32], odd: &mut [f32]) {
    let ow = even.len();
    assert!(odd.len() == ow && src.len() == 2 * ow);
    #[cfg(target_arch = "x86_64")]
    // SAFETY: AVX2 detected when selected and slice lengths asserted above.
    let done = if ow >= 8 && has_avx2() { unsafe { deinterleave_row_avx2(src, even, odd) } } else { 0 };
    #[cfg(not(target_arch = "x86_64"))]
    let done = 0;
    for ox in done..ow {
        even[ox] = src[2 * ox];
        odd[ox] = src[2 * ox + 1];
    }
}

#[inline]
fn spd_rows(src: &[f32], d0: &mut [f32], d1: &mut [f32], d2: &mut [f32], d3: &mut [f32], ow: usize) {
    let w = 2 * ow;
    let rows = d0.len() / ow;
    for ry in 0..rows {
        let r_even = &src[(2 * ry) * w..(2 * ry + 1) * w];
        let r_odd = &src[(2 * ry + 1) * w..(2 * ry + 2) * w];
        deinterleave_row(r_even, &mut d0[ry * ow..(ry + 1) * ow], &mut d1[ry * ow..(ry + 1) * ow]);
        deinterleave_row(r_odd, &mut d2[ry * ow..(ry + 1) * ow], &mut d3[ry * ow..(ry + 1) * ow]);
    }
}

/// Lossless `2×2` space-to-depth on contiguous NCHW `[B, C, H, W] -> [B, 4·C, H/2, W/2]`
/// in block-major `[4, C]` order (`(0,0), (0,1), (1,0), (1,1)`).
pub(crate) fn space_to_depth_2x2(x: &[f32], (b, c, h, w): (usize, usize, usize, usize)) -> Vec<f32> {
    if b == 0 || c == 0 || h == 0 || w == 0 {
        return alloc_uninit(0);
    }
    let (oh, ow) = (h / 2, w / 2);
    let (hw, ohw) = (h * w, oh * ow);
    let total = b * 4 * c * ohw;
    let mut out = alloc_uninit(total);
    let threads = rayon::current_num_threads().max(1);
    let run_img = |(bi, dst_img): (usize, &mut [f32])| {
        let src_img = &x[bi * c * hw..(bi + 1) * c * hw];
        let (p0, rest) = dst_img.split_at_mut(c * ohw);
        let (p1, rest) = rest.split_at_mut(c * ohw);
        let (p2, p3) = rest.split_at_mut(c * ohw);
        for ch in 0..c {
            spd_rows(
                &src_img[ch * hw..(ch + 1) * hw],
                &mut p0[ch * ohw..(ch + 1) * ohw],
                &mut p1[ch * ohw..(ch + 1) * ohw],
                &mut p2[ch * ohw..(ch + 1) * ohw],
                &mut p3[ch * ohw..(ch + 1) * ohw],
                ow,
            );
        }
    };
    if total < PAR_MIN || threads <= 1 {
        out.chunks_exact_mut(4 * c * ohw).enumerate().for_each(run_img);
        return out;
    }
    if b >= threads * 2 {
        out.par_chunks_exact_mut(4 * c * ohw).enumerate().for_each(run_img);
        return out;
    }
    let n_planes = b * c;
    let bands_per_plane =
        if n_planes >= threads * 2 { 1 } else { (threads * 4).div_ceil(n_planes).clamp(1, oh) };
    let band_rows = oh.div_ceil(bands_per_plane).max(1);
    let band_elems = band_rows * ow;
    let src_band_elems = 2 * band_rows * w;
    let mut tasks = Vec::with_capacity(n_planes * bands_per_plane);
    for (bi, dst_img) in out.chunks_exact_mut(4 * c * ohw).enumerate() {
        let src_img = &x[bi * c * hw..(bi + 1) * c * hw];
        let (p0, rest) = dst_img.split_at_mut(c * ohw);
        let (p1, rest) = rest.split_at_mut(c * ohw);
        let (p2, p3) = rest.split_at_mut(c * ohw);
        let ch_iter = p0
            .chunks_exact_mut(ohw)
            .zip(p1.chunks_exact_mut(ohw))
            .zip(p2.chunks_exact_mut(ohw))
            .zip(p3.chunks_exact_mut(ohw));
        for (ch, (((d0, d1), d2), d3)) in ch_iter.enumerate() {
            let sp = &src_img[ch * hw..(ch + 1) * hw];
            for ((((sb, b0), b1), b2), b3) in sp
                .chunks(src_band_elems)
                .zip(d0.chunks_mut(band_elems))
                .zip(d1.chunks_mut(band_elems))
                .zip(d2.chunks_mut(band_elems))
                .zip(d3.chunks_mut(band_elems))
            {
                tasks.push((sb, b0, b1, b2, b3));
            }
        }
    }
    tasks.into_par_iter().for_each(|(sb, b0, b1, b2, b3)| spd_rows(sb, b0, b1, b2, b3, ow));
    out
}
