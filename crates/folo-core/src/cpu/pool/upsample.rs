//! Nearest-neighbour 2D upsampling and backward, with specialized AVX2 2x2 fast paths.

#[cfg(target_arch = "x86_64")]
use super::has_avx2;
use super::{Planes, par_planes_init};
use crate::cpu::{alloc_uninit, alloc_zeroed};

/// Write `dst[2*i] = dst[2*i + 1] = src[i]` (and also `d1` when `TWO_ROWS = true`).
#[inline]
fn dup_row2<const TWO_ROWS: bool>(src: &[f32], d0: &mut [f32], d1: &mut [f32]) {
    assert!(d0.len() == 2 * src.len() && (!TWO_ROWS || d1.len() == 2 * src.len()));
    // SAFETY: AVX2 detected when selected and lengths asserted above.
    let done = crate::cpu::simd_done!(
        x86: src.len() >= 8 && has_avx2() => unsafe { dup_row2_avx2::<TWO_ROWS>(src, d0, d1) },
        wasm: src.len() >= 4 => super::wasm_simd::dup_row2_wasm::<TWO_ROWS>(src, d0, d1),
    );
    for (i, &v) in src[done..].iter().enumerate() {
        let off = 2 * (done + i);
        (d0[off], d0[off + 1]) = (v, v);
        if TWO_ROWS {
            (d1[off], d1[off + 1]) = (v, v);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn dup_row2_avx2<const TWO_ROWS: bool>(src: &[f32], d0: &mut [f32], d1: &mut [f32]) -> usize {
    use std::arch::x86_64::*;
    let (sc, _) = src.as_chunks::<8>();
    for (idx, s) in sc.iter().enumerate() {
        // SAFETY: `s` is 8 floats and `d0` (and `d1` when `TWO_ROWS`) have length `2 * src.len()`.
        unsafe {
            let v = _mm256_loadu_ps(s.as_ptr());
            let (lo, hi) = (_mm256_unpacklo_ps(v, v), _mm256_unpackhi_ps(v, v));
            let (o0, o1) = (_mm256_permute2f128_ps::<0x20>(lo, hi), _mm256_permute2f128_ps::<0x31>(lo, hi));
            let p0 = d0.as_mut_ptr().add(idx * 16);
            _mm256_storeu_ps(p0, o0);
            _mm256_storeu_ps(p0.add(8), o1);
            if TWO_ROWS {
                let p1 = d1.as_mut_ptr().add(idx * 16);
                _mm256_storeu_ps(p1, o0);
                _mm256_storeu_ps(p1.add(8), o1);
            }
        }
    }
    sc.len() * 8
}

/// Write `dst[2*i] = dst[2*i + 1] = src[i]` for `i < src.len()`.
#[inline]
pub(super) fn duplicate_row2(src: &[f32], dst: &mut [f32]) {
    dup_row2::<false>(src, dst, &mut []);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn upsample2x2_bwd_row_avx2(r0: &[f32], r1: &[f32], dst: &mut [f32]) -> usize {
    use std::arch::x86_64::*;
    let ((dc, _), (r0c, _), (r1c, _)) =
        (dst.as_chunks_mut::<8>(), r0.as_chunks::<16>(), r1.as_chunks::<16>());
    for ((d, p0), p1) in dc.iter_mut().zip(r0c).zip(r1c) {
        // SAFETY: `p0` and `p1` are 16 floats and `d` is 8 floats.
        unsafe {
            let hsum = |p: *const f32| {
                let h = _mm256_hadd_ps(_mm256_loadu_ps(p), _mm256_loadu_ps(p.add(8)));
                _mm256_castsi256_ps(_mm256_permute4x64_epi64::<0xD8>(_mm256_castps_si256(h)))
            };
            _mm256_storeu_ps(d.as_mut_ptr(), _mm256_add_ps(hsum(p0.as_ptr()), hsum(p1.as_ptr())));
        }
    }
    dc.len() * 8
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
        np,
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
        np,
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
                        wasm: w >= 4 => super::wasm_simd::upsample2x2_bwd_row_wasm(r0, r1, dst),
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
