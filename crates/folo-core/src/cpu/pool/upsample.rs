//! Nearest-neighbour 2D upsampling and backward, with specialized AVX2 2x2 fast paths.

#[cfg(target_arch = "x86_64")]
use super::max_avx2::{dup_row2_avx2, upsample2x2_bwd_row_avx2};
use super::{Planes, par_planes_init};
#[cfg(target_arch = "x86_64")]
use crate::cpu::has_avx2;
use crate::cpu::{alloc_uninit, alloc_zeroed};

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
