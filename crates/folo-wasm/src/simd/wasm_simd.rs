//! WASM SIMD128 kernels for [`super`] (`-C target-feature=+simd128`).

use core::arch::wasm32::*;

use super::box_filter::{DIV_BITS, RoundDiv, hreduce_scalar};
use super::fit::{BITS, HALF, ONE, SHIFT, interp_px};

/// Strips alpha from 16 RGBA pixels (64 bytes) into 48 RGB bytes per iteration via three `u8x16_shuffle`s.
///
/// # Safety
/// `rgba.len() >= n * 4` and `out.len() >= n * 3`.
pub(super) unsafe fn rgba_to_rgb_simd128(rgba: &[u8], out: &mut [u8], n: usize) {
    let chunks = n / 16;
    let src_ptr = rgba.as_ptr();
    let dst_ptr = out.as_mut_ptr();
    for i in 0..chunks {
        // SAFETY: `i * 64 + 64 <= chunks * 64 <= n * 4 <= rgba.len()` and
        // `i * 48 + 48 <= chunks * 48 <= n * 3 <= out.len()`.
        unsafe {
            let sp = src_ptr.add(i * 64) as *const v128;
            let dp = dst_ptr.add(i * 48) as *mut v128;
            let v0 = v128_load(sp);
            let v1 = v128_load(sp.add(1));
            let v2 = v128_load(sp.add(2));
            let v3 = v128_load(sp.add(3));
            let o0 = u8x16_shuffle::<0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, 16, 17, 18, 20>(v0, v1);
            let o1 = u8x16_shuffle::<5, 6, 8, 9, 10, 12, 13, 14, 16, 17, 18, 20, 21, 22, 24, 25>(v1, v2);
            let o2 = u8x16_shuffle::<10, 12, 13, 14, 16, 17, 18, 20, 21, 22, 24, 25, 26, 28, 29, 30>(v2, v3);
            v128_store(dp, o0);
            v128_store(dp.add(1), o1);
            v128_store(dp.add(2), o2);
        }
    }
    let done = chunks * 16;
    for (dst, src) in
        out[done * 3..].as_chunks_mut::<3>().0.iter_mut().zip(rgba[done * 4..].as_chunks::<4>().0)
    {
        dst[0] = src[0];
        dst[1] = src[1];
        dst[2] = src[2];
    }
}

#[inline(always)]
fn unpack_rgba4_f32(v: v128, zero: v128, vscale: v128) -> (v128, v128, v128) {
    let r = u8x16_shuffle::<0, 16, 16, 16, 4, 16, 16, 16, 8, 16, 16, 16, 12, 16, 16, 16>(v, zero);
    let g = u8x16_shuffle::<1, 16, 16, 16, 5, 16, 16, 16, 9, 16, 16, 16, 13, 16, 16, 16>(v, zero);
    let b = u8x16_shuffle::<2, 16, 16, 16, 6, 16, 16, 16, 10, 16, 16, 16, 14, 16, 16, 16>(v, zero);
    (
        f32x4_mul(f32x4_convert_u32x4(r), vscale),
        f32x4_mul(f32x4_convert_u32x4(g), vscale),
        f32x4_mul(f32x4_convert_u32x4(b), vscale),
    )
}

#[inline(always)]
fn widen_u8x16_to_u32x4x4(bytes: v128) -> [v128; 4] {
    let lo16 = u16x8_extend_low_u8x16(bytes);
    let hi16 = u16x8_extend_high_u8x16(bytes);
    [
        u32x4_extend_low_u16x8(lo16),
        u32x4_extend_high_u16x8(lo16),
        u32x4_extend_low_u16x8(hi16),
        u32x4_extend_high_u16x8(hi16),
    ]
}

/// Converts an RGBA row to planar `f32 * scale`, 2×4-unrolled (8 pixels per iteration) + 4-pixel + tail.
///
/// # Safety
/// `src.len() == r.len() * 4` and `r.len() == g.len() == b.len()`.
pub(super) unsafe fn rgba_row_to_planar_f32_scale_simd128(
    src: &[u8],
    scale: f32,
    r: &mut [f32],
    g: &mut [f32],
    b: &mut [f32],
) {
    let n = r.len();
    let (zero, vscale) = (u8x16_splat(0), f32x4_splat(scale));
    let (sp, rp, gp, bp) = (src.as_ptr(), r.as_mut_ptr(), g.as_mut_ptr(), b.as_mut_ptr());
    let mut i = 0usize;
    let vec8 = n / 8 * 8;
    while i < vec8 {
        // SAFETY: `(i + 8) * 4 <= n * 4` and `i + 8 <= n`.
        unsafe {
            let (r0, g0, b0) = unpack_rgba4_f32(v128_load(sp.add(i * 4) as *const v128), zero, vscale);
            let (r1, g1, b1) = unpack_rgba4_f32(v128_load(sp.add(i * 4 + 16) as *const v128), zero, vscale);
            v128_store(rp.add(i) as *mut v128, r0);
            v128_store(rp.add(i + 4) as *mut v128, r1);
            v128_store(gp.add(i) as *mut v128, g0);
            v128_store(gp.add(i + 4) as *mut v128, g1);
            v128_store(bp.add(i) as *mut v128, b0);
            v128_store(bp.add(i + 4) as *mut v128, b1);
        }
        i += 8;
    }
    if i + 4 <= n {
        // SAFETY: `(i + 4) * 4 <= n * 4` and `i + 4 <= n`.
        unsafe {
            let (ru, gu, bu) = unpack_rgba4_f32(v128_load(sp.add(i * 4) as *const v128), zero, vscale);
            v128_store(rp.add(i) as *mut v128, ru);
            v128_store(gp.add(i) as *mut v128, gu);
            v128_store(bp.add(i) as *mut v128, bu);
        }
        i += 4;
    }
    for idx in i..n {
        let q = idx * 4;
        r[idx] = src[q] as f32 * scale;
        g[idx] = src[q + 1] as f32 * scale;
        b[idx] = src[q + 2] as f32 * scale;
    }
}

/// Shifts `u8` row elements into `u32` fixed point (`(s as u32) << BITS`), 16 bytes per iteration.
///
/// # Safety
/// `src.len() == dst.len()`.
pub(super) unsafe fn vshift_u8_to_u32_simd128(src: &[u8], dst: &mut [u32]) {
    let (n, chunks) = (src.len(), src.len() / 16);
    let (sp, dp) = (src.as_ptr(), dst.as_mut_ptr());
    for i in 0..chunks {
        // SAFETY: `i * 16 + 16 <= n == src.len() == dst.len()`.
        unsafe {
            let outp = dp.add(i * 16) as *mut v128;
            let widened = widen_u8x16_to_u32x4x4(v128_load(sp.add(i * 16) as *const v128));
            for (k, w) in widened.into_iter().enumerate() {
                v128_store(outp.add(k), u32x4_shl(w, BITS));
            }
        }
    }
    for i in chunks * 16..n {
        dst[i] = (src[i] as u32) << BITS;
    }
}

/// Blends two `u8` rows in `u32` fixed point (`t * (ONE - wy) + b * wy`), 16 bytes per iteration: each byte pair
/// is one lane of a 16-bit dot product (both weights are at most `ONE = 2048`).
///
/// # Safety
/// `top.len() == bot.len() == dst.len()`, and `wy <= ONE`.
pub(super) unsafe fn vblend_u8_to_u32_simd128(top: &[u8], bot: &[u8], wy: u32, dst: &mut [u32]) {
    let n = top.len();
    let chunks = n / 16;
    let w0 = ONE - wy;
    let weights = u32x4_splat(w0 | (wy << 16));
    let (tp, bp, dp) = (top.as_ptr(), bot.as_ptr(), dst.as_mut_ptr());
    for i in 0..chunks {
        // SAFETY: `i * 16 + 16 <= n`.
        unsafe {
            let t = v128_load(tp.add(i * 16) as *const v128);
            let b = v128_load(bp.add(i * 16) as *const v128);
            let lo = u8x16_shuffle::<0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23>(t, b);
            let hi = u8x16_shuffle::<8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31>(t, b);
            let outp = dp.add(i * 16) as *mut v128;
            v128_store(outp, i32x4_dot_i16x8(u16x8_extend_low_u8x16(lo), weights));
            v128_store(outp.add(1), i32x4_dot_i16x8(u16x8_extend_high_u8x16(lo), weights));
            v128_store(outp.add(2), i32x4_dot_i16x8(u16x8_extend_low_u8x16(hi), weights));
            v128_store(outp.add(3), i32x4_dot_i16x8(u16x8_extend_high_u8x16(hi), weights));
        }
    }
    for i in chunks * 16..n {
        dst[i] = top[i] as u32 * w0 + bot[i] as u32 * wy;
    }
}

/// Horizontally interpolates 4 output pixels of a vertically blended `[R, G, B, _]` `u32` row into one rounded
/// `u32x4` per pixel. `a * (ONE - w) + b * w` is `(a << BITS) + (b - a) * w`, which needs one multiply.
///
/// # Safety
/// `k + 4 <= x0.len() == wx.len()`, and every `x0[i] as usize * 4 + 8` is at most the length of the row at `vp`.
#[inline(always)]
unsafe fn interp4(vp: *const u32, x0: &[u32], wx: &[u32], k: usize) -> [v128; 4] {
    let half = u32x4_splat(HALF);
    let one = |i: usize| {
        // SAFETY: the caller guarantees `i < x0.len()` and that both pixels lie inside the row.
        unsafe {
            let p = vp.add(*x0.get_unchecked(i) as usize * 4) as *const v128;
            let (a, b) = (v128_load(p), v128_load(p.add(1)));
            let step = i32x4_mul(i32x4_sub(b, a), u32x4_splat(*wx.get_unchecked(i)));
            u32x4_shr(i32x4_add(i32x4_add(u32x4_shl(a, BITS), step), half), SHIFT)
        }
    };
    [one(k), one(k + 1), one(k + 2), one(k + 3)]
}

/// Horizontally interpolates a vertically blended row into planar `f32 * scale`, 4 destination pixels per iteration
/// with an in-register 4x3 transpose.
///
/// # Safety
/// Every `x0[i] as usize * 4 + 8 <= v.len()`, and `r.len() == g.len() == b.len() == x0.len() == wx.len()`.
pub(super) unsafe fn hinterp_to_planar_f32_scale(
    v: &[u32],
    x0: &[u32],
    wx: &[u32],
    scale: f32,
    r: &mut [f32],
    g: &mut [f32],
    b: &mut [f32],
) {
    let (n, vscale) = (r.len(), f32x4_splat(scale));
    let chunks = n / 4;
    let (rp, gp, bp) = (r.as_mut_ptr(), g.as_mut_ptr(), b.as_mut_ptr());
    for k in (0..chunks * 4).step_by(4) {
        // SAFETY: `k + 4 <= n`, and the caller validated the taps.
        unsafe {
            let [q0, q1, q2, q3] = interp4(v.as_ptr(), x0, wx, k);
            let t0 = u32x4_shuffle::<0, 4, 1, 5>(q0, q1);
            let t1 = u32x4_shuffle::<0, 4, 1, 5>(q2, q3);
            let t2 = u32x4_shuffle::<2, 6, 3, 7>(q0, q1);
            let t3 = u32x4_shuffle::<2, 6, 3, 7>(q2, q3);
            let r_u32 = u32x4_shuffle::<0, 1, 4, 5>(t0, t1);
            let g_u32 = u32x4_shuffle::<2, 3, 6, 7>(t0, t1);
            let b_u32 = u32x4_shuffle::<0, 1, 4, 5>(t2, t3);
            v128_store(rp.add(k) as *mut v128, f32x4_mul(f32x4_convert_u32x4(r_u32), vscale));
            v128_store(gp.add(k) as *mut v128, f32x4_mul(f32x4_convert_u32x4(g_u32), vscale));
            v128_store(bp.add(k) as *mut v128, f32x4_mul(f32x4_convert_u32x4(b_u32), vscale));
        }
    }
    for i in chunks * 4..n {
        [r[i], g[i], b[i]] = interp_px(v, x0[i], wx[i]).map(|p| p as f32 * scale);
    }
}

/// Horizontally interpolates a vertically blended row into interleaved RGB bytes, 4 destination pixels per iteration.
///
/// # Safety
/// Every `x0[i] as usize * 4 + 8 <= v.len()`, and `out.len() == 3 * x0.len() == 3 * wx.len()`.
pub(super) unsafe fn hinterp_to_rgb(v: &[u32], x0: &[u32], wx: &[u32], out: &mut [u8]) {
    let n = x0.len();
    let chunks = n / 4;
    let op = out.as_mut_ptr();
    for k in (0..chunks * 4).step_by(4) {
        // SAFETY: `k + 4 <= n`, the caller validated the taps, and the 8 + 4 bytes written end at `3 * k + 12 <= 3 * n`.
        unsafe {
            let [q0, q1, q2, q3] = interp4(v.as_ptr(), x0, wx, k);
            let rgba = u8x16_narrow_i16x8(u16x8_narrow_i32x4(q0, q1), u16x8_narrow_i32x4(q2, q3));
            let rgb = u8x16_shuffle::<0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, 3, 3, 3, 3>(rgba, rgba);
            v128_store64_lane::<0>(rgb, op.add(k * 3) as *mut u64);
            v128_store32_lane::<2>(rgb, op.add(k * 3 + 8) as *mut u32);
        }
    }
    for i in chunks * 4..n {
        out[i * 3..i * 3 + 3].copy_from_slice(&interp_px(v, x0[i], wx[i]).map(|p| p as u8));
    }
}

/// Column sums of `rows.len() / stride` consecutive `u8` rows into `u16`, 16 columns at a time so each running sum
/// stays in registers.
///
/// # Safety
/// `sums.len() == stride`, `rows.len()` is a multiple of `stride`, and there are at most 257 rows (`u16` sums).
pub(super) unsafe fn sum_rows_u8_to_u16(rows: &[u8], stride: usize, sums: &mut [u16]) {
    let ny = rows.len() / stride;
    let chunks = stride / 16;
    let (rp, sp) = (rows.as_ptr(), sums.as_mut_ptr());
    for i in 0..chunks {
        let (mut lo, mut hi) = (u16x8_splat(0), u16x8_splat(0));
        // SAFETY: `y * stride + i * 16 + 16 <= rows.len()` and `i * 16 + 16 <= stride == sums.len()`.
        unsafe {
            for y in 0..ny {
                let px = v128_load(rp.add(y * stride + i * 16) as *const v128);
                lo = u16x8_add(lo, u16x8_extend_low_u8x16(px));
                hi = u16x8_add(hi, u16x8_extend_high_u8x16(px));
            }
            v128_store(sp.add(i * 16) as *mut v128, lo);
            v128_store(sp.add(i * 16 + 8) as *mut v128, hi);
        }
    }
    for i in chunks * 16..stride {
        sums[i] = (0..ny).map(|y| rows[y * stride + i] as u16).sum();
    }
}

/// Sums `fx` columns of `[R, G, B, _]` `u16` sums per output pixel and divides by the block size, 4 output pixels per
/// iteration (blocks too large for the reciprocal divide in scalar code). The fourth output byte is unspecified.
///
/// # Safety
/// `fx >= 1` and `sums.len() >= out.len() * fx` with `out.len()` a multiple of 4.
pub(super) unsafe fn box_hreduce_u16(sums: &[u16], fx: usize, div: RoundDiv, out: &mut [u8]) {
    let Some(mul) = div.mul else { return hreduce_scalar(sums, fx, div, out) };
    let (half, vmul) = (u32x4_splat(div.half), u32x4_splat(mul));
    let (sp, op) = (sums.as_ptr(), out.as_mut_ptr());
    let pw = out.len() / 4;
    // SAFETY (all closures): block `ox < pw` covers `u16`s `ox * fx * 4 .. (ox + 1) * fx * 4 <= sums.len()`.
    let block = |ox: usize| unsafe {
        let p = sp.add(ox * fx * 4);
        let mut acc = u32x4_splat(0);
        for x in 0..fx / 2 {
            let two = v128_load(p.add(x * 8) as *const v128);
            acc = u32x4_add(acc, u32x4_add(u32x4_extend_low_u16x8(two), u32x4_extend_high_u16x8(two)));
        }
        if fx % 2 == 1 {
            acc = u32x4_add(acc, u32x4_load_extend_u16x4(p.add((fx - 1) * 4)));
        }
        acc
    };
    let quot = |sum: v128| u32x4_shr(u32x4_mul(u32x4_add(sum, half), vmul), DIV_BITS);
    let pack =
        |q: [v128; 4]| u8x16_narrow_i16x8(u16x8_narrow_i32x4(q[0], q[1]), u16x8_narrow_i32x4(q[2], q[3]));
    // Pairs of blocks of 2 and 3 pixels, the ratios of 720p and 1080p into a 640 canvas, straight from shuffles.
    let pair = |ox: usize| unsafe {
        let p = sp.add(ox * fx * 4) as *const v128;
        let s = if fx == 2 {
            let (v0, v1) = (v128_load(p), v128_load(p.add(1)));
            u16x8_add(u64x2_shuffle::<0, 2>(v0, v1), u64x2_shuffle::<1, 3>(v0, v1))
        } else {
            let (v0, v1, v2) = (v128_load(p), v128_load(p.add(1)), v128_load(p.add(2)));
            let ends = u16x8_add(u64x2_shuffle::<0, 3>(v0, v1), u64x2_shuffle::<0, 3>(v1, v2));
            u16x8_add(ends, u64x2_shuffle::<1, 2>(v0, v2))
        };
        [u32x4_extend_low_u16x8(s), u32x4_extend_high_u16x8(s)]
    };
    // A block of at most 257 pixels sums inside `u16` (`257 * 255 == u16::MAX`).
    let in_u16 = matches!(fx, 2 | 3) && div.n <= 257;
    let quads = pw / 4;
    for i in 0..quads {
        let ox = i * 4;
        let sums4 = if in_u16 {
            let ([a, b], [c, d]) = (pair(ox), pair(ox + 2));
            [a, b, c, d]
        } else {
            [block(ox), block(ox + 1), block(ox + 2), block(ox + 3)]
        };
        // SAFETY: `ox * 4 + 16 <= out.len()`.
        unsafe { v128_store(op.add(ox * 4) as *mut v128, pack(sums4.map(quot))) };
    }
    hreduce_scalar(&sums[quads * 4 * fx * 4..], fx, div, &mut out[quads * 16..]);
}

/// Widens 16 RGB pixels (48 bytes) to opaque RGBA (64 bytes) per iteration.
///
/// # Safety
/// `rgb.len() >= n * 3` and `out.len() >= n * 4`.
pub(super) unsafe fn rgb_to_rgba_simd128(rgb: &[u8], out: &mut [u8], n: usize) {
    let (sp, dp, alpha) = (rgb.as_ptr(), out.as_mut_ptr(), u32x4_splat(0xFF00_0000));
    let widen = |v: v128| {
        let px = u8x16_shuffle::<0, 1, 2, 2, 3, 4, 5, 5, 6, 7, 8, 8, 9, 10, 11, 11>(v, v);
        v128_or(px, alpha)
    };
    let chunks = n / 16;
    for i in 0..chunks {
        // SAFETY: `i * 48 + 48 <= n * 3` and `i * 64 + 64 <= n * 4`.
        unsafe {
            let (p, q) = (sp.add(i * 48) as *const v128, dp.add(i * 64) as *mut v128);
            let (v0, v1, v2) = (v128_load(p), v128_load(p.add(1)), v128_load(p.add(2)));
            v128_store(q, widen(v0));
            v128_store(
                q.add(1),
                widen(u8x16_shuffle::<12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27>(
                    v0, v1,
                )),
            );
            v128_store(
                q.add(2),
                widen(u8x16_shuffle::<8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23>(v1, v2)),
            );
            v128_store(
                q.add(3),
                widen(u8x16_shuffle::<4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 15, 15, 15, 15>(v2, v2)),
            );
        }
    }
    super::rgb_to_rgba_scalar(&rgb[chunks * 48..n * 3], &mut out[chunks * 64..n * 4]);
}

/// Packs planar `[-1, 1]` `f32` pixels into opaque RGBA, 4 pixels per iteration: non-finite values become 0, like
/// `folo_world`'s scalar `neg_one_to_u8`.
///
/// # Safety
/// `r.len() == g.len() == b.len()` and `out.len() == r.len() * 4`.
pub(super) unsafe fn neg_one_planar_to_rgba_simd128(
    r: &[f32],
    g: &[f32],
    b: &[f32],
    out: &mut [u8],
) -> usize {
    let (rp, gp, bp, op) = (r.as_ptr(), g.as_ptr(), b.as_ptr(), out.as_mut_ptr());
    let (one, half) = (f32x4_splat(1.0), f32x4_splat(0.5));
    let to_u8 = |v: v128| {
        let finite = f32x4_lt(f32x4_abs(v), f32x4_splat(f32::INFINITY));
        let c = f32x4_pmin(f32x4_pmax(v, f32x4_splat(-1.0)), one);
        // The scalar expression, operation by operation; the sum is in `0.5..=255.5`, so truncation is `floor`.
        let x = f32x4_add(f32x4_mul(f32x4_mul(f32x4_add(c, one), half), f32x4_splat(255.0)), half);
        v128_and(i32x4_trunc_sat_f32x4(x), finite)
    };
    let done = r.len() / 4 * 4;
    for i in (0..done).step_by(4) {
        // SAFETY: `i + 4 <= r.len()` and `i * 4 + 16 <= out.len()`.
        unsafe {
            let [rv, gv, bv] = [rp, gp, bp].map(|p| to_u8(v128_load(p.add(i) as *const v128)));
            let rgb = v128_or(rv, v128_or(u32x4_shl(gv, 8), u32x4_shl(bv, 16)));
            v128_store(op.add(i * 4) as *mut v128, v128_or(rgb, u32x4_splat(0xFF00_0000)));
        }
    }
    done
}

/// Reverses one RGBA row (`w` 4-byte pixels) using SIMD128 `u32x4_shuffle::<3, 2, 1, 0>` (4 pixels per step).
///
/// # Safety
/// `src.len() == w * 4` and `dst.len() == w * 4`.
pub(super) unsafe fn flip_rgba_row_simd128(src: &[u8], dst: &mut [u8], w: usize) {
    let sp = src.as_ptr();
    let dp = dst.as_mut_ptr();
    let mut x = 0usize;
    while x + 4 <= w {
        let src_off = (w - x - 4) * 4;
        let dst_off = x * 4;
        // SAFETY: `src_off + 16 <= w * 4` and `dst_off + 16 <= w * 4`.
        unsafe {
            let v = v128_load(sp.add(src_off) as *const v128);
            let rev = u32x4_shuffle::<3, 2, 1, 0>(v, v);
            v128_store(dp.add(dst_off) as *mut v128, rev);
        }
        x += 4;
    }
    while x < w {
        let s = (w - 1 - x) * 4;
        let d = x * 4;
        dst[d..d + 4].copy_from_slice(&src[s..s + 4]);
        x += 1;
    }
}
