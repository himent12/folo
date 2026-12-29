//! x86-64 AVX2/FMA SIMD kernels for 2-D RoPE and fused QKV + QK-RMSNorm + 2-D RoPE.

use std::arch::x86_64::*;

use super::kernels::{RopeRow, RopeTables, norm_head_cold, rotate_2d_head_scalar};

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn hsum8(v: __m256) -> f32 {
    let hi = _mm256_extractf128_ps::<1>(v);
    let lo = _mm256_castps256_ps128(v);
    let s4 = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(s4);
    let s2 = _mm_add_ps(s4, shuf);
    let hi1 = _mm_movehl_ps(shuf, s2);
    _mm_cvtss_f32(_mm_add_ss(s2, hi1))
}

/// Exact non-FMA AVX2 2-D rotation for one head (`0 ULP` parity with scalar `a * c - b * s`, `a * s + b * c`).
#[target_feature(enable = "avx2")]
pub(super) unsafe fn rotate_2d_head_avx2<const INV: bool>(
    src: &[f32],
    dst: &mut [f32],
    q: usize,
    ch_r: &[f32],
    sh_r: &[f32],
    cw_r: &[f32],
    sw_r: &[f32],
) {
    let (sp, dp) = (src.as_ptr(), dst.as_mut_ptr());
    let (chp, shp, cwp, swp) = (ch_r.as_ptr(), sh_r.as_ptr(), cw_r.as_ptr(), sw_r.as_ptr());
    let neg0_8 = _mm256_set1_ps(-0.0f32);
    let neg0_4 = _mm_set1_ps(-0.0f32);
    let mut j = 0usize;
    // SAFETY: `src`/`dst` have length `4 * q`, tables have length `q`, and each loop checks bounds.
    unsafe {
        while j + 8 <= q {
            let a = _mm256_loadu_ps(sp.add(j));
            let b = _mm256_loadu_ps(sp.add(q + j));
            let c = _mm256_loadu_ps(chp.add(j));
            let mut s = _mm256_loadu_ps(shp.add(j));
            if INV {
                s = _mm256_xor_ps(s, neg0_8);
            }
            _mm256_storeu_ps(dp.add(j), _mm256_sub_ps(_mm256_mul_ps(a, c), _mm256_mul_ps(b, s)));
            _mm256_storeu_ps(dp.add(q + j), _mm256_add_ps(_mm256_mul_ps(a, s), _mm256_mul_ps(b, c)));

            let a = _mm256_loadu_ps(sp.add(2 * q + j));
            let b = _mm256_loadu_ps(sp.add(3 * q + j));
            let c = _mm256_loadu_ps(cwp.add(j));
            let mut s = _mm256_loadu_ps(swp.add(j));
            if INV {
                s = _mm256_xor_ps(s, neg0_8);
            }
            _mm256_storeu_ps(dp.add(2 * q + j), _mm256_sub_ps(_mm256_mul_ps(a, c), _mm256_mul_ps(b, s)));
            _mm256_storeu_ps(dp.add(3 * q + j), _mm256_add_ps(_mm256_mul_ps(a, s), _mm256_mul_ps(b, c)));
            j += 8;
        }
        if j + 4 <= q {
            let a = _mm_loadu_ps(sp.add(j));
            let b = _mm_loadu_ps(sp.add(q + j));
            let c = _mm_loadu_ps(chp.add(j));
            let mut s = _mm_loadu_ps(shp.add(j));
            if INV {
                s = _mm_xor_ps(s, neg0_4);
            }
            _mm_storeu_ps(dp.add(j), _mm_sub_ps(_mm_mul_ps(a, c), _mm_mul_ps(b, s)));
            _mm_storeu_ps(dp.add(q + j), _mm_add_ps(_mm_mul_ps(a, s), _mm_mul_ps(b, c)));

            let a = _mm_loadu_ps(sp.add(2 * q + j));
            let b = _mm_loadu_ps(sp.add(3 * q + j));
            let c = _mm_loadu_ps(cwp.add(j));
            let mut s = _mm_loadu_ps(swp.add(j));
            if INV {
                s = _mm_xor_ps(s, neg0_4);
            }
            _mm_storeu_ps(dp.add(2 * q + j), _mm_sub_ps(_mm_mul_ps(a, c), _mm_mul_ps(b, s)));
            _mm_storeu_ps(dp.add(3 * q + j), _mm_add_ps(_mm_mul_ps(a, s), _mm_mul_ps(b, c)));
            j += 4;
        }
    }
    while j < q {
        let (a, b, c) = (src[j], src[q + j], ch_r[j]);
        let s = if INV { -sh_r[j] } else { sh_r[j] };
        dst[j] = a * c - b * s;
        dst[q + j] = a * s + b * c;
        let (a, b, c) = (src[2 * q + j], src[3 * q + j], cw_r[j]);
        let s = if INV { -sw_r[j] } else { sw_r[j] };
        dst[2 * q + j] = a * c - b * s;
        dst[3 * q + j] = a * s + b * c;
        j += 1;
    }
}

/// AVX2 `rope2d` over `row_count` contiguous spatial rows (`[gw, d]` each), hoisting Y-axis cos/sin
/// tables into registers across all `gw` tokens for common head dimensions (`d = 32, 48, 64`).
#[target_feature(enable = "avx2")]
pub(super) unsafe fn rope2d_rows_avx2<const INV: bool>(
    src: &[f32],
    dst: &mut [f32],
    tabs: &RopeTables<'_>,
    row0: usize,
    row_count: usize,
    d: usize,
) {
    let (gh, gw, q) = (tabs.gh, tabs.gw, tabs.q);
    let row_len = gw * d;
    let neg0_8 = _mm256_set1_ps(-0.0f32);
    let neg0_4 = _mm_set1_ps(-0.0f32);
    for r in 0..row_count {
        let yi = (row0 + r) % gh;
        let (ch_r, sh_r) = (&tabs.ch[yi * q..(yi + 1) * q], &tabs.sh[yi * q..(yi + 1) * q]);
        let src_row = &src[r * row_len..(r + 1) * row_len];
        let dst_row = &mut dst[r * row_len..(r + 1) * row_len];
        // SAFETY: `d == 4 * q`, `src_row`/`dst_row` have length `gw * d`, tables match `[gh, q]`/`[gw, q]`.
        unsafe {
            match q {
                16 => {
                    let ch0 = _mm256_loadu_ps(ch_r.as_ptr());
                    let ch1 = _mm256_loadu_ps(ch_r.as_ptr().add(8));
                    let mut sh0 = _mm256_loadu_ps(sh_r.as_ptr());
                    let mut sh1 = _mm256_loadu_ps(sh_r.as_ptr().add(8));
                    if INV {
                        sh0 = _mm256_xor_ps(sh0, neg0_8);
                        sh1 = _mm256_xor_ps(sh1, neg0_8);
                    }
                    for xi in 0..gw {
                        let sp = src_row.as_ptr().add(xi * 64);
                        let dp = dst_row.as_mut_ptr().add(xi * 64);
                        let (a0, b0) = (_mm256_loadu_ps(sp), _mm256_loadu_ps(sp.add(16)));
                        _mm256_storeu_ps(dp, _mm256_sub_ps(_mm256_mul_ps(a0, ch0), _mm256_mul_ps(b0, sh0)));
                        _mm256_storeu_ps(
                            dp.add(16),
                            _mm256_add_ps(_mm256_mul_ps(a0, sh0), _mm256_mul_ps(b0, ch0)),
                        );
                        let (a1, b1) = (_mm256_loadu_ps(sp.add(8)), _mm256_loadu_ps(sp.add(24)));
                        _mm256_storeu_ps(
                            dp.add(8),
                            _mm256_sub_ps(_mm256_mul_ps(a1, ch1), _mm256_mul_ps(b1, sh1)),
                        );
                        _mm256_storeu_ps(
                            dp.add(24),
                            _mm256_add_ps(_mm256_mul_ps(a1, sh1), _mm256_mul_ps(b1, ch1)),
                        );

                        let cwp = tabs.cw.as_ptr().add(xi * 16);
                        let swp = tabs.sw.as_ptr().add(xi * 16);
                        let cw0 = _mm256_loadu_ps(cwp);
                        let mut sw0 = _mm256_loadu_ps(swp);
                        if INV {
                            sw0 = _mm256_xor_ps(sw0, neg0_8);
                        }
                        let (a2, b2) = (_mm256_loadu_ps(sp.add(32)), _mm256_loadu_ps(sp.add(48)));
                        _mm256_storeu_ps(
                            dp.add(32),
                            _mm256_sub_ps(_mm256_mul_ps(a2, cw0), _mm256_mul_ps(b2, sw0)),
                        );
                        _mm256_storeu_ps(
                            dp.add(48),
                            _mm256_add_ps(_mm256_mul_ps(a2, sw0), _mm256_mul_ps(b2, cw0)),
                        );
                        let cw1 = _mm256_loadu_ps(cwp.add(8));
                        let mut sw1 = _mm256_loadu_ps(swp.add(8));
                        if INV {
                            sw1 = _mm256_xor_ps(sw1, neg0_8);
                        }
                        let (a3, b3) = (_mm256_loadu_ps(sp.add(40)), _mm256_loadu_ps(sp.add(56)));
                        _mm256_storeu_ps(
                            dp.add(40),
                            _mm256_sub_ps(_mm256_mul_ps(a3, cw1), _mm256_mul_ps(b3, sw1)),
                        );
                        _mm256_storeu_ps(
                            dp.add(56),
                            _mm256_add_ps(_mm256_mul_ps(a3, sw1), _mm256_mul_ps(b3, cw1)),
                        );
                    }
                }
                12 => {
                    let ch0 = _mm256_loadu_ps(ch_r.as_ptr());
                    let ch1 = _mm_loadu_ps(ch_r.as_ptr().add(8));
                    let mut sh0 = _mm256_loadu_ps(sh_r.as_ptr());
                    let mut sh1 = _mm_loadu_ps(sh_r.as_ptr().add(8));
                    if INV {
                        sh0 = _mm256_xor_ps(sh0, neg0_8);
                        sh1 = _mm_xor_ps(sh1, neg0_4);
                    }
                    for xi in 0..gw {
                        let sp = src_row.as_ptr().add(xi * 48);
                        let dp = dst_row.as_mut_ptr().add(xi * 48);
                        let (a0, b0) = (_mm256_loadu_ps(sp), _mm256_loadu_ps(sp.add(12)));
                        _mm256_storeu_ps(dp, _mm256_sub_ps(_mm256_mul_ps(a0, ch0), _mm256_mul_ps(b0, sh0)));
                        _mm256_storeu_ps(
                            dp.add(12),
                            _mm256_add_ps(_mm256_mul_ps(a0, sh0), _mm256_mul_ps(b0, ch0)),
                        );
                        let (a1, b1) = (_mm_loadu_ps(sp.add(8)), _mm_loadu_ps(sp.add(20)));
                        _mm_storeu_ps(dp.add(8), _mm_sub_ps(_mm_mul_ps(a1, ch1), _mm_mul_ps(b1, sh1)));
                        _mm_storeu_ps(dp.add(20), _mm_add_ps(_mm_mul_ps(a1, sh1), _mm_mul_ps(b1, ch1)));

                        let cwp = tabs.cw.as_ptr().add(xi * 12);
                        let swp = tabs.sw.as_ptr().add(xi * 12);
                        let (cw0, cw1) = (_mm256_loadu_ps(cwp), _mm_loadu_ps(cwp.add(8)));
                        let (mut sw0, mut sw1) = (_mm256_loadu_ps(swp), _mm_loadu_ps(swp.add(8)));
                        if INV {
                            sw0 = _mm256_xor_ps(sw0, neg0_8);
                            sw1 = _mm_xor_ps(sw1, neg0_4);
                        }
                        let (a2, b2) = (_mm256_loadu_ps(sp.add(24)), _mm256_loadu_ps(sp.add(36)));
                        _mm256_storeu_ps(
                            dp.add(24),
                            _mm256_sub_ps(_mm256_mul_ps(a2, cw0), _mm256_mul_ps(b2, sw0)),
                        );
                        _mm256_storeu_ps(
                            dp.add(36),
                            _mm256_add_ps(_mm256_mul_ps(a2, sw0), _mm256_mul_ps(b2, cw0)),
                        );
                        let (a3, b3) = (_mm_loadu_ps(sp.add(32)), _mm_loadu_ps(sp.add(44)));
                        _mm_storeu_ps(dp.add(32), _mm_sub_ps(_mm_mul_ps(a3, cw1), _mm_mul_ps(b3, sw1)));
                        _mm_storeu_ps(dp.add(44), _mm_add_ps(_mm_mul_ps(a3, sw1), _mm_mul_ps(b3, cw1)));
                    }
                }
                8 => {
                    let ch0 = _mm256_loadu_ps(ch_r.as_ptr());
                    let mut sh0 = _mm256_loadu_ps(sh_r.as_ptr());
                    if INV {
                        sh0 = _mm256_xor_ps(sh0, neg0_8);
                    }
                    for xi in 0..gw {
                        let sp = src_row.as_ptr().add(xi * 32);
                        let dp = dst_row.as_mut_ptr().add(xi * 32);
                        let (a0, b0) = (_mm256_loadu_ps(sp), _mm256_loadu_ps(sp.add(8)));
                        _mm256_storeu_ps(dp, _mm256_sub_ps(_mm256_mul_ps(a0, ch0), _mm256_mul_ps(b0, sh0)));
                        _mm256_storeu_ps(
                            dp.add(8),
                            _mm256_add_ps(_mm256_mul_ps(a0, sh0), _mm256_mul_ps(b0, ch0)),
                        );
                        let cw0 = _mm256_loadu_ps(tabs.cw.as_ptr().add(xi * 8));
                        let mut sw0 = _mm256_loadu_ps(tabs.sw.as_ptr().add(xi * 8));
                        if INV {
                            sw0 = _mm256_xor_ps(sw0, neg0_8);
                        }
                        let (a1, b1) = (_mm256_loadu_ps(sp.add(16)), _mm256_loadu_ps(sp.add(24)));
                        _mm256_storeu_ps(
                            dp.add(16),
                            _mm256_sub_ps(_mm256_mul_ps(a1, cw0), _mm256_mul_ps(b1, sw0)),
                        );
                        _mm256_storeu_ps(
                            dp.add(24),
                            _mm256_add_ps(_mm256_mul_ps(a1, sw0), _mm256_mul_ps(b1, cw0)),
                        );
                    }
                }
                _ if q >= 4 => {
                    for xi in 0..gw {
                        let off = xi * d;
                        rotate_2d_head_avx2::<INV>(
                            &src_row[off..off + d],
                            &mut dst_row[off..off + d],
                            q,
                            ch_r,
                            sh_r,
                            &tabs.cw[xi * q..(xi + 1) * q],
                            &tabs.sw[xi * q..(xi + 1) * q],
                        );
                    }
                }
                _ => {
                    for xi in 0..gw {
                        let off = xi * d;
                        rotate_2d_head_scalar::<INV>(
                            &src_row[off..off + d],
                            &mut dst_row[off..off + d],
                            q,
                            ch_r,
                            sh_r,
                            &tabs.cw[xi * q..(xi + 1) * q],
                            &tabs.sw[xi * q..(xi + 1) * q],
                        );
                    }
                }
            }
        }
    }
}

#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn sum_sq_avx2(xs: &[f32]) -> f32 {
    let (p, n) = (xs.as_ptr(), xs.len());
    let mut i = 0usize;
    // SAFETY: loops check `i + 16 <= n` and `i + 8 <= n`.
    let mut sq = unsafe {
        if n >= 16 {
            let (mut s0, mut s1) = (_mm256_setzero_ps(), _mm256_setzero_ps());
            while i + 16 <= n {
                let v0 = _mm256_loadu_ps(p.add(i));
                let v1 = _mm256_loadu_ps(p.add(i + 8));
                s0 = _mm256_fmadd_ps(v0, v0, s0);
                s1 = _mm256_fmadd_ps(v1, v1, s1);
                i += 16;
            }
            s0 = _mm256_add_ps(s0, s1);
            if i + 8 <= n {
                let v = _mm256_loadu_ps(p.add(i));
                s0 = _mm256_fmadd_ps(v, v, s0);
                i += 8;
            }
            hsum8(s0)
        } else if n >= 8 {
            let v = _mm256_loadu_ps(p);
            i = 8;
            hsum8(_mm256_mul_ps(v, v))
        } else {
            0.0f32
        }
    };
    while i < n {
        let v = xs[i];
        sq += v * v;
        i += 1;
    }
    sq
}

/// Single-load, single-store register-resident AVX2+FMA RMSNorm (+ optional weight + optional 2-D RoPE)
/// specialized for `head_dim == 64` (8 YMM registers).
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn norm_rope_hd64_avx2(
    src: &[f32],
    dst: &mut [f32],
    w: Option<&[f32]>,
    eps: f32,
    rope_rows: Option<RopeRow<'_>>,
) -> f32 {
    let (sp, dp) = (src.as_ptr(), dst.as_mut_ptr());
    // SAFETY: caller guarantees `src.len() == 64`, `dst.len() == 64`, `w.len() == 64`, tables `len == 16`.
    unsafe {
        let x0a = _mm256_loadu_ps(sp);
        let x0b = _mm256_loadu_ps(sp.add(8));
        let x1a = _mm256_loadu_ps(sp.add(16));
        let x1b = _mm256_loadu_ps(sp.add(24));
        let x2a = _mm256_loadu_ps(sp.add(32));
        let x2b = _mm256_loadu_ps(sp.add(40));
        let x3a = _mm256_loadu_ps(sp.add(48));
        let x3b = _mm256_loadu_ps(sp.add(56));

        let mut s0 = _mm256_mul_ps(x0a, x0a);
        let mut s1 = _mm256_mul_ps(x0b, x0b);
        s0 = _mm256_fmadd_ps(x1a, x1a, s0);
        s1 = _mm256_fmadd_ps(x1b, x1b, s1);
        s0 = _mm256_fmadd_ps(x2a, x2a, s0);
        s1 = _mm256_fmadd_ps(x2b, x2b, s1);
        s0 = _mm256_fmadd_ps(x3a, x3a, s0);
        s1 = _mm256_fmadd_ps(x3b, x3b, s1);
        let sq = hsum8(_mm256_add_ps(s0, s1));
        let ms = sq * (1.0f32 / 64.0f32);
        if !sq.is_finite() || (ms < 1e-30 && eps < 1e-30) {
            return norm_head_cold(src, dst, w, eps, rope_rows);
        }
        let r = 1.0f32 / (ms + eps).sqrt();
        let vr = _mm256_set1_ps(r);

        let (mut a0, mut a1) = (_mm256_mul_ps(x0a, vr), _mm256_mul_ps(x0b, vr));
        let (mut b0, mut b1) = (_mm256_mul_ps(x1a, vr), _mm256_mul_ps(x1b, vr));
        let (mut a2, mut a3) = (_mm256_mul_ps(x2a, vr), _mm256_mul_ps(x2b, vr));
        let (mut b2, mut b3) = (_mm256_mul_ps(x3a, vr), _mm256_mul_ps(x3b, vr));
        if let Some(wv) = w {
            let wp = wv.as_ptr();
            a0 = _mm256_mul_ps(a0, _mm256_loadu_ps(wp));
            a1 = _mm256_mul_ps(a1, _mm256_loadu_ps(wp.add(8)));
            b0 = _mm256_mul_ps(b0, _mm256_loadu_ps(wp.add(16)));
            b1 = _mm256_mul_ps(b1, _mm256_loadu_ps(wp.add(24)));
            a2 = _mm256_mul_ps(a2, _mm256_loadu_ps(wp.add(32)));
            a3 = _mm256_mul_ps(a3, _mm256_loadu_ps(wp.add(40)));
            b2 = _mm256_mul_ps(b2, _mm256_loadu_ps(wp.add(48)));
            b3 = _mm256_mul_ps(b3, _mm256_loadu_ps(wp.add(56)));
        }
        if let Some(rr) = rope_rows {
            let (ch0, sh0) = (_mm256_loadu_ps(rr.ch.as_ptr()), _mm256_loadu_ps(rr.sh.as_ptr()));
            _mm256_storeu_ps(dp, _mm256_fmsub_ps(a0, ch0, _mm256_mul_ps(b0, sh0)));
            _mm256_storeu_ps(dp.add(16), _mm256_fmadd_ps(a0, sh0, _mm256_mul_ps(b0, ch0)));
            let (ch1, sh1) = (_mm256_loadu_ps(rr.ch.as_ptr().add(8)), _mm256_loadu_ps(rr.sh.as_ptr().add(8)));
            _mm256_storeu_ps(dp.add(8), _mm256_fmsub_ps(a1, ch1, _mm256_mul_ps(b1, sh1)));
            _mm256_storeu_ps(dp.add(24), _mm256_fmadd_ps(a1, sh1, _mm256_mul_ps(b1, ch1)));

            let (cw0, sw0) = (_mm256_loadu_ps(rr.cw.as_ptr()), _mm256_loadu_ps(rr.sw.as_ptr()));
            _mm256_storeu_ps(dp.add(32), _mm256_fmsub_ps(a2, cw0, _mm256_mul_ps(b2, sw0)));
            _mm256_storeu_ps(dp.add(48), _mm256_fmadd_ps(a2, sw0, _mm256_mul_ps(b2, cw0)));
            let (cw1, sw1) = (_mm256_loadu_ps(rr.cw.as_ptr().add(8)), _mm256_loadu_ps(rr.sw.as_ptr().add(8)));
            _mm256_storeu_ps(dp.add(40), _mm256_fmsub_ps(a3, cw1, _mm256_mul_ps(b3, sw1)));
            _mm256_storeu_ps(dp.add(56), _mm256_fmadd_ps(a3, sw1, _mm256_mul_ps(b3, cw1)));
        } else {
            _mm256_storeu_ps(dp, a0);
            _mm256_storeu_ps(dp.add(8), a1);
            _mm256_storeu_ps(dp.add(16), b0);
            _mm256_storeu_ps(dp.add(24), b1);
            _mm256_storeu_ps(dp.add(32), a2);
            _mm256_storeu_ps(dp.add(40), a3);
            _mm256_storeu_ps(dp.add(48), b2);
            _mm256_storeu_ps(dp.add(56), b3);
        }
        r
    }
}

/// Single-load, single-store register-resident AVX2+FMA RMSNorm (+ optional weight + optional 2-D RoPE)
/// specialized for `head_dim == 32` (4 YMM registers).
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn norm_rope_hd32_avx2(
    src: &[f32],
    dst: &mut [f32],
    w: Option<&[f32]>,
    eps: f32,
    rope_rows: Option<RopeRow<'_>>,
) -> f32 {
    let (sp, dp) = (src.as_ptr(), dst.as_mut_ptr());
    // SAFETY: caller guarantees `src.len() == 32`, `dst.len() == 32`, `w.len() == 32`, tables `len == 8`.
    unsafe {
        let x0 = _mm256_loadu_ps(sp);
        let x1 = _mm256_loadu_ps(sp.add(8));
        let x2 = _mm256_loadu_ps(sp.add(16));
        let x3 = _mm256_loadu_ps(sp.add(24));
        let s0 = _mm256_fmadd_ps(x2, x2, _mm256_mul_ps(x0, x0));
        let s1 = _mm256_fmadd_ps(x3, x3, _mm256_mul_ps(x1, x1));
        let sq = hsum8(_mm256_add_ps(s0, s1));
        let ms = sq * (1.0f32 / 32.0f32);
        if !sq.is_finite() || (ms < 1e-30 && eps < 1e-30) {
            return norm_head_cold(src, dst, w, eps, rope_rows);
        }
        let r = 1.0f32 / (ms + eps).sqrt();
        let vr = _mm256_set1_ps(r);
        let (mut a0, mut b0) = (_mm256_mul_ps(x0, vr), _mm256_mul_ps(x1, vr));
        let (mut a1, mut b1) = (_mm256_mul_ps(x2, vr), _mm256_mul_ps(x3, vr));
        if let Some(wv) = w {
            let wp = wv.as_ptr();
            a0 = _mm256_mul_ps(a0, _mm256_loadu_ps(wp));
            b0 = _mm256_mul_ps(b0, _mm256_loadu_ps(wp.add(8)));
            a1 = _mm256_mul_ps(a1, _mm256_loadu_ps(wp.add(16)));
            b1 = _mm256_mul_ps(b1, _mm256_loadu_ps(wp.add(24)));
        }
        if let Some(rr) = rope_rows {
            let (ch0, sh0) = (_mm256_loadu_ps(rr.ch.as_ptr()), _mm256_loadu_ps(rr.sh.as_ptr()));
            _mm256_storeu_ps(dp, _mm256_fmsub_ps(a0, ch0, _mm256_mul_ps(b0, sh0)));
            _mm256_storeu_ps(dp.add(8), _mm256_fmadd_ps(a0, sh0, _mm256_mul_ps(b0, ch0)));
            let (cw0, sw0) = (_mm256_loadu_ps(rr.cw.as_ptr()), _mm256_loadu_ps(rr.sw.as_ptr()));
            _mm256_storeu_ps(dp.add(16), _mm256_fmsub_ps(a1, cw0, _mm256_mul_ps(b1, sw0)));
            _mm256_storeu_ps(dp.add(24), _mm256_fmadd_ps(a1, sw0, _mm256_mul_ps(b1, cw0)));
        } else {
            _mm256_storeu_ps(dp, a0);
            _mm256_storeu_ps(dp.add(8), b0);
            _mm256_storeu_ps(dp.add(16), a1);
            _mm256_storeu_ps(dp.add(24), b1);
        }
        r
    }
}

/// General fused AVX2+FMA RMSNorm (+ optional weight + optional 2-D RoPE) for any `head_dim`.
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn norm_head_avx2(
    src: &[f32],
    dst: &mut [f32],
    w: Option<&[f32]>,
    eps: f32,
    rope_rows: Option<RopeRow<'_>>,
) -> f32 {
    let hd = src.len();
    if hd == 64 {
        // SAFETY: `hd == 64` checked above.
        return unsafe { norm_rope_hd64_avx2(src, dst, w, eps, rope_rows) };
    }
    if hd == 32 {
        // SAFETY: `hd == 32` checked above.
        return unsafe { norm_rope_hd32_avx2(src, dst, w, eps, rope_rows) };
    }
    // SAFETY: AVX2+FMA enabled by target_feature; slice lengths verified by caller.
    let sq = unsafe { sum_sq_avx2(src) };
    let ms = sq / (hd as f32);
    if !sq.is_finite() || (ms < 1e-30 && eps < 1e-30) {
        return norm_head_cold(src, dst, w, eps, rope_rows);
    }
    let r = 1.0f32 / (ms + eps).sqrt();
    let (sp, dp) = (src.as_ptr(), dst.as_mut_ptr());
    let wp = w.map_or(std::ptr::null(), <[f32]>::as_ptr);
    let vr8 = _mm256_set1_ps(r);
    let vr4 = _mm_set1_ps(r);
    // SAFETY: all slice bounds verified before entering each loop.
    unsafe {
        if let Some(rr) = rope_rows {
            let (ch_r, sh_r, cw_r, sw_r, q) = (rr.ch, rr.sh, rr.cw, rr.sw, rr.q);
            let (chp, shp, cwp, swp) = (ch_r.as_ptr(), sh_r.as_ptr(), cw_r.as_ptr(), sw_r.as_ptr());
            let mut j = 0usize;
            while j + 8 <= q {
                let mut a = _mm256_mul_ps(_mm256_loadu_ps(sp.add(j)), vr8);
                let mut b = _mm256_mul_ps(_mm256_loadu_ps(sp.add(q + j)), vr8);
                if !wp.is_null() {
                    a = _mm256_mul_ps(a, _mm256_loadu_ps(wp.add(j)));
                    b = _mm256_mul_ps(b, _mm256_loadu_ps(wp.add(q + j)));
                }
                let (c, s) = (_mm256_loadu_ps(chp.add(j)), _mm256_loadu_ps(shp.add(j)));
                _mm256_storeu_ps(dp.add(j), _mm256_fmsub_ps(a, c, _mm256_mul_ps(b, s)));
                _mm256_storeu_ps(dp.add(q + j), _mm256_fmadd_ps(a, s, _mm256_mul_ps(b, c)));

                let mut a = _mm256_mul_ps(_mm256_loadu_ps(sp.add(2 * q + j)), vr8);
                let mut b = _mm256_mul_ps(_mm256_loadu_ps(sp.add(3 * q + j)), vr8);
                if !wp.is_null() {
                    a = _mm256_mul_ps(a, _mm256_loadu_ps(wp.add(2 * q + j)));
                    b = _mm256_mul_ps(b, _mm256_loadu_ps(wp.add(3 * q + j)));
                }
                let (c, s) = (_mm256_loadu_ps(cwp.add(j)), _mm256_loadu_ps(swp.add(j)));
                _mm256_storeu_ps(dp.add(2 * q + j), _mm256_fmsub_ps(a, c, _mm256_mul_ps(b, s)));
                _mm256_storeu_ps(dp.add(3 * q + j), _mm256_fmadd_ps(a, s, _mm256_mul_ps(b, c)));
                j += 8;
            }
            if j + 4 <= q {
                let mut a = _mm_mul_ps(_mm_loadu_ps(sp.add(j)), vr4);
                let mut b = _mm_mul_ps(_mm_loadu_ps(sp.add(q + j)), vr4);
                if !wp.is_null() {
                    a = _mm_mul_ps(a, _mm_loadu_ps(wp.add(j)));
                    b = _mm_mul_ps(b, _mm_loadu_ps(wp.add(q + j)));
                }
                let (c, s) = (_mm_loadu_ps(chp.add(j)), _mm_loadu_ps(shp.add(j)));
                _mm_storeu_ps(dp.add(j), _mm_fmsub_ps(a, c, _mm_mul_ps(b, s)));
                _mm_storeu_ps(dp.add(q + j), _mm_fmadd_ps(a, s, _mm_mul_ps(b, c)));

                let mut a = _mm_mul_ps(_mm_loadu_ps(sp.add(2 * q + j)), vr4);
                let mut b = _mm_mul_ps(_mm_loadu_ps(sp.add(3 * q + j)), vr4);
                if !wp.is_null() {
                    a = _mm_mul_ps(a, _mm_loadu_ps(wp.add(2 * q + j)));
                    b = _mm_mul_ps(b, _mm_loadu_ps(wp.add(3 * q + j)));
                }
                let (c, s) = (_mm_loadu_ps(cwp.add(j)), _mm_loadu_ps(swp.add(j)));
                _mm_storeu_ps(dp.add(2 * q + j), _mm_fmsub_ps(a, c, _mm_mul_ps(b, s)));
                _mm_storeu_ps(dp.add(3 * q + j), _mm_fmadd_ps(a, s, _mm_mul_ps(b, c)));
                j += 4;
            }
            while j < q {
                let scale = |k: usize| {
                    let xh = src[k] * r;
                    w.map_or(xh, |wv| xh * wv[k])
                };
                let (a, b, c, s) = (scale(j), scale(q + j), ch_r[j], sh_r[j]);
                dst[j] = a * c - b * s;
                dst[q + j] = a * s + b * c;
                let (a, b, c, s) = (scale(2 * q + j), scale(3 * q + j), cw_r[j], sw_r[j]);
                dst[2 * q + j] = a * c - b * s;
                dst[3 * q + j] = a * s + b * c;
                j += 1;
            }
        } else {
            let mut j = 0usize;
            while j + 16 <= hd {
                let mut v0 = _mm256_mul_ps(_mm256_loadu_ps(sp.add(j)), vr8);
                let mut v1 = _mm256_mul_ps(_mm256_loadu_ps(sp.add(j + 8)), vr8);
                if !wp.is_null() {
                    v0 = _mm256_mul_ps(v0, _mm256_loadu_ps(wp.add(j)));
                    v1 = _mm256_mul_ps(v1, _mm256_loadu_ps(wp.add(j + 8)));
                }
                _mm256_storeu_ps(dp.add(j), v0);
                _mm256_storeu_ps(dp.add(j + 8), v1);
                j += 16;
            }
            if j + 8 <= hd {
                let mut v = _mm256_mul_ps(_mm256_loadu_ps(sp.add(j)), vr8);
                if !wp.is_null() {
                    v = _mm256_mul_ps(v, _mm256_loadu_ps(wp.add(j)));
                }
                _mm256_storeu_ps(dp.add(j), v);
                j += 8;
            }
            while j < hd {
                let xh = src[j] * r;
                dst[j] = w.map_or(xh, |wv| xh * wv[j]);
                j += 1;
            }
        }
    }
    r
}

/// Fused AVX2+FMA RMSNorm backward on one head: computes optional `dx` and accumulates optional `dw`.
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn rms_bwd_head_avx2(
    x: &[f32],
    gp: &[f32],
    w: Option<&[f32]>,
    r: f32,
    dx: Option<&mut [f32]>,
    mut dw: Option<&mut [f32]>,
) {
    let hd = x.len();
    let (xp, gpp) = (x.as_ptr(), gp.as_ptr());
    let wp = w.map_or(std::ptr::null(), <[f32]>::as_ptr);
    let vr = _mm256_set1_ps(r);
    // SAFETY: caller ensures all present slices have length `hd`.
    unsafe {
        if let Some(dx_s) = dx {
            // Pass 1: dot = sum_j (gp[j] * w[j]) * (x[j] * r)
            let mut i = 0usize;
            let mut dot = if hd >= 16 {
                let (mut s0, mut s1) = (_mm256_setzero_ps(), _mm256_setzero_ps());
                while i + 16 <= hd {
                    let xh0 = _mm256_mul_ps(_mm256_loadu_ps(xp.add(i)), vr);
                    let xh1 = _mm256_mul_ps(_mm256_loadu_ps(xp.add(i + 8)), vr);
                    let mut gw0 = _mm256_loadu_ps(gpp.add(i));
                    let mut gw1 = _mm256_loadu_ps(gpp.add(i + 8));
                    if !wp.is_null() {
                        gw0 = _mm256_mul_ps(gw0, _mm256_loadu_ps(wp.add(i)));
                        gw1 = _mm256_mul_ps(gw1, _mm256_loadu_ps(wp.add(i + 8)));
                    }
                    s0 = _mm256_fmadd_ps(gw0, xh0, s0);
                    s1 = _mm256_fmadd_ps(gw1, xh1, s1);
                    i += 16;
                }
                s0 = _mm256_add_ps(s0, s1);
                if i + 8 <= hd {
                    let xh = _mm256_mul_ps(_mm256_loadu_ps(xp.add(i)), vr);
                    let mut gw = _mm256_loadu_ps(gpp.add(i));
                    if !wp.is_null() {
                        gw = _mm256_mul_ps(gw, _mm256_loadu_ps(wp.add(i)));
                    }
                    s0 = _mm256_fmadd_ps(gw, xh, s0);
                    i += 8;
                }
                hsum8(s0)
            } else if hd >= 8 {
                let xh = _mm256_mul_ps(_mm256_loadu_ps(xp), vr);
                let mut gw = _mm256_loadu_ps(gpp);
                if !wp.is_null() {
                    gw = _mm256_mul_ps(gw, _mm256_loadu_ps(wp));
                }
                i = 8;
                hsum8(_mm256_mul_ps(gw, xh))
            } else {
                0.0f32
            };
            while i < hd {
                let xh = x[i] * r;
                let gw = w.map_or(gp[i], |wv| gp[i] * wv[i]);
                dot += gw * xh;
                i += 1;
            }
            let c2 = dot / (hd as f32);
            let vc2 = _mm256_set1_ps(c2);
            let dxp = dx_s.as_mut_ptr();
            let dwp = dw.as_deref_mut().map_or(std::ptr::null_mut(), <[f32]>::as_mut_ptr);
            let mut j = 0usize;
            while j + 8 <= hd {
                let xh = _mm256_mul_ps(_mm256_loadu_ps(xp.add(j)), vr);
                let gv = _mm256_loadu_ps(gpp.add(j));
                let gw = if wp.is_null() { gv } else { _mm256_mul_ps(gv, _mm256_loadu_ps(wp.add(j))) };
                let diff = _mm256_fnmadd_ps(xh, vc2, gw);
                _mm256_storeu_ps(dxp.add(j), _mm256_mul_ps(vr, diff));
                if !dwp.is_null() {
                    let p = dwp.add(j);
                    _mm256_storeu_ps(p, _mm256_fmadd_ps(gv, xh, _mm256_loadu_ps(p)));
                }
                j += 8;
            }
            while j < hd {
                let xh = x[j] * r;
                let gv = gp[j];
                let gw = w.map_or(gv, |wv| gv * wv[j]);
                dx_s[j] = r * (gw - xh * c2);
                if let Some(dw_s) = dw.as_deref_mut() {
                    dw_s[j] += gv * xh;
                }
                j += 1;
            }
        } else if let Some(dw_s) = dw {
            let dwp = dw_s.as_mut_ptr();
            let mut j = 0usize;
            while j + 8 <= hd {
                let xh = _mm256_mul_ps(_mm256_loadu_ps(xp.add(j)), vr);
                let gv = _mm256_loadu_ps(gpp.add(j));
                let p = dwp.add(j);
                _mm256_storeu_ps(p, _mm256_fmadd_ps(gv, xh, _mm256_loadu_ps(p)));
                j += 8;
            }
            while j < hd {
                dw_s[j] += gp[j] * (x[j] * r);
                j += 1;
            }
        }
    }
}
