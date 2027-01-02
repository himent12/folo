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

macro_rules! rot_nonfma {
    (8; $a:expr, $b:expr, $c:expr, $s:expr, $dp0:expr, $dp1:expr) => {{
        let (a, b, c, s) = ($a, $b, $c, $s);
        _mm256_storeu_ps($dp0, _mm256_sub_ps(_mm256_mul_ps(a, c), _mm256_mul_ps(b, s)));
        _mm256_storeu_ps($dp1, _mm256_add_ps(_mm256_mul_ps(a, s), _mm256_mul_ps(b, c)));
    }};
    (4; $a:expr, $b:expr, $c:expr, $s:expr, $dp0:expr, $dp1:expr) => {{
        let (a, b, c, s) = ($a, $b, $c, $s);
        _mm_storeu_ps($dp0, _mm_sub_ps(_mm_mul_ps(a, c), _mm_mul_ps(b, s)));
        _mm_storeu_ps($dp1, _mm_add_ps(_mm_mul_ps(a, s), _mm_mul_ps(b, c)));
    }};
}

macro_rules! rot_load_nonfma {
    (8; $sp:expr, $dp:expr, $o0:expr, $o1:expr, $cp:expr, $stp:expr, $inv:expr, $neg0:expr) => {{
        let (a, b) = (_mm256_loadu_ps($sp.add($o0)), _mm256_loadu_ps($sp.add($o1)));
        let c = _mm256_loadu_ps($cp);
        let mut s = _mm256_loadu_ps($stp);
        if $inv {
            s = _mm256_xor_ps(s, $neg0);
        }
        rot_nonfma!(8; a, b, c, s, $dp.add($o0), $dp.add($o1));
    }};
    (4; $sp:expr, $dp:expr, $o0:expr, $o1:expr, $cp:expr, $stp:expr, $inv:expr, $neg0:expr) => {{
        let (a, b) = (_mm_loadu_ps($sp.add($o0)), _mm_loadu_ps($sp.add($o1)));
        let c = _mm_loadu_ps($cp);
        let mut s = _mm_loadu_ps($stp);
        if $inv {
            s = _mm_xor_ps(s, $neg0);
        }
        rot_nonfma!(4; a, b, c, s, $dp.add($o0), $dp.add($o1));
    }};
}

macro_rules! rot_fma {
    (8; $a:expr, $b:expr, $c:expr, $s:expr, $dp0:expr, $dp1:expr) => {{
        let (a, b, c, s) = ($a, $b, $c, $s);
        _mm256_storeu_ps($dp0, _mm256_fmsub_ps(a, c, _mm256_mul_ps(b, s)));
        _mm256_storeu_ps($dp1, _mm256_fmadd_ps(a, s, _mm256_mul_ps(b, c)));
    }};
    (4; $a:expr, $b:expr, $c:expr, $s:expr, $dp0:expr, $dp1:expr) => {{
        let (a, b, c, s) = ($a, $b, $c, $s);
        _mm_storeu_ps($dp0, _mm_fmsub_ps(a, c, _mm_mul_ps(b, s)));
        _mm_storeu_ps($dp1, _mm_fmadd_ps(a, s, _mm_mul_ps(b, c)));
    }};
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
    let (neg0_8, neg0_4) = (_mm256_set1_ps(-0.0f32), _mm_set1_ps(-0.0f32));
    let mut j = 0usize;
    // SAFETY: `src`/`dst` have length `4 * q`, tables have length `q`, and each loop checks bounds.
    unsafe {
        while j + 8 <= q {
            rot_load_nonfma!(8; sp, dp, j, q + j, chp.add(j), shp.add(j), INV, neg0_8);
            rot_load_nonfma!(8; sp, dp, 2 * q + j, 3 * q + j, cwp.add(j), swp.add(j), INV, neg0_8);
            j += 8;
        }
        if j + 4 <= q {
            rot_load_nonfma!(4; sp, dp, j, q + j, chp.add(j), shp.add(j), INV, neg0_4);
            rot_load_nonfma!(4; sp, dp, 2 * q + j, 3 * q + j, cwp.add(j), swp.add(j), INV, neg0_4);
            j += 4;
        }
    }
    while j < q {
        let (a, b, c) = (src[j], src[q + j], ch_r[j]);
        let s = if INV { -sh_r[j] } else { sh_r[j] };
        (dst[j], dst[q + j]) = (a * c - b * s, a * s + b * c);
        let (a, b, c) = (src[2 * q + j], src[3 * q + j], cw_r[j]);
        let s = if INV { -sw_r[j] } else { sw_r[j] };
        (dst[2 * q + j], dst[3 * q + j]) = (a * c - b * s, a * s + b * c);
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
    let (neg0_8, neg0_4) = (_mm256_set1_ps(-0.0f32), _mm_set1_ps(-0.0f32));
    for r in 0..row_count {
        let yi = (row0 + r) % gh;
        let (ch_r, sh_r) = (&tabs.ch[yi * q..(yi + 1) * q], &tabs.sh[yi * q..(yi + 1) * q]);
        let src_row = &src[r * row_len..(r + 1) * row_len];
        let dst_row = &mut dst[r * row_len..(r + 1) * row_len];
        // SAFETY: `d == 4 * q`, `src_row`/`dst_row` have length `gw * d`, tables match `[gh, q]`/`[gw, q]`.
        unsafe {
            match q {
                16 => {
                    let (ch0, ch1) = (_mm256_loadu_ps(ch_r.as_ptr()), _mm256_loadu_ps(ch_r.as_ptr().add(8)));
                    let (mut sh0, mut sh1) =
                        (_mm256_loadu_ps(sh_r.as_ptr()), _mm256_loadu_ps(sh_r.as_ptr().add(8)));
                    if INV {
                        (sh0, sh1) = (_mm256_xor_ps(sh0, neg0_8), _mm256_xor_ps(sh1, neg0_8));
                    }
                    for xi in 0..gw {
                        let (sp, dp) = (src_row.as_ptr().add(xi * 64), dst_row.as_mut_ptr().add(xi * 64));
                        rot_nonfma!(8; _mm256_loadu_ps(sp), _mm256_loadu_ps(sp.add(16)), ch0, sh0, dp, dp.add(16));
                        rot_nonfma!(8; _mm256_loadu_ps(sp.add(8)), _mm256_loadu_ps(sp.add(24)), ch1, sh1, dp.add(8), dp.add(24));
                        let (cwp, swp) = (tabs.cw.as_ptr().add(xi * 16), tabs.sw.as_ptr().add(xi * 16));
                        rot_load_nonfma!(8; sp, dp, 32, 48, cwp, swp, INV, neg0_8);
                        rot_load_nonfma!(8; sp, dp, 40, 56, cwp.add(8), swp.add(8), INV, neg0_8);
                    }
                }
                12 => {
                    let (ch0, ch1) = (_mm256_loadu_ps(ch_r.as_ptr()), _mm_loadu_ps(ch_r.as_ptr().add(8)));
                    let (mut sh0, mut sh1) =
                        (_mm256_loadu_ps(sh_r.as_ptr()), _mm_loadu_ps(sh_r.as_ptr().add(8)));
                    if INV {
                        (sh0, sh1) = (_mm256_xor_ps(sh0, neg0_8), _mm_xor_ps(sh1, neg0_4));
                    }
                    for xi in 0..gw {
                        let (sp, dp) = (src_row.as_ptr().add(xi * 48), dst_row.as_mut_ptr().add(xi * 48));
                        rot_nonfma!(8; _mm256_loadu_ps(sp), _mm256_loadu_ps(sp.add(12)), ch0, sh0, dp, dp.add(12));
                        rot_nonfma!(4; _mm_loadu_ps(sp.add(8)), _mm_loadu_ps(sp.add(20)), ch1, sh1, dp.add(8), dp.add(20));
                        let (cwp, swp) = (tabs.cw.as_ptr().add(xi * 12), tabs.sw.as_ptr().add(xi * 12));
                        rot_load_nonfma!(8; sp, dp, 24, 36, cwp, swp, INV, neg0_8);
                        rot_load_nonfma!(4; sp, dp, 32, 44, cwp.add(8), swp.add(8), INV, neg0_4);
                    }
                }
                8 => {
                    let ch0 = _mm256_loadu_ps(ch_r.as_ptr());
                    let mut sh0 = _mm256_loadu_ps(sh_r.as_ptr());
                    if INV {
                        sh0 = _mm256_xor_ps(sh0, neg0_8);
                    }
                    for xi in 0..gw {
                        let (sp, dp) = (src_row.as_ptr().add(xi * 32), dst_row.as_mut_ptr().add(xi * 32));
                        rot_nonfma!(8; _mm256_loadu_ps(sp), _mm256_loadu_ps(sp.add(8)), ch0, sh0, dp, dp.add(8));
                        rot_load_nonfma!(8; sp, dp, 16, 24, tabs.cw.as_ptr().add(xi * 8), tabs.sw.as_ptr().add(xi * 8), INV, neg0_8);
                    }
                }
                _ if q >= 4 => {
                    for xi in 0..gw {
                        let off = xi * d;
                        let (cw_r, sw_r) = (&tabs.cw[xi * q..(xi + 1) * q], &tabs.sw[xi * q..(xi + 1) * q]);
                        rotate_2d_head_avx2::<INV>(
                            &src_row[off..off + d],
                            &mut dst_row[off..off + d],
                            q,
                            ch_r,
                            sh_r,
                            cw_r,
                            sw_r,
                        );
                    }
                }
                _ => {
                    for xi in 0..gw {
                        let off = xi * d;
                        let (cw_r, sw_r) = (&tabs.cw[xi * q..(xi + 1) * q], &tabs.sw[xi * q..(xi + 1) * q]);
                        rotate_2d_head_scalar::<INV>(
                            &src_row[off..off + d],
                            &mut dst_row[off..off + d],
                            q,
                            ch_r,
                            sh_r,
                            cw_r,
                            sw_r,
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
        let mut v = [_mm256_setzero_ps(); 8];
        for (k, slot) in v.iter_mut().enumerate() {
            *slot = _mm256_loadu_ps(sp.add(k * 8));
        }
        let mut s0 = _mm256_mul_ps(v[0], v[0]);
        let mut s1 = _mm256_mul_ps(v[1], v[1]);
        for k in [2usize, 4, 6] {
            s0 = _mm256_fmadd_ps(v[k], v[k], s0);
            s1 = _mm256_fmadd_ps(v[k + 1], v[k + 1], s1);
        }
        let sq = hsum8(_mm256_add_ps(s0, s1));
        let ms = sq * (1.0f32 / 64.0f32);
        if !sq.is_finite() || (ms < 1e-30 && eps < 1e-30) {
            return norm_head_cold(src, dst, w, eps, rope_rows);
        }
        let r = 1.0f32 / (ms + eps).sqrt();
        let vr = _mm256_set1_ps(r);
        for slot in &mut v {
            *slot = _mm256_mul_ps(*slot, vr);
        }
        if let Some(wv) = w {
            let wp = wv.as_ptr();
            for (k, slot) in v.iter_mut().enumerate() {
                *slot = _mm256_mul_ps(*slot, _mm256_loadu_ps(wp.add(k * 8)));
            }
        }
        if let Some(rr) = rope_rows {
            rot_fma!(8; v[0], v[2], _mm256_loadu_ps(rr.ch.as_ptr()), _mm256_loadu_ps(rr.sh.as_ptr()), dp, dp.add(16));
            rot_fma!(8; v[1], v[3], _mm256_loadu_ps(rr.ch.as_ptr().add(8)), _mm256_loadu_ps(rr.sh.as_ptr().add(8)), dp.add(8), dp.add(24));
            rot_fma!(8; v[4], v[6], _mm256_loadu_ps(rr.cw.as_ptr()), _mm256_loadu_ps(rr.sw.as_ptr()), dp.add(32), dp.add(48));
            rot_fma!(8; v[5], v[7], _mm256_loadu_ps(rr.cw.as_ptr().add(8)), _mm256_loadu_ps(rr.sw.as_ptr().add(8)), dp.add(40), dp.add(56));
        } else {
            for (k, &val) in v.iter().enumerate() {
                _mm256_storeu_ps(dp.add(k * 8), val);
            }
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
        let mut v = [_mm256_setzero_ps(); 4];
        for (k, slot) in v.iter_mut().enumerate() {
            *slot = _mm256_loadu_ps(sp.add(k * 8));
        }
        let s0 = _mm256_fmadd_ps(v[2], v[2], _mm256_mul_ps(v[0], v[0]));
        let s1 = _mm256_fmadd_ps(v[3], v[3], _mm256_mul_ps(v[1], v[1]));
        let sq = hsum8(_mm256_add_ps(s0, s1));
        let ms = sq * (1.0f32 / 32.0f32);
        if !sq.is_finite() || (ms < 1e-30 && eps < 1e-30) {
            return norm_head_cold(src, dst, w, eps, rope_rows);
        }
        let r = 1.0f32 / (ms + eps).sqrt();
        let vr = _mm256_set1_ps(r);
        for slot in &mut v {
            *slot = _mm256_mul_ps(*slot, vr);
        }
        if let Some(wv) = w {
            let wp = wv.as_ptr();
            for (k, slot) in v.iter_mut().enumerate() {
                *slot = _mm256_mul_ps(*slot, _mm256_loadu_ps(wp.add(k * 8)));
            }
        }
        if let Some(rr) = rope_rows {
            rot_fma!(8; v[0], v[1], _mm256_loadu_ps(rr.ch.as_ptr()), _mm256_loadu_ps(rr.sh.as_ptr()), dp, dp.add(8));
            rot_fma!(8; v[2], v[3], _mm256_loadu_ps(rr.cw.as_ptr()), _mm256_loadu_ps(rr.sw.as_ptr()), dp.add(16), dp.add(24));
        } else {
            for (k, &val) in v.iter().enumerate() {
                _mm256_storeu_ps(dp.add(k * 8), val);
            }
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
            macro_rules! norm_rope_pair {
                ($w:tt, $ld:ident, $mul:ident; $o0:expr, $o1:expr, $cp:expr, $stp:expr, $vr:expr) => {{
                    let mut a = $mul($ld(sp.add($o0)), $vr);
                    let mut b = $mul($ld(sp.add($o1)), $vr);
                    if !wp.is_null() {
                        a = $mul(a, $ld(wp.add($o0)));
                        b = $mul(b, $ld(wp.add($o1)));
                    }
                    rot_fma!($w; a, b, $ld($cp), $ld($stp), dp.add($o0), dp.add($o1));
                }};
            }
            let (ch_r, sh_r, cw_r, sw_r, q) = (rr.ch, rr.sh, rr.cw, rr.sw, rr.q);
            let (chp, shp, cwp, swp) = (ch_r.as_ptr(), sh_r.as_ptr(), cw_r.as_ptr(), sw_r.as_ptr());
            let mut j = 0usize;
            while j + 8 <= q {
                norm_rope_pair!(8, _mm256_loadu_ps, _mm256_mul_ps; j, q + j, chp.add(j), shp.add(j), vr8);
                norm_rope_pair!(8, _mm256_loadu_ps, _mm256_mul_ps; 2 * q + j, 3 * q + j, cwp.add(j), swp.add(j), vr8);
                j += 8;
            }
            if j + 4 <= q {
                norm_rope_pair!(4, _mm_loadu_ps, _mm_mul_ps; j, q + j, chp.add(j), shp.add(j), vr4);
                norm_rope_pair!(4, _mm_loadu_ps, _mm_mul_ps; 2 * q + j, 3 * q + j, cwp.add(j), swp.add(j), vr4);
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
    let (hd, xp, gpp) = (x.len(), x.as_ptr(), gp.as_ptr());
    let wp = w.map_or(std::ptr::null(), <[f32]>::as_ptr);
    let vr = _mm256_set1_ps(r);
    macro_rules! load_xh_gw {
        ($off:expr) => {{
            let xh = _mm256_mul_ps(_mm256_loadu_ps(xp.add($off)), vr);
            let gv = _mm256_loadu_ps(gpp.add($off));
            let gw = if wp.is_null() { gv } else { _mm256_mul_ps(gv, _mm256_loadu_ps(wp.add($off))) };
            (xh, gv, gw)
        }};
    }
    macro_rules! acc_dw {
        ($dwp:expr, $off:expr, $gv:expr, $xh:expr) => {{
            let p = $dwp.add($off);
            _mm256_storeu_ps(p, _mm256_fmadd_ps($gv, $xh, _mm256_loadu_ps(p)));
        }};
    }
    // SAFETY: caller ensures all present slices have length `hd`.
    unsafe {
        if let Some(dx_s) = dx {
            // Pass 1: dot = sum_j (gp[j] * w[j]) * (x[j] * r)
            let mut i = 0usize;
            let mut dot = if hd >= 16 {
                let (mut s0, mut s1) = (_mm256_setzero_ps(), _mm256_setzero_ps());
                while i + 16 <= hd {
                    let ((xh0, _, gw0), (xh1, _, gw1)) = (load_xh_gw!(i), load_xh_gw!(i + 8));
                    s0 = _mm256_fmadd_ps(gw0, xh0, s0);
                    s1 = _mm256_fmadd_ps(gw1, xh1, s1);
                    i += 16;
                }
                s0 = _mm256_add_ps(s0, s1);
                if i + 8 <= hd {
                    let (xh, _, gw) = load_xh_gw!(i);
                    s0 = _mm256_fmadd_ps(gw, xh, s0);
                    i += 8;
                }
                hsum8(s0)
            } else if hd >= 8 {
                let (xh, _, gw) = load_xh_gw!(0);
                i = 8;
                hsum8(_mm256_mul_ps(gw, xh))
            } else {
                0.0f32
            };
            while i < hd {
                let (xh, gw) = (x[i] * r, w.map_or(gp[i], |wv| gp[i] * wv[i]));
                dot += gw * xh;
                i += 1;
            }
            let c2 = dot / (hd as f32);
            let (vc2, dxp) = (_mm256_set1_ps(c2), dx_s.as_mut_ptr());
            let dwp = dw.as_deref_mut().map_or(std::ptr::null_mut(), <[f32]>::as_mut_ptr);
            let mut j = 0usize;
            while j + 8 <= hd {
                let (xh, gv, gw) = load_xh_gw!(j);
                _mm256_storeu_ps(dxp.add(j), _mm256_mul_ps(vr, _mm256_fnmadd_ps(xh, vc2, gw)));
                if !dwp.is_null() {
                    acc_dw!(dwp, j, gv, xh);
                }
                j += 8;
            }
            while j < hd {
                let (xh, gv) = (x[j] * r, gp[j]);
                dx_s[j] = r * (w.map_or(gv, |wv| gv * wv[j]) - xh * c2);
                if let Some(dw_s) = dw.as_deref_mut() {
                    dw_s[j] += gv * xh;
                }
                j += 1;
            }
        } else if let Some(dw_s) = dw {
            let (dwp, mut j) = (dw_s.as_mut_ptr(), 0usize);
            while j + 8 <= hd {
                acc_dw!(dwp, j, _mm256_loadu_ps(gpp.add(j)), _mm256_mul_ps(_mm256_loadu_ps(xp.add(j)), vr));
                j += 8;
            }
            while j < hd {
                dw_s[j] += gp[j] * (x[j] * r);
                j += 1;
            }
        }
    }
}
