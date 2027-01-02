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

macro_rules! rot_pair {
    (nonfma 8; $a:expr, $b:expr, $c:expr, $s:expr, $dp0:expr, $dp1:expr) => {{
        let (a, b, c, s) = ($a, $b, $c, $s);
        _mm256_storeu_ps($dp0, _mm256_sub_ps(_mm256_mul_ps(a, c), _mm256_mul_ps(b, s)));
        _mm256_storeu_ps($dp1, _mm256_add_ps(_mm256_mul_ps(a, s), _mm256_mul_ps(b, c)));
    }};
    (nonfma 4; $a:expr, $b:expr, $c:expr, $s:expr, $dp0:expr, $dp1:expr) => {{
        let (a, b, c, s) = ($a, $b, $c, $s);
        _mm_storeu_ps($dp0, _mm_sub_ps(_mm_mul_ps(a, c), _mm_mul_ps(b, s)));
        _mm_storeu_ps($dp1, _mm_add_ps(_mm_mul_ps(a, s), _mm_mul_ps(b, c)));
    }};
    (fma 8; $a:expr, $b:expr, $c:expr, $s:expr, $dp0:expr, $dp1:expr) => {{
        let (a, b, c, s) = ($a, $b, $c, $s);
        _mm256_storeu_ps($dp0, _mm256_fmsub_ps(a, c, _mm256_mul_ps(b, s)));
        _mm256_storeu_ps($dp1, _mm256_fmadd_ps(a, s, _mm256_mul_ps(b, c)));
    }};
    (fma 4; $a:expr, $b:expr, $c:expr, $s:expr, $dp0:expr, $dp1:expr) => {{
        let (a, b, c, s) = ($a, $b, $c, $s);
        _mm_storeu_ps($dp0, _mm_fmsub_ps(a, c, _mm_mul_ps(b, s)));
        _mm_storeu_ps($dp1, _mm_fmadd_ps(a, s, _mm_mul_ps(b, c)));
    }};
}

macro_rules! rot_load_nonfma {
    ($w:tt, $ld:ident, $xor:ident; $sp:expr, $dp:expr, $o0:expr, $o1:expr, $cp:expr, $stp:expr, $inv:expr, $neg0:expr) => {{
        let (a, b, c, mut s) = ($ld($sp.add($o0)), $ld($sp.add($o1)), $ld($cp), $ld($stp));
        if $inv {
            s = $xor(s, $neg0);
        }
        rot_pair!(nonfma $w; a, b, c, s, $dp.add($o0), $dp.add($o1));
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
    let ((sp, dp), (chp, shp, cwp, swp)) =
        ((src.as_ptr(), dst.as_mut_ptr()), (ch_r.as_ptr(), sh_r.as_ptr(), cw_r.as_ptr(), sw_r.as_ptr()));
    let (neg0_8, neg0_4, mut j) = (_mm256_set1_ps(-0.0f32), _mm_set1_ps(-0.0f32), 0usize);
    // SAFETY: `src`/`dst` have length `4 * q`, tables have length `q`, and each loop checks bounds.
    unsafe {
        while j + 8 <= q {
            rot_load_nonfma!(8, _mm256_loadu_ps, _mm256_xor_ps; sp, dp, j, q + j, chp.add(j), shp.add(j), INV, neg0_8);
            rot_load_nonfma!(8, _mm256_loadu_ps, _mm256_xor_ps; sp, dp, 2 * q + j, 3 * q + j, cwp.add(j), swp.add(j), INV, neg0_8);
            j += 8;
        }
        if j + 4 <= q {
            rot_load_nonfma!(4, _mm_loadu_ps, _mm_xor_ps; sp, dp, j, q + j, chp.add(j), shp.add(j), INV, neg0_4);
            rot_load_nonfma!(4, _mm_loadu_ps, _mm_xor_ps; sp, dp, 2 * q + j, 3 * q + j, cwp.add(j), swp.add(j), INV, neg0_4);
            j += 4;
        }
    }
    for k in j..q {
        for (o0, o1, c, s) in [(k, q + k, ch_r[k], sh_r[k]), (2 * q + k, 3 * q + k, cw_r[k], sw_r[k])] {
            let (a, b, s) = (src[o0], src[o1], if INV { -s } else { s });
            (dst[o0], dst[o1]) = (a * c - b * s, a * s + b * c);
        }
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
    let ((gh, gw, q), row_len) = ((tabs.gh, tabs.gw, tabs.q), tabs.gw * d);
    let (neg0_8, neg0_4) = (_mm256_set1_ps(-0.0f32), _mm_set1_ps(-0.0f32));
    for r in 0..row_count {
        let yi = (row0 + r) % gh;
        let (ch_r, sh_r) = (&tabs.ch[yi * q..(yi + 1) * q], &tabs.sh[yi * q..(yi + 1) * q]);
        let (src_row, dst_row) =
            (&src[r * row_len..(r + 1) * row_len], &mut dst[r * row_len..(r + 1) * row_len]);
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
                        rot_pair!(nonfma 8; _mm256_loadu_ps(sp), _mm256_loadu_ps(sp.add(16)), ch0, sh0, dp, dp.add(16));
                        rot_pair!(nonfma 8; _mm256_loadu_ps(sp.add(8)), _mm256_loadu_ps(sp.add(24)), ch1, sh1, dp.add(8), dp.add(24));
                        let (cwp, swp) = (tabs.cw.as_ptr().add(xi * 16), tabs.sw.as_ptr().add(xi * 16));
                        rot_load_nonfma!(8, _mm256_loadu_ps, _mm256_xor_ps; sp, dp, 32, 48, cwp, swp, INV, neg0_8);
                        rot_load_nonfma!(8, _mm256_loadu_ps, _mm256_xor_ps; sp, dp, 40, 56, cwp.add(8), swp.add(8), INV, neg0_8);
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
                        rot_pair!(nonfma 8; _mm256_loadu_ps(sp), _mm256_loadu_ps(sp.add(12)), ch0, sh0, dp, dp.add(12));
                        rot_pair!(nonfma 4; _mm_loadu_ps(sp.add(8)), _mm_loadu_ps(sp.add(20)), ch1, sh1, dp.add(8), dp.add(20));
                        let (cwp, swp) = (tabs.cw.as_ptr().add(xi * 12), tabs.sw.as_ptr().add(xi * 12));
                        rot_load_nonfma!(8, _mm256_loadu_ps, _mm256_xor_ps; sp, dp, 24, 36, cwp, swp, INV, neg0_8);
                        rot_load_nonfma!(4, _mm_loadu_ps, _mm_xor_ps; sp, dp, 32, 44, cwp.add(8), swp.add(8), INV, neg0_4);
                    }
                }
                8 => {
                    let (ch0, mut sh0) = (_mm256_loadu_ps(ch_r.as_ptr()), _mm256_loadu_ps(sh_r.as_ptr()));
                    if INV {
                        sh0 = _mm256_xor_ps(sh0, neg0_8);
                    }
                    for xi in 0..gw {
                        let (sp, dp) = (src_row.as_ptr().add(xi * 32), dst_row.as_mut_ptr().add(xi * 32));
                        rot_pair!(nonfma 8; _mm256_loadu_ps(sp), _mm256_loadu_ps(sp.add(8)), ch0, sh0, dp, dp.add(8));
                        rot_load_nonfma!(8, _mm256_loadu_ps, _mm256_xor_ps; sp, dp, 16, 24, tabs.cw.as_ptr().add(xi * 8), tabs.sw.as_ptr().add(xi * 8), INV, neg0_8);
                    }
                }
                _ => {
                    for xi in 0..gw {
                        let (off, cw_r, sw_r) =
                            (xi * d, &tabs.cw[xi * q..(xi + 1) * q], &tabs.sw[xi * q..(xi + 1) * q]);
                        if q >= 4 {
                            rotate_2d_head_avx2::<INV>(
                                &src_row[off..off + d],
                                &mut dst_row[off..off + d],
                                q,
                                ch_r,
                                sh_r,
                                cw_r,
                                sw_r,
                            );
                        } else {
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
}

/// Dual-accumulator AVX2+FMA reduction `sum_i a(i) * b(i)` over `0..n` with scalar tail.
macro_rules! fma_reduce_avx2 {
    ($n:expr, |$i:ident| $pair:expr, |$k:ident| $scalar:expr) => {{
        let (n, mut $i) = ($n, 0usize);
        let mut acc = if n >= 16 {
            let (mut s0, mut s1) = (_mm256_setzero_ps(), _mm256_setzero_ps());
            while $i + 16 <= n {
                let (a0, b0) = $pair;
                $i += 8;
                let (a1, b1) = $pair;
                $i += 8;
                s0 = _mm256_fmadd_ps(a0, b0, s0);
                s1 = _mm256_fmadd_ps(a1, b1, s1);
            }
            s0 = _mm256_add_ps(s0, s1);
            if $i + 8 <= n {
                let (a, b) = $pair;
                $i += 8;
                s0 = _mm256_fmadd_ps(a, b, s0);
            }
            hsum8(s0)
        } else if n >= 8 {
            let (a, b) = $pair;
            $i = 8;
            hsum8(_mm256_mul_ps(a, b))
        } else {
            0.0f32
        };
        for $k in $i..n {
            acc += $scalar;
        }
        acc
    }};
}

/// Single-load, single-store register-resident AVX2+FMA RMSNorm (+ optional weight + optional 2-D RoPE)
/// specialized for fixed `head_dim = R * 8` (`R = 4` for `hd = 32`, `R = 8` for `hd = 64`).
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn norm_rope_fixed_avx2<const R: usize, const QR: usize>(
    src: &[f32],
    dst: &mut [f32],
    w: Option<&[f32]>,
    eps: f32,
    rope_rows: Option<RopeRow<'_>>,
) -> f32 {
    let (sp, dp) = (src.as_ptr(), dst.as_mut_ptr());
    // SAFETY: caller guarantees `src.len() == dst.len() == R * 8`, `w.len() == R * 8`, tables `len == QR * 8`.
    unsafe {
        let mut v: [__m256; R] = std::array::from_fn(|k| _mm256_loadu_ps(sp.add(k * 8)));
        let (mut s0, mut s1) = (_mm256_mul_ps(v[0], v[0]), _mm256_mul_ps(v[1], v[1]));
        for k in (2..R).step_by(2) {
            s0 = _mm256_fmadd_ps(v[k], v[k], s0);
            s1 = _mm256_fmadd_ps(v[k + 1], v[k + 1], s1);
        }
        let sq = hsum8(_mm256_add_ps(s0, s1));
        let ms = sq * (1.0f32 / (R * 8) as f32);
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
            for k in 0..QR {
                let off = k * 8;
                rot_pair!(fma 8; v[k], v[QR + k], _mm256_loadu_ps(rr.ch.as_ptr().add(off)), _mm256_loadu_ps(rr.sh.as_ptr().add(off)), dp.add(off), dp.add((QR + k) * 8));
                rot_pair!(fma 8; v[2 * QR + k], v[3 * QR + k], _mm256_loadu_ps(rr.cw.as_ptr().add(off)), _mm256_loadu_ps(rr.sw.as_ptr().add(off)), dp.add((2 * QR + k) * 8), dp.add((3 * QR + k) * 8));
            }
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
    // SAFETY: `hd` matches const generics.
    match hd {
        64 => return unsafe { norm_rope_fixed_avx2::<8, 2>(src, dst, w, eps, rope_rows) },
        32 => return unsafe { norm_rope_fixed_avx2::<4, 1>(src, dst, w, eps, rope_rows) },
        _ => {}
    }
    let (sp, dp) = (src.as_ptr(), dst.as_mut_ptr());
    // SAFETY: AVX2+FMA enabled by target_feature; slice lengths verified by caller.
    let sq = unsafe {
        fma_reduce_avx2!(
            hd,
            |i| {
                let v = _mm256_loadu_ps(sp.add(i));
                (v, v)
            },
            |k| src[k] * src[k]
        )
    };
    let ms = sq / (hd as f32);
    if !sq.is_finite() || (ms < 1e-30 && eps < 1e-30) {
        return norm_head_cold(src, dst, w, eps, rope_rows);
    }
    let (r, wp) = (1.0f32 / (ms + eps).sqrt(), w.map_or(std::ptr::null(), <[f32]>::as_ptr));
    let (vr8, vr4) = (_mm256_set1_ps(r), _mm_set1_ps(r));
    // SAFETY: all slice bounds verified before entering each loop.
    unsafe {
        if let Some(rr) = rope_rows {
            macro_rules! norm_rope_pair {
                ($w:tt, $ld:ident, $mul:ident; $o0:expr, $o1:expr, $cp:expr, $stp:expr, $vr:expr) => {{
                    let (mut a, mut b) = ($mul($ld(sp.add($o0)), $vr), $mul($ld(sp.add($o1)), $vr));
                    if !wp.is_null() {
                        (a, b) = ($mul(a, $ld(wp.add($o0))), $mul(b, $ld(wp.add($o1))));
                    }
                    rot_pair!(fma $w; a, b, $ld($cp), $ld($stp), dp.add($o0), dp.add($o1));
                }};
            }
            let (chp, shp, cwp, swp, q, mut j) =
                (rr.ch.as_ptr(), rr.sh.as_ptr(), rr.cw.as_ptr(), rr.sw.as_ptr(), rr.q, 0usize);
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
            let scale = |k: usize| w.map_or(src[k] * r, |wv| (src[k] * r) * wv[k]);
            for k in j..q {
                for (o0, o1, c, s) in
                    [(k, q + k, rr.ch[k], rr.sh[k]), (2 * q + k, 3 * q + k, rr.cw[k], rr.sw[k])]
                {
                    let (a, b) = (scale(o0), scale(o1));
                    (dst[o0], dst[o1]) = (a * c - b * s, a * s + b * c);
                }
            }
        } else {
            let mut j = 0usize;
            while j + 8 <= hd {
                let mut v = _mm256_mul_ps(_mm256_loadu_ps(sp.add(j)), vr8);
                if !wp.is_null() {
                    v = _mm256_mul_ps(v, _mm256_loadu_ps(wp.add(j)));
                }
                _mm256_storeu_ps(dp.add(j), v);
                j += 8;
            }
            for k in j..hd {
                dst[k] = w.map_or(src[k] * r, |wv| (src[k] * r) * wv[k]);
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
    let (wp, vr) = (w.map_or(std::ptr::null(), <[f32]>::as_ptr), _mm256_set1_ps(r));
    macro_rules! load_xh_gw {
        ($off:expr) => {{
            let (xh, gv) = (_mm256_mul_ps(_mm256_loadu_ps(xp.add($off)), vr), _mm256_loadu_ps(gpp.add($off)));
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
            let dot = fma_reduce_avx2!(
                hd,
                |i| {
                    let (xh, _, gw) = load_xh_gw!(i);
                    (gw, xh)
                },
                |k| w.map_or(gp[k], |wv| gp[k] * wv[k]) * (x[k] * r)
            );
            let (c2, dxp) = (dot / (hd as f32), dx_s.as_mut_ptr());
            let (vc2, dwp) =
                (_mm256_set1_ps(c2), dw.as_deref_mut().map_or(std::ptr::null_mut(), <[f32]>::as_mut_ptr));
            let mut j = 0usize;
            while j + 8 <= hd {
                let (xh, gv, gw) = load_xh_gw!(j);
                _mm256_storeu_ps(dxp.add(j), _mm256_mul_ps(vr, _mm256_fnmadd_ps(xh, vc2, gw)));
                if !dwp.is_null() {
                    acc_dw!(dwp, j, gv, xh);
                }
                j += 8;
            }
            for k in j..hd {
                let (xh, gv) = (x[k] * r, gp[k]);
                dx_s[k] = r * (w.map_or(gv, |wv| gv * wv[k]) - xh * c2);
                if let Some(dw_s) = dw.as_deref_mut() {
                    dw_s[k] += gv * xh;
                }
            }
        } else if let Some(dw_s) = dw {
            let (dwp, mut j) = (dw_s.as_mut_ptr(), 0usize);
            while j + 8 <= hd {
                acc_dw!(dwp, j, _mm256_loadu_ps(gpp.add(j)), _mm256_mul_ps(_mm256_loadu_ps(xp.add(j)), vr));
                j += 8;
            }
            for k in j..hd {
                dw_s[k] += gp[k] * (x[k] * r);
            }
        }
    }
}
