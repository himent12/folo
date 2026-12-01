//! Cache-tiled AVX2 online `softmax` / `log_softmax` and fused `softmax_backward`.

mod backward;
#[cfg(test)]
mod tests;
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod wasm_simd;

pub(crate) use backward::softmax_backward;

#[cfg(target_arch = "x86_64")]
use super::elementwise::ln8;
use super::elementwise::{SendPtr, fast_exp, ln_scalar};
use super::{PAR_MIN, alloc_uninit, par_chunks, par_for};

const ROW_TILE: usize = 4096;
const ONLINE_TILE: usize = 2048;
pub(super) const COL_TILE: usize = 256;

#[cfg(target_arch = "x86_64")]
#[inline(always)]
pub(super) fn has_avx2() -> bool {
    std::is_x86_feature_detected!("avx2")
}

/// 16-wide + 8-wide AVX2 loop over `0..tw` followed by scalar tail `v8..tw`.
#[cfg(target_arch = "x86_64")]
macro_rules! avx2_tile_loop {
    ($tw:expr, $j:ident => $v:expr; $jj:ident => $s:expr) => {{
        let (v16, v8, mut $j) = ($tw / 16 * 16, $tw / 8 * 8, 0usize);
        while $j < v16 {
            $v;
            {
                let $j = $j + 8;
                $v;
            }
            $j += 16;
        }
        if $j < v8 {
            $v;
        }
        for $jj in v8..$tw {
            $s;
        }
    }};
}
#[cfg(target_arch = "x86_64")]
pub(super) use avx2_tile_loop;

/// 8-lane AVX2 twin of [`fast_exp`] (non-FMA, bitwise identical for every `f32` including NaN payloads).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
fn fast_exp8(x: std::arch::x86_64::__m256) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;
    let xc = _mm256_min_ps(_mm256_max_ps(x, _mm256_set1_ps(-104.0)), _mm256_set1_ps(89.0));
    let magic = _mm256_set1_ps(12_582_912.0);
    let n = _mm256_sub_ps(
        _mm256_add_ps(_mm256_mul_ps(xc, _mm256_set1_ps(std::f32::consts::LOG2_E)), magic),
        magic,
    );
    let r = _mm256_sub_ps(
        _mm256_sub_ps(xc, _mm256_mul_ps(n, _mm256_set1_ps(0.693_359_4))),
        _mm256_mul_ps(n, _mm256_set1_ps(-2.121_944_4e-4)),
    );
    let mut p = _mm256_set1_ps(1.987_569_1e-4);
    for c in [1.398_199_9e-3, 8.333_452e-3, 4.166_579_6e-2, 1.666_666_5e-1, 0.5] {
        p = _mm256_add_ps(_mm256_mul_ps(p, r), _mm256_set1_ps(c));
    }
    let y = _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(_mm256_mul_ps(p, r), r), r), _mm256_set1_ps(1.0));
    let ni = _mm256_cvttps_epi32(n);
    let (n1, bias) = (_mm256_srai_epi32::<1>(ni), _mm256_set1_epi32(127));
    let n2 = _mm256_sub_epi32(ni, n1);
    let s1 = _mm256_castsi256_ps(_mm256_slli_epi32::<23>(_mm256_add_epi32(n1, bias)));
    let s2 = _mm256_castsi256_ps(_mm256_slli_epi32::<23>(_mm256_add_epi32(n2, bias)));
    _mm256_blendv_ps(_mm256_mul_ps(_mm256_mul_ps(y, s1), s2), x, _mm256_cmp_ps::<_CMP_UNORD_Q>(x, x))
}

/// Collapse two 8-lane accumulators in exact `0..16` lane order (matches `reduce::sum_slice`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
pub(super) fn hsum16(a0: std::arch::x86_64::__m256, a1: std::arch::x86_64::__m256, rest_vals: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let mut acc = [0f32; 16];
    // SAFETY: `acc` holds 16 floats.
    unsafe {
        _mm256_storeu_ps(acc.as_mut_ptr(), a0);
        _mm256_storeu_ps(acc.as_mut_ptr().add(8), a1);
    }
    for (i, &v) in rest_vals.iter().enumerate() {
        acc[i] += v;
    }
    acc.into_iter().sum()
}

fn row_max_and_nan(src: &[f32]) -> (f32, bool) {
    #[cfg(target_arch = "x86_64")]
    if has_avx2() {
        // SAFETY: AVX2 was detected above.
        return unsafe { row_max_and_nan_avx2(src) };
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if src.len() >= 8 {
        return wasm_simd::row_max_and_nan_wasm(src);
    }
    src.iter()
        .fold((f32::NEG_INFINITY, false), |(m, n), &v| if v.is_nan() { (m, true) } else { (m.max(v), n) })
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn row_max_and_nan_avx2(src: &[f32]) -> (f32, bool) {
    use std::arch::x86_64::*;
    let (mut m0, mut m1) = (_mm256_set1_ps(f32::NEG_INFINITY), _mm256_set1_ps(f32::NEG_INFINITY));
    let (mut nan0, mut nan1) = (_mm256_setzero_ps(), _mm256_setzero_ps());
    let (chunks, rest) = src.as_chunks::<16>();
    for c in chunks {
        // SAFETY: `c` is 16 floats; `vmaxps(v, acc)` preserves `acc` when `v` is NaN.
        unsafe {
            let (v0, v1) = (_mm256_loadu_ps(c.as_ptr()), _mm256_loadu_ps(c.as_ptr().add(8)));
            (m0, m1) = (_mm256_max_ps(v0, m0), _mm256_max_ps(v1, m1));
            nan0 = _mm256_or_ps(nan0, _mm256_cmp_ps::<_CMP_UNORD_Q>(v0, v0));
            nan1 = _mm256_or_ps(nan1, _mm256_cmp_ps::<_CMP_UNORD_Q>(v1, v1));
        }
    }
    let (c8, tail) = rest.as_chunks::<8>();
    for c in c8 {
        // SAFETY: `c` is 8 floats.
        unsafe {
            let v = _mm256_loadu_ps(c.as_ptr());
            m0 = _mm256_max_ps(v, m0);
            nan0 = _mm256_or_ps(nan0, _mm256_cmp_ps::<_CMP_UNORD_Q>(v, v));
        }
    }
    let mut lanes = [0f32; 8];
    // SAFETY: `lanes` holds 8 floats.
    unsafe { _mm256_storeu_ps(lanes.as_mut_ptr(), _mm256_max_ps(m0, m1)) };
    let init = (
        lanes.into_iter().fold(f32::NEG_INFINITY, f32::max),
        _mm256_movemask_ps(_mm256_or_ps(nan0, nan1)) != 0,
    );
    tail.iter().fold(init, |(m, n), &v| if v.is_nan() { (m, true) } else { (m.max(v), n) })
}

/// Sum `fast_exp(src[i] - m)` in exact 16-lane order, optionally storing each `fast_exp` into `dst`.
fn exp_shifted_sum<const WRITE: bool>(src: &[f32], dst: &mut [f32], m: f32) -> f32 {
    if WRITE {
        assert_eq!(src.len(), dst.len());
    }
    #[cfg(target_arch = "x86_64")]
    if has_avx2() {
        // SAFETY: AVX2 was detected above.
        return unsafe { exp_shifted_sum_avx2::<WRITE>(src, dst, m) };
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if src.len() >= 16 {
        return wasm_simd::exp_shifted_sum_wasm::<WRITE>(src, dst, m);
    }
    let (mut acc, (sc, sr)) = ([0f32; 16], src.as_chunks::<16>());
    for (ci, s) in sc.iter().enumerate() {
        for i in 0..16 {
            let e = fast_exp(s[i] - m);
            if WRITE {
                dst[ci * 16 + i] = e;
            }
            acc[i] += e;
        }
    }
    let off = sc.len() * 16;
    for (i, &s) in sr.iter().enumerate() {
        let e = fast_exp(s - m);
        if WRITE {
            dst[off + i] = e;
        }
        acc[i] += e;
    }
    acc.into_iter().sum()
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn exp_shifted_sum_avx2<const WRITE: bool>(src: &[f32], dst: &mut [f32], m: f32) -> f32 {
    use std::arch::x86_64::*;
    let (mv, mut a0, mut a1) = (_mm256_set1_ps(m), _mm256_setzero_ps(), _mm256_setzero_ps());
    let ((sc, sr), dp) = (src.as_chunks::<16>(), dst.as_mut_ptr());
    for (idx, s) in sc.iter().enumerate() {
        // SAFETY: `s` is 16 floats; when `WRITE`, `dst.len() == src.len()`.
        unsafe {
            let e0 = fast_exp8(_mm256_sub_ps(_mm256_loadu_ps(s.as_ptr()), mv));
            let e1 = fast_exp8(_mm256_sub_ps(_mm256_loadu_ps(s.as_ptr().add(8)), mv));
            if WRITE {
                _mm256_storeu_ps(dp.add(idx * 16), e0);
                _mm256_storeu_ps(dp.add(idx * 16 + 8), e1);
            }
            (a0, a1) = (_mm256_add_ps(a0, e0), _mm256_add_ps(a1, e1));
        }
    }
    if WRITE {
        let dr = &mut dst[sc.len() * 16..];
        dr.iter_mut().zip(sr).for_each(|(d, &s)| *d = fast_exp(s - m));
        hsum16(a0, a1, dr)
    } else {
        let mut rbuf = [0f32; 16];
        sr.iter().enumerate().for_each(|(i, &v)| rbuf[i] = fast_exp(v - m));
        hsum16(a0, a1, &rbuf[..sr.len()])
    }
}

/// Final row write: `MODE = 0` (`dst *= k1`), `1` (`dst = (src - m) - k1`), `2` (`dst = fast_exp(src - m) * k1`).
fn apply_row_pass<const MODE: u8>(src: &[f32], dst: &mut [f32], m: f32, k1: f32) {
    if MODE != 0 {
        assert_eq!(src.len(), dst.len());
    }
    // SAFETY: AVX2 detected when selected and bounds asserted above.
    let done = super::simd_done!(
        x86: dst.len() >= 16 && has_avx2() => unsafe { apply_row_pass_avx2::<MODE>(src, dst, m, k1) },
        wasm: dst.len() >= 8 => wasm_simd::apply_row_pass_wasm::<MODE>(src, dst, m, k1),
    );
    match MODE {
        0 => dst[done..].iter_mut().for_each(|y| *y *= k1),
        1 => dst[done..].iter_mut().zip(&src[done..]).for_each(|(y, &v)| *y = (v - m) - k1),
        _ => dst[done..].iter_mut().zip(&src[done..]).for_each(|(y, &v)| *y = fast_exp(v - m) * k1),
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn apply_row_pass_avx2<const MODE: u8>(src: &[f32], dst: &mut [f32], m: f32, k1: f32) -> usize {
    use std::arch::x86_64::*;
    let (mv, kv) = (_mm256_set1_ps(m), _mm256_set1_ps(k1));
    let (dc, _) = dst.as_chunks_mut::<16>();
    for (idx, d) in dc.iter_mut().enumerate() {
        // SAFETY: `d` is 16 floats; when `MODE != 0`, `src.len() == dst.len()` was asserted by caller.
        unsafe {
            let dp = d.as_mut_ptr();
            for off in [0usize, 8] {
                let out = match MODE {
                    0 => _mm256_mul_ps(_mm256_loadu_ps(dp.add(off)), kv),
                    1 => _mm256_sub_ps(
                        _mm256_sub_ps(_mm256_loadu_ps(src.as_ptr().add(idx * 16 + off)), mv),
                        kv,
                    ),
                    _ => _mm256_mul_ps(
                        fast_exp8(_mm256_sub_ps(_mm256_loadu_ps(src.as_ptr().add(idx * 16 + off)), mv)),
                        kv,
                    ),
                };
                _mm256_storeu_ps(dp.add(off), out);
            }
        }
    }
    dc.len() * 16
}

fn softmax_row(src: &[f32], dst: &mut [f32], log: bool) {
    if src.len() <= ROW_TILE {
        let m_raw = row_max_and_nan(src).0;
        let m = if m_raw.is_finite() { m_raw } else { 0.0 };
        if log {
            apply_row_pass::<1>(src, dst, m, exp_shifted_sum::<false>(src, &mut [], m).ln());
        } else {
            let s = exp_shifted_sum::<true>(src, dst, m);
            apply_row_pass::<0>(&[], dst, 0.0, 1.0 / s);
        }
        return;
    }
    let (mut m_cur, mut s_cur, mut has_finite, mut saw_pos_inf) = (f32::NEG_INFINITY, 0.0f64, false, false);
    for tile in src.chunks(ONLINE_TILE) {
        let (mt, any_nan) = row_max_and_nan(tile);
        if any_nan {
            dst.fill(f32::NAN);
            return;
        }
        if mt == f32::INFINITY {
            saw_pos_inf = true;
            continue;
        }
        if !mt.is_finite() {
            continue;
        }
        let st = exp_shifted_sum::<false>(tile, &mut [], mt) as f64;
        if !has_finite {
            (m_cur, s_cur, has_finite) = (mt, st, true);
        } else if mt > m_cur {
            s_cur = s_cur * ((m_cur as f64) - (mt as f64)).exp() + st;
            m_cur = mt;
        } else {
            s_cur += st * ((mt as f64) - (m_cur as f64)).exp();
        }
    }
    let (m_use, s) = if saw_pos_inf || !has_finite {
        (0.0, exp_shifted_sum::<false>(src, &mut [], 0.0))
    } else {
        (m_cur, s_cur as f32)
    };
    if log {
        apply_row_pass::<1>(src, dst, m_use, s.ln())
    } else {
        apply_row_pass::<2>(src, dst, m_use, 1.0 / s)
    }
}

/// # Safety
/// `dst_base` points to `d * inner` floats and no other task writes columns `c0..c0 + tw` of this plane.
unsafe fn softmax_col_tile<const LOG: bool>(
    src: &[f32],
    dst_base: *mut f32,
    d: usize,
    inner: usize,
    c0: usize,
    tw: usize,
) {
    #[cfg(target_arch = "x86_64")]
    if has_avx2() {
        // SAFETY: AVX2 detected; caller guarantees disjoint column strip.
        return unsafe { softmax_col_tile_avx2::<LOG>(src, dst_base, d, inner, c0, tw) };
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if tw >= 4 {
        // SAFETY: caller guarantees disjoint column strip.
        return unsafe { wasm_simd::softmax_col_tile_wasm::<LOG>(src, dst_base, d, inner, c0, tw) };
    }
    let (mut m, mut s, mut k) = ([f32::NEG_INFINITY; COL_TILE], [0f32; COL_TILE], [0f32; COL_TILE]);
    for r in 0..d {
        m[..tw].iter_mut().zip(&src[r * inner + c0..r * inner + c0 + tw]).for_each(|(a, &v)| *a = a.max(v));
    }
    m[..tw].iter_mut().for_each(|a| {
        if !a.is_finite() {
            *a = 0.0
        }
    });
    for r in 0..d {
        let srow = &src[r * inner + c0..r * inner + c0 + tw];
        // SAFETY: disjoint column strip `c0..c0 + tw` of row `r`.
        let drow = unsafe { std::slice::from_raw_parts_mut(dst_base.add(r * inner + c0), tw) };
        for j in 0..tw {
            let e = fast_exp(srow[j] - m[j]);
            if !LOG {
                drow[j] = e;
            }
            s[j] += e;
        }
    }
    for j in 0..tw {
        k[j] = if LOG { ln_scalar(s[j]) } else { 1.0 / s[j] };
    }
    for r in 0..d {
        let srow = &src[r * inner + c0..r * inner + c0 + tw];
        // SAFETY: disjoint column strip `c0..c0 + tw` of row `r`.
        let drow = unsafe { std::slice::from_raw_parts_mut(dst_base.add(r * inner + c0), tw) };
        for j in 0..tw {
            drow[j] = if LOG { (srow[j] - m[j]) - k[j] } else { drow[j] * k[j] };
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn softmax_col_tile_avx2<const LOG: bool>(
    src: &[f32],
    dst_base: *mut f32,
    d: usize,
    inner: usize,
    c0: usize,
    tw: usize,
) {
    use std::arch::x86_64::*;
    let (mut m, mut s, mut k) = ([f32::NEG_INFINITY; COL_TILE], [0f32; COL_TILE], [0f32; COL_TILE]);
    let (sign_bit, pos_inf, one) = (_mm256_set1_ps(-0.0), _mm256_set1_ps(f32::INFINITY), _mm256_set1_ps(1.0));
    // SAFETY: all `j + 8 <= tw <= COL_TILE`; caller guarantees disjoint ownership of `c0..c0 + tw` in `dst_base`.
    unsafe {
        for r in 0..d {
            let srow = &src[r * inner + c0..r * inner + c0 + tw];
            avx2_tile_loop!(tw, j => {
                let mp = m.as_mut_ptr().add(j);
                _mm256_storeu_ps(mp, _mm256_max_ps(_mm256_loadu_ps(srow.as_ptr().add(j)), _mm256_loadu_ps(mp)));
            }; jj => m[jj] = m[jj].max(srow[jj]));
        }
        avx2_tile_loop!(tw, j => {
            let mp = m.as_mut_ptr().add(j);
            let mv = _mm256_loadu_ps(mp);
            _mm256_storeu_ps(mp, _mm256_and_ps(mv, _mm256_cmp_ps::<_CMP_LT_OQ>(_mm256_andnot_ps(sign_bit, mv), pos_inf)));
        }; jj => if !m[jj].is_finite() { m[jj] = 0.0 });
        for r in 0..d {
            let (srow, dptr) = (&src[r * inner + c0..r * inner + c0 + tw], dst_base.add(r * inner + c0));
            avx2_tile_loop!(tw, j => {
                let ap = s.as_mut_ptr().add(j);
                let e = fast_exp8(_mm256_sub_ps(_mm256_loadu_ps(srow.as_ptr().add(j)), _mm256_loadu_ps(m.as_ptr().add(j))));
                if !LOG { _mm256_storeu_ps(dptr.add(j), e); }
                _mm256_storeu_ps(ap, _mm256_add_ps(_mm256_loadu_ps(ap), e));
            }; jj => {
                let e = fast_exp(srow[jj] - m[jj]);
                if !LOG { *dptr.add(jj) = e; }
                s[jj] += e;
            });
        }
        avx2_tile_loop!(tw, j => {
            let sv = _mm256_loadu_ps(s.as_ptr().add(j));
            _mm256_storeu_ps(k.as_mut_ptr().add(j), if LOG { ln8(sv) } else { _mm256_div_ps(one, sv) });
        }; jj => k[jj] = if LOG { ln_scalar(s[jj]) } else { 1.0 / s[jj] });
        for r in 0..d {
            let (srow, dptr) = (&src[r * inner + c0..r * inner + c0 + tw], dst_base.add(r * inner + c0));
            avx2_tile_loop!(tw, j => {
                let (dp, kv) = (dptr.add(j), _mm256_loadu_ps(k.as_ptr().add(j)));
                let out = if LOG {
                    _mm256_sub_ps(_mm256_sub_ps(_mm256_loadu_ps(srow.as_ptr().add(j)), _mm256_loadu_ps(m.as_ptr().add(j))), kv)
                } else {
                    _mm256_mul_ps(_mm256_loadu_ps(dp), kv)
                };
                _mm256_storeu_ps(dp, out);
            }; jj => *dptr.add(jj) = if LOG { (srow[jj] - m[jj]) - k[jj] } else { *dptr.add(jj) * k[jj] });
        }
    }
}

/// Shared parallel/sequential `(outer, d, inner)` dispatcher for softmax forward and backward.
pub(super) fn dispatch_softmax_grid(
    len: usize,
    (outer, d, inner): (usize, usize, usize),
    row_fn: &(impl Fn(usize, &mut [f32]) + Sync),
    col_fn: &(impl Fn(usize, usize, usize, *mut f32) + Sync),
) -> Vec<f32> {
    let mut out = alloc_uninit(len);
    if out.is_empty() {
        return out;
    }
    if inner == 1 {
        if len >= PAR_MIN && outer > 1 {
            par_chunks(&mut out, d, row_fn);
        } else {
            out.chunks_exact_mut(d).enumerate().for_each(|(o, dst)| row_fn(o, dst));
        }
        return out;
    }
    let (tiles_per, optr) = (inner.div_ceil(COL_TILE), SendPtr(out.as_mut_ptr()));
    let total_tasks = outer * tiles_per;
    let run = |t: usize| {
        let optr = &optr;
        let (o, ct) = (t / tiles_per, t % tiles_per);
        let (c0, tw) = (ct * COL_TILE, COL_TILE.min(inner - ct * COL_TILE));
        // SAFETY: `(o, ct)` owns disjoint columns `c0..c0 + tw` of outer plane `o`.
        col_fn(o, c0, tw, unsafe { optr.0.add(o * d * inner) });
    };
    if len >= PAR_MIN && total_tasks > 1 {
        par_for(total_tasks, &run);
    } else {
        (0..total_tasks).for_each(run);
    }
    out
}

/// Softmax (`!log`) or log-softmax (`log`) along the middle dimension of `[outer, d, inner]`.
pub(crate) fn softmax(x: &[f32], dims: (usize, usize, usize), log: bool) -> Vec<f32> {
    let (_, d, inner) = dims;
    dispatch_softmax_grid(
        x.len(),
        dims,
        &|o, dst| softmax_row(&x[o * d..(o + 1) * d], dst, log),
        &|o, c0, tw, dst_base| {
            let src = &x[o * d * inner..(o + 1) * d * inner];
            // SAFETY: caller guarantees disjoint column strip `c0..c0 + tw`.
            unsafe {
                if log {
                    softmax_col_tile::<true>(src, dst_base, d, inner, c0, tw);
                } else {
                    softmax_col_tile::<false>(src, dst_base, d, inner, c0, tw);
                }
            }
        },
    )
}
