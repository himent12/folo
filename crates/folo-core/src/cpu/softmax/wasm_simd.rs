//! WebAssembly SIMD128 (`v128`, 4-lane `f32x4`) `softmax` / `log_softmax` forward and backward kernels.

#![cfg(all(target_arch = "wasm32", target_feature = "simd128"))]

use std::arch::wasm32::*;

use super::COL_TILE;
use crate::cpu::elementwise::{exp_scalar, exp4_wasm, fast_exp, ln_scalar, ln4_wasm};

macro_rules! wasm_tile_loop {
    (x2, $tw:expr, $j:ident => $v:expr; $jj:ident => $s:expr) => {{
        let (v8, v4, mut $j) = ($tw / 8 * 8, $tw / 4 * 4, 0usize);
        while $j < v8 {
            $v;
            {
                let $j = $j + 4;
                $v;
            }
            $j += 8;
        }
        if $j < v4 {
            $v;
        }
        for $jj in v4..$tw {
            $s;
        }
    }};
    ($tw:expr, $j:ident => $v:expr; $jj:ident => $s:expr) => {{
        let (v4, mut $j) = ($tw / 4 * 4, 0usize);
        while $j < v4 {
            $v;
            $j += 4;
        }
        for $jj in v4..$tw {
            $s;
        }
    }};
}

/// 4-lane Wasm SIMD128 twin of [`fast_exp`] (non-FMA, bitwise identical for every `f32` including NaN payloads).
#[inline(always)]
pub(super) fn fast_exp4(x: v128) -> v128 {
    let xc = f32x4_pmin(f32x4_splat(89.0), f32x4_pmax(f32x4_splat(-104.0), x));
    let magic = f32x4_splat(12_582_912.0);
    let n = f32x4_sub(f32x4_add(f32x4_mul(xc, f32x4_splat(std::f32::consts::LOG2_E)), magic), magic);
    let r = f32x4_sub(
        f32x4_sub(xc, f32x4_mul(n, f32x4_splat(0.693_359_4))),
        f32x4_mul(n, f32x4_splat(-2.121_944_4e-4)),
    );
    let mut p = f32x4_splat(1.987_569_1e-4);
    for c in [1.398_199_9e-3, 8.333_452e-3, 4.166_579_6e-2, 1.666_666_5e-1, 0.5] {
        p = f32x4_add(f32x4_mul(p, r), f32x4_splat(c));
    }
    let y = f32x4_add(f32x4_add(f32x4_mul(f32x4_mul(p, r), r), r), f32x4_splat(1.0));
    let ni = i32x4_trunc_sat_f32x4(n);
    let (n1, bias) = (i32x4_shr(ni, 1), i32x4_splat(127));
    let n2 = i32x4_sub(ni, n1);
    let s1 = i32x4_shl(i32x4_add(n1, bias), 23);
    let s2 = i32x4_shl(i32x4_add(n2, bias), 23);
    v128_bitselect(x, f32x4_mul(f32x4_mul(y, s1), s2), f32x4_ne(x, x))
}

#[inline]
fn hsum16_wasm(a: [v128; 4], rest_vals: &[f32]) -> f32 {
    let mut acc = [0f32; 16];
    // SAFETY: `acc` holds 16 floats.
    unsafe {
        for (k, &v) in a.iter().enumerate() {
            v128_store(acc.as_mut_ptr().add(k * 4) as *mut v128, v);
        }
    }
    rest_vals.iter().enumerate().for_each(|(i, &v)| acc[i] += v);
    acc.into_iter().sum()
}

pub(super) fn row_max_and_nan_wasm(src: &[f32]) -> (f32, bool) {
    let (mut m0, mut m1) = (f32x4_splat(f32::NEG_INFINITY), f32x4_splat(f32::NEG_INFINITY));
    let (mut nan0, mut nan1) = (i32x4_splat(0), i32x4_splat(0));
    let (chunks, rest) = src.as_chunks::<8>();
    for c in chunks {
        // SAFETY: `c` is 8 floats; `f32x4_pmax(m, v)` preserves `m` on NaN.
        unsafe {
            let (v0, v1) =
                (v128_load(c.as_ptr() as *const v128), v128_load(c.as_ptr().add(4) as *const v128));
            (m0, m1) = (f32x4_pmax(m0, v0), f32x4_pmax(m1, v1));
            (nan0, nan1) = (v128_or(nan0, f32x4_ne(v0, v0)), v128_or(nan1, f32x4_ne(v1, v1)));
        }
    }
    let (c4, tail) = rest.as_chunks::<4>();
    for c in c4 {
        // SAFETY: `c` is 4 floats.
        unsafe {
            let v = v128_load(c.as_ptr() as *const v128);
            (m0, nan0) = (f32x4_pmax(m0, v), v128_or(nan0, f32x4_ne(v, v)));
        }
    }
    let mut lanes = [0f32; 4];
    // SAFETY: `lanes` holds 4 floats.
    unsafe { v128_store(lanes.as_mut_ptr() as *mut v128, f32x4_pmax(m0, m1)) };
    let init = (lanes.into_iter().fold(f32::NEG_INFINITY, f32::max), v128_any_true(v128_or(nan0, nan1)));
    tail.iter().fold(init, |(m, n), &v| if v.is_nan() { (m, true) } else { (m.max(v), n) })
}

pub(super) fn exp_shifted_sum_wasm<const WRITE: bool>(src: &[f32], dst: &mut [f32], m: f32) -> f32 {
    if WRITE {
        assert_eq!(src.len(), dst.len());
    }
    let (mv, mut acc) = (f32x4_splat(m), [f32x4_splat(0.0); 4]);
    let ((sc, sr), dp) = (src.as_chunks::<16>(), dst.as_mut_ptr());
    for (idx, s) in sc.iter().enumerate() {
        // SAFETY: `s` is 16 floats; when `WRITE`, `dst.len() == src.len()`.
        unsafe {
            for (k, a) in acc.iter_mut().enumerate() {
                let off = k * 4;
                let e = fast_exp4(f32x4_sub(v128_load(s.as_ptr().add(off) as *const v128), mv));
                if WRITE {
                    v128_store(dp.add(idx * 16 + off) as *mut v128, e);
                }
                *a = f32x4_add(*a, e);
            }
        }
    }
    if WRITE {
        let dr = &mut dst[sc.len() * 16..];
        dr.iter_mut().zip(sr).for_each(|(d, &s)| *d = fast_exp(s - m));
        hsum16_wasm(acc, dr)
    } else {
        let mut rbuf = [0f32; 16];
        sr.iter().enumerate().for_each(|(i, &v)| rbuf[i] = fast_exp(v - m));
        hsum16_wasm(acc, &rbuf[..sr.len()])
    }
}

pub(super) fn apply_row_pass_wasm<const MODE: u8>(src: &[f32], dst: &mut [f32], m: f32, k1: f32) -> usize {
    if MODE != 0 {
        assert_eq!(src.len(), dst.len());
    }
    let ((mv, kv), (dc, _)) = ((f32x4_splat(m), f32x4_splat(k1)), dst.as_chunks_mut::<8>());
    for (idx, d) in dc.iter_mut().enumerate() {
        // SAFETY: `d` is 8 floats; when `MODE != 0`, `src.len() == dst.len()` was asserted above.
        unsafe {
            let dp = d.as_mut_ptr();
            for off in [0usize, 4] {
                let out = match MODE {
                    0 => f32x4_mul(v128_load(dp.add(off) as *const v128), kv),
                    1 => f32x4_sub(
                        f32x4_sub(v128_load(src.as_ptr().add(idx * 8 + off) as *const v128), mv),
                        kv,
                    ),
                    _ => f32x4_mul(
                        fast_exp4(f32x4_sub(v128_load(src.as_ptr().add(idx * 8 + off) as *const v128), mv)),
                        kv,
                    ),
                };
                v128_store(dp.add(off) as *mut v128, out);
            }
        }
    }
    dc.len() * 8
}

/// # Safety
/// `dst_base` points to `d * inner` floats and no other task writes columns `c0..c0 + tw`.
pub(super) unsafe fn softmax_col_tile_wasm<const LOG: bool>(
    src: &[f32],
    dst_base: *mut f32,
    d: usize,
    inner: usize,
    c0: usize,
    tw: usize,
) {
    let (mut m, mut s, mut k) = ([f32::NEG_INFINITY; COL_TILE], [0f32; COL_TILE], [0f32; COL_TILE]);
    let (pos_inf, one) = (f32x4_splat(f32::INFINITY), f32x4_splat(1.0));
    // SAFETY: `j + 4 <= tw <= COL_TILE`; caller guarantees disjoint ownership of `c0..c0 + tw`.
    unsafe {
        for r in 0..d {
            let srow = &src[r * inner + c0..r * inner + c0 + tw];
            wasm_tile_loop!(x2, tw, j => {
                let mp = m.as_mut_ptr().add(j) as *mut v128;
                v128_store(mp, f32x4_pmax(v128_load(mp as *const v128), v128_load(srow.as_ptr().add(j) as *const v128)));
            }; jj => m[jj] = m[jj].max(srow[jj]));
        }
        wasm_tile_loop!(tw, j => {
            let mp = m.as_mut_ptr().add(j) as *mut v128;
            let mv = v128_load(mp as *const v128);
            v128_store(mp, v128_and(mv, f32x4_lt(f32x4_abs(mv), pos_inf)));
        }; jj => if !m[jj].is_finite() { m[jj] = 0.0 });
        for r in 0..d {
            let (srow, dptr) = (&src[r * inner + c0..r * inner + c0 + tw], dst_base.add(r * inner + c0));
            wasm_tile_loop!(tw, j => {
                let ap = s.as_mut_ptr().add(j) as *mut v128;
                let e = fast_exp4(f32x4_sub(v128_load(srow.as_ptr().add(j) as *const v128), v128_load(m.as_ptr().add(j) as *const v128)));
                if !LOG { v128_store(dptr.add(j) as *mut v128, e); }
                v128_store(ap, f32x4_add(v128_load(ap as *const v128), e));
            }; jj => {
                let e = fast_exp(srow[jj] - m[jj]);
                if !LOG { *dptr.add(jj) = e; }
                s[jj] += e;
            });
        }
        wasm_tile_loop!(tw, j => {
            let sv = v128_load(s.as_ptr().add(j) as *const v128);
            v128_store(k.as_mut_ptr().add(j) as *mut v128, if LOG { ln4_wasm(sv) } else { f32x4_div(one, sv) });
        }; jj => k[jj] = if LOG { ln_scalar(s[jj]) } else { 1.0 / s[jj] });
        for r in 0..d {
            let (srow, dptr) = (&src[r * inner + c0..r * inner + c0 + tw], dst_base.add(r * inner + c0));
            wasm_tile_loop!(tw, j => {
                let (dp, kv) = (dptr.add(j) as *mut v128, v128_load(k.as_ptr().add(j) as *const v128));
                let out = if LOG {
                    f32x4_sub(f32x4_sub(v128_load(srow.as_ptr().add(j) as *const v128), v128_load(m.as_ptr().add(j) as *const v128)), kv)
                } else {
                    f32x4_mul(v128_load(dp as *const v128), kv)
                };
                v128_store(dp, out);
            }; jj => *dptr.add(jj) = if LOG { (srow[jj] - m[jj]) - k[jj] } else { *dptr.add(jj) * k[jj] });
        }
    }
}

pub(super) fn reduce_block_wasm<const DOT: bool>(g: &[f32], y: &[f32]) -> f32 {
    if DOT {
        assert_eq!(g.len(), y.len());
    }
    let ((gc, gr), mut acc) = (g.as_chunks::<16>(), [f32x4_splat(0.0); 4]);
    for (idx, gs) in gc.iter().enumerate() {
        // SAFETY: `gs` is 16 floats; when `DOT`, `y.len() == g.len()`.
        unsafe {
            for (k, a) in acc.iter_mut().enumerate() {
                let off = k * 4;
                let gv = v128_load(gs.as_ptr().add(off) as *const v128);
                let t = if DOT {
                    f32x4_mul(gv, v128_load(y.as_ptr().add(idx * 16 + off) as *const v128))
                } else {
                    gv
                };
                *a = f32x4_add(*a, t);
            }
        }
    }
    if DOT {
        let mut rprod = [0f32; 16];
        gr.iter().zip(&y[gc.len() * 16..]).enumerate().for_each(|(i, (&gv, &yv))| rprod[i] = gv * yv);
        hsum16_wasm(acc, &rprod[..gr.len()])
    } else {
        hsum16_wasm(acc, gr)
    }
}

pub(super) fn softmax_bwd_row_apply_wasm<const LOG: bool>(
    y: &[f32],
    g: &[f32],
    out: &mut [f32],
    red: f32,
) -> usize {
    assert!(y.len() == g.len() && y.len() == out.len());
    let ((yc, _), (gc, _), (oc, _), rv) =
        (y.as_chunks::<8>(), g.as_chunks::<8>(), out.as_chunks_mut::<8>(), f32x4_splat(red));
    for ((ys, gs), os) in yc.iter().zip(gc).zip(oc.iter_mut()) {
        // SAFETY: `ys`, `gs`, `os` are 8 floats.
        unsafe {
            for off in [0usize, 4] {
                let (yv, gv) = (
                    v128_load(ys.as_ptr().add(off) as *const v128),
                    v128_load(gs.as_ptr().add(off) as *const v128),
                );
                let res = if LOG {
                    f32x4_sub(gv, f32x4_mul(exp4_wasm(yv), rv))
                } else {
                    f32x4_mul(yv, f32x4_sub(gv, rv))
                };
                v128_store(os.as_mut_ptr().add(off) as *mut v128, res);
            }
        }
    }
    oc.len() * 8
}

/// # Safety
/// `dst_base` points to `d * inner` floats and no other task writes columns `c0..c0 + tw`.
pub(super) unsafe fn softmax_bwd_col_tile_wasm<const LOG: bool>(
    y: &[f32],
    g: &[f32],
    dst_base: *mut f32,
    d: usize,
    inner: usize,
    c0: usize,
    tw: usize,
) {
    let mut red = [0f32; COL_TILE];
    // SAFETY: `j + 4 <= tw <= COL_TILE`; caller guarantees disjoint ownership of `c0..c0 + tw`.
    unsafe {
        for r in 0..d {
            let off = r * inner + c0;
            let (yrow, grow) = (&y[off..off + tw], &g[off..off + tw]);
            wasm_tile_loop!(tw, j => {
                let (rp, gv) = (red.as_mut_ptr().add(j) as *mut v128, v128_load(grow.as_ptr().add(j) as *const v128));
                let t = if LOG { gv } else { f32x4_mul(gv, v128_load(yrow.as_ptr().add(j) as *const v128)) };
                v128_store(rp, f32x4_add(v128_load(rp as *const v128), t));
            }; jj => red[jj] += if LOG { grow[jj] } else { grow[jj] * yrow[jj] });
        }
        for r in 0..d {
            let off = r * inner + c0;
            let (yrow, grow, dptr) = (&y[off..off + tw], &g[off..off + tw], dst_base.add(off));
            wasm_tile_loop!(tw, j => {
                let (yv, gv, rv) = (v128_load(yrow.as_ptr().add(j) as *const v128), v128_load(grow.as_ptr().add(j) as *const v128), v128_load(red.as_ptr().add(j) as *const v128));
                let res = if LOG { f32x4_sub(gv, f32x4_mul(exp4_wasm(yv), rv)) } else { f32x4_mul(yv, f32x4_sub(gv, rv)) };
                v128_store(dptr.add(j) as *mut v128, res);
            }; jj => *dptr.add(jj) = if LOG { grow[jj] - exp_scalar(yrow[jj]) * red[jj] } else { yrow[jj] * (grow[jj] - red[jj]) });
        }
    }
}
