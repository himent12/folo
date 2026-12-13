//! Cache-tiled AVX2 online `softmax` / `log_softmax` and fused `softmax_backward`.

mod backward;
#[cfg(test)]
mod tests;
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod wasm_simd;

pub(crate) use backward::softmax_backward;

use super::elementwise::{SendPtr, fast_exp, ln_scalar};
#[cfg(target_arch = "x86_64")]
pub(super) use super::has_avx2;
#[cfg(target_arch = "x86_64")]
use super::simd_avx2;
use super::{PAR_MIN, alloc_uninit, run_par, run_par_chunks};

const ROW_TILE: usize = 4096;
const ONLINE_TILE: usize = 2048;
pub(super) const COL_TILE: usize = 256;

/// 2x-unrolled SIMD loop over `0..tw` followed by scalar tail `done..tw`.
#[cfg(any(target_arch = "x86_64", all(target_arch = "wasm32", target_feature = "simd128")))]
macro_rules! tile_loop {
    ($tw:expr, $step:expr, $j:ident => $v:expr; $jj:ident => $s:expr) => {{
        let done = crate::cpu::simd_step_2x!($tw, $step, |$j| { $v });
        for $jj in done..$tw {
            $s;
        }
    }};
}

/// Generate all 9 SIMD forward + backward softmax kernels for AVX2 (`lanes = 8`) or Wasm SIMD128 (`lanes = 4`).
#[cfg(any(target_arch = "x86_64", all(target_arch = "wasm32", target_feature = "simd128")))]
macro_rules! define_softmax_simd {
    (
        $v:ident, lanes: $lanes:literal, step2: $step2:literal, k16: $k16:literal, [$(#[$meta:meta])*],
        exp_fn: $fast_exp_fn:ident, row_max: $row_max:ident, exp_sum: $exp_sum:ident,
        row_pass: $row_pass:ident, col_tile: $col_tile:ident,
        red_blk: $red_blk:ident, bwd_row: $bwd_row:ident, bwd_col: $bwd_col:ident
    ) => {
        $(#[$meta])*
        #[inline]
        pub(super) fn $fast_exp_fn(x: $v!(ty)) -> $v!(ty) {
            let xc = $v!(min_c $v!(max_c x, $v!(splat -104.0)), $v!(splat 89.0));
            let magic = $v!(splat 12_582_912.0);
            let n = $v!(sub $v!(add $v!(mul xc, $v!(splat std::f32::consts::LOG2_E)), magic), magic);
            let r = $v!(sub $v!(sub xc, $v!(mul n, $v!(splat 0.693_359_4))), $v!(mul n, $v!(splat -2.121_944_4e-4)));
            let mut p = $v!(splat 1.987_569_1e-4);
            for c in [1.398_199_9e-3, 8.333_452e-3, 4.166_579_6e-2, 1.666_666_5e-1, 0.5] {
                p = $v!(add $v!(mul p, r), $v!(splat c));
            }
            let y = $v!(add $v!(add $v!(mul $v!(mul p, r), r), r), $v!(splat 1.0));
            let ni = $v!(cvtti n);
            let (n1, bias) = ($v!(srai1 ni), $v!(isplat 127));
            let n2 = $v!(isub ni, n1);
            let (s1, s2) = ($v!(pow2 n1, bias), $v!(pow2 n2, bias));
            $v!(select_nan x, $v!(mul $v!(mul y, s1), s2))
        }

        $(#[$meta])*
        #[inline]
        fn hsum16_v(a: [$v!(ty); $k16], rest_vals: &[f32]) -> f32 {
            let mut acc = [0f32; 16];
            // SAFETY: `acc` holds 16 floats (`$k16 * $lanes == 16`).
            unsafe {
                for (k, &vv) in a.iter().enumerate() {
                    $v!(st acc.as_mut_ptr().add(k * $lanes), vv);
                }
            }
            rest_vals.iter().enumerate().for_each(|(i, &vv)| acc[i] += vv);
            acc.into_iter().sum()
        }

        $(#[$meta])*
        pub(super) fn $row_max(src: &[f32]) -> (f32, bool) {
            let (mut m, mut nan) = ([$v!(splat f32::NEG_INFINITY); 2], [$v!(zero_mask); 2]);
            let ((chunks, rest), mut lanes) = (src.as_chunks::<$step2>(), [0f32; $lanes]);
            // SAFETY: chunk widths match `$step2` / `$lanes` and `lanes` holds `$lanes` floats.
            let tail = unsafe {
                for c in chunks {
                    for k in 0..2 {
                        let vv = $v!(ld c.as_ptr().add(k * $lanes));
                        (m[k], nan[k]) = ($v!(max_acc m[k], vv), $v!(or_nan nan[k], vv));
                    }
                }
                let (c1, tail) = rest.as_chunks::<$lanes>();
                for c in c1 {
                    let vv = $v!(ld c.as_ptr());
                    (m[0], nan[0]) = ($v!(max_acc m[0], vv), $v!(or_nan nan[0], vv));
                }
                $v!(st lanes.as_mut_ptr(), $v!(max_acc m[0], m[1]));
                tail
            };
            let init = (lanes.into_iter().fold(f32::NEG_INFINITY, f32::max), $v!(any_mask $v!(or nan[0], nan[1])));
            tail.iter().fold(init, |(m, n), &vv| if vv.is_nan() { (m, true) } else { (m.max(vv), n) })
        }

        $(#[$meta])*
        pub(super) unsafe fn $exp_sum<const WRITE: bool>(src: &[f32], dst: &mut [f32], m: f32) -> f32 {
            let (mv, mut acc) = ($v!(splat m), [$v!(zero); $k16]);
            let ((sc, sr), dp) = (src.as_chunks::<16>(), dst.as_mut_ptr());
            for (idx, s) in sc.iter().enumerate() {
                // SAFETY: `s` is 16 floats; when `WRITE`, `dst.len() == src.len()`.
                unsafe {
                    for (k, a) in acc.iter_mut().enumerate() {
                        let off = k * $lanes;
                        let e = $fast_exp_fn($v!(sub $v!(ld s.as_ptr().add(off)), mv));
                        if WRITE {
                            $v!(st dp.add(idx * 16 + off), e);
                        }
                        *a = $v!(add *a, e);
                    }
                }
            }
            let mut rbuf = [0f32; 16];
            for (i, &vv) in sr.iter().enumerate() {
                rbuf[i] = crate::cpu::elementwise::fast_exp(vv - m);
                if WRITE {
                    dst[sc.len() * 16 + i] = rbuf[i];
                }
            }
            hsum16_v(acc, &rbuf[..sr.len()])
        }

        $(#[$meta])*
        pub(super) unsafe fn $row_pass<const MODE: u8>(src: &[f32], dst: &mut [f32], m: f32, k1: f32) -> usize {
            let ((mv, kv), (dc, _)) = (($v!(splat m), $v!(splat k1)), dst.as_chunks_mut::<$step2>());
            for (idx, d) in dc.iter_mut().enumerate() {
                // SAFETY: `d` is `$step2` floats; when `MODE != 0`, `src.len() == dst.len()` asserted by caller.
                unsafe {
                    let dp = d.as_mut_ptr();
                    for off in [0usize, $lanes] {
                        let out = match MODE {
                            0 => $v!(mul $v!(ld dp.add(off)), kv),
                            1 => $v!(sub $v!(sub $v!(ld src.as_ptr().add(idx * $step2 + off)), mv), kv),
                            _ => $v!(mul $fast_exp_fn($v!(sub $v!(ld src.as_ptr().add(idx * $step2 + off)), mv)), kv),
                        };
                        $v!(st dp.add(off), out);
                    }
                }
            }
            dc.len() * $step2
        }

        $(#[$meta])*
        pub(super) unsafe fn $col_tile<const LOG: bool>(
            src: &[f32], dst_base: *mut f32, d: usize, inner: usize, c0: usize, tw: usize,
        ) {
            let (mut m, mut s, mut k) = ([f32::NEG_INFINITY; crate::cpu::softmax::COL_TILE], [0f32; crate::cpu::softmax::COL_TILE], [0f32; crate::cpu::softmax::COL_TILE]);
            let one = $v!(splat 1.0);
            // SAFETY: `j + $lanes <= tw <= COL_TILE`; caller guarantees disjoint ownership of `c0..c0 + tw`.
            unsafe {
                for r in 0..d {
                    let srow = &src[r * inner + c0..r * inner + c0 + tw];
                    tile_loop!(tw, $lanes, j => {
                        let mp = m.as_mut_ptr().add(j);
                        $v!(st mp, $v!(max_acc $v!(ld mp as *const f32), $v!(ld srow.as_ptr().add(j))));
                    }; jj => m[jj] = m[jj].max(srow[jj]));
                }
                tile_loop!(tw, $lanes, j => {
                    let mp = m.as_mut_ptr().add(j);
                    $v!(st mp, $v!(fin $v!(ld mp as *const f32)));
                }; jj => if !m[jj].is_finite() { m[jj] = 0.0 });
                for r in 0..d {
                    let (srow, dptr) = (&src[r * inner + c0..r * inner + c0 + tw], dst_base.add(r * inner + c0));
                    tile_loop!(tw, $lanes, j => {
                        let ap = s.as_mut_ptr().add(j);
                        let e = $fast_exp_fn($v!(sub $v!(ld srow.as_ptr().add(j)), $v!(ld m.as_ptr().add(j))));
                        if !LOG { $v!(st dptr.add(j), e); }
                        $v!(st ap, $v!(add $v!(ld ap as *const f32), e));
                    }; jj => {
                        let e = crate::cpu::elementwise::fast_exp(srow[jj] - m[jj]);
                        if !LOG { *dptr.add(jj) = e; }
                        s[jj] += e;
                    });
                }
                tile_loop!(tw, $lanes, j => {
                    let sv = $v!(ld s.as_ptr().add(j));
                    $v!(st k.as_mut_ptr().add(j), if LOG { $v!(ln sv) } else { $v!(div one, sv) });
                }; jj => k[jj] = if LOG { crate::cpu::elementwise::ln_scalar(s[jj]) } else { 1.0 / s[jj] });
                for r in 0..d {
                    let (srow, dptr) = (&src[r * inner + c0..r * inner + c0 + tw], dst_base.add(r * inner + c0));
                    tile_loop!(tw, $lanes, j => {
                        let (dp, kv) = (dptr.add(j), $v!(ld k.as_ptr().add(j)));
                        let out = if LOG {
                            $v!(sub $v!(sub $v!(ld srow.as_ptr().add(j)), $v!(ld m.as_ptr().add(j))), kv)
                        } else {
                            $v!(mul $v!(ld dp as *const f32), kv)
                        };
                        $v!(st dp, out);
                    }; jj => *dptr.add(jj) = if LOG { (srow[jj] - m[jj]) - k[jj] } else { *dptr.add(jj) * k[jj] });
                }
            }
        }

        $(#[$meta])*
        pub(super) unsafe fn $red_blk<const DOT: bool>(g: &[f32], y: &[f32]) -> f32 {
            let ((gc, gr), mut acc) = (g.as_chunks::<16>(), [$v!(zero); $k16]);
            for (idx, gs) in gc.iter().enumerate() {
                // SAFETY: `gs` is 16 floats; when `DOT`, `y.len() == g.len()`.
                unsafe {
                    for (k, a) in acc.iter_mut().enumerate() {
                        let off = k * $lanes;
                        let gv = $v!(ld gs.as_ptr().add(off));
                        let t = if DOT { $v!(mul gv, $v!(ld y.as_ptr().add(idx * 16 + off))) } else { gv };
                        *a = $v!(add *a, t);
                    }
                }
            }
            if DOT {
                let mut rprod = [0f32; 16];
                gr.iter().zip(&y[gc.len() * 16..]).enumerate().for_each(|(i, (&gv, &yv))| rprod[i] = gv * yv);
                hsum16_v(acc, &rprod[..gr.len()])
            } else {
                hsum16_v(acc, gr)
            }
        }

        $(#[$meta])*
        pub(super) fn $bwd_row<const LOG: bool>(y: &[f32], g: &[f32], out: &mut [f32], red: f32) -> usize {
            let ((yc, _), (gc, _), (oc, _), rv) =
                (y.as_chunks::<$step2>(), g.as_chunks::<$step2>(), out.as_chunks_mut::<$step2>(), $v!(splat red));
            for ((ys, gs), os) in yc.iter().zip(gc).zip(oc.iter_mut()) {
                // SAFETY: `ys`, `gs`, `os` are `$step2` floats.
                unsafe {
                    for off in [0usize, $lanes] {
                        let (yv, gv) = ($v!(ld ys.as_ptr().add(off)), $v!(ld gs.as_ptr().add(off)));
                        let res = if LOG { $v!(sub gv, $v!(mul $v!(exp yv), rv)) } else { $v!(mul yv, $v!(sub gv, rv)) };
                        $v!(st os.as_mut_ptr().add(off), res);
                    }
                }
            }
            oc.len() * $step2
        }

        $(#[$meta])*
        pub(super) unsafe fn $bwd_col<const LOG: bool>(
            y: &[f32], g: &[f32], dst_base: *mut f32, d: usize, inner: usize, c0: usize, tw: usize,
        ) {
            let mut red = [0f32; crate::cpu::softmax::COL_TILE];
            // SAFETY: `j + $lanes <= tw <= COL_TILE`; caller guarantees disjoint ownership of `c0..c0 + tw`.
            unsafe {
                for r in 0..d {
                    let off = r * inner + c0;
                    let (yrow, grow) = (&y[off..off + tw], &g[off..off + tw]);
                    tile_loop!(tw, $lanes, j => {
                        let (rp, gv) = (red.as_mut_ptr().add(j), $v!(ld grow.as_ptr().add(j)));
                        let t = if LOG { gv } else { $v!(mul gv, $v!(ld yrow.as_ptr().add(j))) };
                        $v!(st rp, $v!(add $v!(ld rp as *const f32), t));
                    }; jj => red[jj] += if LOG { grow[jj] } else { grow[jj] * yrow[jj] });
                }
                for r in 0..d {
                    let off = r * inner + c0;
                    let (yrow, grow, dptr) = (&y[off..off + tw], &g[off..off + tw], dst_base.add(off));
                    tile_loop!(tw, $lanes, j => {
                        let (yv, gv, rv) = ($v!(ld yrow.as_ptr().add(j)), $v!(ld grow.as_ptr().add(j)), $v!(ld red.as_ptr().add(j)));
                        let res = if LOG { $v!(sub gv, $v!(mul $v!(exp yv), rv)) } else { $v!(mul yv, $v!(sub gv, rv)) };
                        $v!(st dptr.add(j), res);
                    }; jj => *dptr.add(jj) = if LOG { grow[jj] - crate::cpu::elementwise::exp_scalar(yrow[jj]) * red[jj] } else { yrow[jj] * (grow[jj] - red[jj]) });
                }
            }
        }
    };
}
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
pub(super) use {define_softmax_simd, tile_loop};

#[cfg(target_arch = "x86_64")]
define_softmax_simd!(
    simd_avx2, lanes: 8, step2: 16, k16: 2, [#[target_feature(enable = "avx2")]],
    exp_fn: fast_exp8, row_max: row_max_and_nan_avx2, exp_sum: exp_shifted_sum_avx2,
    row_pass: apply_row_pass_avx2, col_tile: softmax_col_tile_avx2,
    red_blk: reduce_block_avx2, bwd_row: softmax_bwd_row_apply_avx2, bwd_col: softmax_bwd_col_tile_avx2
);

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
        // SAFETY: lengths asserted above.
        return unsafe { wasm_simd::exp_shifted_sum_wasm::<WRITE>(src, dst, m) };
    }
    let mut acc = [0f32; 16];
    for (ci, s) in src.chunks(16).enumerate() {
        for (i, &v) in s.iter().enumerate() {
            let e = fast_exp(v - m);
            if WRITE {
                dst[ci * 16 + i] = e;
            }
            acc[i] += e;
        }
    }
    acc.into_iter().sum()
}

/// Final row write: `MODE = 0` (`dst *= k1`), `1` (`dst = (src - m) - k1`), `2` (`dst = fast_exp(src - m) * k1`).
fn apply_row_pass<const MODE: u8>(src: &[f32], dst: &mut [f32], m: f32, k1: f32) {
    if MODE != 0 {
        assert_eq!(src.len(), dst.len());
    }
    // SAFETY: AVX2 detected when selected and bounds asserted above.
    let done = super::simd_done!(
        x86: dst.len() >= 16 && has_avx2() => unsafe { apply_row_pass_avx2::<MODE>(src, dst, m, k1) },
        wasm: dst.len() >= 8 => unsafe { wasm_simd::apply_row_pass_wasm::<MODE>(src, dst, m, k1) },
    );
    match MODE {
        0 => dst[done..].iter_mut().for_each(|y| *y *= k1),
        1 => dst[done..].iter_mut().zip(&src[done..]).for_each(|(y, &v)| *y = (v - m) - k1),
        _ => dst[done..].iter_mut().zip(&src[done..]).for_each(|(y, &v)| *y = fast_exp(v - m) * k1),
    }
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
            (s_cur, m_cur) = (s_cur * ((m_cur as f64) - (mt as f64)).exp() + st, mt);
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
    let srow = |r: usize| &src[r * inner + c0..r * inner + c0 + tw];
    // SAFETY: disjoint column strip `c0..c0 + tw` of row `r`.
    let drow = |r: usize| unsafe { std::slice::from_raw_parts_mut(dst_base.add(r * inner + c0), tw) };
    for r in 0..d {
        m[..tw].iter_mut().zip(srow(r)).for_each(|(a, &v)| *a = a.max(v));
    }
    m[..tw].iter_mut().filter(|a| !a.is_finite()).for_each(|a| *a = 0.0);
    for r in 0..d {
        let (sr, dr) = (srow(r), drow(r));
        for j in 0..tw {
            let e = fast_exp(sr[j] - m[j]);
            if !LOG {
                dr[j] = e;
            }
            s[j] += e;
        }
    }
    (0..tw).for_each(|j| k[j] = if LOG { ln_scalar(s[j]) } else { 1.0 / s[j] });
    for r in 0..d {
        let (sr, dr) = (srow(r), drow(r));
        (0..tw).for_each(|j| dr[j] = if LOG { (sr[j] - m[j]) - k[j] } else { dr[j] * k[j] });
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
        run_par_chunks(&mut out, d, len >= PAR_MIN, row_fn);
        return out;
    }
    let (tiles_per, optr) = (inner.div_ceil(COL_TILE), SendPtr(out.as_mut_ptr()));
    run_par(outer * tiles_per, len >= PAR_MIN, |t| {
        let (o, ct) = (t / tiles_per, t % tiles_per);
        let (c0, tw) = (ct * COL_TILE, COL_TILE.min(inner - ct * COL_TILE));
        // SAFETY: `(o, ct)` owns disjoint columns `c0..c0 + tw` of outer plane `o`.
        col_fn(o, c0, tw, unsafe { optr.ptr().add(o * d * inner) });
    });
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
                let f = if log { softmax_col_tile::<true> } else { softmax_col_tile::<false> };
                f(src, dst_base, d, inner, c0, tw);
            }
        },
    )
}
