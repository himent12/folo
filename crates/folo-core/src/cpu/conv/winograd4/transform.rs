//! Winograd F(4x4, 3x3) input (`Bᵀ d B`) and output (`Aᵀ M A`) transforms for interpolation points
//! `(0, 1/2, -1/2, 1, -1, ∞)`: 8-tile AVX2/FMA + 4-tile SSE/FMA paths bit-exact with the scalar path.

#[cfg(target_arch = "x86_64")]
use crate::backend::UnaryOp;
#[cfg(target_arch = "x86_64")]
use crate::cpu::conv::winograd::{DenseRows, dense_epi, has_avx2_fma};
use crate::cpu::conv::{ChannelEpilogue, ConvGeom};
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

use super::{SEG, TileBlock};

const _: () = assert!(SEG <= 64);

macro_rules! bt_1d {
    ($d:expr; splat: $splat:expr, add: $add:expr, sub: $sub:expr, fmadd: $fmadd:expr, fmsub: $fmsub:expr, fnmadd: $fnmadd:expr) => {{
        let [d0, d1, d2, d3, d4, d5] = $d;
        let (c25, c50) = (($splat)(0.25), ($splat)(0.5));
        let (m_even, m_odd, t0) = (($sub)(d2, d4), ($sub)(d1, d3), ($sub)(d0, d2));
        let (s_even, s_odd) = (($fnmadd)(c25, d2, d4), ($fnmadd)(c25, d1, d3));
        [
            ($fmsub)(c25, t0, m_even),
            ($fmadd)(c50, m_odd, m_even),
            ($fnmadd)(c50, m_odd, m_even),
            ($add)(s_even, s_odd),
            ($sub)(s_even, s_odd),
            ($fmadd)(c25, m_odd, ($sub)(d5, d3)),
        ]
    }};
}
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
pub(super) use bt_1d;

macro_rules! at_1d {
    ($m:expr; splat: $splat:expr, add: $add:expr, sub: $sub:expr, fmadd: $fmadd:expr) => {{
        let [m0, m1, m2, m3, m4, m5] = $m;
        let (s12, d12, s34, d34) = (($add)(m1, m2), ($sub)(m1, m2), ($add)(m3, m4), ($sub)(m3, m4));
        [
            ($add)(($add)(m0, s12), s34),
            ($fmadd)(($splat)(0.5), d12, d34),
            ($fmadd)(($splat)(0.25), s12, s34),
            ($fmadd)(($splat)(0.125), d12, ($add)(d34, m5)),
        ]
    }};
}
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
pub(super) use at_1d;

#[inline(always)]
fn s_fmadd(a: f32, b: f32, c: f32) -> f32 {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        a * b + c
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        a.mul_add(b, c)
    }
}

#[inline(always)]
pub(super) fn bt_1d_scalar(d: [f32; 6]) -> [f32; 6] {
    bt_1d!(d; splat: |x: f32| x, add: |a, b| a + b, sub: |a, b| a - b, fmadd: s_fmadd, fmsub: |a, b, c: f32| s_fmadd(a, b, -c), fnmadd: |a: f32, b, c| s_fmadd(-a, b, c))
}

#[inline(always)]
pub(super) fn at_1d_scalar(m: [f32; 6]) -> [f32; 4] {
    at_1d!(m; splat: |x: f32| x, add: |a, b| a + b, sub: |a, b| a - b, fmadd: s_fmadd)
}

/// Shared F(4x4) input transform scaffolding across scalar, AVX2+SSE, and Wasm SIMD128.
macro_rules! winograd4_input_body {
    (
        planes: $planes:expr, ci0: $ci0:expr, g: $g:expr, blk: $blk:expr, v: $v:expr,
        h_simd: |$hs:ident, $htr:ident, $hlen:ident, $hk:ident| $h_simd:block,
        v_simd: |$vtr:ident, $vj:ident, $vdsts:ident, $vlen:ident, $vk:ident| $v_simd:block
    ) => {{
        use $crate::cpu::conv::winograd::{SEG, load_row_seg};
        use $crate::cpu::conv::winograd4::transform::bt_1d_scalar;
        let (c, h, w) = ($g.c, $g.h as isize, $g.w as isize);
        let [ph, pw] = $g.p.padding.map(|p| p as isize);
        let (tw, n, tb) = ($g.ow.div_ceil(4), $blk.n(), $blk.tb);
        let (mut tr, mut seg) = ([[[0f32; SEG]; 6]; 6], [0f32; 4 * SEG + 2]);
        for (cl, plane) in $planes.iter().enumerate() {
            let ci = $ci0 + cl;
            // SAFETY: row `(xi, ci)` belongs exclusively to this task.
            let row = |xi: usize| unsafe { std::slice::from_raw_parts_mut($v.add((xi * c + ci) * tb), tb) };
            for (ty, tx0, len, pos) in $blk.segments(tw) {
                let x0 = 4 * tx0 as isize - pw;
                let (lo, hi) = (x0.max(0), (x0 + 4 * len as isize + 2).min(w));
                let s = &mut seg[..4 * len + 2];
                for (r, tr_r) in tr.iter_mut().enumerate() {
                    load_row_seg(plane, 4 * ty as isize + r as isize - ph, (h, w), x0, (lo, hi), s);
                    let mut k = 0usize;
                    {
                        let ($hs, $htr, $hlen, $hk) = (&*s, &mut *tr_r, len, &mut k);
                        $h_simd
                    }
                    for kk in k..len {
                        let cols = bt_1d_scalar(s[4 * kk..][..6].try_into().unwrap());
                        tr_r.iter_mut().zip(&cols).for_each(|(dst_j, &val)| dst_j[kk] = val);
                    }
                }
                for j in 0..6 {
                    let dsts: [*mut f32; 6] = std::array::from_fn(|i| row(i * 6 + j)[pos..].as_mut_ptr());
                    let mut k = 0usize;
                    {
                        let ($vtr, $vj, $vdsts, $vlen, $vk) = (&tr, j, &dsts, len, &mut k);
                        $v_simd
                    }
                    for kk in k..len {
                        let ys = bt_1d_scalar(std::array::from_fn(|i| tr[i][j][kk]));
                        // SAFETY: `pos + kk < tb` in this task's owned row.
                        dsts.iter().zip(&ys).for_each(|(&dp, &yv)| unsafe { *dp.add(kk) = yv });
                    }
                }
            }
            if n < tb {
                (0..36).for_each(|xi| row(xi)[n..].fill(0.0));
            }
        }
    }};
}
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
pub(super) use winograd4_input_body;

/// Shared F(4x4) output transform scaffolding across scalar, AVX2+SSE, and Wasm SIMD128.
macro_rules! winograd4_output_body {
    (
        m: $m:expr, m_stride: $m_stride:expr, os: $os:expr, g: $g:expr, epi: $epi:expr,
        blk: $blk:expr, planes: $planes:expr, wt: $wt:expr, out: $out:expr,
        v_simd: |$vp:ident, $vsm:ident, $vj:ident, $vlen:ident, $vk:ident| $v_simd:block,
        h_simd: |$hsm:ident, $hlen:ident, $hout_len:ident, $hrow:ident, $hy:ident, $hbad:ident, $hdirect:ident, $hk:ident, $hoc:ident| $h_simd:block
    ) => {{
        use $crate::cpu::conv::winograd::SEG;
        use $crate::cpu::conv::winograd4::transform::{at_1d_scalar, direct_bad_tiles};
        let (oh, ow, tb, oc0) = ($g.oh, $g.ow, $blk.tb, $os.start);
        let tw = ow.div_ceil(4);
        let (mut sm, mut y) = ([[[0f32; SEG]; 6]; 4], [0f32; 4 * SEG]);
        for oc in $os {
            let mrow = |xi: usize| &$m[(xi * $m_stride + (oc - oc0)) * tb..][..tb];
            for (ty, tx0, len, pos) in $blk.segments(tw) {
                for j in 0..6 {
                    let ps: [*const f32; 6] = std::array::from_fn(|i| mrow(i * 6 + j)[pos..].as_ptr());
                    let mut k = 0usize;
                    {
                        let ($vp, $vsm, $vj, $vlen, $vk) = (&ps, &mut sm, j, len, &mut k);
                        $v_simd
                    }
                    for kk in k..len {
                        // SAFETY: `pos + kk < tb`.
                        let s = at_1d_scalar(std::array::from_fn(|i| unsafe { *ps[i].add(kk) }));
                        sm.iter_mut().zip(&s).for_each(|(sm_i, &sv)| sm_i[j][kk] = sv);
                    }
                }
                let ox0 = 4 * tx0;
                let out_len = (ox0 + 4 * len).min(ow) - ox0;
                let mut bad = 0u64;
                for (r, sm_r) in sm.iter().enumerate() {
                    let oy = 4 * ty + r;
                    if oy >= oh {
                        break;
                    }
                    // SAFETY: `row_dst` owns `out_len` floats of row `oy` in channel `oc`.
                    let row_dst = unsafe { $out.add((oc * oh + oy) * ow + ox0) };
                    let (mut k, mut direct_done) = (0usize, 0usize);
                    {
                        let ($hsm, $hlen, $hout_len, $hrow, $hy, $hbad, $hdirect, $hk, $hoc) =
                            (sm_r, len, out_len, row_dst, &mut y, &mut bad, &mut direct_done, &mut k, oc);
                        $h_simd
                    }
                    for (off, yy) in y.as_chunks_mut::<4>().0[k..len].iter_mut().enumerate() {
                        let kk = k + off;
                        *yy = at_1d_scalar(std::array::from_fn(|i| sm_r[i][kk]));
                        if yy.iter().any(|v| !v.is_finite()) {
                            bad |= 1u64 << kk;
                        }
                    }
                    if direct_done < out_len {
                        // SAFETY: remaining `out_len - direct_done` elements belong exclusively to this task.
                        let dst = unsafe {
                            std::slice::from_raw_parts_mut(row_dst.add(direct_done), out_len - direct_done)
                        };
                        dst.copy_from_slice(&y[direct_done..out_len]);
                        if let Some(e) = $epi {
                            e.apply(oc, dst);
                        }
                    }
                }
                if bad != 0 {
                    // SAFETY: every set bit in `bad` is in `0..len` of this task's owned segment.
                    unsafe { direct_bad_tiles($planes, $wt, oc, ty, tx0, bad, $g, $epi, $out) };
                }
            }
        }
    }};
}
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
pub(super) use winograd4_output_body;

/// Input transform `V[i * 6 + j][ci][pos] = (Bᵀ d B)[i][j]` for channels `ci0..` of `planes` in `blk`.
///
/// # Safety
/// `v` points to `36 · C · tb` floats and no other task accesses rows `(xi, ci0..ci0 + planes.len())`.
pub(super) unsafe fn input_transform(
    planes: &[&[f32]],
    ci0: usize,
    g: &ConvGeom,
    blk: TileBlock<'_>,
    v: *mut f32,
    allow_simd: bool,
) {
    #[cfg(target_arch = "x86_64")]
    if allow_simd && has_avx2_fma() {
        if let Some(plan) = DenseRows::<4, true>::new(g, blk) {
            // SAFETY: the plan describes this block and AVX2+FMA are available.
            return unsafe { dense_input(planes, ci0, g, blk, v, &plan) };
        }
        // SAFETY: AVX2+FMA detected; contract forwarded.
        return unsafe { input_transform_avx2(planes, ci0, g, blk, v) };
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if allow_simd {
        // SAFETY: contract forwarded.
        return unsafe { super::wasm::input_transform_wasm(planes, ci0, g, blk, v) };
    }
    let _ = allow_simd;
    winograd4_input_body!(planes: planes, ci0: ci0, g: g, blk: blk, v: v, h_simd: |_s, _tr, _len, _k| {}, v_simd: |_tr, _j, _dsts, _len, _k| {});
}

#[cfg(target_arch = "x86_64")]
macro_rules! bt8 { ($d:expr) => { bt_1d!($d; splat: |x| _mm256_set1_ps(x), add: _mm256_add_ps, sub: _mm256_sub_ps, fmadd: _mm256_fmadd_ps, fmsub: _mm256_fmsub_ps, fnmadd: _mm256_fnmadd_ps) }; }

#[cfg(target_arch = "x86_64")]
macro_rules! at8 { ($m:expr) => { at_1d!($m; splat: |x| _mm256_set1_ps(x), add: _mm256_add_ps, sub: _mm256_sub_ps, fmadd: _mm256_fmadd_ps) }; }

/// Six input columns of eight adjacent tiles. The last two overlap the next tile.
///
/// # Safety
/// `sp` points to 34 readable floats, and AVX2 is available.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn load8(sp: *const f32) -> [__m256; 6] {
    // SAFETY: the four vector loads and two broadcasts read exactly the stated span.
    unsafe {
        let rot1 = _mm256_setr_epi32(1, 2, 3, 4, 5, 6, 7, 0);
        let (v0, v1, v2, v3) = (
            _mm256_loadu_ps(sp),
            _mm256_loadu_ps(sp.add(8)),
            _mm256_loadu_ps(sp.add(16)),
            _mm256_loadu_ps(sp.add(24)),
        );
        let (p0, p1, p2, p3) = (
            _mm256_permute2f128_ps::<0x20>(v0, v2),
            _mm256_permute2f128_ps::<0x31>(v0, v2),
            _mm256_permute2f128_ps::<0x20>(v1, v3),
            _mm256_permute2f128_ps::<0x31>(v1, v3),
        );
        let (q0, q1, q2, q3) = (
            _mm256_unpacklo_ps(p0, p1),
            _mm256_unpackhi_ps(p0, p1),
            _mm256_unpacklo_ps(p2, p3),
            _mm256_unpackhi_ps(p2, p3),
        );
        let (d0, d1, d2, d3) = (
            _mm256_shuffle_ps::<0x44>(q0, q2),
            _mm256_shuffle_ps::<0xEE>(q0, q2),
            _mm256_shuffle_ps::<0x44>(q1, q3),
            _mm256_shuffle_ps::<0xEE>(q1, q3),
        );
        let d4 =
            _mm256_blend_ps::<0x80>(_mm256_permutevar8x32_ps(d0, rot1), _mm256_broadcast_ss(&*sp.add(32)));
        let d5 =
            _mm256_blend_ps::<0x80>(_mm256_permutevar8x32_ps(d1, rot1), _mm256_broadcast_ss(&*sp.add(33)));
        [d0, d1, d2, d3, d4, d5]
    }
}

/// Transpose four columns back to 32 adjacent pixels.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
fn interleave8([y0, y1, y2, y3]: [__m256; 4]) -> [__m256; 4] {
    let (u0, u1, u2, u3) = (
        _mm256_unpacklo_ps(y0, y1),
        _mm256_unpackhi_ps(y0, y1),
        _mm256_unpacklo_ps(y2, y3),
        _mm256_unpackhi_ps(y2, y3),
    );
    let (r0, r1, r2, r3) = (
        _mm256_shuffle_ps::<0x44>(u0, u2),
        _mm256_shuffle_ps::<0xEE>(u0, u2),
        _mm256_shuffle_ps::<0x44>(u1, u3),
        _mm256_shuffle_ps::<0xEE>(u1, u3),
    );

    [
        _mm256_permute2f128_ps::<0x20>(r0, r1),
        _mm256_permute2f128_ps::<0x20>(r2, r3),
        _mm256_permute2f128_ps::<0x31>(r0, r1),
        _mm256_permute2f128_ps::<0x31>(r2, r3),
    ]
}

/// # Safety
/// As for `input_transform`. The input plan must cover `blk`, and AVX2 and FMA must be available.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dense_input(
    planes: &[&[f32]],
    ci0: usize,
    g: &ConvGeom,
    blk: TileBlock<'_>,
    v: *mut f32,
    plan: &DenseRows<4, true>,
) {
    let mut rows = [[0f32; 4 * SEG + 2]; 6];
    for (cl, plane) in planes.iter().enumerate() {
        plan.load(plane, g.w, &mut rows);
        let ci = ci0 + cl;
        for k in (0..blk.tb).step_by(8) {
            let [left, right] = plan.edges(k);
            // SAFETY: tb is a multiple of 8 <= SEG. Each row contains 4*tb + 2 pixels
            // and this task has exclusive access to the (xi, ci) rows of V.
            unsafe {
                let tr: [[_; 6]; 6] = std::array::from_fn(|r| {
                    let sp = rows[r].as_ptr().add(4 * k);
                    let [d0, d1, d2, d3, d4, d5] = load8(sp);
                    bt8!([_mm256_and_ps(d0, left), d1, d2, d3, d4, _mm256_and_ps(d5, right)])
                });
                for j in 0..6 {
                    let ys = bt8!(tr.each_ref().map(|row| row[j]));
                    for (i, y) in ys.into_iter().enumerate() {
                        _mm256_storeu_ps(v.add(((i * 6 + j) * g.c + ci) * blk.tb + k), y);
                    }
                }
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn input_transform_avx2(planes: &[&[f32]], ci0: usize, g: &ConvGeom, blk: TileBlock<'_>, v: *mut f32) {
    macro_rules! bt4 { ($d:expr) => { bt_1d!($d; splat: |x| _mm_set1_ps(x), add: _mm_add_ps, sub: _mm_sub_ps, fmadd: _mm_fmadd_ps, fmsub: _mm_fmsub_ps, fnmadd: _mm_fnmadd_ps) }; }
    winograd4_input_body!(
        planes: planes, ci0: ci0, g: g, blk: blk, v: v,
        h_simd: |s, tr_r, len, k| {
            // SAFETY: `4 * (*k + 8/4) + 2 <= s.len()` and `*k + 8/4 <= SEG`.
            unsafe {
                while *k + 8 <= len {
                    let sp = s.as_ptr().add(4 * *k);
                    let [d0, d1, d2, d3, d4, d5] = load8(sp);
                    tr_r.iter_mut().zip(&bt8!([d0, d1, d2, d3, d4, d5])).for_each(|(dst_j, &col_v)| _mm256_storeu_ps(dst_j.as_mut_ptr().add(*k), col_v));
                    *k += 8;
                }
                if *k + 4 <= len {
                    let sp = s.as_ptr().add(4 * *k);
                    let (v0, v1, v2, v3) = (_mm_loadu_ps(sp), _mm_loadu_ps(sp.add(4)), _mm_loadu_ps(sp.add(8)), _mm_loadu_ps(sp.add(12)));
                    let (t0, t1, t2, t3) = (_mm_unpacklo_ps(v0, v1), _mm_unpacklo_ps(v2, v3), _mm_unpackhi_ps(v0, v1), _mm_unpackhi_ps(v2, v3));
                    let (d0, d1, d2, d3) = (_mm_movelh_ps(t0, t1), _mm_movehl_ps(t1, t0), _mm_movelh_ps(t2, t3), _mm_movehl_ps(t3, t2));
                    let tail = _mm_setr_ps(*sp.add(16), *sp.add(17), 0.0, 0.0);
                    let (d4, d5) = (_mm_shuffle_ps::<0x89>(d0, _mm_shuffle_ps::<0x03>(d0, tail)), _mm_shuffle_ps::<0x89>(d1, _mm_shuffle_ps::<0x53>(d1, tail)));
                    tr_r.iter_mut().zip(&bt4!([d0, d1, d2, d3, d4, d5])).for_each(|(dst_j, &col_v)| _mm_storeu_ps(dst_j.as_mut_ptr().add(*k), col_v));
                    *k += 4;
                }
            }
        },
        v_simd: |tr, j, dsts, len, k| {
            // SAFETY: `*k + 8/4 <= len <= SEG` and `pos + len <= tb`.
            unsafe {
                while *k + 8 <= len {
                    let d: [_; 6] = std::array::from_fn(|i| _mm256_loadu_ps(tr[i][j].as_ptr().add(*k)));
                    dsts.iter().zip(&bt8!(d)).for_each(|(&dp, &yv)| _mm256_storeu_ps(dp.add(*k), yv));
                    *k += 8;
                }
                if *k + 4 <= len {
                    let d: [_; 6] = std::array::from_fn(|i| _mm_loadu_ps(tr[i][j].as_ptr().add(*k)));
                    dsts.iter().zip(&bt4!(d)).for_each(|(&dp, &yv)| _mm_storeu_ps(dp.add(*k), yv));
                    *k += 4;
                }
            }
        }
    );
}

/// Recompute any 4x4 tile in segment `(ty, tx0..)` marked in `bad` via exact `f64` direct 3x3 sum + epilogue.
///
/// # Safety
/// Every set bit `k` in `bad` identifies a tile `(ty, tx0 + k)` of channel `oc` owned exclusively by this task.
#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn direct_bad_tiles(
    planes: &[&[f32]],
    wt: &[f32],
    oc: usize,
    ty: usize,
    tx0: usize,
    mut bad: u64,
    g: &ConvGeom,
    epi: Option<ChannelEpilogue<'_>>,
    out: *mut f32,
) {
    let [ph, pw] = g.p.padding.map(|p| p as isize);
    let (h, w, oh, ow) = (g.h as isize, g.w as isize, g.oh, g.ow);
    let w_oc = &wt[oc * g.c * 9..(oc + 1) * g.c * 9];
    while bad != 0 {
        let k = bad.trailing_zeros() as usize;
        bad &= bad - 1;
        let ox0 = 4 * (tx0 + k);
        let (cols, rows) = (4.min(ow - ox0), 4.min(oh - 4 * ty));
        for r in 0..rows {
            let oy = 4 * ty + r;
            let mut row_out = [0.0f32; 4];
            for (col, slot) in row_out[..cols].iter_mut().enumerate() {
                let (ox, mut sum) = (ox0 + col, 0.0f64);
                for (ci, plane) in planes.iter().enumerate() {
                    let kern = &w_oc[ci * 9..ci * 9 + 9];
                    for ky in 0..3 {
                        let iy = oy as isize + ky as isize - ph;
                        if !(0..h).contains(&iy) {
                            continue;
                        }
                        let row = &plane[(iy * w) as usize..((iy + 1) * w) as usize];
                        for kx in 0..3 {
                            let ix = ox as isize + kx as isize - pw;
                            if (0..w).contains(&ix) {
                                sum += f64::from(row[ix as usize]) * f64::from(kern[ky * 3 + kx]);
                            }
                        }
                    }
                }
                *slot = sum as f32;
            }
            if let Some(e) = epi {
                e.apply(oc, &mut row_out[..cols]);
            }
            // SAFETY: `(oc, oy, ox0..ox0 + cols)` belongs exclusively to this task.
            unsafe { std::slice::from_raw_parts_mut(out.add((oc * oh + oy) * ow + ox0), cols) }
                .copy_from_slice(&row_out[..cols]);
        }
    }
}

/// Output transform `Y = Aᵀ M A` of `m` (`36 x m_stride x tb`, channels `os`) into `out`, plus epilogue.
///
/// # Safety
/// `out` is the image's `[O, OH, OW]` output and no other task accesses channels `os` in `blk`.
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn output_transform(
    m: &[f32],
    m_stride: usize,
    os: std::ops::Range<usize>,
    g: &ConvGeom,
    epi: Option<ChannelEpilogue<'_>>,
    blk: TileBlock<'_>,
    planes: &[&[f32]],
    wt: &[f32],
    out: *mut f32,
    allow_simd: bool,
) {
    #[cfg(target_arch = "x86_64")]
    if allow_simd && has_avx2_fma() {
        if epi.is_none_or(|e| matches!(e.act, None | Some(UnaryOp::Silu | UnaryOp::Relu)))
            && let Some(plan) = DenseRows::<4, false>::new(g, blk)
        {
            // SAFETY: the plan describes this block and AVX2+FMA are available.
            return unsafe { dense_output(m, m_stride, os, g, epi, blk, planes, wt, out, &plan) };
        }
        // SAFETY: AVX2+FMA detected; contract forwarded.
        return unsafe { output_transform_avx2(m, m_stride, os, g, epi, blk, planes, wt, out) };
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if allow_simd {
        // SAFETY: contract forwarded.
        return unsafe { super::wasm::output_transform_wasm(m, m_stride, os, g, epi, blk, planes, wt, out) };
    }
    let _ = allow_simd;
    winograd4_output_body!(
        m: m, m_stride: m_stride, os: os, g: g, epi: epi, blk: blk, planes: planes, wt: wt, out: out,
        v_simd: |_ps, _sm, _j, _len, _k| {},
        h_simd: |_sm_r, _len, _out_len, _row_dst, _y, _bad, _direct_done, _k, _oc| {}
    );
}

/// # Safety
/// As for `output_transform`, with 36 × m_stride × tb values in `m`. The output plan must
/// cover `blk`, and AVX2 and FMA must be available.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn dense_output(
    m: &[f32],
    m_stride: usize,
    os: std::ops::Range<usize>,
    g: &ConvGeom,
    epi: Option<ChannelEpilogue<'_>>,
    blk: TileBlock<'_>,
    planes: &[&[f32]],
    wt: &[f32],
    out: *mut f32,
    plan: &DenseRows<4, false>,
) {
    let zero = _mm256_setzero_ps();
    let mut rows = [[0.0f32; 4 * SEG]; 4];
    let offsets = plan.vector_offsets(blk.n());
    let oc0 = os.start;
    for oc in os {
        // SAFETY: this task owns the output block in channel oc.
        let dst = unsafe { out.add(oc * g.ohw()) };
        let (act, bv) = dense_epi(epi, oc);
        let mut bad = 0u64;
        for k in (0..blk.n()).step_by(8) {
            // SAFETY: tb is a multiple of 8 <= SEG and m contains all 36 * m_stride rows.
            unsafe {
                let sm: [[_; 4]; 6] = std::array::from_fn(|j| {
                    at8!(std::array::from_fn(|i| {
                        let off = ((i * 6 + j) * m_stride + (oc - oc0)) * blk.tb + k;
                        _mm256_loadu_ps(m.as_ptr().add(off))
                    }))
                });
                let mut nf = zero;
                for (r, row) in rows.iter_mut().enumerate() {
                    let [y0, y1, y2, y3] = at8!(std::array::from_fn(|i| sm[i][r]));
                    // A zero product is zero for finite pixels and NaN for either
                    // infinity or NaN. OR combines the four rows before the lane test.
                    let check = _mm256_fmadd_ps(
                        y3,
                        zero,
                        _mm256_fmadd_ps(y2, zero, _mm256_fmadd_ps(y1, zero, _mm256_mul_ps(y0, zero))),
                    );
                    nf = _mm256_or_ps(nf, check);
                    let interleaved = interleave8([y0, y1, y2, y3]);
                    for (j, x) in interleaved.into_iter().enumerate() {
                        let y = crate::cpu::gemm::apply_bias_act_avx2(x, act, bv);
                        // Each direct offset covers eight consecutive pixels within this run.
                        let ptr = match &offsets {
                            Some(offsets) => dst.add(offsets[k / 2 + j] + r * g.ow),
                            None => row.as_mut_ptr().add(4 * k + 8 * j),
                        };
                        _mm256_storeu_ps(ptr, y);
                    }
                }
                bad |= (_mm256_movemask_ps(_mm256_cmp_ps::<_CMP_UNORD_Q>(nf, nf)) as u64) << k;
            }
        }
        if offsets.is_none() {
            // SAFETY: this task owns the output block in channel oc.
            unsafe { plan.store(dst, g.ow, &rows) };
        }
        while bad != 0 {
            let k = bad.trailing_zeros() as usize;
            if k >= blk.n() {
                break;
            }
            let tile = blk.t0 + k;
            let tw = g.ow / 4;
            // SAFETY: tile is in this dense block.
            unsafe { direct_bad_tiles(planes, wt, oc, tile / tw, tile % tw, 1, g, epi, out) };
            bad &= bad - 1;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn output_transform_avx2(
    m: &[f32],
    m_stride: usize,
    os: std::ops::Range<usize>,
    g: &ConvGeom,
    epi: Option<ChannelEpilogue<'_>>,
    blk: TileBlock<'_>,
    planes: &[&[f32]],
    wt: &[f32],
    out: *mut f32,
) {
    let fast_epi = epi.is_none_or(|e| matches!(e.act, None | Some(UnaryOp::Silu | UnaryOp::Relu)));
    let (zero, zero128) = (_mm256_setzero_ps(), _mm_setzero_ps());
    macro_rules! at4 { ($m:expr) => { at_1d!($m; splat: |x| _mm_set1_ps(x), add: _mm_add_ps, sub: _mm_sub_ps, fmadd: _mm_fmadd_ps) }; }
    winograd4_output_body!(
        m: m, m_stride: m_stride, os: os, g: g, epi: epi, blk: blk, planes: planes, wt: wt, out: out,
        v_simd: |ps, sm, j, len, k| {
            // SAFETY: `*k + 8/4 <= len <= SEG` and `pos + len <= tb`.
            unsafe {
                while *k + 8 <= len {
                    let s = at8!(std::array::from_fn(|i| _mm256_loadu_ps(ps[i].add(*k))));
                    sm.iter_mut().zip(&s).for_each(|(sm_i, &sv)| _mm256_storeu_ps(sm_i[j].as_mut_ptr().add(*k), sv));
                    *k += 8;
                }
                if *k + 4 <= len {
                    let s = at4!(std::array::from_fn(|i| _mm_loadu_ps(ps[i].add(*k))));
                    sm.iter_mut().zip(&s).for_each(|(sm_i, &sv)| _mm_storeu_ps(sm_i[j].as_mut_ptr().add(*k), sv));
                    *k += 4;
                }
            }
        },
        h_simd: |sm_r, len, out_len, row_dst, y, bad, direct_done, k, oc| {
            let (bias_val, act) = (epi.and_then(|e| e.bias).map_or(0.0, |b| b[oc]), epi.and_then(|e| e.act));
            let (add_bias, vb) = (act == Some(UnaryOp::Silu) || bias_val != 0.0, _mm256_set1_ps(bias_val));
            macro_rules! store_vs {
                ($vs:expr) => {{
                    let (mut vs, off) = ($vs, 4 * *k);
                    let span = 8 * vs.len();
                    if fast_epi && off + span <= out_len {
                        for (i, v) in vs.iter_mut().enumerate() {
                            if add_bias {
                                *v = _mm256_add_ps(*v, vb);
                            }
                            *v = match act {
                                Some(UnaryOp::Silu) => crate::cpu::elementwise::silu8(*v),
                                Some(UnaryOp::Relu) => _mm256_max_ps(*v, zero),
                                _ => *v,
                            };
                            _mm256_storeu_ps(row_dst.add(off + 8 * i), *v);
                        }
                        *direct_done = off + span;
                    } else {
                        vs.iter().enumerate().for_each(|(i, &v)| _mm256_storeu_ps(y.as_mut_ptr().add(off + 8 * i), v));
                    }
                }};
            }
            // SAFETY: `*k + 8/4 <= len <= SEG` and `4 * len <= 4 * SEG`.
            unsafe {
                while *k + 8 <= len {
                    let [y0, y1, y2, y3] = at8!(std::array::from_fn(|i| _mm256_loadu_ps(sm_r[i].as_ptr().add(*k))));
                    let nf = _mm256_fmadd_ps(y3, zero, _mm256_fmadd_ps(y2, zero, _mm256_fmadd_ps(y1, zero, _mm256_mul_ps(y0, zero))));
                    *bad |= (_mm256_movemask_ps(_mm256_cmp_ps::<_CMP_UNORD_Q>(nf, nf)) as u64) << *k;
                    store_vs!(interleave8([y0, y1, y2, y3]));
                    *k += 8;
                }
                if *k + 4 <= len {
                    let [y0, y1, y2, y3] = at4!(std::array::from_fn(|i| _mm_loadu_ps(sm_r[i].as_ptr().add(*k))));
                    let nf = _mm_fmadd_ps(y3, zero128, _mm_fmadd_ps(y2, zero128, _mm_fmadd_ps(y1, zero128, _mm_mul_ps(y0, zero128))));
                    *bad |= (_mm_movemask_ps(_mm_cmpunord_ps(nf, nf)) as u64) << *k;
                    let (t0, t1, t2, t3) = (_mm_unpacklo_ps(y0, y1), _mm_unpacklo_ps(y2, y3), _mm_unpackhi_ps(y0, y1), _mm_unpackhi_ps(y2, y3));
                    store_vs!([_mm256_set_m128(_mm_movehl_ps(t1, t0), _mm_movelh_ps(t0, t1)), _mm256_set_m128(_mm_movehl_ps(t3, t2), _mm_movelh_ps(t2, t3))]);
                    *k += 4;
                }
            }
        }
    );
}
