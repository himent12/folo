//! WebAssembly SIMD128 (`v128`) int8 micro-kernel (`i32x4_dot_i16x8`) and C4 packing/pooling/upsampling
//! helpers, bitwise identical to their scalar and AVX2 counterparts.

#![cfg(all(target_arch = "wasm32", target_feature = "simd128"))]

use std::arch::wasm32::*;

use super::C4;
use super::Grid;
use super::conv::{GroupGrid, OutPtr, QConv};
use super::kernel::{Epi, MR, NR, Out, Tile, TileF32, split_w_i8};
use super::rows::Rows;
use super::silu::{C0, C1, C2, C3, C4, C5, MAGIC_EXP, NEG_LOG2_E, RECIP_MAGIC};

/// Columns (output pixels) per fused Wasm SIMD128 tile: `3 × v128` (`12` `i32` lanes = 12 C4 pixels).
pub(super) const WASM_NR: usize = 12;

#[inline(always)]
fn quant_lane_wasm(v: v128, inv: v128, lo: v128, hi: v128, zero: v128) -> v128 {
    i32x4_add(i32x4_trunc_sat_f32x4(f32x4_nearest(f32x4_pmin(hi, f32x4_pmax(lo, f32x4_mul(v, inv))))), zero)
}

#[inline(always)]
fn unpack_c4_wasm(w: v128, mask: v128) -> [v128; 4] {
    [v128_and(w, mask), v128_and(u32x4_shr(w, 8), mask), v128_and(u32x4_shr(w, 16), mask), u32x4_shr(w, 24)]
}

#[inline(always)]
fn pack_c4_wasm(q: [v128; 4]) -> v128 {
    let bytes = u8x16_narrow_i16x8(i16x8_narrow_i32x4(q[0], q[1]), i16x8_narrow_i32x4(q[2], q[3]));
    u8x16_shuffle::<0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15>(bytes, bytes)
}

/// Exact Wasm SIMD128 int8 micro-kernel: splits each 4-byte word into even (`[b0, b2]`) and odd (`[b1, b3]`)
/// 16-bit lanes and accumulates via `i32x4_dot_i16x8` in two 12-column (`3 × v128`) halves.
///
/// # Safety
/// `a` points to `ks * MR` words; each `rows[p]` (`p < ks`) to at least `col + NR` words.
pub(super) unsafe fn kernel_wasm_simd128(
    ks: usize,
    a: *const i32,
    rows: *const *const u32,
    col: usize,
    acc: &mut Tile,
) {
    let (z, m_ff) = (i32x4_splat(0), u16x8_splat(0x00FF));
    // SAFETY: caller guarantees `ks * MR` words at `a` and `col + NR` words at every `rows[p]`.
    unsafe {
        for half in [0usize, 12] {
            let mut c = [[z; 3]; 4];
            for p in 0..ks {
                let ap = a.add(p * MR);
                let w = [0, 1, 2, 3].map(|r| {
                    let (e, o) = split_w_i8(*ap.add(r));
                    (i32x4_splat(e), i32x4_splat(o))
                });
                let bp = (*rows.add(p)).add(col + half) as *const v128;
                let b = [v128_load(bp), v128_load(bp.add(1)), v128_load(bp.add(2))];
                for (j, bv) in b.into_iter().enumerate() {
                    let (b_ev, b_od) = (v128_and(bv, m_ff), u16x8_shr(bv, 8));
                    for (cr, &(we, wo)) in c.iter_mut().zip(&w) {
                        cr[j] = i32x4_add(cr[j], i32x4_dot_i16x8(b_ev, we));
                        cr[j] = i32x4_add(cr[j], i32x4_dot_i16x8(b_od, wo));
                    }
                }
            }
            for (r, vs) in c.into_iter().enumerate() {
                let dst = acc[r].as_mut_ptr().add(half) as *mut v128;
                for (j, v) in vs.into_iter().enumerate() {
                    v128_store(dst.add(j), v);
                }
            }
        }
    }
}

/// Quantise one 4-channel slice `p[0..4][0..len]` into C4 words `out[0..len]` using Wasm SIMD128.
pub(super) fn quantize_group_wasm(p: [&[f32]; 4], gs: [Grid; 4], out: &mut [u32]) {
    let len = out.len();
    debug_assert!(p.iter().all(|s| s.len() >= len));
    let (lo, hi) = (f32x4_splat(-512.0), f32x4_splat(512.0));
    let (invs, zs) = (gs.map(|g| f32x4_splat(g.inv())), gs.map(|g| i32x4_splat(g.zero as i32)));
    let mut i = 0;
    // SAFETY: `i + 4 <= len` and all five slices have at least `len` elements.
    unsafe {
        while i + 4 <= len {
            let qs = [0, 1, 2, 3].map(|r| {
                quant_lane_wasm(v128_load(p[r].as_ptr().add(i) as *const v128), invs[r], lo, hi, zs[r])
            });
            v128_store(out.as_mut_ptr().add(i) as *mut v128, pack_c4_wasm(qs));
            i += 4;
        }
    }
    super::quantize_group_tail(p, gs, out, i);
}

/// Dequantise one C4 group from `src[0..len]` into four `f32` planes `p[0..4][0..len]`, bit-exact with scalar.
pub(super) fn dequantize_group_wasm(src: &[u32], gs: [Grid; 4], p: &mut [&mut [f32]; 4]) {
    let len = src.len();
    debug_assert!(p.iter().all(|s| s.len() >= len));
    let (mask, vz, vs) =
        (i32x4_splat(0xFF), gs.map(|g| i32x4_splat(g.zero as i32)), gs.map(|g| f32x4_splat(g.scale)));
    let dsts = [p[0].as_mut_ptr(), p[1].as_mut_ptr(), p[2].as_mut_ptr(), p[3].as_mut_ptr()];
    let mut i = 0;
    // SAFETY: `i + 4 <= len` and all five slices have at least `len` elements.
    unsafe {
        while i + 4 <= len {
            let qs = unpack_c4_wasm(v128_load(src.as_ptr().add(i) as *const v128), mask);
            for r in 0..4 {
                v128_store(
                    dsts[r].add(i) as *mut v128,
                    f32x4_mul(vs[r], f32x4_convert_i32x4(i32x4_sub(qs[r], vz[r]))),
                );
            }
            i += 4;
        }
    }
    super::dequantize_group_tail(src, gs, p, i);
}

/// Split `src[0..w]` into `even[j] = src[2*j]` and `odd[j] = src[2*j + 1]` (padded with `pad`).
pub(super) fn deinterleave_even_odd_wasm(src: &[u32], even: &mut [u32], odd: &mut [u32], pad: u32) {
    let (w, pairs) = (src.len(), even.len());
    debug_assert_eq!(odd.len(), pairs);
    let (full, mut j) = ((w / 8).min(pairs / 4), 0usize);
    // SAFETY: `2 * (j + 4) <= w` and `j + 4 <= pairs`.
    unsafe {
        for _ in 0..full {
            let sp = src.as_ptr().add(2 * j) as *const v128;
            let (lo, hi) = (v128_load(sp), v128_load(sp.add(1)));
            v128_store(even.as_mut_ptr().add(j) as *mut v128, u32x4_shuffle::<0, 2, 4, 6>(lo, hi));
            v128_store(odd.as_mut_ptr().add(j) as *mut v128, u32x4_shuffle::<1, 3, 5, 7>(lo, hi));
            j += 4;
        }
    }
    super::deinterleave_tail(src, even, odd, pad, j);
}

/// Separable byte-wise max pool on one C4 plane (`4` C4 words = `16` bytes per `u8x16_max`).
pub(super) fn max_pool_plane_wasm(src: &[u32], h: usize, w: usize, r: usize, tmp: &mut [u32], o: &mut [u32]) {
    let (span, left_end, inner_end) = (r.saturating_mul(2).saturating_add(1), r.min(w), w.saturating_sub(r));
    for y in 0..h {
        let (row, dst) = (&src[y * w..(y + 1) * w], &mut tmp[y * w..(y + 1) * w]);
        for (xo, d) in dst.iter_mut().enumerate().take(left_end) {
            *d = super::max_row_window(row, xo, r);
        }
        let mut xo = left_end;
        // SAFETY: `xo >= r` and `xo + 4 <= w - r` implies `xo - r + d + 4 <= w` for all `d in 0..span`.
        unsafe {
            while xo + 4 <= inner_end {
                let base = row.as_ptr().add(xo - r);
                let mut m = v128_load(base as *const v128);
                for d in 1..span {
                    m = u8x16_max(m, v128_load(base.add(d) as *const v128));
                }
                v128_store(dst.as_mut_ptr().add(xo) as *mut v128, m);
                xo += 4;
            }
        }
        for (xx, d) in dst.iter_mut().enumerate().skip(xo) {
            *d = super::max_row_window(row, xx, r);
        }
    }
    for y in 0..h {
        let (lo, hi) = (y.saturating_sub(r), y.saturating_add(r).min(h - 1));
        let dst = &mut o[y * w..(y + 1) * w];
        let mut xo = 0;
        // SAFETY: `yy * w + xo + 4 <= h * w`.
        unsafe {
            while xo + 4 <= w {
                let mut m = v128_load(tmp.as_ptr().add(lo * w + xo) as *const v128);
                for yy in (lo + 1)..=hi {
                    m = u8x16_max(m, v128_load(tmp.as_ptr().add(yy * w + xo) as *const v128));
                }
                v128_store(dst.as_mut_ptr().add(xo) as *mut v128, m);
                xo += 4;
            }
        }
        for (xx, d) in dst.iter_mut().enumerate().skip(xo) {
            *d = super::max_col_window(tmp, w, xx, lo, hi);
        }
    }
}

/// 2x2 nearest-neighbour upsample of one C4 plane (`4 -> 8` words per step).
pub(super) fn upsample2_plane_wasm(src: &[u32], h: usize, w: usize, o: &mut [u32]) {
    let ow = 2 * w;
    for y in 0..h {
        let srow = &src[y * w..(y + 1) * w];
        let (d0, d1) = o[2 * y * ow..(2 * y + 2) * ow].split_at_mut(ow);
        let mut x = 0;
        // SAFETY: `x + 4 <= w` and `2 * x + 8 <= ow`.
        unsafe {
            while x + 4 <= w {
                let v = v128_load(srow.as_ptr().add(x) as *const v128);
                let (out0, out1) = (u32x4_shuffle::<0, 0, 1, 1>(v, v), u32x4_shuffle::<2, 2, 3, 3>(v, v));
                v128_store(d0.as_mut_ptr().add(2 * x) as *mut v128, out0);
                v128_store(d0.as_mut_ptr().add(2 * x + 4) as *mut v128, out1);
                v128_store(d1.as_mut_ptr().add(2 * x) as *mut v128, out0);
                v128_store(d1.as_mut_ptr().add(2 * x + 4) as *mut v128, out1);
                x += 4;
            }
        }
        super::upsample2_row_tail(srow, d0, d1, x);
    }
}

/// Pack planar RGB `f32` pixels in `[0, 1]` into `[R, G, B, 0]` `u32` words, bit-exact with scalar.
pub(super) fn pack_rgb0_slice_wasm(r: &[f32], g: &[f32], b: &[f32], out: &mut [u32]) {
    let len = out.len();
    debug_assert!(r.len() >= len && g.len() >= len && b.len() >= len);
    let (scale, zero, z_i) = (f32x4_splat(255.0), f32x4_splat(0.0), i32x4_splat(0));
    let mut i = 0;
    // SAFETY: `i + 4 <= len` and all four slices have at least `len` elements.
    unsafe {
        while i + 4 <= len {
            let vr = quant_lane_wasm(v128_load(r.as_ptr().add(i) as *const v128), scale, zero, scale, z_i);
            let vg = quant_lane_wasm(v128_load(g.as_ptr().add(i) as *const v128), scale, zero, scale, z_i);
            let vb = quant_lane_wasm(v128_load(b.as_ptr().add(i) as *const v128), scale, zero, scale, z_i);
            v128_store(out.as_mut_ptr().add(i) as *mut v128, pack_c4_wasm([vr, vg, vb, z_i]));
            i += 4;
        }
    }
    for j in i..len {
        let to_u8 = |x: f32| {
            super::silu::minps(super::silu::maxps(x * 255.0, 0.0), 255.0).round_ties_even() as i32 as u8
        };
        out[j] = u32::from_le_bytes([to_u8(r[j]), to_u8(g[j]), to_u8(b[j]), 0]);
    }
}

#[inline(always)]
fn quantize4_wasm(v: v128, vs: v128, sign_bit: v128, half: v128, one: v128, max127: v128) -> v128 {
    let x = f32x4_div(v, vs);
    let abs_x = f32x4_abs(x);
    let fl = f32x4_floor(abs_x);
    let r = f32x4_add(fl, v128_and(f32x4_ge(f32x4_sub(abs_x, fl), half), one));
    let signed = v128_or(f32x4_pmin(max127, r), v128_and(x, sign_bit));
    i32x4_trunc_sat_f32x4(v128_andnot(signed, f32x4_ne(x, x)))
}

/// Wasm SIMD128 symmetric s8 weight row quantisation, bitwise identical to [`super::quant::quantize_row_scalar`].
pub(super) fn quantize_row_wasm(row: &[f32], dst: &mut [i8]) -> f32 {
    assert_eq!(row.len(), dst.len());
    let (mut m0, mut m1) = (f32x4_splat(0.0), f32x4_splat(0.0));
    let (r8, r_rem) = row.as_chunks::<8>();
    for c in r8 {
        // SAFETY: `c` is `[f32; 8]`.
        unsafe {
            let p = c.as_ptr();
            m0 = f32x4_pmax(m0, f32x4_abs(v128_load(p as *const v128)));
            m1 = f32x4_pmax(m1, f32x4_abs(v128_load(p.add(4) as *const v128)));
        }
    }
    let (r4, r_tail) = r_rem.as_chunks::<4>();
    for c in r4 {
        // SAFETY: `c` is `[f32; 4]`.
        unsafe { m0 = f32x4_pmax(m0, f32x4_abs(v128_load(c.as_ptr() as *const v128))) };
    }
    let mut lanes = [0f32; 4];
    // SAFETY: `lanes` holds 4 floats.
    unsafe { v128_store(lanes.as_mut_ptr() as *mut v128, f32x4_pmax(m0, m1)) };
    let m = r_tail.iter().fold(lanes.into_iter().fold(0f32, f32::max), |a, &v| a.max(v.abs()));
    let s = if m > 0.0 { m / 127.0 } else { 1.0 };
    let (vs, sign_bit, half, one, max127) =
        (f32x4_splat(s), f32x4_splat(-0.0), f32x4_splat(0.5), f32x4_splat(1.0), f32x4_splat(127.0));
    let ((w16, w_rem), (d16, d_rem)) = (row.as_chunks::<16>(), dst.as_chunks_mut::<16>());
    for (wc, dc) in w16.iter().zip(d16.iter_mut()) {
        // SAFETY: `wc` is `[f32; 16]` and `dc` is `[i8; 16]`.
        unsafe {
            let p = wc.as_ptr();
            let [q0, q1, q2, q3] = [0, 4, 8, 12]
                .map(|o| quantize4_wasm(v128_load(p.add(o) as *const v128), vs, sign_bit, half, one, max127));
            v128_store(
                dc.as_mut_ptr() as *mut v128,
                i8x16_narrow_i16x8(i16x8_narrow_i32x4(q0, q1), i16x8_narrow_i32x4(q2, q3)),
            );
        }
    }
    for (d, &v) in d_rem.iter_mut().zip(w_rem) {
        *d = (v / s).round().clamp(-127.0, 127.0) as i8;
    }
    s
}

/// Division-free 4-lane Wasm SIMD128 [`super::silu::silu_q8`], bit-exact with scalar `silu_q8` on `wasm32`.
/// Note `f32x4_pmax(b, a)` matches `maxps(a, b)` on every IEEE-754 value including `NaN` and `±0.0`.
#[inline(always)]
pub(super) fn silu_q8_wasm4(x: v128) -> v128 {
    macro_rules! fm {
        ($a:expr, $b:expr, $c:expr) => {
            f32x4_add(f32x4_mul($a, $b), $c)
        };
    }
    let (x, magic, one) = (f32x4_pmax(x, f32x4_splat(-85.0)), f32x4_splat(MAGIC_EXP), f32x4_splat(1.0));
    let u = f32x4_pmax(f32x4_splat(-124.0), f32x4_mul(x, f32x4_splat(NEG_LOG2_E)));
    let z = f32x4_add(u, magic);
    let f = f32x4_sub(u, f32x4_sub(z, magic));
    let f2 = f32x4_mul(f, f);
    let (p01, p23, p45) = (
        fm!(f32x4_splat(C1), f, f32x4_splat(C0)),
        fm!(f32x4_splat(C3), f, f32x4_splat(C2)),
        fm!(f32x4_splat(C5), f, f32x4_splat(C4)),
    );
    let d = f32x4_add(one, f32x4_mul(fm!(fm!(p45, f2, p23), f2, p01), i32x4_shl(z, 23)));
    let r0 = i32x4_sub(i32x4_splat(RECIP_MAGIC as i32), d);
    let e0 = fm!(f32x4_neg(d), r0, one);
    let (u2, e2) = (fm!(r0, e0, r0), f32x4_mul(e0, e0));
    f32x4_mul(x, fm!(u2, fm!(e2, e2, e2), u2))
}

/// Wasm SIMD128 [`super::kernel::accumulate_part_f32`], 4 columns per `f32x4`, bit-exact with scalar on `wasm32`.
pub(super) fn accumulate_part_f32_wasm(acc: &Tile, corr: &[i32; MR], scale: &[f32; MR], dst: &mut TileF32) {
    // SAFETY: fixed-size `[MR][NR]` arrays with `NR = 24 = 6 * 4`.
    unsafe {
        for r in 0..MR {
            let (vc, vs) = (i32x4_splat(corr[r]), f32x4_splat(scale[r]));
            let (ap, dp) = (acc[r].as_ptr(), dst[r].as_mut_ptr());
            for k in 0..NR / 4 {
                let a = v128_load(ap.add(4 * k) as *const v128);
                let cur = v128_load(dp.add(4 * k) as *const v128);
                let next = f32x4_add(f32x4_mul(f32x4_convert_i32x4(i32x4_sub(a, vc)), vs), cur);
                v128_store(dp.add(4 * k) as *mut v128, next);
            }
        }
    }
}

/// Unified Wasm SIMD128 epilogue over raw pointers (`NR = 24 = 6 × 4` lanes), bit-exact with scalar.
///
/// # Safety
/// `q_ptr` is writable for `NR` words when `epi.out` is `Out::U8`; `res_ptr` is readable for `NR` words when
/// `epi.res.is_some()`.
pub(super) unsafe fn apply_epi_wasm<const FROM_F32: bool>(
    epi: &Epi<'_>,
    acc: Option<&Tile>,
    tile: Option<&TileF32>,
    res_ptr: *const u32,
    q_ptr: *mut u32,
    f: &mut [[f32; NR]; MR],
) {
    let (vc, vs, vb) = (
        epi.corr.map(|v| i32x4_splat(v)),
        epi.scale.map(|v| f32x4_splat(v)),
        epi.bias.map(|v| f32x4_splat(v)),
    );
    let (lo, hi, mask) = (f32x4_splat(-512.0), f32x4_splat(512.0), i32x4_splat(0xFF));
    // SAFETY: fixed-size `[MR][NR]` arrays (`NR = 24 = 6 * 4`) and caller pointer contract.
    unsafe {
        for k in 0..NR / 4 {
            let col = 4 * k;
            let mut y = [0, 1, 2, 3].map(|r| {
                if FROM_F32 {
                    f32x4_add(v128_load(tile.unwrap()[r].as_ptr().add(col) as *const v128), vb[r])
                } else {
                    let a = v128_load(acc.unwrap()[r].as_ptr().add(col) as *const v128);
                    f32x4_add(f32x4_mul(f32x4_convert_i32x4(i32x4_sub(a, vc[r])), vs[r]), vb[r])
                }
            });
            if epi.silu {
                y = y.map(silu_q8_wasm4);
            }
            if let Some((rs, rz)) = epi.res {
                let rb = unpack_c4_wasm(v128_load(res_ptr.add(col) as *const v128), mask);
                for r in 0..4 {
                    let rv = f32x4_convert_i32x4(i32x4_sub(rb[r], i32x4_splat(rz[r])));
                    y[r] = f32x4_add(f32x4_mul(f32x4_splat(rs[r]), rv), y[r]);
                }
            }
            match epi.out {
                Out::F32 => {
                    for r in 0..4 {
                        v128_store(f[r].as_mut_ptr().add(col) as *mut v128, y[r]);
                    }
                }
                Out::U8 { inv, zero } => {
                    let q = [0, 1, 2, 3]
                        .map(|r| quant_lane_wasm(y[r], f32x4_splat(inv[r]), lo, hi, i32x4_splat(zero[r])));
                    v128_store(q_ptr.add(col) as *mut v128, pack_c4_wasm(q));
                }
            }
        }
    }
}

/// Parameters for the fused `NR = 12` Wasm SIMD128 conv driver (uses pre-split `PartWeights::a_split`).
pub(super) struct WasmConvArgs<'a> {
    pub xs: &'a [C4<'a>],
    pub rows_storage: &'a [Rows],
    pub skip_rows: bool,
    pub n: usize,
    pub h: usize,
    pub w: usize,
    pub oh: usize,
    pub ow: usize,
    pub cv: &'a QConv,
    pub is_u8: bool,
    pub group_out: &'a [GroupGrid],
    pub group_res: &'a [GroupGrid],
    pub res_view: Option<C4<'a>>,
    pub qptr: OutPtr<u32>,
    pub fptr: OutPtr<f32>,
}

#[inline(always)]
unsafe fn wasm_dp_step<const VECS: usize>(
    bp: *const u32,
    ap_split: *const i32,
    m_ff: v128,
    c: &mut [[v128; 3]; 4],
) {
    // SAFETY: caller guarantees `ap_split` has `MR * 2 = 8` words and `bp` has `VECS * 4` readable words.
    unsafe {
        let w =
            [0, 1, 2, 3].map(|r| (i32x4_splat(*ap_split.add(2 * r)), i32x4_splat(*ap_split.add(2 * r + 1))));
        let bp = bp as *const v128;
        macro_rules! col_step {
            ($j:literal) => {{
                let bv = v128_load(bp.add($j));
                let (b_ev, b_od) = (v128_and(bv, m_ff), u16x8_shr(bv, 8));
                for (cr, &(we, wo)) in c.iter_mut().zip(&w) {
                    cr[$j] = i32x4_add(cr[$j], i32x4_dot_i16x8(b_ev, we));
                    cr[$j] = i32x4_add(cr[$j], i32x4_dot_i16x8(b_od, wo));
                }
            }};
        }
        col_step!(0);
        if VECS >= 2 {
            col_step!(1);
        }
        if VECS >= 3 {
            col_step!(2);
        }
    }
}

#[inline]
unsafe fn k_loop_rows_wasm<const VECS: usize>(
    ks: usize,
    a_split: *const i32,
    rows: *const *const u32,
    col: usize,
) -> [[v128; 3]; 4] {
    let (z, m_ff) = (i32x4_splat(0), u16x8_splat(0x00FF));
    let mut c = [[z; 3]; 4];
    // SAFETY: caller guarantees `ks * MR * 2` split weights and `col + VECS * 4` readable words per row.
    unsafe {
        for p in 0..ks {
            wasm_dp_step::<VECS>((*rows.add(p)).add(col), a_split.add(p * MR * 2), m_ff, &mut c);
        }
    }
    c
}

#[inline]
unsafe fn k_loop_1x1_parts_wasm<const VECS: usize>(
    parts: &[(*const u32, usize)],
    hw: usize,
    a_split: *const i32,
    col: usize,
) -> [[v128; 3]; 4] {
    let (z, m_ff) = (i32x4_splat(0), u16x8_splat(0x00FF));
    let mut c = [[z; 3]; 4];
    // SAFETY: caller guarantees each non-empty part has `g_cnt` planes of stride `hw` with `col + VECS * 4`
    // readable words (within `hw + SLACK`), and `a_split` holds `sum(g_cnt) * MR * 2` words.
    unsafe {
        let mut ap = a_split;
        for &(base, g_cnt) in parts {
            if g_cnt == 0 {
                continue;
            }
            let mut bp = base.add(col);
            for _ in 0..g_cnt {
                wasm_dp_step::<VECS>(bp, ap, m_ff, &mut c);
                bp = bp.wrapping_add(hw);
                ap = ap.wrapping_add(MR * 2);
            }
        }
    }
    c
}

#[inline(always)]
fn walk_noncontig_wasm(
    cols: usize,
    (mut oy, mut ox): (usize, usize),
    (oh, ow, wq): (usize, usize, usize),
    mut visit: impl FnMut(usize, usize, usize),
) {
    let mut j = 0;
    while j < cols && oy < oh {
        if ox < ow {
            let take = (ow - ox).min(cols - j);
            visit(j, oy * ow + ox, take);
            (j, ox) = (j + take, ox + take);
        }
        let pad_rem = wq - ox;
        if pad_rem >= cols - j {
            break;
        }
        (j, oy, ox) = (j + pad_rem, oy + 1, 0);
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
unsafe fn emit_regs_wasm<
    const SILU: bool,
    const HAS_RES: bool,
    const OUT_U8: bool,
    const VECS: usize,
    const FROM_F32: bool,
>(
    c_i32: [[v128; 3]; 4],
    c_f32: [[v128; 3]; 4],
    (corr, scale, bias): ([i32; MR], [f32; MR], [f32; MR]),
    (inv, zero): ([f32; MR], [i32; MR]),
    (rs, rz): ([f32; MR], [i32; MR]),
    (res_ptr, q_dst, f_dst, f_stride): (*const u32, *mut u32, *mut f32, usize),
) {
    let (vc, vs, vb) =
        (corr.map(|v| i32x4_splat(v)), scale.map(|v| f32x4_splat(v)), bias.map(|v| f32x4_splat(v)));
    let (lo, hi, mask) = (f32x4_splat(-512.0), f32x4_splat(512.0), i32x4_splat(0xFF));
    let (v_inv, v_zero) = (inv.map(|v| f32x4_splat(v)), zero.map(|v| i32x4_splat(v)));
    let (v_rs, v_rz) = (rs.map(|v| f32x4_splat(v)), rz.map(|v| i32x4_splat(v)));
    // SAFETY: caller guarantees `VECS <= 3` and pointer validity for `VECS * 4` lanes.
    unsafe {
        for k in 0..VECS {
            let col = 4 * k;
            let mut y = [0, 1, 2, 3].map(|r| {
                if FROM_F32 {
                    f32x4_add(c_f32[r][k], vb[r])
                } else {
                    f32x4_add(f32x4_mul(f32x4_convert_i32x4(i32x4_sub(c_i32[r][k], vc[r])), vs[r]), vb[r])
                }
            });
            if SILU {
                y = y.map(silu_q8_wasm4);
            }
            if HAS_RES {
                let rb = unpack_c4_wasm(v128_load(res_ptr.add(col) as *const v128), mask);
                for r in 0..4 {
                    y[r] =
                        f32x4_add(f32x4_mul(v_rs[r], f32x4_convert_i32x4(i32x4_sub(rb[r], v_rz[r]))), y[r]);
                }
            }
            if OUT_U8 {
                let q = [0, 1, 2, 3].map(|r| quant_lane_wasm(y[r], v_inv[r], lo, hi, v_zero[r]));
                v128_store(q_dst.add(col) as *mut v128, pack_c4_wasm(q));
            } else {
                for r in 0..4 {
                    v128_store(f_dst.add(r * f_stride + col) as *mut v128, y[r]);
                }
            }
        }
    }
}

/// Fused `NR = 12` Wasm SIMD128 convolution driver with pre-split weights (`a_split`) and register-resident
/// epilogues (zero `Tile` spill, direct `1×1` addressing, and `VECS ∈ {1, 2, 3}` tail specialization).
///
/// # Safety
/// All buffer slices and output extents in `a` must be validated by the caller.
pub(super) unsafe fn run_conv_wasm(a: &WasmConvArgs<'_>) {
    unsafe fn run_spec<const SILU: bool, const HAS_RES: bool, const OUT_U8: bool>(a: &WasmConvArgs<'_>) {
        let (cv, oh, ow, ohw, og) = (a.cv, a.oh, a.ow, a.oh * a.ow, a.cv.o / 4);
        let single_part = cv.parts.len() == 1;
        let (hw, z_i, z_f) = (a.h * a.w, i32x4_splat(0), f32x4_splat(0.0));
        let (mut qw, mut fv) = ([0u32; WASM_NR], [[0.0f32; WASM_NR]; MR]);
        // SAFETY: caller validated all buffer bounds.
        unsafe {
            for img in 0..a.n {
                let (r_rows, r_n, r_wq): (&[*const u32], usize, usize) = if a.skip_rows {
                    (&[], hw, a.w)
                } else {
                    let r = &a.rows_storage[img];
                    (&r.rows, r.n, r.wq)
                };
                let flat = r_wq == ow;
                let chunks = r_n.div_ceil(WASM_NR);
                let mut part_ptrs = smallvec::SmallVec::<[(*const u32, usize); 8]>::new();
                if a.skip_rows && single_part {
                    for x in a.xs {
                        part_ptrs.push((x.data[x.offset + img * x.img_stride..].as_ptr(), x.c / 4));
                    }
                }
                let res_img = a
                    .res_view
                    .as_ref()
                    .map_or(std::ptr::null(), |rv| rv.data[rv.offset + img * rv.img_stride..].as_ptr());
                let q_img = if OUT_U8 { a.qptr.at(img * og * ohw) } else { std::ptr::null_mut() };
                let f_img = if !OUT_U8 { a.fptr.at(img * cv.o * ohw) } else { std::ptr::null_mut() };
                for g in 0..og {
                    let bias: [f32; MR] = cv.bias[4 * g..4 * g + 4].try_into().unwrap();
                    let (inv, zero) = if OUT_U8 { a.group_out[g] } else { ([0.0; MR], [0; MR]) };
                    let (rs, rz) = if HAS_RES { a.group_res[g] } else { ([0.0; MR], [0; MR]) };
                    let res_plane = if HAS_RES { res_img.add(g * ohw) } else { std::ptr::null() };
                    let q_plane = if OUT_U8 { q_img.add(g * ohw) } else { std::ptr::null_mut() };
                    let f_base = if !OUT_U8 { f_img.add(4 * g * ohw) } else { std::ptr::null_mut() };
                    for chunk in 0..chunks {
                        let col = chunk * WASM_NR;
                        let cols = WASM_NR.min(r_n - col);
                        let (oy0, ox0) = if flat { (0, 0) } else { (col / r_wq, col % r_wq) };
                        macro_rules! run_tile {
                            ($v:literal) => {{
                                let full_cols = $v * 4;
                                let direct = if flat {
                                    cols == full_cols
                                } else {
                                    cols == full_cols && oy0 < oh && ox0 + full_cols <= ow
                                };
                                let direct_off = if flat { col } else { oy0 * ow + ox0 };
                                let (c_i32, c_f32, corr, scale) = if single_part {
                                    let p0 = &cv.parts[0];
                                    let ap = p0.a_split.as_ptr().add(g * p0.ks * MR * 2);
                                    let c = if a.skip_rows {
                                        k_loop_1x1_parts_wasm::<$v>(&part_ptrs, hw, ap, col)
                                    } else {
                                        k_loop_rows_wasm::<$v>(p0.ks, ap, r_rows.as_ptr(), col)
                                    };
                                    (
                                        c,
                                        [[z_f; 3]; 4],
                                        p0.corr[4 * g..4 * g + 4].try_into().unwrap(),
                                        p0.scale[4 * g..4 * g + 4].try_into().unwrap(),
                                    )
                                } else {
                                    let mut tf = [[z_f; 3]; 4];
                                    for (pi, part) in cv.parts.iter().enumerate() {
                                        let ap = part.a_split.as_ptr().add(g * part.ks * MR * 2);
                                        let acc = if a.skip_rows {
                                            let bp = a.xs[pi].data
                                                [a.xs[pi].offset + img * a.xs[pi].img_stride..]
                                                .as_ptr();
                                            k_loop_1x1_parts_wasm::<$v>(&[(bp, part.ks)], hw, ap, col)
                                        } else {
                                            k_loop_rows_wasm::<$v>(
                                                part.ks,
                                                ap,
                                                r_rows.as_ptr().add(part.row_offset),
                                                col,
                                            )
                                        };
                                        for r in 0..MR {
                                            let vc = i32x4_splat(part.corr[4 * g + r]);
                                            let vs = f32x4_splat(part.scale[4 * g + r]);
                                            for k in 0..$v {
                                                let prod = f32x4_mul(
                                                    f32x4_convert_i32x4(i32x4_sub(acc[r][k], vc)),
                                                    vs,
                                                );
                                                tf[r][k] =
                                                    if pi == 0 { prod } else { f32x4_add(prod, tf[r][k]) };
                                            }
                                        }
                                    }
                                    ([[z_i; 3]; 4], tf, [0; MR], [1.0; MR])
                                };
                                let mut resw: [u32; WASM_NR];
                                let res_ptr = if HAS_RES {
                                    if direct {
                                        res_plane.add(direct_off)
                                    } else {
                                        resw = [0; WASM_NR];
                                        if flat {
                                            std::ptr::copy_nonoverlapping(
                                                res_plane.add(col),
                                                resw.as_mut_ptr(),
                                                cols,
                                            );
                                        } else {
                                            walk_noncontig_wasm(
                                                cols,
                                                (oy0, ox0),
                                                (oh, ow, r_wq),
                                                |j, px, take| {
                                                    std::ptr::copy_nonoverlapping(
                                                        res_plane.add(px),
                                                        resw.as_mut_ptr().add(j),
                                                        take,
                                                    );
                                                },
                                            );
                                        }
                                        resw.as_ptr()
                                    }
                                } else {
                                    std::ptr::null()
                                };
                                let q_dst = if OUT_U8 {
                                    if direct { q_plane.add(direct_off) } else { qw.as_mut_ptr() }
                                } else {
                                    std::ptr::null_mut()
                                };
                                let (f_dst, f_stride) = if !OUT_U8 {
                                    if direct {
                                        (f_base.add(direct_off), ohw)
                                    } else {
                                        (fv.as_mut_ptr() as *mut f32, WASM_NR)
                                    }
                                } else {
                                    (std::ptr::null_mut(), 0)
                                };
                                if single_part {
                                    emit_regs_wasm::<SILU, HAS_RES, OUT_U8, $v, false>(
                                        c_i32,
                                        c_f32,
                                        (corr, scale, bias),
                                        (inv, zero),
                                        (rs, rz),
                                        (res_ptr, q_dst, f_dst, f_stride),
                                    );
                                } else {
                                    emit_regs_wasm::<SILU, HAS_RES, OUT_U8, $v, true>(
                                        c_i32,
                                        c_f32,
                                        (corr, scale, bias),
                                        (inv, zero),
                                        (rs, rz),
                                        (res_ptr, q_dst, f_dst, f_stride),
                                    );
                                }
                                if !direct {
                                    if OUT_U8 {
                                        if flat {
                                            std::ptr::copy_nonoverlapping(
                                                qw.as_ptr(),
                                                q_plane.add(col),
                                                cols,
                                            );
                                        } else {
                                            walk_noncontig_wasm(
                                                cols,
                                                (oy0, ox0),
                                                (oh, ow, r_wq),
                                                |j, px, take| {
                                                    std::ptr::copy_nonoverlapping(
                                                        qw.as_ptr().add(j),
                                                        q_plane.add(px),
                                                        take,
                                                    );
                                                },
                                            );
                                        }
                                    } else {
                                        for (rr, row) in fv.iter().enumerate() {
                                            let dst_plane = f_base.add(rr * ohw);
                                            if flat {
                                                std::ptr::copy_nonoverlapping(
                                                    row.as_ptr(),
                                                    dst_plane.add(col),
                                                    cols,
                                                );
                                            } else {
                                                walk_noncontig_wasm(
                                                    cols,
                                                    (oy0, ox0),
                                                    (oh, ow, r_wq),
                                                    |j, px, take| {
                                                        std::ptr::copy_nonoverlapping(
                                                            row.as_ptr().add(j),
                                                            dst_plane.add(px),
                                                            take,
                                                        );
                                                    },
                                                );
                                            }
                                        }
                                    }
                                }
                            }};
                        }
                        if cols <= 4 {
                            run_tile!(1);
                        } else if cols <= 8 {
                            run_tile!(2);
                        } else {
                            run_tile!(3);
                        }
                    }
                }
            }
        }
    }
    // SAFETY: forwarded from caller.
    unsafe {
        match (a.cv.silu, a.res_view.is_some(), a.is_u8) {
            (true, false, true) => run_spec::<true, false, true>(a),
            (false, false, true) => run_spec::<false, false, true>(a),
            (true, true, true) => run_spec::<true, true, true>(a),
            (false, true, true) => run_spec::<false, true, true>(a),
            (true, false, false) => run_spec::<true, false, false>(a),
            (false, false, false) => run_spec::<false, false, false>(a),
            (true, true, false) => run_spec::<true, true, false>(a),
            (false, true, false) => run_spec::<false, true, false>(a),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cpu::q8::kernel::{NR, kernel_name, kernel_scalar};
    use crate::cpu::q8::{QStem, alloc, pack_f32_to_rgb0_u8, stem_u8};
    use crate::rng::Rng;

    #[test]
    fn wasm_simd128_q8_kernel_and_helpers_match_scalar_exact() {
        assert_eq!(
            kernel_name(),
            if std::env::var_os("FOLO_Q8_SCALAR").is_some() { "portable" } else { "Wasm SIMD128" }
        );
        let mut rng = Rng::seed(0x9E37_79B9);
        for ks in [0usize, 1, 2, 7, 16, 37] {
            let a: Vec<i32> = (0..ks * MR)
                .map(|i| match i % 7 {
                    0 => i32::from_le_bytes([0x80; 4]),
                    1 => i32::from_le_bytes([0x7F; 4]),
                    2 => i32::from_le_bytes([0x80, 0x7F, 0x80, 0x7F]),
                    _ => (rng.next_u64() >> 11) as i32,
                })
                .collect();
            let b_storage: Vec<u32> = (0..ks * (NR + 4))
                .map(|i| match i % 5 {
                    0 => 0xFFFF_FFFF,
                    1 => 0,
                    2 => 0xFF00_FF00,
                    _ => (rng.next_u64() >> 9) as u32,
                })
                .collect();
            let rows: Vec<*const u32> = (0..ks).map(|p| b_storage[p * (NR + 4)..].as_ptr()).collect();
            for col in [0usize, 1, 3] {
                let (mut want, mut got) = ([[0; NR]; MR], [[0; NR]; MR]);
                // SAFETY: `a` has `ks * MR` words and each row has `NR + 4 >= col + NR` words.
                unsafe {
                    kernel_scalar(ks, a.as_ptr(), rows.as_ptr(), col, &mut want);
                    kernel_wasm_simd128(ks, a.as_ptr(), rows.as_ptr(), col, &mut got);
                }
                assert_eq!(got, want, "kernel_wasm_simd128 mismatch ks={ks} col={col}");
            }
        }
        for (w, pairs) in [(0usize, 0usize), (1, 1), (7, 4), (15, 9), (16, 8), (27, 15)] {
            let src: Vec<u32> = (0..w).map(|i| (i as u32).wrapping_mul(0x0102_0304) ^ 0x55AA_33CC).collect();
            let (mut ev, mut od, pad) = (vec![0u32; pairs], vec![0u32; pairs], 0xDEAD_BEEF);
            deinterleave_even_odd_wasm(&src, &mut ev, &mut od, pad);
            for j in 0..pairs {
                assert_eq!(
                    (ev[j], od[j]),
                    (src.get(2 * j).copied().unwrap_or(pad), src.get(2 * j + 1).copied().unwrap_or(pad))
                );
            }
        }
        let (h, w, o) = (14usize, 54usize, 8usize);
        let mut rgb: Vec<f32> = (0..3 * h * w).map(|_| rng.uniform(-0.1, 1.1)).collect();
        (rgb[0], rgb[5], rgb[6]) = (f32::NAN, 0.5 / 255.0, 1.5 / 255.0);
        let mut rgb0 = alloc(1, 4, h * w);
        pack_f32_to_rgb0_u8(&rgb, 1, h, w, &mut rgb0);
        let to_u8 = |x: f32| {
            crate::cpu::q8::silu::minps(crate::cpu::q8::silu::maxps(x * 255.0, 0.0), 255.0).round_ties_even()
                as i32 as u8
        };
        assert!((0..h * w).all(|p| rgb0[p]
            == u32::from_le_bytes([to_u8(rgb[p]), to_u8(rgb[h * w + p]), to_u8(rgb[2 * h * w + p]), 0])));
        let (ws, bs): (Vec<_>, Vec<_>) = (
            (0..o * 27).map(|_| rng.uniform(-0.5, 0.5)).collect(),
            (0..o).map(|_| rng.uniform(-0.5, 0.5)).collect(),
        );
        let qs = QStem::new(&ws, &bs, (o, 3), 2, 1, true);
        let (oh, ow) = qs.out_hw(h, w);
        let mut out_f = vec![0f32; o * oh * ow];
        stem_u8(&rgb0, 1, h, w, &qs, crate::cpu::q8::QOut::F32 { data: &mut out_f });
        assert!(out_f.iter().all(|v| v.is_finite()));

        #[rustfmt::skip]
        let special = [-200.0f32, -85.0, -1.5, -0.0, 0.0, 0.5, 3.25, 85.0, f32::INFINITY, f32::NEG_INFINITY, f32::NAN, -0.125];
        let eq_f32 = |g: f32, w: f32| {
            if w.is_nan() { assert!(g.is_nan()) } else { assert_eq!(g.to_bits(), w.to_bits()) }
        };
        for chunk in special.as_chunks::<4>().0 {
            let mut out = [0f32; 4];
            // SAFETY: `chunk` and `out` hold 4 `f32` lanes.
            unsafe {
                v128_store(
                    out.as_mut_ptr() as *mut v128,
                    silu_q8_wasm4(v128_load(chunk.as_ptr() as *const v128)),
                )
            };
            out.iter().zip(chunk).for_each(|(&g, &x)| eq_f32(g, crate::cpu::q8::silu_q8(x)));
        }
        let max_rel = (0..4_000).fold(0.0f64, |acc, _| {
            let x = rng.uniform(-86.0, 86.0);
            let want = x as f64 / (1.0 + (-(x as f64)).exp());
            acc.max(((crate::cpu::q8::silu_q8(x) as f64) - want).abs() / want.abs().max(1.0))
        });
        assert!(max_rel <= 3e-7, "wasm32 silu_q8 max_rel {max_rel:e} exceeded 3e-7");

        let (mut acc, mut init_tile): (Tile, TileF32) = ([[0; NR]; MR], [[0.0; NR]; MR]);
        for r in 0..MR {
            for j in 0..NR {
                (acc[r][j], init_tile[r][j]) = ((rng.next_u64() as i32) >> 12, rng.uniform(-3.0, 3.0));
            }
        }
        let corr = [17i32, -31, 0, 128];
        init_tile[0][..5].copy_from_slice(&[f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 1.0e6, -1.0e6]);
        for (j, target) in [0.5f32, 1.5, 2.5, 120.5, 121.5, 254.5].into_iter().enumerate() {
            (acc[1][j], init_tile[1][j]) = (corr[1], (target - 120.0) / 8.0);
        }
        let (scale, bias) = ([0.004f32, 0.012, 0.007, 0.019], [-0.25f32, 0.0, 0.75, -1.1]);
        let ((rs, rz), (inv, zero)) = (
            ([0.02f32, 0.03, 0.015, 0.025], [10i32, 128, 0, 200]),
            ([12.5f32, 8.0, 15.0, 6.25], [32i32, 120, 0, 210]),
        );
        let (res, mut dst_w, mut dst_s) = ([0u32; NR].map(|_| rng.next_u64() as u32), init_tile, init_tile);
        accumulate_part_f32_wasm(&acc, &corr, &scale, &mut dst_w);
        for r in 0..MR {
            for j in 0..NR {
                dst_s[r][j] += (acc[r][j].wrapping_sub(corr[r]) as f32) * scale[r];
                eq_f32(dst_w[r][j], dst_s[r][j]);
            }
        }
        for (silu, has_res, is_u8) in (0..8).map(|m| (m & 1 != 0, m & 2 != 0, m & 4 != 0)) {
            let epi = Epi {
                corr: &corr,
                scale: &scale,
                bias: &bias,
                silu,
                res: has_res.then_some((&rs, &rz)),
                out: if is_u8 { Out::U8 { inv: &inv, zero: &zero } } else { Out::F32 },
            };
            let res_ptr = if has_res { res.as_ptr() } else { std::ptr::null() };
            let (mut q, mut f) = ([[0u32; NR]; 4], [[[0f32; NR]; MR]; 4]);
            let ([qw, qs, qfw, qfs], [fw, fs, ffw, ffs]) = (&mut q, &mut f);
            // SAFETY: local arrays hold `NR` words.
            unsafe {
                apply_epi_wasm::<false>(&epi, Some(&acc), None, res.as_ptr(), qw.as_mut_ptr(), fw);
                apply_epi_wasm::<true>(&epi, None, Some(&dst_w), res.as_ptr(), qfw.as_mut_ptr(), ffw);
            }
            epi.apply(&acc, NR, &res, qs, fs);
            epi.apply_f32(&dst_s, NR, &res, qfs, ffs);
            if is_u8 {
                let (mut qd, mut qfd) = ([0u32; NR], [0u32; NR]);
                // SAFETY: `qd`/`qfd` hold `NR` words; `res_ptr` is valid when `has_res`.
                unsafe {
                    epi.apply_full_u8_direct(&acc, res_ptr, qd.as_mut_ptr());
                    epi.apply_f32_full_u8_direct(&dst_w, res_ptr, qfd.as_mut_ptr());
                }
                assert_eq!((*qw, *qfw, qd, qfd), (*qs, *qfs, *qs, *qfs));
                if !silu && !has_res {
                    assert_eq!(
                        (0..5).map(|j| qfd[j].to_le_bytes()[0]).collect::<Vec<_>>(),
                        [0, 255, 0, 255, 0]
                    );
                    assert_eq!(
                        (0..6).map(|j| qfd[j].to_le_bytes()[1]).collect::<Vec<_>>(),
                        [0, 2, 2, 120, 122, 254]
                    );
                }
            } else {
                for r in 0..MR {
                    for j in 0..NR {
                        assert_eq!(fw[r][j].to_bits(), fs[r][j].to_bits());
                        eq_f32(ffw[r][j], ffs[r][j]);
                    }
                }
            }
        }
    }
}
