//! WebAssembly SIMD128 4-tile input (`Bᵀ d B`) and output (`Aᵀ M A`) transforms for Winograd F(4x4, 3x3),
//! bitwise identical to `winograd4::transform`'s non-FMA scalar path on `wasm32 +simd128`.

#![cfg(all(target_arch = "wasm32", target_feature = "simd128"))]

use std::arch::wasm32::*;

use super::TileBlock;
use super::transform::{at_1d, bt_1d, winograd4_input_body, winograd4_output_body};
use crate::backend::UnaryOp;
use crate::cpu::conv::{ChannelEpilogue, ConvGeom};

#[inline(always)]
fn bt_1d_wasm(d: [v128; 6]) -> [v128; 6] {
    bt_1d!(d; splat: f32x4_splat, add: f32x4_add, sub: f32x4_sub, fmadd: |a, b, c| f32x4_add(f32x4_mul(a, b), c), fmsub: |a, b, c| f32x4_sub(f32x4_mul(a, b), c), fnmadd: |a, b, c| f32x4_sub(c, f32x4_mul(a, b)))
}

#[inline(always)]
fn at_1d_wasm(m: [v128; 6]) -> [v128; 4] {
    at_1d!(m; splat: f32x4_splat, add: f32x4_add, sub: f32x4_sub, fmadd: |a, b, c| f32x4_add(f32x4_mul(a, b), c))
}

/// Explicit Wasm SIMD128 4-tile input transform (`Bᵀ d B`).
///
/// # Safety
/// Same contract as `transform::input_transform`.
pub(super) unsafe fn input_transform_wasm(
    planes: &[&[f32]],
    ci0: usize,
    g: &ConvGeom,
    blk: TileBlock<'_>,
    v: *mut f32,
) {
    winograd4_input_body!(
        planes: planes, ci0: ci0, g: g, blk: blk, v: v,
        h_simd: |s, tr_r, len, k| {
            // SAFETY: `4 * (*k + 4) + 2 <= s.len()` and `*k + 4 <= SEG`.
            unsafe {
                while *k + 4 <= len {
                    let sp = s.as_ptr().add(4 * *k);
                    let (v0, v1, v2, v3) = (
                        v128_load(sp as *const v128), v128_load(sp.add(4) as *const v128),
                        v128_load(sp.add(8) as *const v128), v128_load(sp.add(12) as *const v128),
                    );
                    let (t0, t1, t2, t3) = (i32x4_shuffle::<0, 4, 1, 5>(v0, v1), i32x4_shuffle::<0, 4, 1, 5>(v2, v3), i32x4_shuffle::<2, 6, 3, 7>(v0, v1), i32x4_shuffle::<2, 6, 3, 7>(v2, v3));
                    let (d0, d1, d2, d3) = (i32x4_shuffle::<0, 1, 4, 5>(t0, t1), i32x4_shuffle::<2, 3, 6, 7>(t0, t1), i32x4_shuffle::<0, 1, 4, 5>(t2, t3), i32x4_shuffle::<2, 3, 6, 7>(t2, t3));
                    let tail = f32x4(*sp.add(16), *sp.add(17), 0.0, 0.0);
                    let (d4, d5) = (i32x4_shuffle::<1, 2, 3, 4>(d0, tail), i32x4_shuffle::<1, 2, 3, 5>(d1, tail));
                    tr_r.iter_mut().zip(&bt_1d_wasm([d0, d1, d2, d3, d4, d5])).for_each(|(dst_j, &col_v)| v128_store(dst_j.as_mut_ptr().add(*k) as *mut v128, col_v));
                    *k += 4;
                }
            }
        },
        v_simd: |tr, j, dsts, len, k| {
            // SAFETY: `*k + 4 <= len <= SEG` and `pos + *k + 4 <= tb`.
            unsafe {
                while *k + 4 <= len {
                    let d = std::array::from_fn(|i| v128_load(tr[i][j].as_ptr().add(*k) as *const v128));
                    dsts.iter().zip(&bt_1d_wasm(d)).for_each(|(&dp, &yv)| v128_store(dp.add(*k) as *mut v128, yv));
                    *k += 4;
                }
            }
        }
    );
}

/// Explicit Wasm SIMD128 4-tile output transform (`Aᵀ M A`) with fused register epilogue.
///
/// # Safety
/// Same contract as `transform::output_transform`.
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn output_transform_wasm(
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
    let (fast_epi, zero) =
        (epi.is_none_or(|e| matches!(e.act, None | Some(UnaryOp::Silu | UnaryOp::Relu))), f32x4_splat(0.0));
    winograd4_output_body!(
        m: m, m_stride: m_stride, os: os, g: g, epi: epi, blk: blk, planes: planes, wt: wt, out: out,
        v_simd: |ps, sm, j, len, k| {
            // SAFETY: `*k + 4 <= len <= SEG` and `pos + *k + 4 <= tb`.
            unsafe {
                while *k + 4 <= len {
                    let s = at_1d_wasm(std::array::from_fn(|i| v128_load(ps[i].add(*k) as *const v128)));
                    sm.iter_mut().zip(&s).for_each(|(sm_i, &sv)| v128_store(sm_i[j].as_mut_ptr().add(*k) as *mut v128, sv));
                    *k += 4;
                }
            }
        },
        h_simd: |sm_r, len, out_len, row_dst, y, bad, direct_done, k, oc| {
            let (bias_val, act) = (epi.and_then(|e| e.bias).map_or(0.0, |b| b[oc]), epi.and_then(|e| e.act));
            let (add_bias, vb) = (act == Some(UnaryOp::Silu) || bias_val != 0.0, f32x4_splat(bias_val));
            // SAFETY: `*k + 4 <= len <= SEG` and `4 * (*k + 4) <= 4 * SEG`.
            unsafe {
                while *k + 4 <= len {
                    let [y0, y1, y2, y3] = at_1d_wasm(std::array::from_fn(|i| v128_load(sm_r[i].as_ptr().add(*k) as *const v128)));
                    let nf = f32x4_add(f32x4_add(f32x4_mul(y0, zero), f32x4_mul(y1, zero)), f32x4_add(f32x4_mul(y2, zero), f32x4_mul(y3, zero)));
                    *bad |= (i32x4_bitmask(f32x4_ne(nf, nf)) as u64) << *k;
                    let (t0, t1, t2, t3) = (i32x4_shuffle::<0, 4, 1, 5>(y0, y1), i32x4_shuffle::<0, 4, 1, 5>(y2, y3), i32x4_shuffle::<2, 6, 3, 7>(y0, y1), i32x4_shuffle::<2, 6, 3, 7>(y2, y3));
                    let mut qs = [i32x4_shuffle::<0, 1, 4, 5>(t0, t1), i32x4_shuffle::<2, 3, 6, 7>(t0, t1), i32x4_shuffle::<0, 1, 4, 5>(t2, t3), i32x4_shuffle::<2, 3, 6, 7>(t2, t3)];
                    let off = 4 * *k;
                    if fast_epi && off + 16 <= out_len {
                        for (i, q) in qs.iter_mut().enumerate() {
                            if add_bias {
                                *q = f32x4_add(*q, vb);
                            }
                            *q = match act {
                                Some(UnaryOp::Silu) => crate::cpu::elementwise::silu4_wasm(*q),
                                Some(UnaryOp::Relu) => f32x4_pmax(zero, *q),
                                _ => *q,
                            };
                            v128_store(row_dst.add(off + 4 * i) as *mut v128, *q);
                        }
                        *direct_done = off + 16;
                    } else {
                        qs.iter().enumerate().for_each(|(i, &q)| v128_store(y.as_mut_ptr().add(off + 4 * i) as *mut v128, q));
                    }
                    *k += 4;
                }
            }
        }
    );
}
