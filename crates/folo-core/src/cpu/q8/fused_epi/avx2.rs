//! 256-bit AVX2+FMA epilogue kernels for the fused x86-64 `q8` tile drivers: register-resident
//! `!SILU && !HAS_RES` epilogues, out-of-line row-wise `VECS = 3` SiLU epilogues (`silu_q8_avx2_x3`),
//! out-of-line split-pair residual/tail SiLU epilogues (`silu_q8_avx2_x2`), and multi-part `f32` accumulators.

use std::arch::x86_64::*;

use super::super::kernel::{MR, NR};
use super::super::silu::{silu_q8_avx2_x2, silu_q8_avx2_x3};
use super::{AlignedTile, AlignedTileF32, GroupEpi, PartSlice};

#[target_feature(enable = "avx2")]
#[inline]
pub(in super::super) unsafe fn c4_transpose_mask() -> __m256i {
    _mm256_setr_epi8(
        0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15, 0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7,
        11, 15,
    )
}

#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn load_raw_256<const FROM_F32: bool, const ALIGNED: bool>(
    acc_ptr: *const i32,
    tile_ptr: *const f32,
    ge: &GroupEpi,
    r: usize,
    off: usize,
) -> __m256 {
    // SAFETY: caller guarantees `acc_ptr`/`tile_ptr` cover `r * NR + off + 8`.
    unsafe {
        if FROM_F32 {
            let p = tile_ptr.add(r * NR + off);
            let v = if ALIGNED { _mm256_load_ps(p) } else { _mm256_loadu_ps(p) };
            _mm256_add_ps(v, _mm256_set1_ps(ge.bias[r]))
        } else {
            let p = acc_ptr.add(r * NR + off) as *const __m256i;
            let v = if ALIGNED { _mm256_load_si256(p) } else { _mm256_loadu_si256(p) };
            _mm256_fmadd_ps(
                _mm256_cvtepi32_ps(_mm256_sub_epi32(v, _mm256_set1_epi32(ge.corr[r]))),
                _mm256_set1_ps(ge.scale[r]),
                _mm256_set1_ps(ge.bias[r]),
            )
        }
    }
}

/// Split-pair 8-lane epilogue step for channel pair `(0, 1)` (`HI = false`) or `(2, 3)` (`HI = true`), keeping
/// peak live YMMs <= 13 across `silu_q8_avx2_x2`.
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn finish_pair_256<const SILU: bool, const HAS_RES: bool, const OUT_U8: bool, const HI: bool>(
    mut y: [__m256; 2],
    ge: &GroupEpi,
    (res_ptr, q_dst, f_dst, f_stride): (*const u32, *mut u32, *mut f32, usize),
    p01_prev: __m256i,
) -> __m256i {
    let (r0, r1) = if HI { (2, 3) } else { (0, 1) };
    if SILU {
        y = silu_q8_avx2_x2(y);
    }
    // SAFETY: caller guarantees `res_ptr`/`q_dst`/`f_dst` valid for 8 lanes when enabled.
    unsafe {
        if HAS_RES {
            let (mask_ff, w) = (_mm256_set1_epi32(0xFF), _mm256_loadu_si256(res_ptr as *const __m256i));
            let b = if HI {
                [_mm256_and_si256(_mm256_srli_epi32::<16>(w), mask_ff), _mm256_srli_epi32::<24>(w)]
            } else {
                [_mm256_and_si256(w, mask_ff), _mm256_and_si256(_mm256_srli_epi32::<8>(w), mask_ff)]
            };
            for (i, r) in [r0, r1].into_iter().enumerate() {
                y[i] = _mm256_fmadd_ps(
                    _mm256_set1_ps(ge.rs[r]),
                    _mm256_cvtepi32_ps(_mm256_sub_epi32(b[i], _mm256_set1_epi32(ge.rz[r]))),
                    y[i],
                );
            }
        }
        if OUT_U8 {
            let (lo, hi) = (_mm256_set1_ps(-512.0), _mm256_set1_ps(512.0));
            let q = |v: __m256, r: usize| {
                _mm256_cvtps_epi32(_mm256_min_ps(
                    _mm256_max_ps(_mm256_mul_ps(v, _mm256_set1_ps(ge.inv[r])), lo),
                    hi,
                ))
            };
            let z = _mm256_broadcastsi128_si256(_mm_loadu_si128(
                (if HI { &ge.z23 } else { &ge.z01 }).as_ptr() as *const __m128i,
            ));
            let p = _mm256_adds_epi16(_mm256_packs_epi32(q(y[0], r0), q(y[1], r1)), z);
            if HI {
                _mm256_storeu_si256(
                    q_dst as *mut __m256i,
                    _mm256_shuffle_epi8(_mm256_packus_epi16(p01_prev, p), c4_transpose_mask()),
                );
            }
            p
        } else {
            _mm256_storeu_ps(f_dst.add(r0 * f_stride), y[0]);
            _mm256_storeu_ps(f_dst.add(r1 * f_stride), y[1]);
            _mm256_setzero_si256()
        }
    }
}

macro_rules! apply_epi_256_loop {
    ($silu:expr, $has_res:expr, $out_u8:expr, $vecs:expr, $ge:expr, $dst:expr, |$r:ident, $k:ident| $row:expr) => {{
        let (res_ptr, q_dst, f_dst, f_stride) = $dst;
        let z0 = _mm256_setzero_si256();
        macro_rules! eval_row {
            ($rr:expr, $kk:expr) => {{
                let ($r, $k) = ($rr, $kk);
                $row
            }};
        }
        for k in 0..$vecs {
            let off = 8 * k;
            let dst = (
                if $has_res { res_ptr.add(off) } else { std::ptr::null() },
                if $out_u8 { q_dst.add(off) } else { std::ptr::null_mut() },
                if !$out_u8 { f_dst.add(off) } else { std::ptr::null_mut() },
                f_stride,
            );
            let p01 = finish_pair_256::<$silu, $has_res, $out_u8, false>(
                [eval_row!(0, k), eval_row!(1, k)],
                $ge,
                dst,
                z0,
            );
            finish_pair_256::<$silu, $has_res, $out_u8, true>(
                [eval_row!(2, k), eval_row!(3, k)],
                $ge,
                dst,
                p01,
            );
        }
    }};
}

/// Apply the split-pair AVX2+FMA epilogue directly from register-resident `i32` accumulators
/// `c: [[__m256i; 3]; 4]`, eliminating the `AlignedTile` stack store/reload round-trip.
#[target_feature(enable = "avx2,fma")]
#[inline]
pub(in super::super) unsafe fn apply_epi_256_regs<
    const SILU: bool,
    const HAS_RES: bool,
    const OUT_U8: bool,
    const VECS: usize,
>(
    c: [[__m256i; 3]; 4],
    ge: &GroupEpi,
    dst: (*const u32, *mut u32, *mut f32, usize),
) {
    // SAFETY: forwarded from caller.
    unsafe {
        apply_epi_256_loop!(SILU, HAS_RES, OUT_U8, VECS, ge, dst, |r, k| {
            _mm256_fmadd_ps(
                _mm256_cvtepi32_ps(_mm256_sub_epi32(c[r][k], _mm256_set1_epi32(ge.corr[r]))),
                _mm256_set1_ps(ge.scale[r]),
                _mm256_set1_ps(ge.bias[r]),
            )
        });
    }
}

/// Row-wise full-24-column (`VECS == 3`) SiLU epilogue without residual: processes all 3 chunks of each
/// channel row together via [`silu_q8_avx2_x3`], broadcasting `corr/scale/bias/inv` once per channel instead
/// of 3× and peaking at <= 14 YMMs. Kept out-of-line (`#[inline(never)]`) so LLVM cannot SROA-merge `sc.acc`
/// across the K-loop boundary and spill live `vpdpbusd` accumulators across the transcendental epilogue.
#[target_feature(enable = "avx2,fma")]
#[inline(never)]
unsafe fn apply_epi_256_row3_silu<const OUT_U8: bool, const FROM_F32: bool, const ALIGNED: bool>(
    acc_ptr: *const i32,
    tile_ptr: *const f32,
    ge: &GroupEpi,
    (q_dst, f_dst, f_stride): (*mut u32, *mut f32, usize),
) {
    #[repr(align(32))]
    struct PairScratch([[__m256i; 3]; 2]);
    // SAFETY: caller guarantees `acc_ptr`/`tile_ptr` cover `MR * NR` and output pointers cover 24 columns.
    unsafe {
        let mut tmp = PairScratch([[_mm256_setzero_si256(); 3]; 2]);
        let (lo, hi) = (_mm256_set1_ps(-512.0), _mm256_set1_ps(512.0));
        let eval_row = |r: usize| -> [__m256; 3] {
            let vb = _mm256_set1_ps(ge.bias[r]);
            let ys = if FROM_F32 {
                let base = tile_ptr.add(r * NR);
                [0, 8, 16].map(|off| {
                    let v =
                        if ALIGNED { _mm256_load_ps(base.add(off)) } else { _mm256_loadu_ps(base.add(off)) };
                    _mm256_add_ps(v, vb)
                })
            } else {
                let (base, vc, vs) =
                    (acc_ptr.add(r * NR), _mm256_set1_epi32(ge.corr[r]), _mm256_set1_ps(ge.scale[r]));
                [0, 8, 16].map(|off| {
                    let p = base.add(off) as *const __m256i;
                    let v = if ALIGNED { _mm256_load_si256(p) } else { _mm256_loadu_si256(p) };
                    _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(v, vc)), vs, vb)
                })
            };
            silu_q8_avx2_x3(ys)
        };
        if !OUT_U8 {
            for r in 0..MR {
                let s = eval_row(r);
                let dst = f_dst.add(r * f_stride);
                for (k, v) in s.into_iter().enumerate() {
                    _mm256_storeu_ps(dst.add(8 * k), v);
                }
            }
            return;
        }
        let quant_row = |r: usize| -> [__m256i; 3] {
            let s = eval_row(r);
            let vi = _mm256_set1_ps(ge.inv[r]);
            s.map(|v| _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(v, vi), lo), hi)))
        };
        tmp.0[0] = quant_row(0);
        let q1 = quant_row(1);
        let z01 = _mm256_broadcastsi128_si256(_mm_loadu_si128(ge.z01.as_ptr() as *const __m128i));
        for (dst, &q) in tmp.0[0].iter_mut().zip(&q1) {
            *dst = _mm256_adds_epi16(_mm256_packs_epi32(*dst, q), z01);
        }
        tmp.0[1] = quant_row(2);
        let q3 = quant_row(3);
        let (z23, transpose) = (
            _mm256_broadcastsi128_si256(_mm_loadu_si128(ge.z23.as_ptr() as *const __m128i)),
            c4_transpose_mask(),
        );
        for (k, ((&a, &b), &q)) in tmp.0[0].iter().zip(&tmp.0[1]).zip(&q3).enumerate() {
            let p23 = _mm256_adds_epi16(_mm256_packs_epi32(b, q), z23);
            _mm256_storeu_si256(
                q_dst.add(8 * k) as *mut __m256i,
                _mm256_shuffle_epi8(_mm256_packus_epi16(a, p23), transpose),
            );
        }
    }
}

/// Out-of-line split-pair SiLU epilogue for residual or narrow-tail (`VECS < 3`) tiles, preventing LLVM from
/// SROA-merging `sc.acc` across the K-loop boundary into `silu_q8_avx2_x2`.
#[target_feature(enable = "avx2,fma")]
#[inline(never)]
unsafe fn apply_epi_256_pairs_silu<
    const HAS_RES: bool,
    const OUT_U8: bool,
    const VECS: usize,
    const FROM_F32: bool,
    const ALIGNED: bool,
>(
    acc_ptr: *const i32,
    tile_ptr: *const f32,
    ge: &GroupEpi,
    dst: (*const u32, *mut u32, *mut f32, usize),
) {
    // SAFETY: caller guarantees `acc_ptr`/`tile_ptr` valid for `MR * NR` elements and `VECS <= 3`.
    unsafe {
        apply_epi_256_loop!(true, HAS_RES, OUT_U8, VECS, ge, dst, |r, k| {
            load_raw_256::<FROM_F32, ALIGNED>(acc_ptr, tile_ptr, ge, r, 8 * k)
        });
    }
}

/// Apply the split-pair or row-wise zero-spill AVX2+FMA epilogue over `VECS` 8-pixel chunks from either an
/// `i32` tile (`FROM_F32 = false`) or a pre-accumulated `f32` tile (`FROM_F32 = true`), aligned or unaligned.
#[target_feature(enable = "avx2,fma")]
#[inline]
pub(in super::super) unsafe fn apply_epi_256_raw<
    const SILU: bool,
    const HAS_RES: bool,
    const OUT_U8: bool,
    const VECS: usize,
    const FROM_F32: bool,
    const ALIGNED: bool,
>(
    acc_ptr: *const i32,
    tile_ptr: *const f32,
    ge: &GroupEpi,
    dst: (*const u32, *mut u32, *mut f32, usize),
) {
    // SAFETY: caller guarantees `acc_ptr`/`tile_ptr` valid for `MR * NR` elements and `VECS <= 3`.
    unsafe {
        if SILU {
            if !HAS_RES && VECS == 3 {
                return apply_epi_256_row3_silu::<OUT_U8, FROM_F32, ALIGNED>(
                    acc_ptr,
                    tile_ptr,
                    ge,
                    (dst.1, dst.2, dst.3),
                );
            }
            return apply_epi_256_pairs_silu::<HAS_RES, OUT_U8, VECS, FROM_F32, ALIGNED>(
                acc_ptr, tile_ptr, ge, dst,
            );
        }
        apply_epi_256_loop!(false, HAS_RES, OUT_U8, VECS, ge, dst, |r, k| {
            load_raw_256::<FROM_F32, ALIGNED>(acc_ptr, tile_ptr, ge, r, 8 * k)
        });
    }
}

/// Fold one part's finished 32-byte-aligned `i32` tile into `tile_f32` (`pi == 0` overwrites; `pi > 0` FMAs).
#[target_feature(enable = "avx2,fma")]
#[inline]
pub(in super::super) unsafe fn accum_part_f32_256<const VECS: usize>(
    acc: &AlignedTile,
    part: &PartSlice<'_>,
    g: usize,
    pi: usize,
    tile_f32: &mut AlignedTileF32,
) {
    let zf = _mm256_setzero_ps();
    // SAFETY: `acc.0` and `tile_f32.0` are 32-byte aligned `[MR][NR]` arrays; `VECS <= 3`.
    unsafe {
        for r in 0..MR {
            let (vc, vs) = (_mm256_set1_epi32(part.corr[4 * g + r]), _mm256_set1_ps(part.scale[4 * g + r]));
            for k in 0..VECS {
                let off = 8 * k;
                let a_v = _mm256_load_si256(acc.0[r].as_ptr().add(off) as *const __m256i);
                let cur = if pi == 0 { zf } else { _mm256_load_ps(tile_f32.0[r].as_ptr().add(off)) };
                _mm256_store_ps(
                    tile_f32.0[r].as_mut_ptr().add(off),
                    _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(a_v, vc)), vs, cur),
                );
            }
        }
    }
}
