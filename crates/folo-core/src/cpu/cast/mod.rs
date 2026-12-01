//! Type conversions on the CPU, with zero-copy borrowing for contiguous inputs, rayon parallelism above
//! [`PAR_MIN`], 32-wide direct-pointer hardware F16C `f32 <-> f16` conversion on `x86_64`, and branchless
//! Wasm SIMD128 `f32 <-> f16` / `u8` / `u32` conversions.

#[cfg(test)]
mod tests;

use std::borrow::Cow;

use half::f16;

use super::{CHUNK, PAR_MIN, alloc_uninit, contiguous, elementwise, par_chunks, recycle};
use crate::{CpuStorage, DType, Element, Layout, with_cpu_storage};

// `half::f16` is `#[repr(transparent)]` over `u16` (2 bytes, alignment 2), allowing direct unaligned SIMD loads/stores.
const _: () = assert!(std::mem::size_of::<f16>() == 2 && std::mem::align_of::<f16>() == 2);

fn cast_vec<S: Element, D: Element>(src: &[S]) -> Vec<D> {
    src.iter().map(|&x| D::from_f64(x.to_f64())).collect()
}

fn cast_storage<S: Element>(src: &[S], dtype: DType) -> CpuStorage {
    match dtype {
        DType::F32 => CpuStorage::F32(cast_vec(src)),
        DType::F16 => CpuStorage::F16(cast_vec(src)),
        DType::U8 => CpuStorage::U8(cast_vec(src)),
        DType::U32 => CpuStorage::U32(cast_vec(src)),
        DType::I64 => CpuStorage::I64(cast_vec(src)),
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn has_avx2() -> bool {
    std::is_x86_feature_detected!("avx2")
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn has_f16c() -> bool {
    std::is_x86_feature_detected!("f16c") && std::is_x86_feature_detected!("avx")
}

// ---------- x86_64 AVX2 / F16C kernels (return processed element count; caller runs scalar tail) ----------

#[cfg(target_arch = "x86_64")]
macro_rules! x86_chunks {
    ($src:expr, $dst:expr, $big:literal, |$sb:ident, $db:ident| $big_body:block, |$s8:ident, $d8:ident| $small_body:block) => {{
        let ((sb, sr), (db, dr)) = ($src.as_chunks::<$big>(), $dst.as_chunks_mut::<$big>());
        for ($sb, $db) in sb.iter().zip(db.iter_mut()) {
            $big_body
        }
        let ((s8, _), (d8, _)) = (sr.as_chunks::<8>(), dr.as_chunks_mut::<8>());
        for ($s8, $d8) in s8.iter().zip(d8.iter_mut()) {
            $small_body
        }
        sb.len() * $big + s8.len() * 8
    }};
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn u8_to_f32_avx2(src: &[u8], dst: &mut [f32]) -> usize {
    use std::arch::x86_64::*;
    // SAFETY: `sc`/`dc` are fixed-size chunks of matching lengths and AVX2 is enabled.
    unsafe {
        x86_chunks!(
            src,
            dst,
            32,
            |sc, dc| {
                let (p, o) = (sc.as_ptr() as *const __m128i, dc.as_mut_ptr());
                for half in 0..2 {
                    let b = _mm_loadu_si128(p.add(half));
                    _mm256_storeu_ps(o.add(half * 16), _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(b)));
                    _mm256_storeu_ps(
                        o.add(half * 16 + 8),
                        _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128::<8>(b))),
                    );
                }
            },
            |sc, dc| {
                let b = _mm_loadl_epi64(sc.as_ptr() as *const __m128i);
                _mm256_storeu_ps(dc.as_mut_ptr(), _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(b)));
            }
        )
    }
}

/// Bitwise identical to Rust's saturating `x as u8` (truncate toward zero, clamp to `[0, 255]`, `NaN -> 0`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn f32_to_u8_avx2(src: &[f32], dst: &mut [u8]) -> usize {
    use std::arch::x86_64::*;
    let (zero, max255, zero_i) = (_mm256_setzero_ps(), _mm256_set1_ps(255.0), _mm256_setzero_si256());
    let perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    macro_rules! cvt8 {
        ($ptr:expr) => {
            _mm256_cvttps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_loadu_ps($ptr), zero), max255))
        };
    }
    // SAFETY: `sc`/`dc` are fixed-size chunks of matching lengths and AVX2 is enabled.
    unsafe {
        x86_chunks!(
            src,
            dst,
            32,
            |sc, dc| {
                let p = sc.as_ptr();
                let packed = _mm256_packus_epi16(
                    _mm256_packs_epi32(cvt8!(p), cvt8!(p.add(8))),
                    _mm256_packs_epi32(cvt8!(p.add(16)), cvt8!(p.add(24))),
                );
                _mm256_storeu_si256(
                    dc.as_mut_ptr() as *mut __m256i,
                    _mm256_permutevar8x32_epi32(packed, perm),
                );
            },
            |sc, dc| {
                let packed = _mm256_packus_epi16(_mm256_packs_epi32(cvt8!(sc.as_ptr()), zero_i), zero_i);
                _mm_storel_epi64(
                    dc.as_mut_ptr() as *mut __m128i,
                    _mm256_castsi256_si128(_mm256_permutevar8x32_epi32(packed, perm)),
                );
            }
        )
    }
}

#[cfg(target_arch = "x86_64")]
macro_rules! x86_unroll8 {
    ($src:expr, $dst:expr, $unroll:literal, |$sp:ident, $dp:ident| $step8:block) => {{
        let n = $src.len();
        let (mut i, stride) = (0usize, $unroll * 8);
        while i + stride <= n {
            for k in 0..$unroll {
                let ($sp, $dp) = ($src.as_ptr().add(i + k * 8), $dst.as_mut_ptr().add(i + k * 8));
                $step8
            }
            i += stride;
        }
        while i + 8 <= n {
            let ($sp, $dp) = ($src.as_ptr().add(i), $dst.as_mut_ptr().add(i));
            $step8
            i += 8;
        }
        i
    }};
}

/// Bitwise identical to `x as f32` across all `2^32` unsigned values (`(u >> 16) * 65536.0 + (u & 0xFFFF)`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn u32_to_f32_avx2(src: &[u32], dst: &mut [f32]) -> usize {
    use std::arch::x86_64::*;
    let (mask_lo, scale_hi) = (_mm256_set1_epi32(0xFFFF), _mm256_set1_ps(65536.0));
    // SAFETY: `i + 8 <= src.len() == dst.len()` and AVX2 is enabled.
    unsafe {
        x86_unroll8!(src, dst, 2, |sp, dp| {
            let u = _mm256_loadu_si256(sp as *const __m256i);
            let lo = _mm256_cvtepi32_ps(_mm256_and_si256(u, mask_lo));
            let hi = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_srli_epi32::<16>(u)), scale_hi);
            _mm256_storeu_ps(dp, _mm256_add_ps(hi, lo));
        })
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx,f16c")]
unsafe fn f32_to_f16_avx(src: &[f32], dst: &mut [f16]) -> usize {
    use std::arch::x86_64::*;
    // SAFETY: `i + 8 <= src.len() == dst.len()` and AVX+F16C are enabled.
    unsafe {
        x86_unroll8!(src, dst, 4, |sp, dp| {
            let h = _mm256_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(_mm256_loadu_ps(sp));
            _mm_storeu_si128(dp as *mut __m128i, h);
        })
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx,f16c")]
unsafe fn f16_to_f32_avx(src: &[f16], dst: &mut [f32]) -> usize {
    use std::arch::x86_64::*;
    // SAFETY: `i + 8 <= src.len() == dst.len()` and AVX+F16C are enabled.
    unsafe {
        x86_unroll8!(src, dst, 4, |sp, dp| {
            _mm256_storeu_ps(dp, _mm256_cvtph_ps(_mm_loadu_si128(sp as *const __m128i)));
        })
    }
}

// ---------- WebAssembly SIMD128 kernels (return processed element count; caller runs scalar tail) ----------

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod wasm_simd {
    use half::f16;
    use std::arch::wasm32::*;

    pub(super) fn u8_to_f32(src: &[u8], dst: &mut [f32]) -> usize {
        let ((s16, _), (d16, _)) = (src.as_chunks::<16>(), dst.as_chunks_mut::<16>());
        for (sc, dc) in s16.iter().zip(d16.iter_mut()) {
            // SAFETY: `sc` is `[u8; 16]` and `dc` is `[f32; 16]`.
            unsafe {
                let b = v128_load(sc.as_ptr() as *const v128);
                let (lo16, hi16, o) =
                    (u16x8_extend_low_u8x16(b), u16x8_extend_high_u8x16(b), dc.as_mut_ptr());
                v128_store(o as *mut v128, f32x4_convert_u32x4(u32x4_extend_low_u16x8(lo16)));
                v128_store(o.add(4) as *mut v128, f32x4_convert_u32x4(u32x4_extend_high_u16x8(lo16)));
                v128_store(o.add(8) as *mut v128, f32x4_convert_u32x4(u32x4_extend_low_u16x8(hi16)));
                v128_store(o.add(12) as *mut v128, f32x4_convert_u32x4(u32x4_extend_high_u16x8(hi16)));
            }
        }
        s16.len() * 16
    }

    pub(super) fn f32_to_u8(src: &[f32], dst: &mut [u8]) -> usize {
        let (zero, max255) = (f32x4_splat(0.0), f32x4_splat(255.0));
        let ((s16, _), (d16, _)) = (src.as_chunks::<16>(), dst.as_chunks_mut::<16>());
        for (sc, dc) in s16.iter().zip(d16.iter_mut()) {
            // SAFETY: `sc` is `[f32; 16]` and `dc` is `[u8; 16]`.
            unsafe {
                let p = sc.as_ptr();
                let cvt = |off| {
                    i32x4_trunc_sat_f32x4(f32x4_pmin(
                        max255,
                        f32x4_pmax(zero, v128_load(p.add(off) as *const v128)),
                    ))
                };
                v128_store(
                    dc.as_mut_ptr() as *mut v128,
                    u8x16_narrow_i16x8(
                        i16x8_narrow_i32x4(cvt(0), cvt(4)),
                        i16x8_narrow_i32x4(cvt(8), cvt(12)),
                    ),
                );
            }
        }
        s16.len() * 16
    }

    pub(super) fn u32_to_f32(src: &[u32], dst: &mut [f32]) -> usize {
        let ((s4, _), (d4, _)) = (src.as_chunks::<4>(), dst.as_chunks_mut::<4>());
        for (sc, dc) in s4.iter().zip(d4.iter_mut()) {
            // SAFETY: `sc` is `[u32; 4]` and `dc` is `[f32; 4]`.
            unsafe {
                v128_store(
                    dc.as_mut_ptr() as *mut v128,
                    f32x4_convert_u32x4(v128_load(sc.as_ptr() as *const v128)),
                )
            };
        }
        s4.len() * 4
    }

    #[inline(always)]
    fn f16x4_to_f32x4(h32: v128) -> v128 {
        let sign = u32x4_shl(v128_and(h32, u32x4_splat(0x8000)), 16);
        let exp = v128_and(u32x4_shr(h32, 10), u32x4_splat(0x1F));
        let mant = v128_and(h32, u32x4_splat(0x03FF));
        let norm =
            v128_or(sign, v128_or(u32x4_shl(u32x4_add(exp, u32x4_splat(112)), 23), u32x4_shl(mant, 13)));
        let sub =
            v128_or(sign, f32x4_mul(f32x4_convert_u32x4(mant), f32x4_splat(f32::from_bits(0x3380_0000))));
        let inf_nan = v128_or(
            v128_or(sign, u32x4_splat(0x7F80_0000)),
            v128_or(u32x4_shl(mant, 13), v128_and(u32x4_ne(mant, u32x4_splat(0)), u32x4_splat(0x0040_0000))),
        );
        v128_bitselect(
            inf_nan,
            v128_bitselect(sub, norm, u32x4_eq(exp, u32x4_splat(0))),
            u32x4_eq(exp, u32x4_splat(31)),
        )
    }

    #[inline(always)]
    fn f32x4_to_f16x4(u: v128) -> v128 {
        let (sign, abs_u) =
            (v128_and(u32x4_shr(u, 16), u32x4_splat(0x8000)), v128_and(u, u32x4_splat(0x7FFF_FFFF)));
        let sub_h = u32x4_sub(f32x4_add(abs_u, f32x4_splat(0.5)), u32x4_splat(0x3F00_0000));
        let lsb = v128_and(u32x4_shr(abs_u, 13), u32x4_splat(1));
        let norm_h = u32x4_shr(
            u32x4_add(u32x4_add(u32x4_sub(abs_u, u32x4_splat(0x3800_0000)), u32x4_splat(0x0FFF)), lsb),
            13,
        );
        let nan_h = v128_or(u32x4_splat(0x7E00), v128_and(u32x4_shr(abs_u, 13), u32x4_splat(0x03FF)));
        let mag = v128_bitselect(sub_h, norm_h, u32x4_lt(abs_u, u32x4_splat(0x3880_0000)));
        let mag = v128_bitselect(u32x4_splat(0x7C00), mag, u32x4_ge(abs_u, u32x4_splat(0x4780_0000)));
        v128_or(sign, v128_bitselect(nan_h, mag, u32x4_gt(abs_u, u32x4_splat(0x7F80_0000))))
    }

    pub(super) fn f16_to_f32(src: &[f16], dst: &mut [f32]) -> usize {
        let ((s8, _), (d8, _)) = (src.as_chunks::<8>(), dst.as_chunks_mut::<8>());
        for (sc, dc) in s8.iter().zip(d8.iter_mut()) {
            // SAFETY: `sc` is `[f16; 8]` (16 bytes) and `dc` is `[f32; 8]` (32 bytes).
            unsafe {
                let (h, dp) = (v128_load(sc.as_ptr() as *const v128), dc.as_mut_ptr());
                v128_store(dp as *mut v128, f16x4_to_f32x4(u32x4_extend_low_u16x8(h)));
                v128_store(dp.add(4) as *mut v128, f16x4_to_f32x4(u32x4_extend_high_u16x8(h)));
            }
        }
        s8.len() * 8
    }

    pub(super) fn f32_to_f16(src: &[f32], dst: &mut [f16]) -> usize {
        let ((s8, _), (d8, _)) = (src.as_chunks::<8>(), dst.as_chunks_mut::<8>());
        for (sc, dc) in s8.iter().zip(d8.iter_mut()) {
            // SAFETY: `sc` is `[f32; 8]` (32 bytes) and `dc` is `[f16; 8]` (16 bytes).
            unsafe {
                let sp = sc.as_ptr();
                let lo = f32x4_to_f16x4(v128_load(sp as *const v128));
                let hi = f32x4_to_f16x4(v128_load(sp.add(4) as *const v128));
                v128_store(dc.as_mut_ptr() as *mut v128, u16x8_shuffle::<0, 2, 4, 6, 8, 10, 12, 14>(lo, hi));
            }
        }
        s8.len() * 8
    }
}

// ---------- Dispatch wrappers ----------

macro_rules! def_cast_slice {
    ($name:ident, $src:ty, $dst:ty, $x86_min:expr, $x86_feat:ident, $x86_fn:ident, $wasm_min:expr, $wasm_fn:ident, $scalar:expr) => {
        fn $name(src: &[$src], dst: &mut [$dst]) {
            assert_eq!(src.len(), dst.len());
            // SAFETY: feature detected and lengths asserted above.
            let done = crate::cpu::simd_done!(
                x86: src.len() >= $x86_min && $x86_feat() => unsafe { $x86_fn(src, dst) },
                wasm: src.len() >= $wasm_min => wasm_simd::$wasm_fn(src, dst),
            );
            let f: fn($src) -> $dst = $scalar;
            dst[done..].iter_mut().zip(&src[done..]).for_each(|(d, &s)| *d = f(s));
        }
    };
}

def_cast_slice!(u8_to_f32_slice, u8, f32, 8, has_avx2, u8_to_f32_avx2, 16, u8_to_f32, |x| x as f32);
def_cast_slice!(f32_to_u8_slice, f32, u8, 8, has_avx2, f32_to_u8_avx2, 16, f32_to_u8, |x| x as u8);
def_cast_slice!(u32_to_f32_slice, u32, f32, 8, has_avx2, u32_to_f32_avx2, 4, u32_to_f32, |x| x as f32);
def_cast_slice!(f32_to_f16_slice, f32, f16, 8, has_f16c, f32_to_f16_avx, 8, f32_to_f16, f16::from_f32);
def_cast_slice!(f16_to_f32_slice, f16, f32, 8, has_f16c, f16_to_f32_avx, 8, f16_to_f32, f16::to_f32);

fn par_map_slice<S: Copy + Send + Sync, D: Send>(
    src: &[S],
    out: &mut [D],
    f: impl Fn(&[S], &mut [D]) + Sync,
) {
    if src.len() >= PAR_MIN {
        par_chunks(out, CHUNK, &|c, chunk| f(&src[c * CHUNK..c * CHUNK + chunk.len()], chunk));
    } else {
        f(src, out);
    }
}

fn map_to_f32<S: Copy + Send + Sync>(src: &[S], f: impl Fn(&[S], &mut [f32]) + Sync) -> Vec<f32> {
    let mut out = alloc_uninit(src.len());
    par_map_slice(src, &mut out, f);
    out
}

fn map_from_f32<D: Copy + Send + Sync>(
    v: &[f32],
    layout: &Layout,
    zero: D,
    f: impl Fn(&[f32], &mut [D]) + Sync,
) -> Vec<D> {
    let data: Cow<'_, [f32]> = match layout.contiguous_range() {
        Some(r) => Cow::Borrowed(&v[r]),
        None => Cow::Owned(elementwise::copy_strided_f32(v, layout)),
    };
    let mut out = vec![zero; layout.numel()];
    par_map_slice(&data, &mut out, f);
    if let Cow::Owned(buf) = data {
        recycle(buf);
    }
    out
}

/// Cast `src` (viewed through `layout`) to `dtype`, avoiding intermediate copies when `src` is contiguous.
pub(crate) fn cast(src: &CpuStorage, layout: &Layout, dtype: DType) -> CpuStorage {
    if layout.numel() == 0 {
        return CpuStorage::full(dtype, 0, 0.0);
    }
    match (src, dtype) {
        (CpuStorage::F32(v), DType::F16) => {
            CpuStorage::F16(map_from_f32(v, layout, f16::ZERO, f32_to_f16_slice))
        }
        (CpuStorage::F32(v), DType::U8) => CpuStorage::U8(map_from_f32(v, layout, 0u8, f32_to_u8_slice)),
        (CpuStorage::F16(v), DType::F32) => {
            CpuStorage::F32(map_to_f32(&contiguous(v, layout), f16_to_f32_slice))
        }
        (CpuStorage::U8(v), DType::F32) => {
            CpuStorage::F32(map_to_f32(&contiguous(v, layout), u8_to_f32_slice))
        }
        (CpuStorage::U32(v), DType::F32) => {
            CpuStorage::F32(map_to_f32(&contiguous(v, layout), u32_to_f32_slice))
        }
        // Directly, not through f64: above 2^53 that would round twice.
        (CpuStorage::I64(v), DType::F32) => CpuStorage::F32(map_to_f32(&contiguous(v, layout), |s, d| {
            d.iter_mut().zip(s).for_each(|(dst, &x)| *dst = x as f32);
        })),
        (s, _) => with_cpu_storage!(s, v => cast_storage(&contiguous(v, layout), dtype)),
    }
}
