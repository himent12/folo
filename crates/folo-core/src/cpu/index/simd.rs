//! AVX2 and WebAssembly SIMD128 helpers for [`super`] (`index_select`, `gather`, `scatter_add`, and index
//! validation).

#[cfg(any(
    all(target_arch = "x86_64", target_pointer_width = "64"),
    all(target_arch = "wasm32", target_feature = "simd128")
))]
macro_rules! validate_chunks {
    ($src:expr, $dst:expr, $n:literal, $ok:expr, |$s:ident, $d:ident| $body:block) => {{
        debug_assert_eq!($src.len(), $dst.len());
        let ok = $ok;
        let ((sc, sr), (dc, dr)) = ($src.as_chunks::<$n>(), $dst.as_chunks_mut::<$n>());
        for (ci, ($s, $d)) in sc.iter().zip(dc.iter_mut()).enumerate() {
            // SAFETY: fixed-size chunks matching SIMD vector widths and target feature enabled.
            if unsafe { $body } {
                return $s.iter().position(|&v| !ok(v)).map(|k| ci * $n + k);
            }
        }
        for (k, (&v, out)) in sr.iter().zip(dr.iter_mut()).enumerate() {
            if !ok(v) {
                return Some(sc.len() * $n + k);
            }
            *out = v as usize;
        }
        None
    }};
}

/// Validate and copy `src[..]` (`i64`) into `dst[..]` (`usize`) using AVX2 4-wide signed range checks.
#[cfg(all(target_arch = "x86_64", target_pointer_width = "64"))]
#[target_feature(enable = "avx2")]
pub(super) unsafe fn to_usize_i64_chunk_avx2(
    src: &[i64],
    dst: &mut [usize],
    max_valid: i64,
) -> Option<usize> {
    use std::arch::x86_64::*;
    let (zero, vmax) = (_mm256_setzero_si256(), _mm256_set1_epi64x(max_valid));
    validate_chunks!(src, dst, 4, |v: i64| v >= 0 && v <= max_valid, |s, d| {
        let v = _mm256_loadu_si256(s.as_ptr() as *const __m256i);
        let bad = _mm256_or_si256(_mm256_cmpgt_epi64(zero, v), _mm256_cmpgt_epi64(v, vmax));
        if _mm256_testz_si256(bad, bad) == 0 {
            true
        } else {
            _mm256_storeu_si256(d.as_mut_ptr() as *mut __m256i, v);
            false
        }
    })
}

/// Validate and copy `src[..]` (`u32`) into `dst[..]` (`usize`) using AVX2 8-wide unsigned range checks.
#[cfg(all(target_arch = "x86_64", target_pointer_width = "64"))]
#[target_feature(enable = "avx2")]
pub(super) unsafe fn to_usize_u32_chunk_avx2(src: &[u32], dst: &mut [usize], size: usize) -> Option<usize> {
    use std::arch::x86_64::*;
    let bounded = size <= u32::MAX as usize;
    let max_u32 = if bounded { (size - 1) as u32 } else { u32::MAX };
    let vmax = _mm256_set1_epi32(max_u32 as i32);
    validate_chunks!(src, dst, 8, |v: u32| (v as u64) < size as u64, |s, d| {
        let v = _mm256_loadu_si256(s.as_ptr() as *const __m256i);
        if bounded && _mm256_movemask_epi8(_mm256_cmpeq_epi32(_mm256_max_epu32(v, vmax), vmax)) != -1 {
            true
        } else {
            let dp = d.as_mut_ptr();
            _mm256_storeu_si256(dp as *mut __m256i, _mm256_cvtepu32_epi64(_mm256_castsi256_si128(v)));
            _mm256_storeu_si256(
                dp.add(4) as *mut __m256i,
                _mm256_cvtepu32_epi64(_mm256_extracti128_si256::<1>(v)),
            );
            false
        }
    })
}

/// Validate and copy `src[..]` (`i64`) into `dst[..]` (`usize` = `u32` on `wasm32`) using Wasm SIMD128.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
pub(super) fn to_usize_i64_chunk_wasm(src: &[i64], dst: &mut [usize], max_valid: i64) -> Option<usize> {
    use std::arch::wasm32::*;
    let (zero, vmax) = (i64x2_splat(0), i64x2_splat(max_valid));
    validate_chunks!(src, dst, 4, |v: i64| v >= 0 && v <= max_valid, |s, d| {
        let p = s.as_ptr() as *const v128;
        let (v0, v1) = (v128_load(p), v128_load(p.add(1)));
        let bad = v128_or(
            v128_or(i64x2_lt(v0, zero), i64x2_gt(v0, vmax)),
            v128_or(i64x2_lt(v1, zero), i64x2_gt(v1, vmax)),
        );
        if v128_any_true(bad) {
            true
        } else {
            v128_store(d.as_mut_ptr() as *mut v128, u32x4_shuffle::<0, 2, 4, 6>(v0, v1));
            false
        }
    })
}

/// Validate and copy `src[..]` (`u32`) into `dst[..]` (`usize` = `u32` on `wasm32`) using Wasm SIMD128.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
pub(super) fn to_usize_u32_chunk_wasm(src: &[u32], dst: &mut [usize], size: usize) -> Option<usize> {
    use std::arch::wasm32::*;
    let max_u32 = (size - 1) as u32;
    let vmax = u32x4_splat(max_u32);
    validate_chunks!(src, dst, 4, |v: u32| v <= max_u32, |s, d| {
        let v = v128_load(s.as_ptr() as *const v128);
        if v128_any_true(u32x4_gt(v, vmax)) {
            true
        } else {
            v128_store(d.as_mut_ptr() as *mut v128, v);
            false
        }
    })
}

/// Pack 8 validated `usize` values (each `<= i32::MAX`) into 8 `i32` lanes in one `__m256i`.
#[cfg(all(target_arch = "x86_64", target_pointer_width = "64"))]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn pack_8_usize_to_i32(ix: &[usize; 8]) -> std::arch::x86_64::__m256i {
    use std::arch::x86_64::*;
    // SAFETY: `ix` is `[usize; 8]` (64 bytes on 64-bit) and AVX2 is enabled.
    unsafe {
        let p = ix.as_ptr() as *const f32;
        _mm256_permute4x64_epi64::<0xD8>(_mm256_castps_si256(_mm256_shuffle_ps::<0x88>(
            _mm256_loadu_ps(p),
            _mm256_loadu_ps(p.add(8)),
        )))
    }
}

/// Gather `dst[t] = src[ix[t]]` using AVX2 `_mm256_i32gather_ps` when offsets fit `i32`.
#[cfg(all(target_arch = "x86_64", target_pointer_width = "64"))]
#[target_feature(enable = "avx2")]
pub(super) unsafe fn gather_1d_f32_avx2(src: &[f32], ix: &[usize], dst: &mut [f32]) {
    use std::arch::x86_64::*;
    debug_assert!(ix.len() == dst.len() && src.len() <= i32::MAX as usize);
    let ((ic, ir), (dc, dr)) = (ix.as_chunks::<8>(), dst.as_chunks_mut::<8>());
    for (i8, d8) in ic.iter().zip(dc.iter_mut()) {
        // SAFETY: every validated index is `< src.len() <= i32::MAX`, `d8` is `[f32; 8]`, AVX2 is enabled.
        unsafe {
            _mm256_storeu_ps(d8.as_mut_ptr(), _mm256_i32gather_ps::<4>(src.as_ptr(), pack_8_usize_to_i32(i8)))
        };
    }
    dr.iter_mut().zip(ir).for_each(|(d, &j)| *d = src[j]);
}

#[cfg(all(target_arch = "x86_64", target_pointer_width = "64"))]
#[target_feature(enable = "avx2")]
#[inline]
fn col_offsets_init(
    inner: usize,
    k0: usize,
) -> (std::arch::x86_64::__m256i, std::arch::x86_64::__m256i, std::arch::x86_64::__m256i) {
    use std::arch::x86_64::*;
    let vk = _mm256_add_epi32(_mm256_set1_epi32(k0 as i32), _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7));
    (_mm256_set1_epi32(inner as i32), _mm256_set1_epi32(8), vk)
}

/// Gather one row `dst[k] = src_block[ix[k] * inner + k]` for `k in k0..k0 + dst.len()` using AVX2 gather.
#[cfg(all(target_arch = "x86_64", target_pointer_width = "64"))]
#[target_feature(enable = "avx2")]
pub(super) unsafe fn gather_row_f32_avx2(
    src_block: &[f32],
    inner: usize,
    k0: usize,
    ix: &[usize],
    dst: &mut [f32],
) {
    use std::arch::x86_64::*;
    debug_assert!(ix.len() == dst.len() && src_block.len() <= i32::MAX as usize);
    let (v_inner, v8, mut vk) = col_offsets_init(inner, k0);
    let ((ic, ir), (dc, dr)) = (ix.as_chunks::<8>(), dst.as_chunks_mut::<8>());
    for (i8, d8) in ic.iter().zip(dc.iter_mut()) {
        // SAFETY: every `ix[t] * inner + k < src_block.len() <= i32::MAX`, `d8` is `[f32; 8]`, AVX2 is enabled.
        unsafe {
            let off = _mm256_add_epi32(_mm256_mullo_epi32(pack_8_usize_to_i32(i8), v_inner), vk);
            _mm256_storeu_ps(d8.as_mut_ptr(), _mm256_i32gather_ps::<4>(src_block.as_ptr(), off));
            vk = _mm256_add_epi32(vk, v8);
        }
    }
    let tail_k0 = k0 + ic.len() * 8;
    for (t, (d, &j)) in dr.iter_mut().zip(ir).enumerate() {
        *d = src_block[j * inner + tail_k0 + t];
    }
}

/// Vectorised AVX2 `scatter_add` across one row's column slice `k in k0..k0 + src.len()`:
/// `dst_ptr[ix[t] * inner + k0 + t] += src[t]`.
///
/// # Safety
/// - The CPU supports AVX2; `ix.len() == src.len()`, `k0 + src.len() <= inner`, and `d * inner <= i32::MAX`.
/// - Every `j in ix` satisfies `j < d`, and `dst_ptr` is valid for exclusive access at `j * inner + k`.
#[cfg(all(target_arch = "x86_64", target_pointer_width = "64"))]
#[target_feature(enable = "avx2")]
pub(super) unsafe fn scatter_add_cols_avx2(
    dst_ptr: *mut f32,
    inner: usize,
    k0: usize,
    ix: &[usize],
    src: &[f32],
) {
    use std::arch::x86_64::*;
    debug_assert_eq!(ix.len(), src.len());
    let (v_inner, v8, mut vk) = col_offsets_init(inner, k0);
    let ((ic, ir), (sc, sr)) = (ix.as_chunks::<8>(), src.as_chunks::<8>());
    let mut k = k0;
    for (i8, s8) in ic.iter().zip(sc.iter()) {
        // SAFETY: `i8` has 8 validated indices `< d`, `k + 8 <= inner`, all 8 destination slots are disjoint.
        unsafe {
            let (idx_v, sv) = (pack_8_usize_to_i32(i8), _mm256_loadu_ps(s8.as_ptr()));
            let j0 = i8[0];
            if _mm256_movemask_epi8(_mm256_cmpeq_epi32(idx_v, _mm256_set1_epi32(j0 as i32))) == -1 {
                let p = dst_ptr.add(j0 * inner + k);
                _mm256_storeu_ps(p, _mm256_add_ps(_mm256_loadu_ps(p), sv));
            } else {
                let off = _mm256_add_epi32(_mm256_mullo_epi32(idx_v, v_inner), vk);
                let mut lanes = [0f32; 8];
                let sum = _mm256_add_ps(_mm256_i32gather_ps::<4>(dst_ptr, off), sv);
                _mm256_storeu_ps(lanes.as_mut_ptr(), sum);
                for (t, &val) in lanes.iter().enumerate() {
                    *dst_ptr.add(i8[t] * inner + k + t) = val;
                }
            }
            vk = _mm256_add_epi32(vk, v8);
            k += 8;
        }
    }
    for (t, (&j, &v)) in ir.iter().zip(sr.iter()).enumerate() {
        // SAFETY: `j < d` and `k + t < inner`, exclusively owned by caller.
        unsafe { *dst_ptr.add(j * inner + k + t) += v };
    }
}
