//! Top-k selection along the last dimension: `k == 1` zero-alloc scan, bounded-`k` max-heap, and quickselect,
//! with AVX2 (16-wide) and WebAssembly SIMD128 (8-wide) threshold pre-filters that skip non-qualifying blocks
//! while visiting every candidate/NaN lane in exact ascending index order.

use std::cmp::Ordering;

use rayon::prelude::*;

#[cfg(target_arch = "x86_64")]
use super::has_avx2;
use crate::cpu::{PAR_MIN, alloc_uninit};

#[inline(always)]
fn cmp_item<const LARGEST: bool>(a: &(f32, usize), b: &(f32, usize)) -> Ordering {
    let key = |v: f32| if v == 0.0 { 0.0 } else { v };
    let o = if LARGEST { key(b.0).total_cmp(&key(a.0)) } else { key(a.0).total_cmp(&key(b.0)) };
    o.then(a.1.cmp(&b.1))
}

/// Restore max-heap property under `cmp_item::<LARGEST>` (so `heap[0]` is the worst of the kept `k` elements).
#[inline]
fn sift_down<const LARGEST: bool>(heap: &mut [(f32, usize)], mut i: usize) {
    let n = heap.len();
    while 2 * i + 1 < n {
        let (left, right) = (2 * i + 1, 2 * i + 2);
        let worst = if right < n && cmp_item::<LARGEST>(&heap[right], &heap[left]) == Ordering::Greater {
            right
        } else {
            left
        };
        if cmp_item::<LARGEST>(&heap[worst], &heap[i]) == Ordering::Greater {
            heap.swap(i, worst);
            i = worst;
        } else {
            break;
        }
    }
}

#[inline(always)]
fn maybe_push<const TOP1: bool, const LARGEST: bool>(buf: &mut [(f32, usize)], val: f32, idx: usize) -> bool {
    if cmp_item::<LARGEST>(&(val, idx), &buf[0]) == Ordering::Less {
        buf[0] = (val, idx);
        if !TOP1 {
            sift_down::<LARGEST>(buf, 0);
        }
        true
    } else {
        false
    }
}

#[cfg(any(target_arch = "x86_64", all(target_arch = "wasm32", target_feature = "simd128")))]
#[inline(always)]
unsafe fn drain_masks<const TOP1: bool, const LARGEST: bool>(
    src: &[f32],
    base: usize,
    masks: [(u32, usize); 2],
    buf: &mut [(f32, usize)],
    mut on_update: impl FnMut(f32),
) {
    for (mut m, off) in masks {
        while m != 0 {
            let lane = m.trailing_zeros() as usize;
            m &= m - 1;
            let idx = base + off + lane;
            // SAFETY: caller guarantees `base + off + lane < src.len()`.
            if maybe_push::<TOP1, LARGEST>(buf, unsafe { *src.get_unchecked(idx) }, idx) {
                on_update(buf[0].0);
            }
        }
    }
}

#[inline]
fn scan_scalar<const TOP1: bool, const LARGEST: bool>(src: &[f32], start: usize, buf: &mut [(f32, usize)]) {
    for (i, &val) in src.iter().enumerate().skip(start) {
        if if LARGEST { val <= buf[0].0 } else { val >= buf[0].0 } {
            continue;
        }
        maybe_push::<TOP1, LARGEST>(buf, val, i);
    }
}

/// 16-wide AVX2 threshold pre-filter for both `k == 1` (`TOP1 = true`) and bounded-`k` heap (`TOP1 = false`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn scan_avx2<const TOP1: bool, const LARGEST: bool>(
    src: &[f32],
    start: usize,
    buf: &mut [(f32, usize)],
) {
    use std::arch::x86_64::*;
    let (mut thresh, d, mut i) = (_mm256_set1_ps(buf[0].0), src.len(), start);
    // SAFETY: `i + 16 <= d` guarantees both 8-float unaligned loads and `get_unchecked` indices stay in `src`.
    unsafe {
        while i + 16 <= d {
            let p = src.as_ptr().add(i);
            let (v0, v1) = (_mm256_loadu_ps(p), _mm256_loadu_ps(p.add(8)));
            let (r0, r1) = if LARGEST {
                (_mm256_cmp_ps::<_CMP_LE_OQ>(v0, thresh), _mm256_cmp_ps::<_CMP_LE_OQ>(v1, thresh))
            } else {
                (_mm256_cmp_ps::<_CMP_GE_OQ>(v0, thresh), _mm256_cmp_ps::<_CMP_GE_OQ>(v1, thresh))
            };
            if _mm256_movemask_ps(_mm256_and_ps(r0, r1)) != 0xFF {
                let masks = [
                    ((!_mm256_movemask_ps(r0)) as u32 & 0xFF, 0usize),
                    ((!_mm256_movemask_ps(r1)) as u32 & 0xFF, 8usize),
                ];
                drain_masks::<TOP1, LARGEST>(src, i, masks, buf, |v| thresh = _mm256_set1_ps(v));
            }
            i += 16;
        }
    }
    scan_scalar::<TOP1, LARGEST>(src, i, buf);
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
fn scan_wasm<const TOP1: bool, const LARGEST: bool>(src: &[f32], start: usize, buf: &mut [(f32, usize)]) {
    use std::arch::wasm32::*;
    let (mut thresh, d, mut i) = (f32x4_splat(buf[0].0), src.len(), start);
    // SAFETY: `i + 8 <= d` guarantees both 4-float loads and `get_unchecked` indices stay in `src`.
    unsafe {
        while i + 8 <= d {
            let p = src.as_ptr().add(i);
            let (v0, v1) = (v128_load(p as *const v128), v128_load(p.add(4) as *const v128));
            let (r0, r1) = if LARGEST {
                (f32x4_le(v0, thresh), f32x4_le(v1, thresh))
            } else {
                (f32x4_ge(v0, thresh), f32x4_ge(v1, thresh))
            };
            if !i32x4_all_true(v128_and(r0, r1)) {
                let masks = [
                    ((!i32x4_bitmask(r0)) as u32 & 0xF, 0usize),
                    ((!i32x4_bitmask(r1)) as u32 & 0xF, 4usize),
                ];
                drain_masks::<TOP1, LARGEST>(src, i, masks, buf, |v| thresh = f32x4_splat(v));
            }
            i += 8;
        }
    }
    scan_scalar::<TOP1, LARGEST>(src, i, buf);
}

#[inline]
fn scan_candidates<const TOP1: bool, const LARGEST: bool>(
    src: &[f32],
    start: usize,
    buf: &mut [(f32, usize)],
    avx2: bool,
) {
    #[cfg(target_arch = "x86_64")]
    if avx2 && src.len() - start >= 16 {
        // SAFETY: AVX2 was detected above and `!buf.is_empty()`.
        return unsafe { scan_avx2::<TOP1, LARGEST>(src, start, buf) };
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = avx2;
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if src.len() - start >= 8 {
        return scan_wasm::<TOP1, LARGEST>(src, start, buf);
    }
    scan_scalar::<TOP1, LARGEST>(src, start, buf);
}

fn topk_impl<const LARGEST: bool>(x: &[f32], rows: usize, d: usize, k: usize) -> (Vec<f32>, Vec<i64>) {
    if k == 0 || rows == 0 {
        return (Vec::new(), Vec::new());
    }
    let (mut vals, mut idx) = (alloc_uninit(rows * k), vec![0i64; rows * k]);
    #[cfg(target_arch = "x86_64")]
    let avx2 = has_avx2();
    #[cfg(not(target_arch = "x86_64"))]
    let avx2 = false;
    let use_heap = k > 1 && k <= 1024 && k.saturating_mul(4) < d;
    let init_cap = if k == 1 {
        0
    } else if use_heap {
        k
    } else {
        d
    };
    let row = |buf: &mut Vec<(f32, usize)>, r: usize, v: &mut [f32], ix: &mut [i64]| {
        let src = &x[r * d..(r + 1) * d];
        if k == 1 {
            let mut best = [(src[0], 0usize)];
            scan_candidates::<true, LARGEST>(src, 1, &mut best, avx2);
            (v[0], ix[0]) = (best[0].0, best[0].1 as i64);
            return;
        }
        buf.clear();
        if use_heap {
            buf.extend(src[..k].iter().copied().zip(0..k));
            for start in (0..k / 2).rev() {
                sift_down::<LARGEST>(buf, start);
            }
            scan_candidates::<false, LARGEST>(src, k, buf, avx2);
        } else {
            buf.extend(src.iter().copied().zip(0..));
            if k < d {
                buf.select_nth_unstable_by(k - 1, cmp_item::<LARGEST>);
                buf.truncate(k);
            }
        }
        buf.sort_unstable_by(cmp_item::<LARGEST>);
        for (j, &(val, i)) in buf.iter().enumerate() {
            (v[j], ix[j]) = (val, i as i64);
        }
    };
    if rows * d >= PAR_MIN && rows > 1 {
        vals.par_chunks_mut(k)
            .zip(idx.par_chunks_mut(k))
            .enumerate()
            .for_each_init(|| Vec::with_capacity(init_cap), |buf, (r, (v, ix))| row(buf, r, v, ix));
    } else {
        let mut buf = Vec::with_capacity(init_cap);
        for (r, (v, ix)) in vals.chunks_mut(k).zip(idx.chunks_mut(k)).enumerate() {
            row(&mut buf, r, v, ix);
        }
    }
    (vals, idx)
}

pub(crate) fn topk(x: &[f32], rows: usize, d: usize, k: usize, largest: bool) -> (Vec<f32>, Vec<i64>) {
    if largest { topk_impl::<true>(x, rows, d, k) } else { topk_impl::<false>(x, rows, d, k) }
}
