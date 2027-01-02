//! [`ShiftedRows`]: a conv input zero-padded and split into its stride phases once, so every `(channel, ky, kx)`
//! row of the GEMM is a contiguous run read in place (the forward's B, the weight gradient's A).

use std::cell::RefCell;

use smallvec::SmallVec;

use super::{ConvGeom, scratch_limit, with_tls_scratch};
use crate::cpu::gemm::{ColumnMap, NR};
#[cfg(target_arch = "x86_64")]
use crate::cpu::has_avx2;
use crate::cpu::run_par_chunks;

/// Maximum per-thread `padded` row scratch retained in TLS (64K floats = 256 KiB).
const SHIFTED_TLS_CAP: usize = 1 << 16;

thread_local! {
    static SHIFTED_PAD_TLS: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
}

/// Split `src[0..2 * pairs]` into `even[j] = src[2 * j]` and `odd[j] = src[2 * j + 1]`, using AVX2
/// `vshufps` + `vpermq` or Wasm SIMD128 `i32x4_shuffle` when available.
pub(crate) fn deinterleave_f32_even_odd(src: &[f32], even: &mut [f32], odd: &mut [f32]) {
    let pairs = even.len();
    assert!(odd.len() == pairs && src.len() >= 2 * pairs, "deinterleave_f32_even_odd: bad lengths");
    // SAFETY: AVX2 detected when selected and slice lengths asserted above.
    let done = crate::cpu::simd_done!(
        x86: pairs >= 8 && has_avx2() => unsafe { deinterleave_f32_even_odd_avx2(src, even, odd) },
        wasm: pairs >= 4 => deinterleave_f32_even_odd_wasm(src, even, odd),
    );
    for j in done..pairs {
        (even[j], odd[j]) = (src[2 * j], src[2 * j + 1]);
    }
}

/// De-interleave `srow` into `even[ox] = srow[2 * ox]` and `odd[ox] = srow[2 * ox + 1]`, zero-filling beyond
/// `srow.len()`.
pub(super) fn deinterleave_f32_padded(srow: &[f32], even: &mut [f32], odd: &mut [f32]) {
    let ow = even.len();
    assert_eq!(odd.len(), ow, "deinterleave_f32_padded: output length mismatch");
    let full = (srow.len() / 2).min(ow);
    if full > 0 {
        deinterleave_f32_even_odd(srow, &mut even[..full], &mut odd[..full]);
    }
    for ox in full..ow {
        even[ox] = srow.get(2 * ox).copied().unwrap_or(0.0);
        odd[ox] = srow.get(2 * ox + 1).copied().unwrap_or(0.0);
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
fn deinterleave_f32_even_odd_wasm(src: &[f32], even: &mut [f32], odd: &mut [f32]) -> usize {
    use std::arch::wasm32::*;
    let vec_n = even.len() / 4 * 4;
    // SAFETY: `j + 4 <= vec_n <= pairs` and `2 * (j + 4) <= 2 * pairs <= src.len()`.
    unsafe {
        for j in (0..vec_n).step_by(4) {
            let sptr = src.as_ptr().add(2 * j);
            let (lo, hi) = (v128_load(sptr as *const v128), v128_load(sptr.add(4) as *const v128));
            v128_store(even.as_mut_ptr().add(j) as *mut v128, i32x4_shuffle::<0, 2, 4, 6>(lo, hi));
            v128_store(odd.as_mut_ptr().add(j) as *mut v128, i32x4_shuffle::<1, 3, 5, 7>(lo, hi));
        }
    }
    vec_n
}

/// Load 16 floats from `ptr` and de-interleave into `(even[8], odd[8])`.
///
/// # Safety
/// The CPU supports AVX2 and `ptr` is readable for 16 floats.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
pub(super) unsafe fn deint8_even_odd(
    ptr: *const f32,
) -> (std::arch::x86_64::__m256, std::arch::x86_64::__m256) {
    use std::arch::x86_64::*;
    // SAFETY: caller guarantees AVX2 and 16 readable floats at `ptr`.
    unsafe {
        let (lo, hi) = (_mm256_loadu_ps(ptr), _mm256_loadu_ps(ptr.add(8)));
        (
            _mm256_castsi256_ps(_mm256_permute4x64_epi64::<0xD8>(_mm256_castps_si256(_mm256_shuffle_ps::<
                0x88,
            >(lo, hi)))),
            _mm256_castsi256_ps(_mm256_permute4x64_epi64::<0xD8>(_mm256_castps_si256(_mm256_shuffle_ps::<
                0xDD,
            >(lo, hi)))),
        )
    }
}

/// # Safety
/// The CPU supports AVX2, `even.len() == odd.len()`, and `src.len() >= 2 * even.len()`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn deinterleave_f32_even_odd_avx2(src: &[f32], even: &mut [f32], odd: &mut [f32]) -> usize {
    use std::arch::x86_64::*;
    let vec_n = even.len() / 8 * 8;
    // SAFETY: `j + 8 <= vec_n <= pairs` and `2 * (j + 8) <= 2 * pairs <= src.len()`.
    unsafe {
        for j in (0..vec_n).step_by(8) {
            let (ev, od) = deint8_even_odd(src.as_ptr().add(2 * j));
            _mm256_storeu_ps(even.as_mut_ptr().add(j), ev);
            _mm256_storeu_ps(odd.as_mut_ptr().add(j), od);
        }
    }
    vec_n
}

// The row length is known for the narrow flow grids. Copy each row with
// its two halo pixels, leaving the same odd-cache-line spacing as usual.
fn pad_square<const W: usize>(src: &[f32], dst: &mut [f32]) {
    let pitch = W + 2;
    assert_eq!(src.len(), W * W);
    dst[..pitch].fill(0.);
    for (s, d) in src.as_chunks::<W>().0.iter().zip(dst[pitch..].chunks_exact_mut(pitch)) {
        d[0] = 0.;
        d[1..=W].copy_from_slice(s);
        d[W + 1] = 0.;
    }
    dst[(W + 1) * pitch..].fill(0.);
}

/// The shifted-rows form of one image's (one group's) conv input, read in place as GEMM rows.
pub(super) struct ShiftedRows {
    /// The phase planes, with slack after the last one.
    pub(super) buf: Vec<f32>,
    /// Row `k = (ci, ky, kx)` of B.
    pub(super) rows: Vec<*const f32>,
    /// Columns of B: `oh · wq`.
    pub(super) n: usize,
    pub(super) map: ColumnMap,
}

impl ShiftedRows {
    pub(super) fn new(planes: &[&[f32]], g: &ConvGeom, parallel: bool) -> Self {
        Self::build(planes, g, parallel, false)
    }

    pub(super) fn build(planes: &[&[f32]], g: &ConvGeom, parallel: bool, narrow: bool) -> Self {
        let ([sy, sx], [ph, pw], [dy, dx]) = (g.p.stride, g.p.padding, g.p.dilation);
        let (h, w) = (g.h, g.w);
        let (hq, wq) = ((h + 2 * ph).div_ceil(sy), (w + 2 * pw).div_ceil(sx));
        let plane = checked_len(&[hq, wq]);
        // Odd number of 64-byte cache lines between planes to avoid L1 set aliasing.
        let pstride = checked_len(&[plane.div_ceil(16) | 1, 16]);

        // Collect unique `(a, b)` stride phases sorted by `(a, b)` so column phases of the same `a` are adjacent.
        let mut phases: SmallVec<[(usize, usize); 16]> = SmallVec::new();
        for ky in 0..g.kh {
            let a = (ky * dy) % sy;
            for kx in 0..g.kw {
                let phase = (a, (kx * dx) % sx);
                if !phases.contains(&phase) {
                    phases.push(phase);
                }
            }
        }
        phases.sort_unstable();
        let mut taps: SmallVec<[usize; 16]> = SmallVec::with_capacity(g.kh * g.kw);
        for ky in 0..g.kh {
            for kx in 0..g.kw {
                let ((a, rs), (b, cs)) = (((ky * dy) % sy, (ky * dy) / sy), ((kx * dx) % sx, (kx * dx) / sx));
                let s = phases.binary_search(&(a, b)).unwrap();
                taps.push(s * pstride + rs * wq + cs);
            }
        }
        let per_ci = checked_len(&[phases.len(), pstride]);
        let len =
            checked_len(&[planes.len(), per_ci]).checked_add(wq + NR).expect("conv scratch size overflows");

        let mut buf = crate::cpu::alloc_uninit(len);
        if narrow {
            assert!(matches!(w, 8 | 16) && h == w && hq == h + 2 && wq == w + 2 && phases.len() == 1);
        }
        let fill = |(ci, dst): (usize, &mut [f32])| {
            let src = planes[ci];
            if narrow {
                return if w == 8 { pad_square::<8>(src, dst) } else { pad_square::<16>(src, dst) };
            }
            (0..phases.len()).for_each(|s| dst[s * pstride + plane..(s + 1) * pstride].fill(0.0));
            if sx == 1 {
                let (lo, hi) = (pw.min(wq), (pw + w).min(wq));
                for (s, &(a, _)) in phases.iter().enumerate() {
                    let d = &mut dst[s * pstride..s * pstride + plane];
                    for (i, drow) in d.chunks_exact_mut(wq).enumerate() {
                        let y = (sy * i + a) as isize - ph as isize;
                        if y < 0 || y >= h as isize {
                            drow.fill(0.0);
                            continue;
                        }
                        let srow = &src[y as usize * w..(y as usize + 1) * w];
                        drow[..lo].fill(0.0);
                        drow[lo..hi].copy_from_slice(&srow[..hi - lo]);
                        drow[hi..].fill(0.0);
                    }
                }
                return;
            }
            let pad_len = sx * wq;
            let mut fill_strided = |padded: &mut [f32]| {
                padded.fill(0.0);
                let mut k = 0;
                while k < phases.len() {
                    let a = phases[k].0;
                    let group = phases[k..].iter().take_while(|p| p.0 == a).count();
                    let bs = &phases[k..k + group];
                    let s_base = k;
                    k += group;
                    for i in 0..hq {
                        let y = (sy * i + a) as isize - ph as isize;
                        if y < 0 || y >= h as isize {
                            (s_base..s_base + group)
                                .for_each(|s| dst[s * pstride + i * wq..][..wq].fill(0.0));
                            continue;
                        }
                        padded[pw..pw + w].copy_from_slice(&src[y as usize * w..(y as usize + 1) * w]);
                        if bs == [(a, 0), (a, 1)] && sx == 2 {
                            let (lo, hi) = dst.split_at_mut((s_base + 1) * pstride);
                            deinterleave_f32_even_odd(
                                padded,
                                &mut lo[s_base * pstride + i * wq..][..wq],
                                &mut hi[i * wq..][..wq],
                            );
                        } else {
                            for (o, &(_, b)) in bs.iter().enumerate() {
                                let d = &mut dst[(s_base + o) * pstride + i * wq..][..wq];
                                d.iter_mut().zip(padded[b..].iter().step_by(sx)).for_each(|(v, &p)| *v = p);
                            }
                        }
                    }
                }
            };
            const STACK_PAD: usize = 1024;
            if pad_len <= STACK_PAD {
                let mut stack_buf = [0.0f32; STACK_PAD];
                fill_strided(&mut stack_buf[..pad_len]);
            } else {
                with_tls_scratch(&SHIFTED_PAD_TLS, SHIFTED_TLS_CAP, |tls| {
                    if tls.len() < pad_len {
                        tls.resize(pad_len, 0.0);
                    }
                    fill_strided(&mut tls[..pad_len]);
                });
            }
        };
        let (body, slack) = buf.split_at_mut(planes.len() * per_ci);
        slack.fill(0.0);
        let per_task = SHIFTED_TASK.div_ceil(per_ci);
        let par = parallel && body.len() >= SHIFTED_PAR_MIN;
        run_par_chunks(body, per_task * per_ci, par, |t, chunk| {
            chunk.chunks_mut(per_ci).enumerate().for_each(|(c, dst)| fill((t * per_task + c, dst)))
        });
        let base = buf.as_ptr();
        let mut rows = Vec::with_capacity(planes.len() * g.kh * g.kw);
        for ci in 0..planes.len() {
            // SAFETY: every offset is inside `buf` (`rs < hq, cs < wq`), which outlives `rows`.
            rows.extend(taps.iter().map(|&t| unsafe { base.add(ci * per_ci + t) }));
        }
        ShiftedRows { buf, rows, n: g.oh * wq, map: ColumnMap { wp: wq, ow: g.ow } }
    }
}

const SHIFTED_PAR_MIN: usize = 1 << 16;
const SHIFTED_TASK: usize = 1 << 14;

/// About the floats of one image's (one group's) [`ShiftedRows`] copy: its padded input planes.
pub(super) fn shifted_scratch(g: &ConvGeom) -> usize {
    shifted_plane(g).unwrap_or(usize::MAX).saturating_mul(g.cg())
}

/// About the floats of one channel's padded plane, or `None` if that overflows.
fn shifted_plane(g: &ConvGeom) -> Option<usize> {
    let [h, w] = [(g.h, 0), (g.w, 1)]
        .map(|(n, i)| g.p.padding[i].checked_mul(2)?.checked_add(n)?.checked_add(g.p.stride[i]));
    h?.checked_mul(w?)
}

/// True if a [`ShiftedRows`] copy stays within [`scratch_limit`].
pub(super) fn shifted_fits(g: &ConvGeom) -> bool {
    shifted_plane(g).is_some_and(|plane| plane <= scratch_limit(g))
}

/// The product of `dims`. Panics if it overflows, which would undersize an allocation that raw pointers index.
pub(super) fn checked_len(dims: &[usize]) -> usize {
    let len = dims.iter().try_fold(1usize, |len, &d| len.checked_mul(d));
    len.expect("conv scratch size overflows")
}
