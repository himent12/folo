//! AVX-512F twin-column micro-kernel for adjacent `NR`-wide column panels.
//!
//! Keeps the `MR x NR` packing layout, `KC` depth blocking, sequential K reduction order,
//! and register epilogues of the AVX2 path, while streaming each `MR`-row A micro-panel
//! across two adjacent `NR = 16` B panels simultaneously (`6 x 32` = 12 ZMM accumulators).
//! Every lane executes the exact same FMAs in the exact same order as the AVX2 micro-kernel.

use super::kernel::store_block_avx2;
use super::{BiasAct, MR, NR};
use std::arch::x86_64::*;
use std::ops::Range;
use std::sync::OnceLock;

/// Minimum K block depth for entering the AVX-512F twin-column micro-kernel.
pub(super) const MIN_KC: usize = 32;

/// True when the CPU supports AVX2, FMA and AVX-512F and `FOLO_GEMM_NO_AVX512` is not set
/// to a truthy value.
#[inline]
pub(super) fn available() -> bool {
    static AVAILABLE: OnceLock<bool> = OnceLock::new();
    *AVAILABLE.get_or_init(|| {
        crate::cpu::has_avx2_fma()
            && std::is_x86_feature_detected!("avx512f")
            && std::env::var_os("FOLO_GEMM_NO_AVX512").is_none_or(|v| v.is_empty() || v == "0")
    })
}

/// True when the twin-column micro-kernel should handle complete `2 * NR` column pairs of an
/// `m x n x kc` tile. Short depth blocks, narrow tiles and partial trailing panels stay on
/// the regular micro-kernels.
#[inline]
pub(super) fn enabled(m: usize, n: usize, kc: usize) -> bool {
    m >= MR && n >= 2 * NR && kc >= MIN_KC && available()
}

/// Split one 512-bit register into its low and high 256-bit halves using only AVX-512F.
#[target_feature(enable = "avx512f")]
#[inline]
fn split_m512(v: __m512) -> [__m256; 2] {
    [_mm512_castps512_ps256(v), _mm256_castpd_ps(_mm512_extractf64x4_pd::<1>(_mm512_castps_pd(v)))]
}

/// Multiply a depth-`kc` block of A by two complete adjacent `NR`-wide panels of B.
///
/// With `SEED = false`, accumulators start at zero and any earlier K-block sum is added at
/// the store when `acc` is true. With `SEED = true` (`Destination::Continue`), live rows load
/// their initial accumulators from `c` before the first multiply-add (`acc` must be false).
///
/// # Safety
/// - The CPU must support AVX2, FMA and AVX-512F.
/// - For each row strip starting at `i` in `rows` (`mr = MR.min(rows.end - i)`), all `MR`
///   pointers returned by `a(i, mr)` must cover `kc` readable `f32`s at element stride `STEP`
///   (including any repeated/padded lanes `mr..MR`).
/// - For every `p < kc`, both pointers returned by `b(p)` must cover `NR` readable `f32`s.
/// - `c` points to row `rows.start` and covers `rows.len() x (2 * NR)` writable `f32`s with
///   row stride `ldc >= 2 * NR`, disjoint from all inputs and other tasks, and initialized
///   when `acc` or `SEED` is true.
/// - Any `epi` must satisfy [`BiasAct::in_kernel`] and cover every row index in `rows`.
#[target_feature(enable = "avx2,fma,avx512f")]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn run<const STEP: usize, const SEED: bool>(
    kc: usize,
    a: impl Fn(usize, usize) -> [*const f32; MR],
    rows: Range<usize>,
    b: impl Fn(usize) -> (*const f32, *const f32),
    c: *mut f32,
    ldc: usize,
    acc: bool,
    epi: Option<BiasAct<'_>>,
) {
    const {
        assert!(MR == 6 && NR == 16);
    }
    assert!(!SEED || !acc);
    assert!(ldc >= 2 * NR);

    macro_rules! k_step {
        ($k:expr, $ap:expr, $z:expr) => {{
            let k = $k;
            let (lo, hi) = b(k);
            let x = _mm512_loadu_ps(lo);
            let y = _mm512_loadu_ps(hi);
            for (r, &ptr) in $ap.iter().enumerate() {
                let w = _mm512_set1_ps(*ptr.add(k * STEP));
                $z[0][r] = _mm512_fmadd_ps(w, x, $z[0][r]);
                $z[1][r] = _mm512_fmadd_ps(w, y, $z[1][r]);
            }
        }};
    }

    for i in (rows.start..rows.end).step_by(MR) {
        let mr = MR.min(rows.end - i);
        let row_off = (i - rows.start) * ldc;
        let mut z = if SEED {
            std::array::from_fn(|q| {
                std::array::from_fn(|r| {
                    if r < mr {
                        // SAFETY: `SEED` requires `c` initialized over `mr x (2 * NR)`.
                        unsafe { _mm512_loadu_ps(c.add(row_off + r * ldc + q * NR)) }
                    } else {
                        _mm512_setzero_ps()
                    }
                })
            })
        } else {
            [[_mm512_setzero_ps(); MR]; 2]
        };
        if kc > 0 {
            let ap = a(i, mr);
            let k2 = kc & !1;
            let mut p = 0;
            // SAFETY: A supplies readable rows for all MR lanes, both B panels cover NR floats,
            // and every K step stays within `0..kc`.
            unsafe {
                while p < k2 {
                    k_step!(p, ap, z);
                    k_step!(p + 1, ap, z);
                    p += 2;
                }
                if p < kc {
                    k_step!(p, ap, z);
                }
            }
        }
        if let Some(e) = epi {
            let re = e.kernel_rows(i, mr);
            for (q, block) in z.into_iter().enumerate() {
                let mut halves = [[_mm256_setzero_ps(); 2]; MR];
                for (h, v) in halves.iter_mut().zip(block) {
                    *h = split_m512(v);
                }
                // SAFETY: `dst` covers `mr x NR` writable columns (initialized if `acc`),
                // disjoint from inputs and other tasks; AVX2+FMA are enabled.
                unsafe {
                    let dst = c.add(row_off + q * NR);
                    store_block_avx2(&halves, dst, ldc, mr, NR, acc, Some(&re));
                }
            }
        } else {
            for (q, block) in z.into_iter().enumerate() {
                // SAFETY: `dst` covers `mr x NR` writable columns (initialized if `acc`),
                // disjoint from inputs and other tasks.
                unsafe {
                    let dst = c.add(row_off + q * NR);
                    for (r, mut v) in block.into_iter().enumerate().take(mr) {
                        let row = dst.add(r * ldc);
                        if acc {
                            v = _mm512_add_ps(_mm512_loadu_ps(row), v);
                        }
                        _mm512_storeu_ps(row, v);
                    }
                }
            }
        }
    }
}
