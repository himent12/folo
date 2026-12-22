//! AVX-512F twin-column micro-kernel for adjacent `NR`-wide column panels.
//!
//! Keeps the `MR x NR` packing layout, `KC` depth blocking, sequential K reduction order,
//! and register epilogues of the AVX2 path, while streaming each `MR`-row A micro-panel
//! across two adjacent `NR = 16` B panels simultaneously (`6 x 32` = 12 ZMM accumulators).
//! Every lane executes the exact same FMAs in the exact same order as the AVX2 micro-kernel.

use super::{BiasAct, MR, NR, RegEpi};
use crate::backend::UnaryOp;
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

/// 16-wide AVX-512F FMA SiLU (`x * sigmoid(x)`), bit-identical to `elementwise::silu8` and
/// `elementwise::avx512_ops::silu16` (Cody-Waite reduction, degree-5 minimax exp, factored Householder-6 reciprocal).
#[target_feature(enable = "avx512f")]
#[inline]
fn silu16_avx512(x: __m512) -> __m512 {
    const LOG2E: f32 = std::f32::consts::LOG2_E;
    const LN2_HI: f32 = 0.693_359_4;
    const LN2_LO: f32 = -2.121_944_4e-4;
    const EXP5_C5: f32 = 8.290_312e-3;
    const EXP5_C4: f32 = 4.189_795_3e-2;
    const EXP5_C3: f32 = 1.666_763_6e-1;
    const EXP5_C2: f32 = 4.999_915e-1;
    const EXP5_C1: f32 = 9.999_997e-1;
    const EXP_MAGIC_0: f32 = 12_582_912.0;
    const EXP_MAGIC_0_BITS: i32 = 0x4B40_0000;
    const RECIP_MAGIC: i32 = 0x7EF3_11C3_u32 as i32;

    let (one, zero, magic0) = (_mm512_set1_ps(1.0), _mm512_setzero_ps(), _mm512_set1_ps(EXP_MAGIC_0));
    let abs_x = _mm512_castsi512_ps(_mm512_and_epi32(_mm512_castps_si512(x), _mm512_set1_epi32(0x7FFF_FFFF)));
    let t = _mm512_max_ps(_mm512_sub_ps(zero, abs_x), _mm512_set1_ps(-104.0));
    let z = _mm512_fmadd_ps(t, _mm512_set1_ps(LOG2E), magic0);
    let n = _mm512_sub_ps(z, magic0);
    let r = _mm512_fnmadd_ps(n, _mm512_set1_ps(LN2_LO), _mm512_fnmadd_ps(n, _mm512_set1_ps(LN2_HI), t));
    let mut p = _mm512_set1_ps(EXP5_C5);
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(EXP5_C4));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(EXP5_C3));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(EXP5_C2));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(EXP5_C1));
    let y = _mm512_fmadd_ps(p, r, one);
    let ni = _mm512_sub_epi32(_mm512_castps_si512(z), _mm512_set1_epi32(EXP_MAGIC_0_BITS));
    let n1 = _mm512_srai_epi32::<1>(ni);
    let n2 = _mm512_sub_epi32(ni, n1);
    let bias127 = _mm512_set1_epi32(127);
    let s1 = _mm512_castsi512_ps(_mm512_slli_epi32::<23>(_mm512_add_epi32(n1, bias127)));
    let s2 = _mm512_castsi512_ps(_mm512_slli_epi32::<23>(_mm512_add_epi32(n2, bias127)));
    let e = _mm512_mul_ps(_mm512_mul_ps(y, s1), s2);
    let d = _mm512_add_ps(one, e);
    let r0 = _mm512_castsi512_ps(_mm512_sub_epi32(_mm512_set1_epi32(RECIP_MAGIC), _mm512_castps_si512(d)));
    let e0 = _mm512_fnmadd_ps(d, r0, one);
    let u = _mm512_fmadd_ps(r0, e0, r0);
    let e2 = _mm512_mul_ps(e0, e0);
    let rec = _mm512_fmadd_ps(u, _mm512_fmadd_ps(e2, e2, e2), u);
    let ge = _mm512_cmp_ps_mask::<_CMP_GE_OQ>(x, zero);
    _mm512_mul_ps(x, _mm512_mask_blend_ps(ge, _mm512_mul_ps(e, rec), rec))
}

/// Apply bias + fused activation in 16-wide AVX-512F registers, bit-identical to `apply_bias_act_avx2`.
#[target_feature(enable = "avx512f")]
#[inline]
fn apply_bias_act_avx512(v: __m512, act: Option<UnaryOp>, bv: __m512) -> __m512 {
    let x = _mm512_add_ps(v, bv);
    match act {
        None => x,
        Some(UnaryOp::Silu) => silu16_avx512(x),
        Some(UnaryOp::Relu) => _mm512_max_ps(x, _mm512_setzero_ps()),
        Some(UnaryOp::LeakyRelu(a)) => {
            let pos = _mm512_cmp_ps_mask::<_CMP_GT_OQ>(x, _mm512_setzero_ps());
            let neg = _mm512_mul_ps(_mm512_set1_ps(a), x);
            _mm512_mask_blend_ps(pos, neg, x)
        }
        Some(UnaryOp::Hardswish) => {
            let y = _mm512_add_ps(x, _mm512_set1_ps(3.0));
            let c = _mm512_min_ps(_mm512_set1_ps(6.0), _mm512_max_ps(_mm512_setzero_ps(), y));
            _mm512_mul_ps(_mm512_mul_ps(x, c), _mm512_set1_ps(1.0 / 6.0))
        }
        _ => unreachable!("apply_bias_act_avx512 called for unfused activation"),
    }
}

/// Store a finished `mr x 16` ZMM register block directly into `dst` with optional accumulation and epilogue.
///
/// # Safety
/// `dst` must cover `mr x NR` writable `f32`s with row stride `ldc` (initialized if `acc`), disjoint from
/// inputs and other tasks, and the CPU must support AVX-512F.
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn store_block_avx512(
    block: &[__m512; MR],
    dst: *mut f32,
    ldc: usize,
    mr: usize,
    acc: bool,
    epi: Option<&RegEpi>,
) {
    for (r, &raw) in block.iter().enumerate().take(mr) {
        // SAFETY: caller guarantees `dst + r * ldc` covers `NR` writable floats (initialized if `acc`).
        unsafe {
            let row = dst.add(r * ldc);
            let mut v = if acc { _mm512_add_ps(_mm512_loadu_ps(row), raw) } else { raw };
            if let Some(re) = epi {
                v = apply_bias_act_avx512(v, re.act, _mm512_set1_ps(re.bias[r]));
            }
            _mm512_storeu_ps(row, v);
        }
    }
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
        let re = epi.map(|e| e.kernel_rows(i, mr));
        for (q, block) in z.iter().enumerate() {
            // SAFETY: `dst` covers `mr x NR` writable columns (initialized if `acc`),
            // disjoint from inputs and other tasks; AVX-512F is enabled.
            unsafe {
                store_block_avx512(block, c.add(row_off + q * NR), ldc, mr, acc, re.as_ref());
            }
        }
    }
}
