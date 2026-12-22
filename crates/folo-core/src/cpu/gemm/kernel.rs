//! The packed-panel micro-kernel (`C (+)= A_panel · B_panel` on one `MR x NR` block), the strided-B
//! micro-kernel, shared AVX2/FMA micro-kernel macros and block stores, and `gemm_packed_a_strided_b_serial`.

use super::{KC, MR, NR, RegEpi};
#[cfg(target_arch = "x86_64")]
use crate::backend::UnaryOp;

pub(super) type Kernel =
    unsafe fn(usize, *const f32, *const f32, *mut f32, usize, usize, usize, bool, Option<&RegEpi>);

/// Define a `OnceLock`-cached AVX2+FMA / portable micro-kernel triplet (dispatcher + portable + AVX2/FMA).
macro_rules! define_microkernel {
    (
        $vis:vis fn $getter:ident() -> $ty:ty;
        entry: $entry:ident, avx2: $avx2:ident, generic: $gvis:vis $generic:ident;
        args: ($($arg:ident: $aty:ty),*);
        generic_body: $gbody:block
        avx2_body: $abody:block
    ) => {
        $vis fn $getter() -> $ty {
            static K: std::sync::OnceLock<$ty> = std::sync::OnceLock::new();
            *K.get_or_init(|| {
                #[cfg(target_arch = "x86_64")]
                if crate::cpu::has_avx2_fma() {
                    return $entry as $ty;
                }
                $generic as $ty
            })
        }

        #[cfg(target_arch = "x86_64")]
        #[allow(clippy::too_many_arguments)]
        unsafe fn $entry($($arg: $aty),*) {
            // SAFETY: only selected after runtime detection of avx2 and fma; pointer contract forwarded.
            unsafe { $avx2($($arg),*) }
        }

        #[allow(clippy::too_many_arguments)]
        $gvis unsafe fn $generic($($arg: $aty),*) $gbody

        #[cfg(target_arch = "x86_64")]
        #[target_feature(enable = "avx2,fma")]
        #[allow(clippy::too_many_arguments)]
        unsafe fn $avx2($($arg: $aty),*) $abody
    };
}
pub(super) use define_microkernel;

/// Emit a 4x K-unrolled AVX2/FMA micro-kernel with specialized 1x16, 2x16, 4x16, and 6x16 register tiles.
#[cfg(target_arch = "x86_64")]
macro_rules! avx2_microkernel_body {
    (@step $p:expr, $k:expr, |$pb:ident, $kb:ident| $load_b:expr, |$pa:ident, $ka:ident, $ra:ident| $load_a:expr, [$(($c0:ident, $c1:ident, $ri:literal)),+]) => {{
        let ($pb, $kb) = ($p, $k);
        let (b0, b1) = $load_b;
        $({
            let ($pa, $ka, $ra) = ($p, $k, $ri);
            let av = $load_a;
            $c0 = std::arch::x86_64::_mm256_fmadd_ps(av, b0, $c0);
            $c1 = std::arch::x86_64::_mm256_fmadd_ps(av, b1, $c1);
        })+
    }};
    (@tile $kc:expr, $c:expr, $ldc:expr, $mr:expr, $nr:expr, $acc:expr, $epi:expr, $seed:expr,
     load_b: |$pb:ident, $kb:ident| $load_b:expr,
     load_a: |$pa:ident, $ka:ident, $ra:ident| $load_a:expr,
     adv4: $adv4:block, adv1: $adv1:block,
     rows: [$(($c0:ident, $c1:ident, $ri:literal)),+]) => {{
        $(let (mut $c0, mut $c1) = if $seed && $ri < $mr {
            // A seeded tile continues a dot product. Read only real rows, even for the 2/4-row tails.
            let row = $c.add($ri * $ldc);
            (std::arch::x86_64::_mm256_loadu_ps(row), std::arch::x86_64::_mm256_loadu_ps(row.add(8)))
        } else {
            (std::arch::x86_64::_mm256_setzero_ps(), std::arch::x86_64::_mm256_setzero_ps())
        };)+
        let (k4, mut p) = ($kc / 4 * 4, 0usize);
        while p < k4 {
            $crate::cpu::gemm::kernel::avx2_microkernel_body!(@step p, 0, |$pb, $kb| $load_b, |$pa, $ka, $ra| $load_a, [$(($c0, $c1, $ri)),+]);
            $crate::cpu::gemm::kernel::avx2_microkernel_body!(@step p + 1, 1, |$pb, $kb| $load_b, |$pa, $ka, $ra| $load_a, [$(($c0, $c1, $ri)),+]);
            $crate::cpu::gemm::kernel::avx2_microkernel_body!(@step p + 2, 2, |$pb, $kb| $load_b, |$pa, $ka, $ra| $load_a, [$(($c0, $c1, $ri)),+]);
            $crate::cpu::gemm::kernel::avx2_microkernel_body!(@step p + 3, 3, |$pb, $kb| $load_b, |$pa, $ka, $ra| $load_a, [$(($c0, $c1, $ri)),+]);
            $adv4
            p += 4;
        }
        while p < $kc {
            $crate::cpu::gemm::kernel::avx2_microkernel_body!(@step p, 0, |$pb, $kb| $load_b, |$pa, $ka, $ra| $load_a, [$(($c0, $c1, $ri)),+]);
            $adv1
            p += 1;
        }
        $crate::cpu::gemm::kernel::store_block_avx2(&[$([$c0, $c1]),+], $c, $ldc, $mr, $nr, $acc, $epi);
    }};
    ($kc:expr, $c:expr, $ldc:expr, $mr:expr, $nr:expr, $acc:expr, $epi:expr,
     $(seed: $seed:expr,)?
     load_b: |$pb:ident, $kb:ident| $load_b:expr,
     load_a: |$pa:ident, $ka:ident, $ra:ident| $load_a:expr,
     adv4: $adv4:block, adv1: $adv1:block) => {{
        if $mr == 0 || $nr == 0 {
            return;
        }
        let seed = false $(|| $seed)?;
        if seed {
            assert!(!$acc);
            assert_eq!($nr, $crate::cpu::gemm::NR);
        }
        if $mr == 1 {
            $crate::cpu::gemm::kernel::avx2_microkernel_body!(@tile $kc, $c, $ldc, $mr, $nr, $acc, $epi, seed, load_b: |$pb, $kb| $load_b, load_a: |$pa, $ka, $ra| $load_a, adv4: $adv4, adv1: $adv1, rows: [(c00, c01, 0)]);
        } else if $mr == 2 {
            $crate::cpu::gemm::kernel::avx2_microkernel_body!(@tile $kc, $c, $ldc, $mr, $nr, $acc, $epi, seed, load_b: |$pb, $kb| $load_b, load_a: |$pa, $ka, $ra| $load_a, adv4: $adv4, adv1: $adv1, rows: [(c00, c01, 0), (c10, c11, 1)]);
        } else if $mr <= 4 {
            $crate::cpu::gemm::kernel::avx2_microkernel_body!(@tile $kc, $c, $ldc, $mr, $nr, $acc, $epi, seed, load_b: |$pb, $kb| $load_b, load_a: |$pa, $ka, $ra| $load_a, adv4: $adv4, adv1: $adv1, rows: [(c00, c01, 0), (c10, c11, 1), (c20, c21, 2), (c30, c31, 3)]);
        } else {
            $crate::cpu::gemm::kernel::avx2_microkernel_body!(@tile $kc, $c, $ldc, $mr, $nr, $acc, $epi, seed, load_b: |$pb, $kb| $load_b, load_a: |$pa, $ka, $ra| $load_a, adv4: $adv4, adv1: $adv1, rows: [(c00, c01, 0), (c10, c11, 1), (c20, c21, 2), (c30, c31, 3), (c40, c41, 4), (c50, c51, 5)]);
        }
    }};
}
#[cfg(target_arch = "x86_64")]
pub(super) use avx2_microkernel_body;

define_microkernel!(
    pub(super) fn kernel() -> Kernel;
    entry: kernel_avx2_entry, avx2: kernel_avx2, generic: pub(super) kernel_generic;
    args: (kc: usize, a: *const f32, b: *const f32, c: *mut f32, ldc: usize, mr: usize, nr: usize, acc: bool, epi: Option<&RegEpi>);
    generic_body: {
        // SAFETY: caller guarantees `kc * MR` at `a`, `kc * NR` at `b`, and owns `mr x nr` at `c`.
        unsafe {
            let (a, b) = (std::slice::from_raw_parts(a, kc * MR), std::slice::from_raw_parts(b, kc * NR));
            run_generic_kernel::<false>(kc, c, ldc, mr, nr, acc, epi, |p, tile| {
                rank1_update(tile, a[p * MR..][..MR].try_into().unwrap(), b[p * NR..][..NR].try_into().unwrap());
            });
        }
    }
    avx2_body: {
        use std::arch::x86_64::*;
        let (mut ap, mut bp) = (a, b);
        // SAFETY: caller guarantees `kc * MR` at `a`, `kc * NR` at `b`, and owns `mr x nr` at `c`.
        unsafe {
            avx2_microkernel_body!(
                kc, c, ldc, mr, nr, acc, epi,
                load_b: |_p, k| (_mm256_loadu_ps(bp.add(k * NR)), _mm256_loadu_ps(bp.add(k * NR + 8))),
                load_a: |_p, k, r| _mm256_broadcast_ss(&*ap.add(k * MR + r)),
                adv4: { ap = ap.add(4 * MR); bp = bp.add(4 * NR); },
                adv1: { ap = ap.add(MR); bp = bp.add(NR); }
            );
        }
    }
);

/// True in a wasm build with SIMD128 (`+simd128`): LLVM vectorises the portable micro-kernel to it.
pub fn uses_simd128() -> bool {
    cfg!(all(target_arch = "wasm32", target_feature = "simd128"))
}

/// True if the AVX2/FMA micro-kernel is in use.
pub fn uses_avx2() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        kernel() as usize == kernel_avx2_entry as Kernel as usize
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Portable `MR x NR` micro-kernel loop: runs `step(p, &mut acc)` for `0..kc`, then stores into `c`.
///
/// # Safety
/// `c` points to an `mr x nr` block with row stride `ldc` owned exclusively by the caller.
/// It must be initialized for either `SEED` (start from C) or `acc_c` (add C at the end).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn run_generic_kernel<const SEED: bool>(
    kc: usize,
    c: *mut f32,
    ldc: usize,
    mr: usize,
    nr: usize,
    acc_c: bool,
    epi: Option<&RegEpi>,
    mut step: impl FnMut(usize, &mut [[f32; NR]; MR]),
) {
    let mut acc = [[0f32; NR]; MR];
    if SEED {
        assert!(!acc_c);
        assert_eq!(nr, NR);
        for (i, row) in acc.iter_mut().enumerate().take(mr) {
            // SAFETY: each full row belongs to the initialized tile. The local accumulator is disjoint.
            unsafe { std::ptr::copy_nonoverlapping(c.add(i * ldc), row.as_mut_ptr(), NR) };
        }
    }
    for p in 0..kc {
        step(p, &mut acc);
    }
    for (i, row) in acc.iter_mut().enumerate().take(mr) {
        let row = &mut row[..nr];
        if acc_c {
            // SAFETY: `(i, j)` is inside the `mr x nr` block owned by the caller.
            row.iter_mut().enumerate().for_each(|(j, v)| *v += unsafe { *c.add(i * ldc + j) });
        }
        if let Some(e) = epi {
            e.apply_row(i, row);
        }
        // SAFETY: as above.
        unsafe { std::ptr::copy_nonoverlapping(row.as_ptr(), c.add(i * ldc), nr) };
    }
}

/// Rank-1 outer product update `acc[i][j] += av[i] * bv[j]` on an `MR x NR` tile.
#[inline(always)]
pub(super) fn rank1_update(acc: &mut [[f32; NR]; MR], av: &[f32; MR], bv: &[f32; NR]) {
    for i in 0..MR {
        for j in 0..NR {
            acc[i][j] += av[i] * bv[j];
        }
    }
}

/// Apply bias + fused activation (`None`, `Silu`, `Relu`, `LeakyRelu`, `Hardswish`) in AVX2 registers,
/// matching [`crate::cpu::elementwise::bias_act_inplace`] bit for bit.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
pub(crate) fn apply_bias_act_avx2(
    v: std::arch::x86_64::__m256,
    act: Option<UnaryOp>,
    bv: std::arch::x86_64::__m256,
) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;
    let x = _mm256_add_ps(v, bv);
    match act {
        None => x,
        Some(UnaryOp::Silu) => crate::cpu::elementwise::silu8(x),
        // `vmaxps(x, +0.0)` returns `x > +0.0 ? x : +0.0`, matching `f32::max(x, 0.0)` on `-0.0` and `NaN`.
        Some(UnaryOp::Relu) => _mm256_max_ps(x, _mm256_setzero_ps()),
        Some(UnaryOp::LeakyRelu(a)) => {
            let pos = _mm256_cmp_ps::<_CMP_GT_OQ>(x, _mm256_setzero_ps());
            let neg = _mm256_mul_ps(_mm256_set1_ps(a), x);
            _mm256_blendv_ps(neg, x, pos)
        }
        // `vminps(6.0, vmaxps(0.0, y))` preserves NaN and matches `y.clamp(0.0, 6.0)` bit for bit.
        Some(UnaryOp::Hardswish) => {
            let y = _mm256_add_ps(x, _mm256_set1_ps(3.0));
            let c = _mm256_min_ps(_mm256_set1_ps(6.0), _mm256_max_ps(_mm256_setzero_ps(), y));
            _mm256_mul_ps(_mm256_mul_ps(x, c), _mm256_set1_ps(1.0 / 6.0))
        }
        _ => unreachable!("apply_bias_act_avx2 called for unfused activation"),
    }
}

/// Store a finished `rows.len() x 16` register block into the `mr x nr` block at `c`: `C (+)= rows`, then `epi`.
///
/// # Safety
/// As [`kernel_generic`] for `c`, `mr <= rows.len()`, `nr <= NR`, and the CPU supports AVX2 and FMA.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
pub(super) unsafe fn store_block_avx2(
    rows: &[[std::arch::x86_64::__m256; 2]],
    c: *mut f32,
    ldc: usize,
    mr: usize,
    nr: usize,
    acc: bool,
    epi: Option<&RegEpi>,
) {
    use std::arch::x86_64::*;
    assert!(mr <= rows.len() && mr <= MR && nr <= NR);
    let finish = |v: __m256, i: usize| match epi {
        None => v,
        Some(e) => apply_bias_act_avx2(v, e.act, _mm256_set1_ps(e.bias[i])),
    };
    #[target_feature(enable = "avx2,fma")]
    #[inline]
    unsafe fn store_rows<const FULL_NR: bool>(
        rows: &[[__m256; 2]],
        c: *mut f32,
        ldc: usize,
        mr: usize,
        nr: usize,
        acc: bool,
        finish: impl Fn(__m256, usize) -> __m256,
    ) {
        let mut tmp = [0f32; NR];
        // SAFETY: every access is inside the mr x nr block at `c` (the caller's) or the local `tmp`.
        unsafe {
            for (i, r) in rows.iter().enumerate().take(mr) {
                let cp = c.add(i * ldc);
                let dst = if FULL_NR { cp } else { tmp.as_mut_ptr() };
                let (mut v0, mut v1) = (r[0], r[1]);
                if acc {
                    if !FULL_NR {
                        std::ptr::copy_nonoverlapping(cp, dst, nr);
                    }
                    v0 = _mm256_add_ps(_mm256_loadu_ps(dst), v0);
                    v1 = _mm256_add_ps(_mm256_loadu_ps(dst.add(8)), v1);
                }
                _mm256_storeu_ps(dst, finish(v0, i));
                _mm256_storeu_ps(dst.add(8), finish(v1, i));
                if !FULL_NR {
                    std::ptr::copy_nonoverlapping(dst, cp, nr);
                }
            }
        }
    }
    // SAFETY: AVX2+FMA enabled by caller; `mr <= rows.len() && nr <= NR` asserted above.
    unsafe {
        if nr == NR {
            store_rows::<true>(rows, c, ldc, mr, nr, acc, finish);
        } else {
            store_rows::<false>(rows, c, ldc, mr, nr, acc, finish);
        }
    }
}

/// Micro-kernel over packed A (`kc x MR`) and row-strided B (`kc x NR` with row stride `ldb`), no epilogue.
pub(super) type StridedBKernel =
    unsafe fn(usize, *const f32, *const f32, usize, *mut f32, usize, usize, bool);

define_microkernel!(
    pub(super) fn strided_b_kernel() -> StridedBKernel;
    entry: strided_b_kernel_avx2_entry, avx2: strided_b_kernel_avx2, generic: pub(super) strided_b_kernel_generic;
    args: (kc: usize, a: *const f32, b: *const f32, ldb: usize, c: *mut f32, ldc: usize, mr: usize, acc: bool);
    generic_body: {
        // SAFETY: caller guarantees `kc * MR` at `a`, `NR` at `b + p * ldb` for `p < kc`, and owns `mr x NR` at `c`.
        unsafe {
            run_generic_kernel::<false>(kc, c, ldc, mr, NR, acc, None, |p, tile| {
                rank1_update(
                    tile,
                    std::slice::from_raw_parts(a.add(p * MR), MR).try_into().unwrap(),
                    std::slice::from_raw_parts(b.add(p * ldb), NR).try_into().unwrap(),
                );
            });
        }
    }
    avx2_body: {
        use std::arch::x86_64::*;
        let (mut ap, mut bp) = (a, b);
        // SAFETY: caller guarantees `kc * MR` at `a`, `NR` at `b + p * ldb`, and owns `mr x NR` at `c`.
        // `wrapping_add` avoids one-past-the-end UB on the final K step.
        unsafe {
            avx2_microkernel_body!(
                kc, c, ldc, mr, NR, acc, None,
                load_b: |_p, _k| {
                    let (b0, b1) = (_mm256_loadu_ps(bp), _mm256_loadu_ps(bp.add(8)));
                    bp = bp.wrapping_add(ldb);
                    (b0, b1)
                },
                load_a: |_p, k, r| _mm256_broadcast_ss(&*ap.add(k * MR + r)),
                adv4: { ap = ap.add(4 * MR); },
                adv1: { ap = ap.add(MR); }
            );
        }
    }
);

/// `C = A * B` on the calling thread for Winograd tile-block GEMMs: `a_packed` holds `m.div_ceil(MR)` MR-packed
/// panels (`[m.div_ceil(MR)][k][MR]`), `b` is row-major `k x n` with row stride `ldb` (`n` a multiple of `NR`),
/// and `c` is row-major `m x n` with row stride `ldc`, overwritten. No epilogue.
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_packed_a_strided_b_serial(
    m: usize,
    n: usize,
    k: usize,
    a_packed: &[f32],
    b: &[f32],
    ldb: usize,
    c: &mut [f32],
    ldc: usize,
) {
    assert!(n.is_multiple_of(NR) && ldb >= n && ldc >= n, "gemm_packed_a_strided_b_serial: bad geometry");
    if m == 0 || n == 0 {
        return;
    }
    let pm = m.div_ceil(MR);
    let a_need = pm.checked_mul(k).and_then(|v| v.checked_mul(MR));
    let c_need = (m - 1).checked_mul(ldc).and_then(|v| v.checked_add(n));
    assert!(
        a_need.is_some_and(|e| e <= a_packed.len()) && c_need.is_some_and(|e| e <= c.len()),
        "gemm_packed_a_strided_b_serial: short A or C"
    );
    if k == 0 {
        (0..m).for_each(|i| c[i * ldc..i * ldc + n].fill(0.0));
        return;
    }
    let b_need = (k - 1).checked_mul(ldb).and_then(|v| v.checked_add(n));
    assert!(b_need.is_some_and(|e| e <= b.len()), "gemm_packed_a_strided_b_serial: short B");
    let (ap_base, bp_base, cp_base) = (a_packed.as_ptr(), b.as_ptr(), c.as_mut_ptr());
    let packed_b = ldb == NR;
    let kern = if packed_b { Some(kernel()) } else { None };
    let sbkern = if !packed_b { Some(strided_b_kernel()) } else { None };
    let mut kb = 0;
    while kb < k {
        let kc = KC.min(k - kb);
        let mut j = 0;
        #[cfg(target_arch = "x86_64")]
        if super::pair::enabled(m, n, kc) {
            while n - j >= 2 * NR {
                // SAFETY: the checked A length covers the padded rows of the last panel.
                // B and C both have two full panels left on every row, and kb > 0 only
                // after the first block initialized the whole output.
                unsafe {
                    super::pair::run::<MR, false>(
                        kc,
                        |i, _| {
                            let start = ap_base.add((i / MR) * k * MR + kb * MR);
                            std::array::from_fn(|r| start.add(r))
                        },
                        0..m,
                        |p| {
                            let v = bp_base.add((p + kb) * ldb + j);
                            (v, v.add(NR))
                        },
                        cp_base.add(j),
                        ldc,
                        kb != 0,
                        None,
                    );
                }
                j += 2 * NR;
            }
        }
        while j < n {
            // SAFETY: `(kb + kc - 1) * ldb + j + NR <= (k - 1) * ldb + n <= b.len()`.
            let bp = unsafe { bp_base.add(kb * ldb + j) };
            let mut i = 0;
            while i < m {
                let mr = MR.min(m - i);
                // SAFETY: panel `i / MR` holds `k * MR` floats; `c[i..i + mr, j..j + NR]` is inside `c`.
                unsafe {
                    let ap = ap_base.add((i / MR) * k * MR + kb * MR);
                    let cp = cp_base.add(i * ldc + j);
                    if let Some(kfn) = kern {
                        kfn(kc, ap, bp, cp, ldc, mr, NR, kb != 0, None);
                    } else {
                        sbkern.unwrap()(kc, ap, bp, ldb, cp, ldc, mr, kb != 0);
                    }
                }
                i += MR;
            }
            j += NR;
        }
        kb += KC;
    }
}
