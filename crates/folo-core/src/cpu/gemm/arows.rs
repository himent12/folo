//! GEMM with an A read in place through row pointers ([`gemm_arows`]), the shape of a conv weight gradient: A's
//! rows are the input's shifted rows and B, the packed output gradient, is small and reused by every row.

#[cfg(target_arch = "x86_64")]
use super::kernel::avx2_microkernel_body;
use super::kernel::{define_microkernel, rank1_update, run_generic_kernel};
use super::{KC, MR, NR, RegEpi};

/// Micro-kernel over an A read in place: `C[0..mr, 0..nr] (+)= A * B_panel` where row `i` of A is the `kc`
/// floats at `a[i]` (rows past `mr` repeat row 0 and are not stored), then the epilogue.
pub(super) type ARowsKernel =
    unsafe fn(usize, &[*const f32; MR], *const f32, *mut f32, usize, usize, usize, bool, Option<&RegEpi>);

define_microkernel!(
    pub(super) fn arows_kernel() -> ARowsKernel;
    entry: arows_kernel_avx2_entry, avx2: arows_kernel_avx2, generic: pub(super) arows_kernel_generic;
    args: (kc: usize, a: &[*const f32; MR], b: *const f32, c: *mut f32, ldc: usize, mr: usize, nr: usize, acc: bool, epi: Option<&RegEpi>);
    generic_body: {
        // SAFETY: caller guarantees `kc` floats at every `a[i]`, `kc * NR` at `b`, and owns `mr x nr` at `c`.
        unsafe {
            let (b, rows) = (std::slice::from_raw_parts(b, kc * NR), a.map(|p| std::slice::from_raw_parts(p, kc)));
            run_generic_kernel(kc, c, ldc, mr, nr, acc, epi, |p, tile| {
                let av = std::array::from_fn(|i| rows[i][p]);
                rank1_update(tile, &av, b[p * NR..][..NR].try_into().unwrap());
            });
        }
    }
    avx2_body: {
        use std::arch::x86_64::*;
        let (ap, mut bp) = (*a, b);
        // SAFETY: caller guarantees `kc` floats at every `a[i]`, `kc * NR` at `b`, and owns `mr x nr` at `c`.
        unsafe {
            avx2_microkernel_body!(
                kc, c, ldc, mr, nr, acc, epi,
                load_b: |_p, k| (_mm256_loadu_ps(bp.add(k * NR)), _mm256_loadu_ps(bp.add(k * NR + 8))),
                load_a: |p, _k, r| _mm256_broadcast_ss(&*ap[r].add(p)),
                adv4: { bp = bp.add(4 * NR); },
                adv1: { bp = bp.add(NR); }
            );
        }
    }
);

/// `C (+)= A * B` on the calling thread, for an `m x k` A given by row pointers (`a[i] + a_off`) and a `k x n`
/// B already in packed-panel form (`b[q * b_stride + kk * NR..]`), with `C` row-major (stride `ldc`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_arows(
    m: usize,
    n: usize,
    k: usize,
    a: &[*const f32],
    a_off: usize,
    b: &[f32],
    b_stride: usize,
    c: &mut [f32],
    ldc: usize,
    accumulate: bool,
) {
    let panels = n.div_ceil(NR);
    assert!(a.len() >= m && ldc >= n, "gemm_arows: bad geometry");
    assert!(m == 0 || (m - 1) * ldc + n <= c.len(), "gemm_arows: C buffer too small");
    assert!(n == 0 || k == 0 || (panels - 1) * b_stride + k * NR <= b.len(), "gemm_arows: B too small");
    if m == 0 || n == 0 {
        return;
    }
    if k == 0 {
        if !accumulate {
            (0..m).for_each(|i| c[i * ldc..i * ldc + n].fill(0.0));
        }
        return;
    }
    let kern = arows_kernel();
    let mut kb = 0;
    while kb < k {
        let kc = KC.min(k - kb);
        let acc = accumulate || kb != 0;
        for q in 0..panels {
            let j = q * NR;
            let bp = &b[q * b_stride + kb * NR..][..kc * NR];
            let mut i = 0;
            while i < m {
                let mr = MR.min(m - i);
                // SAFETY: caller guarantees `k` floats from `a[r] + a_off`; `kb + kc <= k`.
                let rows: [*const f32; MR] =
                    std::array::from_fn(|r| unsafe { a[i + if r < mr { r } else { 0 }].add(a_off + kb) });
                // SAFETY: `bp` holds `kc * NR`, each row `kc` floats, and C block is inside `c`.
                unsafe {
                    kern(
                        kc,
                        &rows,
                        bp.as_ptr(),
                        c.as_mut_ptr().add(i * ldc + j),
                        ldc,
                        mr,
                        NR.min(n - j),
                        acc,
                        None,
                    );
                }
                i += MR;
            }
        }
        kb += KC;
    }
}
