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

// Specialize the initial accumulator at compile time. Ordinary GEMMs can write
// uninitialized output and must never load it when acc is false. Continuations
// consume a fully initialized tile before the first multiply-add.
macro_rules! row_kernel {
    ($getter:ident, $entry:ident, $avx:ident, $generic:ident, $seed:literal) => {
        define_microkernel!(
            pub(super) fn $getter() -> ARowsKernel;
            entry: $entry, avx2: $avx, generic: pub(super) $generic;
            args: (kc: usize, a: &[*const f32; MR], b: *const f32, c: *mut f32, ldc: usize, mr: usize, nr: usize, acc: bool, epi: Option<&RegEpi>);
            generic_body: {
                // SAFETY: caller guarantees `kc` floats at every `a[i]`, `kc * NR` at `b`, and owns `mr x nr` at `c`,
                // initialized when starting from a previous partial product or accumulating into the output.
                unsafe {
                    let (b, rows) = (std::slice::from_raw_parts(b, kc * NR), a.map(|p| std::slice::from_raw_parts(p, kc)));
                    run_generic_kernel::<$seed>(kc, c, ldc, mr, nr, acc, epi, |p, tile| {
                        let av = std::array::from_fn(|i| rows[i][p]);
                        rank1_update(tile, &av, b[p * NR..][..NR].try_into().unwrap());
                    });
                }
            }
            avx2_body: {
                use std::arch::x86_64::*;
                let (ap, mut bp) = (*a, b);
                // SAFETY: caller guarantees `kc` floats at every `a[i]`, `kc * NR` at `b`, and owns `mr x nr` at `c`,
                // initialized when starting from a previous partial product or accumulating into the output.
                unsafe {
                    avx2_microkernel_body!(
                        kc, c, ldc, mr, nr, acc, epi,
                        seed: $seed,
                        load_b: |_p, k| (_mm256_loadu_ps(bp.add(k * NR)), _mm256_loadu_ps(bp.add(k * NR + 8))),
                        load_a: |p, _k, r| _mm256_broadcast_ss(&*ap[r].add(p)),
                        adv4: { bp = bp.add(4 * NR); },
                        adv1: { bp = bp.add(NR); }
                    );
                }
            }
        );
    };
}

row_kernel!(arows_kernel, arows_kernel_avx2_entry, arows_kernel_avx2, arows_kernel_generic, false);
row_kernel!(continuation_kernel, continuation_entry, continuation_avx2, continuation_generic, true);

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
    let c_req = if m == 0 { Some(0) } else { (m - 1).checked_mul(ldc).and_then(|v| v.checked_add(n)) };
    assert!(c_req.is_some_and(|r| r <= c.len()), "gemm_arows: C buffer too small");
    let b_req = if n == 0 || k == 0 {
        Some(0)
    } else {
        (panels - 1).checked_mul(b_stride).and_then(|v| k.checked_mul(NR).and_then(|kn| v.checked_add(kn)))
    };
    assert!(b_req.is_some_and(|r| r <= b.len()), "gemm_arows: B too small");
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
        let mut q = 0;
        #[cfg(target_arch = "x86_64")]
        if super::pair::enabled(m, n, kc) {
            let full_panels = n / NR;
            while q + 2 <= full_panels {
                let first = &b[q * b_stride + kb * NR..][..kc * NR];
                let second = &b[(q + 1) * b_stride + kb * NR..][..kc * NR];
                let (first_ptr, second_ptr) = (first.as_ptr(), second.as_ptr());
                // SAFETY: caller guarantees `k` floats from `a[r] + a_off`, `first` and `second`
                // cover `kc * NR` floats each, and `c` covers `m x (2 * NR)` from column `q * NR`.
                unsafe {
                    super::pair::run::<1, false>(
                        kc,
                        |i, mr| std::array::from_fn(|r| a[i + if r < mr { r } else { 0 }].add(a_off + kb)),
                        0..m,
                        |p| (first_ptr.add(p * NR), second_ptr.add(p * NR)),
                        c.as_mut_ptr().add(q * NR),
                        ldc,
                        acc,
                        None,
                    );
                }
                q += 2;
            }
        }
        while q < panels {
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
            q += 1;
        }
        kb += KC;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn continuation_preserves_strided_rows_and_applies_the_epilogue_once() {
        const LDC: usize = NR + 3;
        let a = [2.0f32; 5];
        let rows = [a.as_ptr(); MR];
        let b = [1.0f32; 5 * NR];
        let epi = RegEpi { bias: std::array::from_fn(|i| i as f32 + 0.5), act: Some(crate::UnaryOp::Relu) };
        for kernel in [continuation_generic as ARowsKernel, continuation_kernel()] {
            for kc in [0, 5] {
                let mut c: [f32; MR * LDC] = std::array::from_fn(|i| (i % LDC) as f32 - 12.);
                let original = c;
                // SAFETY: all MR rows and the packed B panel cover kc <= 5. C includes row padding.
                unsafe { kernel(kc, &rows, b.as_ptr(), c.as_mut_ptr(), LDC, MR, NR, false, Some(&epi)) };
                for (i, &v) in c.iter().enumerate() {
                    let expected = if i % LDC < NR {
                        (original[i] + 2. * kc as f32 + epi.bias[i / LDC]).max(0.)
                    } else {
                        original[i]
                    };
                    assert_eq!(v, expected, "kc {kc}, offset {i}");
                }
            }
        }
    }

    #[test]
    fn continuation_starts_from_c_before_the_first_multiply_add() {
        // The final 1 is lost if we finish the suffix before adding the prefix.
        let a = [-1e8f32, 1.0];
        let rows = [a.as_ptr(); MR];
        let b = [1f32; 2 * NR];
        for kernel in [continuation_generic as ARowsKernel, continuation_kernel()] {
            for mr in 1..=MR {
                let mut c = vec![1e8f32; mr * NR];
                // SAFETY: every row and the packed panel have K = 2. All mr full rows are initialized.
                unsafe { kernel(2, &rows, b.as_ptr(), c.as_mut_ptr(), NR, mr, NR, false, None) };
                assert!(c.iter().all(|&v| v == 1.0));
            }
        }
    }
}
